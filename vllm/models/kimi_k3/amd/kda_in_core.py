# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 KDA decode step as one launch (kda_in_core.cu): in_proj, f_b, conv, delta
rule and gated RMSNorm. It replaces two launches (in_proj, then the `kda` route of
akr_kda.py) on pure spec-verify steps of LO to HI rows, 4 rows a request, with one
state slot a token (no RecoverSSM, no KDA ReplaySSM).

The extension is built with hipcc once (about half a minute; the ranks of a node share
it). Without a build, and for every other step, `step` returns None and the caller keeps
the stock path. Off switch: VLLM_KIMI_AKR_KDA_INPROJ_CORE=0.

One state a step: the kernel stores the full recurrent state only behind the first row
of a request, which is always kept. Rows 2 to 4 leave a record (key, decay, error) in
their own slot, and the next step applies the records of the accepted rows with the
same operations. A tag a slot and head says which slots hold a record. Everything else
that reads a state needs it whole:
- the copies of the model runner into the next block happen within 8 tokens of a block
  border; requests within `NEAR` tokens of one store all four states (in the kernel);
- every step that `run` does not take is preceded by `fill`, which turns the records of
  the accepted rows into states: from the metadata builder for the steps with a full
  graph (`before_step`), from `KimiK3DeltaAttention._forward` for the others.
Off switch: VLLM_KIMI_AKR_KDA_STATE_ONCE=0, read when a graph is captured.
"""

import ctypes
import fcntl
import hashlib
import logging
import os
import shutil
import subprocess
from typing import Any

import torch

logger = logging.getLogger(__name__)
LO, HI, N, K = 113, 192, 6288, 7168
SOURCE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "kda_in_core.cu")
_PTRS = ["fbw", "a_log", "dtb", "cw", "cs", "state", "idx", "acc", "nw", "out"]
_lib = _failed = None
_work: dict = {}
_fill: dict = {}
_tags: dict = {}  # (pointer, slots) of a recurrent state -> int32 [slots * 12]
NEAR = 16


class Core(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_void_p) for n in _PTRS]
        + [("cs_slot", ctypes.c_long), ("st_slot", ctypes.c_long)]
        + [(n, ctypes.c_int) for n in ["cs_pos", "idx_stride", "out_stride", "nseq"]]
        + [("lbc", ctypes.c_float), ("eps", ctypes.c_float)]
        + [("pos", ctypes.c_void_p), ("psz", ctypes.c_int)]
        + [("block", ctypes.c_int), ("near", ctypes.c_int), ("tag", ctypes.c_void_p)]
    )


def _hipcc() -> str:
    p = shutil.which("hipcc")
    if p is None:
        import _rocm_sdk_devel

        p = os.path.join(list(_rocm_sdk_devel.__path__)[0], "bin", "hipcc")
    return p


def load(source: str, *defines: str) -> ctypes.CDLL:
    """The HIP extension of a source file, built once a node for each set of defines."""
    with open(source, "rb") as f:
        tag = hashlib.sha256(f.read() + "".join(defines).encode()).hexdigest()[:16]
    d = os.path.join(os.path.expanduser("~"), ".cache", "vllm", "kda_in_core")
    os.makedirs(d, exist_ok=True)
    so = os.path.join(d, f"{tag}.so")
    with open(os.path.join(d, "lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.exists(so):
            cmd = [_hipcc(), "--offload-arch=gfx950", "-O3", "-fPIC", "-shared"]
            cmd += [*defines, "-x", "hip", source, "-o", so + ".new"]
            subprocess.run(cmd, check=True, capture_output=True, timeout=600)
            os.replace(so + ".new", so)
    return ctypes.CDLL(so)


def build(source: str = SOURCE) -> bool:
    """Build or load the extension; False (once logged) when that is not possible."""
    global _lib, _failed
    if _lib is None and not _failed:
        try:
            _lib = load(source)
        except Exception as err:
            _failed = True
            logger.warning("Kimi-K3 KDA in one launch: no build, stock path: %r", err)
    return _lib is not None


def fits(layer) -> bool:
    """Whether the KDA core of the in-tree launches takes this layer's parameters."""
    w = layer.in_proj_qkvgfab.weight
    return (
        bool(layer._akr_decode)
        and tuple(w.shape) == (N, K)
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and (layer.local_num_heads, layer.head_dim) == (12, 128)
        and all(
            t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in (layer.f_b_proj.weight, layer.o_norm.weight)
        )
    )


def setup(layer) -> bool:
    """Whether the layer can run the kernel (static properties); builds it."""
    on = os.environ.get("VLLM_KIMI_AKR_KDA_INPROJ_CORE", "1") != "0"
    return on and fits(layer) and build()


def core_args(layer, m, conv_state, state, accepted, out) -> Core:
    """The arguments of the KDA core for the spec-verify requests of `m`."""
    idx = m.spec_state_indices_tensor
    p = lambda t: t.data_ptr()  # noqa: E731
    return Core(
        p(layer.f_b_proj.weight),
        p(layer.A_log),
        p(layer.dt_bias),
        p(layer.decode_conv1d_weight),
        p(conv_state),
        p(state),
        p(idx),
        p(accepted),
        p(layer.o_norm.weight),
        p(out),
        conv_state.stride(0) * 2,
        state.stride(0) * 4,
        conv_state.stride(2),
        idx.stride(0),
        out.stride(0),
        m.num_spec_decodes,
        float(layer.gate_lower_bound) * 1.4426950408889634,
        float(layer.o_norm.eps),
    )


def tags_of(state):
    """Tags of a recurrent state [slots, 12, 128, 128], None before `make_tags`."""
    return _tags.get((state.data_ptr(), state.shape[0]))


def make_tags(state) -> None:
    """Not inside a graph capture: the replays would clear the tags."""
    key = (state.data_ptr(), state.shape[0])
    if key not in _tags:
        n = state.shape[0] * 12
        _tags[key] = torch.zeros(n, dtype=torch.int32, device=state.device)


def takes(m, rows) -> bool:
    """Whether `run` takes a step of `rows` rows with the metadata `m`."""
    idx = m.spec_state_indices_tensor if m is not None else None
    return (
        idx is not None
        and not m.num_prefills
        and not m.num_decodes
        and LO <= rows <= HI
        and idx.shape[1] == 4
        and m.uniform_spec_sequence_length == 4
        and m.num_actual_tokens == 4 * m.num_spec_decodes == rows
        and idx.dtype == torch.int32
    )


def fill(states, m) -> None:
    """The records of the accepted rows of `m`'s spec requests become full states, and
    the tags of their slots go. `states`: recurrent states of one KV cache group."""
    tab = [
        (s.data_ptr(), t.data_ptr()) for s in states if (t := tags_of(s)) is not None
    ]
    idx, acc = m.spec_state_indices_tensor, m.num_accepted_tokens
    if not tab or not m.num_spec_decodes or idx is None or acc is None:
        return
    if idx.shape[1] != 4:  # other draft counts never leave records
        return
    assert idx.dtype == acc.dtype == torch.int32 and _lib is not None
    key = tuple(tab)
    if key not in _fill:
        _fill[key] = torch.tensor(tab, dtype=torch.int64).to(states[0].device)
    v = ctypes.c_void_p
    r = _lib.kda_fill(
        v(_fill[key].data_ptr()),
        len(tab),
        v(idx.data_ptr()),
        idx.stride(0),
        v(acc.data_ptr()),
        m.num_spec_decodes,
        ctypes.c_long(states[0].stride(0) * 4),
        v(torch.cuda.current_stream().cuda_stream),
    )
    if r:
        raise RuntimeError(f"kda_fill: HIP error {r}")


def before_step(layers, m, block_size) -> None:
    """From the metadata builder of a KV cache group, before each forward."""
    states = [x.kv_cache[1] for x in layers if getattr(x, "_kda_in_core", False)]
    on = os.environ.get("VLLM_KIMI_AKR_KDA_STATE_ONCE", "1") != "0"
    if on:
        for s in states:
            make_tags(s)
        for x in layers:
            x.kda_block_size = block_size
    idx = m.spec_state_indices_tensor
    # A full graph has the rows of its padded batch, and they decide who runs the step.
    if idx is not None and not (
        on and takes(m, m.num_actual_tokens) and 4 * idx.shape[0] <= HI
    ):
        fill(states, m)


def run(layer, x, m, conv_state, state, accepted, out, positions=None) -> bool:
    """in_proj(x) and the KDA core of a step into `out` [rows, 12, 128]; False: nothing
    was launched. `m`: the step's GDNAttentionMetadata."""
    if (
        not takes(m, x.shape[0])
        or accepted is None
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or accepted.dtype != torch.int32
        or (conv_state.dtype, state.dtype) != (torch.bfloat16, torch.float32)
        or conv_state.stride(1) != 1
    ):
        return False
    if x.device not in _work:  # sums of 250 workgroups; counters that are never reset
        _work[x.device] = (
            torch.zeros(250 * 12 * 8 * 1024, dtype=torch.uint8, device=x.device),
            torch.zeros(256 * 1088, dtype=torch.int32, device=x.device),
        )
    part, ctr = _work[x.device]
    c = core_args(layer, m, conv_state, state, accepted, out)
    tags = tags_of(state)
    on = os.environ.get("VLLM_KIMI_AKR_KDA_STATE_ONCE", "1") != "0"
    if on and tags is not None and positions is not None and positions.dim() == 1:
        c.pos, c.psz = positions.data_ptr(), positions.element_size() // 4
        c.block, c.near, c.tag = layer.kda_block_size, NEAR, tags.data_ptr()
    p = lambda t: t.data_ptr()  # noqa: E731
    v = ctypes.c_void_p
    assert _lib is not None
    r = _lib.kda_in_core(
        v(p(x)),
        x.stride(0),
        v(p(layer.in_proj_qkvgfab.weight)),
        v(p(part)),
        v(p(ctr)),
        ctypes.byref(c),
        v(torch.cuda.current_stream().cuda_stream),
    )
    if r:
        raise RuntimeError(f"kda_in_core: HIP error {r}")
    return True


def spec_metadata(layer) -> Any:
    """The step's GDNAttentionMetadata when it has spec-verify requests and may be read
    outside `KimiK3DeltaAttention._forward`, else None."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    ctx = get_forward_context()
    # A piecewise graph is replayed for other kinds of steps too: only `_forward`, which
    # runs between its segments, may look at the step there.
    if (
        BreakableCUDAGraphCapture.current() is not None
        and ctx.cudagraph_runtime_mode != CUDAGraphMode.FULL
    ):
        return None
    metadata = ctx.attn_metadata
    m: Any = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
    if m is None or m.spec_sequence_masks is None or is_conv_state_dim_first():
        return None
    return m


def step(layer, x, positions=None):
    """The input of o_proj, [rows, 12, 128], when this step ran as one launch, else
    None: nothing was launched and the caller goes on as before."""
    if not isinstance(x, torch.Tensor) or x.dim() != 2 or not LO <= x.shape[0] <= HI:
        return None
    m = spec_metadata(layer)
    if m is None:
        return None
    conv, state = layer.kv_cache
    out = torch.empty((x.shape[0], 12, 128), dtype=x.dtype, device=x.device)
    acc = m.num_accepted_tokens
    if not run(layer, x, m, conv.transpose(-1, -2), state, acc, out, positions):
        return None
    return out
