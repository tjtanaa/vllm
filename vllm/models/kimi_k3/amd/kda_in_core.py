# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 KDA decode step as one launch (kda_in_core.cu): in_proj, f_b, conv, delta
rule and gated RMSNorm. It replaces two launches (in_proj, then the `kda` route of
akr_kda.py) on pure spec-verify steps of LO to HI rows, 4 rows a request, with one
state slot a token (no RecoverSSM, no KDA ReplaySSM).

The extension is built with hipcc once (about half a minute; the ranks of a node share
it). Without a build, and for every other step, `step` returns None and the caller keeps
the stock path. Off switch: VLLM_KIMI_AKR_KDA_INPROJ_CORE=0.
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


class Core(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_void_p) for n in _PTRS]
        + [("cs_slot", ctypes.c_long), ("st_slot", ctypes.c_long)]
        + [(n, ctypes.c_int) for n in ["cs_pos", "idx_stride", "out_stride", "nseq"]]
        + [("lbc", ctypes.c_float), ("eps", ctypes.c_float)]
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


def run(layer, x, m, conv_state, state, accepted, out) -> bool:
    """in_proj(x) and the KDA core of a step into `out` [rows, 12, 128]; False: nothing
    was launched. `m`: the step's GDNAttentionMetadata."""
    idx = m.spec_state_indices_tensor if m is not None else None
    if (
        idx is None
        or accepted is None
        or m.num_prefills
        or m.num_decodes
        or not LO <= x.shape[0] <= HI
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or idx.shape[1] != 4
        or m.uniform_spec_sequence_length != 4
        or not m.num_actual_tokens == 4 * m.num_spec_decodes == x.shape[0]
        or (idx.dtype, accepted.dtype) != (torch.int32, torch.int32)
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


def step(layer, x):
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
    if not run(layer, x, m, conv.transpose(-1, -2), state, acc, out):
        return None
    return out
