# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 KDA verify steps with RecoverSSM (P/D decode nodes, --use-replayssm), 3
drafts a request. Three kernels in place of the stock ones, each with its own fallback:

- `in_proj`: the BF16 input projection of 113 to 384 rows, weights read once
  (kda_recover.cu); FP32 sums, one rounding, like the stock product;
- `core`: f_b, causal conv, verify and gated RMSNorm in one launch instead of three
  (ops/third_party/kda_core), on pure verify steps;
- `commit`: folds the accepted tokens into the FP32 states (kda_recover.cu), with the
  stock kernel's arithmetic; the plan and the conv compaction stay as they are.

Off switch: VLLM_KIMI_AKR_KDA_RECOVER=0.
"""

import ctypes
import logging
import os

import torch

from . import kda_in_core

logger = logging.getLogger(__name__)
LO, HI, N, K, QUERY = 113, 384, 6288, 7168, 4
SOURCE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "kda_recover.cu")
_lib = _failed = None
_work: dict = {}


_PTRS = ["state", "corr", "kg", "state_pitch", "corr_pitch", "kg_pitch"]
_PTRS += ["alog", "bias", "src", "len", "dst", "bdst", "blen"]


class Commit(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_void_p) for n in _PTRS]
        + [("src_stride", ctypes.c_int), ("align", ctypes.c_int)]
        + [("bound", ctypes.c_float)]
    )


def _build() -> bool:
    global _lib, _failed
    if _lib is None and not _failed:
        try:
            _lib = kda_in_core.load(SOURCE)
            from .ops.third_party.kda_core import kdh  # noqa: F401
        except Exception as err:
            _lib, _failed = None, True
            logger.warning("Kimi-K3 RecoverSSM kernels: stock path: %r", err)
    return _lib is not None


def setup(layer) -> bool:
    """Whether the layer can run the kernels (static properties); builds them."""
    w, c = layer.in_proj_qkvgfab.weight, layer.conv1d.weight
    return (
        os.environ.get("VLLM_KIMI_AKR_KDA_RECOVER", "1") != "0"
        and layer.num_spec + 1 == QUERY
        and layer.gate_lower_bound is not None
        and (layer.local_num_heads, layer.head_dim) == (12, 128)
        and tuple(w.shape) == (N, K)
        and tuple(c.shape) == (3 * 12 * 128, 1, 4)
        and c.dtype == torch.float32
        and all(
            t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in (w, layer.f_b_proj.weight, layer.o_norm.weight)
        )
        and _build()
    )


def _stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def in_proj(layer, x) -> torch.Tensor | None:
    """X @ in_proj^T [rows, 6288]; None: nothing was launched."""
    if (
        not isinstance(x, torch.Tensor)
        or x.dim() != 2
        or not LO <= x.shape[0] <= HI
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
    ):
        return None
    if x.device not in _work:  # partial sums of 250 workgroups; counters
        _work[x.device] = (
            torch.zeros(250 * 24 * 8 * 1024, dtype=torch.uint8, device=x.device),
            torch.zeros(256 * 1088, dtype=torch.int32, device=x.device),
        )
    out = torch.empty((x.shape[0], N), dtype=x.dtype, device=x.device)
    w, (part, ctr) = layer.in_proj_qkvgfab.weight, _work[x.device]
    x_, w_, part_, ctr_, out_ = (
        ctypes.c_void_p(t.data_ptr()) for t in (x, w, part, ctr, out)
    )
    assert _lib is not None
    r = _lib.kda_in_proj(x_, x.stride(0), w_, part_, ctr_, out_, x.shape[0], _stream())
    if r:
        raise RuntimeError(f"kda_in_proj: HIP error {r}")
    return out


def core(layer, proj, conv_state, state, m, accepted, out) -> bool:
    """f_b, conv, verify and norm of a pure verify step into `out` [1, rows, 12, 128]
    and the layer's records; False: nothing was launched."""
    n, rows = m.num_spec_decodes, m.num_actual_tokens
    idx, offsets = m.spec_state_indices_tensor, m.spec_query_start_loc
    if (
        m.spec_sequence_masks is None
        or m.num_prefills
        or m.num_decodes
        or n <= 0
        or accepted is None
        or idx is None
        or offsets is None
        or any(t.dtype != torch.int32 for t in (idx, offsets, accepted))
        or accepted.stride(0) != 1
        or (conv_state.dtype, state.dtype) != (torch.bfloat16, torch.float32)
    ):
        return False
    from .ops.third_party.kda_core import kdh

    p, c, rec = proj[:rows], layer.conv1d.weight, layer.recoverssm_records
    qkv, gate, f_a, beta = p[:, :6284].split([4608, 1536, 128, 12], dim=1)
    kdh.core(
        qkv,
        f_a,
        beta,
        gate.view(rows, 12, 128),
        layer.A_log,
        layer.dt_bias,
        state,
        offsets[: n + 1],
        idx[:n, 0],
        layer.o_norm.weight,
        rec.correction,
        rec.key_gate,
        out[0, :rows],
        layer.gate_lower_bound,
        layer.o_norm.eps,
        layer.f_b_proj.weight,
        conv_state,
        c.view(c.shape[0], c.shape[2]),
        accepted[:n],
    )
    return True


def commit(context, state_indices: torch.Tensor, batch: int, align: bool) -> bool:
    """The state part of KDARecoverSSMCommitContext.commit, after its plan; False:
    nothing was launched."""
    state, kg = context.checkpoints[0], context.kg_caches[0]
    if (
        _lib is None
        or context.spec_query_len != QUERY
        or context.lower_bound is None
        or state.shape[1:] != (12, 128, 128)
        or state.stride()[1:] != (128 * 128, 128, 1)
        or (state.dtype, kg.dtype) != (torch.float32, torch.bfloat16)
        or state_indices.dtype != torch.int32
    ):
        return False
    tables = (
        context.state_base_addrs,
        context.correction_cache_base_addrs,
        context.kg_cache_base_addrs,
        context.state_block_strides,
        context.correction_cache_block_strides,
        context.kg_cache_block_strides,
        context.A_log,
        context.dt_bias,
        state_indices,
        context.commit_lens,
        context.final_state_indices,
        context.boundary_state_indices,
        context.boundary_recovery_lens,
    )
    args = Commit(
        *(t.data_ptr() for t in tables),
        state_indices.stride(0),
        int(align),
        float(context.lower_bound),
    )
    r = _lib.kda_commit_run(
        ctypes.byref(args), len(context.checkpoints), batch, _stream()
    )
    if r:
        raise RuntimeError(f"kda_commit: HIP error {r}")
    return True
