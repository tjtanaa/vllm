# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 KDA layer entry as one launch (kda_entry.cu): the fused TP all-reduce +
AttnRes + input norm (`akr_attnres`) and the BF16 in_proj product behind it. The product
loads its weights while the exchange between the ranks runs.

It takes calls of 1 to `MAX_ROWS` rows whose incoming delta is a TP partial; any other
call returns None with nothing launched, and the layer runs the two launches as before.
The exchange is the one of amd-kernels: same mailboxes, call counter, order and wait, so
both forms may follow each other. The prefix and the bank get the same bits; the
normed hidden states may differ by one BF16 ulp, and the product sums in another order.

Built with hipcc at load (10 s, once a node). The ranks agree on the result: one rank
without a build turns it off on all. Off switch: VLLM_KIMI_AKR_KDA_ENTRY=0. A hot swap
can turn it off and on again by replacing `on`.
"""

import ctypes
import logging
import os
from typing import Any

import torch
import torch.distributed as dist

from vllm.models.kimi_k3.amd import akr_attnres, akr_runtime, kda_in_core

logger = logging.getLogger(__name__)
MAX_ROWS, N, K, WORLD, BANK_ROWS = 48, 6288, 7168, 8, 8
# Sums of 200 workgroups (3 x 16 KB x 16 rows); arrivals of 25 tiles.
PARTIAL_BYTES, COUNTERS = 200 * 48 * 1024, 25 * 64
# Flag words of a layer: its own 256 bytes of uncached memory (the launch polls them
# with scalar loads across chiplets).
FLAG_BYTES = 256
# How long a workgroup waits for the others of its tile before it leaves its share to
# the last one, in 10 ns.
SHARE_WAIT = 2000
SOURCE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "kda_entry.cu")
_lib: ctypes.CDLL | None = None
_work: tuple[torch.Tensor, torch.Tensor] | None = None


class _Exchange(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_void_p) for n in ["x", "bufs", "counts", "prefix", "prefix_out"]]
        + [(n, ctypes.c_void_p) for n in ["bank", "norm_w", "score_w", "out_norm_w"]]
        + [("eps", ctypes.c_float), ("out_eps", ctypes.c_float)]
        + [(n, ctypes.c_int) for n in ["rank", "real", "prefix_stride"]]
        + [(n, ctypes.c_int) for n in ["bank_stride", "block_stride", "write_idx"]]
    )


class _Entry(ctypes.Structure):
    _fields_ = (
        [("exchange", _Exchange)]
        + [(n, ctypes.c_void_p) for n in ["hidden", "w", "part", "ctr", "flag", "out"]]
        + [(n, ctypes.c_int) for n in ["rows", "blocks", "out_stride", "share_wait"]]
    )


def on() -> bool:
    """The switch, read at every call: a graph keeps what it was captured with."""
    return os.environ.get("VLLM_KIMI_AKR_KDA_ENTRY", "1") != "0"


def _fits(layer) -> bool:
    w = layer.self_attn.in_proj_qkvgfab.weight
    return (
        tuple(w.shape) == (N, K)
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and layer.self_attn.get_input_quant_key() is None
    )


def _agree(ok: bool, group) -> bool:
    """Whether every rank of the CPU group is ready."""
    t = torch.tensor([int(ok)])
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item())


def _build(rows: int) -> bool:
    """Build or load the extension for mailboxes of `rows` rows."""
    global _lib
    try:
        _lib = kda_in_core.load(SOURCE, f"-DMAXR={rows}")
        _lib.kda_entry.argtypes = [ctypes.POINTER(_Entry), ctypes.c_void_p]
        _lib.kda_entry.restype = ctypes.c_int
    except Exception as err:
        _lib = None
        logger.warning("Kimi-K3 KDA entry in one launch: no build: %r", err)
    return _lib is not None


def setup(layers) -> int:
    """Prepare the KDA layers that receive a TP partial; the number of them. A TP
    collective: every rank, same order. Call it after `akr_runtime.init_comms` and after
    the deferral flags of the layers are set."""
    global _work
    comm = akr_runtime.attnres_comm
    for layer in layers:
        layer._kda_entry_flag = 0
    layers = [x for x in layers if x._akr_prev_deferred and _is_kda(x)]
    if not on() or comm is None or not layers:
        return 0
    from amd_kernels.common.hip_runtime import allocate_shared_buffer_and_handle
    from amd_kernels.norm.allreduce_attnres_rmsnorm_h7168_ranks8 import kernel

    from vllm.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    ok = tp.world_size == WORLD and all(_fits(x) for x in layers)
    if not _agree(ok and _build(kernel.MAX_ROWS), tp.cpu_group):
        return 0
    device = layers[0].self_attn.in_proj_qkvgfab.weight.device
    _work = (
        torch.zeros(PARTIAL_BYTES, dtype=torch.uint8, device=device),
        torch.zeros(COUNTERS, dtype=torch.int32, device=device),
    )
    flags, _ = allocate_shared_buffer_and_handle(FLAG_BYTES * len(layers))
    for i, layer in enumerate(layers):
        layer._kda_entry_flag = flags + i * FLAG_BYTES
    _warm_up(layers[-1])
    logger.info(
        "Kimi-K3 KDA entry: all-reduce, AttnRes and in_proj in one launch on %d "
        "layers, 1..%d rows",
        len(layers),
        MAX_ROWS,
    )
    return len(layers)


def _is_kda(layer) -> bool:
    from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention

    return isinstance(layer.self_attn, KimiK3DeltaAttention)


def _warm_up(layer) -> None:
    """One launch of each row range on zeros, on every rank: a kernel that cannot run
    stops the start, not a graph capture."""
    w = layer.self_attn.in_proj_qkvgfab.weight
    for rows in (16, 32, 48):
        x = torch.zeros(rows, K, dtype=w.dtype, device=w.device)
        bank = torch.zeros(rows, BANK_ROWS, K, dtype=w.dtype, device=w.device)
        if run(layer, x, bank, torch.zeros_like(x)) is None:
            raise RuntimeError("KDA entry: the warm-up call was not taken")
    torch.accelerator.synchronize()


def arguments(layer, prefix, bank, partial, work, out) -> tuple[_Entry, Any] | None:
    """The arguments of the launch for this call and the buffer of the normed rows,
    which has to live until the launch is queued. `work`: partial sums and counters.
    None: the call does not fit."""
    rows = partial.shape[0]
    proj, norm = layer.self_attention_res_proj, layer.self_attention_res_norm
    out_norm, blocks = layer.input_layernorm, layer.prev_valid_blocks
    write_idx = layer.block_write_idx if layer.is_block_write_layer else -1
    if blocks > BANK_ROWS or not akr_attnres.fits(
        partial,
        prefix,
        bank,
        proj,
        norm,
        blocks,
        output_norm=out_norm,
        block_write_idx=write_idx,
    ):
        return None
    comm = akr_runtime.attnres_comm
    hidden = torch.empty_like(partial)
    entry = _Entry(
        _Exchange(
            partial.data_ptr(),
            comm.buf_table.data_ptr(),
            comm.counts.data_ptr(),
            prefix.data_ptr(),
            prefix.data_ptr(),
            bank.data_ptr(),
            norm.weight.data_ptr(),
            proj.weight.data_ptr(),
            out_norm.weight.data_ptr(),
            float(norm.variance_epsilon),
            float(out_norm.variance_epsilon),
            comm.rank,
            WORLD,
            prefix.stride(0),
            bank.stride(0),
            bank.stride(1),
            write_idx,
        ),
        hidden.data_ptr(),
        layer.self_attn.in_proj_qkvgfab.weight.data_ptr(),
        work[0].data_ptr(),
        work[1].data_ptr(),
        layer._kda_entry_flag,
        out.data_ptr() if out is not None else None,
        rows,
        blocks,
        out.stride(0) if out is not None else 0,
        SHARE_WAIT,
    )
    return entry, hidden


def run(layer, prefix, bank, partial) -> torch.Tensor | None:
    """The in_proj output [rows, 6288] of a KDA decoder layer. `prefix` += all-reduce of
    `partial`, in place, and the bank row of a block-write layer is written. None:
    nothing was launched."""
    rows = partial.shape[0]
    if not layer._kda_entry_flag or not 0 < rows <= MAX_ROWS or not on():
        return None
    assert _lib is not None and _work is not None
    out = torch.empty((rows, N), dtype=partial.dtype, device=partial.device)
    made = arguments(layer, prefix, bank, partial, _work, out)
    if made is None:
        return None
    entry, _hidden = made
    stream = torch.cuda.current_stream().cuda_stream
    err = _lib.kda_entry(ctypes.byref(entry), stream)
    if err:
        raise RuntimeError(f"kda_entry: HIP error {err}")
    return out
