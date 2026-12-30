# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 attention end as one launch (oproj_exchange.cu): the BF16 o_proj product and
the fused TP all-reduce + AttnRes + norm behind it (`akr_attnres`). The product stores
its columns straight into the mailboxes of the ranks that sum them, and the bank is
scored and mixed while the product runs.

It takes calls of 1 to `MAX_ROWS` rows; any other call returns None with nothing
launched, and the layer runs the two launches as before. The exchange is the one of
amd-kernels: same mailboxes, call counter, order and wait, so both forms may follow each
other. The product rounds like the GEMM it replaces but sums in another order; for equal
products the prefix has the same bits, and the normed hidden states may differ by one
BF16 ulp.

Built with hipcc at load, once a node. The ranks agree on the result: one rank without a
build turns it off on all. Off switch: VLLM_KIMI_AKR_OPROJ_EXCHANGE=0. A hot swap can
turn it off and on again by replacing `on`.
"""

import contextlib
import ctypes
import logging
import os

import torch

from vllm.models.kimi_k3.amd import akr_attnres, akr_runtime, kda_in_core
from vllm.models.kimi_k3.amd.kda_entry import BANK_ROWS, WORLD, _agree, _Exchange

logger = logging.getLogger(__name__)
# At 64 rows the two launches are as fast.
MAX_ROWS, N, K = 56, 7168, 1536
OWN_BYTES = MAX_ROWS * N // WORLD * 2
SOURCE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "oproj_exchange.cu")
_lib: ctypes.CDLL | None = None
# This rank's own slice of the partial sum, a mailbox like the peers' (BF16, 0xff bytes
# = empty), and behind it 256 bytes for the error word of a build with a wait limit.
_own = 0


class _Args(ctypes.Structure):
    _fields_ = (
        [("exchange", _Exchange)]
        + [(n, ctypes.c_void_p) for n in ["x", "w", "partial", "hidden", "flag"]]
        + [("x_stride", ctypes.c_long), ("rows", ctypes.c_int)]
        + [("blocks", ctypes.c_int)]
    )


def on() -> bool:
    """The switch, read at every call: a graph keeps what it was captured with."""
    return os.environ.get("VLLM_KIMI_AKR_OPROJ_EXCHANGE", "1") != "0"


def _fits(layer) -> bool:
    w = getattr(layer.self_attn.o_proj, "weight", None)
    return (
        w is not None
        and tuple(w.shape) == (N, K)
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and layer.self_attn.o_proj.bias is None
    )


def _build(rows: int) -> bool:
    """Build or load the extension for mailboxes of `rows` rows."""
    global _lib
    try:
        _lib = kda_in_core.load(SOURCE, f"-DMAXR={rows}")
        _lib.oproj_exchange.argtypes = [ctypes.POINTER(_Args), ctypes.c_void_p]
        _lib.oproj_exchange.restype = ctypes.c_int
    except Exception as err:
        _lib = None
        logger.warning("Kimi-K3 o_proj and exchange in one launch: no build: %r", err)
    return _lib is not None


def setup(layers) -> int:
    """Prepare the layers whose o_proj returns a TP partial; the number of them. A TP
    collective: every rank, same order. Call it after `akr_runtime.init_comms` and after
    the deferral flags of the layers are set."""
    global _own
    comm = akr_runtime.attnres_comm
    for layer in layers:
        layer._oproj_exchange = False
    layers = [x for x in layers if x._akr_attn_deferred]
    # the shapes are the same on every rank
    if not on() or comm is None or not layers or not all(map(_fits, layers)):
        return 0
    from amd_kernels.common.hip_runtime import allocate_shared_buffer_and_handle
    from amd_kernels.norm.allreduce_attnres_rmsnorm_h7168_ranks8 import host, kernel

    from vllm.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    ok = tp.world_size == WORLD
    if not _agree(ok and _build(kernel.MAX_ROWS), tp.cpu_group):
        return 0
    if not _own:
        device = layers[0].self_attn.o_proj.weight.device
        _own, _ = allocate_shared_buffer_and_handle(OWN_BYTES + 256)
        pointer = host._DevicePointer(_own, OWN_BYTES + 256)
        area = torch.as_tensor(pointer, device=device)
        area[:OWN_BYTES].fill_(255)
        area[OWN_BYTES:].zero_()
        torch.accelerator.synchronize()
    for layer in layers:
        layer._oproj_exchange = True
    _warm_up(layers[-1])
    logger.info(
        "Kimi-K3 attention end: o_proj, all-reduce and AttnRes in one launch on %d "
        "layers, 1..%d rows",
        len(layers),
        MAX_ROWS,
    )
    return len(layers)


def _warm_up(layer) -> None:
    """One launch of each row range on zeros, on every rank: a kernel that cannot run
    stops the start, not a graph capture."""
    w = layer.self_attn.o_proj.weight
    for rows in (16, 32, 48, 56):
        x = torch.zeros(rows, K, dtype=w.dtype, device=w.device)
        prefix = torch.zeros(rows, N, dtype=w.dtype, device=w.device)
        bank = torch.zeros(rows, BANK_ROWS, N, dtype=w.dtype, device=w.device)
        if run(layer, x, prefix, bank, 1) is None:
            raise RuntimeError("o_proj exchange: the warm-up call was not taken")
    torch.accelerator.synchronize()


def takes(layer, bank) -> bool:
    """Whether to hold back o_proj for `run` in a step of the bank's rows. Not when
    somebody else replaced it."""
    return (
        getattr(layer, "_oproj_exchange", False)
        and 0 < bank.shape[0] <= MAX_ROWS
        and on()
        and "forward" not in vars(layer.self_attn.o_proj)
    )


@contextlib.contextmanager
def held_back(o_proj):
    """Inside, o_proj returns its input."""
    o_proj.forward = lambda x: (x, None)
    try:
        yield
    finally:
        del o_proj.forward


def run(layer, x, prefix, bank, blocks) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(hidden, prefix) = AttnRes(prefix + all-reduce(o_proj(x))) before the MLP.
    `prefix` is updated in place; None: the new prefix is the reduced sum. None:
    nothing was launched."""
    rows = x.shape[0]
    proj, norm = layer.mlp_res_proj, layer.mlp_res_norm
    out_norm = layer.post_attention_layernorm
    if tuple(x.shape) != (rows, K) or x.dtype != torch.bfloat16 or x.stride(1) != 1:
        return None
    hidden = torch.empty((rows, N), dtype=x.dtype, device=x.device)
    if blocks > BANK_ROWS or not akr_attnres.fits(
        hidden, prefix, bank, proj, norm, blocks, output_norm=out_norm
    ):
        return None
    assert _lib is not None and _own
    comm = akr_runtime.attnres_comm
    new = torch.empty_like(hidden) if prefix is None else prefix
    args = _Args(
        _Exchange(
            _own,
            comm.buf_table.data_ptr(),
            comm.counts.data_ptr(),
            None if prefix is None else prefix.data_ptr(),
            new.data_ptr(),
            bank.data_ptr(),
            norm.weight.data_ptr(),
            proj.weight.data_ptr(),
            out_norm.weight.data_ptr(),
            float(norm.variance_epsilon),
            float(out_norm.variance_epsilon),
            comm.rank,
            WORLD,
            new.stride(0),
            bank.stride(0),
            bank.stride(1),
            -1,
        ),
        x.data_ptr(),
        layer.self_attn.o_proj.weight.data_ptr(),
        None,
        hidden.data_ptr(),
        _own + OWN_BYTES,
        x.stride(0),
        rows,
        blocks,
    )
    stream = torch.cuda.current_stream().cuda_stream
    err = _lib.oproj_exchange(ctypes.byref(args), stream)
    if err:
        raise RuntimeError(f"oproj_exchange: HIP error {err}")
    return hidden, new
