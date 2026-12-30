# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The latent tail of a Kimi-K3 MoE layer for a few rows (moe_tail.cu): 16-slot sum, TP
all-reduce, RMSNorm and up projection in one launch, with the same bits as
`allreduce_slots_rmsnorm_up_proj` of amd-kernels. The data in the mailboxes say
themselves that they are there, so no flag and no acknowledgement is waited for.

It takes calls of 1 to `MAX_ROWS` rows; `run` returns False for any other call with
nothing launched, and the caller launches the kernel of amd-kernels. Both have their own
mailboxes and call counters, so they may follow each other in any order, as long as all
ranks make the same calls.

Built with hipcc at load, once a node. The ranks agree on the result: one rank without a
build turns it off on all. Off switch: VLLM_KIMI_AKR_MOE_TAIL=0. A hot swap can turn it
off and on again by replacing `on`.
"""

import ctypes
import logging
import os

import torch
import torch.distributed as dist

from vllm.models.kimi_k3.amd import kda_in_core
from vllm.models.kimi_k3.amd.kda_entry import _agree

logger = logging.getLogger(__name__)
MAX_ROWS, SLOTS, LATENT, COLUMNS, WORLD = 16, 16, 3584, 896, 8
COUNTERS = 128  # call numbers of 16 row and 56 product workgroups
SOURCE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "moe_tail.cu")
_lib: ctypes.CDLL | None = None
_comm: "_Comm | None" = None


class _Args(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_void_p) for n in ["boxes", "counts", "error", "slots", "order"]]
        + [(n, ctypes.c_void_p) for n in ["norm_w", "up_w", "shared", "out"]]
        + [("shared_stride", ctypes.c_long), ("out_stride", ctypes.c_long)]
        + [(n, ctypes.c_int) for n in ["rank", "real", "rows"]]
        + [("eps", ctypes.c_float)]
    )


class _Comm:
    """This rank's mailboxes in uncached memory (all bits set = empty), mapped on every
    peer, and its call numbers. A collective."""

    def __init__(self, rank: int, group, device: torch.device, nbytes: int) -> None:
        from amd_kernels.common import hip_runtime
        from amd_kernels.norm.allreduce_attnres_rmsnorm_h7168_ranks8 import host

        self.rank = rank
        box, handle = hip_runtime.allocate_shared_buffer_and_handle(nbytes)
        pointer = host._DevicePointer(box, nbytes)
        torch.as_tensor(pointer, device=device).fill_(255)
        torch.accelerator.synchronize()
        handles: list = [None] * WORLD
        dist.all_gather_object(handles, handle, group=group)
        boxes = [
            box if r == rank else hip_runtime.open_mem_handle(h)
            for r, h in enumerate(handles)
        ]
        self.boxes = torch.tensor(boxes, dtype=torch.int64, device=device)
        self.counts = torch.zeros(COUNTERS, dtype=torch.int32, device=device)
        # written by a build with a wait limit (tests) only
        self.error = torch.zeros(16, dtype=torch.int32, device=device)
        torch.accelerator.synchronize()
        dist.barrier(group=group)


def on() -> bool:
    """The switch, read at every call: a graph keeps what it was captured with."""
    return os.environ.get("VLLM_KIMI_AKR_MOE_TAIL", "1") != "0"


def _build() -> bool:
    """Build or load the extension."""
    global _lib
    try:
        _lib = kda_in_core.load(SOURCE, "-std=c++20", "-ffp-contract=off")
        _lib.moe_tail_bytes.restype = ctypes.c_long
        _lib.moe_tail.argtypes = [ctypes.POINTER(_Args), ctypes.c_void_p]
        _lib.moe_tail.restype = ctypes.c_int
    except Exception as err:
        _lib = None
        logger.warning("Kimi-K3 MoE tail for a few rows: no build: %r", err)
    return _lib is not None


def _fits(norm_w: torch.Tensor, up_w: torch.Tensor) -> bool:
    return (
        tuple(norm_w.shape) == (LATENT,)
        and tuple(up_w.shape) == (COLUMNS, LATENT)
        and up_w.is_contiguous()
        and norm_w.dtype == up_w.dtype == torch.bfloat16
    )


def setup(norm_w: torch.Tensor, up_w: torch.Tensor, eps: float) -> bool:
    """Mailboxes and one launch of each form, before the graph capture; whether `run`
    takes calls. A TP collective: every rank, same order."""
    global _comm
    from vllm.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    # the switch and the shapes are the same on every rank
    if not on() or tp.world_size != WORLD or not _fits(norm_w, up_w):
        return False
    if not _agree(_build(), tp.cpu_group):
        return False
    assert _lib is not None
    if _comm is None:
        _comm = _Comm(
            tp.rank_in_group, tp.cpu_group, up_w.device, _lib.moe_tail_bytes()
        )
    for rows in (8, MAX_ROWS):
        zeros = lambda *s: torch.zeros(s, dtype=up_w.dtype, device=up_w.device)  # noqa: E731
        order = torch.zeros(rows * SLOTS, dtype=torch.int32, device=up_w.device)
        shared = zeros(rows, COLUMNS)
        if not run(zeros(rows * SLOTS, LATENT), order, norm_w, up_w, shared, eps):
            raise RuntimeError("MoE tail: the warm-up call was not taken")
    torch.accelerator.synchronize()
    logger.info("Kimi-K3 MoE tail: data that mark themselves, 1..%d rows", MAX_ROWS)
    return True


def run(slots, order, norm_w, up_w, shared, eps: float) -> bool:
    """Shared += rmsnorm(all-reduce(16-slot sum)) @ up_w^T for this rank's columns.
    `slots`: the experts' slot buffer, `order`: its row of each (token, slot). False:
    nothing was launched."""
    rows = shared.shape[0]
    if _comm is None or _lib is None or not 0 < rows <= MAX_ROWS or not on():
        return False
    if (
        not _fits(norm_w, up_w)
        or shared.shape[1] != COLUMNS
        or slots.shape[-1] != LATENT
        or order.numel() != rows * SLOTS
        or order.dtype != torch.int32
        or not (slots.is_contiguous() and order.is_contiguous())
        or not slots.dtype == shared.dtype == torch.bfloat16
        or shared.stride(1) != 1
        or shared.stride(0) % 4
    ):
        return False
    args = _Args(
        _comm.boxes.data_ptr(),
        _comm.counts.data_ptr(),
        _comm.error.data_ptr(),
        slots.data_ptr(),
        order.data_ptr(),
        norm_w.data_ptr(),
        up_w.data_ptr(),
        shared.data_ptr(),
        shared.data_ptr(),
        shared.stride(0),
        shared.stride(0),
        _comm.rank,
        WORLD,
        rows,
        eps,
    )
    stream = torch.cuda.current_stream().cuda_stream
    err = _lib.moe_tail(ctypes.byref(args), stream)
    if err:
        raise RuntimeError(f"moe_tail: HIP error {err}")
    return True
