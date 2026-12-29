# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One buffer for the two largest scratch tensors of a sparse prefill layer.

The key search's logits (up to 2 GiB) are dead once the top-k has run; only then the
layer gathers the KV rows of its requests (656 bytes a context token), which are dead
once its attention has run. As separate allocations each splits the block that the
other one left, and a step needs both sizes and the pieces between them.

A tensor is handed out only if no tensor of the earlier use is left (the storage's
reference count) and only on the stream that made the buffer, where kernels run in
the order of their launch. It is never handed out while a CUDA graph records, so no
graph holds its address. In every other case the caller allocates as without it.
"""

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


class PrefillScratch:
    def __init__(self, size: int, device: torch.device, debug: bool = False):
        self.debug = debug
        self.stream = torch.cuda.current_stream() if device.type == "cuda" else None
        self.buf = torch.empty(size, dtype=torch.uint8, device=device)
        self.idle = self._references()
        self.served = {"logits": 0, "kv": 0}

    def _references(self) -> int:
        return torch._C._storage_Use_Count(self.buf.untyped_storage()._cdata)

    def _free(self) -> bool:
        if self.stream is not None and (
            torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream() != self.stream
        ):
            return False
        if self._references() == self.idle:
            return True
        logger.warning_once(
            "Kimi-K3 prefill scratch: still in use, allocating beside it."
        )
        return False

    def _hand_out(self, use: str, shape: tuple[int, int], dtype) -> torch.Tensor:
        if self.debug:
            # A kernel that still reads the earlier use now reads NaN / row -1.
            self.buf.fill_(0xFF)
        self.served[use] += 1
        size = shape[0] * shape[1] * dtype.itemsize
        return self.buf[:size].view(dtype).view(shape)

    def logits(self, rows: int, width: int, min_rows: int) -> torch.Tensor | None:
        """[rows, width] fp32, or fewer rows (at least min_rows) if they do not fit."""
        fit = self.buf.numel() // (4 * width)
        if fit < rows:
            rows = fit // 8 * 8  # whole workgroups of the scorer
            if rows < min_rows:
                return None
        if not self._free():
            return None
        return self._hand_out("logits", (rows, width), torch.float32)

    def kv(self, rows: int, width: int, dtype: torch.dtype) -> torch.Tensor | None:
        """[rows, width]; the buffer grows if this is larger."""
        if not rows or not self._free():
            return None
        size = rows * width * dtype.itemsize
        if size > self.buf.numel() and not self._grow(size):
            return None
        return self._hand_out("kv", (rows, width), dtype)

    def _grow(self, size: int) -> bool:
        """The old buffer goes first: beside it the larger one might not fit."""
        old, device = self.buf.numel(), self.buf.device
        self.buf = self.buf.new_empty(0)
        try:
            self.buf = torch.empty(size, dtype=torch.uint8, device=device)
        except torch.OutOfMemoryError:
            self.buf = torch.empty(old, dtype=torch.uint8, device=device)
            return False
        logger.info(
            "Kimi-K3 prefill scratch: %.2f GiB instead of %.2f.",
            size / 2**30,
            old / 2**30,
        )
        return True


def create(device: torch.device) -> PrefillScratch | None:
    # With fp8 KV the logits come from the workspace that is reserved at start.
    if not envs.VLLM_K3_SP_PREFILL_SCRATCH_MIB or envs.VLLM_ROCM_MLA_FP8_KV:
        return None
    return PrefillScratch(
        envs.VLLM_K3_SP_PREFILL_SCRATCH_MIB << 20,
        device,
        debug=envs.VLLM_K3_SP_PREFILL_SCRATCH_DEBUG,
    )


def current() -> PrefillScratch | None:
    """The buffer of this rank's sequence-parallel prefill, if it runs with one."""
    if not envs.VLLM_K3_SP_PREFILL_SCRATCH_MIB:
        return None
    from vllm.models.kimi_k3.amd import sequence_parallel

    return getattr(sequence_parallel._state, "scratch", None)


def gather_rows(group, rows: torch.Tensor) -> torch.Tensor:
    """group.all_gather(rows, dim=0), into the shared buffer if there is one."""
    scratch = current()
    out = None
    if scratch is not None and group.world_size > 1:
        out = scratch.kv(group.world_size * rows.shape[0], rows.shape[1], rows.dtype)
    if out is None:
        return group.all_gather(rows, dim=0)
    # Same transport as without `out`: it follows from the shape alone, and ranks
    # with and without a free buffer must agree on it.
    return group.device_communicator.all_gather(rows, dim=0, out=out)
