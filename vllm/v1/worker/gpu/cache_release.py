# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Give cached GPU memory back between steps (VLLM_TORCH_CACHE_GROWTH_MIB).

Torch keeps the segment of every eager tensor size it has seen until it reaches its
cap. Steps of many shapes fill the cap that way, a CUDA graph capture cannot take
those segments, and a long-lived tensor placed in one keeps it for good.
"""

import time

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# A release waits for the device and the next step allocates again. Counted in steps
# and not in time, so that all ranks release before the same one.
_BUSY_STEPS = 256


class CacheRelease:
    """Call `start` once the memory of the start is in place, `step` before a step."""

    def __init__(self) -> None:
        self.limit = envs.VLLM_TORCH_CACHE_GROWTH_MIB << 20
        self.base: int | None = None
        self.steps = 0  # with requests, since the last look at the memory

    def start(self) -> None:
        if self.limit <= 0:
            return
        torch.accelerator.empty_cache()
        self.base = torch.accelerator.memory_reserved()

    def step(self, idle: bool) -> None:
        """`idle`: this step runs no request."""
        if self.base is None:
            return
        wanted = self.steps > 0 if idle else self.steps >= _BUSY_STEPS
        if not wanted:
            self.steps += not idle
            return
        self.steps = 0 if idle else 1
        before = torch.accelerator.memory_reserved()
        if before - self.base <= self.limit:
            return
        begin = time.monotonic()
        # Copies outside torch's streams may still write into freed blocks; the
        # kernels that wait for them run on these streams.
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
        after = torch.accelerator.memory_reserved()
        logger.info(
            "Gave %.2f GiB of cached memory back in %.1f ms (%s); torch holds %.2f "
            "GiB more than after the start.",
            (before - after) / 2**30,
            (time.monotonic() - begin) * 1e3,
            "idle" if idle else "busy",
            (after - self.base) / 2**30,
        )
