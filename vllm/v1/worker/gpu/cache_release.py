# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Give cached GPU memory back between steps.

Torch keeps the segment of every eager tensor size it has seen until it reaches its
cap. Steps of many shapes fill the cap that way, a CUDA graph capture cannot take
those segments, and a long-lived tensor placed in one keeps it for good.

A release waits for the running step, and the next step allocates its segments again,
on every GPU mapped for all peers. So releases are rare and the usual working set
stays: only once torch holds VLLM_TORCH_CACHE_GROWTH_MIB more than after the start, or
has less than VLLM_TORCH_CACHE_MIN_ROOM_MIB left up to its cap.
"""

import time

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# Steps with requests from one release to the next: at least _IDLE_STEPS if no request
# is left, else _BUSY_STEPS. Steps and not time, so that all ranks do the same.
_IDLE_STEPS = 64
_BUSY_STEPS = 256
# Below this growth a release has nothing worth the next step's allocations.
_MIN_GROWTH = 128 << 20


class CacheRelease:
    """Call `start` once the memory of the start is in place, `step` before a step."""

    def __init__(self) -> None:
        self.growth = envs.VLLM_TORCH_CACHE_GROWTH_MIB << 20
        self.min_room = envs.VLLM_TORCH_CACHE_MIN_ROOM_MIB << 20
        self.cap = float("inf")
        self.base: int | None = None
        self.steps = 0  # with requests, since the last release

    def start(self) -> None:
        if self.growth <= 0 and self.min_room <= 0:
            return
        torch.accelerator.empty_cache()
        if self.min_room > 0:
            total = torch.accelerator.get_memory_info()[1]
            self.cap = torch.cuda.get_per_process_memory_fraction() * total
        self.base = torch.accelerator.memory_reserved()

    def step(self, idle: bool) -> None:
        """`idle`: this step runs no request."""
        if self.base is None:
            return
        if idle:
            look = self.steps >= _IDLE_STEPS
        else:
            look = self.steps > 0 and self.steps % _BUSY_STEPS == 0
            self.steps += 1
        if not look:
            return
        before = torch.accelerator.memory_reserved()
        growth = before - self.base
        too_much = 0 < self.growth < growth
        too_near = growth > _MIN_GROWTH and self.cap - before < self.min_room
        if not (too_much or too_near):
            return
        self.steps = 0 if idle else 1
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
