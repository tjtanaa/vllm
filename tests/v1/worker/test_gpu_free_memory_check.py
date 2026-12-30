# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_ROCM_MIN_FREE_GIB: the memory check at the end of the warm-up."""

import pytest
import torch

from vllm.v1.worker.gpu import model_runner as mr

GIB = 1 << 30


@pytest.mark.parametrize(
    ("free", "reserved", "ok"),
    [
        (20, 240, True),  # torch may take 10 of the 20 GiB: 10 left
        (12, 240, True),  # exactly 2 left
        (11, 240, False),
        (1, 252, False),  # torch is over its cap already
        (3, 252, True),
    ],
)
def test_counts_what_torch_may_still_take(monkeypatch, free, reserved, ok):
    monkeypatch.setenv("VLLM_ROCM_MIN_FREE_GIB", "2")
    monkeypatch.setattr(mr.current_platform, "is_rocm", lambda: True, raising=False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda: 230 * GIB)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (free * GIB, 500 * GIB)
    )
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda: reserved * GIB)
    # A cap of 250 GiB.
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda: 0.5)
    if ok:
        mr.check_free_memory_after_warmup()
    else:
        with pytest.raises(RuntimeError, match="kv-cache-memory-bytes"):
            mr.check_free_memory_after_warmup()
