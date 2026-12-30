# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_ROCM_COUNT_VRAM_IN_USE: free memory without the runtime's rounding."""

import pytest
import torch

from vllm.v1.worker.gpu import device_memory
from vllm.v1.worker.gpu import model_runner as mr

GIB = 1 << 30


@pytest.fixture
def vram_used(monkeypatch, tmp_path):
    file = tmp_path / "mem_info_vram_used"
    monkeypatch.setattr(device_memory, "_vram_used_file", lambda: str(file))
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (20 * GIB, 100 * GIB)
    )
    monkeypatch.setenv("VLLM_ROCM_COUNT_VRAM_IN_USE", "1")
    return file


@pytest.mark.parametrize(
    ("used", "free"),
    [
        (79, 21),
        (80, 20),
        (81, 20),  # more in use than the runtime knows: not a rounding
        (50, 20),  # the file of another device
    ],
)
def test_free_memory(vram_used, used, free):
    vram_used.write_text(f"{used * GIB}\n")
    assert device_memory.mem_get_info() == (free * GIB, 100 * GIB)


def test_no_file(vram_used):
    assert device_memory.mem_get_info() == (20 * GIB, 100 * GIB)


@pytest.mark.parametrize(("switch", "cap"), [("0", 82), ("1", 83)])
def test_the_cap_of_torch(monkeypatch, vram_used, switch, cap):
    vram_used.write_text(str(79 * GIB))
    monkeypatch.setenv("VLLM_ROCM_COUNT_VRAM_IN_USE", switch)
    monkeypatch.setenv("VLLM_ROCM_MEM_HEADROOM_GIB", "8")
    monkeypatch.setattr(mr.current_platform, "is_rocm", lambda: True, raising=False)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda: 60 * GIB)
    monkeypatch.setattr(torch.accelerator, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda: 70 * GIB)
    caps: list[float] = []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", caps.append)
    mr._cap_allocator_headroom()
    assert caps == pytest.approx([cap / 100])
