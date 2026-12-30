# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu_worker import Worker

GIB = 1 << 30


def _segment(pool, *blocks):
    return dict(
        segment_pool_id=pool,
        blocks=[dict(state=state, size=int(size * GIB)) for state, size in blocks],
    )


def test_gpu_memory_report(monkeypatch) -> None:
    snapshot = [
        _segment((0, 0), ("inactive", 1.5), ("active_allocated", 4), ("inactive", 0.5)),
        _segment((0, 0), ("inactive", 0.25)),
        _segment((0, 1), ("inactive", 3), ("active_allocated", 7)),
    ]
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda: 11 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: snapshot)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (9 * GIB, 40 * GIB)
    )
    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda: 16 * GIB)
    monkeypatch.setattr(torch.accelerator, "max_memory_reserved", lambda: 17 * GIB)
    monkeypatch.setattr(torch.accelerator, "max_memory_allocated", lambda: 14 * GIB)
    monkeypatch.setattr(
        torch.accelerator, "memory_stats", lambda: {"num_alloc_retries": 2}
    )
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda: 0.5)
    report = Worker.gpu_memory_report(SimpleNamespace(rank=3))  # type: ignore[arg-type]
    assert report == pytest.approx(
        dict(
            rank=3,
            reserved=16,
            peak_reserved=17,
            live=11,
            room=4,
            largest_free_piece=1.5,
            free_pieces=2.25,
            graph_free_pieces=3,
            device_free=9,
            peak_live=14,
            alloc_retries=2,
        )
    )
