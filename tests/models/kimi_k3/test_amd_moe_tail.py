# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latent tail of an MoE layer for a few rows: which calls it takes, what it is given.
The values are checked by the kernel's own test on cards."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import moe_tail

BF16 = torch.bfloat16


@pytest.fixture
def fake(monkeypatch):
    def launch(args, stream):
        calls.append(moe_tail._Args.from_buffer_copy(args._obj))
        return calls.rc

    calls = type("Calls", (list,), {"rc": 0})()
    comm = SimpleNamespace(
        rank=3,
        boxes=torch.zeros(8, dtype=torch.int64),
        counts=torch.zeros(moe_tail.COUNTERS, dtype=torch.int32),
        error=torch.zeros(16, dtype=torch.int32),
    )
    monkeypatch.delenv("VLLM_KIMI_AKR_MOE_TAIL", raising=False)
    monkeypatch.setattr(moe_tail, "_comm", comm)
    monkeypatch.setattr(moe_tail, "_lib", SimpleNamespace(moe_tail=launch))
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=5)
    )
    return calls


def _call(rows, order_type=torch.int32, latent=3584):
    hidden = torch.zeros(rows, 7168, dtype=BF16)
    return dict(
        slots=torch.zeros(rows * 16, latent, dtype=BF16),
        order=torch.zeros(rows * 16, dtype=order_type),
        norm_w=torch.zeros(3584, dtype=BF16),
        up_w=torch.zeros(896, 3584, dtype=BF16),
        shared=hidden.narrow(1, 3 * 896, 896),
        eps=1e-6,
    )


@pytest.mark.parametrize("rows", [1, 8, 16])
def test_run_passes_the_call(fake, rows):
    kw = _call(rows)
    assert moe_tail.run(**kw)
    (a,) = fake
    assert (a.slots, a.order) == (kw["slots"].data_ptr(), kw["order"].data_ptr())
    assert (a.norm_w, a.up_w) == (kw["norm_w"].data_ptr(), kw["up_w"].data_ptr())
    # in place, this rank's columns of the shared output
    assert a.shared == a.out == kw["shared"].data_ptr()
    assert a.shared_stride == a.out_stride == 7168
    assert (a.rank, a.real, a.rows) == (3, 8, rows)
    assert a.eps == pytest.approx(1e-6)


@pytest.mark.parametrize("why", ["switch", "rows", "no setup", "order", "width"])
def test_run_leaves_other_calls(fake, monkeypatch, why):
    kw = _call(8)
    if why == "switch":
        monkeypatch.setenv("VLLM_KIMI_AKR_MOE_TAIL", "0")
    elif why == "rows":
        kw = _call(17)
    elif why == "no setup":
        monkeypatch.setattr(moe_tail, "_comm", None)
    elif why == "order":
        kw = _call(8, order_type=torch.int64)
    elif why == "width":
        kw = _call(8, latent=3072)
    assert not moe_tail.run(**kw)
    assert not fake


def test_launch_error_stops_the_step(fake):
    fake.rc = 98
    with pytest.raises(RuntimeError, match="98"):
        moe_tail.run(**_call(8))


def test_layout_matches_the_source():
    """Struct Tail: 9 pointers, 2 longs, 3 ints, 1 float."""
    assert ctypes.sizeof(moe_tail._Args) == 9 * 8 + 2 * 8 + 4 * 4
