# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which form of the one-launch MoE front runs at 16 rows or fewer, and with which
buffers: the kernels keep their call tags there, so two forms must never share them."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import akr_moe_front as amf

THIRD_PARTY = "vllm.models.kimi_k3.amd.ops.third_party.moe_front"
ROWS = [1, 4, 6, 16, 17, 32, 96, 98, 112]


@pytest.fixture
def launches(monkeypatch):
    """The launches of the split form, as (rows, low, inside, act rows, buffers)."""
    split = SimpleNamespace(wide_shared_max=lambda world: 256, WIDE_WORKSPACE=8)
    frk = SimpleNamespace(TILES=56, CNT_STRIDE=128, partial_bytes=lambda mt, ks: 8)
    monkeypatch.setitem(sys.modules, f"{THIRD_PARTY}.split", split)
    monkeypatch.setitem(sys.modules, f"{THIRD_PARTY}.frk", frk)
    router = SimpleNamespace(WORKSPACE_WORDS=8)
    monkeypatch.setattr(amf, "_kernels", lambda: (None, router))
    for name in ("DOWN_IN_FRONT", "DOWN_LOW"):
        monkeypatch.delenv(f"VLLM_KIMI_AKR_MOE_SHARED_{name}", raising=False)
    monkeypatch.delenv("VLLM_KIMI_AKR_MOE_FRONT_LOW", raising=False)
    calls = []

    def launch(comm, x, *args):
        act, _, shared, ws, low = args[-5:]
        calls.append((x.shape[0], low, shared is not None, act.shape[0], ws))

    monkeypatch.setattr(amf, "_launch_split", launch)
    return calls


class _Down:
    def __init__(self):
        self.weight, self.calls = SimpleNamespace(data=None), 0

    def __call__(self, act):
        self.calls += 1
        return act.new_zeros(act.shape[0], amf.HIDDEN), None


def _moe():
    w = SimpleNamespace(data=None)
    return SimpleNamespace(
        gate=SimpleNamespace(weight=w, e_score_correction_bias=w),
        experts=SimpleNamespace(routed_input_transform=SimpleNamespace(weight=w)),
        shared_experts=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=w), down_proj=_Down()
        ),
    )


def _front(world=8):
    return amf.Front(SimpleNamespace(world=world), ROWS, torch.device("cpu"))


def _run(front, moe, m):
    out = front(moe, torch.zeros(m, amf.HIDDEN, dtype=torch.bfloat16), {})[2]
    assert out.shape == (m, amf.HIDDEN)


@pytest.mark.parametrize("m", ROWS)
@pytest.mark.parametrize("on", [True, False])
def test_shared_down_projection_runs_once(launches, monkeypatch, m, on):
    if not on:
        monkeypatch.setenv("VLLM_KIMI_AKR_MOE_SHARED_DOWN_LOW", "0")
    front, moe = _front(), _moe()
    _run(front, moe, m)
    inside = m <= 98 and (on or m >= 17)
    rows, low, got, act_rows, _ = launches.pop()
    assert (rows, low, got) == (m, m <= 96, inside)
    # inside, the activations are in the tile layout of the product
    assert act_rows == ((m + 15) // 16 * 16 if inside else m)
    assert moe.shared_experts.down_proj.calls == (not inside)


@pytest.mark.parametrize(
    "world, env",
    [
        (4, {}),
        (8, {"MOE_FRONT_LOW": "0"}),
        (8, {"MOE_SHARED_DOWN_IN_FRONT": "0"}),
    ],
)
def test_only_the_low_form_takes_it(launches, monkeypatch, world, env):
    for name, value in env.items():
        monkeypatch.setenv(f"VLLM_KIMI_AKR_{name}", value)
    front, moe = _front(world), _moe()
    _run(front, moe, 6)
    assert not launches[0][2]
    assert moe.shared_experts.down_proj.calls == 1


def test_hot_swap_and_back(launches, monkeypatch):
    """Each form keeps its own tags over a swap; row counts of one form share them."""
    front, moe = _front(), _moe()
    _run(front, moe, 6)
    _run(front, moe, 4)
    with monkeypatch.context() as swap:
        swap.setattr(amf, "shared_down_low_on", lambda: False)
        _run(front, moe, 6)
        _run(front, moe, 17)
    _run(front, moe, 6)
    assert [c[2] for c in launches] == [True, True, False, True, True]
    slabs, flags, sort = zip(*(c[4][2:5] for c in launches))
    for tagged in (slabs, flags):
        assert tagged[0] is tagged[1] is tagged[4]
        assert len({id(t) for t in (tagged[0], tagged[2], tagged[3])}) == 3
    assert sort[0] is sort[4]
    assert len({id(t) for t in sort}) == 4
