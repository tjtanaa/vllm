# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load-time move of slow expert layers. CPU only: the kernel's times are given."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import akr_moe, akr_switch
from vllm.models.kimi_k3.amd import expert_placement as ep
from vllm.models.kimi_k3.amd.ops import weight_stream
from vllm.models.kimi_k3.amd.specialized_decode.hooks import SpecializedDecodeMixin


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(ep, "_taken", [])


def _twice(times, noise=0.5):
    return [(t - noise / 2, t + noise / 2) for t in times]


def _params(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter(
            torch.randint(0, 255, shape, dtype=torch.uint8, generator=g),
            requires_grad=False,
        )
        for shape in ((4, 6, 700), (24, 13), (4, 8, 100), (32, 5))
    ]


def test_slowest_layers_go_to_the_fastest_blocks():
    layers = _twice([198, 213, 199, 211, 198, 212])
    pairs, why = ep.plan(layers, _twice([212, 199, 197]))
    assert pairs == [(1, 2), (5, 1)], why  # two fast blocks for three slow layers
    assert ep.plan(layers, _twice([212, 213]))[0] == []
    assert ep.plan(layers, [])[0] == []


@pytest.mark.parametrize(
    "layers,free",
    [
        (_twice([198, 199, 200, 201]), _twice([197, 199])),  # one group
        (_twice([198, 212, 199, 213], noise=5), _twice([198, 212], noise=5)),
        ([], []),
    ],
)
def test_no_move_without_a_clear_difference(layers, free):
    assert ep.plan(layers, free)[0] == []


def test_a_block_whose_two_halves_disagree_stays():
    layers = [*_twice([198, 199, 212, 213]), (199.0, 212.0)]
    free = [*_twice([198]), (198.0, 211.0)]
    assert ep.plan(layers, free)[0] == [(3, 0)]


def test_move_keeps_bytes_shapes_and_parameter_objects():
    params = _params()
    want = [p.data.clone() for p in params]
    block = torch.empty(ep.layer_bytes(params), dtype=torch.uint8)
    ids = [id(p) for p in params]
    assert ep.move(params, block)
    lo, hi = block.data_ptr(), block.data_ptr() + block.nbytes
    for p, w, i in zip(params, want, ids):
        assert id(p) == i and torch.equal(p.data, w)
        assert lo <= p.data_ptr() and p.data_ptr() + p.nbytes <= hi


def test_early_reference_stops_the_move():
    params = _params()
    early = params[2].data  # e.g. a kernel state built before the move
    old = [p.data_ptr() for p in params]
    block = torch.empty(ep.layer_bytes(params), dtype=torch.uint8)
    assert not ep.move(params, block)
    assert [p.data_ptr() for p in params] == old
    del early
    assert ep.move(params, block)


def _moe():
    w13, s13, w2, s2 = _params()
    routed = SimpleNamespace(
        w13_weight=w13, w13_weight_scale=s13, w2_weight=w2, w2_weight_scale=s2
    )
    return SimpleNamespace(
        _akr_moe=True, experts=SimpleNamespace(routed_experts=routed)
    )


def test_early_registration_of_addresses_stops_everything(monkeypatch):
    monkeypatch.setattr(akr_switch, "on", lambda name: True)
    seen = []

    def expert_params(r):
        seen.append(r)
        return []

    monkeypatch.setattr(akr_moe, "expert_params", expert_params)
    ep.addresses_taken("a peer registration")
    ep.place([_moe()])
    assert not seen


@pytest.mark.parametrize("mode,runs", [("1", 0), ("all", 1), ("0", 0)])
def test_without_the_own_expert_kernel_only_on_request(monkeypatch, mode, runs):
    # conc 1 and the P/D roles: VLLM_KIMI_AKR=0 or VLLM_KIMI_AKR_EXPERTS=0
    monkeypatch.setenv("VLLM_KIMI_EXPERT_PLACEMENT", mode)
    monkeypatch.setattr(akr_switch, "on", lambda name: False)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    seen = []

    def params(runner):
        seen.append(runner)
        raise RuntimeError("stop here")

    monkeypatch.setattr(akr_moe, "expert_params", params)
    moe = _moe()
    moe._akr_moe = False
    ep.place([moe])
    assert len(seen) == runs


def test_holders_of_addresses_say_so():
    # A new holder must call `addresses_taken` before it reads an address.
    for f, reads in (
        (akr_moe.prepare, "lib.moe_weights("),
        (weight_stream.WeightStream.__init__, "_peer_addresses("),
        (SpecializedDecodeMixin.build_specialized_decode, "= SpecializedDecode("),
    ):
        src = inspect.getsource(f)
        assert 0 < src.index("addresses_taken(") < src.index(reads)


def test_model_hook_moves_before_anything_else(monkeypatch):
    from vllm.models.kimi_k3.amd import linear

    calls = []
    moe = linear.KimiMoE.__new__(linear.KimiMoE)
    torch.nn.Module.__init__(moe)
    moe._akr_moe = True
    monkeypatch.setattr(moe, "prepare_front_pair", lambda: calls.append("front"))
    note = lambda name: lambda *a, **k: calls.append(name)  # noqa: E731
    monkeypatch.setattr(ep, "place", lambda moes: calls.append(("place", list(moes))))
    monkeypatch.setattr(linear.sequence_parallel, "prepare_mega_local", note("mega"))
    monkeypatch.setattr(linear.akr_target, "setup", note("target"))
    model = SimpleNamespace(modules=lambda: iter([moe]), _akr_setup=note("setup"))
    linear.KimiLinearForCausalLM.process_weights_after_loading(model)
    assert calls == [("place", [moe]), "front", "mega", "setup", "target"]


def test_off_switch_and_failure_leave_the_weights(monkeypatch):
    monkeypatch.setattr(akr_switch, "on", lambda name: True)
    moe = _moe()
    old = [p.data_ptr() for p in akr_moe.expert_params(moe.experts)]

    def boom(runner):
        raise RuntimeError("no kernel")

    monkeypatch.setattr(akr_moe, "expert_params", boom)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    ep.place([moe])  # logged, not raised
    monkeypatch.undo()
    monkeypatch.setenv("VLLM_KIMI_EXPERT_PLACEMENT", "0")
    assert not ep.enabled()
    ep.place([moe])
    assert [p.data_ptr() for p in akr_moe.expert_params(moe.experts)] == old
