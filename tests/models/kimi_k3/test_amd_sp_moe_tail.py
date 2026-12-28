# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE tail of the sequence-parallel prefill, on one rank of a faked group."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and torch.cuda.is_available()),
    reason="The sequence-parallel prefill is only wired up on ROCm",
)

ROWS, VALID, WORLD, RANK = 256, 250, 8, 3
HIDDEN, LATENT, EPS = 512, 1024, 1e-5
COLS = slice(RANK * LATENT // WORLD, (RANK + 1) * LATENT // WORLD)


class UnquantizedLinearMethod:
    @staticmethod
    def apply(layer, x, bias):
        return torch.mm(x, layer.weight.t())


class OtherLinearMethod(UnquantizedLinearMethod):
    pass


class _FakeSP:
    """Collectives of a group whose other ranks hold zeros."""

    world, rank, dev = WORLD, RANK, "cuda"

    def __init__(self, full_ss):
        self.full_ss = full_ss
        self.comm = SimpleNamespace(rs_cols=self._rs_cols, allreduce_vec=self._vec)

    @staticmethod
    def _rs_cols(x, name, ctas, out, ss):
        out.copy_(x[:, COLS])
        ss.copy_(x[:, COLS].float().square().sum(1))

    def _vec(self, x, name, out):
        out.copy_(self.full_ss)

    def on_side(self, fn):
        fn()
        ev = torch.cuda.Event()
        ev.record()
        return ev

    def chunk(self, j, rows):
        return slice(min(j * rows // 2, VALID), min((j + 1) * rows // 2, VALID))

    def rs_pipelined(self, rows, n, produce):
        return torch.cat([produce(j) for j in range(2)])


@pytest.mark.parametrize("inter", [768, 192])
@pytest.mark.parametrize("method", [UnquantizedLinearMethod, OtherLinearMethod])
def test_moe_tail_matches_reference(monkeypatch, inter, method):
    from vllm.models.kimi_k3.amd import sequence_parallel as S

    monkeypatch.setenv("VLLM_K3_SP_ROW_PROJ", "0")

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    down, up, norm = rand(HIDDEN, inter), rand(HIDDEN, LATENT // WORLD), rand(LATENT)
    runner = SimpleNamespace(
        _k3_sp_up_proj=up,
        _k3_sp_norm_weight=norm[COLS],
        routed_output_transform=SimpleNamespace(
            norm=SimpleNamespace(variance_epsilon=EPS)
        ),
    )
    mlp = SimpleNamespace(
        gate_up_proj=lambda x: (x, None),
        act_fn=lambda x: x,
        down_proj=SimpleNamespace(weight=down, quant_method=method()),
    )
    act, lat = rand(VALID, inter), rand(VALID, LATENT)
    sp = _FakeSP(lat.float().square().sum(1))
    moe = SimpleNamespace(shared_experts=mlp)
    ready = [torch.cuda.Event()]
    main = torch.cuda.current_stream()
    for _ in range(2):  # the second call reuses the joined weight
        out = S._moe_tail(
            sp, moe, runner, lat, act, ready, (), ROWS, HIDDEN, VALID, main
        )

    rms = (lat.double().square().mean(1, keepdim=True) + EPS).sqrt()
    normed = (lat.double() / rms * norm.double())[:, COLS]
    want = act.double() @ down.double().t() + normed @ up.double().t()
    error = (out.double() - want).norm() / want.norm()
    assert error < 5e-3

    joined = method is UnquantizedLinearMethod
    assert hasattr(runner, "_k3_sp_tail") == joined
    if joined:  # the slice of up_proj is held once
        storage = runner._k3_sp_tail.untyped_storage().data_ptr()
        assert runner._k3_sp_up_proj.untyped_storage().data_ptr() == storage


def test_kept_tail_matches_reference(monkeypatch):
    """One product on own rows with the kept [down | up] weight, at every step
    size: no stream object takes part."""
    from vllm.models.kimi_k3.amd import sequence_parallel as S

    monkeypatch.setenv("VLLM_K3_SP_ROW_PROJ", "3")
    inter, R = 128, ROWS // WORLD

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    whole, norm = rand(HIDDEN, WORLD * inter + LATENT), rand(LATENT)
    own_act, own_lat = rand(R, WORLD * inter), rand(R, LATENT)
    calls = []

    def rs_chunk(part, name, ctas, j, k, rows, out):
        calls.append("latent")
        out[j * R // k : (j + 1) * R // k] = own_lat[j * R // k : (j + 1) * R // k]

    def cols_chunk(x, name, ctas, j, k, rows, alone):
        calls.append("cols")
        return own_act

    sp = _FakeSP(None)
    sp.comm = SimpleNamespace(
        rs_enter=lambda *a: calls.append("enter"),
        rs_chunk=rs_chunk,
        cols_chunk=cols_chunk,
    )

    def rms_norm(x):
        x = x.float()
        rs = (x.square().mean(1, keepdim=True) + EPS).rsqrt()
        return (x * rs * norm.float()).to(torch.bfloat16)

    runner = SimpleNamespace(
        _k3_sp_kept_tail=whole,
        routed_output_transform=SimpleNamespace(norm=rms_norm),
    )
    mlp = SimpleNamespace(gate_up_proj=lambda x: (x, None), act_fn=lambda x: x)
    out = S._moe_tail(
        sp,
        SimpleNamespace(shared_experts=mlp),
        runner,
        rand(VALID, LATENT),
        rand(VALID, inter),
        [torch.cuda.Event()],
        (),
        ROWS,
        HIDDEN,
        VALID,
        torch.cuda.current_stream(),
    )
    want = torch.cat([own_act, rms_norm(own_lat)], 1).double() @ whole.double().t()
    assert out.shape == (R, HIDDEN)
    assert (out.double() - want).norm() / want.norm() < 5e-3
    assert calls == ["enter", "latent", "latent", "cols", "cols"]


def test_own_tail_matches_the_exchanged_one():
    """With the whole gate_up_proj the shared experts take own rows: the same
    activation, in the column order of the kept down_proj, without an exchange."""
    from vllm.models.kimi_k3.amd import sequence_parallel as S

    inter, R = 128, ROWS // WORLD

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    def act_fn(x):
        gate, up = x.chunk(2, dim=-1)
        return torch.tanh(gate) * up

    # Rank r holds [gate_r; up_r].
    gate_up, whole = (
        rand(WORLD * 2 * inter, HIDDEN),
        rand(HIDDEN, WORLD * inter + LATENT),
    )
    y, own_lat = rand(R, HIDDEN), rand(R, LATENT)
    calls = []

    def rs_chunk(part, name, ctas, j, k, rows, out):
        calls.append("latent")
        out[j * R // k : (j + 1) * R // k] = own_lat[j * R // k : (j + 1) * R // k]

    sp = _FakeSP(None)
    sp.comm = SimpleNamespace(
        rs_enter=lambda *a: calls.append("enter"), rs_chunk=rs_chunk
    )
    runner = SimpleNamespace(routed_output_transform=SimpleNamespace(norm=lambda x: x))
    moe = SimpleNamespace(experts=runner, shared_experts=SimpleNamespace(act_fn=act_fn))
    main = torch.cuda.current_stream()
    lat = rand(VALID, LATENT)
    out = S._moe_tail_own(sp, moe, runner, lat, y, (), ROWS, gate_up, whole, main)
    ranks = [act_fn(y.float() @ w.float().t()) for w in gate_up.chunk(WORLD)]
    want = torch.cat([*ranks, own_lat.float()], 1) @ whole.float().t()
    assert out.shape == (R, HIDDEN)
    assert (out.float() - want).norm() / want.norm() < 1e-2
    assert calls == ["enter", "latent", "latent"]
