# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The three-launch expert sort against AITER's: the same outputs, bit for bit."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd.ops import moe_sort as ms
from vllm.platforms import current_platform

E, K, L = 896, 16, 3584
rocm_gpu = pytest.mark.skipif(
    not (current_platform.is_rocm() and torch.cuda.is_available()),
    reason="Needs a ROCm GPU",
)


def _routing(T, hot=0, spread=1.0):
    g = -torch.log(-torch.log(torch.rand(T, E, device="cuda")))
    g += spread * torch.randn(E, device="cuda")
    g[:, :hot] += 100  # experts that every token takes
    ids = torch.topk(g, K)[1].to(torch.int32)
    return ids, torch.rand(T, K, device="cuda")


@rocm_gpu
@pytest.mark.parametrize("aux", [False, "opus"])
@pytest.mark.parametrize("block", [16, 32, 64, 128, 256])
@pytest.mark.parametrize(
    ("T", "hot"), [(1024, 0), (1025, 1), (3000, 4), (7168, 0), (9216, 16), (16384, 1)]
)
def test_same_sort_as_aiter(T, hot, block, aux):
    from aiter.fused_moe import moe_sorting

    ids, w = _routing(T, hot)
    kw = {"accumulate": False, "output_aux": aux}
    want = moe_sorting(ids, w, E, L, torch.bfloat16, block, **kw)
    got = ms.moe_sort(ids, w, E, block, aux == "opus")
    n = int(want[3][0])
    assert torch.equal(got[3], want[3])
    assert torch.equal(got[0][:n], want[0][:n])
    assert torch.equal(got[1][:n], want[1][:n])
    assert torch.equal(got[2][: n // block], want[2][: n // block])
    assert [x.shape for x in got[:4]] == [x.shape for x in want[:4]]
    assert len(got) == (6 if aux else 4)
    if aux:
        assert torch.equal(got[4][:n], want[5][:n])
        assert torch.equal(got[5], want[6])


@rocm_gpu
@pytest.mark.parametrize("T", [3000, 7168, 9216])
def test_scales_in_tile_order(T):
    ids, w = _routing(T)
    rows, _, _, valid = ms.moe_sort(ids, w, E, 64)
    scale = torch.randint(1, 250, (T, L // 32), device="cuda", dtype=torch.uint8)
    got = ms.sort_scales(scale, rows, valid, T)
    n = int(valid[0])
    tok = rows[:n].long() & 0xFFFFFF
    want = torch.where((tok < T)[:, None], scale[tok.clamp(max=T - 1)], 0)
    want = want.view(-1, 2, 16, L // 256, 2, 4).permute(0, 3, 5, 2, 4, 1)
    assert torch.equal(got[:n].reshape(-1), want.reshape(-1).to(torch.uint8))


@pytest.mark.parametrize("switch", ["0", "1"])
def test_switch_and_fallback(monkeypatch, switch):
    monkeypatch.setenv("VLLM_K3_SP_MOE_SORT", switch)
    fm = SimpleNamespace(
        _moe_sorting_impl=lambda *a, **k: "stock",
        mxfp4_moe_sort_fwd=lambda *a, **k: "stock",
    )
    aiter = ModuleType("aiter")
    monkeypatch.setattr(aiter, "fused_moe", fm, raising=False)
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setattr(ms, "moe_sort", lambda *a: ("own",) * (6 if a[4] else 4))
    monkeypatch.setattr(ms, "sort_scales", lambda *a: "own")
    stock = fm._moe_sorting_impl

    def call(T, **kw):
        ids = torch.zeros(T, K, dtype=torch.int32)
        kw = {"accumulate": False, **kw}
        w = torch.zeros(T, K)
        out = fm._moe_sorting_impl(ids, w, E, L, torch.bfloat16, 64, **kw)
        return "stock" if out == "stock" else out[0]

    with ms.prefill_sort():
        own = "own" if switch == "1" else "stock"
        assert call(2048) == own
        assert call(512) == "stock"
        assert call(2048, accumulate=True) == "stock"
        assert call(2048, num_local_tokens=1) == "stock"
        # What AITER's MXFP4 second product asks for: also the two tables.
        assert call(2048, output_aux="opus") == own
        assert call(2048, output_aux=True) == "stock"
        assert call(2048, output=torch.zeros(1)) == "stock"
        scale = torch.zeros(2048, L // 32, dtype=torch.uint8)
        ids = torch.zeros(64, dtype=torch.int32)
        assert fm.mxfp4_moe_sort_fwd(scale, ids, None, 2048, L) == own
        assert fm.mxfp4_moe_sort_fwd(scale[:8], ids, None, 8, L) == "stock"
    assert fm._moe_sorting_impl is stock
