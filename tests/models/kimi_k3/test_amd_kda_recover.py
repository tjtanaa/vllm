# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RecoverSSM verify steps of a KDA layer: own kernels against the stock ones."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import kda_recover
from vllm.platforms import current_platform

pytest.importorskip("amd_kernels")

H, D, W, SLOTS = 12, 128, 4, 97
BF16 = torch.bfloat16


@pytest.fixture(scope="module")
def device():
    if not current_platform.is_rocm() or not torch.cuda.is_available():
        pytest.skip("needs a ROCm GPU")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950() or not kda_recover._build():
        pytest.skip("needs gfx950 and hipcc")
    torch.manual_seed(0)
    return torch.device("cuda", 0)


def _randn(device, *shape, k=1.0, dtype=torch.float32):
    return (torch.randn(*shape, device=device) * k).to(dtype)


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.mark.parametrize("rows", [113, 128, 160, 192, 240, 256, 300, 384])
def test_in_proj_rounds_once(device, rows):
    w = _randn(device, kda_recover.N, kda_recover.K, k=0.02, dtype=BF16)
    layer = SimpleNamespace(in_proj_qkvgfab=SimpleNamespace(weight=w))
    x = _randn(device, rows, kda_recover.K, dtype=BF16)
    out = kda_recover.in_proj(layer, x)
    ref = (x.double() @ w.double().t()).float()
    assert _rel(out, ref) < 1.02 * _rel(ref.to(BF16), ref)


@pytest.mark.parametrize("rows", [1, 112, 385])
def test_in_proj_leaves_other_sizes(device, rows):
    assert kda_recover.in_proj(None, _randn(device, rows, 8, dtype=BF16)) is None


@pytest.mark.parametrize("requests", [1, 30, 60, 96])
@pytest.mark.parametrize("token_major", [False, True])
def test_core_matches_three_launches(device, requests, token_major):
    from amd_kernels.attention.kda_common import kda_verify_rmsnorm

    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.models.kimi_k3.amd.ops.kda_fb_gemm import kda_fb_gemm

    n, rows = requests, requests * W
    f_b = _randn(device, H * D, D, k=0.1, dtype=BF16)
    conv = _randn(device, 3 * H * D, W, k=0.5)
    a_log, bias = _randn(device, H, k=0.3), _randn(device, H * D)
    norm = (1 + _randn(device, D, k=0.1)).to(BF16)
    state = _randn(device, SLOTS, H, D, D, k=0.05)
    shape = (SLOTS, W + 2, 3 * H * D) if token_major else (SLOTS, 3 * H * D, W + 2)
    hist = _randn(device, *shape, dtype=BF16)
    proj = _randn(device, rows, kda_recover.N, dtype=BF16)
    offsets = torch.arange(0, rows + 1, W, dtype=torch.int32, device=device)
    slots = (torch.randperm(SLOTS - 1, device=device)[:n] + 1).to(torch.int32)
    accepted = torch.randint(1, W + 1, (n,), dtype=torch.int32, device=device)
    results = []
    for own in (True, False):
        h = hist.clone()
        cs = h.transpose(1, 2) if token_major else h
        rec = SimpleNamespace(
            correction=torch.zeros(n, H, W, D, device=device),
            key_gate=torch.zeros(n, H, W, 2 * D, dtype=BF16, device=device),
        )
        out = torch.zeros(1, rows, H, D, dtype=BF16, device=device)
        if own:
            layer = SimpleNamespace(
                conv1d=SimpleNamespace(weight=conv.unsqueeze(1)),
                recoverssm_records=rec,
                A_log=a_log,
                dt_bias=bias,
                o_norm=SimpleNamespace(weight=norm, eps=1e-5),
                gate_lower_bound=-5.0,
                f_b_proj=SimpleNamespace(weight=f_b),
            )
            m = SimpleNamespace(
                num_spec_decodes=n,
                num_actual_tokens=rows,
                spec_state_indices_tensor=slots.unsqueeze(1),
                spec_query_start_loc=offsets,
                spec_sequence_masks=torch.ones(n, dtype=torch.bool),
                num_prefills=0,
                num_decodes=0,
            )
            assert kda_recover.core(layer, proj, cs, state, m, accepted, out)
            m.num_prefills = 1
            assert not kda_recover.core(layer, proj, cs, state, m, accepted, out)
        else:
            qkv, gate, f_a, beta = proj[:, :6284].split([4608, 1536, D, H], dim=1)
            qkv = causal_conv1d_update(
                qkv,
                cs,
                conv,
                None,
                activation="silu",
                conv_state_indices=slots,
                num_accepted_tokens=accepted,
                query_start_loc=offsets,
                max_query_len=W,
                out=torch.empty_like(qkv),
            )
            kda_verify_rmsnorm(
                qkv,
                kda_fb_gemm(f_a, f_b).view(rows, H, D),
                beta,
                gate.view(rows, H, D),
                a_log,
                bias,
                state,
                offsets,
                slots,
                norm,
                rec.correction,
                rec.key_gate,
                out[0],
                -5.0,
                1e-5,
            )
        results.append((h, out, rec.correction, rec.key_gate))
    (h, out, corr, kg), (h0, out0, corr0, kg0) = results
    assert torch.equal(h, h0)
    assert _rel(out, out0) < 2e-3
    assert _rel(corr, corr0) < 1e-4
    assert _rel(kg, kg0) < 2e-3


@pytest.mark.parametrize("requests", [1, 48, 96])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("beside", ["0", "1"])
def test_commit_matches_triton(device, requests, align, beside, monkeypatch):
    from vllm.models.kimi_k3.nvidia.ops import recoverssm
    from vllm.v1.attention.backends import recoverssm_metadata as meta

    monkeypatch.setenv("VLLM_KIMI_AKR_KDA_COMMIT_BESIDE", beside)

    monkeypatch.setattr(recoverssm, "is_conv_state_dim_first", lambda: True)
    layers = []
    for _ in range(3):
        rec = recoverssm.KDARecoverSSMRecords.allocate(96, H, W, D, BF16, device)
        rec.correction.normal_(0, 0.3)
        rec.key_gate.normal_()
        layers.append(
            SimpleNamespace(
                kv_cache=(
                    _randn(device, 2 * SLOTS, 3 * H * D, W + 2, dtype=BF16),
                    _randn(device, 2 * SLOTS, H, D, D, k=0.1),
                ),
                recoverssm_records=rec,
                A_log=_randn(device, H, k=0.3),
                dt_bias=_randn(device, H * D),
                local_num_heads=H,
                head_dim=D,
                gate_lower_bound=-5.0,
            )
        )
    n = requests
    slots = (torch.randperm(96, device=device)[:n] + 1).to(torch.int32)
    accepted = torch.randint(0, W + 1, (n,), dtype=torch.int32, device=device)
    accepted[0] = W
    offsets = torch.arange(0, W * n + 1, W, dtype=torch.int32, device=device)
    kw = {}
    if align:  # about half of the requests cross a block of 16 tokens
        kw = dict(
            block_table=torch.stack([slots, slots + SLOTS], 1),
            num_computed_tokens=torch.randint(
                12, 16, (n,), dtype=torch.int32, device=device
            ),
            mamba_block_size=16,
        )
    before = [[t.clone() for t in layer.kv_cache] for layer in layers]
    states = []
    for backend in ("hip", "triton"):
        for layer, old in zip(layers, before):
            for t, o in zip(layer.kv_cache, old):
                t.copy_(o)
        context = recoverssm.KDARecoverSSMCommitContext.create(
            layers, spec_query_len=W, max_num_reqs=96, backend=backend
        )
        context.commit(accepted, slots, offsets, **kw)
        assert len(meta._state_commits) == (backend == "hip" and beside == "1")
        meta.join_state_commits()
        assert not meta._state_commits
        states.append([layer.kv_cache[1].clone() for layer in layers])
    for new, ref, (_, old) in zip(*states, before):
        assert not torch.equal(ref, old)
        assert float((new - ref).abs().max()) < 1e-5
        assert torch.equal((new != old).any(-1), (ref != old).any(-1))


def test_struct_matches_the_kernel():
    # 13 pointers, 4 ints and a float
    assert ctypes.sizeof(kda_recover.Commit) == 13 * 8 + 24
