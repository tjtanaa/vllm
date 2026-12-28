# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""amd_kernels KDA of a mixed step (akr_kda_mixed.try_mixed: verify rows on the decode
kernel, prefill rows on the prefill kernel) vs the stock chain of
KimiK3DeltaAttention._forward on the same batch, with the state indices the GDN builder
passes (single GPU, random weights)."""

import types

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("amd_kernels")

NH, D, LP = 12, 128, 1536
DEV = "cuda"
TOL = 1e-2  # rel-L2 of two bf16 chains, the tolerance of test_akr_kda_prefill.py

# name, rows of each verify request, new tokens and cached tokens of each prefill
# sequence, checkpoint export, columns of the state index table
CASES = [
    ("one_request_one_chunk", [5], [64], [0], False, 5),
    ("one_request_full_budget", [5], [16379], [0], True, 5),
    ("fresh_and_cached", [5] * 8, [1152, 700, 2000], [0, 64000, 0], False, 5),
    ("one_token_prefill", [5] * 16, [1], [5000], False, 5),
    ("shorter_than_conv", [5] * 4, [1, 2, 3], [0, 0, 640], False, 5),
    ("chunk_edges", [5] * 4, [63, 64, 65, 128], [0, 64, 0, 0], True, 5),
    ("ragged_drafts", [5, 2, 3, 5, 4, 2], [900, 64], [0, 1000], False, 5),
    ("three_drafts", [4] * 48, [4096, 3000], [0, 100000], True, 4),
    ("many_sequences", [5] * 32, [500, 64, 700, 1, 900, 1152, 300], [0, 9] * 3 + [0],
     True, 5),
    ("full_batch", [5] * 48, [10000], [240000], True, 5),
]  # fmt: skip


def _layer(kda, seed=0):
    from aiter.ops.triton.gated_delta_net import (
        causal_conv1d_split_qkv_triton_tile_fn,
    )

    g = torch.Generator(device=DEV).manual_seed(seed)
    r = lambda *s, sc=1.0: torch.randn(*s, generator=g, device=DEV) * sc  # noqa: E731
    conv_w = r(3 * LP, 1, 4, sc=0.3)
    conv_w[:, :, -1] += 1
    o_norm = kda.FusedRMSNormGated(D, activation="sigmoid").to(DEV, torch.bfloat16)
    o_norm.requires_grad_(False)
    o_norm.weight.copy_(1 + 0.1 * r(D))
    layer = types.SimpleNamespace(
        prefix="test.kda",
        use_kda_replayssm=False,
        use_recoverssm=False,
        _akr_recoverssm=False,
        recoverssm_records=None,
        replayssm_ring=None,
        num_spec=4,
        use_aiter_decode=True,
        aiter_supports_strided_state=True,
        use_strided_f_b=True,
        decode_norm_weight=None,
        local_num_heads=NH,
        head_dim=D,
        local_projection_size=LP,
        conv_size=4,
        gate_lower_bound=-5.0,
        kda_prefill_backend="fused",
        _fused_qkv_conv_fn=causal_conv1d_split_qkv_triton_tile_fn,
        conv1d=types.SimpleNamespace(weight=conv_w, bias=None),
        decode_conv1d_weight=conv_w.view(3, LP, 4).transpose(1, 2).contiguous(),
        A_log=r(NH, sc=0.5),
        dt_bias=r(LP, sc=0.5),
        f_b_proj=types.SimpleNamespace(weight=r(LP, D, sc=0.1).bfloat16()),
        o_norm=o_norm,
        _checkpoint_exporter=kda.KimiK3ROCmKDAPrefillCheckpointExporter(state_len=3),
    )
    layer._fb_proj = types.MethodType(kda.KimiK3DeltaAttention._fb_proj, layer)
    return layer


def _batch(spec_lens, plens, ctxs, checkpoint, width, spec_first=True):
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.models.kimi_k3.amd import akr_kda_prefill
    from vllm.models.kimi_k3.amd import kda_metadata as km
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

    ns, np_ = len(spec_lens), len(plens)
    lens = spec_lens + plens if spec_first else plens + spec_lens
    mask = torch.tensor([spec_first] * (ns if spec_first else np_))
    mask = torch.cat([mask, torch.full((len(lens) - len(mask),), not spec_first)])
    cu = lambda v: torch.tensor([0, *v]).cumsum(0).int()  # noqa: E731
    tokens = torch.arange(sum(lens)).split(lens)
    rows = lambda want: torch.cat(  # noqa: E731
        [t for t, s in zip(tokens, mask.tolist()) if s == want]
    ).to(DEV)
    # served layout: the state slots are block table columns
    table = torch.arange(1, (ns + np_) * (width + 1) + 1, dtype=torch.int32, device=DEV)
    table = table.view(ns + np_, width + 1)
    pcu, pcu_cpu = cu(plens).to(DEV), cu(plens)
    has = torch.tensor([c > 0 for c in ctxs], device=DEV)
    indices, offsets = km.prepare_chunk_metadata_device(pcu, pcu_cpu, 64)
    nums, batch_ptr, chunk_ptr = compute_causal_conv1d_metadata(
        pcu_cpu, device=torch.device(DEV)
    )
    nums[km.PREFILL_CONV_BLOCK_M] = km.build_conv1d_chunk_schedule(
        pcu_cpu, km.PREFILL_CONV_BLOCK_M, torch.device(DEV)
    )
    ckpt = None
    if checkpoint:
        at = torch.tensor([(n - 1) // 64 * 64 for n in plens], device=DEV).int()
        ckpt = MambaPrefillCheckpointMetadata(
            checkpoint_offsets=at,
            state_indices=torch.where(at > 0, table[ns:, 1], 0),
        )
    m = GDNAttentionMetadata(
        num_prefills=np_,
        num_prefill_tokens=sum(plens),
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=ns,
        num_spec_decode_tokens=sum(spec_lens),
        num_actual_tokens=sum(lens),
        checkpoint=ckpt,
        has_initial_state=has,
        spec_query_start_loc=cu(spec_lens).to(DEV),
        non_spec_query_start_loc=pcu,
        spec_state_indices_tensor=table[:ns, :width],
        non_spec_state_indices_tensor=table[ns:, 0],
        spec_sequence_masks=mask.to(DEV),
        spec_sequence_masks_cpu=mask,
        spec_token_indx=rows(True),
        non_spec_token_indx=rows(False),
        num_accepted_tokens=torch.tensor(
            [1 + i % n for i, n in enumerate(spec_lens)], dtype=torch.int32, device=DEV
        ),
        uniform_spec_sequence_length=(
            spec_lens[0] if len(set(spec_lens)) == 1 else None
        ),
        chunk_indices=indices,
        chunk_offsets=offsets,
        prefill_query_start_loc=pcu,
        prefill_state_indices=table[ns:, 0],
        prefill_has_initial_state=has,
        nums_dict=nums,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=chunk_ptr,
    )
    akr_kda_prefill.attach_chunk_counts(m, cu(lens))
    return m, table


@pytest.fixture
def env(monkeypatch):
    import vllm.models.kimi_k3.amd.kda as kda
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.models.kimi_k3.amd import akr_config, akr_kda_mixed
    from vllm.models.kimi_k3.amd.ops import kda_fb_gemm  # noqa: F401  (the op)

    context = types.SimpleNamespace(attn_metadata=None)
    monkeypatch.setattr(kda, "get_forward_context", lambda: context)
    monkeypatch.setattr(akr_config, "_routes", frozenset(akr_config.ROUTES))
    config = VllmConfig(
        compilation_config=CompilationConfig(custom_ops=["+fused_rms_norm_gated"])
    )
    with set_current_vllm_config(config), torch.inference_mode():
        layer = _layer(kda)
        g = torch.Generator(device=DEV).manual_seed(1)

        def run(m, table, route):
            """Output, conv and recurrent states, and what try_mixed returned."""
            g.manual_seed(1)
            r = lambda *s, sc: torch.randn(*s, generator=g, device=DEV) * sc  # noqa: E731
            rows, slots = m.num_actual_tokens, table.numel() + 1
            proj = r(rows, 6288, sc=0.7).bfloat16()
            state = r(slots, NH, D, D, sc=0.05)
            conv = r(slots, table.shape[1] + 1, 3 * LP, sc=0.7).bfloat16()
            before = conv.clone(), state.clone()
            layer.kv_cache = (conv, state)
            context.attn_metadata = {layer.prefix: m}
            out = torch.full((1, rows, NH, D), float("nan"), device=DEV).bfloat16()
            took = []
            real = akr_kda_mixed.try_mixed

            def try_mixed(*a):
                took.append(route and real(*a))
                return took[-1]

            with monkeypatch.context() as mp:
                mp.setattr(akr_kda_mixed, "try_mixed", try_mixed)
                kda.KimiK3DeltaAttention._forward(
                    layer,
                    mixed_qkv=proj[:, : 3 * LP],
                    g1=None,
                    g2=proj[:, 3 * LP : 4 * LP].unflatten(-1, (NH, D)),
                    beta=proj[None, :, 4 * LP + D : 4 * LP + D + NH],
                    core_attn_out=out,
                    proj=proj,
                    f_a=proj[:, 4 * LP : 4 * LP + D],
                )
            torch.accelerator.synchronize()
            return out[0], conv, state, before, took

        yield types.SimpleNamespace(layer=layer, run=run)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9)).item()


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_matches_stock(env, case):
    _, spec_lens, plens, ctxs, checkpoint, width = case
    m, table = _batch(spec_lens, plens, ctxs, checkpoint, width)
    # the first call of a kernel entry warms it up and writes the null block
    env.run(m, table, True)
    out0, conv0, state0, _, _ = env.run(m, table, False)
    out1, conv1, state1, before, took = env.run(m, table, True)
    assert took == [True]
    ns = m.num_spec_decode_tokens
    assert torch.isfinite(out1).all()
    assert _rel(out1[:ns], out0[:ns]) < TOL
    start = ns
    for i, n in enumerate(plens):
        assert _rel(out1[start : start + n], out0[start : start + n]) < TOL, f"seq {i}"
        start += n
    written = (state0 != before[1]).flatten(1).any(1)
    assert torch.equal((state1 != before[1]).flatten(1).any(1), written)
    for s in written.nonzero().flatten().tolist():
        assert _rel(state1[s], state0[s]) < TOL, f"state slot {s}"
    assert torch.equal(conv1, conv0)


@pytest.mark.parametrize("why", ["order", "switch", "replayssm", "counts", "f_b"])
def test_declined_step_runs_stock(env, monkeypatch, why):
    """A step the kernels do not serve gives the stock result: nothing was launched."""
    from vllm.models.kimi_k3.amd import akr_kda_mixed

    args = ([5] * 4, [300, 900], [0, 64], False, 5)
    m, table = _batch(*args, spec_first=why != "order")
    if why == "switch":
        monkeypatch.setenv("VLLM_KIMI_AKR_KDA_PREFILL", "0")
    elif why == "counts":
        m.akr_chunk_counts = None
    elif why == "replayssm":
        env.layer.use_kda_replayssm = True
        assert not akr_kda_mixed._supported(env.layer, m)
        return
    elif why == "f_b":  # a weight the decode kernel's check refuses
        weight = env.layer.f_b_proj.weight
        env.layer.f_b_proj.weight = weight.t().contiguous().t()
    out0, conv0, state0, _, _ = env.run(m, table, False)
    out1, conv1, state1, _, took = env.run(m, table, True)
    assert took == [False]
    assert torch.equal(out1, out0)
    assert torch.equal(conv1, conv0) and torch.equal(state1, state0)
