# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The query that MLAAttention hands to the ROCm sparse MLA kernels."""

from types import SimpleNamespace

import torch

from vllm.model_executor.layers.attention import mla_attention
from vllm.model_executor.layers.attention.mla_attention import MLAAttention

ROWS, HEADS, NOPE, ROPE, LATENT = 6, 2, 8, 4, 16


def test_prefill_query_is_built_in_place(monkeypatch):
    """One contiguous [nope @ W_UK | rope] tensor: a tuple costs a concat of the
    whole prefill query later."""
    monkeypatch.setattr(mla_attention.current_platform, "is_rocm", lambda: True)
    seen = []

    def forward_mqa(q, kv_cache, metadata, layer):
        seen.append(q)
        return torch.zeros(ROWS, HEADS, LATENT), None

    w_uk = torch.randn(HEADS, NOPE, LATENT)
    layer = SimpleNamespace(
        impl=SimpleNamespace(
            is_sparse=True,
            dcp_world_size=1,
            supports_quant_query_input=False,
            forward_mqa=forward_mqa,
        ),
        num_heads=HEADS,
        v_head_dim=NOPE,
        kv_lora_rank=LATENT,
        qk_nope_head_dim=NOPE,
        qk_rope_head_dim=ROPE,
        q_pad_num_heads=None,
        kv_cache_dtype="fp8_ds_mla",
        use_shardq=False,
        use_pcp=False,
        prefill_backend=None,
        W_UK_T=w_uk,
        is_aiter_triton_fp4_bmm_enabled=False,
        is_aiter_triton_fp8_bmm_enabled=False,
        is_amx_bmm_enabled=False,
        _use_sparse_mha=lambda metadata: False,
        _v_up_proj=lambda x, out: out.zero_(),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=ROWS, num_decode_tokens=0, num_decodes=0, num_prefills=1
    )
    q = torch.randn(ROWS, HEADS, NOPE + ROPE)
    MLAAttention.forward_impl(
        layer,
        q,
        torch.zeros(ROWS, LATENT),
        torch.zeros(ROWS, 1, ROPE),
        torch.zeros(1),
        metadata,
        torch.zeros(ROWS, HEADS * NOPE),
    )

    (query,) = seen
    assert isinstance(query, torch.Tensor) and query.is_contiguous()
    nope = torch.einsum("bnp,npl->bnl", q[..., :NOPE], w_uk)
    torch.testing.assert_close(query, torch.cat((nope, q[..., NOPE:]), dim=-1))
