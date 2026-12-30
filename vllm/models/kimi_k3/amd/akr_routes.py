# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3's `amd_kernels` routes (`kernel_config.amd_kernels`)."""

from typing import TYPE_CHECKING

import torch

from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes, covered

if TYPE_CHECKING:
    from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

ROUTES = AmdKernelsRoutes("kimi_k3", ("kda_decode",))


def kda_decode_on(layer: "KimiK3DeltaAttention") -> bool:
    """Whether `layer` tries route `kda_decode` on its spec decode batches."""
    return (
        ROUTES.on("kda_decode")
        and layer.gate_lower_bound is not None
        and layer.decode_conv1d_weight is not None
    )


def kda_decode(
    layer: "KimiK3DeltaAttention",
    proj: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    m: "GDNAttentionMetadata",
    out: torch.Tensor,
) -> bool:
    """Route `kda_decode` (attention.kda_common.kda_decode_fb_gate_spec): the f_b
    gate GEMM, convolution, recurrence and gated norm of a spec-only batch in one
    launch. False, with nothing launched, when the entry declines the call."""
    from amd_kernels.attention import kda_common

    num_reqs, num_tokens = m.num_spec_decodes, m.num_actual_tokens
    assert m.spec_query_start_loc is not None
    assert m.spec_state_indices_tensor is not None
    assert m.num_accepted_tokens is not None
    state_indices = m.spec_state_indices_tensor[:num_reqs]
    query_len = state_indices.shape[1]
    args = (
        proj[:num_tokens],
        layer.f_b_proj.weight,
        layer.A_log,
        layer.dt_bias,
        layer.gate_lower_bound,
        layer.decode_conv1d_weight,
        conv_state,
        recurrent_state,
        m.spec_query_start_loc[: num_reqs + 1],
        state_indices,
        m.num_accepted_tokens[:num_reqs],
        layer.o_norm.weight,
        layer.o_norm.eps,
        out[:num_tokens],
    )
    uniform = (
        m.uniform_spec_sequence_length == query_len
        and num_tokens == num_reqs * query_len
    )
    reason = kda_common.kda_decode_fb_gate_spec_blocker(*args, uniform=uniform)
    if not covered("kda_decode", reason):
        return False
    kda_common.kda_decode_fb_gate_spec(*args, uniform=uniform)
    return True
