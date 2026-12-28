# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""amd_kernels KDA for a mixed step: spec-verify rows and prefill rows in one batch.

The verify rows take the decode kernel (`akr_kda`), the prefill rows the prefill kernel
(`akr_kda_prefill`). The model runner sorts the verify rows first
(`sort_batch_req_ids`), so both parts are slices. Both kernels' checks run before the
first launch: when one of them does not serve the step, nothing is written and the
caller runs the stock path.
"""

import torch

from vllm.models.kimi_k3.amd import akr_config
from vllm.models.kimi_k3.amd import akr_kda_prefill as prefill

_ROWS = "_akr_kda_leading_rows"


def _leading_spec_tokens(m) -> int:
    """Verify rows of the batch when they lead it, else 0. Host data, once a step."""
    n = getattr(m, _ROWS, None)
    if n is None:
        mask = m.spec_sequence_masks_cpu
        leads = mask is not None and bool(mask[: m.num_spec_decodes].all())
        n = m.num_spec_decode_tokens if leads else 0
        setattr(m, _ROWS, n)
    return n


def _supported(layer, m) -> bool:
    return (
        m.spec_sequence_masks is not None
        and m.num_prefills > 0
        and m.num_decodes == 0
        and m.num_accepted_tokens is not None
        and not layer.use_kda_replayssm
        and not layer.use_recoverssm  # the kernel writes the state itself
        and akr_config.on("kda")
        and prefill._env_on()
        and getattr(m, "akr_chunk_counts", None) is not None
        and m.chunk_indices is not None
        and m.prefill_query_start_loc is not None
        and m.prefill_state_indices is not None
        and m.prefill_has_initial_state is not None
    )


def try_mixed(
    layer,
    m,
    proj: torch.Tensor,
    mixed_qkv: torch.Tensor,
    f_a: torch.Tensor,
    beta: torch.Tensor,
    g2: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    core_attn_out: torch.Tensor,
) -> bool:
    """Write the gated, normalized output of every row and the states. False, with
    nothing launched, when the stock path must run."""
    if not _supported(layer, m):
        return False
    ns, n = _leading_spec_tokens(m), m.num_actual_tokens
    if not 0 < ns < n:
        return False
    from amd_kernels.attention import kda_common as lib

    seqs, slots = m.num_spec_decodes, m.spec_state_indices_tensor
    width = slots.shape[1]
    uniform = m.uniform_spec_sequence_length == width and ns == seqs * width
    decode_args = (
        proj[:ns],
        layer.f_b_proj.weight,
        layer.A_log,
        layer.dt_bias,
        layer.gate_lower_bound,
        layer.decode_conv1d_weight,
        conv_state,
        recurrent_state,
        m.spec_query_start_loc[: seqs + 1],
        slots[:seqs],
        m.num_accepted_tokens[:seqs],
        layer.o_norm.weight,
        layer.o_norm.eps,
        core_attn_out[0, :ns],
    )
    reason = lib.kda_decode_fb_gate_spec_unsupported_reason(
        *decode_args, uniform=uniform
    )
    if akr_config.call_unsupported("kda", reason):
        return False

    state_indices = prefill._state_indices(m)
    has_initial_state = m.prefill_has_initial_state
    cu_seqlens = m.prefill_query_start_loc
    checkpoint = m.checkpoint
    kwargs = dict(chunk_counts=m.akr_chunk_counts, impl=prefill._impl())
    if checkpoint is not None:
        kwargs.update(
            checkpoint_state=recurrent_state,
            checkpoint_offsets=checkpoint.checkpoint_offsets,
            checkpoint_rows=checkpoint.state_indices,
        )
    qkv = mixed_qkv[ns:n]
    out = core_attn_out[0, ns:n]

    def prefill_args(g1: torch.Tensor) -> tuple:
        return (
            qkv,
            g1,
            beta[0, ns:n],
            g2[ns:n],
            layer.A_log,
            layer.dt_bias,
            prefill._conv_weight(layer),
            conv_state,
            recurrent_state,
            state_indices,
            has_initial_state,
            cu_seqlens,
            m.chunk_indices,
            m.chunk_offsets,
            layer.o_norm.weight,
            layer.o_norm.eps,
            out,
            layer.gate_lower_bound,
        )

    # `out` stands in for the gate: same shape, dtype and strides.
    reason = lib.kda_prefill_unsupported_reason(*prefill_args(out), **kwargs)
    if akr_config.call_unsupported("kda", reason):
        return False

    lib.kda_decode_fb_gate_spec(*decode_args, uniform=uniform)
    lib.kda_prefill(
        *prefill_args(layer._fb_proj(f_a[ns:n])[0]),
        table=prefill._table(
            m, state_indices, has_initial_state, cu_seqlens, recurrent_state
        ),
        **kwargs,
    )
    if checkpoint is not None:
        layer._checkpoint_exporter.export(
            checkpoint, raw_qkv=qkv, conv_state=conv_state, cu_seqlens=cu_seqlens
        )
    return True
