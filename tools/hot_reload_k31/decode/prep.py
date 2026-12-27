# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""Input preparation of a decode step with fewer small launches and less host work. Same values, no change in numerics. One file, three targets:
python:vllm.v1.worker.gpu.model_states.mamba_hybrid:MambaHybridModelState.prepare_attn
  The KDA layers sit in several KV cache groups; vLLM builds the whole KDA metadata again for each. GDN already shares it (update_block_table, one
  aligned-index launch for all groups); vLLM excludes subclasses. Here the ROCm KDA builder shares it as well, while this function runs.
  Steps with prefill checkpoints build per group as before (build_attn_metadata checks that).
python:vllm.v1.attention.backends.mla.indexer:DeepseekV32IndexerMetadataBuilder._dcp_localize_decode_seq_lens
  10 torch ops -> 1 kernel, also for the negative rows of padding requests.
python:vllm.v1.attention.backends.mla.indexer:DeepseekV32IndexerMetadataBuilder._prepare_global_decode_seq_lens
  9 torch ops (with repeat_interleave) -> 1 kernel, for equal decode lengths; the rest runs the original.
All request counts and draft lengths."""

import torch

from vllm.models.kimi_k3.amd.kda_metadata import KimiK3ROCmKDAMetadataBuilder
from vllm.triton_utils import tl, triton

BLOCK = 128


@triton.jit(do_not_specialize=["num_rows", "decode_len"])
def _global_decode_seq_lens_kernel(
    out_ptr, seq_lens_ptr, num_rows, decode_len, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < num_rows
    seq_len = tl.load(seq_lens_ptr + row // decode_len, mask=mask, other=0)
    tl.store(out_ptr + row, seq_len - decode_len + row % decode_len + 1, mask=mask)


@triton.jit(do_not_specialize=["num_rows", "rank"])
def _dcp_local_seq_lens(
    out_ptr,
    seq_lens_ptr,
    num_rows,
    rank,
    SIZE: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """get_dcp_local_seq_lens of one rank. Rows of a padding request are negative: round down like torch, not towards zero as Triton does."""
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < num_rows
    x = tl.load(seq_lens_ptr + row, mask=mask, other=0)
    span = SIZE * INTERLEAVE
    base = tl.where(x < 0, x - span + 1, x) // span * INTERLEAVE
    rest = tl.minimum(tl.maximum(x - base * SIZE - rank * INTERLEAVE, 0), INTERLEAVE)
    tl.store(out_ptr + row, base + rest, mask=mask)


def _prepare_attn(original):
    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        *args,
        **kwargs,
    ):
        shared = []
        for groups in (
            attn_groups if self.prefix_caching and self.recoverssm is None else ()
        ):  # RecoverSSM's metadata is per group
            for group in groups:
                if not group.metadata_builders:  # a group that only holds cache
                    continue
                builder = group.get_metadata_builder(0)
                if (
                    type(builder) is KimiK3ROCmKDAMetadataBuilder
                    and not builder.supports_update_block_table
                ):
                    (
                        builder.supports_update_block_table,
                        builder.mamba_aligned_state_indices,
                    ) = True, None
                    shared.append(builder)
        try:
            return original(
                self,
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                *args,
                **kwargs,
            )
        finally:  # vLLM's own path finds the builders as they were
            for builder in shared:
                builder.supports_update_block_table = False
                del builder.mamba_aligned_state_indices

    return prepare_attn


def _dcp_localize(original):
    def _dcp_localize_decode_seq_lens(
        self, seq_lens, num_decodes, seq_lens_is_buffer_view
    ):
        out = (
            seq_lens
            if seq_lens_is_buffer_view
            else self.decode_seq_lens_buffer[:num_decodes]
        )
        if (
            seq_lens.dim() != 1
            or not seq_lens.is_contiguous()
            or seq_lens.dtype != torch.int32
            or out.shape != seq_lens.shape
            or not seq_lens.numel()
        ):
            return original(self, seq_lens, num_decodes, seq_lens_is_buffer_view)
        n = seq_lens.shape[0]
        _dcp_local_seq_lens[(triton.cdiv(n, BLOCK),)](
            out,
            seq_lens,
            n,
            self.dcp_rank,
            SIZE=self.dcp_world_size,
            INTERLEAVE=self.cp_kv_cache_interleave_size,
            BLOCK=BLOCK,
        )
        return out

    return _dcp_localize_decode_seq_lens


def _global_seq_lens(original):
    def _prepare_global_decode_seq_lens(
        self,
        global_seq_lens,
        decode_lens,
        decode_lens_cpu,
        query_start_loc,
        num_decode_tokens,
        use_native,
        max_decode_len,
    ):
        if (
            global_seq_lens is None
            or use_native
            or max_decode_len <= 1
            or self.use_adaptive_verification
            or int(decode_lens_cpu.min()) != max_decode_len
            or decode_lens_cpu.numel() * max_decode_len != num_decode_tokens
            or global_seq_lens.dtype != torch.int32
            or not global_seq_lens.is_contiguous()
        ):
            return original(
                self,
                global_seq_lens,
                decode_lens,
                decode_lens_cpu,
                query_start_loc,
                num_decode_tokens,
                use_native,
                max_decode_len,
            )
        out = self.global_decode_seq_lens_buffer[:num_decode_tokens]
        _global_decode_seq_lens_kernel[(triton.cdiv(num_decode_tokens, BLOCK),)](
            out, global_seq_lens, num_decode_tokens, max_decode_len, BLOCK=BLOCK
        )
        return out

    return _prepare_global_decode_seq_lens


def make_function(original):
    name = getattr(original, "__name__", "")
    return {
        "prepare_attn": _prepare_attn,
        "_dcp_localize_decode_seq_lens": _dcp_localize,
        "_prepare_global_decode_seq_lens": _global_seq_lens,
    }[name](original)
