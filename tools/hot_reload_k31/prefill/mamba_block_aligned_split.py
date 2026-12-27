# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""vLLM PR #75865 (no split at interior Mamba block boundaries under sparse retention) plus: any chunk may export the replay-boundary checkpoint
from inside (idea of draft #70469); interior chunk ends stay on the kernel's 64-token checkpoint grid."""

import functools
from math import lcm

import vllm.v1.core.sched.scheduler as S


def make_function(original):
    @functools.wraps(original)
    def _mamba_block_aligned_split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        if (
            getattr(
                getattr(getattr(self, "kv_cache_manager", None), "coordinator", None),
                "retention_interval",
                None,
            )
            != 0
        ):
            return original(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if start >= prefill_end:
            return num_new_tokens
        block_size = self.cache_config.block_size
        ckpt_block_size = (
            self.hash_block_size if self.mamba_partial_cache_hit else self.block_size
        )
        look = self.num_hash_lookahead_tokens
        last_cache_position = S.get_reusable_prefix_length(
            request.num_tokens,
            num_hash_lookahead_tokens=look,
            alignment_tokens=block_size,
        )
        end = start + num_new_tokens
        grid = self.mamba_prefill_checkpoint_alignment or 1
        if (
            self.mamba_has_prefill_checkpoint_blocks
            and end < prefill_end
            and end // grid * grid > start
        ):
            end = end // grid * grid
        prompt_checkpoint = S.get_reusable_prefix_length(
            request.num_prompt_tokens,
            num_hash_lookahead_tokens=look,
            alignment_tokens=ckpt_block_size,
        )
        checkpoint_position = (
            prompt_checkpoint if prompt_checkpoint > start else last_cache_position
        )
        internal = (
            self.mamba_has_prefill_checkpoint_blocks
            and (prompt_checkpoint > start or end >= prefill_end)
            and S.is_mamba_prefill_checkpoint_valid(
                query_start=start,
                query_end=end,
                checkpoint_position=checkpoint_position,
                hash_block_size=self.hash_block_size,
                checkpoint_alignment=self.mamba_prefill_checkpoint_alignment,
            )
        )
        if internal:
            last_cache_position = 0
        if (
            end < prefill_end
            and self.mamba_has_prefill_checkpoint_blocks
            and self.mamba_partial_cache_hit
        ):
            fine = lcm(
                self.hash_block_size, self.mamba_prefill_checkpoint_alignment or 1
            )
            if 1 < fine < block_size:
                limit = self.max_num_scheduled_tokens
                if (t := self.scheduler_config.long_prefill_token_threshold) > 0:
                    limit = min(limit, t)
                aligned_end = end // fine * fine
                if aligned_end > start or fine <= limit:
                    end = aligned_end
        tail_boundary = (
            prompt_checkpoint if self.mamba_partial_cache_hit and not internal else 0
        )
        junction = request.shared_prefix_boundary
        junction_stop = (
            junction
            if self.mamba_shared_prefix_checkpoint
            and junction <= request.num_prompt_tokens
            else junction // block_size * block_size
        )
        stops = (
            last_cache_position,
            tail_boundary
            if last_cache_position < tail_boundary < request.num_prompt_tokens
            else 0,
            junction_stop,
        )
        end = min((s for s in stops if start < s < end), default=end)
        return max(end - start, 0)

    return _mamba_block_aligned_split
