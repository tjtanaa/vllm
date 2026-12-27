# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""A Mamba checkpoint may be exported from a chunk that starts mid-block, if it lies on the kernel's grid and past the conv window."""

import functools

MIN_OFFSET = 64  # more than any conv window


def make_function(original):
    @functools.wraps(original)
    def is_mamba_prefill_checkpoint_valid(
        query_start,
        query_end,
        checkpoint_position,
        hash_block_size,
        checkpoint_alignment,
    ):
        if checkpoint_alignment is None:
            return False
        return (
            query_start + min(hash_block_size, MIN_OFFSET)
            <= checkpoint_position
            < query_end
            and checkpoint_position % hash_block_size == 0
            and (checkpoint_position - query_start) % checkpoint_alignment == 0
        )

    return is_mamba_prefill_checkpoint_valid
