# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill key search in one launch stays inside the reserved scratch (CPU)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd.ops import fp4_indexer_one_launch as one_launch

MAX_LOGITS = 2 * 1024**3
RANKS = 8


def _metadata(lengths, new_rows, rank=0):
    chunks, plans, token = [], [], 0
    for length in lengths:
        ends = torch.arange(length - new_rows + 1, length + 1, dtype=torch.int32)
        chunks.append(
            SimpleNamespace(
                block_table=torch.zeros(1),
                num_reqs=1,
                total_seq_lens=length,
                max_seqlen_k=length,
                token_start=token,
                token_end=token + new_rows,
                global_cu_seqlen_ks=torch.zeros_like(ends),
                global_cu_seqlen_ke=ends,
            )
        )
        per_rank = -(-new_rows // RANKS)
        plans.append(SimpleNamespace(first=token + rank * per_rank, per_rank=per_rank))
        token += new_rows
    return SimpleNamespace(chunks=chunks, plans=plans)


@pytest.mark.parametrize(
    "lengths, new_rows, fits",
    [
        # 16K new tokens in every step
        ([250_000] * 2, 8192, True),
        ([1_048_576] * 2, 8192, True),
        ([1_048_576] * 15, 1092, True),
        ([1_048_576] * 64, 256, False),
        ([250_000] * 48, 341, True),
        ([1_048_576] + [1280] * 63, 256, True),
    ],
)
def test_step_fits_the_reservation(lengths, new_rows, fits):
    geometry = one_launch._build(_metadata(lengths, new_rows), MAX_LOGITS)
    if not fits:
        assert geometry is None
        return
    assert geometry is not None
    pages = [-(-length // 64) for length in lengths]
    assert geometry.pages == sum(pages)
    rows = geometry.rows.numel()
    used = (
        68 * 64 * geometry.pages
        + 4 * min(rows, geometry.tile) * geometry.pitch
        + rows * (32 * 128 * 2 + 32 * 2)
    )
    # `prefill_workspace_bytes` holds at least the largest chunk's keys.
    assert used <= MAX_LOGITS + 68 * 64 * max(pages)


def test_all_ranks_decide_alike():
    lengths = [1_048_576] * 15 + [250_001] * 5
    built = [
        one_launch._build(_metadata(lengths, 819, rank), MAX_LOGITS)
        for rank in range(RANKS)
    ]
    assert len({(g is None, g and g.tile, g and g.rows.numel()) for g in built}) == 1
