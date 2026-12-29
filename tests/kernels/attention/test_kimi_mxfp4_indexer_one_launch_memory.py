# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill key search in one launch stays inside the reserved scratch (CPU)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd.ops import fp4_indexer_one_launch as one_launch
from vllm.models.kimi_k3.amd.ops import fp4_indexer_prefill as prefill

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


def test_own_rows_of_several_chunks():
    metadata = _metadata([3000, 2000, 1000], 100)
    geometry = one_launch._build(metadata, MAX_LOGITS, [(95, 103), (210, 215)])
    assert geometry is not None
    rows = geometry.rows.tolist()
    assert sorted(set(rows)) == [*range(95, 103), *range(210, 215)]
    # A scorer group of 8 rows holds one chunk only.
    assert all(len({r // 100 for r in rows[i : i + 8]}) == 1 for i in range(0, 24, 8))
    first_key = [0, 47 * 64, (47 + 32) * 64]
    keys = [3000, 2000, 1000]
    for row, start, end in zip(
        rows, geometry.row_starts.tolist(), geometry.row_ends.tolist(), strict=True
    ):
        chunk = row // 100
        assert start == first_key[chunk]
        assert end - start == keys[chunk] - 99 + row % 100
    assert one_launch._build(metadata, MAX_LOGITS, [(400, 500)]) is None


@pytest.mark.parametrize("packed", [True, False])
def test_amd_kernels_without_packed_logits_is_not_served(monkeypatch, packed):
    def new(q, *, packed=False):
        pass

    def old(q):
        pass

    common = SimpleNamespace(mxfp4_prefill_score=new if packed else old)
    for name in ("amd_kernels", "amd_kernels.indexer"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "amd_kernels.indexer.mxfp4_indexer_common", common)
    one_launch._packed_scorer.cache_clear()
    try:
        assert one_launch._packed_scorer() is packed
    finally:
        one_launch._packed_scorer.cache_clear()


@pytest.mark.parametrize("room, tile", [(2048, 2048), (2047, 1024), (300, 256)])
def test_logits_tiles_shrink_when_memory_is_short(monkeypatch, room, tile):
    """One rank's error would leave the other ranks waiting in the step."""
    empty = torch.empty

    def alloc(shape, **kw):
        if shape[0] > room:
            raise torch.OutOfMemoryError("test")
        return empty(shape, **{**kw, "device": "meta"})

    monkeypatch.setattr(torch, "empty", alloc)
    ends = torch.arange(4000)
    queries = [
        prefill.FP4QueryPlan(a, b, ends[a:b] * 0, ends[a:b])
        for a, b in ((0, 2048), (2048, 4000))
    ]
    plan = SimpleNamespace(queries=queries, page_table=None)
    parts = list(prefill._query_tiles(plan, 640, "cpu", None))
    assert [q.start for q, _ in parts] == [0] + [q.end for q, _ in parts[:-1]]
    assert parts[-1][0].end == 4000
    assert torch.cat([q.row_ends for q, _ in parts]).equal(ends)
    assert all(x.shape == (q.end - q.start, 640) for q, x in parts)
    assert max(x.shape[0] for _, x in parts) == tile


def test_no_room_for_the_smallest_logits_tile(monkeypatch):
    def alloc(*args, **kw):
        raise torch.OutOfMemoryError("test")

    monkeypatch.setattr(torch, "empty", alloc)
    with pytest.raises(torch.OutOfMemoryError):
        prefill.empty_logits(2048, 640, "cpu")
