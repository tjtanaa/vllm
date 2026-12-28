# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill key search of the Kimi-K3.1 DSA indexer in one score and one top-k launch.

The indexer builder cuts a step into chunks (each large request, and every
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB of all rows times all keys). Every chunk paid
for a top-k of its own, whose retry and select launches cost about the same for
30 rows as for 700. Here a rank's rows of all chunks go through one launch: the
keys of the chunks are staged one after the other, and the logits of a row start
at the first page of its own window, so the pitch is the longest window. Each
rank keeps the rows it had, and the selection is the same bit for bit.
"""

import inspect
import os
from dataclasses import dataclass
from functools import lru_cache

import torch

from vllm.distributed.parallel_state import get_dcp_group
from vllm.logger import init_logger
from vllm.triton_utils import triton
from vllm.v1.attention.ops import rocm_sp_topk_gather as sp_topk_gather

from .. import akr_indexer_prefill as akr
from .fp4_indexer import quantize_queries

logger = init_logger(__name__)

PAGE = 64
# Rows of one workgroup of the scorer: a group must not hold rows of two chunks.
GROUP = 8
# A staged key: 64 bytes of FP4 and 4 scales.
KEY_BYTES = 68
# A row's copy of the query (32 heads of 128 bf16) and of the head weights.
ROW_BYTES = 32 * 128 * 2 + 32 * 2


@dataclass(frozen=True)
class _Geometry:
    pages: int
    # per staged key set: (chunk, plan, first page, pages)
    stages: list[tuple]
    # per chunk: (token_start, token_end, rows a rank, those padded to GROUP)
    spans: list[tuple[int, int, int, int]]
    rows: torch.Tensor
    row_starts: torch.Tensor
    row_ends: torch.Tensor
    # the same windows, relative to the first page of each
    local_starts: torch.Tensor
    local_ends: torch.Tensor
    pitch: int
    tile: int


def _tile_rows(pages, largest, rows, pitch, max_logits_bytes) -> int:
    """Rows a launch so that the step fits the reserved scratch, 0 if it can not.

    `prefill_workspace_bytes` reserves the largest logits tile and the keys of
    one chunk. The keys of the other chunks and the copied rows come out of the
    logits tile. All ranks get the same answer: their gathers must match.
    """
    taken = KEY_BYTES * PAGE * (pages - largest) + ROW_BYTES * rows
    # Many small tiles cost what the one launch saves: go back to the chunks.
    if taken > max_logits_bytes // 2:
        return 0
    # 128 bytes short of the kernels' 2 GiB
    tile = (max_logits_bytes - taken - 128) // (4 * pitch)
    return min(8192, tile) // GROUP * GROUP


def _build(metadata, max_logits_bytes, own_rows=None) -> _Geometry | None:
    """The step's geometry, None if its keys do not fit the reserved scratch.

    With `own_rows` ([a, b) token ranges) it holds only these rows. Then ranks may
    decide differently: both ways stage the same keys, and nothing else is gathered.
    """
    stages, spans, rows, row_starts, row_ends = [], [], [], [], []
    key, base, pages, longest = None, 0, 0, 0
    for chunk, plan in zip(metadata.chunks, metadata.plans, strict=True):
        chunk_key = (chunk.block_table.data_ptr(), chunk.num_reqs, chunk.total_seq_lens)
        if chunk_key != key:
            key, base = chunk_key, pages
            count = triton.cdiv(chunk.total_seq_lens, PAGE)
            stages.append((chunk, plan, base, count))
            pages += count
        ks, ke = chunk.global_cu_seqlen_ks, chunk.global_cu_seqlen_ke
        if ks is None:
            ks, ke = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke
        if own_rows is not None:
            lo, hi = chunk.token_start, chunk.token_end
            own = [(max(a, lo), min(b, hi)) for a, b in own_rows if a < hi and b > lo]
            if not own:
                continue
            # Padding repeats the last row: written twice, with the same keys.
            count = sum(b - a for a, b in own)
            end = own[-1][1]
            own += [(end - 1, end)] * (-count % GROUP)
            row_starts += [ks[a - lo : b - lo] + base * PAGE for a, b in own]
            row_ends += [ke[a - lo : b - lo] + base * PAGE for a, b in own]
            rows += [torch.arange(a, b) for a, b in own]
            count += -count % GROUP
            spans.append((lo, hi, count, count))
            longest = max(longest, chunk.max_seqlen_k)
            continue
        padded = triton.cdiv(plan.per_rank, GROUP) * GROUP
        first = min(plan.first, chunk.token_end)
        last = min(first + plan.per_rank, chunk.token_end)
        lo, hi = first - chunk.token_start, last - chunk.token_start
        # Rows past the chunk get an empty window: the top-k fills them with -1.
        pad = ks.new_zeros(padded - (last - first))
        row_starts += [ks[lo:hi] + base * PAGE, pad]
        row_ends += [ke[lo:hi] + base * PAGE, pad]
        row = torch.arange(first, first + padded).clamp(max=chunk.token_end - 1)
        rows.append(row)
        spans.append((chunk.token_start, chunk.token_end, plan.per_rank, padded))
        longest = max(longest, chunk.max_seqlen_k)
    if not rows:
        return None
    # A window of n keys may begin inside a page.
    pitch = triton.cdiv(longest + PAGE - 1, PAGE) * PAGE
    tile = _tile_rows(
        pages,
        max(count for *_, count in stages),
        sum(padded for *_, padded in spans),
        pitch,
        max_logits_bytes,
    )
    if not tile:
        return None
    starts, ends = torch.cat(row_starts), torch.cat(row_ends)
    page_starts = starts // PAGE * PAGE
    return _Geometry(
        pages=pages,
        stages=stages,
        spans=spans,
        rows=torch.cat(rows).to(starts.device, non_blocking=True),
        row_starts=starts,
        row_ends=ends,
        local_starts=starts - page_starts,
        local_ends=ends - page_starts,
        pitch=pitch,
        tile=tile,
    )


@lru_cache(maxsize=1)
def _packed_scorer() -> bool:
    """Whether the installed amd-kernels scorer takes packed logits."""
    from amd_kernels.indexer.mxfp4_indexer_common import mxfp4_prefill_score

    if "packed" in inspect.signature(mxfp4_prefill_score).parameters:
        return True
    logger.warning(
        "This amd-kernels has no packed indexer logits: the prefill key search "
        "runs chunk by chunk."
    )
    return False


def serves(metadata, out) -> bool:
    """More than one chunk or logits tile, on the amd-kernels scorer and top-k."""
    return (
        os.environ.get("VLLM_KIMI_INDEXER_ONE_LAUNCH", "1") != "0"
        and sum(len(plan.queries) for plan in metadata.plans) > 1
        and out.shape[1] == akr.TOPK
        and akr.score_on()
        and akr.topk_on()
        and any(plan.use_topk for plan in metadata.plans)
        and _packed_scorer()
    )


def prefill_one_launch(
    q,
    weights,
    cache,
    out,
    metadata,
    world,
    interleave,
    weight_scale,
    own_rows=None,
    beside=False,
) -> bool:
    """False, with nothing done, if the step has to go chunk by chunk."""
    from amd_kernels.indexer.mxfp4_indexer_common import (
        mxfp4_prefill_score,
        mxfp4_prefill_topk,
    )

    from .fp4_indexer_prefill import _max_logits_bytes, stage_keys

    # Built once a step, for all layers of the attention group.
    if metadata.one_launch is None or metadata.one_launch[1] != own_rows:
        geometry = _build(metadata, _max_logits_bytes(), own_rows)
        metadata.one_launch = (geometry, own_rows)
    geometry = metadata.one_launch[0]
    if geometry is None:
        return False
    device = q.device
    payload = torch.empty(
        (geometry.pages, 1, 4, PAGE, 16), device=device, dtype=torch.uint8
    )
    scales = torch.empty((geometry.pages, 1, 4, PAGE), device=device, dtype=torch.uint8)
    for chunk, plan, first, count in geometry.stages:
        views = (payload[first : first + count], scales[first : first + count])
        stage_keys(cache, chunk, world, interleave, plan.all_cu, views)
    q = q.index_select(0, geometry.rows)
    weights = weights.index_select(0, geometry.rows)
    total = geometry.rows.numel()
    mine = torch.empty((total, out.shape[1]), dtype=out.dtype, device=device)
    logits = torch.empty(
        (min(total, geometry.tile), geometry.pitch), device=device, dtype=torch.float32
    )
    for start in range(0, total, geometry.tile):
        tile = slice(start, min(start + geometry.tile, total))
        scored = logits[: tile.stop - tile.start]
        mxfp4_prefill_score(
            *quantize_queries(q[tile]),
            weights[tile],
            payload,
            scales,
            geometry.row_starts[tile],
            geometry.row_ends[tile],
            scored,
            weight_scale,
            packed=True,
        )
        mxfp4_prefill_topk(
            scored, geometry.local_starts[tile], geometry.local_ends[tile], mine[tile]
        )
    # The reservation has no room for the logits beside the gather.
    del logits, scored, payload, scales, views, q, weights
    if own_rows is not None:
        out.index_copy_(0, geometry.rows, mine)
        return True

    def exchange():
        gathered = get_dcp_group().all_gather(mine, dim=0) if world > 1 else mine
        gathered = gathered.view(world, total, -1)
        offset = 0
        for start, end, per_rank, padded in geometry.spans:
            rows = gathered[:, offset : offset + per_rank].reshape(-1, out.shape[1])
            out[start:end].copy_(rows[: end - start])
            offset += padded

    # A mixed step writes and merges decode rows of `out` right after this.
    if beside and world > 1:
        sp_topk_gather.start(exchange, mine)
    else:
        exchange()
    return True
