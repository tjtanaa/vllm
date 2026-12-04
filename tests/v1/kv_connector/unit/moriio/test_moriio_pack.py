# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packing a DCP=1 producer's blocks into each consumer DCP rank's pages."""

import numpy as np
import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_pack import (
    TokenChunks,
    dcp_pack_plan,
    fp8_indexer_token_chunks,
    latent_token_chunks,
    pack_token_chunks,
    pack_token_chunks_reference,
)

pytestmark = pytest.mark.cpu_test


def _fill_tokens(
    layout: TokenChunks, block_ids: list[int], block_size: int, stride: int
) -> torch.Tensor:
    """A cache whose every byte names its token: token t's chunks hold t."""
    raw = torch.full(((max(block_ids) + 1) * stride,), 255, dtype=torch.uint8)
    for index, block in enumerate(block_ids):
        slots = np.arange(block_size)
        for chunk in layout.chunks:
            for slot, off in zip(slots, chunk.offsets(slots)):
                token = index * block_size + slot
                base = block * stride + off
                raw[base : base + chunk.size] = token % 251
    return raw


def _token_at(
    page: torch.Tensor, layout: TokenChunks, slot: int
) -> set[int]:
    values = set()
    for chunk in layout.chunks:
        off = int(chunk.offsets(np.array([slot]))[0])
        values.update(page[off : off + chunk.size].tolist())
    return values


@pytest.mark.parametrize("dcp_size,interleave", [(8, 1), (4, 2), (2, 4)])
@pytest.mark.parametrize("indexer", [False, True])
def test_pack_matches_the_consumer_ranks_token_order(dcp_size, interleave, indexer):
    """A producer block of 8x the consumer's tokens fills every rank's pages
    with exactly the tokens that rank holds, in its position order."""
    local_bs, remote_bs = 64, 64 * 8 // dcp_size
    if indexer:
        local = fp8_indexer_token_chunks(local_bs, 16, 8)
        remote = fp8_indexer_token_chunks(remote_bs, 16, 8)
    else:
        local = latent_token_chunks(local_bs, 6)
        remote = latent_token_chunks(remote_bs, 6)
    # The producer's row is longer than its page (other layers share it).
    stride = local.page_bytes + 40
    local_blocks = [3, 1]
    src = _fill_tokens(local, local_blocks, local_bs, stride)
    num_tokens = len(local_blocks) * local_bs
    for rank in range(dcp_size):
        held = [
            t for t in range(num_tokens) if (t // interleave) % dcp_size == rank
        ]
        remote_blocks = [7, 2][: -(-len(held) // remote_bs)]
        plan = dcp_pack_plan(
            local,
            remote,
            local_blocks,
            remote_blocks,
            local_bs,
            remote_bs,
            stride,
            dcp_size,
            interleave,
            rank,
        )
        dst = torch.zeros(len(remote_blocks) * remote.page_bytes, dtype=torch.uint8)
        pack_token_chunks_reference(src, dst, plan)
        for position, token in enumerate(held):
            page, slot = divmod(position, remote_bs)
            got = _token_at(
                dst[page * remote.page_bytes : (page + 1) * remote.page_bytes],
                remote,
                slot,
            )
            assert got == {token % 251}, (rank, position, token, got)
        assert plan.remote_blocks.tolist() == remote_blocks


def test_pack_skips_tokens_outside_the_producer_window():
    """A clipped window: positions whose token the producer no longer holds
    are not copied."""
    local = latent_token_chunks(64, 4)
    remote = latent_token_chunks(8, 4)
    stride = local.page_bytes
    # The producer holds tokens [64, 128); the consumer rank 0 of 8 starts at
    # position 6 (token 48), so positions 6 and 7 come from tokens the
    # producer dropped.
    src = _fill_tokens(local, [5], 64, stride)
    plan = dcp_pack_plan(
        local, remote, [5], [9, 4], 64, 8, stride, 8, 1, 0,
        local_start_token=64, remote_start_position=6,
    )
    copied_positions = plan.copies[0][1] // 4
    assert copied_positions.tolist() == list(range(2, 10))
    dst = torch.zeros(2 * remote.page_bytes, dtype=torch.uint8)
    pack_token_chunks_reference(src, dst, plan)
    # Position 8 (staging slot 2) is token 64, the producer's first.
    assert dst[2 * 4 : 3 * 4].tolist() == [0] * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_pack_matches_reference():
    local = fp8_indexer_token_chunks(256, 64, 128)
    remote = fp8_indexer_token_chunks(64, 64, 128)
    stride = local.page_bytes + 128
    src = torch.randint(0, 255, (4 * stride,), dtype=torch.uint8)
    plan = dcp_pack_plan(
        local, remote, [2, 0], [5, 1], 256, 64, stride, 4, 1, 3
    )
    ref = torch.zeros(2 * remote.page_bytes, dtype=torch.uint8)
    pack_token_chunks_reference(src, ref, plan)
    dev = torch.device("cuda")
    out = torch.zeros_like(ref, device=dev)
    pack_token_chunks(src.to(dev), out, plan, dev)
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), ref)
