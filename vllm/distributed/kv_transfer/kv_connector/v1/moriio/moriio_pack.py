# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pack a producer's KV into the page layout of each consumer DCP rank.

A producer without decode context parallelism (DCP) holds every token of a
block. A consumer with DCP holds, on rank `r`, the tokens `t` with
`(t // I) % dcp_size == r` (`I` = cp_kv_cache_interleave_size), at position
`p = (t // (I * dcp_size)) * I + t % I` of its share. Its blocks can also hold
a different number of tokens: hybrid models size a block to the per-rank
recurrent state, which shrinks with TP, so a TP1 prefill block can be 8x a
TP8 decode block.

Writing each run of `I` tokens on its own posts one RDMA write per token when
`I == 1`. Instead the producer gathers a consumer rank's tokens into a staging
buffer laid out exactly like that rank's pages (`pack_token_chunks`), then
writes every page whole.

A token's bytes in a page are described by `TokenChunks`: one or more chunks,
each at `base + (t // page_tokens) * page_stride + (t % page_tokens) *
token_stride`. An MLA latent is one chunk per token; the FP8 DSA indexer cache
keeps keys and scales in separate planes of each kernel page, so a token is two
chunks.
"""

from typing import NamedTuple

import numpy as np
import torch

from vllm.triton_utils import tl, triton


class Chunk(NamedTuple):
    """One byte range per token in a block page."""

    base: int
    # Tokens per kernel page; a page of `page_tokens` tokens repeats every
    # `page_stride` bytes. A flat page has page_tokens = block size.
    page_tokens: int
    page_stride: int
    token_stride: int
    size: int

    def offsets(self, slots: np.ndarray) -> np.ndarray:
        return (
            self.base
            + (slots // self.page_tokens) * self.page_stride
            + (slots % self.page_tokens) * self.token_stride
        )


class TokenChunks(NamedTuple):
    """Where each token of one layer's block page lives, in bytes."""

    chunks: tuple[Chunk, ...]
    # Bytes of one block page of the layer (all its tokens and planes).
    page_bytes: int


def latent_token_chunks(block_size: int, entry_bytes: int) -> TokenChunks:
    """An MLA latent cache: each token's entry is contiguous."""
    return TokenChunks(
        (Chunk(0, block_size, 0, entry_bytes, entry_bytes),),
        block_size * entry_bytes,
    )


def fp8_indexer_token_chunks(
    block_size: int, page_tokens: int, head_dim: int
) -> TokenChunks:
    """The FP8 DSA indexer cache in its NORMAL layout: each kernel page of
    `page_tokens` tokens holds the FP8 keys of all its tokens, then one fp32
    scale per token."""
    assert block_size % page_tokens == 0, (block_size, page_tokens)
    page_stride = page_tokens * (head_dim + 4)
    return TokenChunks(
        (
            Chunk(0, page_tokens, page_stride, head_dim, head_dim),
            Chunk(page_tokens * head_dim, page_tokens, page_stride, 4, 4),
        ),
        block_size // page_tokens * page_stride,
    )


class PackPlan(NamedTuple):
    """Byte copies from the producer's layer cache into a staging buffer that
    holds the consumer rank's pages back to back, one per remote block."""

    # Per chunk kind: source offsets (from the layer's base), destination
    # offsets (from the staging base), and the chunk size.
    copies: tuple[tuple[np.ndarray, np.ndarray, int], ...]
    # Remote block id of each staged page, in staging order.
    remote_blocks: np.ndarray
    page_bytes: int


def dcp_pack_plan(
    local: TokenChunks,
    remote: TokenChunks,
    local_block_ids: list[int],
    remote_block_ids: list[int],
    local_block_size: int,
    remote_block_size: int,
    local_block_stride: int,
    dcp_size: int,
    interleave_size: int,
    dcp_rank: int,
    local_start_token: int = 0,
    remote_start_position: int = 0,
) -> PackPlan:
    """Plan the copies that fill consumer DCP rank `dcp_rank`'s pages.

    `local_start_token` is the token of the first local block, and
    `remote_start_position` the rank-local position of the first remote
    block (both nonzero only for a clipped sliding window). Positions whose
    token the producer does not hold are left out; their bytes in the page
    are not meaningful.
    """
    if len(local.chunks) != len(remote.chunks):
        raise ValueError("producer and consumer pages hold different planes")
    num_remote = len(remote_block_ids)
    positions = remote_start_position + np.arange(
        num_remote * remote_block_size, dtype=np.int64
    )
    runs, within = np.divmod(positions, interleave_size)
    tokens = (runs * dcp_size + dcp_rank) * interleave_size + within
    rel = tokens - local_start_token
    keep = (rel >= 0) & (rel < len(local_block_ids) * local_block_size)
    dst_slot = np.arange(num_remote * remote_block_size, dtype=np.int64)[keep]
    rel = rel[keep]
    local_index, local_slot = np.divmod(rel, local_block_size)
    local_blocks = np.asarray(local_block_ids, dtype=np.int64)[local_index]
    dst_page, dst_in_page = np.divmod(dst_slot, remote_block_size)
    copies = []
    for src_chunk, dst_chunk in zip(local.chunks, remote.chunks):
        if src_chunk.size != dst_chunk.size:
            raise ValueError("producer and consumer token chunks differ in size")
        src = local_blocks * local_block_stride + src_chunk.offsets(local_slot)
        dst = dst_page * remote.page_bytes + dst_chunk.offsets(dst_in_page)
        copies.append((src, dst, src_chunk.size))
    return PackPlan(
        tuple(copies), np.asarray(remote_block_ids, dtype=np.int64), remote.page_bytes
    )


@triton.jit
def _copy_chunks_kernel(
    src_ptr,
    dst_ptr,
    src_off_ptr,
    dst_off_ptr,
    num_chunks,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    if i >= num_chunks:
        return
    src_off = tl.load(src_off_ptr + i)
    dst_off = tl.load(dst_off_ptr + i)
    for start in tl.range(0, SIZE, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < SIZE
        data = tl.load(src_ptr + src_off + cols, mask=mask)
        tl.store(dst_ptr + dst_off + cols, data, mask=mask)


def pack_token_chunks(
    src: torch.Tensor,
    dst: torch.Tensor,
    plan: PackPlan,
    device: torch.device,
) -> None:
    """Run `plan`'s copies from the uint8 view `src` (the layer's cache from
    its base) into the uint8 view `dst` (the staging buffer) on the current
    stream."""
    for src_off, dst_off, size in plan.copies:
        if not len(src_off):
            continue
        src_t = torch.from_numpy(src_off).to(device, non_blocking=True)
        dst_t = torch.from_numpy(dst_off).to(device, non_blocking=True)
        _copy_chunks_kernel[(len(src_off),)](
            src,
            dst,
            src_t,
            dst_t,
            len(src_off),
            SIZE=size,
            BLOCK=min(triton.next_power_of_2(size), 4096),
        )


def pack_token_chunks_reference(
    src: torch.Tensor, dst: torch.Tensor, plan: PackPlan
) -> None:
    """The same copies, one chunk at a time, for tests."""
    for src_off, dst_off, size in plan.copies:
        for s, d in zip(src_off.tolist(), dst_off.tolist()):
            dst[d : d + size] = src[s : s + size]
