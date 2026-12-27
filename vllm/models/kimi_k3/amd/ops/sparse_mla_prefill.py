# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm entry point for the 96-head sparse MLA prefill kernel.

AITER's kernel works on at most 16 heads at a time, so with all 96 heads of
Kimi K3.1 on one GPU it reads every selected KV row six times. The
kernel in `csrc/kimi_k3/sparse_mla_prefill_rocm.cu` reads it once.
"""

from functools import cache

import torch

NUM_HEADS = 96
KV_LORA_RANK = 512
ROPE_DIM = 64
RECORD_BYTES = 656
# Below one workgroup per query row leaves too many CUs idle, and AITER's
# kernel, which splits the rows, is faster.
MIN_ROWS = 160


@cache
def is_sparse_mla_prefill_supported() -> bool:
    from vllm.platforms.rocm import on_gfx950

    return hasattr(torch.ops._C, "kimi_sparse_mla_prefill") and on_gfx950()


def _is_aligned(x: torch.Tensor) -> bool:
    """The kernel reads and writes 16 bytes (8 bf16 values) at a time."""
    return (
        x.data_ptr() % 16 == 0
        and x.stride(0) % 8 == x.stride(1) % 8 == 0
        and x.stride(2) == 1
    )


def can_use_sparse_mla_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    """Whether the kernel serves a call without scales, sink, second segment,
    LSE or -1 indices. Reads host metadata only."""
    rows = q.shape[0]
    return (
        rows >= MIN_ROWS
        and q.shape == (rows, NUM_HEADS, KV_LORA_RANK + ROPE_DIM)
        and out.shape == (rows, NUM_HEADS, KV_LORA_RANK)
        and q.dtype == out.dtype == torch.bfloat16
        and kv.element_size() == 1
        and kv.shape[-1] == RECORD_BYTES
        and kv.numel() > 0
        and kv.is_contiguous()
        and indptr.dtype == indices.dtype == torch.int32
        and indptr.shape == (rows + 1,)
        and indptr.is_contiguous()
        and indices.is_contiguous()
        and _is_aligned(q)
        and _is_aligned(out)
        and kv.data_ptr() % 16 == 0
        and is_sparse_mla_prefill_supported()
    )


def kimi_sparse_mla_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
) -> None:
    """softmax(scale * q @ k) @ latent over the KV rows of each query row.

    Args:
        q: bf16 [rows, 96, 576] queries, latent then RoPE part.
        kv: `fp8_ds_mla` records, 656 bytes per KV row.
        out: bf16 [rows, 96, 512]; a query row without KV rows gets zeros.
        indptr: int32 [rows + 1] offsets into `indices`.
        indices: int32 KV row numbers, all >= 0.
        scale: The attention scale.

    """
    torch.ops._C.kimi_sparse_mla_prefill(q, kv, indptr, indices, out, scale)
