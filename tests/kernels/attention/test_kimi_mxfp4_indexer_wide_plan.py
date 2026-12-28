# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The grid of the Kimi MXFP4 indexer scorer for wide decode steps."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm MXFP4 indexer"
)


def test_wide_decode_plan_keeps_the_scores(monkeypatch):
    """The grid for 33+ requests writes the same scores as AITER's default grid."""
    from vllm.models.kimi_k3.amd.ops import fp4_indexer as ops

    torch.manual_seed(5)
    seqs, qlen, heads, pages = 40, 4, 32, 64
    cache = torch.empty((seqs * pages, 64, 68), dtype=torch.uint8, device="cuda")
    keys = torch.randn((seqs * pages * 64, 128), dtype=torch.bfloat16, device="cuda")
    ops.store_keys(keys, cache, torch.arange(len(keys), device="cuda"))
    q = torch.randn((seqs * qlen, heads, 128), dtype=torch.bfloat16, device="cuda")
    weights = torch.rand((seqs * qlen, heads), device="cuda") / heads
    table = torch.randperm(seqs * pages, device="cuda").int().view(seqs, pages)
    starts = torch.arange(0, len(q) + 1, qlen, dtype=torch.int32, device="cuda")
    length = torch.randint(qlen, pages * 64 + 1, (seqs, 1), device="cuda")
    ends = (length - qlen + 1 + torch.arange(qlen, device="cuda")).flatten().int()
    assert ops._wide_plan(heads, seqs, qlen)

    def score():
        return ops.score_paged(q, cache, weights, table, starts, ends, qlen)

    wide = score()
    monkeypatch.setenv("VLLM_KIMI_INDEXER_WIDE_PLAN", "0")
    assert not ops._wide_plan(heads, seqs, qlen)
    valid = torch.arange(pages * 64, device="cuda") < ends[:, None]
    torch.testing.assert_close(wide[valid], score()[valid], rtol=0, atol=0)
