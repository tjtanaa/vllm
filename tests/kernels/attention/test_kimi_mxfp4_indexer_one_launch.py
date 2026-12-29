# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prefill key search in one launch selects what the chunks select."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm MXFP4 indexer"
)


# Sequence-parallel ShardQ: two ranges of rows, across chunks and requests.
@pytest.mark.parametrize("own_rows", [None, [(0, 165), (660, 825)]])
@pytest.mark.parametrize("rank", [0, 7])
def test_one_launch_selects_the_same_keys(monkeypatch, rank, own_rows):
    """Requests of several lengths, one of them cut into two chunks of rows."""
    from vllm.models.kimi_k3.amd import akr_config, sequence_parallel
    from vllm.models.kimi_k3.amd import akr_indexer_prefill as akr
    from vllm.models.kimi_k3.amd.ops import fp4_indexer_prefill as prefill
    from vllm.models.kimi_k3.amd.ops.prefill_scratch import PrefillScratch

    monkeypatch.setattr(akr_config, "on", lambda name: True)
    if not (akr.score_on() and akr.topk_on()):
        pytest.skip("needs the amd-kernels indexer")
    ranks = 8
    group = SimpleNamespace(rank_in_group=rank)
    # every rank's rows stand in for the other ranks'
    group.all_gather = lambda x, dim: torch.cat([x] * ranks, dim=dim)
    for module in ("fp4_indexer_prefill", "fp4_indexer_one_launch"):
        path = f"vllm.models.kimi_k3.amd.ops.{module}.get_dcp_group"
        monkeypatch.setattr(path, lambda: group)

    def stage(cache, chunk, world, interleave, all_cu=None, buffers=None):
        payload, scales = keys[chunk.num_reqs, chunk.total_seq_lens]
        if buffers is None:
            return payload, scales
        return buffers[0].copy_(payload), buffers[1].copy_(scales)

    monkeypatch.setattr(prefill, "stage_keys", stage)
    monkeypatch.setattr(
        prefill, "replace", lambda chunk, **kw: SimpleNamespace(**{**vars(chunk), **kw})
    )
    torch.manual_seed(rank)
    # (length, chunks of new rows)
    requests = [(30000, [700, 90]), (9000, [130]), (20011, [401])]
    chunks, keys, token = [], {}, 0
    for length, parts in requests:
        pages = -(-length // 64)
        shape = (pages, 1, 4, 64)
        keys[1, length] = (
            torch.randint(0, 256, (*shape, 16), dtype=torch.uint8, device="cuda"),
            torch.randint(118, 125, shape, dtype=torch.uint8, device="cuda"),
        )
        table = torch.zeros((1, pages), dtype=torch.int32, device="cuda")
        end = length - sum(parts)
        for rows in parts:
            ends = torch.arange(end + 1, end + rows + 1, device="cuda").int()
            chunk = SimpleNamespace(
                cu_seq_lens=torch.tensor([0, length], device="cuda").int(),
                total_seq_lens=length,
                max_seqlen_k=length,
                block_table=table,
                num_reqs=1,
                token_start=token,
                token_end=token + rows,
                global_cu_seqlen_ks=torch.zeros_like(ends),
                global_cu_seqlen_ke=ends,
            )
            chunks.append(chunk)
            token += rows
            end += rows
    q = torch.randn((token, 32, 128), dtype=torch.bfloat16, device="cuda")
    weights = torch.rand((token, 32), dtype=torch.bfloat16, device="cuda")
    outs = []
    empty = torch.empty

    def short(shape, *args, **kw):  # no room for more than 40 rows of logits
        if kw.get("dtype") == torch.float32 and shape[0] > 40:
            raise torch.OutOfMemoryError("test")
        return empty(shape, *args, **kw)

    monkeypatch.setattr(prefill, "_MIN_TILE", 16)
    scratch = PrefillScratch(8 << 20, torch.device("cuda"), debug=True)
    state = SimpleNamespace(scratch=scratch)
    monkeypatch.setenv("VLLM_K3_SP_PREFILL_SCRATCH_MIB", "8")
    for switch, alloc, shared in (
        ("0", empty, None),
        ("1", empty, None),
        ("0", short, None),
        ("1", short, None),
        ("0", empty, state),
        ("1", empty, state),
    ):
        monkeypatch.setattr(sequence_parallel, "_state", shared)
        monkeypatch.setattr(torch, "empty", alloc)
        monkeypatch.setenv("VLLM_KIMI_INDEXER_ONE_LAUNCH", switch)
        plans = [prefill._prepare_chunk(c, ranks, rank, 1) for c in chunks]
        metadata = SimpleNamespace(
            chunks=chunks, plans=plans, own=None, one_launch=None
        )
        out = torch.full((token, 2048), -7, dtype=torch.int32, device="cuda")
        prefill.prefill_chunks(
            q, weights, None, out, metadata, ranks, 1, 0.5, own_rows=own_rows
        )
        if shared is not None:
            # Behind the launches, without a wait: the layer's KV gather.
            assert scratch.served["logits"]
            assert scratch.kv(1024, 656, torch.uint8) is not None
        launched = metadata.one_launch is not None and metadata.one_launch[0]
        assert bool(launched) == (switch == "1")
        outs.append(out)
    for other in outs[1:]:
        torch.testing.assert_close(other, outs[0], rtol=0, atol=0)
