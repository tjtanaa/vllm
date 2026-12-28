# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MXFP4 indexer selects the same keys however its logits are cut into tiles."""

import pytest
import torch

from tests.models.kimi_k3.test_amd_fp4_indexer_dcp import _Batch, _on_gfx950, _run

pytestmark = pytest.mark.skipif(not _on_gfx950(), reason="needs gfx950 (MI350/MI355)")


def test_tiles_select_the_same_keys(monkeypatch):
    """One logits tile, a few and many select the same keys in the same order."""
    from vllm.models.kimi_k3.amd import akr_config
    from vllm.models.kimi_k3.amd.ops import fp4_indexer_prefill as prefill

    if not (akr_config.on("indexer") and prefill.akr.score_on()):
        pytest.skip("needs the amd-kernels indexer")
    # The mean window is past the threshold of the amd-kernels top-k.
    batch = _Batch([(40000, 3001), (30000, 500)], 0)
    rows = int(batch.qsl[-1])
    chunk_specs = [(slice(0, 2), slice(0, rows))]
    prepare, tiles = prefill._prepare_chunk, []

    def counted(*args, **kwargs):
        plan = prepare(*args, **kwargs)
        assert plan.use_topk
        starts = [query.start for query in plan.queries]
        assert [*starts[1:], rows] == [query.end for query in plan.queries]
        assert starts[0] == 0
        tiles.append(len(plan.queries))
        return plan

    monkeypatch.setattr(prefill, "_prepare_chunk", counted)
    selected = []
    for mib in (2048, 512, 64):
        monkeypatch.setattr(prefill, "_max_logits_bytes", lambda mib=mib: mib << 20)
        selected.append(_run(batch, 1, 0, 1, chunk_specs)[0])
    assert tiles == [1, 2, 28]
    assert (selected[0] >= 0).all()
    for other in selected[1:]:
        torch.testing.assert_close(other, selected[0], rtol=0, atol=0)


def test_own_rows_select_the_same_keys(monkeypatch):
    """With SP ShardQ a rank selects only its own rows, with the same result."""
    from vllm.v1.attention.ops import rocm_sp_shardq

    batch = _Batch([(40000, 3001), (30000, 500)], 0)
    rows = int(batch.qsl[-1])
    chunk_specs = [(slice(0, 1), slice(0, 3001)), (slice(1, 2), slice(0, 500))]
    want = _run(batch, 1, 0, 1, chunk_specs)[0]

    # The last range reaches past the first request and into the second one.
    own = [(128, 256), (2900, 3100)]
    monkeypatch.setattr(rocm_sp_shardq, "own_topk_rows", lambda *args: own)
    got = _run(batch, 1, 0, 1, chunk_specs)[0]
    mine = torch.zeros(rows, dtype=torch.bool)
    for a, b in own:
        torch.testing.assert_close(got[a:b], want[a:b], rtol=0, atol=0)
        mine[a:b] = True
    assert (got[~mine] == -1).all()
