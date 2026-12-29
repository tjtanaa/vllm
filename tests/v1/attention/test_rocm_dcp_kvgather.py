# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

import vllm.distributed as dist
from vllm.v1.attention.backends.mla import rocm_aiter_mla_sparse as mod

W, IL, BS, TOPK = 4, 8, 8, 6
SEQ = [70, 9, 300]


class _RowsKernel:
    """CPU version of _kvgather_rows_kernel."""

    def __getitem__(self, grid):
        def run(pos, stride, req, out, d0, total, start, il, w, k, b):
            for i in range(out.shape[0]):
                r = int(req[i]) - d0
                for j in range(k):
                    p = int(pos[i, j])
                    lp = p // (il * w) * il + p % il
                    row = p // il % w * total + int(start[r]) + lp
                    out[i, j] = row if p >= 0 else -1

        return run


def _rank(rank, sent, monkeypatch, a, b):
    """One rank's KV cache holds request * 1000 + global position."""
    n = len(SEQ)
    cache = torch.full((64 * BS, 1), -1)
    table = torch.zeros(n + 1, 12, dtype=torch.int32)
    local = torch.zeros(n + 1, dtype=torch.int32)
    block = 1
    for r, length in enumerate(SEQ):
        mine = [p for p in range(length) if p // IL % W == rank]
        local[r + 1] = len(mine)
        for i in range(0, len(mine), BS):
            table[r + 1, i // BS] = block
            for j, p in enumerate(mine[i : i + BS]):
                cache[block * BS + j] = r * 1000 + p
            block += 1
    md = SimpleNamespace(
        num_prefills=n,
        num_decodes=1,
        prefill_seq_lens=tuple(SEQ),
        cp_kv_cache_interleave_size=IL,
        block_size=BS,
        block_table=table,
        seq_lens=torch.tensor([5, *SEQ]),
        topk_tokens=TOPK,
        req_id_per_token=torch.tensor([0, 1, 2, 3, 3]),
    )
    monkeypatch.setattr(
        mod, "get_dcp_local_seq_lens", lambda s, *_: local[a + 1 : b + 1]
    )
    group = SimpleNamespace(all_gather=lambda x, dim: sent.append(x) or x)
    monkeypatch.setattr(dist, "get_dcp_group", lambda: group)
    top = torch.tensor(
        [
            [-1] * TOPK,
            [69, 0, 33, 8, 7, -1],
            [8, 0, 1, 2, 3, 4],
            [299, 0, 31, 32, 150, -1],
            [1, 2, 3, 4, 5, 298],
        ]
    )
    impl = SimpleNamespace(
        dcp_world_size=W,
        dcp_rank=rank,
        topk_indices_buffer=top,
        early_kv=lambda: None,
    )
    row0 = 1 + a
    t = 5 - row0 if b == n else b - a
    _, idx = mod.ROCMAiterMLASparseImpl._kvgather(
        impl, cache, 1 * BS, md, a, b, row0, t
    )
    return idx, top[row0 : row0 + t], md


@pytest.mark.parametrize("a,b", [(0, 3), (0, 1), (1, 3)])
def test_kvgather_sends_each_request_at_its_own_length(monkeypatch, a, b):
    monkeypatch.setattr(mod, "_kvgather_rows_kernel", _RowsKernel())
    monkeypatch.setattr(mod, "np_to_pinned_tensor", torch.from_numpy)
    sent: list[torch.Tensor] = []
    for rank in range(W):
        idx, top, md = _rank(rank, sent, monkeypatch, a, b)
    assert {len(x) for x in sent} == {sum(mod._dcp_kvgather_rows(md, W)[a:b])}
    gathered = torch.cat(sent)
    req = [0, 1, 2, 2][a:]
    for i, row in enumerate(top.tolist()):
        for j, p in enumerate(row):
            if p < 0:
                assert idx[i, j] == -1
            else:
                assert gathered[idx[i, j]] == req[i] * 1000 + p


def test_kvgather_groups_count_the_real_lengths():
    md = SimpleNamespace(
        num_prefills=3,
        num_decodes=0,
        prefill_seq_lens=(32, 320, 32),
        cp_kv_cache_interleave_size=IL,
        query_start_loc=torch.tensor([0, 4, 6, 9]),
    )
    # 32 + 320 rows fit, the third request does not.
    assert mod._dcp_prefill_kvgather_groups(md, W, 1, 360) == [
        (0, 2, 0, 6),
        (2, 3, 6, 9),
    ]
