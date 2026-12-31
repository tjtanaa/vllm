# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Short rank-local lists of a DSA decode step (dsa_topk_bound.ShortLists)."""

import pytest
import torch

K = 2048


@pytest.fixture
def routes(monkeypatch):
    from vllm.models.kimi_k3.amd import akr_dsa, dsa_topk_bound

    class Lib:
        calls: list[str] = []

        def topk_bound(self, *a):
            self.calls.append("exact")
            return 0

        def topk_bound_512(self, *a):
            self.calls.append("short")
            return 0

    class Stream:
        cuda_stream = 0

    Lib.calls = []
    monkeypatch.delenv("VLLM_K3_DSA_TOPK_512", raising=False)
    monkeypatch.setattr(dsa_topk_bound, "_library", Lib)
    monkeypatch.setattr(akr_dsa._comms, "gather_merge", object())
    monkeypatch.setattr(akr_dsa, "on", lambda name: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: Stream)
    return akr_dsa, dsa_topk_bound, Lib


def _call(rows):
    return (
        torch.zeros(rows, 4096),
        torch.full((rows,), 4096, dtype=torch.int32),
        torch.zeros(rows, K, dtype=torch.int32),
        torch.zeros(rows, K),
    )


def test_short_only_inside_its_own_step(routes):
    _, bound, lib = routes
    lists = bound.short_lists(3)
    with lists:
        assert bound.select(*_call(3))
    assert lists.given is not None and lists.given[4].shape == (3,)
    assert bound.select(*_call(3))
    other = bound.short_lists(3)
    with other:  # one tile of a longer call: no merge takes its bounds
        assert bound.select(*_call(2))
    assert other.given is None
    assert lib.calls == ["short", "exact", "exact"]


@pytest.mark.parametrize("why", ["switch", "no exchange", "route off", "no kernel"])
def test_no_short_lists(routes, monkeypatch, why):
    akr_dsa, bound, _ = routes
    if why == "switch":
        monkeypatch.setenv("VLLM_K3_DSA_TOPK_512", "0")
    elif why == "no exchange":
        monkeypatch.setattr(akr_dsa._comms, "gather_merge", None)
    elif why == "route off":
        monkeypatch.setattr(akr_dsa, "on", lambda name: False)
    else:
        monkeypatch.setattr(bound, "_library", lambda: None)
    assert bound.short_lists(3) is None


@pytest.mark.parametrize("reason", [None, "test"])
def test_a_refused_merge_gets_the_exact_list(routes, monkeypatch, reason):
    common = pytest.importorskip("amd_kernels.collectives.topk_gather_merge_common")
    akr_dsa, bound, lib = routes
    merges = []
    monkeypatch.setattr(
        common, "topk_gather_merge_unsupported_reason", lambda *a: reason
    )
    monkeypatch.setattr(akr_dsa, "_call_fallback", lambda name, why: why is not None)
    monkeypatch.setattr(bound, "merge", lambda *a: merges.append(a))
    call = _call(3)
    lists = bound.short_lists(3)
    with lists:
        bound.select(*call)
    pages = torch.zeros(3, 64, dtype=torch.int32)
    merged = akr_dsa.gather_merge(call[3], call[2], pages, 64, 64, lists)
    assert (merged is None) == (reason is not None)
    assert len(merges) == (reason is None)
    assert lib.calls == (["short"] if reason is None else ["short", "exact"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an AMD GPU")
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("rows", [3, 12])
def test_same_slots_as_the_exact_lists(monkeypatch, rows, graph):
    """One card as all 8 ranks: its peers' mailboxes are its own."""
    host = pytest.importorskip(
        "amd_kernels.collectives.dcp8_topk_gather_merge_top2048.host"
    )
    from amd_kernels.collectives.dcp8_topk_gather_merge_top2048 import kernel

    from vllm.models.kimi_k3.amd import akr_dsa, dsa_topk_bound

    if dsa_topk_bound._library() is None:
        pytest.skip("needs gfx950")
    device = torch.device("cuda", 0)
    comm = host.TopkGatherMerge.__new__(host.TopkGatherMerge)
    comm.rank, comm.group, comm.device, comm.closed = 0, None, device, False
    base, _, comm.pool = host.alloc_pool(2 * kernel.SLOT_BYTES, device)
    comm.pool.zero_()
    comm.ptrs = [base + j * kernel.REGION_BYTES for j in range(8)]
    comm.ctl = torch.zeros(2, dtype=torch.int32, device=device)
    comm.counts = torch.zeros(kernel.MAX_ROWS, dtype=torch.int64, device=device)
    monkeypatch.setattr(akr_dsa._comms, "gather_merge", comm)
    monkeypatch.setattr(akr_dsa, "on", lambda name: True)
    dsa_topk_bound.warm_up(comm)

    torch.manual_seed(3)
    width = 24576
    ends = [(width, 23001, 6000, 9000, 1500, 16385)[i % 6] for i in range(rows)]
    lengths = torch.tensor(ends, dtype=torch.int32, device=device)
    logits = torch.randn(rows, width, device=device) * 0.05 + 8
    pages = torch.randint(0, 30000, (rows, width // 64), device=device).int()

    def step(short):
        out = torch.zeros(rows, K, dtype=torch.int32, device=device)
        values = torch.zeros(rows, K, device=device)
        lists = dsa_topk_bound.ShortLists(rows)
        if short:
            with lists:
                assert dsa_topk_bound.select(logits, lengths, out, values)
        else:
            assert dsa_topk_bound.select(logits, lengths, out, values)
        merged = akr_dsa.gather_merge(values, out, pages, 64, 64, lists)
        assert merged is not None
        return merged[0], merged[1], out

    def run(short):
        if not graph:
            return step(short)
        step(short)
        torch.accelerator.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            result = step(short)
        captured.replay()
        torch.accelerator.synchronize()
        return tuple(x.clone() for x in result)

    slots, indptr, exact = run(False)
    new_slots, new_indptr, short = run(True)
    end = int(indptr[-1])
    assert torch.equal(indptr, new_indptr)
    assert torch.equal(slots[:end], new_slots[:end])
    assert (short >= 0).sum() < (exact >= 0).sum()
