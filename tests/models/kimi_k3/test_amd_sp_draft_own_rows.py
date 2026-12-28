# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The drafter's context projection from own-row aux states (SP prefill)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import akr_draft, sequence_parallel

H, AUX, T, WORLD = 32, 5, 60, 4
ROWS = 64  # padded
R = ROWS // WORLD


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x / x.float().pow(2).mean(-1, keepdim=True).add(1e-5).sqrt()


def _ctx(whole, in_precompute: bool):
    ctx = object.__new__(akr_draft.ContextProj)
    ctx.whole, ctx.num_aux, ctx.norm_in_precompute = whole, AUX, in_precompute
    ctx.norm = ctx.post_norm = _norm
    return ctx


@pytest.mark.parametrize("in_precompute", [True, False])
@pytest.mark.parametrize("graph_rows", [0, 8])
def test_store_own_rows(monkeypatch, in_precompute: bool, graph_rows: int) -> None:
    gen = torch.Generator().manual_seed(0)
    full = [torch.randn(ROWS, H, generator=gen) for _ in range(AUX)]
    whole = torch.randn(H, AUX * H, generator=gen)
    want = _norm(torch.cat(full, -1) @ whole.t())[:T]
    rank = 1
    own = slice(rank * R, (rank + 1) * R)
    aux = [h[own] for h in full]
    raw = {a.data_ptr(): h for a, h in zip(aux, full)}
    gathers = []

    def gather_rows(x, n):
        gathers.append(x)
        if x.data_ptr() in raw:
            return raw[x.data_ptr()][:n]
        torch.testing.assert_close(x[: want[own].shape[0]], want[own])
        return want[:n]

    monkeypatch.setattr(sequence_parallel, "gather_rows", gather_rows)
    ctx = _ctx(whole, in_precompute)
    ctx.pack_graph = lambda a, rows: setattr(ctx, "packed", (a, rows))
    ctx.combine_eager = lambda a, s, e, out: out.copy_(
        _norm(torch.cat(a, -1)[s:e] @ whole.t())
    )
    spec = SimpleNamespace(
        _akr_ctx=ctx, _aux_staging=torch.empty(0), hidden_states=torch.zeros(T, H)
    )
    last = torch.zeros(T, H)
    assert akr_draft.store_hidden_states(spec, T, last, aux, graph_rows)
    torch.testing.assert_close(spec.hidden_states[graph_rows:], want[graph_rows:])
    # Rows staged for the FULL graph need every raw state, others one gather.
    assert len(gathers) == (AUX if graph_rows else 1)
    if graph_rows:
        assert ctx.packed[1] == graph_rows
        assert all(torch.equal(a, h[:T]) for a, h in zip(ctx.packed[0], full))


def test_store_full_rows_unchanged() -> None:
    gen = torch.Generator().manual_seed(1)
    aux = [torch.randn(T, H, generator=gen) for _ in range(AUX)]
    calls = []
    ctx = _ctx(torch.zeros(H, AUX * H), True)
    ctx.combine_eager = lambda a, s, e, out: calls.append((s, e))
    spec = SimpleNamespace(
        _akr_ctx=ctx, _aux_staging=None, hidden_states=torch.zeros(T, H)
    )
    assert akr_draft.store_hidden_states(spec, T, torch.zeros(T, H), aux, 0)
    assert calls == [(0, T)]
