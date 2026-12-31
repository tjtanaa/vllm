# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA decode: the index query product is launched before the query push, on the aux
stream, and the indexer takes its result."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import dsa


@pytest.fixture
def order(monkeypatch):
    calls: list = []
    current = ["main"]

    @contextlib.contextmanager
    def stream(s):
        current.append(s.name)
        yield
        current.pop()

    def push(layer, q_c):
        calls.append(("push", current[-1]))
        return q_c

    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(dsa.akr_dsa, "qgather", push)
    return calls, current


def _layer(calls, current, **state):
    def event(name):
        return SimpleNamespace(record=lambda: calls.append((name, current[-1])))

    def product(x):
        calls.append(("product", current[-1]))
        return (x * 2, None)

    aux = SimpleNamespace(
        name="aux", wait_event=lambda ev: calls.append(("wait", current[-1]))
    )
    st = SimpleNamespace(
        ev_q=event("ready"), ev_qg=event("pushed"), index_q=None, q_lat=None
    )
    st.__dict__.update({"stage": 1, "akr_qg": True, "ev_q_done": True, **state})
    return SimpleNamespace(
        ms_state=st,
        aux_stream=aux,
        indexer=SimpleNamespace(wq_index=product),
        num_heads=2,
        qk_head_dim=4,
        q_b_proj=lambda x: (x.new_zeros(x.shape[0], 8), None),
    )


FIRST = [("wait", "aux"), ("product", "aux"), ("push", "main"), ("pushed", "main")]


@pytest.mark.parametrize(
    "first, state, want",
    [
        (True, {}, FIRST),
        (True, {"ev_q_done": False}, [("ready", "main"), *FIRST]),
        (False, {}, FIRST[2:]),
        (True, {"akr_qg": False}, []),
        (True, {"stage": 0}, []),
    ],
)
def test_launch_order(monkeypatch, order, first, state, want):
    calls, current = order
    layer = _layer(calls, current, **state)
    monkeypatch.setattr(dsa, "_INDEX_QUERY_FIRST", first)
    monkeypatch.setitem(dsa._MS_LAYERS, "x", layer)
    q_c = torch.ones(3, 8)
    dsa._ms_q(q_c, torch.empty(0), "x")
    assert calls == want
    index_q = layer.ms_state.index_q
    if ("product", "aux") in want:
        assert torch.equal(index_q, q_c * 2)
    else:
        assert index_q is None  # the indexer computes it itself
