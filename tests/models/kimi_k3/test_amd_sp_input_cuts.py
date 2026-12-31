# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA input projection of the sequence-parallel prefill: own rows first, cuts."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import sequence_parallel as sp_mod

WORLD = 8


class _Main:
    """The current stream: a wait makes the rows of that gather arrive."""

    def wait_event(self, event):
        event()


@pytest.mark.parametrize("rank", [0, 1, 2, 7])
@pytest.mark.parametrize(
    ("rows", "T", "cut"),
    [(256, 256, 64), (256, 256, 128), (384, 380, 96), (384, 300, 48)],
)
@pytest.mark.parametrize("own_first", [False, True])
def test_same_rows_as_the_whole_product(monkeypatch, own_first, rank, rows, T, cut):
    K, N = 16, 24
    R, C = rows // WORLD, rows // sp_mod._CHUNKS
    full = torch.randint(-8, 8, (rows, K)).float()
    weight = torch.randint(-8, 8, (N, K)).float()
    x_all = torch.full((rows, K), float("nan"))
    own = [
        slice(j * C + rank * R // 2, j * C + (rank + 1) * R // 2)
        for j in range(sp_mod._CHUNKS)
    ]
    order: list[int] = []

    def land(j):
        order.append(j)
        x_all[j * C : (j + 1) * C] = full[j * C : (j + 1) * C]

    monkeypatch.setattr(torch.cuda, "current_stream", _Main)
    sp = SimpleNamespace(world=WORLD, own_rows=lambda n: own)
    linear = SimpleNamespace(weight=weight, return_bias=False)
    evs = [lambda: land(0), lambda: land(1)]
    last = lambda: order.append(9)  # noqa: E731
    if own_first:
        x_own = torch.cat([full[r] for r in own])
        forward = sp_mod._own_first_input_proj(
            sp, linear, x_own, x_all, evs, rows, cut, last
        )
    else:
        forward = sp_mod._pipelined_input_proj(linear, evs, rows, last, cut)
    out = forward(x_all[:T])
    assert torch.equal(out, (full @ weight.t())[:T])
    assert order == [0, 1, 9]


def test_cuts_are_legal_and_have_a_switch(monkeypatch):
    sp = SimpleNamespace(world=WORLD)
    for rows, (own_first, cut) in sp_mod._INPUT_CUTS.items():
        assert rows % sp_mod._ROW_ALIGN == 0
        # The last product may start in chunk 0 only: chunk 1 lands before it.
        assert (rows // WORLD if own_first else 0) < cut <= rows // sp_mod._CHUNKS
        assert sp_mod._input_cut(sp, rows) == (own_first, cut)
        assert sp_mod._input_cut(SimpleNamespace(world=4), rows) == (False, None)
    assert sp_mod._input_cut(sp, 9216) == (False, None)
    monkeypatch.setenv("VLLM_K3_SP_INPUT_CUTS", "0")
    assert sp_mod._input_cut(sp, 8192) == (False, None)
