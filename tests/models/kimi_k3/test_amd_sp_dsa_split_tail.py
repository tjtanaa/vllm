# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm/models/kimi_k3/amd/ops/sp_dsa_split_tail.py: from the values of own rows
with all heads to own rows of o_proj, on two ranks run in lockstep."""

import threading
from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.mla as mla
from vllm.models.kimi_k3.amd.ops import sp_dsa_split_tail as split
from vllm.v1.attention.ops import rocm_sp_shardq as sq

WORLD, CHUNKS, ROWS = 2, 2, 32
HIDDEN, K = 16, 8  # K: value columns of one rank's heads
CR = ROWS // CHUNKS // WORLD


def _own_rows(rank):
    return [
        ((j * WORLD + rank) * CR, (j * WORLD + rank + 1) * CR) for j in range(CHUNKS)
    ]


class _SP:
    """Collectives of WORLD threads."""

    world = WORLD

    def __init__(self, barrier, box, rank):
        self.barrier, self.box, self.rank = barrier, box, rank
        self.comm = SimpleNamespace(begin_forward=lambda: None, sp=self)

    def exchange(self, x):
        self.box[self.rank] = x
        self.barrier.wait()
        got = list(self.box)
        self.barrier.wait()
        return got

    def chunk(self, j, rows, limit):
        C = rows // CHUNKS
        return slice(min(j * C, limit), min((j + 1) * C, limit))

    def ag_async(self, own, name):
        out = own.new_empty(ROWS, own.shape[1])
        for r, y in enumerate(self.exchange(own)):
            for j, (a, b) in enumerate(_own_rows(r)):
                out[a:b] = y[j * CR : (j + 1) * CR]
        return out, ()

    def rs_pipelined(self, rows, n, produce):
        whole = torch.zeros(rows, n, dtype=torch.bfloat16)
        for j in range(CHUNKS):
            part = produce(j)
            whole[j * rows // CHUNKS :][: part.shape[0]] = part
        total = torch.stack(self.exchange(whole)).sum(0)
        return torch.cat([total[a:b] for a, b in _own_rows(self.rank)])


def _rows_to_heads(comm, v, rows):
    out = v.new_empty(rows, K)
    for r, y in enumerate(comm.sp.exchange(v)):
        for j, (a, b) in enumerate(_own_rows(r)):
            out[a:b] = y[j * CR : (j + 1) * CR, comm.sp.rank * K :][:, :K]
    return out


@pytest.mark.parametrize("own_inputs", [True, False])
@pytest.mark.parametrize("T, nd", [(ROWS, 0), (29, 0), (29, 3), (29, 11), (9, 0)])
def test_split_tail_matches_the_path_without_shardq(monkeypatch, T, nd, own_inputs):
    monkeypatch.setattr(split, "rows_to_heads", _rows_to_heads)
    # Integers: every sum is exact in any order.
    monkeypatch.setattr(mla, "mla_output_gate", lambda a, g, fused: a * (g > 0))
    rand = lambda *s: torch.randint(-2, 3, s).to(torch.bfloat16)  # noqa: E731
    x, v = rand(T, HIDDEN), rand(T, WORLD * K)
    g_proj, o_proj = rand(WORLD * K, HIDDEN), rand(HIDDEN, WORLD * K)
    want = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
    want[:T] = (v * (x @ g_proj.t() > 0)) @ o_proj.t()
    barrier, box = threading.Barrier(WORLD, timeout=30), [None] * WORLD
    results: dict[int, torch.Tensor] = {}
    errors: list[BaseException] = []

    def run(rank):
        try:
            sp, own = _SP(barrier, box, rank), _own_rows(rank)
            heads = slice(rank * K, (rank + 1) * K)
            layer = SimpleNamespace(
                g_proj=SimpleNamespace(weight=g_proj[heads]),
                o_proj=SimpleNamespace(weight=o_proj[:, heads]),
            )
            mine = torch.zeros(T, dtype=torch.bool)
            for a, b in own:
                mine[a:b] = True
            x_in = x.clone()
            if own_inputs:
                x_in[~mine] = float("nan")
            clip = [(min(max(a, nd), T), min(max(b, nd), T)) for a, b in own]
            rows = torch.cat([torch.arange(a, b) for a, b in clip])
            out = torch.full((CHUNKS * CR, HIDDEN), float("nan")).to(x)
            st = dict(layer=layer, sp=sp, x=x_in, rows=ROWS, cr=CR, T=T, out=out)
            st.update(sl=own, own=object() if own_inputs else None)
            split.gather_input(st)
            output = torch.full((T, K), float("nan")).to(x)
            output[:nd] = v[:nd, heads]  # the decode rows' normal path
            values = v[rows] if rows.numel() else None
            split.finish(st, dict(T=T, nd=nd, sl=clip), values, output)
            results[rank] = out
        except BaseException as e:
            errors.append(e)
            barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(WORLD)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    for rank, out in results.items():
        assert torch.equal(out, torch.cat([want[a:b] for a, b in _own_rows(rank)]))


def test_only_steps_below_the_weight_stream(monkeypatch):
    monkeypatch.setenv("VLLM_K3_SP_SHARDQ", "1")

    def is_split():
        call = sq.begin(sp, ROWS, ROWS)
        assert call is not None
        return call["split"]

    small = SimpleNamespace(on=False, on_dsa=False)
    large = SimpleNamespace(on=False, on_dsa=True)
    sp = SimpleNamespace(stream=small, world=2, own_rows=lambda rows: [])
    assert sq.begin(sp, ROWS, ROWS) is None  # off by default
    monkeypatch.setenv("VLLM_K3_SP_KEEP_DSA", "1")
    assert is_split()
    sp.stream = large
    assert not is_split()
    sp.stream = None  # all five weights are kept
    assert not is_split()
    sq.end()
