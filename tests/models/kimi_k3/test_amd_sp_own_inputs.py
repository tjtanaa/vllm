# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm/models/kimi_k3/amd/ops/sp_own_inputs.py: the rows a step reads hold the
values of the full projections, on two ranks run in lockstep."""

import threading
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import vllm.utils.torch_utils as torch_utils
from vllm.models.kimi_k3.amd.ops import sp_own_inputs as oi
from vllm.v1.attention.ops import rocm_sp_shardq as sq

WORLD, CHUNKS, ROWS, T = 2, 2, 32, 29
HIDDEN, NQ, NKV, NK, HEADS = 64, 16, 24, 8, 4


class _Linear(torch.nn.Module):
    def __init__(self, i, o, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.weight = torch.randint(-3, 4, (o, i), generator=g).to(torch.bfloat16)
        self.quant_method = type("UnquantizedLinearMethod", (), {})()

    def forward(self, x):
        return F.linear(x, self.weight), None


class _Norm(torch.nn.Module):
    """Twice the input: exact, and a missing or second norm shows."""

    def forward(self, x):
        return 2 * x


class _Peers:
    """Collectives of WORLD threads."""

    def __init__(self):
        self.barrier, self.box = threading.Barrier(WORLD, timeout=30), [None] * WORLD

    def exchange(self, rank, x):
        self.box[rank] = x
        self.barrier.wait()
        got = list(self.box)
        self.barrier.wait()
        return got


class _SP:
    def __init__(self, peers, rank):
        self.peers, self.rank, self.world, self.sent = peers, rank, WORLD, []
        self.comm = self  # ag_stage and ag_pull below

    def on_side(self, fn):
        fn()

    def ag_stage(self, x, name):
        self.sent.append(x.shape[1])
        self.staged = x.clone()

    def ag_pull(self, name, out, j, k, R):
        c = R // k
        for r, y in enumerate(self.peers.exchange(self.rank, self.staged)):
            a = (j * WORLD + r) * c
            out[a : a + c] = y[j * c : (j + 1) * c]

    def own_rows(self, rows):
        c = rows // CHUNKS // WORLD
        return [
            slice(
                j * c * WORLD + self.rank * c,
                j * c * WORLD + (self.rank + 1) * c,
            )
            for j in range(CHUNKS)
        ]

    def ag(self, x):
        self.sent.append(x.shape[1])
        out = x.new_empty(x.shape[0] * WORLD, x.shape[1])
        c = x.shape[0] // CHUNKS
        for r, y in enumerate(self.peers.exchange(self.rank, x)):
            for j in range(CHUNKS):
                a = (j * WORLD + r) * c
                out[a : a + c] = y[j * c : (j + 1) * c]
        return out


@pytest.fixture
def layer(monkeypatch):
    ind = SimpleNamespace(
        wq_index=_Linear(NQ, HEADS * NK, 1),
        wk_index=_Linear(HIDDEN, NK, 2),
        wv_index=_Linear(HIDDEN, HEADS, 3),
        use_fp4=True,
        shardq_layer_name="",
        k_cache=SimpleNamespace(prefix="index"),
    )
    monkeypatch.setattr(torch_utils, "weak_ref_tensor", lambda x: x)
    return SimpleNamespace(
        indexer=ind,
        ms_state=SimpleNamespace(stage=0),
        ms_name="mla",
        fused_qkv_a_proj=_Linear(HIDDEN, NQ + NKV, 4),
        q_lora_rank=NQ,
        q_a_layernorm=_Norm(),
        fuse_qkv_rmsnorm=True,
        fuse_qkv_rmsnorm_max_tokens=T - 1,
    )


def _project(w, x):
    """The projections in the order of the wrapper's forward."""
    qkv = w.fused_qkv_a_proj(x)[0]
    q_in = qkv[:, :NQ]
    q_c = 2 * q_in if w.fuse_qkv_rmsnorm else w.q_a_layernorm(q_in)
    i = w.indexer
    return q_c, qkv[:, NQ:], i.wq_index(q_c)[0], i.wk_index(x)[0], i.wv_index(x)[0]


def _copy_of(layer):
    ind = SimpleNamespace(**vars(layer.indexer))
    new = SimpleNamespace(**{**vars(layer), "indexer": ind})
    for owner, name in (
        (new, "fused_qkv_a_proj"),
        (ind, "wq_index"),
        (ind, "wk_index"),
        (ind, "wv_index"),
    ):
        old, m = getattr(owner, name), _Linear(1, 1, 0)
        m.weight = old.weight
        setattr(owner, name, m)
    new.q_a_layernorm = _Norm()
    return new


@pytest.mark.parametrize("joined", [True, False])
@pytest.mark.parametrize(
    "own_rows, num_decode",
    [(True, 0), (True, 3), (True, 11), (False, 3), (False, 0)],
)
def test_read_rows_hold_the_full_projections(
    layer, monkeypatch, own_rows, num_decode, joined
):
    monkeypatch.setenv("VLLM_K3_SP_DSA_OWN_JOINED", str(int(joined)))
    stream = SimpleNamespace(wait_event=lambda ev: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    x = torch.randint(-2, 3, (ROWS, HIDDEN)).to(torch.bfloat16)
    want = _project(layer, x[:T])
    peers = _Peers()
    results: dict[int, tuple] = {}
    errors: list[BaseException] = []
    local = threading.local()
    reduce = lambda y: torch.stack(peers.exchange(local.rank, y)).sum(0)  # noqa: E731
    monkeypatch.setattr(
        "vllm.distributed.get_tp_group", lambda: SimpleNamespace(all_reduce=reduce)
    )
    monkeypatch.setattr(
        "vllm.models.kimi_k3.amd.dsa._ms_prologue",
        lambda qkv, token, name: (2 * qkv[:, :NQ], qkv[:, NQ:], None),
    )

    def run(rank):
        try:
            local.rank = rank
            sp, w = _SP(peers, rank), _copy_of(layer)
            sl = sp.own_rows(ROWS)
            own = oi.OwnInputs(sp, w, torch.cat([x[s] for s in sl]), ROWS, T)
            assert own.joined == joined
            nan = float("nan")
            with own as x_all:
                read = torch.zeros(T, dtype=torch.bool)
                for s in own.chunks:
                    read[s] = True
                x_all[~read] = nan  # undefined: must not reach a row that is read
                q_c, kv, iq, ik, iv = _project(w, x_all)
            assert "forward" not in vars(w.fused_qkv_a_proj)
            assert "forward" not in vars(w.q_a_layernorm) and w.fuse_qkv_rmsnorm
            q_c[~read] = iq[~read] = iv[~read] = nan
            own.index_q, own.index_v = iq, iv
            st = dict(x=x_all, q_c=q_c, T=T, layer=w, own=own)
            n = num_decode if own_rows else T
            if n:
                own.fill(st, n)
            read[:n] = True
            results[rank] = (read, x_all, q_c, kv, iq, ik, iv, sp.sent)
        except BaseException as e:
            errors.append(e)
            peers.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(WORLD)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    for read, x_all, q_c, kv, iq, ik, iv, sent in results.values():
        assert torch.equal(kv, want[1]) and torch.equal(ik, want[3])
        assert torch.equal(x_all[read], x[:T][read])
        for got, full in ((q_c, want[0]), (iq, want[2]), (iv, want[4])):
            assert torch.equal(got[read], full[read])
        assert sent == [256]  # not the layer input
    assert (results[0][0] | results[1][0]).all()


def test_small_steps_keep_the_fused_norm(layer):
    x = torch.zeros(ROWS // WORLD, HIDDEN, dtype=torch.bfloat16)
    sp = _SP(_Peers(), 0)
    assert oi.OwnInputs(sp, layer, x, ROWS, T).joined
    assert not oi.OwnInputs(sp, layer, x, ROWS, T - 1).joined


def test_complete_finds_the_call_by_its_query(layer, monkeypatch):
    filled = []

    def call(t):
        own = SimpleNamespace(
            index_q=torch.zeros(t, 4), fill=lambda st, n: filled.append((t, n))
        )
        return dict(layer=layer, T=t, own=own)

    a, b, none = call(8), call(16), dict(layer=layer, T=8)
    monkeypatch.setattr(sq, "_stash", {0: none, 1: a, 2: b})
    oi.complete("index", b["own"].index_q, [(0, 4)], 3)
    oi.complete("index", a["own"].index_q, [(0, 4)], 0)  # prefill rows only
    oi.complete("index", a["own"].index_q, None, 3)  # every row is read
    oi.complete("index", torch.zeros(8, 4), None, 3)  # a call without own inputs
    assert filled == [(16, 3), (8, 8)]


@pytest.mark.parametrize(
    "change",
    [dict(use_fp4=False), dict(shardq_layer_name="mla")],
)
def test_needs_the_top_k_of_own_rows(layer, change):
    assert oi.supported(layer)
    vars(layer.indexer).update(change)
    assert not oi.supported(layer)


def test_switch(layer, monkeypatch):
    monkeypatch.setenv("VLLM_K3_SP_DSA_OWN_INPUTS", "0")
    assert not oi.supported(layer)
