# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Steps of vllm/v1/attention/ops/rocm_sp_shardq.py that take the normal path."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.ops import rocm_sp_shardq as sq

T, HEADS, DIM, HIDDEN = 8, 2, 4, 8


class _Impl:
    is_sparse, dcp_world_size = True, 2

    def __init__(self, groups):
        self.groups = groups

    def sparse_dcp_prefill_kvgather(self):
        raise AssertionError

    def use_dcp_prefill_kvgather(self, md, num_tokens):
        # The backend leaves the request groups on the metadata when the
        # contexts do not fit one gather buffer.
        if self.groups is not None:
            md._dcp_kvgather_groups = self.groups
        return True


class _SP:
    """rs_rows of a rank whose buffer still carries the tag of an older sequence."""

    def __init__(self):
        self.tag, self.skipped = "old", None
        self.comm = SimpleNamespace(begin_forward=self._clear)

    def _clear(self):
        self.tag = None

    def rs_rows(self, x, rows):
        self.skipped = self.tag is not None
        return x[: rows // 2]


@pytest.fixture
def step(monkeypatch):
    linear = lambda o, i: SimpleNamespace(weight=torch.ones(o, i))  # noqa: E731
    layer = SimpleNamespace(
        indexer=SimpleNamespace(k_cache=SimpleNamespace(prefix="index")),
        q_b_proj=linear(HEADS * DIM, HIDDEN),
        g_proj=linear(HIDDEN, HIDDEN),
        o_proj=linear(HIDDEN, HIDDEN),
    )
    q = torch.zeros(T, HEADS, DIM)
    state = dict(
        layer=layer,
        x=torch.ones(T, HIDDEN),
        q_c=torch.ones(T, HIDDEN),
        q=q,
        out=torch.zeros(T // 2, HIDDEN),
        w=dict(uk=torch.ones(HEADS, 2, 2), q_t=torch.ones(HIDDEN, HEADS * DIM),
               g_t=torch.ones(HIDDEN, HIDDEN)),
        sp=_SP(),
        T=T,
        rows=T,
        cr=2,
        sl=[(0, 2), (4, 6)],
    )  # fmt: skip
    monkeypatch.setattr(sq, "_stash", {q.data_ptr(): state})
    monkeypatch.setattr(sq, "_rt", None)
    monkeypatch.setattr(sq, "_gate", lambda layer, a, x: a)

    def attention(groups, num_prefills=2):
        ml = SimpleNamespace(
            layer_name="mla",
            impl=_Impl(groups),
            use_shardq=False,
            use_pcp=False,
            _use_sparse_mha=lambda md: False,
            qk_nope_head_dim=2,
            kv_lora_rank=2,
            qk_rope_head_dim=2,
        )
        md = SimpleNamespace(
            num_actual_tokens=T, num_decode_tokens=0, num_prefills=num_prefills
        )
        layer.mla_attn = ml
        return ml, md

    def enter(groups, num_prefills=2):
        ml, md = attention(groups, num_prefills)
        return ml, sq.enter(ml, q, md, None, None)

    return SimpleNamespace(attention=attention, enter=enter, state=state)


def test_grouped_gather_takes_normal_path(step):
    step.enter(None)
    assert sq.taking()
    _, q = step.enter([(0, 1, 4, 0, 4), (1, 2, 4, 4, 8)])
    assert not sq.taking()
    assert torch.equal(q, torch.full_like(q, HIDDEN))


def test_normal_path_keeps_entry_barrier(step):
    ml, _ = step.enter(None, num_prefills=None)
    sq.leave(ml, torch.ones(T, HIDDEN))
    assert step.state["sp"].skipped is False
    assert torch.equal(step.state["out"], torch.full((T // 2, HIDDEN), HIDDEN * 1.0))


def test_top_k_of_own_rows_needs_the_kv_gather(step):
    """The normal path reads every row's top-k; so may another step or layer."""
    _, md = step.attention(None)
    assert sq.own_topk_rows("index", T, {"mla": md}) == step.state["sl"]
    assert sq.own_topk_rows("index", T + 1, {"mla": md}) is None
    assert sq.own_topk_rows("other", T, {"mla": md}) is None
    _, md = step.attention([(0, 1, 4, 0, 4), (1, 2, 4, 4, 8)])
    assert sq.own_topk_rows("index", T, {"mla": md}) is None


def test_dropping_the_graphs_drops_the_registered_calls(monkeypatch):
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper

    monkeypatch.setitem(sq._stash, -1, {"T": T})
    BreakableCUDAGraphWrapper.clear_all_graphs()
    assert not sq._stash
