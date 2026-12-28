# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel prefill: the next KDA layer's input leaves from the MoE tail."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import sequence_parallel as sp_mod


class _KDA:
    def __init__(self, quant_key=None):
        self.key = quant_key

    def get_input_quant_key(self):
        return self.key


def _lin(calls=None):
    def attn_res(prefix, residual, *_, delta, **kw):
        if calls is not None:
            calls.append(kw["block_write_idx"])
        return prefix + 2 * delta + residual.sum(1)

    return SimpleNamespace(KimiK3DeltaAttention=_KDA, _apply_attn_res=attn_res)


def _layer(attn, block_write=False):
    return SimpleNamespace(
        self_attn=attn,
        self_attention_res_proj=None,
        self_attention_res_norm=None,
        prev_valid_blocks=1,
        input_layernorm=None,
        block_write_idx=3,
        is_block_write_layer=block_write,
    )


@pytest.mark.parametrize(
    ("attn", "switch", "row_proj", "keep_tail", "expected"),
    [
        (_KDA(), "1", "3", "0", True),
        (_KDA(), "0", "3", "0", False),
        (_KDA(), "1", "2", "0", False),
        (_KDA(), "1", "3", "1", False),
        (_KDA("int8"), "1", "3", "0", False),
        (object(), "1", "3", "0", False),
    ],
)
def test_only_before_a_kda_layer(
    monkeypatch, attn, switch, row_proj, keep_tail, expected
):
    monkeypatch.setenv("VLLM_K3_SP_EARLY_INPUT", switch)
    monkeypatch.setenv("VLLM_K3_SP_KEEP_TAIL", keep_tail)
    monkeypatch.setenv("VLLM_K3_SP_ROW_PROJ", row_proj)
    monkeypatch.setattr(sp_mod, "_input_proj", lambda attn: attn)
    sp = SimpleNamespace(dev="cpu", world=2)
    h = torch.zeros(4, 8)
    early = sp_mod._EarlyInput.make(sp, _lin(), _layer(attn), h, h[:, None], 8)
    assert (early is not None) == expected


@pytest.mark.parametrize("block_write", [False, True])
def test_halves_are_staged_and_pulled_in_order(block_write):
    world, R, H = 2, 4, 8
    log: list = []
    buf = torch.zeros(R, H)

    def stage(x, name, row0, rows, enter):
        log.append(("stage", row0, enter))
        buf[row0 : row0 + x.shape[0]] = x

    comm = SimpleNamespace(
        ag_stage_half=stage,
        ag_pull=lambda name, out, j, k, rows: log.append(("pull", j)),
    )

    def on_side(fn):
        fn()
        return len(log)

    sp = SimpleNamespace(dev="cpu", world=world, comm=comm, on_side=on_side)
    prefix, delta = torch.randn(R, H), torch.randn(R, H)
    residual = torch.randn(R, 2, H)
    calls: list = []
    early = sp_mod._EarlyInput(
        sp, _lin(calls), _layer(_KDA(), block_write), prefix, residual, world * R
    )
    for j, r in enumerate((slice(0, 2), slice(2, 4))):
        early.add(j, r, delta[r])
    assert log == [
        ("stage", 0, True),
        ("pull", 0),
        ("stage", 2, False),
        ("pull", 1),
    ]
    assert calls == [3 if block_write else -1] * 2
    assert early.x_all.shape == (world * R, H) and len(early.evs) == 2
    torch.testing.assert_close(buf, prefix + 2 * delta + residual.sum(1))


def test_finish_runs_between_the_halves(monkeypatch):
    R, K, N, world = 4, 3, 5, 2
    own = torch.randn(R, world * K)
    w = torch.randn(N, world * K)
    seen: list[tuple[int, torch.Tensor]] = []
    fake = SimpleNamespace(
        wait_stream=lambda s: None,
        wait_event=lambda e: None,
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: fake)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(record=lambda s: None)
    )
    sp = SimpleNamespace(
        world=world,
        side=fake,
        comm=SimpleNamespace(cols_chunk=lambda *a: own),
    )
    out = sp_mod._SPState.rows_gemm(
        sp,
        own[:, :K],
        R * world,
        w,
        finish=lambda j, r, part: seen.append((j, part.clone())),
    )
    ref = own @ w.t()
    torch.testing.assert_close(out, ref)
    assert [j for j, _ in seen] == [0, 1]
    torch.testing.assert_close(torch.cat([p for _, p in seen]), ref)
