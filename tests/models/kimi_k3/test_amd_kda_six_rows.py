# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA decode step of 6 rows a request in one launch: which steps it takes, and when the
records of the last step become states. The kernel's own test checks the values."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import kda_in_core, kda_six_rows


def _metadata(requests, padded=None, **changes):
    idx = torch.arange(6 * (padded or requests), dtype=torch.int32).view(-1, 6)
    fields = dict(
        spec_state_indices_tensor=idx,
        num_prefills=0,
        num_decodes=0,
        uniform_spec_sequence_length=6,
        num_actual_tokens=len(idx) * 6,  # a full graph: the padded rows
        num_spec_decodes=requests,
        num_accepted_tokens=torch.ones(len(idx), dtype=torch.int32),
    )
    return SimpleNamespace(**{**fields, **changes})


@pytest.fixture
def layer(monkeypatch):
    calls: list = []

    def launch(what):
        calls.append(what)
        return 0

    lib = SimpleNamespace(
        kda_fill=lambda *a: launch("fill"), kda_in_core=lambda *a: launch(a)
    )
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_SIX_ROWS", raising=False)
    monkeypatch.setattr(kda_six_rows, "_lib", lib)
    for name in ("_tags", "_tables", "_work"):
        monkeypatch.setattr(kda_six_rows, name, {})
    stream = SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    weight = lambda *s: SimpleNamespace(  # noqa: E731
        weight=torch.zeros(s, dtype=torch.bfloat16), eps=1e-5
    )
    state = torch.zeros(3, 12, 128, 128)
    return SimpleNamespace(
        calls=calls,
        _kda_six_rows=True,
        in_proj_qkvgfab=weight(4, 4),
        f_b_proj=weight(4),
        o_norm=weight(128),
        A_log=torch.zeros(12),
        dt_bias=torch.zeros(4),
        decode_conv1d_weight=torch.zeros(4),
        gate_lower_bound=-5.0,
        kv_cache=(torch.zeros(3, 8, 4608, dtype=torch.bfloat16), state),
    )


@pytest.mark.parametrize(
    "requests, padded, changes, fills",
    [
        (15, 15, {}, 0),
        (13, 15, {}, 1),  # padded: not needed, but a fill is always safe
        (36, 36, {}, 0),
        (10, 10, {}, 1),  # under LO: another kernel runs
        (36, 40, {}, 1),  # the graph is over HI
        (15, 15, {"num_prefills": 1}, 1),
        (15, 15, {"uniform_spec_sequence_length": None}, 1),
        (15, 15, {"num_accepted_tokens": None, "num_prefills": 1}, 0),
    ],
)
def test_fill_before_steps_of_other_kernels(layer, requests, padded, changes, fills):
    m = _metadata(requests, padded, **changes)
    kda_six_rows.before_step([layer], m, 1280)
    assert layer.calls.count("fill") == fills
    assert layer.kda_block_size == 1280


def test_switched_off_makes_no_tags(layer, monkeypatch):
    monkeypatch.setenv("VLLM_KIMI_AKR_KDA_SIX_ROWS", "0")
    kda_six_rows.before_step([layer], _metadata(15), 1280)
    assert not kda_six_rows._tags and not layer.calls


@pytest.mark.parametrize("requests, runs", [(10, False), (11, True), (36, True)])
def test_step_launches_in_its_range(layer, monkeypatch, requests, runs):
    m = _metadata(requests)
    monkeypatch.setattr(kda_in_core, "spec_metadata", lambda layer: m)
    kda_six_rows.before_step([layer], m, 1280)
    layer.calls.clear()
    x = torch.zeros(6 * requests, 7168, dtype=torch.bfloat16)
    positions = torch.zeros(6 * requests, dtype=torch.int64)
    out = kda_six_rows.step(layer, x, positions)
    assert (out is not None) == runs == bool(layer.calls)
    if out is None:
        return
    assert out.shape == (6 * requests, 12, 128)
    core = ctypes.cast(layer.calls[0][5], ctypes.POINTER(kda_six_rows.Core)).contents
    assert (core.nseq, core.q, core.block, core.psz) == (requests, 6, 1280, 2)
    assert core.pos == positions.data_ptr()
    assert core.tag == next(iter(kda_six_rows._tags.values())).data_ptr()
