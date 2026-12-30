# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA layer entry and decode core in one launch: which steps it takes and what it is
given. The values are checked by the kernel's own test on a card."""

import ctypes
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import (
    akr_attnres,
    akr_runtime,
    kda_entry,
    kda_entry_core,
    kda_in_core,
)
from vllm.models.kimi_k3.amd.linear import KimiDecoderLayer

BF16, H = torch.bfloat16, kda_entry.K


def _attention():
    weight = lambda *s: SimpleNamespace(weight=torch.zeros(s, dtype=BF16))  # noqa: E731
    return SimpleNamespace(
        _akr_decode=True,
        in_proj_qkvgfab=weight(kda_entry.N, H),
        f_b_proj=weight(1536, 128),
        A_log=torch.zeros(12),
        dt_bias=torch.zeros(1536),
        decode_conv1d_weight=torch.zeros(3, 4, 1536),
        o_norm=SimpleNamespace(weight=torch.zeros(128, dtype=BF16), eps=1e-5),
        gate_lower_bound=-5.0,
        local_num_heads=12,
        head_dim=128,
        kv_cache=(torch.zeros(9, 8, 4608, dtype=BF16), torch.zeros(9, 12, 128, 128)),
    )


def _layer():
    norm = SimpleNamespace(weight=torch.zeros(H, dtype=BF16), variance_epsilon=1e-5)
    return SimpleNamespace(
        _kda_entry_flag=4096,
        _kda_entry_core=True,
        self_attention_res_proj=SimpleNamespace(weight=torch.zeros(1, H, dtype=BF16)),
        self_attention_res_norm=norm,
        input_layernorm=norm,
        prev_valid_blocks=2,
        is_block_write_layer=False,
        self_attn=_attention(),
    )


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def launch(entry, core, stream):
        calls.append(
            (
                kda_entry._Entry.from_buffer_copy(entry._obj),
                kda_in_core.Core.from_buffer_copy(core._obj),
            )
        )
        return 0

    comm = SimpleNamespace(
        rank=3,
        buf_table=torch.zeros(8, dtype=torch.int64),
        counts=torch.zeros(384, dtype=torch.int32),
    )
    state = SimpleNamespace(calls=calls, m=kda_entry_core._padding(1, 6, "cpu"))
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_ENTRY_CORE", raising=False)
    monkeypatch.setattr(akr_runtime, "attnres_comm", comm)
    monkeypatch.setattr(akr_attnres, "fits", lambda *a, **k: True)
    monkeypatch.setattr(kda_in_core, "spec_metadata", lambda layer: state.m)
    lib = SimpleNamespace(kda_entry_core=launch)
    monkeypatch.setattr(kda_entry_core, "_lib", lib)
    monkeypatch.setattr(kda_entry_core, "_work", (torch.zeros(4), torch.zeros(4)))
    monkeypatch.setattr(kda_entry_core, "_query_rows", 6)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=5)
    )
    return state


def _step(rows):
    zeros = lambda *s: torch.zeros(s, dtype=BF16)  # noqa: E731
    return zeros(rows, H), zeros(rows, 8, H), zeros(rows, H)


@pytest.mark.parametrize(
    "rows,requests,ok",
    [(4, 1, True), (12, 2, True), (16, 2, True), (12, 3, True), (16, 4, False)]
    + [(24, 3, False)],
)
def test_every_workgroup_has_a_compute_unit(rows, requests, ok):
    assert kda_entry_core.fits(rows, requests) is ok


@pytest.mark.parametrize("requests", [1, 2])
def test_run_passes_the_step(fake, requests):
    fake.m = kda_entry_core._padding(requests, 6, "cpu")
    layer, (prefix, bank, partial) = _layer(), _step(6 * requests)
    out = kda_entry_core.run(layer, prefix, bank, partial)
    assert out is not None
    assert out.shape == (6 * requests, 12, 128) and out.dtype == BF16
    ((entry, core),) = fake.calls
    assert (entry.exchange.x, entry.exchange.prefix) == (
        partial.data_ptr(),
        prefix.data_ptr(),
    )
    assert (entry.rows, entry.blocks, entry.out) == (6 * requests, 2, None)
    assert kda_entry_core._work is not None
    assert entry.part == kda_entry_core._work[0].data_ptr()
    conv, state = layer.self_attn.kv_cache
    assert (core.cs, core.state) == (conv.data_ptr(), state.data_ptr())
    assert (core.cs_slot, core.cs_pos) == (8 * 4608 * 2, 4608)
    assert core.st_slot == 12 * 128 * 128 * 4
    assert (core.nseq, core.idx_stride) == (requests, 6)
    assert (core.out, core.out_stride) == (out.data_ptr(), 1536)


@pytest.mark.parametrize(
    "why", ["switch", "layer", "metadata", "prefill", "decode", "query rows", "ragged"]
)
def test_run_leaves_other_steps(fake, monkeypatch, why):
    layer, rows = _layer(), 6
    if why == "switch":
        monkeypatch.setenv("VLLM_KIMI_AKR_KDA_ENTRY_CORE", "0")
    elif why == "layer":
        layer._kda_entry_core = False
    elif why == "metadata":
        fake.m = None
    elif why == "prefill":
        fake.m.num_prefills = 1
    elif why == "decode":
        fake.m.num_decodes = 1
    elif why == "query rows":
        fake.m = kda_entry_core._padding(2, 4, "cpu")
        rows = 8
    elif why == "ragged":
        fake.m.uniform_spec_sequence_length = None
    assert kda_entry_core.run(layer, *_step(rows)) is None
    assert not fake.calls


@pytest.mark.parametrize("value,parts", [(None, 4), ("1", 4), ("0", 2)])
def test_build_follows_the_quarters_switch(monkeypatch, value, parts):
    name = "VLLM_KIMI_AKR_KDA_ENTRY_QUARTERS"
    seen: set[str] = set()
    monkeypatch.delenv(name, raising=False)
    if value is not None:
        monkeypatch.setenv(name, value)
    lib = SimpleNamespace(kda_entry_core=SimpleNamespace())
    monkeypatch.setattr(kda_entry_core, "_lib", None)

    def load(*args):
        seen.update(args)
        return lib

    monkeypatch.setattr(kda_in_core, "load", load)
    assert kda_entry_core._build(384, 8)
    assert {f"-DSPL1={parts}", f"-DWORDS={kda_entry_core.WORDS}"} <= seen


def test_more_rows_never_look_at_the_step(fake, monkeypatch):
    monkeypatch.setattr(kda_in_core, "spec_metadata", None)
    assert kda_entry_core.run(_layer(), *_step(24)) is None


def test_launch_error_stops_the_step(fake, monkeypatch):
    lib = SimpleNamespace(kda_entry_core=lambda entry, core, stream: 98)
    monkeypatch.setattr(kda_entry_core, "_lib", lib)
    with pytest.raises(RuntimeError, match="98"):
        kda_entry_core.run(_layer(), *_step(6))


def test_core_layout_matches_the_source():
    """Struct Core: 10 pointers, 2 longs, 4 ints, 2 floats."""
    assert ctypes.sizeof(kda_in_core.Core) == 12 * 8 + 6 * 4


@pytest.mark.parametrize("taken", [True, False])
def test_decoder_layer_hands_the_core_output_on(monkeypatch, taken):
    from vllm.models.kimi_k3.amd import linear

    seen, order = {}, []

    def core(*a):
        order.append("core")
        return "c" if taken else None

    def entry(*a):
        order.append("entry")
        return "p"

    monkeypatch.setattr(kda_entry_core, "run", core)
    monkeypatch.setattr(kda_entry, "run", entry)
    monkeypatch.setattr(
        linear, "_apply_attn_res_partial", lambda *a, **k: ("h", "prefix")
    )
    layer = _layer()
    layer._akr_attn_deferred, layer._akr_mlp_deferred = True, False
    layer.mlp_res_proj = layer.mlp_res_norm = layer.post_attention_layernorm = None
    layer.mlp = lambda x: "mlp"
    layer.self_attn = lambda **k: seen.update(k) or "attn"
    layer._run_self_attn = lambda *a, **k: KimiDecoderLayer._run_self_attn(
        layer, *a, **k
    )
    out = KimiDecoderLayer.forward_attn_residual(
        layer, "pos", "prefix", "bank", "delta", prev_partial=True
    )
    assert out == ("prefix", "bank", "mlp") and seen["hidden_states"] is None
    if taken:
        assert order == ["core"] and seen["core_output"] == "c"
    else:
        assert order == ["core", "entry"] and seen["projected_qkvgfab"] == "p"
