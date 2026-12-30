# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA layer entry in one launch: which calls it takes, what it is given, and eight
ranks against the two launches it replaces."""

import ctypes
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from vllm.models.kimi_k3.amd import akr_attnres, akr_runtime, kda_entry
from vllm.models.kimi_k3.amd.linear import KimiDecoderLayer

BF16, H, N = torch.bfloat16, kda_entry.K, kda_entry.N
EPS = 1e-5


def _layer(make, blocks=2, write_idx=None):
    norm = lambda: SimpleNamespace(weight=make(H), variance_epsilon=EPS)  # noqa: E731
    return SimpleNamespace(
        _kda_entry_flag=4096,
        _kda_entry_core=False,
        self_attention_res_proj=SimpleNamespace(weight=make(1, H)),
        self_attention_res_norm=norm(),
        input_layernorm=norm(),
        prev_valid_blocks=blocks,
        is_block_write_layer=write_idx is not None,
        block_write_idx=-7 if write_idx is None else write_idx,
        self_attn=SimpleNamespace(in_proj_qkvgfab=SimpleNamespace(weight=make(N, H))),
    )


@pytest.fixture
def fake(monkeypatch):
    """The host code on CPU tensors, with a library that keeps what it is given."""
    calls = []

    def launch(entry, stream):
        copy = kda_entry._Entry.from_buffer_copy(entry._obj)
        calls.append(copy)
        return 0

    comm = SimpleNamespace(
        rank=3,
        buf_table=torch.zeros(8, dtype=torch.int64),
        counts=torch.zeros(384, dtype=torch.int32),
    )
    monkeypatch.delenv("VLLM_KIMI_AKR_KDA_ENTRY", raising=False)
    monkeypatch.setattr(akr_runtime, "attnres_comm", comm)
    monkeypatch.setattr(akr_attnres, "fits", lambda *a, **k: True)
    monkeypatch.setattr(kda_entry, "_lib", SimpleNamespace(kda_entry=launch))
    monkeypatch.setattr(kda_entry, "_work", (torch.zeros(4), torch.zeros(4)))
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=5)
    )
    return SimpleNamespace(calls=calls, comm=comm)


def _step(rows, pitch=H):
    prefix = torch.zeros(rows, pitch, dtype=BF16)[:, :H]
    return prefix, torch.zeros(rows, 8, H, dtype=BF16), torch.zeros(rows, H, dtype=BF16)


def test_layout_matches_the_source():
    """Struct AxA: 9 pointers, 2 floats, 6 ints; Entry adds 6 pointers, 4 ints."""
    assert ctypes.sizeof(kda_entry._Exchange) == 9 * 8 + 8 * 4
    assert ctypes.sizeof(kda_entry._Entry) == 104 + 6 * 8 + 4 * 4


@pytest.mark.parametrize("write_idx", [None, 2])
@pytest.mark.parametrize("rows", [1, 4, 48])
def test_run_passes_the_call(fake, rows, write_idx):
    layer = _layer(lambda *s: torch.zeros(s, dtype=BF16), write_idx=write_idx)
    prefix, bank, partial = _step(rows, H + 8)
    out = kda_entry.run(layer, prefix, bank, partial)
    assert out is not None
    assert out.shape == (rows, N) and out.dtype == BF16
    (entry,) = fake.calls
    ex = entry.exchange
    assert (ex.x, ex.bank) == (partial.data_ptr(), bank.data_ptr())
    assert ex.prefix == ex.prefix_out == prefix.data_ptr()
    assert ex.norm_w == layer.self_attention_res_norm.weight.data_ptr()
    assert ex.score_w == layer.self_attention_res_proj.weight.data_ptr()
    assert ex.out_norm_w == layer.input_layernorm.weight.data_ptr()
    assert (ex.eps, ex.out_eps) == pytest.approx((EPS, EPS))
    assert (ex.rank, ex.real, ex.prefix_stride) == (3, 8, H + 8)
    assert (ex.bank_stride, ex.block_stride) == (8 * H, H)
    assert ex.write_idx == (-1 if write_idx is None else write_idx)
    assert entry.w == layer.self_attn.in_proj_qkvgfab.weight.data_ptr()
    assert (entry.out, entry.flag) == (out.data_ptr(), 4096)
    assert (entry.rows, entry.blocks, entry.out_stride) == (rows, 2, N)


@pytest.mark.parametrize("why", ["rows", "switch", "no flag", "exchange", "blocks"])
def test_run_leaves_other_calls(fake, monkeypatch, why):
    layer = _layer(lambda *s: torch.zeros(s, dtype=BF16))
    if why == "switch":
        monkeypatch.setenv("VLLM_KIMI_AKR_KDA_ENTRY", "0")
    elif why == "no flag":
        layer._kda_entry_flag = 0
    elif why == "exchange":
        monkeypatch.setattr(akr_attnres, "fits", lambda *a, **k: False)
    elif why == "blocks":
        layer.prev_valid_blocks = 9
    assert kda_entry.run(layer, *_step(49 if why == "rows" else 4)) is None
    assert not fake.calls


def test_launch_error_stops_the_step(fake, monkeypatch):
    lib = SimpleNamespace(kda_entry=lambda entry, stream: 98)
    monkeypatch.setattr(kda_entry, "_lib", lib)
    layer = _layer(lambda *s: torch.zeros(s, dtype=BF16))
    with pytest.raises(RuntimeError, match="98"):
        kda_entry.run(layer, *_step(4))


@pytest.mark.parametrize("taken", [True, False])
@pytest.mark.parametrize("prev_partial", [True, False])
def test_decoder_layer_uses_the_product(monkeypatch, taken, prev_partial):
    """The layer hands the product to self_attn, or runs both launches as before."""
    from vllm.models.kimi_k3.amd import linear

    seen, order = {}, []

    def entry(*a):
        order.append("entry")
        return "p" if taken else None

    def reduced(*a, **k):
        order.append("reduced")
        return "x"

    monkeypatch.setattr(kda_entry, "run", entry)

    def partial_ar(*a, partial, return_prefix=False, **k):
        order.append("partial")
        return ("h", "prefix") if return_prefix else "x"

    monkeypatch.setattr(linear, "_apply_attn_res_partial", partial_ar)
    monkeypatch.setattr(linear, "_apply_attn_res", reduced)
    layer = _layer(lambda *s: torch.zeros(s, dtype=BF16))
    layer._akr_attn_deferred, layer._akr_mlp_deferred = True, False
    layer.mlp_res_proj = layer.mlp_res_norm = layer.post_attention_layernorm = None
    layer.mlp = lambda x: "mlp"
    layer.self_attn = lambda **k: seen.update(k) or "attn"
    layer._run_self_attn = lambda *a, **k: KimiDecoderLayer._run_self_attn(
        layer, *a, **k
    )
    out = KimiDecoderLayer.forward_attn_residual(
        layer, "pos", "prefix", "bank", "delta", prev_partial=prev_partial
    )
    assert out == ("prefix", "bank", "mlp")
    if prev_partial and taken:
        assert order == ["entry", "partial"]
        assert seen["hidden_states"] is None and seen["projected_qkvgfab"] == "p"
    else:
        first = ["entry", "partial"] if prev_partial else ["reduced"]
        assert order == [*first, "partial"]
        assert seen["hidden_states"] == "x" and "projected_qkvgfab" not in seen


def _rank(rank, world, port, results):
    import torch.distributed as dist
    from amd_kernels.norm.attnres_rmsnorm_common import attnres_comm

    torch.accelerator.set_device_index(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    akr_runtime.attnres_comm = attnres_comm(rank, None, device, hidden=H)
    tp = SimpleNamespace(world_size=world, cpu_group=None)
    from vllm.distributed import parallel_state

    parallel_state.get_tp_group = lambda: tp  # type: ignore[assignment, return-value]
    kda_entry._is_kda = lambda layer: True
    shared = torch.Generator(device).manual_seed(0)
    own = torch.Generator(device).manual_seed(rank + 1)

    def make(*shape):
        x = torch.randn(*shape, device=device, generator=shared)
        return (x * 0.02 + (len(shape) == 1)).to(BF16)

    worst = 0.0
    for blocks, write_idx in ((1, None), (3, 3), (8, None)):
        layer = _layer(make, blocks, write_idx)
        layer._akr_prev_deferred = True
        layer.self_attn.get_input_quant_key = lambda: None
        assert kda_entry.setup([layer]) == 1
        for rows in (1, 4, 24, 48, 24):
            prefix, bank = make(rows, H), make(rows, 8, H)
            partial = torch.randn(rows, H, device=device, generator=own).to(BF16)
            p2, b2 = prefix.clone(), bank.clone()
            hidden, _ = akr_attnres.fused(
                partial,
                p2,
                b2,
                layer.self_attention_res_proj,
                layer.self_attention_res_norm,
                blocks,
                output_norm=layer.input_layernorm,
                block_write_idx=-1 if write_idx is None else write_idx,
            )
            ref = hidden.float() @ layer.self_attn.in_proj_qkvgfab.weight.float().t()
            got = kda_entry.run(layer, prefix, bank, partial)
            assert got is not None
            out = got.float()
            assert torch.equal(prefix, p2) and torch.equal(bank, b2)
            worst = max(worst, float((out - ref).norm() / ref.norm()))
    results.put(worst)
    dist.barrier()


def test_eight_ranks_match_two_launches():
    pytest.importorskip("amd_kernels")
    if torch.accelerator.device_count() < 8:
        pytest.skip("needs eight GPUs")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("needs gfx950")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    results = mp.get_context("spawn").SimpleQueue()
    mp.spawn(_rank, args=(8, port, results), nprocs=8)
    # BF16 rounds at 2^-9; hidden states one ulp apart add as much
    assert max(results.get() for _ in range(8)) < 4e-3
