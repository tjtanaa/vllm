# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""o_proj and the exchange behind it in one launch: which calls it takes, what it is
given, and eight ranks against the two launches it replaces."""

import ctypes
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
from torch import nn

from vllm.models.kimi_k3.amd import akr_attnres, akr_runtime, oproj_exchange
from vllm.models.kimi_k3.amd.linear import KimiDecoderLayer

BF16, H, K = torch.bfloat16, oproj_exchange.N, oproj_exchange.K
EPS = 1e-5


class _OProj(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight, self.bias = nn.Parameter(weight, requires_grad=False), None

    def forward(self, x):
        return (x.float() @ self.weight.float().t()).to(BF16), None


def _zeros(*shape):
    return torch.zeros(shape, dtype=BF16)


def _layer(make):
    norm = lambda: SimpleNamespace(weight=make(H), variance_epsilon=EPS)  # noqa: E731
    return SimpleNamespace(
        _oproj_exchange=True,
        _akr_attn_deferred=True,
        mlp_res_proj=SimpleNamespace(weight=make(1, H)),
        mlp_res_norm=norm(),
        post_attention_layernorm=norm(),
        self_attn=SimpleNamespace(o_proj=_OProj(make(H, K))),
    )


@pytest.fixture
def fake(monkeypatch):
    """The host code on CPU tensors, with a library that keeps what it is given."""
    calls = []

    def launch(args, stream):
        calls.append(oproj_exchange._Args.from_buffer_copy(args._obj))
        return 0

    comm = SimpleNamespace(
        rank=3,
        buf_table=torch.zeros(8, dtype=torch.int64),
        counts=torch.zeros(384, dtype=torch.int32),
    )
    monkeypatch.delenv("VLLM_KIMI_AKR_OPROJ_EXCHANGE", raising=False)
    monkeypatch.setattr(akr_runtime, "attnres_comm", comm)
    monkeypatch.setattr(akr_attnres, "fits", lambda *a, **k: True)
    monkeypatch.setattr(oproj_exchange, "_lib", SimpleNamespace(oproj_exchange=launch))
    monkeypatch.setattr(oproj_exchange, "_own", 4096)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=5)
    )
    return calls


def test_layout_matches_the_source():
    """Struct OexArgs: AxA, 5 pointers, 1 long, 2 ints."""
    assert ctypes.sizeof(oproj_exchange._Args) == 104 + 6 * 8 + 2 * 4


@pytest.mark.parametrize("has_prefix", [True, False])
@pytest.mark.parametrize("rows", [1, 56])
def test_run_passes_the_call(fake, rows, has_prefix):
    layer = _layer(_zeros)
    prefix = _zeros(rows, H + 8)[:, :H] if has_prefix else None
    bank = _zeros(rows, 8, H)
    x = _zeros(rows, K)
    hidden, new = oproj_exchange.run(layer, x, prefix, bank, 3)
    (args,) = fake
    ex = args.exchange
    assert hidden.shape == new.shape == (rows, H)
    assert (new is prefix) == has_prefix
    assert ex.x == 4096 and args.flag == 4096 + 56 * 1792
    assert ex.prefix == (prefix.data_ptr() if has_prefix else None)
    assert ex.prefix_out == new.data_ptr()
    assert ex.prefix_stride == (H + 8 if has_prefix else H)
    assert ex.norm_w == layer.mlp_res_norm.weight.data_ptr()
    assert ex.score_w == layer.mlp_res_proj.weight.data_ptr()
    assert ex.out_norm_w == layer.post_attention_layernorm.weight.data_ptr()
    assert (ex.rank, ex.real, ex.write_idx) == (3, 8, -1)
    assert (ex.bank, ex.bank_stride, ex.block_stride) == (bank.data_ptr(), 8 * H, H)
    assert (args.x, args.x_stride) == (x.data_ptr(), K)
    assert args.w == layer.self_attn.o_proj.weight.data_ptr()
    assert (args.hidden, args.partial) == (hidden.data_ptr(), None)
    assert (args.rows, args.blocks) == (rows, 3)


def test_launch_error_stops_the_step(fake, monkeypatch):
    lib = SimpleNamespace(oproj_exchange=lambda args, stream: 98)
    monkeypatch.setattr(oproj_exchange, "_lib", lib)
    with pytest.raises(RuntimeError, match="98"):
        oproj_exchange.run(_layer(_zeros), _zeros(4, K), None, _zeros(4, 8, H), 1)


def _forward(monkeypatch, layer, rows, quant_key=None):
    """One decoder layer around fakes: what it launched, and what the MLP got."""
    from vllm.models.kimi_k3.amd import linear

    order = []

    def partial_ar(*a, partial, return_prefix=False, **k):
        if return_prefix:
            order.append(tuple(partial.shape))
        return ("two", "prefix") if return_prefix else "x"

    monkeypatch.setattr(linear, "_apply_attn_res_partial", partial_ar)
    attn, o_proj = layer.self_attn, layer.self_attn.o_proj
    if quant_key is not None:
        monkeypatch.setattr(linear, "KimiMLP", type(layer.mlp))
        layer.mlp.get_input_quant_key = lambda: quant_key
    layer.__dict__.update(
        _kda_entry_flag=0,
        _akr_mlp_deferred=False,
        self_attention_res_proj=None,
        self_attention_res_norm=None,
        input_layernorm=None,
        prev_valid_blocks=2,
        is_block_write_layer=False,
        _run_self_attn=lambda *a, **k: o_proj(_zeros(rows, K))[0],
    )
    out = KimiDecoderLayer.forward_attn_residual(
        layer, None, _zeros(rows, H), _zeros(rows, 8, H), "delta", prev_partial=True
    )
    assert "forward" not in vars(attn.o_proj)
    return order, out[2]


class _MLP:
    def __call__(self, x):
        return x


@pytest.mark.parametrize(
    "why", ["", "rows", "switch", "not set up", "exchange", "quant key"]
)
def test_decoder_layer(fake, monkeypatch, why):
    """One launch, or o_proj and the exchange as before with o_proj's own output."""
    layer = _layer(_zeros)
    layer.mlp = _MLP()
    rows = 57 if why == "rows" else 4
    if why == "switch":
        monkeypatch.setenv("VLLM_KIMI_AKR_OPROJ_EXCHANGE", "0")
    elif why == "not set up":
        layer._oproj_exchange = False
    elif why == "exchange":
        monkeypatch.setattr(akr_attnres, "fits", lambda *a, **k: False)
    key = "key" if why == "quant key" else None
    order, hidden = _forward(monkeypatch, layer, rows, key)
    if why:
        assert order == [(rows, H)] and hidden == "two" and not fake
    else:
        assert order == [] and hidden.shape == (rows, H) and len(fake) == 1


def test_takes_leaves_a_replaced_o_proj(fake):
    layer = _layer(_zeros)
    bank = _zeros(56, 8, H)
    assert oproj_exchange.takes(layer, bank)
    assert not oproj_exchange.takes(layer, bank[:0])
    with oproj_exchange.held_back(layer.self_attn.o_proj):
        assert not oproj_exchange.takes(layer, bank)
    assert oproj_exchange.takes(layer, bank)


def _rank(rank, world, port, results):
    import torch.distributed as dist
    from amd_kernels.norm.attnres_rmsnorm_common import attnres_comm

    from vllm.distributed import parallel_state

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    akr_runtime.attnres_comm = attnres_comm(rank, None, device, hidden=H)
    tp = SimpleNamespace(world_size=world, cpu_group=None)
    parallel_state.get_tp_group = lambda: tp
    shared = torch.Generator(device).manual_seed(0)
    own = torch.Generator(device).manual_seed(rank + 1)

    def make(*shape):
        x = torch.randn(*shape, device=device, generator=shared)
        return (x * 0.02 + (len(shape) == 1)).to(BF16)

    layer = _layer(make)
    assert oproj_exchange.setup([layer]) == 1
    worst = 0.0
    for blocks, has_prefix in ((1, True), (3, False), (8, True)):
        for rows in (1, 4, 24, 33, 56, 24):
            x = torch.randn(rows, K, device=device, generator=own).to(BF16)
            prefix, bank = make(rows, H) if has_prefix else None, make(rows, 8, H)
            p2 = None if prefix is None else prefix.clone()
            ref, p2 = akr_attnres.fused(
                layer.self_attn.o_proj(x)[0],
                p2,
                bank,
                layer.mlp_res_proj,
                layer.mlp_res_norm,
                blocks,
                output_norm=layer.post_attention_layernorm,
            )
            out, new = oproj_exchange.run(layer, x, prefix, bank, blocks)
            for a, b in ((out, ref), (new, p2)):
                error = (a.float() - b.float()).norm() / b.float().norm()
                worst = max(worst, float(error))
    results.put(worst)
    dist.barrier()


def test_eight_ranks_match_two_launches():
    pytest.importorskip("amd_kernels")
    if torch.cuda.device_count() < 8:
        pytest.skip("needs eight GPUs")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("needs gfx950")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    results = mp.get_context("spawn").SimpleQueue()
    mp.spawn(_rank, args=(8, port, results), nprocs=8)
    # BF16 rounds at 2^-9; products in another order move a few sums by one ulp
    assert max(results.get() for _ in range(8)) < 4e-3
