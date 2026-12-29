# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The first stock MoE forward may come from a request, with no vLLM config set."""

import contextlib
import sys
from types import SimpleNamespace

import torch

from vllm import forward_context
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.models.kimi_k3.amd import (
    akr_moe,
    akr_moe_front,
    akr_switch,
    latent_moe_runner,
    linear,
)
from vllm.models.kimi_k3.amd.latent_moe_runner import (
    KimiLatentPrepare,
    ROCmLatentMoERunner,
)
from vllm.models.kimi_k3.amd.linear import KimiRoutedInputLinear


def _projection():
    projection = KimiRoutedInputLinear.__new__(KimiRoutedInputLinear)
    torch.nn.Module.__init__(projection)
    projection.input_size, projection.output_size = 7168, 3584
    projection.weight = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
    return projection


def test_first_stock_forward_needs_no_current_config(monkeypatch):
    """The wide MoE front takes every warm-up size, so a live step is the first here."""
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_situv2_enabled", lambda: True)
    monkeypatch.setattr(
        rocm_aiter_ops, "is_fused_moe_situv2_gate_up_interleaved", lambda: False
    )
    monkeypatch.setattr(
        latent_moe_runner, "KimiLatentAiterExperts", lambda *a: SimpleNamespace()
    )
    monkeypatch.setattr(
        latent_moe_runner, "FusedMoEKernel", lambda p, e: SimpleNamespace(prepare=p)
    )
    projection = _projection()
    projection._token_group = object()
    experts = AiterMxfp4Experts.__new__(AiterMxfp4Experts)
    vars(experts).update(post_gemm2_hook=None, moe_config=None, quant_config=None)
    method = SimpleNamespace(
        has_unpadded_output=False,
        moe_kernel=SimpleNamespace(
            fused_experts=experts,
            prepare_finalize=MoEPrepareAndFinalizeNoDPEPModular.__new__(
                MoEPrepareAndFinalizeNoDPEPModular
            ),
        ),
    )
    runner = SimpleNamespace(
        _quantized_routed_input=None,
        _quant_method=method,
        routed_input_transform=projection,
        routed_experts=SimpleNamespace(
            activation=MoEActivation.SITU, apply_router_weight_on_input=False
        ),
        moe_config=SimpleNamespace(hidden_dim=3584, hidden_dim_unpadded=3584),
        apply_routed_input_transform=lambda x: (x[:, :3584], x),
        _maybe_pad_hidden_states=lambda shared, x: (x, None, None),
        _forward_entry=lambda x, logits, shared, *a: (shared, x),
        _encode_layer_name=lambda: "",
        _shard_up_proj_tail=lambda fused, shared, trunc: shared,
        _maybe_add_zero_expert_output=lambda x: x,
    )
    x = torch.zeros(193, 7168, dtype=torch.bfloat16)

    assert get_current_vllm_config_or_none() is None
    out = ROCmLatentMoERunner._fused_forward(runner, x, x, None, None)

    assert out is x
    assert runner._quantized_routed_input is True
    assert isinstance(method.moe_kernel.prepare, KimiLatentPrepare)


def test_lora_keeps_the_routed_input_unsharded(monkeypatch):
    """`enable_quantized_routed_input` relies on it: no token group with LoRA."""
    group = SimpleNamespace(ranks=list(range(8)), rank_in_group=0)
    config = SimpleNamespace(
        lora_config=None,
        parallel_config=SimpleNamespace(
            use_ubatching=False,
            tensor_parallel_size=8,
            decode_context_parallel_size=8,
        ),
    )
    # The real module asks the GPU for its architecture on import.
    rocm = SimpleNamespace(on_gfx950=lambda: True)
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm)
    monkeypatch.setattr(linear, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(linear, "get_tp_group", lambda: group)
    monkeypatch.setattr(linear, "get_dcp_group", lambda: group)

    projection = _projection()
    projection.enable_token_sharding()
    assert projection._token_group is group

    config.lora_config = object()
    projection = _projection()
    projection.enable_token_sharding()
    assert projection._token_group is None
    assert not latent_moe_runner.enable_quantized_routed_input(
        SimpleNamespace(routed_input_transform=projection)
    )


def test_start_runs_the_stock_layer_above_the_front(monkeypatch):
    """Every multiple of 16 rows above 192, at counts that the front does not take."""
    calls = []

    class Moe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(8, 4)
            self._akr_state = object()

        def forward(self, x):
            assert forward_context.is_forward_context_available()
            calls.append(x.shape[0])

    @contextlib.contextmanager
    def context(attn_metadata, vllm_config, num_tokens):
        with forward_context.override_forward_context(object()):
            yield

    monkeypatch.setattr(linear, "KimiMoE", Moe)
    monkeypatch.setattr(forward_context, "set_forward_context", context)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(akr_switch, "on", lambda name: True)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=384)
    )
    model = torch.nn.Sequential(Moe(), Moe())

    small = SimpleNamespace(rows=frozenset(range(4, 193, 4)))
    monkeypatch.setattr(akr_moe_front, "front", small)
    akr_moe.warm_stock(model, config)
    assert calls == []

    wide = SimpleNamespace(rows=frozenset(range(4, 385, 4)))
    monkeypatch.setattr(akr_moe_front, "front", wide)
    akr_moe.warm_stock(model, config)
    assert calls == list(range(207, 384, 16))
    assert not wide.rows.intersection(calls)

    monkeypatch.setattr(akr_switch, "on", lambda name: False)
    akr_moe.warm_stock(model, config)
    assert len(calls) == 12
