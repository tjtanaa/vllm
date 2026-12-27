# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""The specialized decode's KDA launch K1 on amd-kernels' port of it (kda_mono_decode, credit: vLLM PR #69172, VLLM_KIMI_AKR_K1), for at most 12 rows.
It shares the runner's step epoch, health words and alarm with vLLM's kernels: no launch of its own, and a wait that gives up stops the engine through
the same FailStop. Target: vllm.models.kimi_k3.amd.specialized_decode.runtime.layers:WholeLayer.launch
Works in an engine started with decode_backend=latency_specialized or with mono_on.py."""

import os
from types import SimpleNamespace

import torch
from amd_kernels.attention.kda_common import mono
from amd_kernels.attention.kda_mono_decode_k1_h12_d128 import host

from vllm.distributed import get_tp_group
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import HEALTH_WORDS
from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import _k1_metadata, _k2
from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import tp_agree

MAX_ROWS = 12
_ws = {}  # runner id -> workspace on that runner's epoch, health words and alarm
_built = set()


def _workspace(runner):
    ws = _ws.get(id(runner))
    if ws is None:
        k = host.K
        assert k.HEALTH_WORDS == HEALTH_WORDS  # one error-word layout
        ws = object.__new__(host.Workspace)
        key = k.KdaPreBuild(
            tokens=host.MAX_S,
            qlen=host.MAX_S,
            nblocks=8,
            delta=True,
            state_len=k.CONV_W - 1 + host.MAX_S,
        )
        ws.scratch = torch.zeros(
            k.scratch_bytes(key), dtype=torch.uint8, device=runner.epoch.device
        )
        ws.epoch, ws.health, ws.flags = (
            runner.epoch,
            runner.health,
            SimpleNamespace(data_ptr=lambda: runner.alarm),
        )
        _ws[id(runner)] = ws
    return ws


def _call(whole, m, prefix, blocks, delta):
    layer, a = whole.layer, whole.layer.self_attn
    conv_state, state = whole.caches()
    qlen, table, accepted = _k1_metadata(m, whole.runner)
    seqs = prefix.shape[0] // qlen
    norm = layer.self_attention_res_norm
    args = (
        _workspace(whole.runner),
        layer.layer_idx,
        prefix,
        delta,
        blocks,
        norm.weight,
        layer.self_attention_res_proj.weight.view(-1),
        layer.input_layernorm.weight,
        a.in_proj_qkvgfab.weight,
        a.f_b_proj.weight,
        a.conv1d.weight,
        conv_state,
        a.A_log,
        a.dt_bias,
        a.o_norm.weight,
        state,
        table[:seqs],
        accepted[:seqs],
    )
    kw = dict(
        qlen=qlen,
        nblocks=layer.prev_valid_blocks,
        write_idx=layer.block_write_idx if layer.is_block_write_layer else -1,
        eps=norm.variance_epsilon,
        out_eps=layer.input_layernorm.variance_epsilon,
        onorm_eps=a.o_norm.eps,
        lower_bound=a.gate_lower_bound,
    )
    return args, kw


def _build(whole, m, prefix, blocks, delta):
    """Compiles this layer's kernel without running it, then waits for the other ranks: they would spin in K2 for at most 10 s while one compiles."""
    args, kw = _call(whole, m, prefix, blocks, delta)
    key = (prefix.shape[0], args[11].shape[-1], delta is None, *kw.values())
    if key in _built or torch.cuda.is_current_stream_capturing():
        return
    why = mono.kda_mono_decode_blocker(*args, **kw)
    if why is None:
        old = os.environ.get("COMPILE_ONLY")
        os.environ["COMPILE_ONLY"] = "1"
        try:
            mono.kda_mono_decode(*args, **kw)
        finally:
            os.environ.pop("COMPILE_ONLY") if old is None else os.environ.update(
                COMPILE_ONLY=old
            )
    if not tp_agree(why is None, get_tp_group().cpu_group):
        raise ValueError(
            f"amd-kernels' K1 does not serve this layer: {why or 'another rank refused'}"
        )
    _built.add(key)


def make_function(original):
    def launch(self, step, positions, prefix_sum, block_residual, prefix_delta):
        if prefix_sum.shape[0] > MAX_ROWS:
            return original(
                self, step, positions, prefix_sum, block_residual, prefix_delta
            )
        layer, runner = self.layer, self.runner
        m = step.attn_metadata[layer.self_attn.prefix]
        _build(self, m, prefix_sum, block_residual, prefix_delta)
        if self.first:
            runner.step_begin()
        args, kw = _call(self, m, prefix_sum, block_residual, prefix_delta)
        core = mono.kda_mono_decode(*args, **kw)
        if layer.is_block_write_layer:  # the prefix restarts at the attention's output
            prefix_sum = torch.empty_like(prefix_sum)
        return (
            prefix_sum,
            block_residual,
            _k2(
                layer,
                runner,
                core,
                prefix_sum,
                block_residual,
                reset=layer.is_block_write_layer,
            ),
        )

    return launch
