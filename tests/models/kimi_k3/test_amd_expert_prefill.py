# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The small changes to AITER's prefill experts: off switches and routing."""

import math
import sys
from types import ModuleType
from typing import Any

import pytest

from vllm.models.kimi_k3.amd.ops import expert_prefill


@pytest.fixture
def aiter_stub(monkeypatch):
    names = ("moe_kernels", "mxfp4_gemm1_kernels")
    mods: dict[str, Any] = {n: ModuleType(f"aiter.ops.flydsl.{n}") for n in names}
    package: Any = ModuleType("aiter.ops.flydsl")
    ops: Any = ModuleType("aiter.ops")
    aiter: Any = ModuleType("aiter")
    aiter.ops, ops.flydsl = ops, package
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.ops", ops)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl", package)
    for n, mod in mods.items():
        setattr(package, n, mod)
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    def total(target, out, token_num, *args, streaming_loads=False):
        return streaming_loads

    def compiled(BM, use_nt, inline_quant, act="silu"):
        return BM

    mods["moe_kernels"]._run_moe_reduction = total
    mods["mxfp4_gemm1_kernels"]._get_compiled_mxfp4_gemm1_port = compiled
    expert_prefill.install.cache_clear()
    yield mods["moe_kernels"], mods["mxfp4_gemm1_kernels"], total, compiled
    expert_prefill.install.cache_clear()


def test_off(monkeypatch, aiter_stub):
    moe, part1, total, compiled = aiter_stub
    monkeypatch.setenv("VLLM_K3_SP_EXPERT_SUM_STREAM_MIN_ROWS", "0")
    monkeypatch.setenv("VLLM_K3_SP_EXPERT_ONE_RCP", "0")
    expert_prefill.install()
    assert moe._run_moe_reduction is total
    assert part1._get_compiled_mxfp4_gemm1_port is compiled


def test_sum_streams_from_min_rows(monkeypatch, aiter_stub):
    moe, part1, _, compiled = aiter_stub
    monkeypatch.setenv("VLLM_K3_SP_EXPERT_SUM_STREAM_MIN_ROWS", "3072")
    monkeypatch.setenv("VLLM_K3_SP_EXPERT_ONE_RCP", "0")
    expert_prefill.install()
    expert_prefill.install()  # once a process
    assert not moe._run_moe_reduction(None, None, 3071)
    assert moe._run_moe_reduction(None, None, 3072)
    assert part1._get_compiled_mxfp4_gemm1_port is compiled


def test_other_activations_stay_with_aiter(aiter_stub):
    _, _, _, compiled = aiter_stub
    assert expert_prefill._one_rcp(compiled)(64, False, False, act="silu") == 64


def test_identity():
    for g in (-30.0, -3.0, -0.1, 0.0, 0.7, 5.0, 40.0):
        for u in (-90.0, -2.0, 0.0, 1.5, 60.0):
            a, b = math.exp(-g / 2), math.exp(-2 * u / 25)
            new = 100 * (1 - a) * (1 - b) / ((1 + a) * (1 + a * a) * (1 + b))
            old = 4 * math.tanh(g / 4) / (1 + math.exp(-g)) * 25 * math.tanh(u / 25)
            assert new == pytest.approx(old, rel=1e-9, abs=1e-9)
