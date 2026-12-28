# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.models.kimi_k3.amd import akr_config, akr_dsa


def test_prologue_stays_on_with_fp8_kv(monkeypatch):
    """576-byte KV records switch off the entries that read 656-byte ones, not the
    prologue, which only writes them."""
    monkeypatch.setattr(akr_config, "on", lambda switch: True)
    monkeypatch.setenv("VLLM_ROCM_DCP_SHARDQ", "0")
    monkeypatch.setenv("VLLM_ROCM_MLA_FP8_KV", "1")
    assert akr_dsa.on("PROLOGUE")
    assert not akr_dsa.on("SPARSE_MLA")
