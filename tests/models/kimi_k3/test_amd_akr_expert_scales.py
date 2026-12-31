# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_KIMI_AKR_EXPERTS_SCALES2 picks which expert weights get 2-bit block scales."""

import pytest

from vllm.models.kimi_k3.amd import akr_moe_front


class _Weights:
    def __init__(self, packable=True):
        self.packable = packable
        self.calls = []

    def pack_scales(self, down):
        self.calls.append(down)
        return self.packable


@pytest.mark.parametrize(
    "value, calls",
    [
        (None, [True]),
        ("", []),
        ("off", []),
        ("0", []),
        ("w13", [False]),
        ("all", [True]),
        (" ALL ", [True]),
    ],
)
def test_setting(monkeypatch, value, calls):
    if value is None:
        monkeypatch.delenv("VLLM_KIMI_AKR_EXPERTS_SCALES2", raising=False)
    else:
        monkeypatch.setenv("VLLM_KIMI_AKR_EXPERTS_SCALES2", value)
    weights = _Weights()
    akr_moe_front.pack_scales(weights)
    assert weights.calls == calls


def test_unknown_value(monkeypatch):
    monkeypatch.setenv("VLLM_KIMI_AKR_EXPERTS_SCALES2", "w2")
    with pytest.raises(ValueError, match="off, w13 or all"):
        akr_moe_front.pack_scales(_Weights())


def test_layer_or_library_without_it_keeps_stock(monkeypatch):
    monkeypatch.setenv("VLLM_KIMI_AKR_EXPERTS_SCALES2", "all")
    akr_moe_front.pack_scales(_Weights(packable=False))
    akr_moe_front.pack_scales(object())
