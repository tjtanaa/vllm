# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_TORCH_CACHE_GROWTH_MIB: cached memory goes back to the device between steps."""

import pytest
import torch

from vllm.v1.worker.gpu import cache_release

MIB = 1 << 20


@pytest.fixture
def torch_memory(monkeypatch):
    """reserved, how much of it empty_cache leaves, calls of empty_cache."""
    m = {"reserved": 1000 * MIB, "kept": 900 * MIB, "calls": 0}
    m["idle_device"] = True

    def empty_cache():
        assert m["idle_device"]
        m["calls"] += 1
        m["reserved"] = min(m["reserved"], m["kept"])

    monkeypatch.setattr(torch.accelerator, "memory_reserved", lambda: m["reserved"])
    monkeypatch.setattr(torch.accelerator, "empty_cache", empty_cache)
    monkeypatch.setattr(
        torch.accelerator, "synchronize", lambda: m.update(idle_device=True)
    )
    return m


def make(monkeypatch, mib):
    monkeypatch.setenv("VLLM_TORCH_CACHE_GROWTH_MIB", str(mib))
    return cache_release.CacheRelease()


def test_off_by_default(monkeypatch, torch_memory):
    monkeypatch.delenv("VLLM_TORCH_CACHE_GROWTH_MIB", raising=False)
    release = cache_release.CacheRelease()
    release.start()
    torch_memory["reserved"] = 9000 * MIB
    release.step(idle=True)
    assert torch_memory["calls"] == 0


def test_nothing_before_the_start_is_over(monkeypatch, torch_memory):
    release = make(monkeypatch, 512)
    release.step(idle=True)
    assert torch_memory["calls"] == 0


def test_releases_above_the_limit_only(monkeypatch, torch_memory):
    release = make(monkeypatch, 512)
    release.start()  # base 900
    assert torch_memory["calls"] == 1
    release.step(idle=False)
    torch_memory["reserved"] = (900 + 512) * MIB
    release.step(idle=True)
    assert torch_memory["calls"] == 1
    release.step(idle=False)
    torch_memory["reserved"] += MIB
    release.step(idle=True)
    assert torch_memory["calls"] == 2
    assert torch_memory["reserved"] == 900 * MIB


def test_a_busy_server_releases_every_256_steps(monkeypatch, torch_memory):
    release = make(monkeypatch, 512)
    release.start()
    at = []
    for i in range(700):  # every step allocates again
        before = torch_memory["calls"]
        torch_memory["idle_device"] = False  # the step before still runs
        release.step(idle=False)
        if torch_memory["calls"] > before:
            at.append(i)
        torch_memory["reserved"] = 2000 * MIB
    assert at == [256, 512]
    # The end of the requests does not wait.
    release.step(idle=True)
    assert torch_memory["calls"] == 4
    assert torch_memory["reserved"] == 900 * MIB


def test_steps_without_a_request_release_once(monkeypatch, torch_memory):
    # Such steps follow each other quickly while KV loads are under way.
    release = make(monkeypatch, 512)
    release.start()
    release.step(idle=False)
    torch_memory["reserved"] = torch_memory["kept"] = 2000 * MIB  # all of it live
    for _ in range(50):
        release.step(idle=True)
    assert torch_memory["calls"] == 2


def test_a_new_capture_sets_a_new_base(monkeypatch, torch_memory):
    release = make(monkeypatch, 512)
    release.start()
    torch_memory["reserved"] = torch_memory["kept"] = 2000 * MIB
    release.start()
    release.step(idle=False)
    release.step(idle=True)
    assert torch_memory["calls"] == 2
