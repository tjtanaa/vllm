# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cached memory goes back to the device between steps, but seldom."""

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


def make(monkeypatch, growth=0, min_room=0, cap=2000):
    monkeypatch.setenv("VLLM_TORCH_CACHE_GROWTH_MIB", str(growth))
    monkeypatch.setenv("VLLM_TORCH_CACHE_MIN_ROOM_MIB", str(min_room))
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (0, 2 * cap * MIB)
    )
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda: 0.5)
    return cache_release.CacheRelease()


def busy(release, steps):
    for _ in range(steps):
        release.step(idle=False)


def test_off_by_default(monkeypatch, torch_memory):
    monkeypatch.delenv("VLLM_TORCH_CACHE_GROWTH_MIB", raising=False)
    monkeypatch.delenv("VLLM_TORCH_CACHE_MIN_ROOM_MIB", raising=False)
    release = cache_release.CacheRelease()
    release.start()
    torch_memory["reserved"] = 9000 * MIB
    busy(release, 300)
    release.step(idle=True)
    assert torch_memory["calls"] == 0


def test_nothing_before_the_start_is_over(monkeypatch, torch_memory):
    release = make(monkeypatch, 512)
    busy(release, 300)
    release.step(idle=True)
    assert torch_memory["calls"] == 0


def test_releases_above_the_limit_only(monkeypatch, torch_memory):
    release = make(monkeypatch, 512)
    release.start()  # base 900
    assert torch_memory["calls"] == 1
    busy(release, 64)
    torch_memory["reserved"] = (900 + 512) * MIB
    release.step(idle=True)
    assert torch_memory["calls"] == 1
    torch_memory["reserved"] += MIB
    release.step(idle=True)
    assert torch_memory["calls"] == 2
    assert torch_memory["reserved"] == 900 * MIB


def test_lone_requests_seldom_pay_for_a_release(monkeypatch, torch_memory):
    # One step a request, and each of them allocates more than the limit.
    release = make(monkeypatch, 512)
    release.start()
    for _ in range(640):
        release.step(idle=False)
        torch_memory["reserved"] = 2000 * MIB
        release.step(idle=True)
    assert torch_memory["calls"] == 1 + 10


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


@pytest.mark.parametrize("idle", [True, False])
def test_releases_near_the_cap(monkeypatch, torch_memory, idle):
    release = make(monkeypatch, min_room=300)  # below the cap of 2000
    release.start()
    busy(release, 256)
    torch_memory["reserved"] = 1700 * MIB
    release.step(idle=True)
    assert torch_memory["calls"] == 1
    torch_memory["reserved"] = 1701 * MIB
    release.step(idle=idle)
    assert torch_memory["calls"] == 2


def test_a_start_near_the_cap_does_not_release_for_nothing(monkeypatch, torch_memory):
    release = make(monkeypatch, min_room=300, cap=1000)
    release.start()
    busy(release, 300)
    release.step(idle=True)
    assert torch_memory["calls"] == 1


def test_steps_without_a_request_release_once(monkeypatch, torch_memory):
    # Such steps follow each other quickly while KV loads are under way.
    release = make(monkeypatch, 512)
    release.start()
    busy(release, 64)
    torch_memory["reserved"] = torch_memory["kept"] = 2000 * MIB  # all of it live
    for _ in range(50):
        release.step(idle=True)
    assert torch_memory["calls"] == 2


def test_a_new_capture_sets_a_new_base(monkeypatch, torch_memory):
    release = make(monkeypatch, 512)
    release.start()
    torch_memory["reserved"] = torch_memory["kept"] = 2000 * MIB
    release.start()
    busy(release, 64)
    release.step(idle=True)
    assert torch_memory["calls"] == 2
