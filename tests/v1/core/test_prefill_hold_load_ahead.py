# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_PREFILL_HOLD_LOAD_AHEAD: async KV loads start while prefill is held."""

import pytest

from tests.v1.core.test_scheduler import _decode_one
from tests.v1.core.utils import create_requests, create_scheduler, mock_kv
from vllm.v1.core.sched import scheduler as scheduler_module
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test

INTERVAL = 8
POOL_HIT = 48


def _held_scheduler(monkeypatch, enabled=True, connector=True, **kwargs):
    """Four requests decode; prefill is held for the next INTERVAL - 1 steps.
    Requests named load* have POOL_HIT tokens in the external pool."""
    monkeypatch.setenv("VLLM_PREFILL_HOLD_LOAD_AHEAD", str(int(enabled)))
    s = create_scheduler(
        max_num_seqs=16,
        prefill_schedule_interval=INTERVAL,
        use_kv_connector=mock_kv(matched_tokens=POOL_HIT, is_async=True)
        if connector
        else None,
        num_blocks=200,
        block_size=16,
        enable_prefix_caching=True,
        **kwargs,
    )
    lookups = []
    if connector:

        def lookup(request, num_computed):
            lookups.append(request.request_id)
            hit = POOL_HIT if request.request_id.startswith("load") else 0
            return hit, hit > 0

        monkeypatch.setattr(s.connector, "get_num_new_matched_tokens", lookup)
    decodes = [f"d{i}" for i in range(4)]
    for r in create_requests(4, num_tokens=8, max_tokens=500, req_ids=decodes):
        s.add_request(r)
    output = s.schedule()
    assert set(output.num_scheduled_tokens) == set(decodes)
    _decode_one(s, output, decodes)
    lookups.clear()
    return s, lookups


def _add(s, *names):
    # Distinct prompts: request i of a batch repeats token i.
    made = create_requests(12, num_tokens=112, req_ids=[f"_{i}" for i in range(12)])
    out = []
    for name in names:
        r = made[5 + len(s.requests) - 4]
        r.request_id = name
        s.add_request(r)
        out.append(r)
    return out


def _step(s):
    output = s.schedule()
    _decode_one(s, output, list(output.num_scheduled_tokens))
    return output.num_scheduled_tokens


@pytest.mark.parametrize("enabled", [False, True])
def test_load_starts_behind_a_held_prefill(monkeypatch, enabled):
    s, _ = _held_scheduler(monkeypatch, enabled)
    calc, load = _add(s, "calc", "load")
    assert "calc" not in _step(s)
    assert (load.status == RequestStatus.WAITING_FOR_REMOTE_KVS) is enabled
    assert calc.status == RequestStatus.WAITING


def test_loaded_request_does_not_block_the_next_load(monkeypatch):
    s, _ = _held_scheduler(monkeypatch)
    first, second = _add(s, "load1", "load2")
    s.waiting.remove_request(second)
    _step(s)
    s.finished_recving_kv_req_ids.add("load1")
    s.waiting.add_request(second)
    _step(s)
    assert first.status == RequestStatus.WAITING
    assert list(s.kv_holding_waiting) == [first, second]
    assert second.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_order_cadence_and_lookups(monkeypatch):
    """Passed-over requests keep their order, compute at the same release step,
    and are looked up once in a hold."""
    s, lookups = _held_scheduler(monkeypatch)
    a, load, b = _add(s, "calc_a", "load", "calc_b")
    for _ in range(INTERVAL - 1):
        assert set(_step(s)) == {"d0", "d1", "d2", "d3"}
        assert list(s.waiting) == [a, b]
        assert not s.deferred_waiting - {load}
        if load.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            s.finished_recving_kv_req_ids.add("load")
    assert lookups == ["calc_a", "load", "calc_b"]
    scheduled = _step(s)
    assert scheduled["load"] == 112 - POOL_HIT
    assert scheduled["calc_a"] == scheduled["calc_b"] == 112


def test_no_early_load_when_kv_is_full(monkeypatch):
    s, _ = _held_scheduler(monkeypatch)
    monkeypatch.setattr(scheduler_module, "LOAD_AHEAD_MAX_KV_USAGE", 0.0)
    _, load = _add(s, "calc", "load")
    _step(s)
    assert load.status == RequestStatus.WAITING


def test_abort_during_and_after_an_early_load(monkeypatch):
    s, _ = _held_scheduler(monkeypatch)
    free = s.kv_cache_manager.block_pool.get_num_free_blocks
    _, loading, loaded = _add(s, "calc", "load1", "load2")
    before = free()
    _step(s)
    s.finished_recving_kv_req_ids.add("load2")
    _step(s)
    assert loaded.status == RequestStatus.WAITING
    held = free()
    s.finish_requests(["load1", "load2"], RequestStatus.FINISHED_ABORTED)
    # The running transfer still writes load1's blocks; load2's are free.
    assert held < free() < before
    assert "load1" in s.requests and "load2" not in s.requests
    s._free_blocks(s.requests["load1"])  # what finished_recving does
    assert free() == before
    assert not s.kv_holding_waiting
    _step(s)


def test_failed_early_load_is_recomputed(monkeypatch):
    s, _ = _held_scheduler(monkeypatch)
    _, load = _add(s, "calc", "load")
    _step(s)
    free = s.kv_cache_manager.block_pool.get_num_free_blocks()
    # All of the load failed: nothing is computed, and the pool has no copy.
    load.num_computed_tokens = 0
    s.failed_recving_kv_req_ids.add("load")
    s.finished_recving_kv_req_ids.add("load")
    monkeypatch.setattr(
        s.connector, "get_num_new_matched_tokens", lambda request, n: (0, False)
    )
    for _ in range(INTERVAL - 2):
        assert "load" not in _step(s)
    assert s.kv_cache_manager.block_pool.get_num_free_blocks() > free
    scheduled = _step(s)
    assert scheduled["load"] == scheduled["calc"] == 112


def test_running_request_can_preempt_with_an_early_load(monkeypatch):
    """KV runs out in the hold: decodes preempt each other, the load keeps its
    blocks, and every request computes in the end."""
    s, _ = _held_scheduler(monkeypatch)
    _, load = _add(s, "calc", "load")
    _step(s)
    pool = s.kv_cache_manager.block_pool
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    for _ in range(40):
        _step(s)
        if s.requests["d3"].num_preemptions:
            break
    assert s.requests["d3"].num_preemptions
    assert load.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    pool.free_blocks(taken)
    s.finished_recving_kv_req_ids.add("load")
    seen = set()
    for _ in range(3 * INTERVAL):
        seen |= set(_step(s))
    assert {"calc", "load", "d3"} <= seen


def test_no_connector_is_unchanged(monkeypatch):
    s, _ = _held_scheduler(monkeypatch, connector=False)
    calc, other = _add(s, "calc", "other")
    _step(s)
    assert not s._held_prefill_ids and list(s.waiting) == [calc, other]
