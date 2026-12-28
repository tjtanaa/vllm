# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MAMBA_SKIP_CONNECTOR_BLOCK_STOPS: prefill chunks run past scheduler-block
boundaries. The same prompts must keep the same prefix-cache hits."""

import random
from dataclasses import replace

import pytest

from tests.v1.simple_kv_offload import test_scheduler as base
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import MambaSpec

pytestmark = pytest.mark.cpu_test

UNIT = 16  # Mamba block and hash block
DCP = 8
BLOCK = UNIT * DCP  # scheduler block
BUDGET = 256


def _engine(monkeypatch, skip, retention=0, checkpoint=1, gpu=400, cpu=400):
    """The K3.1 one-node geometry: full attention blocks sharded over DCP ranks,
    replicated Mamba states, fine-grained hits, host pool."""
    monkeypatch.setenv("VLLM_MAMBA_SKIP_CONNECTOR_BLOCK_STOPS", str(int(skip)))
    init = Scheduler.__init__

    def dcp_init(self, vllm_config, kv_cache_config, block_size, **kwargs):
        vllm_config.parallel_config.decode_context_parallel_size = DCP
        vllm_config.cache_config.prefix_cache_retention_interval = retention
        kv_cache_config.prefix_cache_retention_interval = retention
        for i, group in enumerate(kv_cache_config.kv_cache_groups):
            if isinstance(group.kv_cache_spec, MambaSpec):
                kv_cache_config.kv_cache_groups[i] = replace(
                    group,
                    kv_cache_spec=replace(
                        group.kv_cache_spec,
                        num_prefill_checkpoint_blocks=checkpoint,
                        prefill_checkpoint_alignment=UNIT if checkpoint else None,
                    ),
                )
        init(
            self,
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            block_size=BLOCK,
            **kwargs,
        )

    with monkeypatch.context() as m:
        m.setattr(Scheduler, "__init__", dcp_init)
        return base._make_mamba_offload_engine(
            num_gpu_blocks=gpu, num_cpu_blocks=cpu, block_size=UNIT
        )


def _run(engine, sched, name, tokens):
    """Returns (chunk sizes, cached tokens)."""
    chunks = []
    schedule = engine.schedule

    def spy(*args, **kwargs):
        output = schedule(*args, **kwargs)
        if name in output.num_scheduled_tokens:
            chunks.append(output.num_scheduled_tokens[name])
        return output

    engine.schedule = spy
    try:
        base._run_mamba_offload_request(engine, sched, name, tokens, UNIT)
    finally:
        engine.schedule = schedule
    return chunks, len(tokens) - sum(chunks)


def _cached(pool):
    return set(pool.cached_block_hash_to_block._cache)


@pytest.mark.parametrize(
    ("skip", "expected"),
    [(False, [BLOCK, 12]), (True, [BLOCK + 12])],
)
def test_prompt_rest_runs_in_the_same_step(monkeypatch, skip, expected):
    engine, sched = _engine(monkeypatch, skip)
    assert engine.mamba_skip_connector_block_stops is skip
    assert _run(engine, sched, "a", list(range(BLOCK + 12)))[0] == expected
    # The next turn resumes at the last hash boundary, inside a scheduler block,
    # and passes the next scheduler-block boundary in one step.
    turn = list(range(BLOCK + 12)) + [7] * BLOCK
    chunks, hit = _run(engine, sched, "b", turn)
    assert hit == BLOCK
    assert len(chunks) == (1 if skip else 2)


@pytest.mark.parametrize(
    ("retention", "checkpoint"),
    [(BLOCK, 1), (None, 1), (0, 0)],
)
def test_stops_stay_where_their_state_is_used(monkeypatch, retention, checkpoint):
    engine, _ = _engine(monkeypatch, True, retention, checkpoint)
    assert not engine.mamba_skip_connector_block_stops


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("pools", [(400, 400), (60, 400), (60, 90)])
def test_same_hits_as_with_stops(monkeypatch, seed, pools):
    """Conversations that grow, fork, resend and lose their GPU copies: every
    request finds the same cached prefix, and both pools hold the same keys."""
    gpu, cpu = pools
    arms = [_engine(monkeypatch, skip, gpu=gpu, cpu=cpu) for skip in (False, True)]
    rng = random.Random(seed)
    chats = [[rng.randrange(1000) for _ in range(rng.randrange(20, 700))]]
    steps = [0, 0]
    inside_block = 0
    for i in range(40):
        kind = rng.random()
        chat = rng.choice(chats)
        if kind < 0.15:
            chat = []
        elif kind < 0.35:  # fork: an earlier point of a known prompt
            chat = chat[: rng.randrange(1, len(chat) + 1)]
        new = [rng.randrange(1000) for _ in range(rng.choice((0, 3, 40, 130, 400)))]
        tokens = (chat + new)[:1500] or [1]
        chats.append(tokens)
        reset = rng.random() < 0.25
        out = []
        for arm, (engine, sched) in enumerate(arms):
            if reset:
                assert engine.kv_cache_manager.reset_prefix_cache()
            chunks, hit = _run(engine, sched, f"r{i}", tokens)
            assert max(chunks) <= BUDGET
            steps[arm] += len(chunks)
            out.append(
                (
                    hit,
                    _cached(engine.kv_cache_manager.block_pool),
                    _cached(sched.cpu_block_pool),
                )
            )
        assert out[0][0] == out[1][0], (i, len(tokens), out[0][0], out[1][0])
        assert out[0][1:] == out[1][1:], (i, len(tokens))
        inside_block += out[0][0] % BLOCK != 0
    assert steps[1] < steps[0] and inside_block > 5
