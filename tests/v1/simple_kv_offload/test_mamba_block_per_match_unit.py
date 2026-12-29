# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MAMBA_BLOCK_PER_MATCH_UNIT: Mamba cache blocks smaller than the attention
blocks. Hits land closer to the end of a prompt, at no extra prefill step, and
every resumed request reads the state and the KV entries of its own prefix."""

import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.v1.simple_kv_offload import test_scheduler as base
from vllm.model_executor.layers.mamba.checkpoint import (
    compute_mamba_prefill_checkpoints,
)
from vllm.platforms.interface import Platform
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import MambaSpec

pytestmark = pytest.mark.cpu_test

ALIGN = 16  # prefill checkpoint alignment
ATTN = 64  # attention block of one DCP rank, and the Mamba block by default
DCP = 4
BLOCK = ATTN * DCP


@pytest.mark.parametrize(
    ("on", "unit", "alignment", "dcp", "expected"),
    [
        (False, 576, 64, 8, 1152),
        (True, 576, 64, 8, 576),
        (True, 128, 64, 8, 128),
        (True, 1152, 64, 8, 1152),
        (True, None, 64, 8, 1152),
        (True, 288, 64, 8, 1152),  # off the checkpoint grid
        (True, 512, 64, 8, 1152),  # does not divide the attention block
        (True, 576, None, 8, 1152),  # no prefill checkpoints
        (True, 576, 64, 1, 1152),  # fine-grained hits would turn off
    ],
)
def test_block_size_choice(monkeypatch, on, unit, alignment, dcp, expected):
    monkeypatch.setenv("VLLM_MAMBA_BLOCK_PER_MATCH_UNIT", str(int(on)))
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=1152, prefix_match_unit=unit),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )
    assert Platform._resolve_mamba_block_size(config, alignment) == expected


class _Worker:
    """What the workers keep in each block: a Mamba block holds the state after
    one prefix, an attention block holds one entry a position. Checks at every
    chunk that the request reads its own prefix."""

    def __init__(self, engine, unit):
        self.unit = unit
        self.gpu, self.cpu = {}, {}
        self.tables, self.prompts = {}, {}
        self.schedule = engine.schedule
        engine.schedule = self

    def _copy(self, src_pool, src, dst_pool, dst):
        content = src_pool[src]
        dst_pool[dst] = dict(content) if isinstance(content, dict) else content

    def __call__(self, *args, **kwargs):
        out = self.schedule(*args, **kwargs)
        meta = out.kv_connector_metadata
        for cpu, gpu in zip(meta.load_cpu_blocks, meta.load_gpu_blocks):
            self._copy(self.cpu, cpu, self.gpu, gpu)
        for copy in out.kv_cache_block_copies or ():
            self._copy(self.gpu, copy[0], self.gpu, copy[1])
        starts = {}
        for new in out.scheduled_new_reqs:
            self.tables[new.req_id] = [list(ids) for ids in new.block_ids]
            self.prompts[new.req_id] = tuple(new.prompt_token_ids)
            starts[new.req_id] = new.num_computed_tokens
        cached = out.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            for row, ids in zip(self.tables[req_id], cached.new_block_ids[i] or ()):
                row.extend(ids)
            starts[req_id] = cached.num_computed_tokens[i]
        for req_id, num_tokens in out.num_scheduled_tokens.items():
            self._forward(req_id, starts[req_id], starts[req_id] + num_tokens)
        for gpu, cpu in zip(meta.store_gpu_blocks, meta.store_cpu_blocks):
            self._copy(self.gpu, gpu, self.cpu, cpu)
        return out

    def _forward(self, req_id, start, end):
        prompt = self.prompts[req_id]
        kv, state = self.tables[req_id]
        if start:
            assert self.gpu[state[(start - 1) // self.unit]] == prompt[:start]
            for pos in range(start):
                assert self.gpu[kv[pos // BLOCK]][pos % BLOCK] == prompt[: pos + 1]
        for pos in range(start, end):
            if pos % BLOCK == 0 or not isinstance(self.gpu.get(kv[pos // BLOCK]), dict):
                self.gpu[kv[pos // BLOCK]] = {}
            self.gpu[kv[pos // BLOCK]][pos % BLOCK] = prompt[: pos + 1]
        (offset,), (col,) = compute_mamba_prefill_checkpoints(
            [end],
            [end - start],
            hash_block_size=self.unit,
            mamba_block_size=self.unit,
            checkpoint_alignment=ALIGN,
            drop_eagle_block=False,
            cache_hit_alignment_tokens=self.unit,
        )
        if offset and state[col] != 0:
            self.gpu[state[col]] = prompt[: start + offset]
        assert state[(end - 1) // self.unit] != 0
        self.gpu[state[(end - 1) // self.unit]] = prompt[:end]


def _engine(monkeypatch, unit, gpu=400, cpu=400):
    """The K3.1 one-node geometry with Mamba and hash blocks of `unit` tokens."""
    monkeypatch.setenv("VLLM_MAMBA_SKIP_CONNECTOR_BLOCK_STOPS", "1")
    init = Scheduler.__init__

    def dcp_init(self, vllm_config, kv_cache_config, block_size, **kwargs):
        vllm_config.parallel_config.decode_context_parallel_size = DCP
        kv_cache_config.prefix_cache_retention_interval = 0
        groups = kv_cache_config.kv_cache_groups
        for i, group in enumerate(groups):
            spec = group.kv_cache_spec
            if isinstance(spec, MambaSpec):
                spec = replace(
                    spec,
                    block_size=unit,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=ALIGN,
                )
            else:
                spec = replace(spec, block_size=ATTN)
            groups[i] = replace(group, kv_cache_spec=spec)
        kwargs["hash_block_size"] = unit
        init(
            self,
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            block_size=BLOCK,
            **kwargs,
        )

    with monkeypatch.context() as m:
        m.setattr(Scheduler, "__init__", dcp_init)
        engine, sched = base._make_mamba_offload_engine(
            num_gpu_blocks=gpu,
            num_cpu_blocks=cpu,
            block_size=unit,
            hash_block_size=unit,
        )
    assert engine.mamba_skip_connector_block_stops
    return engine, sched, _Worker(engine, unit)


def _run(arm, name, tokens):
    """Returns (steps, cached tokens)."""
    engine, sched, worker = arm
    chunks = []
    forward = worker._forward

    def spy(req_id, start, end):
        chunks.append((start, end))
        forward(req_id, start, end)

    worker._forward = spy
    try:
        base._run_mamba_offload_request(engine, sched, name, tokens, worker.unit)
    finally:
        worker._forward = forward
    return len(chunks), chunks[0][0]


@pytest.mark.parametrize("unit", [16, 32, 64])
@pytest.mark.parametrize("lose_gpu_copies", [False, True])
@pytest.mark.parametrize("prompt_len", [200, 250, 320, 336, 480])
def test_next_turn_resumes_at_last_unit(monkeypatch, unit, lose_gpu_copies, prompt_len):
    arm = _engine(monkeypatch, unit)
    prompt = list(range(prompt_len))
    _run(arm, "a", prompt)
    if lose_gpu_copies:
        assert arm[0].kv_cache_manager.reset_prefix_cache()
    assert _run(arm, "b", prompt + [7] * 20) == (1, (prompt_len - 1) // unit * unit)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("pools", [(400, 400), (60, 400), (60, 90)])
def test_random_chats_read_their_own_prefix(monkeypatch, seed, pools):
    """Conversations that grow, fork, resend and lose their GPU copies."""
    arms = [_engine(monkeypatch, unit, *pools) for unit in (ATTN, 16)]
    rng = random.Random(seed)
    chats = [[rng.randrange(1000) for _ in range(rng.randrange(20, 700))]]
    steps, hits = [0, 0], [0, 0]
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
        for j, arm in enumerate(arms):
            if reset:
                assert arm[0].kv_cache_manager.reset_prefix_cache()
            num_steps, hit = _run(arm, f"r{i}", tokens)
            steps[j] += num_steps
            hits[j] += hit
    assert hits[1] >= hits[0]
    assert steps[1] <= steps[0] + 3
