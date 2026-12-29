# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The buffer that the key search's logits and the KV gather take in turn."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.models.kimi_k3.amd import sequence_parallel
from vllm.models.kimi_k3.amd.ops import fp4_indexer_prefill, prefill_scratch
from vllm.models.kimi_k3.amd.ops.prefill_scratch import PrefillScratch

KIB = 1024
CPU = torch.device("cpu")


@pytest.fixture
def shared(monkeypatch):
    monkeypatch.setenv("VLLM_K3_SP_PREFILL_SCRATCH_MIB", "1")
    scratch = PrefillScratch(64 * KIB, CPU, debug=True)
    monkeypatch.setattr(sequence_parallel, "_state", SimpleNamespace(scratch=scratch))
    return scratch


def _group(world=4):
    """Rank 1 of `world`; the others send its rows plus the distance in rank."""

    def all_gather(rows, dim, out=None):
        result = torch.cat([rows + r - 1 for r in range(world)])
        return result if out is None else out.copy_(result)

    return SimpleNamespace(
        world_size=world,
        all_gather=all_gather,
        device_communicator=SimpleNamespace(all_gather=all_gather),
    )


def test_logits_and_kv_take_turns_in_one_buffer(shared):
    address = shared.buf.data_ptr()
    rows = torch.arange(1, 65, dtype=torch.uint8).view(4, 16)
    for _ in range(3):
        logits = fp4_indexer_prefill.empty_logits(16, 256, CPU)
        assert logits.shape == (16, 256) and logits.data_ptr() == address
        assert logits.isnan().all()  # nothing of the last gather is readable
        logits.zero_()
        del logits
        gathered = prefill_scratch.gather_rows(_group(), rows)
        assert gathered.data_ptr() == address
        assert torch.equal(gathered, _group().all_gather(rows, 0))
        assert (shared.buf[gathered.numel() :] == 0xFF).all()
        del gathered
    assert shared.served == {"logits": 3, "kv": 3}


def test_a_live_tensor_keeps_the_buffer(shared):
    address = shared.buf.data_ptr()
    rows = torch.ones(4, 16, dtype=torch.uint8)
    part = fp4_indexer_prefill.empty_logits(16, 256, CPU)[3:5].fill_(7)
    gathered = prefill_scratch.gather_rows(_group(), rows)
    assert gathered.data_ptr() != address and (part == 7).all()
    del part
    gathered = prefill_scratch.gather_rows(_group(), rows)
    assert gathered.data_ptr() == address
    assert fp4_indexer_prefill.empty_logits(16, 256, CPU).data_ptr() != address
    assert torch.equal(gathered, _group().all_gather(rows, 0))


@pytest.mark.parametrize(
    "rows, width, served",
    [
        (512, 32, 512),
        (512, 64, 256),
        (512, 100, 160),  # 163 fit
        (512, 256, None),  # 64 would: below the smallest tile
        (32, 512, 32),
        (33, 512, None),
    ],
)
def test_logits_over_the_size_get_smaller_tiles(shared, rows, width, served):
    logits = fp4_indexer_prefill.empty_logits(rows, width, CPU)
    inside = logits.data_ptr() == shared.buf.data_ptr()
    assert inside == (served is not None)
    assert logits.shape == (served or rows, width)


def test_a_larger_gather_grows_the_buffer_once(shared):
    rows = torch.arange(2048 * 16).remainder(251).to(torch.uint8).view(2048, 16)
    for _ in range(2):
        gathered = prefill_scratch.gather_rows(_group(), rows)
        assert shared.buf.numel() == 128 * KIB
        assert gathered.data_ptr() == shared.buf.data_ptr()
        assert torch.equal(gathered, _group().all_gather(rows, 0))
        del gathered
    assert fp4_indexer_prefill.empty_logits(512, 64, CPU).shape == (512, 64)


def test_no_room_to_grow_keeps_the_old_size(shared, monkeypatch):
    empty = torch.empty

    def short(size, **kwargs):
        if size == 128 * KIB:
            raise torch.OutOfMemoryError
        return empty(size, **kwargs)

    monkeypatch.setattr(prefill_scratch.torch, "empty", short)
    rows = torch.ones(2048, 16, dtype=torch.uint8)
    gathered = prefill_scratch.gather_rows(_group(), rows)
    assert torch.equal(gathered, _group().all_gather(rows, 0))
    assert shared.buf.numel() == 64 * KIB and shared._free()


def test_off_and_a_state_from_before_a_hot_swap(monkeypatch):
    rows = torch.ones(4, 16, dtype=torch.uint8)
    monkeypatch.setattr(sequence_parallel, "_state", SimpleNamespace())
    for mib in ("0", "1"):
        monkeypatch.setenv("VLLM_K3_SP_PREFILL_SCRATCH_MIB", mib)
        assert prefill_scratch.current() is None
        assert prefill_scratch.gather_rows(_group(), rows).shape == (16, 16)
    monkeypatch.setenv("VLLM_ROCM_MLA_FP8_KV", "1")
    assert prefill_scratch.create(CPU) is None


def test_communicator_gathers_into_out(tmp_path):
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path}/init", rank=0, world_size=1
    )
    try:
        comm = SimpleNamespace(world_size=1, device_group=dist.group.WORLD)
        rows = torch.arange(32, dtype=torch.uint8).view(4, 8)
        out = torch.zeros(4, 8, dtype=torch.uint8)
        got = DeviceCommunicatorBase.all_gather(comm, rows, 0, out)
        assert got.data_ptr() == out.data_ptr() and torch.equal(out, rows)
    finally:
        dist.destroy_process_group()
