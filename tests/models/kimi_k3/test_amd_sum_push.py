# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The experts' top-16 sum that stores into the owners' mailboxes itself."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import sequence_parallel
from vllm.models.kimi_k3.amd.ops import expert_prefill
from vllm.platforms import current_platform

WORLD = 8


def _stock(
    target, out, token_num, topk, model_dim, expert_mask=None, streaming_loads=False
):
    return "stock"


def test_only_a_plain_sum_goes_to_the_sink(monkeypatch):
    run = expert_prefill._streaming_sum(_stock, 0)
    slots, out = torch.zeros(6 * 16, 4, dtype=torch.bfloat16), torch.zeros(6, 4)
    out = out.bfloat16()
    seen = []
    assert run(slots, out, 6, 16, 4) == "stock"  # no sink

    def sink(x):
        seen.append(tuple(x.shape))
        return len(seen) == 1

    monkeypatch.setattr(expert_prefill, "sum_sink", sink)
    assert run(slots, out, 6, 16, 4) is None
    assert run(slots, out, 6, 16, 4) == "stock"  # the sink refused
    assert run(slots, out, 6, 16, 4, expert_mask=torch.ones(3)) == "stock"
    assert run(slots, out.float(), 6, 16, 4) == "stock"
    assert seen == [(6, 16, 4)] * 2


@pytest.mark.parametrize(
    ("switch", "world", "rows", "width", "on"),
    [
        ("1", 8, 14080, 3584, True),
        ("1", 8, 16384, 3584, True),
        ("0", 8, 16384, 3584, False),
        ("1", 4, 16384, 3584, False),
        ("1", 8, 16392, 3584, False),
        ("1", 8, 16384, 8192, False),
    ],
)
def test_which_steps(monkeypatch, switch, world, rows, width, on):
    pytest.importorskip("flydsl")
    monkeypatch.setenv("VLLM_K3_SP_EXPERT_SUM_PUSH", switch)
    runner = SimpleNamespace(moe_config=SimpleNamespace(hidden_dim=width))
    push = sequence_parallel._sum_push(SimpleNamespace(world=world), runner, rows)
    assert (push is not None) is on


def test_the_sink_is_gone_after_an_error():
    push = sequence_parallel._SumPush(SimpleNamespace(world=WORLD), 128, 512)
    with pytest.raises(RuntimeError), push:
        assert expert_prefill.sum_sink is push
        raise RuntimeError
    assert expert_prefill.sum_sink is None


def test_a_second_sum_of_the_step_stays_with_aiter():
    push = sequence_parallel._SumPush(SimpleNamespace(world=WORLD), 128, 512)
    assert not push(torch.zeros(128, 16, 256))  # another width
    assert not push(torch.zeros(64, 16, 512))  # not all rows
    push.done = object()
    assert not push(torch.zeros(128, 16, 512))


@pytest.mark.skipif(
    not current_platform.is_rocm() or not torch.cuda.is_available(),
    reason="Needs an AMD GPU",
)
@pytest.mark.parametrize("tokens", [128, 121])
def test_the_mailboxes_hold_what_the_push_writes(tokens):
    """All 8 ranks one after the other on one GPU, with 8 local mailboxes."""
    pytest.importorskip("flydsl")
    pytest.importorskip("aiter")
    from vllm.models.kimi_k3.amd.ops.sum_push import sum_push

    rows, topk, width = 128, 16, 512
    own, half = rows // WORLD, rows // WORLD // 2
    boxes = torch.full((WORLD, rows, width), 9.0, dtype=torch.bfloat16, device="cuda")
    peers = torch.tensor([b.data_ptr() for b in boxes], device="cuda")
    want = torch.zeros_like(boxes)
    for rank in range(WORLD):
        torch.manual_seed(rank)
        x = torch.randn(tokens, topk, width, device="cuda").bfloat16()
        total = torch.zeros(rows, width, device="cuda")
        for k in range(topk):
            total[:tokens] += x[:, k].float()
        for owner in range(WORLD):
            for chunk in range(2):
                a = chunk * WORLD * half + owner * half
                b = rank * own + chunk * half
                want[owner, b : b + half] = total[a : a + half].bfloat16()
        sum_push(x, peers, rank, rows)
    torch.accelerator.synchronize()
    assert torch.equal(boxes, want)
