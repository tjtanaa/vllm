# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streamed whole weights of the sequence-parallel prefill. CPU only: the pull
kernel runs in Triton's interpreter."""

import threading
import time
from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd.ops import weight_stream as ws
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.ops import rocm_sp_shardq as sq

W = 8
# Kimi-K3.1 at TP8: name, rows of a shard, bytes of a shard row.
PROJ_TAIL = [("down", 7168, 2 * 768), ("up", 896, 2 * 3584)]
O_PROJ = ("o_proj", 7168, 2 * 1536)
DSA = [
    ("q", 2304, 2 * 1536),
    ("g", 1536, 2 * 7168),
    ("o", 7168, 2 * 1536),
    ("uk", 12 * 128, 2 * 512),
    ("uv", 12 * 512, 2 * 128),
]


def _k31(layers=93):
    sparse = set(range(3, layers, 4)) | {layers - 1}
    proj = {u: ([] if u in sparse else [O_PROJ]) + PROJ_TAIL for u in range(1, layers)}
    return proj, {u: DSA for u in sorted(sparse)}


def test_plan_covers_every_row_once_and_in_time():
    proj, dsa = _k31()
    pulls = ws.plan_pulls(proj, dsa)
    load: dict[int, int] = {}
    for kind, need in (("proj", proj), ("dsa", dsa)):
        before = 0
        for u, shards in need.items():
            for name, rows, row_bytes in shards:
                own = [p for p in pulls if (p.kind, p.layer, p.name) == (kind, u, name)]
                got = sorted(r for p in own for r in range(p.row0, p.row0 + p.rows))
                assert got == list(range(rows))
                assert all(p.row0 % ws._BR == 0 for p in own)
                # proj: the pair of buffers holds layers u - 1 and u; dsa: the
                # buffers are free once the sparse layer before has attended.
                first = u - 1 if kind == "proj" else before
                assert all(first <= p.slot < u for p in own)
                for p in own:
                    load[p.slot] = load.get(p.slot, 0) + p.rows * row_bytes
            before = u
    # Bytes a link and layer: even, but for the last layer, which is sparse like
    # the one before it and gets all its weights beside that one.
    assert load.pop(91) < 72e6
    assert min(load.values()) > 47e6 and max(load.values()) < 51e6


@pytest.mark.skipif(not HAS_TRITON, reason="needs Triton's interpreter")
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("far", [False, True])
def test_pull_kernel(dim, far):
    """far: the owner's shard lies more than 2**32 bytes and 2**31 elements into
    its allocation, and so does the part of the whole weight that is written."""
    from triton.runtime.interpreter import InterpretedFunction

    world, R, K = 2, 48, 128
    skip = 2**31 + 2**20 if far else 0  # elements; untouched pages cost nothing
    src = [torch.empty(skip + R * K + 16, dtype=torch.bfloat16) for _ in range(world)]
    whole = (R * world, K) if dim == 0 else (R, K * world)
    dst = torch.empty(skip + R * K * world + 16, dtype=torch.bfloat16)

    def at(x):
        i = skip
        while (x.data_ptr() + 2 * i) % 32:
            i += 1
        return i

    shards = []
    for o, x in enumerate(src):
        shards.append(x[at(x) : at(x) + R * K].view(R, K))
        shards[-1].copy_(torch.randn(R, K, generator=torch.Generator().manual_seed(o)))
    out = dst[at(dst) : at(dst) + R * K * world].view(whole)
    out.fill_(7)
    table = torch.tensor([s.data_ptr() // 32 for s in shards], dtype=torch.int64)
    ctas = 2 * world
    pull = InterpretedFunction(ws._pull.fn)
    for row0, rows in ((0, 32), (32, 16)):
        pull[(ctas,)](
            table, out.data_ptr() // 32, 0, row0, rows, K, whole[1],
            R if dim == 0 else 0, K if dim == 1 else 0,
            rows // ws._BR * (K // 64) * world, ctas,
            WORLD=world, BR=ws._BR, BC=64, num_warps=4,
        )  # fmt: skip
        if row0 == 0:  # nothing outside the asked rows
            block = out[32:48] if dim == 0 else out[32:]
            assert bool((block == 7).all())
    assert torch.equal(out, torch.cat(shards, dim=dim))


@pytest.mark.parametrize(
    "words, text",
    [
        ([5, 4, 17, 16], "rank 3: the pull of whole weights beside layer 17"),
        ([5, 4, 17, 17], "the last beside layer 17"),
    ],
)
def test_watchdog_names_rank_and_layer(monkeypatch, words, text):
    monkeypatch.setattr(ws, "_BYSTANDER_SECONDS", 0.1)
    ended = threading.Event()
    dog = ws._Watchdog(
        torch.tensor(words, dtype=torch.int32), 3, 0.05, lambda c: ended.set(), 0.01
    )
    dog.start()
    assert ended.wait(5)
    assert text in dog.message(words)


def test_watchdog_lets_the_rank_with_the_open_pull_speak_first(monkeypatch):
    monkeypatch.setattr(ws, "_BYSTANDER_SECONDS", 0.5)
    order: list[int] = []

    def report(rank):
        return lambda c: order.append(rank)

    dogs = [
        ws._Watchdog(
            torch.tensor([5, 4, 7, done], dtype=torch.int32),
            rank,
            0.05,
            report(rank),
            0.01,
        )
        for rank, done in ((0, 7), (2, 6))
    ]
    for d in dogs:
        d.start()
    for d in dogs:
        d.join(5)
    assert order == [2, 0]


def test_watchdog_is_quiet_between_steps_and_while_moving():
    ended, words = threading.Event(), torch.tensor([4, 4, 9, 9], dtype=torch.int32)
    ws._Watchdog(words, 0, 0.2, lambda c: ended.set(), 0.01).start()
    assert not ended.wait(0.6)  # idle server
    words[0] = 5
    for i in range(8):
        words[2] = words[3] = i
        assert not ended.wait(0.1)  # slow, but moving


def test_watchdog_forgives_a_step_that_was_given_up():
    ended = threading.Event()
    with torch.inference_mode():  # as in the worker: the thread must not write
        words = torch.tensor([5, 4, 9, 9], dtype=torch.int32)
    asked, busy = threading.Event(), [False]
    late = [True] * 3  # ROCm: an idle stream first says busy

    def is_busy():
        if late:
            return late.pop()
        asked.set()
        return busy[0]

    dog = ws._Watchdog(words, 0, 0.05, lambda c: ended.set(), 0.01, is_busy)
    dog.start()
    assert asked.wait(15) and not ended.wait(0.3) and dog.is_alive()
    with torch.inference_mode():
        words[0], words[1] = 6, 5  # a later step that ends
    assert not ended.wait(0.3)
    busy[0] = True
    with torch.inference_mode():
        words[0] = 7  # and one that hangs
    assert ended.wait(15)


def test_watchdog_sees_a_stall_after_a_slow_step_that_ended():
    ended, asked, busy = threading.Event(), threading.Event(), [False]
    with torch.inference_mode():
        words = torch.tensor([1, 0, 0, 0], dtype=torch.int32)

    def is_busy():
        asked.set()
        return busy[0]

    dog = ws._Watchdog(words, 0, 0.05, lambda c: ended.set(), 0.01, is_busy)
    dog.start()
    assert asked.wait(15)
    time.sleep(0.2)
    with torch.inference_mode():
        words[1] = 1  # it was only slow: a kernel was compiled in between
    time.sleep(0.2)
    busy[0] = True
    with torch.inference_mode():
        words[0] = 2
    assert ended.wait(15)


class _Event:
    def record(self, stream):
        pass


def _bare(monkeypatch, segment):
    s = object.__new__(ws.WeightStream)
    s.rank, s._ev = 2, {4: (_Event(), segment)}
    return s


def test_wait_refuses_an_event_of_another_graph_segment(monkeypatch):
    s = _bare(monkeypatch, (1, 0, 0))
    monkeypatch.setattr(ws, "_segment", lambda: (1, 1, 1))
    with pytest.raises(RuntimeError, match="rank 2, layer 5"):
        s.wait(5)


def test_mapping_refuses_a_capture(monkeypatch):
    monkeypatch.setattr(ws, "_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="eager execution"):
        ws.WeightStream(None, None, 0, None, {}, {})


def test_small_steps_take_the_old_path(monkeypatch):
    s = object.__new__(ws.WeightStream)
    w = torch.zeros(1)
    s._by_weight, s.pulls = {id(w): "whole"}, {0: [ws.Pull(0, 1, "proj", "up", 0, 16)]}
    s._ptrs, s._ev, s.words = [(w, w.data_ptr())], {}, None
    monkeypatch.setattr(ws, "_add_word", {(1,): lambda *a, **k: None})
    s.begin_step(ws.STREAM_MIN_TOKENS - 128)
    assert s.proj(w) is None
    s.ahead(0)  # issues nothing: this object has no side stream
    monkeypatch.setenv("VLLM_K3_SP_SHARDQ", "1")
    rows = ws.STREAM_MIN_TOKENS
    sp = SimpleNamespace(stream=s, world=1, own_rows=lambda rows: [])
    assert sq.begin(sp, rows - 128, rows - 200) is None
    s.begin_step(rows)
    assert s.proj(w) == "whole"
    assert sq.begin(sp, rows, rows) is not None
    sp.stream = None  # weights kept on the GPU: ShardQ at every size
    assert sq.begin(sp, 128, 128) is not None
    sq.end()


def test_own_weights_are_pulled_in_their_own_layer(monkeypatch):
    s = object.__new__(ws.WeightStream)
    pull = ws.Pull(4, 4, "own", "o_proj", 0, 7168)
    issued: list = []

    def issue(pulls, word):
        issued.append((pulls, word))
        return "event"

    s.own_pulls, s.on = {4: [pull]}, True
    monkeypatch.setattr(s, "_issue", issue)
    assert s.beside_input(3) is None and s.beside_input(4) == "event"
    assert issued == [([pull], 4 + ws._OWN)]  # its own number for the watchdog
    s.on = False  # a small step
    assert s.beside_input(4) is None and len(issued) == 1


def test_plan_without_o_proj_leaves_the_slots_lighter():
    proj, dsa = _k31()
    proj = {u: [x for x in v if x is not O_PROJ] for u, v in proj.items()}
    row_bytes = {("proj", n): b for n, _, b in PROJ_TAIL}
    row_bytes |= {("dsa", n): b for n, _, b in DSA}
    load: dict[int, int] = {}
    for p in ws.plan_pulls(proj, dsa):
        load[p.slot] = load.get(p.slot, 0) + p.rows * row_bytes[p.kind, p.name]
    del load[91]
    assert max(load.values()) < 36e6


def test_a_moved_weight_is_refused():
    s, w = object.__new__(ws.WeightStream), torch.zeros(1)
    s._ptrs = [(w, w.data_ptr() + 64)]
    with pytest.raises(RuntimeError, match="a weight moved"):
        s.begin_step(16384)
