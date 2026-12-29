# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reads of the peers' rows by the GPU's copy engines (SDMA, one engine a link).

A pull kernel beside a product costs the product about 0.7 us a us of pull; the
copy engines cost it nothing and fill the links as well. HIP cannot issue them
from a captured graph in parallel (a batched copy is not captured, single copies
share the graph's few queues), so the copies go through ROCr's public copy call:

  host, before the step   queue(): every copy of the step, one queue an engine;
                          each waits for the `go` signal of its slot
  GPU, in the graph       one kernel a slot (pull): sets go, copies the own rows,
                          polls `done`, arms both signals again, counts the pull

A slot is the n-th pull of a forward. The host runs steps ahead of the GPU, and
ROCr drops the wait for a signal that is already 0 when the copy is queued: a copy
queued while the slot's last pull runs would start before its rows are staged. So a
slot has _SETS signal pairs in turn, and the host queues on a pair only after the
GPU has counted the pair's last pull.
"""

import ctypes
import time
from collections.abc import Callable

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_SLOTS = 256  # engine pulls a forward, at most
_SETS = 4  # steps that the host can queue ahead without waiting for the GPU
_SIGNAL_GPU_ONLY = 1  # no interrupt at completion; needed for the value's address

# Engines 0 and 1 serve the host link; the driver names even ones for the links.
_LINK_ENGINES = [1 << i for i in (*range(2, 16, 2), *range(3, 16, 2))]


class _Handle(ctypes.Structure):  # hsa_agent_t, hsa_signal_t
    _fields_ = [("handle", ctypes.c_uint64)]


class _PointerInfo(ctypes.Structure):  # hsa_amd_pointer_info_t, first fields
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("agent_base", ctypes.c_void_p),
        ("host_base", ctypes.c_void_p),
        ("bytes", ctypes.c_size_t),
        ("user_data", ctypes.c_void_p),
        ("owner", _Handle),
        ("global_flags", ctypes.c_uint32),
    ]


@triton.jit
def _peek(p):
    # An atomic add of 0 would lose the engine's decrement: a GPU atomic on host
    # memory is not atomic against it.
    return tl.inline_asm_elementwise(
        "s_sleep 1\n\tflat_load_dword $0, $1 sc0 sc1\n\t"
        "s_waitcnt vmcnt(0) lgkmcnt(0)",
        "=v,v",
        [p],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _start_copy_own_wait(
    src_a32,
    dst_a32,
    rows,
    N,
    n_tiles,
    ctas,
    signals,
    PEERS: tl.constexpr,
    SETS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Start the slot's copies, copy the own [rows, N] BF16 block, wait for the
    copies' end, arm the pair again. Addresses in 32-byte units. signals: the
    addresses of the slot's pull count and of its (go, done) pairs."""
    pid = tl.program_id(0)
    ptr = tl.pointer_type(tl.int64)
    count = tl.load(signals).to(ptr)
    s = 0
    if pid == 0:
        s = _peek(count) % SETS
    go = tl.load(signals + 1 + 2 * s).to(ptr)
    done = tl.load(signals + 2 + 2 * s).to(ptr)
    if pid == 0:
        tl.atomic_xchg(go, 0)
    sb = (src_a32 * 32).to(tl.pointer_type(tl.bfloat16))
    db = (dst_a32 * 32).to(tl.pointer_type(tl.bfloat16))
    n_ct = N // BC
    rb = tl.arange(0, BR)
    cb = tl.arange(0, BC)
    for t in range(pid, n_tiles, ctas):
        rr = (t // n_ct) * BR + rb
        c = (t % n_ct) * BC + cb
        m = (rr < rows)[:, None]
        off = rr[:, None].to(tl.int64) * N + c[None, :]
        x = tl.max_contiguous(tl.multiple_of(sb + off, [1, 16]), [1, BC])
        y = tl.max_contiguous(tl.multiple_of(db + off, [1, 16]), [1, BC])
        tl.store(y, tl.load(x, mask=m, other=0.0), mask=m)
    if pid == 0:
        while _peek(done) > 0:
            pass
        # Every wave polls: without the barrier a late one sees the pair armed
        # again and waits forever.
        tl.debug_barrier()
        tl.atomic_xchg(done, PEERS)
        tl.atomic_xchg(go, 1)
        tl.atomic_add(count, 1)


class _Slot:
    """count: finished pulls (written by the GPU); queued: pulls queued so far."""

    def __init__(self, signal: Callable, peers: int):
        _, count = signal(0)
        pairs = [(signal(1), signal(peers)) for _ in range(_SETS)]
        self.pairs = [(go, done) for (go, _), (done, _) in pairs]
        self.table = [count] + [a for go, done in pairs for a in (go[1], done[1])]
        self.count = ctypes.c_int64.from_address(count)
        self.queued = 0

    def next_pair(self) -> tuple[_Handle, _Handle]:
        while self.count.value <= self.queued - _SETS:
            time.sleep(2e-5)
        pair = self.pairs[self.queued % _SETS]
        self.queued += 1
        return pair


class SdmaCopies:
    """peers: rank -> an address of that rank's memory mapped here (hipIpc; the
    symmetric memory of torch.distributed is not known to the copy call)."""

    def __init__(
        self,
        rank: int,
        mine: int,
        peers: dict[int, int],
        dev: torch.device,
        second: bool = False,
    ):
        """second: the other engine of every link. Copies of two objects must not
        wait in one engine's queue: it runs them in the order of the host."""
        lib = self.lib = ctypes.CDLL("libhsa-runtime64.so.1")
        p, u32, u64 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64
        lib.hsa_amd_pointer_info.argtypes = [p, p, p, p, p]
        lib.hsa_amd_signal_create.argtypes = [ctypes.c_int64, u32, p, u64, p]
        lib.hsa_amd_signal_value_pointer.argtypes = [_Handle, p]
        lib.hsa_amd_memory_get_preferred_copy_engine.argtypes = [_Handle, _Handle, p]
        lib.hsa_amd_memory_async_copy_on_engine.argtypes = [
            p, _Handle, p, _Handle, ctypes.c_size_t, u32, p, _Handle, u32,
            ctypes.c_bool,
        ]  # fmt: skip
        self.rank = rank
        self.me = self._agent(mine)
        agents = {r: self._agent(a) for r, a in peers.items()} | {rank: self.me}
        self.peers = {
            r: (agents[r], self._engines(agents, r)[rank] << second)
            for r in sorted(peers)
        }
        assert not second or len(peers) < 8
        # All made here: a forward under capture cannot fill the table.
        self.slots = [_Slot(self._signal, len(peers)) for _ in range(_SLOTS)]
        self.tables = torch.tensor([x.table for x in self.slots], device=dev)
        self.jobs: list | None = None
        self.slot = 0
        self.on = True
        self.logged = 0  # gathers of the last replay

    def _engines(self, agents: dict[int, _Handle], owner: int) -> dict[int, int]:
        """Reader -> engine, one each, of the owner's GPU. A copy runs on the engine
        of its source: engines of the reader reach 80% of the links. The driver's
        choice, and a free link engine where it names one for two links; every rank
        finds the same."""
        out: dict[int, int] = {}
        rest = []
        for r in sorted(agents):
            if r == owner:
                continue
            mask = ctypes.c_uint32()
            self._check(
                self.lib.hsa_amd_memory_get_preferred_copy_engine(
                    agents[r], agents[owner], ctypes.byref(mask)
                ),
                "preferred engine",
            )
            engine = mask.value & -mask.value
            if engine and engine not in out.values():
                out[r] = engine
            else:
                rest.append(r)
        for r in rest:
            out[r] = next(e for e in _LINK_ENGINES if e not in out.values())
        return out

    @staticmethod
    def _check(status: int, what: str) -> None:
        if status:
            raise RuntimeError(f"ROCr {what} failed: {status:#x}")

    def _agent(self, address: int) -> _Handle:
        info = _PointerInfo()
        info.size = ctypes.sizeof(info)
        self._check(
            self.lib.hsa_amd_pointer_info(
                address, ctypes.byref(info), None, None, None
            ),
            "pointer info",
        )
        return info.owner

    def _signal(self, value: int) -> tuple[_Handle, int]:
        sig, ptr = _Handle(), ctypes.c_void_p()
        self._check(
            self.lib.hsa_amd_signal_create(
                value, 0, None, _SIGNAL_GPU_ONLY, ctypes.byref(sig)
            ),
            "signal",
        )
        self._check(
            self.lib.hsa_amd_signal_value_pointer(sig, ctypes.byref(ptr)),
            "signal address",
        )
        assert ptr.value is not None
        return sig, ptr.value

    def begin(self, at_replay: Callable | None, on: bool = True) -> None:
        """Start of a forward. at_replay(fn): run fn on the host before every
        replay of the graph being captured, here in the order of its segments;
        None: eager, the copies are queued as they come. on: False sends this
        forward's pulls through kernels."""
        self.on = on
        self.slot = 0
        self.jobs = None
        if at_replay is not None:
            jobs: list = []
            self.jobs = jobs
            at_replay(lambda: self.replay(jobs))

    def replay(self, jobs: list) -> None:
        """Before every replay, and once, without jobs, at its capture."""
        if len(jobs) != self.logged:
            self.logged = len(jobs)
            if jobs:
                logger.info(
                    "Kimi-K3 sequence-parallel prefill: replays queue %d gathers "
                    "on %d copy engines.",
                    len(jobs),
                    len(self.peers),
                )
        self.queue(jobs)

    def queue(self, jobs: list) -> None:
        for slot, copies in jobs:
            self.copy(*self.slots[slot].next_pair(), copies)

    def copy(self, go: _Handle, done: _Handle, copies: list) -> None:
        """copies: one (rank, to, from, bytes) a peer; they wait for go."""
        for r, dst, src, size in copies:
            agent, engine = self.peers[r]
            self._check(
                self.lib.hsa_amd_memory_async_copy_on_engine(
                    dst, self.me, src, agent, size, 1, ctypes.byref(go), done,
                    engine, True,
                ),
                "copy",
            )  # fmt: skip

    def pull(self, blocks: list[tuple[int, int]], rows: int, N: int, ctas: int) -> None:
        """blocks[r]: (address of rank r's [rows, N] BF16 block, where it goes).
        On the current stream; complete when its work is."""
        i = self.slot
        self.slot += 1
        job = (i, [(r, blocks[r][1], blocks[r][0], rows * N * 2) for r in self.peers])
        if self.jobs is None:
            self.queue([job])
        else:
            self.jobs.append(job)
        src, dst = blocks[self.rank]
        assert src % 32 == 0 and dst % 32 == 0 and N % 512 == 0
        n_tiles = triton.cdiv(rows, 16) * (N // 512)
        _start_copy_own_wait[(ctas,)](
            src // 32, dst // 32, rows, N, n_tiles, ctas,
            self.tables[i], PEERS=len(self.peers), SETS=_SETS, BR=16, BC=512, num_warps=4,
        )  # fmt: skip
