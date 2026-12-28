# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whole projection weights for Kimi-K3's sequence-parallel prefill, read from
the peers one layer ahead instead of kept on every GPU.

Row projections and ShardQ multiply a rank's own rows with the WHOLE weight of
a tensor-parallel linear. Keeping those weights costs about 23 + 10 GiB a GPU
on Kimi-K3.1 at TP8. Weights never change, so a rank can read its peers' live
parameters over xGMI (IPC mappings, no second copy) while the experts of the
layer before leave the links idle.

Schedule: ``ahead(i)`` issues, on the side stream and before the experts of
layer i start, the pulls that belong beside them; ``wait(i + 1)`` at the start
of the next layer orders all of them before its first use. "proj" weights
(o_proj of KDA layers, MoE tail) are pulled in the layer before their use into
two alternating buffer sets. "dsa" weights (ShardQ) are pulled in pieces over
all layers since the last sparse layer into one buffer set. "gate" weights (the
shared experts' gate_up_proj) are pulled first in their own layer, into one
buffer: they are used behind its experts, when the side stream is past them.

Two things have hung or can hang the GPUs, and each has a guard here:
  1. Creating shared mappings inside a CUDA graph capture (__init__ raises).
  2. Waiting for an event of another graph segment: a captured graph is cut at
     every eager attention op (wait raises unless both sides are in the same
     segment).
A pull that still does not finish is reported by a watchdog with rank and
layer, and ends the worker, see _Watchdog.
"""

import ctypes
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.models.kimi_k3.amd import expert_placement
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)

# Padded tokens of a step from which weights are streamed. A smaller step takes
# the path without row projections and without ShardQ: the pulls cost the same at
# every step size, what they save grows with it. GPU step, TP4 slice of 12 layers,
# pulls cut to the link load of TP8, which has these rows a GPU at twice the
# tokens:
#   tokens at TP4 / TP8                   2K / 4K  4K / 8K  6K / 12K  8K / 16K
#   ShardQ, against both off              +3.4 %   -6.4 %
#   row projections, against ShardQ only           -3.7 %   -8.9 %    -9.1 %
#   both, against both off                                            -22.6 %
# This table is older than the kept MoE tail and own-row DSA inputs. With them
# ShardQ pays from 5K tokens at TP8. The rows of one rank decide, see
# VLLM_K3_SP_DSA_STREAM_MIN_ROWS and VLLM_K3_SP_PROJ_STREAM_MIN_ROWS.

# Workgroups per peer, as in sp_collectives: fill the link, leave the GPU to the
# experts beside the pull.
_CTAS_PER_RANK = 5
_BR = 16
# Seconds without any progress of an unfinished step before the worker ends.
STALL_SECONDS = 120.0
# A rank whose own pulls are finished waits this much longer: the first worker to
# end takes the others with it, and the rank with the open pull must speak first.
_BYSTANDER_SECONDS = 10.0


@triton.jit
def _pull(
    src_a32,
    dst_a32,
    rank,
    row0,
    rows,
    K,
    LD,
    drow,
    dcol,
    n_tiles,
    ctas,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """dst[o*drow + r, o*dcol + c] = shard_o[r, c] for the rows [row0, row0 +
    rows) of every owner o. Absolute addresses in 32-byte units: the hints give
    back the alignment that a cast from an integer loses. All offsets are inside
    one weight and computed in 64 bits."""
    pid = tl.program_id(0)
    o = (rank + 1 + pid) % WORLD
    src = (tl.load(src_a32 + o) * 32).to(tl.pointer_type(tl.bfloat16))
    # A Python int below 2**31 arrives as int32: widen before the product.
    dst = (dst_a32.to(tl.int64) * 32).to(tl.pointer_type(tl.bfloat16))
    n_ct = K // BC
    rb = tl.arange(0, BR)
    cb = tl.arange(0, BC)
    for t in range(pid, n_tiles, ctas):
        tt = t // WORLD
        rr = (tt // n_ct) * BR + rb
        m = (rr < rows)[:, None]
        r = (row0 + rr)[:, None].to(tl.int64)
        c = ((tt % n_ct) * BC + cb)[None, :]
        s = src + r * K + c
        d = dst + (r + o.to(tl.int64) * drow) * LD + o * dcol + c
        s = tl.max_contiguous(tl.multiple_of(s, [1, 16]), [1, BC])
        d = tl.max_contiguous(tl.multiple_of(d, [1, 16]), [1, BC])
        tl.store(d, tl.load(s, mask=m, other=0.0), mask=m)


@triton.jit
def _set_word(p, i, value):
    tl.store(p + i, value)


@triton.jit
def _add_word(p, i):
    tl.store(p + i, tl.load(p + i) + 1)


@dataclass(frozen=True)
class Shard:
    """This rank's part of a weight: whole = shards joined along dim (0 or 1)."""

    name: str
    weight: torch.Tensor  # [R, K], contiguous
    dim: int
    view: tuple | None = None  # shape of the whole of a dim 0 weight


@dataclass(frozen=True)
class Pull:
    """Rows [row0, row0 + rows) of every owner's shard `name` of layer `layer`,
    issued beside the experts of layer `slot`."""

    slot: int
    layer: int
    kind: str
    name: str
    row0: int
    rows: int


def plan_pulls(
    proj: dict[int, list[tuple[str, int, int]]],
    dsa: dict[int, list[tuple[str, int, int]]],
) -> list[Pull]:
    """Proj / dsa: layer -> [(name, rows R, bytes of a shard row)]. A proj weight
    of layer u goes to slot u - 1. The dsa weights of layer u are cut by rows and
    spread over the slots from the sparse layer before it (whose use of the
    buffers is over when its experts run) to u - 1, so that the slots carry
    about equal bytes."""
    pulls: list[Pull] = []
    load: dict[int, int] = {}
    for u, shards in sorted(proj.items()):
        assert u >= 1, "layer 0 has no layer before it"
        for name, rows, row_bytes in shards:
            pulls.append(Pull(u - 1, u, "proj", name, 0, rows))
            load[u - 1] = load.get(u - 1, 0) + rows * row_bytes
    before = 0
    for u, shards in sorted(dsa.items()):
        slots = list(range(before, u))
        assert slots, "a sparse layer needs a layer before it"
        left = sum(r * b for _, r, b in shards)
        # Water level: every slot is filled to the same bytes where possible.
        base = [load.get(s, 0) for s in slots]
        level, n = 0.0, len(slots)
        for n in range(len(slots), 0, -1):
            low = sorted(base)[:n]
            level = (left + sum(low)) / n
            if level >= low[-1]:
                break
        room = [max(level - b, 0.0) for b in base]
        k = 0
        for name, rows, row_bytes in shards:
            r0 = 0
            while r0 < rows:
                while k < len(slots) - 1 and room[k] < _BR * row_bytes:
                    k += 1
                n_rows = rows - r0
                if k < len(slots) - 1:
                    n_rows = min(n_rows, int(room[k] // row_bytes) // _BR * _BR)
                pulls.append(Pull(slots[k], u, "dsa", name, r0, n_rows))
                room[k] -= n_rows * row_bytes
                load[slots[k]] = load.get(slots[k], 0) + n_rows * row_bytes
                r0 += n_rows
        before = u
    return pulls


def _bc(k: int) -> int:
    for bc in (512, 256, 128, 64):
        if k % bc == 0:
            return bc
    raise ValueError(f"shard width {k} is not a multiple of 64")


def _capturing() -> bool:
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    return (
        BreakableCUDAGraphCapture.is_active()
        or torch.cuda.is_current_stream_capturing()
    )


def _segment():
    """Which graph segment is being captured; None in eager execution."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    cap = BreakableCUDAGraphCapture.current()
    if cap is not None:
        return (id(cap), cap.num_graphs, cap.num_eager_breaks)
    return "graph" if torch.cuda.is_current_stream_capturing() else None


class _Watchdog(threading.Thread):
    """Ends the worker when a step stops making progress. The GPU writes
    progress into host memory (words below), because a replayed graph runs no
    Python. A silent hang would spin in a peer's barrier until the executor's
    timeout and name neither rank nor layer."""

    BEGUN, ENDED, STARTED, DONE = range(4)

    def __init__(
        self,
        words: torch.Tensor,
        rank: int,
        seconds: float = STALL_SECONDS,
        end: Callable[[int], None] = os._exit,
        poll: float = 1.0,
        busy: Callable[[], bool] = lambda: True,
    ):
        super().__init__(name="k3-weight-stream-watchdog", daemon=True)
        self.words, self.rank, self.seconds = words, rank, seconds
        self.end, self.poll, self.busy = end, poll, busy

    def message(self, w: list[int]) -> str:
        head = f"Kimi-K3 weight stream, rank {self.rank}: "
        if w[self.STARTED] != w[self.DONE]:
            return head + (
                f"the pull of whole weights beside layer {w[self.STARTED]} has "
                f"not finished for {self.seconds:.0f} s."
            )
        return head + (
            f"a sequence-parallel prefill step has made no progress for "
            f"{self.seconds:.0f} s. All pulls issued so far are finished, the "
            f"last beside layer {w[self.DONE]}: the stall is in a later "
            "collective or kernel, or on another rank."
        )

    def _idle(self) -> bool:
        """Whether the GPU has no open work. ROCm answers "busy" to the first
        queries of a stream that is idle, so one answer does not count."""
        for _ in range(10):
            if not self.busy():
                return True
            time.sleep(self.poll)
        return False

    def run(self) -> None:
        last, since = None, time.monotonic()
        given_up = 0  # steps that never end
        while True:
            time.sleep(self.poll)
            w = self.words.tolist()
            unfinished = w[self.BEGUN] - w[self.ENDED]
            given_up = min(given_up, unfinished)  # one was only slow, and ended
            if w != last or unfinished == given_up:
                last, since = w, time.monotonic()
            elif time.monotonic() - since > self.seconds + (
                _BYSTANDER_SECONDS if w[self.STARTED] == w[self.DONE] else 0.0
            ):
                if self._idle():
                    # The step was given up: an error between its first and last
                    # graph segment (say, in the check of a hot swap) leaves it
                    # begun for ever. Nothing runs, so nothing hangs.
                    logger.warning(
                        "Kimi-K3 weight stream, rank %d: a sequence-parallel "
                        "prefill step was not finished, but the GPU is idle. "
                        "Not a stall.",
                        self.rank,
                    )
                    given_up = unfinished
                    continue
                if self.words.tolist() != w:
                    continue
                logger.error(
                    "%s Ending this worker. VLLM_K3_SP_WEIGHT_STREAM=0 keeps the "
                    "whole weights on every GPU instead.",
                    self.message(w),
                )
                self.end(1)
                return


def _peer_addresses(shards: list[torch.Tensor], tp) -> list[list[int]]:
    """Per shard the address of every rank's tensor in this process. Memory of
    a peer is mapped once per allocation. Raises on every rank if any fails."""
    from vllm.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
        cudaIpcMemHandle_t,
    )

    lib, cpu = CudaRTLibrary(), tp.cpu_group
    mine: list | str
    try:
        handles, mine = {}, []
        for x in shards:
            # (device, handle, size, offset of the storage in its allocation, ..)
            off = x.untyped_storage()._share_cuda_()[3]
            base = x.untyped_storage().data_ptr() - off
            if base not in handles:
                handles[base] = bytes(lib.cudaIpcGetMemHandle(ctypes.c_void_p(base)))
            mine.append((base, handles[base], x.data_ptr() - base, tuple(x.shape)))
    except Exception as e:  # reported on every rank below
        mine = repr(e)

    def exchange(obj):
        out = [None] * tp.world_size
        torch.distributed.all_gather_object(out, obj, group=cpu)
        bad = {r: o for r, o in enumerate(out) if isinstance(o, str)}
        if bad:
            raise RuntimeError(
                f"Kimi-K3 weight stream cannot map the peers' weights: {bad}. "
                "Set VLLM_K3_SP_WEIGHT_STREAM=0."
            )
        return out

    everyone = exchange(mine)
    result: list | str
    try:
        opened, result = {}, []
        for i, x in enumerate(shards):
            row = []
            for r, theirs in enumerate(everyone):
                base, handle, off, shape = theirs[i]
                if shape != tuple(x.shape):
                    raise ValueError(f"shard {i}: rank {r} has {shape}")
                if r == tp.rank_in_group:
                    row.append(x.data_ptr())
                    continue
                if (r, base) not in opened:
                    h = cudaIpcMemHandle_t.from_buffer_copy(handle)
                    opened[r, base] = lib.cudaIpcOpenMemHandle(h).value
                row.append(opened[r, base] + off)
            if any(a % 32 for a in row):
                raise ValueError(f"shard {i} is not 32-byte aligned")
            result.append(row)
    except Exception as e:
        result = repr(e)
    exchange(result if isinstance(result, str) else 0)
    return result  # type: ignore[return-value]


class WeightStream:
    """proj / dsa: layer -> its Shards. Collective: every rank builds it at the
    same time, in eager execution."""

    def __init__(
        self,
        side: torch.cuda.Stream,
        tp,
        rank: int,
        dev: torch.device,
        proj: dict[int, list[Shard]],
        dsa: dict[int, list[Shard]],
        gate: dict[int, list[Shard]] | None = None,
    ):
        if _capturing():
            raise RuntimeError(
                "Kimi-K3 weight stream: the peers' weights must be mapped in "
                "eager execution, not while a CUDA graph is captured."
            )
        self.side, self.rank, self.world, self.dev = side, rank, tp.world_size, dev
        all_ = {("proj", u, s.name): s for u, v in proj.items() for s in v}
        all_ |= {("dsa", u, s.name): s for u, v in dsa.items() for s in v}
        all_ |= {("gate", u, s.name): s for u, v in (gate or {}).items() for s in v}
        for key, s in all_.items():
            w = s.weight
            assert w.dtype == torch.bfloat16 and w.is_contiguous(), key
            _bc(w.shape[1])
        expert_placement.addresses_taken("the weight stream")
        addresses = _peer_addresses([s.weight for s in all_.values()], tp)
        table = torch.tensor(addresses, dtype=torch.int64) // 32
        self.src = dict(zip(all_, table.to(dev)))
        self.shards = all_
        self._ptrs = [(s.weight, s.weight.data_ptr()) for s in all_.values()]

        def shapes(d):
            return {
                u: [(s.name, s.weight.shape[0], 2 * s.weight.shape[1]) for s in v]
                for u, v in d.items()
            }

        self.pulls: dict[int, list[Pull]] = {
            u: [Pull(u, u, "gate", s.name, 0, s.weight.shape[0]) for s in v]
            for u, v in (gate or {}).items()
        }
        for p in plan_pulls(shapes(proj), shapes(dsa)):
            self.pulls.setdefault(p.slot, []).append(p)
        self.bufs: dict[tuple, torch.Tensor] = {}
        self.whole: dict[tuple, torch.Tensor] = {}
        for (kind, u, name), s in all_.items():
            # proj: layers u and u - 1 are alive together; dsa, gate: one set.
            b = (kind, name, u % 2 if kind == "proj" else 0)
            R, K = s.weight.shape
            shape = (R * self.world, K) if s.dim == 0 else (R, K * self.world)
            if b not in self.bufs:
                self.bufs[b] = torch.empty(shape, dtype=torch.bfloat16, device=dev)
            assert self.bufs[b].shape == shape, (kind, u, name)
            assert self.bufs[b].data_ptr() % 32 == 0
            self.whole[kind, u, name] = self.bufs[b]
        self._by_weight = {
            id(s.weight): self.whole[k] for k, s in all_.items() if k[0] == "proj"
        }
        self._gate = {
            id(s.weight): self.whole[k] for k, s in all_.items() if k[0] == "gate"
        }
        self._dsa_layer = {id(v[0].weight): u for u, v in dsa.items()}
        self.on = self.on_dsa = self.on_gate = False
        self._ev: dict[int, tuple] = {}
        self.words = torch.zeros(4, dtype=torch.int32).pin_memory()
        main = torch.cuda.current_stream()
        self.watchdog = _Watchdog(
            self.words, rank, busy=lambda: not (main.query() and side.query())
        )
        self.watchdog.start()
        logger.info(
            "Kimi-K3 weight stream: %d weights, buffers %.2f GB instead of %.2f GB "
            "of whole weights; at most %.1f MB a link and layer.",
            len(all_),
            sum(b.numel() for b in self.bufs.values()) * 2e-9,
            sum(s.weight.numel() for s in all_.values()) * self.world * 2e-9,
            max(self.slot_bytes(i) for i in self.pulls) * 1e-6,
        )

    def slot_bytes(self, slot: int) -> int:
        """Bytes a link carries beside layer `slot` with all kinds on."""
        return sum(
            2 * p.rows * self.shards[p.kind, p.layer, p.name].weight.shape[1]
            for p in self.pulls.get(slot, ())
        )

    def begin_step(self, rows: int) -> None:
        """Start of a sequence-parallel forward of `rows` padded tokens."""
        for w, ptr in self._ptrs:
            if w.data_ptr() != ptr:
                raise RuntimeError(
                    "Kimi-K3 weight stream: a weight moved after its address "
                    "went to the peers (weight reload or sleep mode)."
                )
        own = rows // self.world
        self.on = own >= envs.VLLM_K3_SP_PROJ_STREAM_MIN_ROWS
        self.on_dsa = own >= envs.VLLM_K3_SP_DSA_STREAM_MIN_ROWS
        self.on_gate = 0 < envs.VLLM_K3_SP_GATE_STREAM_MIN_ROWS <= own
        self._ev.clear()
        _add_word[(1,)](self.words, _Watchdog.BEGUN, num_warps=1)

    def end_step(self) -> None:
        _add_word[(1,)](self.words, _Watchdog.ENDED, num_warps=1)

    def proj(self, weight: torch.Tensor) -> torch.Tensor | None:
        """The whole of a "proj" weight, valid in its own layer. None: this step
        or this weight takes the path without row projections."""
        return self._by_weight.get(id(weight)) if self.on else None

    def gate(self, weight: torch.Tensor) -> torch.Tensor | None:
        """The whole of a "gate" weight, valid once this layer's pulls are over
        and until the next layer's start. None: this step or weight has none."""
        return self._gate.get(id(weight)) if self.on_gate else None

    def dsa(self, own: list[Shard]) -> dict | None:
        """ShardQ's whole weights of the sparse layer with these shards, as views
        of the one "dsa" buffer set: valid inside that layer's attention op."""
        u = self._dsa_layer.get(id(own[0].weight))
        if u is None:
            return None
        return {
            s.name: self.whole["dsa", u, s.name].view(s.view or (-1, s.weight.shape[1]))
            if s.dim == 0
            else self.whole["dsa", u, s.name]
            for s in own
        }

    def ahead(self, i: int) -> None:
        """Issue the pulls of slot i. Call before the experts of layer i start,
        when everything of layer i that reads streamed attention weights and all
        work of layer i - 1 has been issued."""
        on = {"proj": self.on, "dsa": self.on_dsa, "gate": self.on_gate}
        pulls = [p for p in self.pulls.get(i, ()) if on[p.kind]]
        if not pulls:
            return
        self.side.wait_stream(torch.cuda.current_stream())
        ctas = _CTAS_PER_RANK * self.world
        with torch.cuda.stream(self.side):
            _set_word[(1,)](self.words, _Watchdog.STARTED, i, num_warps=1)
            for p in pulls:
                key = (p.kind, p.layer, p.name)
                s, buf = self.shards[key], self.whole[key]
                R, K = s.weight.shape
                bc = _bc(K)
                _pull[(ctas,)](
                    self.src[key],
                    buf.data_ptr() // 32,
                    self.rank,
                    p.row0,
                    p.rows,
                    K,
                    buf.shape[1],
                    R if s.dim == 0 else 0,
                    K if s.dim == 1 else 0,
                    cdiv(p.rows, _BR) * (K // bc) * self.world,
                    ctas,
                    WORLD=self.world,
                    BR=_BR,
                    BC=bc,
                    num_warps=4,
                )
            _set_word[(1,)](self.words, _Watchdog.DONE, i, num_warps=1)
            ev = torch.cuda.Event()
            ev.record(self.side)
        self._ev[i] = (ev, _segment())

    def wait(self, i: int) -> None:
        """Start of layer i: the pulls beside layer i - 1 (and, the side stream
        being ordered, all before them) come first."""
        ev, seg = self._ev.pop(i - 1, (None, None))
        if ev is None:
            return
        now = _segment()
        if seg != now:
            raise RuntimeError(
                f"Kimi-K3 weight stream, rank {self.rank}, layer {i}: the event "
                f"of the pulls beside layer {i - 1} was recorded in graph segment "
                f"{seg} and is waited for in {now}. Waiting across a cut of a "
                "captured graph can hang the GPU."
            )
        torch.cuda.current_stream().wait_event(ev)
