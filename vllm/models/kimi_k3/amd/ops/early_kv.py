# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The cached KV of the next sparse layer, fetched beside the KDA layers before it.

A sparse layer of a prefill step all-gathers the KV rows of its requests' whole
contexts. All rows but this step's new ones are in the cache when the step starts
(KV connector loads end before their request is scheduled, and FullAttentionManager
gives no request the blocks that another one fills in the same step), so the GPU's
copy engines (SdmaCopies) bring them earlier:

  sparse layer d - 1  every rank packs layer d's rows into its staging buffer, in
                      the gather's layout (the new rows are still old there), and
                      the host queues the copies from the peers' staging buffers
  KDA layers between  a kernel in the graph starts one part each, right behind the
                      layer's input pull, when the links are idle until its o_proj
  sparse layer d      waits for the copies, gathers the new rows and overwrites
                      them; that gather also says that all ranks have read staging

Same buffer content as the gather. Only in replays of a sequence-parallel graph; the
first sparse layer and steps over the staging size take the gather.
"""

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.ops.sdma_copies import _SETS, SdmaCopies, _peek
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)
_W = 1 + 2 * _SETS  # words of a slot's table: its count, then (go, done) pairs
_MIN_CACHED = 8192  # cached rows a rank below which the gather is as good

_MARGIN = 64  # cached tokens gathered again: the lengths are upper bounds


@triton.jit
def _fire(table, SETS: tl.constexpr):
    """Start the copies of one slot."""
    ptr = tl.pointer_type(tl.int64)
    s = _peek(tl.load(table).to(ptr)) % SETS
    tl.atomic_xchg(tl.load(table + 1 + 2 * s).to(ptr), 0)


@triton.jit
def _finish(tables, n, s, wait, PEERS: tl.constexpr, W: tl.constexpr):
    """Wait for the copies of n slots (wait), then arm their pair s again."""
    ptr = tl.pointer_type(tl.int64)
    for i in range(n):
        done = tl.load(tables + i * W + 2 + 2 * s).to(ptr)
        if wait:
            while _peek(done) > 0:
                pass
        tl.atomic_xchg(done, PEERS)
        tl.atomic_xchg(tl.load(tables + i * W + 1 + 2 * s).to(ptr), 1)
        tl.atomic_add(tl.load(tables + i * W).to(ptr), 1)


class EarlyKV:
    def __init__(self, tp, dev: torch.device, stage_bytes: int):
        from vllm.models.kimi_k3.amd.ops.weight_stream import _peer_addresses

        self.world, self.rank, self.dev = tp.world_size, tp.rank_in_group, dev
        self.stage = torch.empty(stage_bytes, dtype=torch.uint8, device=dev)
        self.out = torch.empty(self.world * stage_bytes, dtype=torch.uint8, device=dev)
        (self.addresses,) = _peer_addresses([self.stage], tp)
        peers = {r: a for r, a in enumerate(self.addresses) if r != self.rank}
        self.copies = SdmaCopies(
            self.rank, self.addresses[self.rank], peers, dev, second=True
        )
        # Slots of the graph: parts[d] = those between sparse layers d - 1 and d.
        self.parts: list[list[int]] = [[]]
        self.n_slots = 0
        # The running replay: slot -> its signal pair until _finish; its context.
        self.live: dict[int, tuple] = {}
        self.queued: set[int] = set()
        self.ctx: Any = None
        self.d = 0  # sparse layers gathered so far in this step
        self.seen: list[tuple] = []
        self.order: list[tuple] = []  # sparse layer -> (address, rows, stride)
        self.next: tuple | None = None
        self.taken = 0  # layers served, for the log and the tests

    # --- the graph -------------------------------------------------------

    def begin(self, replay: bool) -> None:
        """Start of a forward's Python, eager or under capture."""
        self.parts, self.n_slots, self.replay = [[]], 0, replay
        self.ctx = None
        if not replay:
            self._arm_leftovers()

    def fire(self) -> None:
        """In the graph: start the next part, on the current stream."""
        i = self.n_slots
        self.n_slots += 1
        self.parts[-1].append(i)
        if not self.replay:
            self._prepare(i)
        _fire[(1,)](self.copies.tables[i], SETS=_SETS, num_warps=1)

    def sparse_layer(self) -> None:
        self.parts.append([])

    # --- the host, before every replay -----------------------------------

    def start(self, parts: list[list[int]], n_slots: int) -> None:
        from vllm.forward_context import get_forward_context

        self._arm_leftovers()
        for i in range(n_slots):
            self._prepare(i)
        if len(self.seen) == len(parts) - 1:
            self.order = self.seen
        self.now, self.d, self.seen, self.next = parts, 0, [], None
        self.ctx = get_forward_context()

    def _prepare(self, i: int) -> None:
        slot = self.copies.slots[i]
        s = slot.queued % _SETS
        self.live[i] = (*slot.next_pair(), s)

    def _arm(self, slots: list[int], wait: bool) -> None:
        if not slots:
            return
        s = self.live[slots[0]][2]
        assert slots == list(range(slots[0], slots[-1] + 1))
        assert all(self.live.pop(i)[2] == s for i in slots)
        self.queued.difference_update(slots)
        _finish[(1,)](
            self.copies.tables[slots[0]:], len(slots), s, int(wait),
            PEERS=self.world - 1, W=_W, num_warps=1,
        )  # fmt: skip

    def _arm_leftovers(self) -> None:
        run: list[int] = []
        for i in sorted(self.live):
            if run and (
                i != run[-1] + 1
                or (i in self.queued) != (run[0] in self.queued)
                or self.live[i][2] != self.live[run[0]][2]
            ):
                self._arm(run, run[0] in self.queued)
                run = []
            run.append(i)
        if run:
            self._arm(run, run[0] in self.queued)

    # --- the sparse layers -----------------------------------------------

    def gather(self, rows, stride_rows, md, slots, total, group) -> torch.Tensor | None:
        """[world * total, B]: every rank's rows[slots], as group.all_gather gives
        them; None: gather them. Then sends for the next sparse layer's."""
        from vllm.forward_context import get_forward_context

        if self.ctx is None or get_forward_context() is not self.ctx:
            return None
        d, self.d = self.d, self.d + 1
        if d + 1 >= len(self.now):
            return None
        key = (rows.data_ptr(), rows.shape, stride_rows)
        self.seen.append((key, rows, stride_rows))
        out = None
        if self.next is not None:
            expected, self.next = self.next, None
            self._arm(self.now[d], True)
            if expected == (key, total):
                out = self._complete(rows, md, slots, total, group)
        self._send_for(d + 1, md, slots, total, rows.shape[1])
        return out

    def _new_rows(self, md, total: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Positions in [0, total) of the rows that this step may write, and the
        same for all ranks' blocks; None: too little is cached."""
        cached = md.__dict__.get("_early_kv_new")
        if cached is None:
            w, il = self.world, md.cp_kv_cache_interleave_size
            new, start = [], 0
            assert len(md.prefill_query_lens) == len(md.prefill_seq_lens)
            for n, q in zip(md.prefill_seq_lens, md.prefill_query_lens):
                have = max(n - q - _MARGIN, 0) // (il * w) * il
                rows = -(-n // (il * w)) * il
                new += range(start + have, start + rows)
                start += rows
            assert start == total
            cached = ()
            if total - len(new) >= _MIN_CACHED:
                t = torch.tensor(new, dtype=torch.int64).pin_memory()
                t = t.to(self.dev, non_blocking=True)
                o = torch.arange(w, device=self.dev)[:, None] * total
                cached = (t, (o + t).flatten())
            md._early_kv_new = cached
        return cached or None

    def _send_for(self, d: int, md, slots, total: int, B: int) -> None:
        if d >= len(self.order) or not self.now[d]:
            return
        if total * B > self.stage.numel() or self._new_rows(md, total) is None:
            return
        key, rows, _ = self.order[d]
        if self.order[d][2] != self.seen[-1][2] or rows.shape[1] != B:
            return
        mine = self.stage[: total * B].view(total, B)
        torch.index_select(rows, 0, slots, out=mine)
        parts, dst = self.now[d], self.out.data_ptr()
        for p, i in enumerate(parts):
            a, b = total * p // len(parts) * B, total * (p + 1) // len(parts) * B
            go, done, _ = self.live[i]
            jobs = [
                (r, dst + r * total * B + a, self.addresses[r] + a, b - a)
                for r in self.copies.peers
            ]
            self.copies.copy(go, done, jobs)
            self.queued.add(i)
        self.next = (key, total)

    def _complete(self, rows, md, slots, total: int, group) -> torch.Tensor:
        B = rows.shape[1]
        out = self.out[: self.world * total * B].view(-1, B)
        new = self._new_rows(md, total)
        assert new is not None
        fresh = group.all_gather(rows.index_select(0, slots[new[0]]), dim=0)
        # Behind the gather no rank reads this rank's staging buffer any more.
        out[self.rank * total : (self.rank + 1) * total].copy_(
            self.stage[: total * B].view(total, B)
        )
        out.index_copy_(0, new[1], fresh)
        self.taken += 1
        if self.taken.bit_count() == 1:
            logger.info(
                "Kimi-K3 early KV: %d gathers replaced (%d rows of %d bytes a rank, "
                "%d of them new).",
                self.taken, total, B, len(new[0]),
            )  # fmt: skip
        return out
