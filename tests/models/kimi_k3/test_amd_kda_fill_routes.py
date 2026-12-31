# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""No KDA row may start from another request's state, whichever kernel ran the steps
before. The metadata builder, `before_step`, `step` and `_forward` are the real ones;
the kernels are stand-ins on CPU that follow kda_six_rows.cu: a slot holds the state of
(request, tokens) as one number, or a record of it, below zero. Full graphs are captured
from dummy batches and replayed with the metadata of the real, maybe smaller batch.
"""

import ctypes
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import SpeculativeConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.models.kimi_k3.amd import kda, kda_in_core, kda_six_rows
from vllm.models.kimi_k3.amd.kda_metadata import KimiK3ROCmKDAMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec

Q, BLOCK, SLOTS, MAX_REQS = 6, 64, 700, 42
WRONG = 2.0**23


def _ints(address, n):
    return np.ctypeslib.as_array((ctypes.c_int * n).from_address(address))


def _floats(address, n):
    return np.ctypeslib.as_array((ctypes.c_float * n).from_address(address))


class Memory:
    """The recurrent state and tags of one layer as the kernels see them."""

    def __init__(self, state, tag):
        self.state = _floats(state, SLOTS * 12)[::12]
        self.tag = _ints(tag, SLOTS * 12)[::12] if tag else np.zeros(SLOTS, np.int32)

    def with_records(self, slots, seed):
        base = self.state[slots[0]]
        for j in range(1, seed + 1):
            if base < 0 or self.state[slots[j]] != -(base + j):
                return WRONG
        return base + seed


def _own(slot, group):
    """The slot a KV cache group uses for `slot` of the first one; never slot 0."""
    return (slot - 1 + 7 * group) % (SLOTS - 1) + 1


def _seed(accepted):
    return min(accepted, Q) - 1 if accepted > 1 else 0


def fill(table, layers, idx, stride, acc, n, slot_bytes, q, stream):
    pairs = (ctypes.c_long * (2 * layers)).from_address(table.value)
    for layer in range(layers):
        mem = Memory(pairs[2 * layer], pairs[2 * layer + 1])
        for r in range(n):
            slots = _ints(idx.value + 4 * r * stride, Q)
            seed = _seed(_ints(acc.value, n)[r])
            if seed and slots[seed] > 0 and mem.tag[slots[seed]]:
                mem.state[slots[seed]] = mem.with_records(slots, seed)
            mem.tag[slots[slots > 0]] = 0


def six_rows(core, starts):
    mem = Memory(core.state, core.tag)
    pos = np.ctypeslib.as_array(
        (ctypes.c_long * (Q * core.nseq)).from_address(core.pos)
    )
    for r in range(core.nseq):
        slots = _ints(core.idx + 4 * r * core.idx_stride, Q)
        seed = _seed(_ints(core.acc, core.nseq)[r])
        tagged = seed and mem.tag[slots[seed]]
        start = mem.with_records(slots, seed) if tagged else mem.state[slots[seed]]
        starts[r] = start
        at = pos[Q * r] % core.block
        full = not core.tag or at < core.near or at >= core.block - core.near
        for j in range(Q):
            if slots[j] > 0:
                mem.state[slots[j]] = (start + 1 + j) * (1 if full or not j else -1)
                if j:
                    mem.tag[slots[j]] = not full


def stock(state, m, starts):
    """The spec rows of every other kernel: whole states only, no tags."""
    if m.spec_state_indices_tensor is None:
        return
    values = state[:, 0, 0]
    for r in range(m.num_spec_decodes):
        slots = m.spec_state_indices_tensor[r].tolist()
        lens = m.spec_query_start_loc[r : r + 2].tolist()
        start = float(values[slots[_seed(int(m.num_accepted_tokens[r]))]])
        starts[r] = start
        for j in range(lens[1] - lens[0]):
            if slots[j] > 0:
                values[slots[j]] = start + 1 + j


class Runner:
    def __init__(self, monkeypatch, graphs, seed):
        self.rng, self.graph, self.mode = random.Random(seed), None, None
        self.fills, self.positions = [], torch.zeros(512, dtype=torch.int64)
        self.starts: dict[str, dict] = {}
        self.wrong: list = []
        self.metadata: dict = {}
        self.free = list(range(1, SLOTS))
        self.live: list = []
        self.count = 0
        self._patch(monkeypatch)
        config = create_vllm_config(block_size=BLOCK, max_num_seqs=MAX_REQS)
        config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        config.compilation_config.max_cudagraph_capture_size = 216
        config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=Q - 1
        )
        config.cache_config.mamba_cache_mode = "none"
        spec = MambaSpec(
            block_size=BLOCK,
            shapes=((16, 64),),
            dtypes=(torch.float16,),
            num_speculative_blocks=Q - 1,
            mamba_cache_mode="none",
        )
        # Two KV cache groups, as the server has several: 1 and 2 layers.
        self.layers = {n: self._layer(n) for n in ("a", "b", "c")}
        config.compilation_config.static_forward_context.update(self.layers)
        self.builders = [
            KimiK3ROCmKDAMetadataBuilder(spec, names, config, torch.device("cpu"))
            for names in (["a"], ["b", "c"])
        ]
        self.graphs = {n: self._capture(n) for n in graphs}
        self.fills_in_graphs = {
            n: sum(name == "fill" for name, _ in g) for n, g in self.graphs.items()
        }

    def _layer(self, name):
        weight = lambda *s: SimpleNamespace(  # noqa: E731
            weight=torch.zeros(s, dtype=torch.bfloat16), eps=1e-5
        )
        return SimpleNamespace(
            prefix=name,
            _kda_six_rows=True,
            _kda_recover=False,
            in_proj_qkvgfab=weight(4, 4),
            f_b_proj=weight(4),
            o_norm=weight(128),
            A_log=torch.zeros(12),
            dt_bias=torch.zeros(4),
            decode_conv1d_weight=torch.zeros(4),
            gate_lower_bound=-5.0,
            kv_cache=(
                torch.zeros(3, 8, 4608, dtype=torch.bfloat16),
                torch.zeros(SLOTS, 12, 1),
            ),
        )

    def _launch(self, name, run):
        if self.graph is None:
            self.fills.append(name) if name == "fill" else None
            run()
        else:  # a launch inside a capture does not run
            self.graph.append((name, run))
        return 0

    def _patch(self, monkeypatch):
        def core(x, stride, w, part, counters, ref, stream):
            args = kda_six_rows.Core.from_buffer_copy(ref._obj)
            starts = self.starts[self.running]
            return self._launch("six", lambda: six_rows(args, starts))

        def run(layer, proj, conv, state, m, acc, out):
            starts = self.starts[layer.prefix]
            self._launch("stock", lambda: stock(state, m, starts))
            return True

        def mixed(layer, m, proj, qkv, f_a, beta, g2, conv, state, out):
            run(layer, proj, conv, state, m, None, out)
            for slot, value in zip(m.prefill_state_indices.tolist(), self.prefilled):
                state[slot] = value
            return True

        monkeypatch.delenv("VLLM_KIMI_AKR_KDA_SIX_ROWS", raising=False)
        lib = SimpleNamespace(
            kda_fill=lambda *a: self._launch("fill", lambda: fill(*a)),
            kda_in_core=core,
        )
        monkeypatch.setattr(kda_six_rows, "_lib", lib)
        for name in ("_tags", "_tables", "_work"):
            monkeypatch.setattr(kda_six_rows, name, {})
        stream = SimpleNamespace(cuda_stream=0)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: stream)
        monkeypatch.setattr("vllm.utils.torch_utils.PIN_MEMORY", False)
        monkeypatch.setattr("vllm.v1.attention.backends.utils.PIN_MEMORY", False)
        monkeypatch.setattr(kda.akr_kda, "run", run)
        monkeypatch.setattr(kda.akr_kda_mixed, "try_mixed", mixed)
        monkeypatch.setattr(
            kda,
            "get_forward_context",
            lambda: SimpleNamespace(
                attn_metadata=self.metadata, cudagraph_runtime_mode=self.mode
            ),
        )
        # A piecewise graph never lets `step` look at the step.
        monkeypatch.setattr(
            kda_in_core,
            "spec_metadata",
            lambda layer: None
            if self.mode == CUDAGraphMode.PIECEWISE
            else self.metadata[layer.prefix],
        )

    def _build(self, lens, seq_lens, slots, accepted, drafts, tokens):
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=seq_lens, query_lens=lens), BLOCK, torch.device("cpu")
        ).replace(
            num_actual_tokens=tokens,
            is_prefilling=torch.tensor([d < 0 for d in drafts]),
        )
        for group, builder in enumerate(self.builders):
            table = torch.tensor(slots, dtype=torch.int32)
            table = torch.where(table > 0, _own(table, group), 0)
            m = builder.build(
                0,
                common.replace(block_table_tensor=table),
                torch.tensor(accepted, dtype=torch.int32),
                torch.tensor(drafts, dtype=torch.int32),
            )
            for name in builder.layer_names:
                self.metadata[name] = m

    def _forward(self, rows):
        x = torch.zeros(rows, 7168, dtype=torch.bfloat16)
        cut = torch.zeros(1, rows, 1)
        for name, layer in self.layers.items():
            self.running = name
            if kda_six_rows.step(layer, x, self.positions[:rows]) is None:
                kda.KimiK3DeltaAttention._forward(
                    layer, x[:, :1], None, cut, cut, cut, proj=x, f_a=x
                )

    def _capture(self, n):
        self.starts = {name: {} for name in self.layers}
        self._build([Q] * n, [Q] * n, [[0] * Q] * n, [Q] * n, [Q - 1] * n, Q * n)
        graph: list = []
        self.graph, self.mode = graph, CUDAGraphMode.NONE
        self._forward(Q * n)
        self.graph = None
        # Its launches read the buffers and report under the layer they belong to.
        self.captured = getattr(self, "captured", {})
        self.captured[n] = self.starts
        return graph

    def join(self, loaded):
        """A new request on slots that others gave back, with their old tags. `loaded`:
        its state comes from the pool and its next step is a decode one."""
        slots = [self.free.pop(self.rng.randrange(len(self.free))) for _ in range(Q)]
        self.count += 1
        base = 2048 * self.count
        r = SimpleNamespace(base=base, pos=self.rng.randrange(1, 200), acc=1)
        r.slots, r.prefill = slots, not loaded
        if loaded:
            self._store(slots[0], float(base + r.pos))
        self.live.append(r)

    def _store(self, slot, value, source=None):
        for group, builder in enumerate(self.builders):
            for name in builder.layer_names:
                state = self.layers[name].kv_cache[1]
                if source is not None:
                    value = state[_own(source, group)].clone()
                state[_own(slot, group)] = value

    def leave(self, r):
        self.live.remove(r)
        self.free += r.slots

    def step(self, batch, lens, mode):
        """`lens`: rows of each request; a prefill has one row and stores its state."""
        batch = sorted(batch, key=lambda r: r.prefill)
        lens = [1 if r.prefill else n for r, n in zip(batch, lens)]
        n, rows = len(batch), sum(lens)
        decode = not any(r.prefill for r in batch)
        graph = None
        if mode == CUDAGraphMode.FULL and decode and set(lens) == {Q}:
            graph = next((g for g in sorted(self.graphs) if g >= n), None)
        pad = graph - n if graph else 0
        at = 0
        for r, k in zip(batch, lens):
            self.positions[at : at + k] = torch.arange(r.pos, r.pos + k)
            at += k
        self.starts = {name: {} for name in self.layers}
        self.prefilled = [float(r.base + r.pos) for r in batch if r.prefill]
        self._build(
            lens + [0] * pad,
            [r.pos + k for r, k in zip(batch, lens)] + [0] * pad,
            [r.slots for r in batch] + [[0] * Q] * pad,
            [r.acc for r in batch] + [1] * pad,
            [-1 if r.prefill else k - 1 for r, k in zip(batch, lens)] + [-1] * pad,
            Q * graph if graph else rows,
        )
        if graph:
            self.starts = self.captured[graph]
            for _, run in self.graphs[graph]:
                run()
        else:
            self.mode = CUDAGraphMode.PIECEWISE if mode != "eager" else None
            self._forward(rows)
        verified = [r for r in batch if not r.prefill]
        for i, r in enumerate(verified):
            for name in self.layers:
                if self.starts[name].get(i) != r.base + r.pos:
                    self.wrong.append((name, n, graph, r.base, r.acc))
        for r, k in zip(batch, lens):
            if r.prefill:
                r.prefill = False
                continue
            old, r.acc = r.pos, self.rng.randint(1, k)
            r.pos += r.acc
            if r.pos // BLOCK != old // BLOCK:  # the runner moves the state on
                source, before = r.slots[r.acc - 1], r.slots
                r.slots = [
                    self.free.pop(self.rng.randrange(len(self.free))) for _ in range(Q)
                ]
                self._store(r.slots[0], None, source)
                self.free += before
                r.acc = 1

    def run(self, steps):
        rng, modes = self.rng, [CUDAGraphMode.FULL] * 6 + ["eager", "piecewise"]
        target = 10
        for _ in range(steps):
            if rng.random() < 0.15:
                target = rng.choice([1, 2, 5, 8, 10, 11, 12, 15, 21, 36, 37, 42])
            for r in list(self.live):
                if r.pos > 1900 or rng.random() < 0.02 or len(self.live) > target:
                    self.leave(r)
            while len(self.live) < target:
                self.join(loaded=rng.random() < 0.4)
            batch = [r for r in self.live if rng.random() < 0.95] or self.live[:1]
            lens = [Q] * len(batch)
            if rng.random() < 0.1:  # a short tail, or a step without drafts
                lens = [rng.randint(1, Q) for _ in batch]
            self.step(batch, lens, rng.choice(modes))


ALL, SPARSE = range(1, 37), (1, 2, 4, 8, 10, 11, 14, 20, 36)


@pytest.mark.parametrize("graphs", [ALL, SPARSE], ids=["exact", "padded"])
@pytest.mark.parametrize("seed", range(4))
def test_every_row_starts_from_its_own_state(monkeypatch, graphs, seed):
    runner = Runner(monkeypatch, graphs, seed)
    assert not any(runner.fills_in_graphs.values())
    runner.run(300)
    assert not runner.wrong


def test_step_without_the_kernel_fills_in_the_graph(monkeypatch):
    """`step` can return None in a graph of its own size: the builder leaves the fill
    out there, so the graph must hold it."""
    monkeypatch.setattr(kda_six_rows, "step", lambda *a: None)
    runner = Runner(monkeypatch, SPARSE, 0)
    assert {n for n, k in runner.fills_in_graphs.items() if k} == {11, 14, 20, 36}


@pytest.mark.parametrize("broken", ["no fill in _forward", "group b", "all groups"])
def test_the_check_sees_a_missing_fill(monkeypatch, broken):
    runner = Runner(monkeypatch, SPARSE, 0)
    if broken == "no fill in _forward":
        real = kda_six_rows.fill
        monkeypatch.setattr(
            kda.kda_six_rows,
            "fill",
            lambda states, m: None
            if kda_six_rows.takes(m, m.num_actual_tokens)
            and m.spec_state_indices_tensor.numel() <= kda_six_rows.HI
            else real(states, m),
        )
    else:
        for builder in runner.builders[1 if broken == "group b" else 0 :]:
            monkeypatch.setattr(builder, "_states_before_step", lambda m: None)
    runner.run(300)
    assert runner.wrong
