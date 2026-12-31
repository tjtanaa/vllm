# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative decoding on each TP rank's own vocabulary columns (TP8, gfx950).

vLLM gathers the full logits of the target and of the DSpark drafter on every rank
(163840 columns a row), and every rank then runs the same verification and the same
Markov chain. Here a rank keeps its 20480 columns:

* the draft chain (`markov_shard.cu`): its share of `markov_w2` stays in registers
  for all drafts, the ranks exchange one key a request and draft; the drafter's
  logits stay in a cache of own columns;
* the verification (`verify_own.cu`): the ranks exchange max / sum of exp of p and q
  and the drafted token's logits, then one key a request. The accept test, the
  residual max(p - q, 0) and the noise are `rejection_sampler_utils`'.

A step with anything else in it (logits processing, logprobs, grammar, watermark,
block or FLy verification, fp64 noise) gathers the drafter's columns into vLLM's
cache and takes vLLM's path. Off: VLLM_KIMI_AKR_OWN_COLUMNS=0."""

import ctypes
import os
import threading
import time

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.models.kimi_k3.amd.akr_own_columns")
HERE = os.path.dirname(os.path.realpath(__file__))
VOCAB, VS, TP, RANK, KM, NM, GM, MAX_ROWS = 163840, 20480, 8, 512, 8, 48, 20, 256
_ROWS = NM * (KM + 1)
VERIFY_BYTES = 2 * (_ROWS * TP * 32 + NM * TP * 16)  # two sets, by the step's parity
CHAIN_BYTES = KM * TP * NM * 16


def _fields(pointers: str, longs: str, ints: str) -> list:
    return (
        [(k, ctypes.c_void_p) for k in pointers.split()]
        + [(k, ctypes.c_long) for k in longs.split()]
        + [(k, ctypes.c_int) for k in ints.split()]
    )


class ChainArgs(ctypes.Structure):
    _fields_ = _fields(
        "w1 w2 base ids anchor tok map pos temp seed cache slots mbox epoch err",
        "ts ms ps",
        "n k vs rank tp sim states",
    )


class VerifyArgs(ctypes.Structure):
    _fields_ = _fields(
        "t q draft lpos xmap pos cu map temp seed rates sampled num box slots err",
        "w",
        "n rows k vs rank tp tag sim",
    )


_WAITS = {
    1: "verification, statistics of group",
    2: "verification, statistics of rank",
    3: "verification, key of group",
    4: "verification, key of rank",
    5: "draft chain, key of group",
    6: "draft chain, key of rank",
}


def watch(err: torch.Tensor, rank: int, end=os._exit) -> None:
    """A wait of the kernels that passes its limit (60 s) writes what is missing into
    `err` and waits on, so no token is made without its message. End the worker: the
    executor then shuts the server down."""
    word = err.numpy()
    while not (w := int(word[0]) or int(word[1])):
        time.sleep(1)
    logger.critical(
        "Own vocabulary columns: rank %d has waited 60 s for a message that did not "
        "come (%s %d, row %d). The ranks no longer agree on the step; ending this "
        "worker so that no wrong token is sent.",
        rank, _WAITS.get(w & 255, "?"), w >> 8 & 255, w >> 16,
    )  # fmt: skip
    end(1)


class OwnColumns:
    """This rank's buffers and mailboxes. Collective over the TP group; not inside a
    graph capture."""

    def __init__(self, device: torch.device, states: int = NM):
        from amd_kernels.gemm.bf16_n20480_k7168 import host

        from vllm.distributed import get_tp_group
        from vllm.models.kimi_k3.amd import kda_in_core
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
            PeerBuffer,
            tp_agree,
        )

        tp = get_tp_group()
        self.tp, self.rank, self.host, err = tp, tp.rank_in_group, host, None
        try:
            assert tp.world_size == TP, f"TP {tp.world_size}"
            self.verify_lib = kda_in_core.load(f"{HERE}/verify_own.cu")
            self.chain_lib = kda_in_core.load(f"{HERE}/markov_shard.cu")
            z = lambda n: torch.zeros(n, dtype=torch.uint8, device=device)  # noqa: E731
            self.q = torch.zeros(
                states, KM, VS, dtype=torch.bfloat16, device=device
            )  # [state, draft, own column], packed by the number of drafts
            self.slots = z(_ROWS * GM * 32 + NM * GM * 16)
            self.chain_slots = z(VS // 80 * NM * 16)
            self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
            self.err = torch.zeros(2, dtype=torch.int32).pin_memory()
            host.prepare(device, MAX_ROWS)
        except Exception as e:  # every rank must reach the agreement
            err = e
        if not tp_agree(err is None, tp.cpu_group):
            raise RuntimeError(f"own columns: {err or 'another rank failed'}")
        self.peers = PeerBuffer(
            VERIFY_BYTES + CHAIN_BYTES, tp.cpu_group, self.rank, TP, device
        )
        self.peers.bytes.zero_()
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=tp.cpu_group)
        self.box = self.peers.addresses
        self.chain_box = self.peers.addresses + VERIFY_BYTES
        self.states, self.tag, self.active, self.drafts = states, 0, False, 0
        threading.Thread(
            target=watch, args=(self.err, self.rank), name="own-columns", daemon=True
        ).start()

    def head(self, x, weight, row_indices=None):
        return self.host._bf16_gemm(x, weight, row_indices=row_indices)


_state: OwnColumns | None = None


def state() -> OwnColumns:
    global _state
    if _state is None:
        assert not torch.cuda.is_current_stream_capturing()
        index = torch.accelerator.current_device_index()
        _state = OwnColumns(torch.device("cuda", index))
        logger.info(
            "Own vocabulary columns: draft chain and verification on %d of %d columns",
            VS,
            VOCAB,
        )
    return _state


def _stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def _p(t: torch.Tensor) -> int:
    return t.data_ptr()


def chain_reason(spec, num_reqs: int) -> str | None:
    from vllm.models.kimi_k3.amd import akr_lmhead

    head, lm = spec.model.model.markov_head, spec.model.lm_head
    k = spec.num_speculative_steps
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if not (1 <= num_reqs <= NM and 2 <= k <= KM and num_reqs * k <= MAX_ROWS):
        return f"{num_reqs} requests, {k} drafts"
    if spec.max_num_reqs > NM or spec.vocab_size != VOCAB:
        return f"{spec.max_num_reqs} slots, vocabulary {spec.vocab_size}"
    if spec.draft_logits is None or spec.draft_logits.row_mapping is not None:
        return "no replicated cache of draft logits"
    if any(tuple(w.shape) != (VOCAB, RANK) for w in (w1, w2)) or not (
        w1.dtype == w2.dtype == torch.bfloat16
        and w1.is_contiguous()
        and w2.is_contiguous()
    ):
        return "Markov weights"
    if tuple(lm.weight.shape) != (VS, 7168) or spec.use_confidence_head:
        return "lm_head shard or confidence head"
    return akr_lmhead._head_reason(lm, spec.model.logits_processor)


def make_chain(original):
    """akr_sampling.markov_sequential"""

    def markov_sequential(spec, num_reqs, head_hidden):
        why = chain_reason(spec, num_reqs)
        # no other path may follow for one size only: the verification reads one cache
        assert why is None, f"own columns: {why}"
        s, k = state(), spec.num_speculative_steps
        head, n = spec.model.model.markov_head, num_reqs
        base = s.head(
            head_hidden, spec.model.lm_head.weight, spec.sample_indices[: n * k]
        )
        # vLLM's path keeps a block of full logits here. In a capture, take and give
        # back the same block: the buffers of the other graphs then lie where they lay
        # before.
        if torch.cuda.is_current_stream_capturing():
            hold = base.new_empty(n * k, VOCAB)
            del hold
        w2 = head.markov_w2.weight[s.rank * VS : (s.rank + 1) * VS]
        a = ChainArgs(
            _p(head.markov_w1.weight), _p(w2), _p(base),
            _p(spec.input_buffers.input_ids), _p(spec._anchor_idx),
            _p(spec.draft_tokens), _p(spec.sample_idx_mapping),
            _p(spec.sample_pos), _p(spec.temperature), _p(spec.seeds), _p(s.q),
            _p(s.chain_slots), _p(s.chain_box), _p(s.epoch), _p(s.err) + 4,
            spec.draft_tokens.stride(0),
            k, k, n, k, VS, s.rank, TP, 1, s.states,
        )  # fmt: skip
        assert s.chain_lib.markov_shard(ctypes.byref(a), _stream()) == 0
        s.drafts = k
        return True

    return markov_sequential


def verify_reason(runner, hidden_states, input_batch, grammar_output) -> str | None:
    """Host values that are the same on every rank."""
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    r, idx = runner.rejection_sampler, input_batch.idx_mapping_np
    if type(r) is not RejectionSampler or runner.batch_sharder is not None:
        return "sampler"
    if not getattr(_language_model(runner), "_akr_lmhead", False):
        return "lm_head"  # padded, scaled, not bf16, another shard layout
    x = r.sampler
    if (
        r.use_block_verification or r.fly_window_size or r.enable_adaptive_verification
        or r.watermark_key is not None or x.use_fp64_gumbel or x.compute_nans
        or x.return_sampling_mask
    ):  # fmt: skip
        return "sampler settings"
    if grammar_output is not None or x.needs_logits_processing[idx].any():
        return "logits processing"
    if x.sampling_states.max_num_logprobs(idx) != NO_LOGPROBS:
        return "logprobs"
    if input_batch.num_reqs > NM or input_batch.logits_indices.shape[0] > MAX_ROWS:
        return "rows"
    return None


def gather_draft_logits(runner, input_batch) -> None:
    """The drafter's logits of the batch into vLLM's full cache."""
    s, k = state(), runner.speculator.num_speculative_steps
    idx = input_batch.idx_mapping
    own = s.q.view(-1)[: s.states * k * VS].view(s.states, k, VS)[idx].contiguous()
    full = s.tp.all_gather(own, dim=-1)
    runner.speculator.draft_logits.values[idx] = full


def _language_model(runner):
    model = runner.get_model()
    return getattr(model, "language_model", model)


def make_sample(original):
    """GPUModelRunner.sample"""

    def sample(self, hidden_states, input_batch, grammar_output):
        if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            return original(self, hidden_states, input_batch, grammar_output)
        why = verify_reason(self, hidden_states, input_batch, grammar_output)
        if why is not None:
            gather_draft_logits(self, input_batch)
            return original(self, hidden_states, input_batch, grammar_output)
        from vllm.models.kimi_k3.amd import akr_final

        s, lm, rows = state(), _language_model(self), input_batch.logits_indices
        lm.after_specialized_decode_step()
        if akr_final.applied(lm.model):
            logits = s.head(hidden_states, lm.lm_head.weight, rows)
        else:
            logits = s.head(lm.model.norm(hidden_states[rows], None), lm.lm_head.weight)
        s.active = True
        try:
            out = self.rejection_sampler(
                logits, input_batch, self.speculator.draft_logits
            )
        finally:
            s.active = False
        return out, out.num_sampled, out.num_rejected

    return sample


def make_rejection_sample(original):
    """rejection_sample as rejection_sampler._verify calls it"""

    def rejection_sample(
        target_logits, draft_logits_cache, draft_sampled, cu_num_logits, pos,
        idx_mapping, expanded_idx_mapping, expanded_local_pos, temperature, seed,
        num_speculative_steps, synthetic_conditional_rates=None, **kw,
    ):  # fmt: skip
        s = _state
        if s is None or not s.active:
            return original(
                target_logits, draft_logits_cache, draft_sampled, cu_num_logits, pos,
                idx_mapping, expanded_idx_mapping, expanded_local_pos, temperature,
                seed, num_speculative_steps, synthetic_conditional_rates, **kw,
            )  # fmt: skip
        n, rows, k = idx_mapping.shape[0], target_logits.shape[0], num_speculative_steps
        i32, i64, f32 = torch.int32, torch.int64, torch.float32
        want = (
            (target_logits, torch.bfloat16), (draft_sampled, i32),
            (cu_num_logits, i32), (pos, i64), (idx_mapping, i64),
            (expanded_idx_mapping, i64), (expanded_local_pos, i32),
            (temperature, f32), (seed, i64),
        )  # fmt: skip
        for t, d in want:
            assert t.dtype == d and t.is_contiguous(), (t.dtype, d)
        rates = synthetic_conditional_rates
        assert target_logits.shape[1] == VS and (rates is None or rates.dtype == f32)
        sampled = draft_sampled.new_empty(n, k + 1, dtype=i64)
        num = draft_sampled.new_empty(n, dtype=i32)
        s.tag = s.tag % 0x7FFFFFFE + 1
        a = VerifyArgs(
            _p(target_logits), _p(s.q), _p(draft_sampled), _p(expanded_local_pos),
            _p(expanded_idx_mapping), _p(pos), _p(cu_num_logits), _p(idx_mapping),
            _p(temperature), _p(seed), 0 if rates is None else _p(rates), _p(sampled),
            _p(num), _p(s.box), _p(s.slots), _p(s.err),
            k + 1, n, rows, k, VS, s.rank, TP, s.tag, 0,
        )  # fmt: skip
        for f in (s.verify_lib.own_stats, s.verify_lib.own_verify):
            assert f(ctypes.byref(a), _stream()) == 0
        return sampled, num

    return rejection_sample


def install(spec) -> None:
    """From `akr_sampling.setup_speculator`: before any capture, on every rank."""
    from vllm.models.kimi_k3.amd import akr_nonlayer, akr_sampling
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler

    if not akr_nonlayer.switch("OWN_COLUMNS") or akr_nonlayer.blocked(
        "OWN_COLUMNS", chain_reason(spec, spec.max_num_reqs)
    ):
        return
    state()
    for owner, name, make in (
        (akr_sampling, "markov_sequential", make_chain),
        (rejection_sampler, "rejection_sample", make_rejection_sample),
        (GPUModelRunner, "sample", make_sample),
    ):
        setattr(owner, name, make(getattr(owner, name)))
    akr_nonlayer.installed("OWN_COLUMNS")
