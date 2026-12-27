# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""DSpark draft, greedy: the 4 Markov steps (w1 lookup, w2 GEMM over the whole vocabulary, add, 2-part argmax, copy; 7 launches each) in one launch of
amd-kernels' markov_gumbel_fused_v163840_r512 (credit: amd-kernels PR #10). That kernel is written for probabilistic drafting; with request index -1 it
takes the plain argmax (first column on ties) and writes no draft-logits cache, which is the greedy loop of vLLM.
Target: vllm.v1.worker.gpu.spec_decode.dspark.speculator:DSparkSpeculator._sample_markov_chain
Covers 1 to 48 requests and 1 to 8 draft tokens, bf16, vocabulary 163840, rank 512, base logits of all requests on every rank; the rest runs the original.
The bias is summed in another order than AITER's GEMM, so a draft can differ where the two best logits are within one bf16 step. Drafts are verified: this
changes nothing in the output distribution, and every rank runs the same kernel on the same input.
A wait inside the kernel gives up after about 3 s and sets an error word: vLLM's FailStop (specialized decode) reads it and stops the engine."""

import torch
from amd_kernels.sampling import markov_gumbel_common as mk

from vllm.distributed import get_tp_group
from vllm.models.kimi_k3.amd.specialized_decode.hooks import SpecializedDecodeMixin
from vllm.models.kimi_k3.amd.specialized_decode.runtime.guards import FailStop
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

ERR = 8  # ERR_OFF of the kernel
_buf = _failstop = _installed = _agreed = None
_reasons = set()


def _after_step(model):
    current = DSparkSpeculator._sample_markov_chain
    if _failstop is not None and getattr(current, "__wrapped__", current) is _installed:
        _failstop.after_step()


def _watch():
    """One hook for all files that check something per step: files that each wrap it build a chain that grows with every swap."""
    checks = vars(SpecializedDecodeMixin).get("_step_checks")
    if checks is None:
        checks, hook = {}, SpecializedDecodeMixin.after_specialized_decode_step

        def after_specialized_decode_step(self):
            hook(self)
            for check in tuple(checks.values()):
                check(self)

        SpecializedDecodeMixin._step_checks = checks
        SpecializedDecodeMixin.after_specialized_decode_step = (
            after_specialized_decode_step
        )
    checks["draft_markov"] = _after_step


def _buffers(w1, k):
    global _buf, _failstop
    if _buf is None:
        d = w1.device
        scratch = torch.zeros(
            mk.host.markov_scratch_dwords(w1, 1), dtype=torch.int32, device=d
        )
        # never read or written for request index -1; the kernel only needs addresses of the right type
        _buf = dict(
            idx=torch.full(
                (mk.host.markov_max_rows(w1), 8), -1, dtype=torch.int64, device=d
            ),
            t=torch.zeros(1, device=d),
            seed=torch.zeros(1, dtype=torch.int64, device=d),
            cache=torch.zeros(1, 8, w1.shape[0], dtype=torch.bfloat16, device=d),
            scratch=scratch,
        )
        tp = get_tp_group()
        _failstop = FailStop(
            scratch[ERR : ERR + 1], tp.rank_in_group, tp.world_size, tp.cpu_group
        )
    return _buf


def _args(spec, base, prev, sample_pos, out, prev_indices):
    if (
        prev_indices is None
        or spec.draft_logits is not None
        or spec.use_confidence_head
        or getattr(spec, "use_acceptance_estimator", False)
    ):
        return None
    m = spec.model
    if (
        getattr(m, "has_recurrent_markov_head", False)
        or hasattr(m, "apply_output_logit_transform")
        or m.draft_id_to_target_id is not None
    ):
        return None
    p, head = m.logits_processor, m.model.markov_head
    if p.scale != 1.0 or getattr(p, "soft_cap", None):
        return None
    w1, w2, (n, k, _) = (
        head.markov_w1.weight.data,
        head.markov_w2.weight.data,
        base.shape,
    )
    if (
        tuple(w1.shape) not in mk.host.markov_gumbel_fused_shapes()
        or n > mk.host.markov_max_rows(w1)
        or k > 8
    ):
        return None
    if (
        _agreed is None and torch.cuda.is_current_stream_capturing()
    ):  # buffers and the vote need an eager call first. The same on every rank
        print(
            "draft_markov: a graph was captured before the first eager call, it holds vLLM's loop",
            flush=True,
        )
        return None
    b = _buffers(w1, k)
    a = (
        base,
        w1,
        w2,
        prev,
        prev_indices,
        out,
        b["idx"][:n, :k],
        sample_pos.contiguous() if sample_pos.stride(1) != 1 else sample_pos,
        b["t"],
        b["seed"],
        b["cache"],
        b["scratch"],
        None,
    )
    why = mk.host.markov_gumbel_fused_blocker(*a)
    if why is not None and why not in _reasons:
        _reasons.add(why)
        print("draft_markov: vLLM's loop runs:", why, flush=True)
    return a if _agree(why is None) and why is None else None


def _agree(ok):
    """All TP ranks take the same path: one vote at the first eager call that gets this far. What comes before it (request count, sampling mode,
    model type) is the same on every rank; only this rank's weights and device are not, and those do not change later."""
    global _agreed
    if _agreed is None:
        votes = torch.tensor([int(ok)], dtype=torch.int32)
        torch.distributed.all_reduce(
            votes, op=torch.distributed.ReduceOp.MIN, group=get_tp_group().cpu_group
        )
        _agreed = bool(votes[0])
        if ok and not _agreed:
            print(
                "draft_markov: another rank cannot run the kernel, vLLM's loop runs on all",
                flush=True,
            )
    return _agreed


def make_function(original):
    global _installed

    def _sample_markov_chain(
        self,
        base_logits,
        hidden,
        prev,
        idx_map,
        sample_pos,
        out_tokens,
        *,
        prev_indices=None,
    ):
        a = _args(self, base_logits, prev, sample_pos, out_tokens, prev_indices)
        if a is None:
            return original(
                self,
                base_logits,
                hidden,
                prev,
                idx_map,
                sample_pos,
                out_tokens,
                prev_indices=prev_indices,
            )
        _watch()
        mk.host.markov_gumbel_fused(*a)
        return None

    _installed = _sample_markov_chain
    return _sample_markov_chain
