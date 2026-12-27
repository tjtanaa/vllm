# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""Turns vLLM's specialized decode on in a running engine, for steps of at most 16 rows (1 or 2 requests of 5; 3 only if a graph of 15 rows is captured).
Every wider step keeps the normal path, so one engine with --max-num-seqs 32 serves batch 1 and 2 specialized and batch 8 and 32 as before: only the
start-up rule max_num_seqs x rows <= 16 is dropped, every other refusal stands. Target:
vllm.models.kimi_k3.amd.specialized_decode.hooks:SpecializedDecodeMixin.plan_specialized_decode
The kernels are built at the first eager step after the swap, the same step on every rank. They stay on the model for the next swap."""

import torch

from vllm.models.kimi_k3.amd.specialized_decode.hooks import SpecializedDecodeMixin
from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    MAX_ROWS,
    DecodeConfig,
    m1_reasons,
    unsupported,
)
from vllm.models.kimi_k3.amd.specialized_decode.runtime.decode import SpecializedDecode

_installed = None


def _build(model):
    config = model.vllm_config
    reasons = [r for r in unsupported(config) if not r.startswith("max_num_seqs")]
    spec, seqs = config.speculative_config, config.scheduler_config.max_num_seqs
    q = 1 if spec is None else spec.num_speculative_tokens + 1
    if config.parallel_config.decode_context_parallel_size == 1 and q > 1:
        reasons.append("speculative decoding at DCP1")
    if reasons:
        raise ValueError(
            "the specialized decode does not support: " + "; ".join(reasons)
        )
    seqs, sizes = (
        min(seqs, MAX_ROWS // q),
        config.compilation_config.cudagraph_capture_sizes,
    )
    while (
        sizes and seqs > 1 and seqs * q not in sizes
    ):  # no graph of this width: its steps are padded to a wider one, on the normal path
        seqs -= 1
    decode = SpecializedDecode(
        model.model,
        DecodeConfig(
            q=q,
            m1=not m1_reasons(config),
            interleave=config.parallel_config.cp_kv_cache_interleave_size,
            max_num_seqs=seqs,
        ),
    )
    decode.prepare_kv()
    return decode


def _after_step(model):
    """The fail-stop check of the specialized decode. Nothing once this file is swapped out."""
    current = SpecializedDecodeMixin.plan_specialized_decode
    if (decode := vars(model).get("_mono_on")) is not None and getattr(
        current, "__wrapped__", current
    ) is _installed:
        decode.after_step()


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
    checks["mono_on"] = _after_step


def make_function(original):
    global _installed

    def plan_specialized_decode(self, positions, intermediate_tensors):
        if (
            self.specialized_decode is not None
        ):  # started with decode_backend=latency_specialized
            return original(self, positions, intermediate_tensors)
        _watch()  # when it runs, not when it is only prepared (dry run, failed swap)
        if "_mono_on" not in vars(self):
            if torch.cuda.is_current_stream_capturing():  # the build launches, waits and votes: only in an eager step. The same on every rank
                print(
                    "mono_on: a graph was captured before the first eager step, it holds vLLM's layers",
                    flush=True,
                )
                return None
            object.__setattr__(self, "_mono_on", _build(self))
        return self._mono_on.plan(positions, intermediate_tensors)

    _installed = plan_specialized_decode
    return plan_specialized_decode
