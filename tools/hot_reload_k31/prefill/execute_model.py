# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""Swaps the pipeline hand-off of a running engine from RCCL to vLLM's SDMA copy engines (PR #65658, #66677), as VLLM_PP_TRANSPORT=copy_engine does at start-up.
With RCCL a stage receives, computes and sends one after the other. The copy engines receive the next step while this one computes.
It wraps the runner because warm-up runs it, so the hot-reload engine sees it run, and the buffers are set up on all ranks before the first real step.
The worker still calls the RCCL transport, but with tensors of zero rows: only its metadata moves. A rollback needs nothing else, the buffers stay for the next swap."""

import functools
from collections import deque

import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group
from vllm.sequence import IntermediateTensors

TAG = 7265  # keeps these messages apart from the RCCL transport's metadata on the same group


class _Sent:
    def __init__(self, work, tensor):
        self.work, self.tensor = (
            work,
            tensor,
        )  # gloo reads the tensor until wait() returns

    def wait(self):
        self.work.wait()


class _Meta:
    """What the transport uses of the PP group: its metadata messages, as [seq, rows of each key in `keys`]."""

    def __init__(self, group, keys):
        self.group, self.keys = group, keys

    def isend_object(self, obj, dst):
        t = torch.tensor(
            [obj["seq"], *(obj["rows"][k] for k in self.keys)],
            dtype=torch.long,
            device="cpu",
        )
        return _Sent(
            torch.distributed.isend(
                t, dst=self.group.ranks[dst], group=self.group.cpu_group, tag=TAG
            ),
            t,
        )

    def recv_object(self, src):
        t = torch.empty(1 + len(self.keys), dtype=torch.long, device="cpu")
        torch.distributed.recv(
            t, src=self.group.ranks[src], group=self.group.cpu_group, tag=TAG
        )
        seq, *rows = t.tolist()
        return {"seq": seq, "rows": dict(zip(self.keys, rows))}


def _setup(runner):
    from vllm.distributed.pp_transport import intermediate_tensor_specs
    from vllm.distributed.pp_transport.copy_engine import CopyEngineTransport

    group, persistent = get_pp_group(), runner.intermediate_tensors
    ce = CopyEngineTransport(
        runner.vllm_config,
        group,
        persistent,
        intermediate_tensor_specs(persistent, runner.pp_handler.sequence_parallel),
        {},
    )
    send = None if group.is_last_rank else _Meta(group, sorted(ce.send_specs))
    recv = None if group.is_first_rank else _Meta(group, sorted(persistent.tensors))
    return ce, send, recv, deque()


def _keep_metadata(group, held):
    """VLLM drops a send without tensors before the peer has read it, which cancels it (issue #75200, PR #75201). Hold these sends until they are 32 steps old:
    no more than PP size + 1 steps are in flight, so the peer has read them and wait() returns at once."""
    pending = group._pending_isends
    while pending and len(pending[0][0]) == 1:
        held.append(pending.popleft()[0][0])
    while len(held) > 32:
        held.popleft().wait()


def make_function(original):
    @functools.wraps(original)
    def execute_model(
        self, scheduler_output, intermediate_tensors=None, dummy_run=False, *a, **k
    ):
        if get_pp_group().world_size == 1 or envs.VLLM_PP_TRANSPORT in (
            "copy_engine",
            "mori_io",
        ):
            return original(
                self, scheduler_output, intermediate_tensors, dummy_run, *a, **k
            )
        if (
            "_a4_pp_ce" not in self.__dict__
        ):  # collective: every rank gets here in the same call
            self._a4_pp_ce = _setup(self)
        ce, send, recv, held = self._a4_pp_ce
        _keep_metadata(get_pp_group(), held)
        real = not dummy_run and scheduler_output.total_num_scheduled_tokens > 0
        if real and recv is not None:
            intermediate_tensors = ce.recv(recv)
        out = original(self, scheduler_output, intermediate_tensors, dummy_run, *a, **k)
        if real and isinstance(out, IntermediateTensors):
            ce.send(out.tensors, send)
            out = IntermediateTensors({key: t[:0] for key, t in out.tensors.items()})
        return out

    return execute_model
