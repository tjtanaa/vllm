# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import abc
from collections.abc import Sequence
from dataclasses import dataclass

import torch


# state commits launched on a second stream: (event of their end, what they read)
_state_commits: list[tuple[torch.Event, object]] = []


def add_state_commit(done: torch.Event, inputs: object) -> None:
    _state_commits.append((done, inputs))


def join_state_commits() -> None:
    """The current stream waits for the commits that run beside it. Everything that
    reads or copies recurrent states after a commit comes behind this."""
    while _state_commits:
        done, _ = _state_commits.pop()
        torch.cuda.current_stream().wait_event(done)


@dataclass(frozen=True)
class RecoverSSMPostprocessMetadata:
    """Metadata used during postprocessing for align-mode prefix caching."""

    num_spec_decodes: int
    request_indices: torch.Tensor | None
    block_table: torch.Tensor
    num_computed_tokens: torch.Tensor
    block_size: int


class RecoverSSMMetadata(abc.ABC):
    @abc.abstractmethod
    def commit_recoverssm_state(
        self, num_accepted_tokens: torch.Tensor
    ) -> RecoverSSMPostprocessMetadata | None:
        raise NotImplementedError

    @classmethod
    def commit_recoverssm_states(
        cls, step: Sequence["RecoverSSMMetadata"], num_accepted_tokens: torch.Tensor
    ) -> Sequence[RecoverSSMPostprocessMetadata | None]:
        """The commits of a step's KV cache groups whose metadata is of this
        class, in one call (a subclass may fuse them)."""
        return [m.commit_recoverssm_state(num_accepted_tokens) for m in step]
