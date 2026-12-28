"""The DSA top-k rows' exchange beside the query projections.

In a sequence-parallel prefill step the indexer's rows cross the links on the
step's side stream, while q_b, W_UK and the KV cache write run on the main one.
The sparse MLA backend waits before its first collective and its first read of
the rows. VLLM_K3_SP_TOPK_GATHER_BESIDE=1 turns it on.
"""

from collections.abc import Callable

import torch

import vllm.envs as envs

_side: torch.cuda.Stream | None = None
# Inside a sequence-parallel DSA layer. The indexer op takes this as an argument:
# a graph replay runs the op, not the layer around it.
_in_layer = False
# The event of a started exchange and the tensors it reads.
_pending: tuple[torch.cuda.Event, tuple[torch.Tensor, ...]] | None = None


def enter_layer(side: torch.cuda.Stream) -> None:
    global _side, _in_layer
    _side, _in_layer = side, envs.VLLM_K3_SP_TOPK_GATHER_BESIDE


def leave_layer() -> None:
    global _in_layer
    _in_layer = False


def wanted() -> bool:
    return _in_layer


def start(exchange: Callable[[], None], *reads: torch.Tensor) -> None:
    """Run exchange() on the side stream; wait() orders its readers behind it."""
    global _pending
    assert _side is not None
    wait()
    _side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(_side):
        exchange()
    event = torch.cuda.Event()
    event.record(_side)
    _pending = event, reads


def wait() -> None:
    """Order the current stream behind a started exchange, if there is one."""
    global _pending
    if _pending is not None:
        torch.cuda.current_stream().wait_event(_pending[0])
        _pending = None
