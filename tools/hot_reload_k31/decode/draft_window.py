# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""python:vllm.v1.attention.ops.triton_unified_attention:unified_attention
Split-K attention with a causal sliding window and 2 to 8 queries per request (speculative verify, block draft): lay the segments over the window's
tiles, as vLLM does for one query since PR #61646, not over the whole context. vLLM cuts the whole context into 16 segments, so with a window of 2048
one segment holds (context / 16) tokens at 4k and the whole window from 32k on: the draft gets slower as the context grows.
The layout covers the windows of all queries of a request (window + 7 keys). Every other case runs as before, one query included.
Which keys are read does not change; the partial sums are cut at other places, so the last bits of the result can differ."""

import inspect
import types

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops import triton_unified_attention as ops
from vllm.v1.attention.ops.triton_attention_helpers import cdiv_fn

EXTRA = ops.MAX_3D_QUERY_LEN - 1


@triton.jit
def split_k_segment_layout(
    seq_len,
    NUM_SEGMENTS: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    WINDOW_SEGMENTS: tl.constexpr,
):
    base_tile = tl.maximum(seq_len - SLIDING_WINDOW - 7, 0) // TILE_SIZE
    num_tiles = cdiv_fn(seq_len, TILE_SIZE) - base_tile
    tiles_per_segment = cdiv_fn(num_tiles, NUM_SEGMENTS)
    num_active = cdiv_fn(num_tiles, tiles_per_segment)
    return base_tile, tiles_per_segment, num_active


def _with_layout(kernel):
    """VLLM's kernel with the layout above in place of its own."""
    fn = kernel.fn
    names = dict(fn.__globals__, split_k_segment_layout=split_k_segment_layout)
    copy = types.FunctionType(
        fn.__code__, names, fn.__name__, fn.__defaults__, fn.__closure__
    )
    copy.__kwdefaults__, copy.__annotations__, copy.__module__, copy.__qualname__ = (
        fn.__kwdefaults__,
        dict(inspect.get_annotations(fn)),
        fn.__module__,
        fn.__qualname__,
    )
    return triton.jit(copy)


def make_function(original):
    assert EXTRA == 7
    stock = inspect.unwrap(original)
    kernel, reduce = (
        _with_layout(ops.kernel_unified_attention),
        _with_layout(ops.reduce_segments),
    )

    class Kernel:
        def __getitem__(self, grid):
            def launch(**kw):
                assert kw["IS_3D"] and not kw["WINDOW_SEGMENTS"]
                kernel[grid](**{**kw, "WINDOW_SEGMENTS": True})

            return launch

    class Reduce:
        def __init__(self, window):
            self.window = window

        def __getitem__(self, grid):
            return lambda **kw: reduce[grid](
                **{**kw, "WINDOW_SEGMENTS": True, "SLIDING_WINDOW": self.window}
            )

    class Either:
        """2D launches (batch over the split-K threshold) keep vLLM's kernel."""

        def __getitem__(self, grid):
            return (
                Kernel()[grid] if len(grid) == 3 else ops.kernel_unified_attention[grid]
            )

    def bound(window):
        names = dict(
            stock.__globals__,
            kernel_unified_attention=Either(),
            reduce_segments=Reduce(window),
        )
        f = types.FunctionType(
            stock.__code__, names, stock.__name__, stock.__defaults__, stock.__closure__
        )
        f.__kwdefaults__ = stock.__kwdefaults__
        return f

    windows = {}

    def unified_attention(*args, **kw):
        window = 1 + kw["window_size"][0] if "window_size" in kw else 0
        plain = (
            window > 0
            and 2 <= kw.get("max_seqlen_q", 0) <= ops.MAX_3D_QUERY_LEN
            and kw.get("causal") is True
            and kw.get("chunk_lookback", -1) < 0
            and kw.get("mm_prefix_range") is None
            and (kw.get("rswa_window") is None or kw.get("rswa_prefix_lens") is None)
            and int(kw.get("kv_quant_mode") or 0)
            != int(ops.KVQuantMode.INT4_PER_TOKEN_HEAD)
        )
        if not plain:
            return original(*args, **kw)
        if window not in windows:
            windows[window] = bound(window)
        return windows[window](*args, **kw)

    return unified_attention
