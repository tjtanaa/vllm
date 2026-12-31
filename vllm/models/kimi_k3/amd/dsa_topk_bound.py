# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local top 2048 of a DSA decode step for rows of any length (dsa_topk_bound.cu).

One group a row takes a lower bound from a sample, packs the keys above it into LDS
and chooses there. Exact, the same values as AITER's top_k_per_row_decode, whose time
grows with the longest row. Off: VLLM_K3_DSA_TOPK_BOUND=0.

`ShortLists`: in front of the rank merge the exact 2048 are not needed. The list then
holds the keys over a bound at the rank's 512th key, and the merge
(ops/third_party/topk_merge) gets the bound. Where a rank's bound lies over the global
cut, the merge takes that rank's exact 2048 from the whole scores. The final slots are
the same. Off: VLLM_K3_DSA_TOPK_512=0."""

import ctypes
import functools
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)
SOURCE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "dsa_topk_bound.cu")
K, MAX_ROWS = 2048, 256


@functools.cache
def _library():
    if os.environ.get("VLLM_K3_DSA_TOPK_BOUND", "1") == "0":
        return None
    from vllm.models.kimi_k3.amd import kda_in_core

    try:
        if "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName:
            return None
        lib = kda_in_core.load(SOURCE)
    except Exception as err:
        logger.warning("DSA top-k with a sampled bound is not available: %s", err)
        return None
    logger.info("DSA decode: top-k with a sampled bound")
    return lib


class _Args(ctypes.Structure):
    _fields_ = (
        [(k, ctypes.c_void_p) for k in ["s", "ends", "oi", "ov"]]
        + [("wd", ctypes.c_long), ("os", ctypes.c_long), ("m", ctypes.c_int)]
        + [("slow", ctypes.c_void_p), ("bnd", ctypes.c_void_p)]
    )


def _serves(logits, lengths, out, values) -> bool:
    return (
        values is not None
        and logits.ndim == 2
        and 0 < logits.shape[0] <= MAX_ROWS
        and out.shape == values.shape == (logits.shape[0], K)
        and logits.dtype == values.dtype == torch.float32
        and lengths.dtype == out.dtype == torch.int32
        and lengths.shape == (logits.shape[0],)
        and lengths.is_contiguous()
        and logits.stride(1) == out.stride(1) == values.stride(1) == 1
        and out.stride(0) == values.stride(0)
        and logits.shape[1] % 4 == logits.stride(0) % 4 == out.stride(0) % 4 == 0
        and not (logits.data_ptr() | out.data_ptr() | values.data_ptr()) & 15
    )


class ShortLists:
    """While it is entered, `select` may make a short list for a call of `rows` rows.
    `given` then holds the call and its bounds, until the merge is launched."""

    active: "ShortLists | None" = None

    def __init__(self, rows: int):
        self.rows = rows
        self.given: tuple | None = None

    def __enter__(self):
        ShortLists.active = self
        return self

    def __exit__(self, *exc):
        ShortLists.active = None


@functools.cache
def _merge_kernel():
    from vllm.models.kimi_k3.amd.ops.third_party.topk_merge import gather_merge_bound

    logger.info("DSA decode: lists down to the 512th key in front of the rank merge")
    return gather_merge_bound.compile_topk_gather_merge()


def short_lists(rows: int) -> "ShortLists | None":
    """For a step whose merge is the amd-kernels one (akr_dsa.gather_merge)."""
    from vllm.models.kimi_k3.amd import akr_dsa

    if (
        os.environ.get("VLLM_K3_DSA_TOPK_512", "1") == "0"
        or akr_dsa.gather_merge_comm() is None
        or not akr_dsa.on("GATHER_MERGE")
        or _library() is None
    ):
        return None
    return ShortLists(rows)


def merge(gm, given, scores, local_idx, token_pages, slots, indptr, page, stride):
    """The rank merge of short lists."""
    from amd_kernels.common.tensor_shim import _run_compiled

    logits, lengths, _, _, bounds = given
    _run_compiled(
        _merge_kernel(),
        scores.data_ptr(),
        local_idx.data_ptr(),
        token_pages.data_ptr(),
        slots.data_ptr(),
        indptr.data_ptr(),
        gm.ctl.data_ptr(),
        gm.counts.data_ptr(),
        logits.data_ptr(),
        lengths.data_ptr(),
        bounds.data_ptr(),
        *gm.ptrs,
        scores.shape[0],
        gm.rank,
        scores.stride(0),
        local_idx.stride(0),
        token_pages.stride(0),
        page,
        stride,
        logits.stride(0),
        torch.cuda.current_stream(scores.device),
    )


def warm_up(gm) -> None:
    """Every rank, before the graphs: compiles the merge with one empty row."""
    if short_lists(1) is None:
        return
    device = gm.device
    scores = torch.full((1, K), float("-inf"), device=device)
    places = torch.full((1, K), -1, dtype=torch.int32, device=device)
    lengths = torch.full((1,), K, dtype=torch.int32, device=device)
    pages = torch.zeros(1, K // 64, dtype=torch.int32, device=device)
    slots = torch.empty(K, dtype=torch.int32, device=device)
    indptr = torch.empty(2, dtype=torch.int32, device=device)
    # a bound of 0: the list is the exact one
    given = (scores, lengths, places, scores, torch.zeros_like(lengths))
    merge(gm, given, scores, places, pages, slots, indptr, 64, 64)
    torch.accelerator.synchronize(device)


def select(logits, lengths, out, values) -> bool:
    """True: done. False: a call this kernel does not serve."""
    if not _serves(logits, lengths, out, values) or (lib := _library()) is None:
        return False
    lists, bounds = ShortLists.active, None
    if lists is not None and lists.rows == logits.shape[0]:
        bounds = torch.empty(lists.rows, dtype=torch.int32, device=logits.device)
        lists.given = (logits, lengths, out, values, bounds)
    args = _Args(
        logits.data_ptr(),
        lengths.data_ptr(),
        out.data_ptr(),
        values.data_ptr(),
        logits.stride(0),
        out.stride(0),
        logits.shape[0],
        None,
        None if bounds is None else bounds.data_ptr(),
    )
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    launch = lib.topk_bound if bounds is None else lib.topk_bound_512
    error = launch(ctypes.byref(args), ctypes.c_void_p(stream))
    if error:
        raise RuntimeError(f"topk_bound: HIP error {error}")
    return True
