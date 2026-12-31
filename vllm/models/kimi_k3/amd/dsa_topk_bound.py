# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local top 2048 of a DSA decode step for rows of any length (dsa_topk_bound.cu).

One group a row takes a lower bound from a sample, packs the keys above it into LDS
and chooses there. Exact, the same values as AITER's top_k_per_row_decode, whose time
grows with the longest row. Off: VLLM_K3_DSA_TOPK_BOUND=0."""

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
        + [("slow", ctypes.c_void_p)]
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


def select(logits, lengths, out, values) -> bool:
    """True: done. False: a call this kernel does not serve."""
    if not _serves(logits, lengths, out, values) or (lib := _library()) is None:
        return False
    args = _Args(
        logits.data_ptr(),
        lengths.data_ptr(),
        out.data_ptr(),
        values.data_ptr(),
        logits.stride(0),
        out.stride(0),
        logits.shape[0],
        None,
    )
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    error = lib.topk_bound(ctypes.byref(args), ctypes.c_void_p(stream))
    if error:
        raise RuntimeError(f"topk_bound: HIP error {error}")
    return True
