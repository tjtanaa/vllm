# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

import functools
import inspect
import types

import torch


@functools.cache
def _launcher(K, bm, bn, waves, swz):
    """AITER's 8-wave a8w8 kernel (kernels/gemm_a8w8_8wave.py) with one change: the epilogue scales in the order (acc * w_scale) * x_scale,
    which is what CK and hipBLASLt compute, so the bf16 output is bit-identical to them."""
    import aiter.ops.flydsl.kernels.gemm_a8w8_8wave as kw

    old = "(vec_f32[i] * (a_scales[ti][i] * b_scales[tj]))"
    src = inspect.getsource(kw.StoreC.store)
    assert old in src
    g = dict(kw.__dict__)
    exec(
        "class _S:\n"
        + src.replace(old, "((vec_f32[i] * b_scales[tj]) * a_scales[ti][i])"),
        g,
    )
    g["StoreC"] = type("StoreC", (kw.StoreC,), {"store": g["_S"].store})
    f = types.FunctionType(
        kw.compile_fp8_gemm_8w.__code__, g, "compile_fp8_gemm_8w_ck_order"
    )
    f.__kwdefaults__ = kw.compile_fp8_gemm_8w.__kwdefaults__
    return f(
        K=K,
        BLOCK_M=bm,
        BLOCK_N=bn,
        b_preshuffled=True,
        waves_per_eu=waves,
        xcd_swizzle=swz,
    )


def tile(m, n, k):
    """Tile (rows, columns) for this shape or None for the stock path. 256x256 is best once it gives about one workgroup per CU (measured from
    M=256 to 8192 over the K3.1 shapes); 128x256 covers the next smaller batches; below that the stock kernel wins."""
    if (
        n % 16 or k % 128 or k < 256 or m < 256
    ):  # short batches (decode): the stock kernel is up to 40% faster
        return None
    for bm in (256, 128):
        if -(-m // bm) * -(-n // 256) >= 180:
            return bm, 256


def run8w(XQ, WQ, xs, ws, Out, t):
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    m, k = XQ.shape
    n = WQ.shape[0]
    XQ = XQ.contiguous().view(torch.int8)
    xs = xs.reshape(-1).float().contiguous()
    ws = ws.reshape(-1).float().contiguous()
    st = fx.Stream(torch.cuda.current_stream(device=XQ.device))
    rows = min(
        m, (2**31 - 1) // max(2 * n, k) // t[0] * t[0]
    )  # the kernel has 32-bit byte offsets
    for i in range(0, m, rows):
        x, y = XQ[i : i + rows], Out[i : i + rows]
        _run_compiled(
            _launcher(k, *t, 2, 4),
            x.reshape(-1),
            WQ.view(torch.int8).view(-1),
            y.reshape(-1),
            xs[i : i + rows],
            ws,
            x.shape[0],
            n,
            st,
        )
    return Out


_warmed = set()


def warm(XQ, WQ, xs, ws, Y):
    """Compile both tiles of this K on its first eager call (a step of the swap or of warm-up, on all stages at once). Compiled on first use, the
    128 tile stopped the first medium-size step under load for seconds on every pipeline stage in turn. The result goes to a scratch buffer."""
    k = XQ.shape[1]
    if (
        k in _warmed
        or not tile(8192, WQ.shape[0], k)
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    _warmed.add(k)
    r = min(XQ.shape[0], 256)
    for bm in (256, 128):
        run8w(XQ[:r], WQ, xs.reshape(-1)[:r], ws, torch.empty_like(Y[:r]), (bm, 256))


def make_function(original):
    """FP8 per-token GEMMs without a tuned AITER row (all K3.1 TP1 shapes): 8-wave FlyDSL kernel instead of the CK default."""
    import aiter.ops.gemm_op_a8w8 as g

    def _gemm_a8w8_bpreshuffle_into(XQ, WQ, x_scale, w_scale, Y, bias):
        m, k = XQ.shape
        n, wk = WQ.shape
        ok = (
            k == wk
            and bias is None
            and "float8" in str(XQ.dtype)
            and Y.dtype == torch.bfloat16
            and Y.is_contiguous()
            and x_scale.numel() == m
            and w_scale.numel() == n
        )
        if ok and k not in _warmed and g._bpreshuffle_config(XQ, WQ) is None:
            warm(XQ, WQ.contiguous(), x_scale, w_scale, Y)
        if ok and (t := tile(m, n, k)) and g._bpreshuffle_config(XQ, WQ) is None:
            return run8w(XQ, WQ.contiguous(), x_scale, w_scale, Y, t)
        return original(XQ, WQ, x_scale, w_scale, Y, bias)

    return _gemm_a8w8_bpreshuffle_into
