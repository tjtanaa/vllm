# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

import functools
import inspect
import math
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


def shuffled(B):
    """(16,16) preshuffled copy of the weight, kept on the parameter object itself: it lives and dies with that weight and an address that is used
    again cannot find it. A reload that writes new values into the same parameter drops it, see _drop_on_reload."""
    s = getattr(B, "_shuffled_16x16", None)
    if s is None:
        from aiter.ops.shuffle import shuffle_weight

        s = B._shuffled_16x16 = shuffle_weight(B.t().contiguous(), layout=(16, 16))
    return s


def _drop_on_reload():
    """Drop the copies in finalize_model_weights, where every load and update path of vLLM ends, after the last write to the parameters. The per-layer
    hook is not enough: a layerwise reload runs it on temporary parameters and then copies the result into the old ones. Lab form: a final version
    shuffles the weight itself in process_weights_after_loading and has no second copy."""
    import sys

    from vllm.model_executor.model_loader import weight_utils

    finalize = weight_utils.finalize_model_weights
    if getattr(finalize, "_drops_shuffled", False):
        return

    @functools.wraps(finalize)
    def finalize_model_weights(model, *args, **kwargs):
        for p in model.parameters():
            p.__dict__.pop("_shuffled_16x16", None)
        return finalize(model, *args, **kwargs)

    finalize_model_weights._drops_shuffled = True
    # All three must be loaded: they import the function by name, see below.
    import vllm.model_executor.model_loader.reload.inplace
    import vllm.model_executor.model_loader.reload.layerwise
    import vllm.model_executor.model_loader.utils

    for mod in list(sys.modules.values()):  # they import the function by name
        if getattr(mod, "__dict__", {}).get("finalize_model_weights") is finalize:
            mod.finalize_model_weights = finalize_model_weights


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
    """Linears that fell to torch._scaled_mm (hipBLASLt) because (N, K) has no tuned AITER row: where tile() says so use the 8-wave FlyDSL kernel."""
    _drop_on_reload()

    def apply_scaled_mm(self, *, A, B, out_dtype, As, Bs, bias, output_shape):
        k, n = B.shape
        m = A.shape[0]
        # Not while a graph is captured: the graph would record the shuffle and hold the address of a copy that a reload drops.
        ok = (
            bias is None
            and As.numel() == m
            and Bs.numel() == n
            and out_dtype == torch.bfloat16
            and not torch.cuda.is_current_stream_capturing()
        )
        t = tile(m, n, k) if ok else None
        if (
            t or ok and tile(8192, n, k)
        ):  # also for small batches: made in warm-up, not in the first long prompt
            W = shuffled(B)
            warm(A, W, As, Bs, torch.empty(m, n, dtype=out_dtype, device=A.device))
        if not t:
            return original(
                self,
                A=A,
                B=B,
                out_dtype=out_dtype,
                As=As,
                Bs=Bs,
                bias=bias,
                output_shape=output_shape,
            )
        out = run8w(
            A, W, As, Bs, torch.empty(m, n, dtype=out_dtype, device=A.device), t
        )
        return out[: math.prod(output_shape[:-1])].view(
            *output_shape
        )  # short batches come padded

    return apply_scaled_mm
