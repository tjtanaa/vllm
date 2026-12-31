# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER's MXFP4 experts of Kimi-K3's prefill, with small changes.

Sum: the slot rows are read once, so cached loads only push other lines out of
L2. AITER's own switch for non-temporal loads, same bits.

Part 1: SiTUv2 with one reciprocal and two exponentials an output in place of
three tanh, for beta 4 only:
  4 tanh(g/4) sigmoid(g) lb tanh(u/lb) = 4 lb (1-a)(1-b) / ((1+a)(1+aa)(1+b)),
  a = exp(-g/2), b = exp(-2u/lb). Same error to FP64, not the same bits.

MI355X, us a MoE layer, parts 1 and 2 and the sum in a row, at 4096 / 8192 /
16384 rows: 593 / 929 / 1561, sum 580 / 892 / 1530, both 579 / 887 / 1512.
"""

import functools
import importlib.util
import inspect
import sys
from typing import Any

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

LOG2E = 1.4426950408889634


def _situ(gs, us, lb):
    import flydsl.expr as fx
    from flydsl.expr import rocdl
    from flydsl.expr.typing import T, as_ir_value

    f = fx.Float32
    one = f(1.0)
    # The exponents stop at 30: the denominator stays under 2**121, and the
    # output is 0, or the tanh of up is -1, long before.
    a = [fx.exp2(fx.min(g * f(-0.5 * LOG2E), f(30.0)), fastmath="afn") for g in gs]
    b = [fx.exp2(fx.min(u * f(-2.0 / lb * LOG2E), f(30.0)), fastmath="afn") for u in us]
    den = [(one + x) * (one + x * x) * (one + y) for x, y in zip(a, b)]
    r = [f(rocdl.rcp(T.f32, as_ir_value(d))) for d in den]
    return [(one - x) * (one - y) * f(4.0 * lb) * q for x, y, q in zip(a, b, r)]


@functools.cache
def _part1_module():
    """A copy of AITER's kernel module with this activation. AITER's stays."""
    import aiter.ops.flydsl.kernels.mxfp4_gemm1 as stock

    with open(stock.__file__) as file:
        text = file.read()
    old = 'name=f"gemm1_a4w4_port_{name_suffix}"'
    if text.count(old) != 1 or not hasattr(stock, "_activation_mul_batch"):
        raise RuntimeError("AITER's kernel source has changed")
    name = stock.__name__ + "_one_rcp"
    spec = importlib.util.spec_from_loader(name, loader=None)
    assert spec is not None
    module: Any = importlib.util.module_from_spec(spec)
    module.__package__, module.__file__ = stock.__package__, stock.__file__
    sys.modules[name] = module
    text = text.replace(old, 'name=f"gemm1_a4w4_port_{name_suffix}_rcp1"')
    exec(compile(text, stock.__file__, "exec"), module.__dict__)

    def activation(gates, ups, act="silu", situ_beta=1.0, situ_linear_beta=1.0, **_):
        assert act == "situv2" and situ_beta == 4.0
        return _situ(gates, ups, float(situ_linear_beta))

    module._activation_mul_batch = activation
    return module


def _one_rcp(stock):
    signature = inspect.signature(stock)

    @functools.cache
    def get(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        v = bound.arguments
        if (
            v["act"] == "situv2"
            and v["situ_beta"] == 4.0
            and v["BM"] == 64
            and v["BN"] == 256
            and v["a_dtype"] == v["out_dtype"] == "fp4"
            and not v["inline_quant"]
            and not v["enable_bias"]
        ):
            first = ("BM", "use_nt", "inline_quant")
            return _part1_module().compile_gemm1_a4w4_port(
                *(v[n] for n in first), **{n: x for n, x in v.items() if n not in first}
            )
        return stock(*args, **kwargs)

    return get


def _streaming_sum(stock, min_rows: int):
    @functools.wraps(stock)
    def run(target, out, token_num, *args, **kwargs):
        if token_num >= min_rows:
            kwargs["streaming_loads"] = True
        return stock(target, out, token_num, *args, **kwargs)

    return run


@functools.cache
def install() -> None:
    """Once a process, before the first graph is captured."""
    if envs.VLLM_K3_SP_EXPERT_SUM_STREAM_MIN_ROWS > 0:
        import aiter.ops.flydsl.moe_kernels as moe_kernels

        moe_kernels._run_moe_reduction = _streaming_sum(
            moe_kernels._run_moe_reduction, envs.VLLM_K3_SP_EXPERT_SUM_STREAM_MIN_ROWS
        )
    if envs.VLLM_K3_SP_EXPERT_ONE_RCP:
        import aiter.ops.flydsl.mxfp4_gemm1_kernels as part1

        part1._get_compiled_mxfp4_gemm1_port = _one_rcp(
            part1._get_compiled_mxfp4_gemm1_port
        )
    logger.info(
        "Kimi-K3 prefill experts: top-16 sum streams from row %d on (0: off), "
        "part 1 with one reciprocal: %s",
        envs.VLLM_K3_SP_EXPERT_SUM_STREAM_MIN_ROWS,
        envs.VLLM_K3_SP_EXPERT_ONE_RCP,
    )
