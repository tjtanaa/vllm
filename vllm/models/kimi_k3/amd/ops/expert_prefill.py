# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AITER's MXFP4 experts of Kimi-K3's prefill, with small changes.

Sum: the slot rows are read once, so cached loads only push other lines out of
L2. AITER's own switch for non-temporal loads, same bits.

Part 1: SiTUv2 with one reciprocal and two exponentials an output in place of
three tanh, for beta 4 only:
  4 tanh(g/4) sigmoid(g) lb tanh(u/lb) = 4 lb (1-a)(1-b) / ((1+a)(1+aa)(1+b)),
  a = exp(-g/2), b = exp(-2u/lb). Same error to FP64, not the same bits.

Tiles at 8193 to 16384 rows: part 1 reads an expert's weights once for 128 rows
in place of 64, on rows padded to 128. Part 2 stays at 64 rows, where 9 % of the
tiles are then empty: they end at once. AITER runs 2049 to 4096 rows with part 2
like that already, so they get the early end too. Same bits. Whole call 1679 ->
1600 us at 16384 rows with all three changes.

MI355X, us a MoE layer, parts 1 and 2 and the sum in a row, at 4096 / 8192 /
16384 rows: 593 / 929 / 1561, sum 580 / 892 / 1530, both 579 / 887 / 1512.
"""

import functools
import importlib.util
import inspect
import linecache
import os
import sys
import tempfile
from typing import Any

import torch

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
            and v["BM"] in (64, 128)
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


# Set while a step's experts run: takes the slots [tokens, 16, N] in place of the
# sum, or returns False (_SumPush in sequence_parallel.py).
sum_sink: Any = None


def _streaming_sum(stock, min_rows: int):
    signature = inspect.signature(stock)

    @functools.wraps(stock)
    def run(target, out, token_num, *args, **kwargs):
        if sum_sink is not None:
            v = signature.bind(target, out, token_num, *args, **kwargs).arguments
            plain = not any(
                v.get(n) is not None and v[n] is not False
                for n in ("expert_mask", "topk_weights", "is_fp8", "is_fp4")
            ) and not v.get("skip_dropped")
            if plain and out.dtype == target.dtype == torch.bfloat16:
                slots = target.view(token_num, v["topk"], v["model_dim"])
                if sum_sink(slots):
                    return None
        if token_num >= min_rows:
            kwargs["streaming_loads"] = True
        return stock(target, out, token_num, *args, **kwargs)

    return run


_TILES_64 = (
    "flydsl_mxmoe_g1_a4w4_64x256x256_situv2_xcd2",
    "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_reduce_sbm64_sp2401",
)
_TILES_128 = {
    "block_m": 128,
    "kernelName1": "flydsl_mxmoe_g1_a4w4_128x256x256_situv2_xcd2",
    "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x128_reduce_sbm128_sp2401",
}


def _table_128(stock):
    """AITER's lookup, with its 16384-row entry exchanged while it runs."""
    plain = getattr(stock, "__wrapped__", stock)

    @functools.lru_cache(maxsize=2048)
    def get_2stage_cfgs(token, *args, **kwargs):
        import aiter.fused_moe as fused_moe

        found = stock(token, *args, **kwargs)  # loads the table too
        keep = fused_moe.cfg_2stages
        if token != 16384 or kwargs.get("config_file") is not None or keep is None:
            return found
        table = {
            key: {**row, **_TILES_128}
            if key[2] == token and (row["kernelName1"], row["kernelName2"]) == _TILES_64
            else row
            for key, row in keep[0].items()
        }
        if table == keep[0]:
            return found
        try:
            fused_moe.cfg_2stages = (table, keep[1])
            return plain(token, *args, **kwargs)
        finally:
            fused_moe.cfg_2stages = keep

    return get_2stage_cfgs


# (old, new) in AITER's kernels/mxmoe_gemm_v2.py and kernels/mxmoe_dispatcher.py
_BODY = (
    (
        "    write_limit=None,\n):\n    # GEMM2 double-buffers",
        "    write_limit=None,\n    expert=None,\n):\n    # GEMM2 double-buffers",
    ),
    (
        "    if const_expr(SBM == BM):\n        e = rocdl",
        "    if const_expr(expert is not None):\n        e = expert\n"
        "    elif const_expr(SBM == BM):\n        e = rocdl",
    ),
)
_LAUNCH = (
    (
        "from .mxmoe_gemm_v2 import (\n",
        "from .mxmoe_gemm_v2 import _raw\nfrom .mxmoe_gemm_v2_exit import (\n",
    ),
    (
        "        def run_unit(unit_bx, mn_idx=None):\n",
        "        def run_unit(unit_bx, mn_idx=None, expert=None):\n",
    ),
    (
        "                write_limit=write_limit,\n            )\n",
        "                write_limit=write_limit,\n"
        "                expert=expert,\n            )\n",
    ),
    # The first row of a tile tells if it has any. It is requested with the expert
    # number and before the inputs, else an empty tile would wait for them.
    (
        """                issue_all_a_loads(m_block_idx * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx, mn_idx=(m_block_idx, n_block_idx))
""",
        """                row = m_block_idx * fx.Int32(BM)
                first = global_typed_ptr(arg_stids, T.i32)[row]
                expert = global_typed_ptr(arg_eids, T.i32)[_udiv(row, fx.Int32(SBM))]
                rocdl.sched_barrier(0)
                issue_all_a_loads(m_block_idx * fx.Int32(BM))
                rocdl.sched_barrier(0)
                first = fx.Int32(rocdl.readfirstlane(T.i32, _raw(first)))
                first = first & fx.Int32(0xFFFFFF)
                expert = rocdl.readfirstlane(T.i32, _raw(expert))
                if first < i32_M:
                    run_unit(unit_bx, mn_idx=(m_block_idx, n_block_idx), expert=expert)
""",
    ),
    ("_v2_biasabi7{route_guard_tag}", "_v2_biasabi7{route_guard_tag}_exit"),
)


def _changed_copy(stock, changes):
    """AITER's kernel module with these changes, under another name, as a file:
    FlyDSL reads the source of what it compiles."""
    with open(stock.__file__) as file:
        text = file.read()
    for old, new in changes:
        if text.count(old) != 1:
            raise RuntimeError("AITER's kernel source has changed")
        text = text.replace(old, new)
    name = stock.__name__ + "_exit"
    path = os.path.join(tempfile.mkdtemp(prefix="k3_expert_"), f"{name}.py")
    with open(path, "w") as file:
        file.write(text)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_loader(name, loader=None)
    assert spec is not None
    module: Any = importlib.util.module_from_spec(spec)
    module.__package__, module.__file__ = stock.__package__, path
    sys.modules[name] = module
    exec(compile(text, path, "exec"), module.__dict__)
    return module


@functools.cache
def _part2_module():
    import aiter.ops.flydsl.kernels.mxmoe_dispatcher as launch
    import aiter.ops.flydsl.kernels.mxmoe_gemm_v2 as body

    _changed_copy(body, _BODY)
    return _changed_copy(launch, _LAUNCH)


def _exit_without_rows(stock):
    signature = inspect.signature(stock)

    @functools.wraps(stock)
    def get_g2(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        v = bound.arguments
        if (
            (v["BM"], v["SBM"]) == (64, 128)
            and v["epilog"] == "reduce"
            and (v["g2_spart"] or 0) > 0
            and not v["persist"]
            and v["a_dtype"] == v["b_dtype"] == "fp4"
        ):
            return _part2_module().get_g2(*args, **kwargs)
        return stock(*args, **kwargs)

    return get_g2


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
    if envs.VLLM_K3_SP_EXPERT_TILE_128:
        import aiter.fused_moe as fused_moe
        import aiter.ops.flydsl.kernels.mxmoe_dispatcher as part2

        fused_moe.get_2stage_cfgs = _table_128(fused_moe.get_2stage_cfgs)
        part2.get_g2 = _exit_without_rows(part2.get_g2)
    logger.info(
        "Kimi-K3 prefill experts: top-16 sum streams from row %d on (0: off), "
        "part 1 with one reciprocal: %s, 128-row tiles: %s",
        envs.VLLM_K3_SP_EXPERT_SUM_STREAM_MIN_ROWS,
        envs.VLLM_K3_SP_EXPERT_ONE_RCP,
        envs.VLLM_K3_SP_EXPERT_TILE_128,
    )
