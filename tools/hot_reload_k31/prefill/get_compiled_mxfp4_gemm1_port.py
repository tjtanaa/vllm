# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""AITER a4w4 GEMM1 (BM128 x BN256, split-K-half, separated gate/up): less energy per call, the kernel runs at the 1400 W cap.
- 32-row chunks that hold only sort padding are skipped, in the MFMAs and in the epilogue (cf. ROCm/aiter#8641). moe_sorting puts padding at the block end.
- Blocks of one expert are adjacent in the dispatch order of one XCD (moe_sorting emits blocks in expert order).
- MFMAs go chunk by chunk (A fixed, B varies); every accumulator keeps its own order. One A tile is staged in registers instead of two (238 VGPR).
- SiTU with beta = 4: two exponentials and one reciprocal instead of three and three. Same error against fp64 as stock, not the same bits.
Rows of padding stay unwritten: no GEMM2 epilogue stores them."""

VARIANT = (1, 2, 3, 4)
EPI = True
ALIGN = 8
DUO = False
FAST_ACT = True
LOOP = """                for J in range_constexpr(N_REPS):
                    mfma_cluster(bh[h], a_h, asc_cur, b_scale_v[slot_b], J, khalf=h)
                    rocdl.sched_barrier(0)
                    if const_expr(KT + 1 < K_TILES_PER_WAVE):
                        issue_b_load_half(bh[h], global_k_tile(KT + 1), J, h)
                    rocdl.sched_barrier(0)
"""
CHUNKS = """                for i in range_constexpr(LIM[0] * 2):
                    for J in (range(4) if i % 2 == 0 else range(3, -1, -1)):
                        _mma(accm[i][J], (i % 2) + 2 * h, 2 * h + J // 2, a_h[i][h], bh[h][J], asc_cur[i // 2], b_scale_v[slot_b][J % 2])
                    rocdl.sched_barrier(0)
                if const_expr(KT + 1 < K_TILES_PER_WAVE):
                    for J in range_constexpr(N_REPS):
                        issue_b_load_half(bh[h], global_k_tile(KT + 1), J, h)
                rocdl.sched_barrier(0)
"""
ACT = r"""def _fast_act(gs, us, act=None, situ_beta=None, situ_linear_beta=None, **k):
    if act != "situv2" or situ_beta != 4.0:
        return _activation_mul_batch(gs, us, act=act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta, **k)
    # beta tanh(g / beta) sigmoid(g) lb tanh(u / lb) for beta = 4 with two exponentials and one reciprocal:
    # X = e^(-g/2), Y = e^(-2|u|/lb): 4 lb (1 - X)(1 - Y) / ((1 + X)(1 + X^2)(1 + Y)), sign of u. g is cut at -50 (result 1e-20).
    L = 1.4426950408889634; F = fx.Float32; fma = lambda a, b, c: F(fmath.fma(a, b, c))
    X = [fx.exp2(fx.max(g, F(-50.0)) * F(-0.5 * L), fastmath="afn") for g in gs]
    Y = [fx.exp2(F(fmath.absf(u)) * F(-2.0 * L / situ_linear_beta), fastmath="afn") for u in us]
    one = F(1.0); c = F(4.0 * situ_linear_beta); num = []; den = []
    for g, x, y in zip(gs, X, Y):
        a = one + x; x2 = x * x; d = fma(x2, a, a); den.append(fma(y, d, d))
        n = fma(-c, x, c); n = fma(-y, n, n)
        num.append(n)
    R = [F(rocdl.rcp(T.f32, as_ir_value(d))) for d in den]
    return [(((n * r).bitcast(fx.Int32)) ^ (u.bitcast(fx.Int32) & fx.Int32(-2147483648))).bitcast(F) for n, r, g, u in zip(num, R, gs, us)]


"""


def patched_module():
    import importlib.util
    import os
    import sys
    import tempfile

    import aiter.ops.flydsl.kernels.mxfp4_gemm1 as stock

    name = (
        "aiter.ops.flydsl.kernels.mxfp4_gemm1_mskip"
        + "".join(map(str, VARIANT))
        + str(int(EPI))
        + f"g{ALIGN}"
        + f"v2bf{int(FAST_ACT)}"
    )
    s = open(stock.__file__).read()

    def rep(a, b):
        nonlocal s
        assert s.count(a) == 1, (s.count(a), a)
        s = s.replace(a, b)

    rep(
        "    def issue_a_ds_read(slot, khalf=None):\n",
        "    LIM = [kSubBlocks]\n    SUBS = [0, kSubBlocks]\n    MRS = [0, 0]\n\n    def issue_a_ds_read(slot, khalf=None):\n",
    )
    rep(
        "                (sub * 2 + i, k)\n                for sub in range_constexpr(kSubBlocks)\n",
        "                (sub * 2 + i, k)\n                for sub in range_constexpr(LIM[0])\n",
    )
    rep(
        "                for sub in range_constexpr(kSubBlocks):\n                    i0 = sub * 2 + 0\n",
        "                for sub in range_constexpr(LIM[0]):\n                    i0 = sub * 2 + 0\n",
    )
    lims = sorted(VARIANT)
    body = ""
    ind = "        "
    # smallest limit first: rows beyond n*32 are padding when index n*32 is not a token
    for n in lims[:-1]:
        body += f"{ind}if row_is_pad[{n}]:\n{ind}    run_lim({n})\n{ind}else:\n"
        ind += "    "
    body += f"{ind}run_lim({lims[-1]})\n"
    rep(
        "    if const_expr(k_wave == 1):\n        run_k_slice(0)\n",
        "    def run_lim(n):\n        LIM[0] = n\n        run_k_slice(0)\n        LIM[0] = kSubBlocks\n\n"
        "    row_is_pad = {}\n    if const_expr(k_split):\n        for _n in range_constexpr(1, 4):\n"
        "            row_is_pad[_n] = fx.Int32(rocdl.readfirstlane(T.i32, as_ir_value(_global_i32_at(arg_mind, m_row + fx.Int32(_n * 32))))) >= i32_ntok\n"
        "    if const_expr(k_split):\n"
        + body
        + "    elif const_expr(k_wave == 1):\n        run_k_slice(0)\n",
    )
    if EPI:
        rep(
            "        for mr in range_constexpr(split * MR_PER_SPLIT, (split + 1) * MR_PER_SPLIT):\n",
            "        for mr in range_constexpr(MRS[0], MRS[1]):\n",
        )
        rep(
            "                for sub in range_constexpr(kSubBlocks):\n                    chunk = m_block_idx * fx.Int32(kSubBlocks) + fx.Int32(sub)\n",
            "                for sub in range_constexpr(SUBS[0], SUBS[1]):\n                    chunk = m_block_idx * fx.Int32(kSubBlocks) + fx.Int32(sub)\n",
        )
        rep(
            "    if const_expr(epi_splits > 1):\n        for split",
            "    def run_split(split):\n        store_acc_split(split)\n        gpu.barrier()\n        run_rows(split, split * 2)\n        if row_is_pad[split * 2 + 1]:\n            pass\n        else:\n            run_rows(split, split * 2 + 1)\n\n    def run_rows(split, sub):\n        MRS[0], MRS[1] = sub * 2, sub * 2 + 2\n        SUBS[0], SUBS[1] = sub, sub + 1\n        run_epilogue(split)\n        store_scales()\n        SUBS[0], SUBS[1] = 0, kSubBlocks\n\n"
            "    if const_expr(k_split and epi_splits == 2):\n        run_split(0)\n        if row_is_pad[2]:\n            pass\n        else:\n            gpu.barrier()\n            run_split(1)\n    elif const_expr(epi_splits > 1):\n        for split",
        )
    rep(
        '        name=f"gemm1_a4w4_port_{name_suffix}",',
        '        name=f"gemm1_a4w4_port_{name_suffix}_mskip'
        + "".join(map(str, VARIANT))
        + str(int(EPI))
        + f"g{ALIGN}"
        + f"v2bf{int(FAST_ACT)}"
        + '",',
    )
    if DUO:  # one 8-wave workgroup runs two tiles, each half with its own LDS; the halves read the same weights when they share an expert
        rep(
            "    block_threads = num_waves * k_wave * 64\n",
            "    block_threads = num_waves * k_wave * 64 * 2\n",
        )
        rep(
            "        raw: fx.Array[fx.Uint8, lds_bytes, 16]\n",
            "        raw: fx.Array[fx.Uint8, lds_bytes * 2, 16]\n",
        )
        rep(
            "        bx_i32 = fx.Int32(bx)\n        lane = tx_i32 % 64\n        wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)\n",
            "        lane = tx_i32 % 64\n        wave8 = fx.Int32(rocdl.readfirstlane(T.i32, as_ir_value(tx_i32 // 64)))\n        half = wave8 // fx.Int32(4)\n        wave = wave8 % fx.Int32(4)\n"
            "        lds_raw_ptr = fx.recast_iter(fx.PointerType.get(fx.Uint8.ir_type, lds_raw_ptr.memspace, 16), fx.add_offset(lds_raw_ptr, half * fx.Int32(lds_bytes)))\n        wg_i32 = fx.Int32(bx)\n        bx_i32 = wg_i32 * fx.Int32(2) + half\n",
        )
        rep(
            "        grid_x = fx.Int64(i32_grid)\n",
            "        grid_x = fx.Int64((i32_grid + fx.Int32(1)) // fx.Int32(2))\n",
        )
    if ALIGN:  # blocks of one expert are adjacent in the dispatch order of one XCD: they read the same weights at the same time
        rep(
            "            if const_expr(xcd_swizzle > 0):\n                tile = _xcd(bx_i32)\n",
            f"""            if const_expr(BM == 128):
                xc = _umod(bx_i32, NXCD)
                wgid = xc * xq + (xc < xr).select(xc, xr) + _udiv(bx_i32, NXCD)
                {"pairs = (bound + fx.Int32(1)) // fx.Int32(2); dq = _udiv(pairs, NXCD); dr = _umod(pairs, NXCD); dc = _umod(wg_i32, NXCD); wgid = (dc * dq + (dc < dr).select(dc, dr) + _udiv(wg_i32, NXCD)) * fx.Int32(2) + half" if DUO else "pass"}
                m0 = wgid // fx.Int32(NUM_N_BLOCKS)
                win = (m0 // fx.Int32({ALIGN})) * fx.Int32({ALIGN})
                e0 = _global_i32_at(arg_eids, m0)
                before = fx.Int32(0)
                count = fx.Int32(0)
                for _i in range_constexpr({ALIGN}):
                    idx = win + fx.Int32(_i)
                    inside = idx < total_m_blocks
                    ei = _global_i32_at(arg_eids, inside.select(idx, m0))
                    before = before + (inside & (ei < e0)).select(fx.Int32(1), fx.Int32(0))
                    count = count + (inside & (ei == e0)).select(fx.Int32(1), fx.Int32(0))
                off = wgid - (win + before) * fx.Int32(NUM_N_BLOCKS)
                tile = (win + before + off % count) * fx.Int32(NUM_N_BLOCKS) + off // count
                tile = fx.Int32(rocdl.readfirstlane(T.i32, as_ir_value(tile)))
            elif const_expr(xcd_swizzle > 0):
                tile = _xcd(bx_i32)
""",
        )
    rep(
        "    a_reg_depth = min(2, kUnroll) if k_split else 0\n",
        "    a_reg_depth = min(1, kUnroll) if k_split else 0\n",
    )
    rep(LOOP, CHUNKS)
    if FAST_ACT:
        rep(
            "from flydsl.expr import const_expr, gpu, range_constexpr, rocdl\n",
            "from flydsl.expr import const_expr, gpu, range_constexpr, rocdl\nfrom flydsl.expr import math as fmath\n",
        )
        rep(
            "            result = _activation_mul_batch(\n",
            "            result = _fast_act(\n",
        )
        rep("@flyc.jit\ndef _gemm1_body(", ACT + "@flyc.jit\ndef _gemm1_body(")
    import hashlib

    name += "_" + hashlib.sha1(s.encode()).hexdigest()[:8]
    if name in sys.modules:
        return sys.modules[name]
    d = tempfile.mkdtemp(prefix="a6-g1-")
    p = os.path.join(d, name.rsplit(".", 1)[1] + ".py")
    open(p, "w").write(s)
    sp = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    try:
        sp.loader.exec_module(m)
    except BaseException:
        del sys.modules[name]
        raise
    return m


def make_function(original):
    import functools

    mod = patched_module()

    @functools.cache
    def _get_compiled_mxfp4_gemm1_port(
        BM, use_nt, inline_quant, prefetch_hidden, D_HIDDEN, D_INTER, NE, BN, BK, *rest
    ):
        # K = 512 has no split-K loop to patch; without XCD swizzle stock keeps the plain block order
        if (
            BM != 128
            or BN != 256
            or inline_quant
            or len(rest) < 14
            or rest[0]
            or D_HIDDEN // BK <= 2
            or rest[1] <= 0
            or rest[2] != "fp4"
            or rest[9:12] != (False, 4, 1)
            or rest[13]
        ):
            return original(
                BM,
                use_nt,
                inline_quant,
                prefetch_hidden,
                D_HIDDEN,
                D_INTER,
                NE,
                BN,
                BK,
                *rest,
            )
        n = (
            "interleave",
            "xcd_swizzle",
            "a_dtype",
            "out_dtype",
            "act",
            "situ_beta",
            "situ_linear_beta",
            "swiglu_limit",
            "enable_bias",
            "native_scale_layout",
            "num_waves",
            "k_wave",
            "bf16_act_quant",
            "unsorted_topk",
        )
        return mod.compile_gemm1_a4w4_port(
            BM,
            use_nt,
            inline_quant,
            prefetch_hidden=prefetch_hidden,
            D_HIDDEN=D_HIDDEN,
            D_INTER=D_INTER,
            NE=NE,
            BN=BN,
            BK=BK,
            **dict(zip(n, rest)),
        )

    return _get_compiled_mxfp4_gemm1_port
