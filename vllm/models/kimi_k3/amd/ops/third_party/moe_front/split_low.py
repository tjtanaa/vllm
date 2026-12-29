# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""split.py for up to 96 rows on 8 ranks: same inputs, same bits, same exchange, shorter end.

- The tokens route on the tile groups of K slices 2 and 3, which have no activation to compute (up to 32 rows).
- Shared down projection, up to 32 rows: 32 groups of their own (ids 224..255, the compute units that split.py leaves
  empty) read the weights of 256 of its 448 blocks of 16 columns while the big products run; the other blocks go three a
  group to 64 tile groups that are free early. Nobody waits for the extra groups: without a free unit they start late.
- The last writer of the activation stores a go word on 28 lines instead of all readers polling the count.
- A fragment of the activation is spread over the four waves.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl_ods
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, Vector as Vec

from amd_kernels.gemm.bf16_latent_down_mxfp4_quant_k7168_n3584.reference import K, N
from amd_kernels.moe.router_sigmoid_bias_top16_e896_h7168.aux import (EPOCH_BASE, IDS_WORDS, NE, aux_counts, aux_expert_blocks, aux_max_blocks, aux_pair_row, aux_prefill, aux_publish_cum,
                  aux_zero_masks, lds_or, mask_words)
from amd_kernels.moe.router_sigmoid_bias_top16_e896_h7168.topk import (LDS_WORDS, MAXC, NQ, RANK_UNROLL, TOPK, _ballot, _popcount, topk_fast_write, topk_new, topk_pivot, topk_q_keys,
                   topk_rank_start, topk_rank_step, topk_slow_out, topk_slow_select,
                   topk_finish, topk_tie_masks)

RN = 896
from amd_kernels.moe.layer_tail_k2_h7168_ranks8.experts import tanh_libm
from amd_kernels.moe.allreduce_latent_rmsnorm_up_proj_h3584_n896_ranks8.norm_math import pk_bf16
from amd_kernels.moe.mxfp4_h3584_i3072_e896_top16.common import hold
from amd_kernels.common.rank8_signal import SYS, flag_store, spin_until
POLL_SLEEP = 1
SI = 768
ST = SI // 16  # 48 tiles
FLAG_WORDS = 512  # own tag | partial sums written
BOX_ROW, BOX_ROWS, BOX_FLAGS = 32, 192, 4096  # mailbox: [parity][source rank][block][row] of 16 B codes + scale word; a flag line of 128 B a block before it

# Wide form, 193 to 384 rows (MT 13 to 24): a token group routes 3 or 4 tokens, one a wave, so that the shared down
# projection and the exchange keep groups of their own; the accumulators live in AGPRs.
NARROW_MT = 12
WIDE_IDS, WIDE_WORKSPACE = 384 * 16, 384 * 16 + 384  # the tokens' tagged expert ids | one epoch word a group


def box_rows(mt): return BOX_ROWS if mt <= NARROW_MT else 2 * BOX_ROWS


def box_base(world, mt):
    """The two forms keep mailboxes of their own: a slow rank may still read those of the call before."""
    return BOX_FLAGS + (0 if mt <= NARROW_MT else 2 * world * (112 // world) * BOX_ROWS * BOX_ROW)


def box_bytes(world, mt=NARROW_MT): return box_base(world, mt) + 2 * world * (112 // world) * box_rows(mt) * BOX_ROW


def tokens_a_group(mt, world, sd):
    room = 224 - 112 // world - (112 if sd else 0)
    return next(t for t in (2, 3, 4) if -(-16 * mt // t) <= room)


def wide_shared_max(world):
    """Rows up to which the wide form takes the shared down projection: above 256 a launch of its own is faster
    (4.7 us at 288 rows, 6.5 at 384)."""
    return min(256, 4 * (112 - 112 // world) // 16 * 16)


TN = 64
TILES = N // TN  # 56
NB = K // 64  # 112 K blocks
NWV = 4
W_CM = 2  # nt
SC0 = 0x1  # workgroup-coherent through the L2 the K slices of a tile share (placement tile_peers_share_l2)
SC1 = 0x10  # agent-scope (cross-XCD) partial stores / loads
XCDS = 8
MT_MAX = 24
RING_BYTES = 140 * 1024
CNT_STRIDE = 128  # bytes: one counter per tile, each on its own line
TS = 144  # LDS bf16 tile row stride, bytes
SCALE_FLOOR = 92
QCOLS = N // 2
QGROUPS = N // 32


def ring_depth(mt: int) -> int:
    return next(r for r in (4, 3, 2) if (4 + mt) * 2048 * r <= RING_BYTES)


def partial_bytes(mt: int, ks: int) -> int:
    return TILES * ks * 16 * mt * TN * 4


def _raw(v):
    if not isinstance(v, ir.Value) and hasattr(v, "ir_value"):
        return v.ir_value()
    return v


def _sb():
    fx.rocdl.sched_barrier(0)


def _lds_ptr(byte_addr):
    return llvm.inttoptr(ir.Type.parse("!llvm.ptr<3>"), _raw(fx.Int64(byte_addr)))


def _atomic_add(addr, v):
    """Returning scalar global RMW by one active lane; the caller drained its sc1 stores first."""
    low = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int64(addr).to(fx.Int32)))
    high = fx.Int32(fx.rocdl.readfirstlane(T.i32, (fx.Int64(addr) >> 32).to(fx.Int32)))
    pointer = (low.to(fx.Uint32).to(fx.Uint64) | (high.to(fx.Uint32).to(fx.Uint64) << 32)).bitcast(fx.Int64)
    inc = fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(v)))
    return fx.Int32(llvm.inline_asm(T.i32, [fx.as_ir_value(inc), fx.as_ir_value(pointer)],
                                    "s_atomic_add $0, $2, 0 glc\n\ts_waitcnt lgkmcnt(0)", "=s,0,s,~{memory}",
                                    has_side_effects=True, is_align_stack=False,
                                    asm_dialect=llvm.AsmDialect.AD_ATT))


def _fmax3_abs(a, b, c):
    return fx.Float32(llvm.inline_asm(T.f32, [fx.as_ir_value(fx.Float32(v)) for v in (a, b, c)],
                                      "v_max3_f32 $0, |$1|, |$2|, |$3|", "=v,v,v,v", has_side_effects=False))


def _cvt_pk_fp4(old, a, b, scale_f32, sel):
    """v_cvt_scalef32_pk_fp4_f32: two f32 / scale -> two e2m1 into byte ``sel`` of ``old``."""
    return fx.Int32(llvm.call_intrinsic(T.i32, "llvm.amdgcn.cvt.scalef32.pk.fp4.f32",
                                        [fx.as_ir_value(old), fx.as_ir_value(a), fx.as_ir_value(b),
                                         fx.as_ir_value(scale_f32), fx.as_ir_value(fx.Int32(sel))], [], []))


def _f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


ROUND_GU = 1  # gate and up rounded to bf16 before the activation, as the stock projection's output is


def _unpack(w):
    """2 dwords of bf16 pairs -> 4 dwords, a bf16 in the low half of each"""
    a, b = fx.Int32(w[0]), fx.Int32(w[1])
    return [a, a >> 16, b, b >> 16]


def mfma_agpr(a, b, acc):
    """v_mfma_f32_16x16x32_bf16 with the accumulator in AGPRs (the first one starts from the inline 0)."""
    ops, cons = [_raw(a), _raw(b)], "=a,v,v"
    if acc is not None:
        ops.append(_raw(acc))
        cons += ",0"
    return llvm.inline_asm(T.vec(4, T.f32), ops, f"s_nop 4\n\tv_mfma_f32_16x16x32_bf16 $0, $1, $2, {'$0' if acc is not None else '0'}", cons,
                           has_side_effects=True)


@launcher
def compile_front(mt: int, ks: int, xcd: int, world: int = 8, xchg: int = 2, stamps: int = 0, sd: int = 1):
    N3, KSH, NSH, SSH = 112, 768, 7168, 24  # shared down projection: 112 groups x 64 columns, 24 K steps of 32
    MT, KS, SHUF, WB, XCDL = mt, ks, 0, 0, xcd
    AUX, SKEL = 1, 0
    GRID = TILES * KS
    OWN = 32 if MT <= 2 and XCDL and sd and world == 8 else 0  # groups of the shared down projection alone
    MR_ALLOC = 16 * MT
    WIDE = MT > NARROW_MT
    IDS_VECS = (192 * TOPK + 255) // 256
    MWORDS = 12 if WIDE else mask_words(16 * MT)
    MASK_B = NE * MWORDS * 4
    SLAB = SC0 if XCDL else SC1
    assert 1 <= MT <= MT_MAX and KS == 4 and NB % KS == 0
    NBK = NB // KS  # K blocks per workgroup
    MR = 16 * MT
    WF = 4  # weight groups per slot, one a wave: down (this rank's columns), router, gate, up
    R = ring_depth(MT) if WIDE else 4 if (WF + MT) * 2048 * 4 <= RING_BYTES else 3
    W = world
    NDG, STEP, NBL = N // 16 // W, W // 4, 112 // W  # 16-column groups of this rank, tiles a group, 32-column blocks
    BR, BOX0 = box_rows(MT), box_base(W, MT)
    TPG = tokens_a_group(MT, W, sd) if WIDE else 1
    NW = 4 if WIDE else 1  # waves that rank a token
    HR = 2 if WIDE else 1  # passes of 256 rows in the exchange
    CW, EW, EO = (4, 1, BR * 4) if xchg == 2 else (8, 8, 4)  # mailbox layout in dwords: packed | 32 B a row
    assert W in (4, 8) and NBL * 128 <= BOX_FLAGS
    SLOT = (WF + MT) * 2048
    LDS = R * SLOT
    XD = MT * 2  # activation DMAs per block
    XPW = (XD + NWV - 1) // NWV
    PER = 2 + XPW  # DMAs per wave per block
    TILE_BYTES = MR * TS
    assert LDS <= RING_BYTES and (R - 1) * PER <= 63 and TILE_BYTES <= LDS and 4 * (MT + 1) * 1024 <= LDS and LDS >= MASK_B + 4096 + 256, (LDS, R, PER)
    PBYTES = partial_bytes(MT, KS)
    
    @fx.struct
    class Shared:
        buf: fx.Array[fx.Uint8, LDS, 16]
        xch: fx.Array[fx.Int32, 4 if WIDE else NWV * 64 * 8, 16]
        ent: fx.Array[fx.Int32, NW * LDS_WORDS["ent"], 16]
        osig: fx.Array[fx.Float32, NW * LDS_WORDS["osig"], 16]
        oid: fx.Array[fx.Int32, NW * LDS_WORDS["oid"], 16]
        tie: fx.Array[fx.Int32, NW * LDS_WORDS["tie"], 16]
        tex: fx.Array[fx.Int32, NW * LDS_WORDS["tex"], 16]
        tmask: fx.Array[fx.Int32, NW * LDS_WORDS["tmask"], 16]

    name = f"splitlow{W}x{xchg}s{stamps}d{sd}_moe_front_k7168_n3584_e896_mt{MT}_ks{KS}" + ("_shuf" if SHUF else "_row") \
        + ("_bf16" if WB else "") + ("_xcd" if XCDL else "")

    @flyc.kernel(name=name, known_block_size=[64 * NWV, 1, 1])
    def kernel(arg_x: fx.Int64, arg_w: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64, arg_o: fx.Int64,
               arg_p: fx.Int64, arg_c: fx.Int64, arg_wr: fx.Int64, arg_pr: fx.Int64, arg_fl: fx.Int64, arg_bias: fx.Int64, arg_ow: fx.Int64, arg_oid: fx.Int64, arg_aux: fx.Int64, arg_sti: fx.Int64, arg_sw: fx.Int64, arg_sei: fx.Int64, arg_nv: fx.Int64, arg_mi: fx.Int64, arg_rs: fx.Int64, arg_ws: fx.Int64, arg_ps: fx.Int64, arg_so: fx.Int64, arg_wd: fx.Int64, arg_sh: fx.Int64, arg_ctr: fx.Int64, p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64, i32_rank: fx.Int32,
               i32_m: fx.Int32, i32_os: fx.Int32, i32_scale: fx.Int32, i32_cap: fx.Int32):
        tx, bid = fx.thread_idx.x, fx.block_idx.x
        smem = fx.SharedAllocator().allocate(Shared).peek()
        lane = tx % 64
        wave = fx.Int32(fx.rocdl.readfirstlane(T.i32, tx // 64))
        if const_expr(XCDL):
            kz = (bid // XCDS) % KS
            tile = (bid % XCDS) * (TILES // XCDS) + (bid // XCDS) // KS
        else:
            kz = bid % KS
            tile = bid // KS
        n0 = tile * TN
        b0 = kz * NBK
        g = lane // 16
        l16 = lane % 16
        r8 = lane // 8

        xr = buffer_ops.create_buffer_resource_from_addr(arg_x, num_records_bytes=i32_m * (K * 2))
        lds_base = fx.Int32(fx.ptrtoint(smem.buf.ptr))
        xch_base = fx.Int32(fx.ptrtoint(smem.xch.ptr))
        dlive, dg = tile % STEP == 0, tile // STEP  # W = 8: every second tile holds a down group
        wad = (wave == 0).select(arg_w, (wave == 1).select(arg_wr, arg_ws))
        wrec = (wave == 0).select(dlive.select(fx.Int32(N // W * K * 2), fx.Int32(0)), (wave == 1).select(fx.Int32(RN * K * 2), (tile < ST).select(fx.Int32(2 * SI * K * 2), fx.Int32(0))))
        wr = buffer_ops.create_buffer_resource_from_addr(wad, num_records_bytes=wrec)  # no records: zeros, nothing is read
        wrow = (wave == 0).select(dg, tile) * 16 + (wave == 3).select(fx.Int32(SI), fx.Int32(0))
        flags = buffer_ops.create_buffer_resource_from_addr(arg_fl, num_records_bytes=FLAG_WORDS * 4)
        tagw = (bid < GRID).select(bid, bid + 256) if OWN else bid  # words 480..511: the tags of the extra groups
        tag = fx.Int32(buffer_ops.buffer_load(flags, tagw, vec_width=1, dtype=fx.Int32, cache_modifier=SC1 | 1)) + 1

        def stamp(slot):
            if const_expr(stamps):
                t_ = fx.Int32(llvm.inline_asm(T.i32, [], "s_memrealtime s[100:101]\n\ts_waitcnt lgkmcnt(0)\n\ts_mov_b32 $0, s100", "=s,~{s100},~{s101},~{memory}", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))
                srs = buffer_ops.create_buffer_resource_from_addr(arg_c + fx.Int64(TILES * CNT_STRIDE), num_records_bytes=64 * 224 * 8 * 4)
                buffer_ops.buffer_store(t_, srs, ((tag & 63) * 224 + bid) * 8 + slot, mask=tx == 0, cache_modifier=SC1)
        stamp(0)

        def tile_role():
            # DMA jj of a fragment: rows 8 jj + r8, 16-byte piece (lane % 8) ^ ((r8 >> 1) | (jj << 2)) of the line
            w_src, w_dst = [], []
            for jj in range_constexpr(2):
                pc = (lane % 8) ^ ((r8 // 2) + jj * 4)
                off = (wrow + jj * 8 + r8) * (K * 2) + pc * 16
                w_src.append(off)
                w_dst.append((wave * 2 + jj) * 1024)
            x_src, x_dst = [], []
            for i in range_constexpr(XPW):
                d = wave + i * NWV
                d = (d < XD).select(d, fx.Int32(XD - 1))  # spare DMAs repeat the last one (same bytes, same place)
                jx = d % 2
                row = (d // 2) * 16 + jx * 8 + r8
                row = (row < i32_m).select(row, i32_m - 1)  # rows past M read the last row; never stored
                px = (lane % 8) ^ ((r8 // 2) + jx * 4)
                x_src.append(row * (K * 2) + px * 16)
                x_dst.append((WF * 2 + d) * 1024)
            aux_w = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), W_CM)
            aux_x = ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 0)

            def issue(rs, dst, src, b, soff, aux):
                d = fx.Int32(fx.rocdl.readfirstlane(T.i32, lds_base + (b % R) * SLOT + dst))
                lp = fx.to_llvm_ptr(fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int64(d)))
                _rocdl_ods.raw_ptr_buffer_load_async_lds(
                    rs, lp, fx.Int32(16).ir_value(), fx.Int32(src).ir_value(),
                    fx.Int32(soff).ir_value(), fx.Int32(0).ir_value(), aux=aux)

            def dma(b):
                bg = b0 + b
                for q in range_constexpr(2):
                    issue(wr, w_dst[q], w_src[q], b, bg * 128, aux_w)
                for q in range_constexpr(XPW):
                    issue(xr, x_dst[q], x_src[q], b, bg * 128, aux_x)

            r8r = l16 % 8
            hh = l16 // 8
            pair = wave // 2  # this wave's weight groups 2 pair, 2 pair + 1
            half = wave % 2  # and the K half (of each 64-block) it multiplies
            rd_off = hh * 1024 + (r8r * 8 + ((half * 4 + g) ^ ((r8r // 2) + hh * 4))) * 16

            def rd(b, pos, extra=0):
                p = _lds_ptr(lds_base + (rd_off + extra) + (b % R) * SLOT + pos * 2048)
                return Vec(llvm.load(T.vec(4, T.i32), p, alignment=16)).bitcast(fx.BFloat16)

            # wave = one K half x every second row fragment (2 j + pair) x all 7 weight groups: 6 + 7 fragment reads from LDS for
            # 42 MFMAs at 192 rows (two weight groups x all rows: 12 + 4 + 6)
            MH = (MT + 1) // 2
            ME = 2 * MH  # fragments counted with the one past an odd MT (computed on stale bytes, never stored)
            zero4 = lambda: None if WIDE else Vec.filled(4, 0.0, fx.Float32)
            acc = [[zero4() for _ in range_constexpr(MH)] for _ in range_constexpr(1)]
            sacc = [[zero4() for _ in range_constexpr(MH)] for _ in range_constexpr(2)]
            racc = [zero4() for _ in range_constexpr(MH)]

            def read_ops(b):
                return [rd(b, g_) for g_ in range_constexpr(WF)], [rd(b, WF + 2 * j, pair * 2048 if 2 * j + 1 < MT else 0) for j in range_constexpr(MH)]  # odd MT: the last pair reads fragment MT - 1 twice (never past the ring), its copy is never stored

            def mm(w, x, c):
                return Vec(fx.rocdl.mfma_f32_16x16x32_bf16(Vec.make_type(4, fx.Float32), [w, x, c, 0, 0, 0]))

            def mfmas(ops):
                wv, xv = ops
                if const_expr(WIDE):
                    for rows_, k_ in ((acc[0], 0), (racc, 1), (sacc[0], 2), (sacc[1], 3)):
                        for j in range_constexpr(MH):
                            rows_[j] = mfma_agpr(wv[k_], xv[j], rows_[j])
                    return
                for j in range_constexpr(MH):
                    acc[0][j] = mm(wv[0], xv[j], acc[0][j])
                for j in range_constexpr(MH):
                    racc[j] = mm(wv[1], xv[j], racc[j])
                for p in range_constexpr(2):
                    for j in range_constexpr(MH):
                        sacc[p][j] = mm(wv[2 + p], xv[j], sacc[p][j])

            def barrier():
                llvm.inline_asm(None, [], "s_barrier", "~{memory}", has_side_effects=True)

            # each wave multiplies one K half of every block for two weight groups, so an activation fragment read from
            # LDS feeds two MFMAs; the reads of block b + 1 overlap the MFMAs of block b, and slot b is refilled
            # (block b + R) once every wave has read it (lgkmcnt(0) before the barrier)
            pre_bytes = fx.Int64(i32_cap) * 4
            aux_prefill(bid * (64 * NWV) + tx, GRID * 64 * NWV, i32_m, i32_cap, fx.Int32(0),
                        buffer_ops.create_buffer_resource_from_addr(arg_sti, num_records_bytes=pre_bytes),
                        buffer_ops.create_buffer_resource_from_addr(arg_sw, num_records_bytes=pre_bytes),
                        buffer_ops.create_buffer_resource_from_addr(arg_mi, num_records_bytes=pre_bytes),
                        buffer_ops.create_buffer_resource_from_addr(arg_sti, num_records_bytes=pre_bytes))
            for b in range_constexpr(R):
                dma(b)
            _sb()
            fx.rocdl.s_waitcnt(vmcnt=(R - 1) * PER)
            barrier()
            _sb()
            ops_a = read_ops(0)
            for b in range_constexpr(NBK):
                _sb()
                if const_expr(b + 1 < NBK):
                    fx.rocdl.s_waitcnt(lgkmcnt=0, vmcnt=(min(b + R - 1, NBK - 1) - (b + 1)) * PER)
                    barrier()
                    _sb()
                    ops_b = read_ops(b + 1)
                    _sb()
                    if const_expr(b + R < NBK):
                        dma(b + R)
                    _sb()
                mfmas(ops_a)
                if const_expr(b + 1 < NBK):
                    ops_a = ops_b

            # the K halves sum in a fixed order: half 0 + half 1
            def fold_halves(rows):  # rows: lists of MH accumulators
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for q in range_constexpr(len(rows)):
                    for j in range_constexpr(MH):
                        if half == 1:
                            llvm.store(rows[q][j].bitcast(fx.Int32), _lds_ptr(lds_base + ((q * ME + 2 * j + pair) * 64 + lane) * 16), alignment=16)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                for q in range_constexpr(len(rows)):
                    for j in range_constexpr(MH):
                        rows[q][j] = rows[q][j] + Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + ((q * ME + 2 * j + pair) * 64 + lane) * 16), alignment=16)).bitcast(fx.Float32)

            both = [acc[0], racc, sacc[0], sacc[1]]
            if const_expr(WIDE):
                for rows_ in both:
                    rows_[:] = [Vec(v) for v in hold(rows_)]
            fold_halves(both)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            rpr = buffer_ops.create_buffer_resource_from_addr(arg_pr, num_records_bytes=KS * MR_ALLOC * (RN * 4))
            for i in range_constexpr(MH):
                rv = racc[i].bitcast(fx.Int32)
                rv = Vec.from_elements([(fx.Int32(rv[e]) & fx.Int32(-2)) | (tag & 1) for e in range_constexpr(4)], fx.Int32)
                rm = 2 * i + pair
                buffer_ops.buffer_store(rv, rpr, ((kz * MR_ALLOC + rm * 16 + l16) * RN + tile * 16 + g * 4) * 4, offset_is_bytes=True,
                                        mask=(half == 0) & (rm < MT), cache_modifier=SC1)
            buffer_ops.buffer_store(tag, flags, bid, mask=tx == 0, cache_modifier=SC1)

            pr = buffer_ops.create_buffer_resource_from_addr(arg_p, num_records_bytes=PBYTES)

            def slab_off(k, m, grp):  # dwords of this lane's 4 fp32 of fragment m, down group grp, in slice k
                return (((k * MT + m) * NDG + grp) * 64 + lane) * 4

            for j in range_constexpr(MH):
                m = 2 * j + pair
                buffer_ops.buffer_store(acc[0][j].bitcast(fx.Int32), pr, slab_off(kz, m, dg) * 4, offset_is_bytes=True,
                                        mask=(half == 0) & dlive & ((m * 16 + l16) < i32_m), cache_modifier=SC1)
            psr = buffer_ops.create_buffer_resource_from_addr(arg_ps, num_records_bytes=TILES * KS * 2 * MT * 1024)

            def s_off(k, m, p):
                return (((tile * KS + k) * 2 + p) * MT + m) * 64 + lane

            for p in range_constexpr(2):
                for j in range_constexpr(MH):
                    m = 2 * j + pair
                    buffer_ops.buffer_store(sacc[p][j].bitcast(fx.Int32), psr, s_off(kz, m, p) * 16, offset_is_bytes=True,
                                            mask=(half == 0) & (tile < ST) & ((m * 16 + l16) < i32_m), cache_modifier=SLAB)
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            buffer_ops.buffer_store(tag, flags, 256 + bid, mask=tx == 0, cache_modifier=SC1)  # partial sums are in memory
            stamp(1)
            need = ((kz < MT) & (tile < ST)).select(fx.Int32(KS), fx.Int32(0))
            if tx == 0:
                cnt_addr = arg_c + fx.Int64(tile) * CNT_STRIDE
                old = _atomic_add(cnt_addr, 1)
                ebase = old - (old & (KS - 1))
                arrived = old + 1 - ebase
                while arrived < need:
                    arrived = _atomic_add(cnt_addr, 0) - ebase
            fx.gpu.barrier()

            def peer(a):  # the block of rank (rank + lane) % W
                rot = [p0, p1, p2, p3, p4, p5, p6, p7][:W]; out = rot[W - 1]
                for i in range_constexpr(W - 2, -1, -1):
                    out = (lane == i).select(rot[i], out)
                return out + a

            def exchange(blk):
                # 32 columns x all rows: sum the slices of two groups, quantize, post to the peers, take theirs (protocol: collectives/handshake_ranks8, exchange_flag)
                ft = (blk * 2 + lane // 4) * STEP
                fb = (ft // 7) + 8 * ((ft % 7) * KS + lane % KS) if XCDL else ft * KS + lane % KS
                stale = fx.Int32(1)
                while stale != 0:
                    seen = fx.Int32(buffer_ops.buffer_load(flags, 256 + fb, vec_width=1, dtype=fx.Int32, mask=lane < 8, cache_modifier=SC1 | 1))
                    stale = _popcount(_ballot((lane < 8) & (seen != tag)))
                    fx.rocdl.s_sleep(POLL_SLEEP)
                fx.gpu.barrier()
                stamp(2)
                for jj in range_constexpr((MT + 3) // 4):
                    m = jj * 4 + wave
                    ok = m < MT
                    for gg in range_constexpr(2):
                        parts = [Vec(buffer_ops.buffer_load(pr, slab_off(k, ok.select(m, fx.Int32(0)), blk * 2 + gg), vec_width=4, dtype=fx.Int32, cache_modifier=SC1)).bitcast(fx.Float32) for k in range_constexpr(KS)]
                        v = parts[0]
                        for k in range_constexpr(1, KS):
                            v = v + parts[k]
                        if ok:
                            llvm.store(v.to(fx.BFloat16).bitcast(fx.Int32), _lds_ptr(lds_base + (m * 16 + l16) * 64 + (gg * 16 + g * 4) * 2), alignment=8)
                fx.rocdl.s_waitcnt(lgkmcnt=0)
                fx.gpu.barrier()
                done = []  # a pass: 256 rows, one a thread
                for h_ in range_constexpr(HR):
                    row = tx + 256 * h_
                    live = row < i32_m
                    words = [Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + live.select(row, fx.Int32(0)) * 64 + 16 * q), alignment=16)) for q in range_constexpr(4)]
                    vals = []
                    for q in range_constexpr(4):
                        for k in range_constexpr(4):
                            w = fx.Int32(words[q][k])
                            vals.append(_f32(w << 16))
                            vals.append(_f32(w & fx.Int32(-65536)))
                    amax = _fmax3_abs(vals[0], vals[1], vals[2])
                    for q in range_constexpr(3, 31, 2):
                        amax = _fmax3_abs(vals[q], vals[q + 1], amax)
                    amax = _fmax3_abs(vals[31], vals[31], amax)
                    t = (((amax * fx.Float32(1.0 / 6.0)).bitcast(fx.Int32)) + fx.Int32(0x7FFFFF)) >> 23
                    e8 = (t > SCALE_FLOOR).select(t, fx.Int32(SCALE_FLOOR))
                    scale_f = _f32(e8 << 23)
                    outw = []
                    for d in range_constexpr(4):
                        pw = fx.Int32(0)
                        for k in range_constexpr(4):
                            pw = _cvt_pk_fp4(pw, vals[8 * d + 2 * k], vals[8 * d + 2 * k + 1], scale_f, k)
                        outw.append(pw)
                    code = Vec.from_elements(outw, fx.Int32)
                    done.append((row, live, code, e8))
                qr = buffer_ops.create_buffer_resource_from_addr(arg_q, num_records_bytes=i32_m * QCOLS)
                sr = buffer_ops.create_buffer_resource_from_addr(arg_s, num_records_bytes=i32_m * QGROUPS)

                def out(row, live, src, c, e):  # block blk of rank src into the row-major codes and scales
                    buffer_ops.buffer_store(c, qr, row * (QCOLS // 4) + (src * NBL + blk) * 4, mask=live)
                    buffer_ops.buffer_store(fx.Int32(e).to(fx.Int8), sr, row * QGROUPS + src * NBL + blk, mask=live)

                for row, live, code, e8 in done:
                    out(row, live, i32_rank, code, e8)
                if const_expr(xchg):
                    cr = buffer_ops.create_buffer_resource_from_addr(arg_ctr, num_records_bytes=4096)
                    ep_ = fx.Int32(fx.rocdl.readfirstlane(T.i32, buffer_ops.buffer_load(cr, blk, vec_width=1, dtype=fx.Int32))) + 1
                    box = lambda src: fx.Int64(BOX0) + fx.Int64((((ep_ & 1) * W + src) * NBL + blk) * (BR * BOX_ROW))
                    rot = [p0, p1, p2, p3, p4, p5, p6, p7]
                    for d in range_constexpr(1, W):
                        dr = buffer_ops.create_buffer_resource_from_addr(rot[d] + box(i32_rank), num_records_bytes=BR * BOX_ROW)
                        if const_expr(xchg != 3):
                            for row, live, code, e8 in done:
                                buffer_ops.buffer_store(code, dr, row * CW, mask=live, cache_modifier=SYS)
                                buffer_ops.buffer_store(e8, dr, row * EW + EO, mask=live, cache_modifier=SYS)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    stamp(3)
                    if (wave == 0) & (lane >= 1) & (lane < W):
                        flag_store(peer(fx.Int64(blk * 128 + i32_rank * 4)), ep_)
                        spin_until(p0 + fx.Int64(blk * 128 + ((i32_rank + lane) & (W - 1)) * 4), ep_)
                    fx.gpu.barrier()
                    stamp(4)
                    got = []
                    for d in range_constexpr(1, W):
                        mr = buffer_ops.create_buffer_resource_from_addr(p0 + box((i32_rank + d) & (W - 1)), num_records_bytes=BR * BOX_ROW)
                        for row, live, _c, _e in done:
                            got.append((row, live, (i32_rank + d) & (W - 1),
                                        Vec(buffer_ops.buffer_load(mr, row * CW, vec_width=4, dtype=fx.Int32, mask=live, cache_modifier=SYS)),
                                        fx.Int32(buffer_ops.buffer_load(mr, row * EW + EO, vec_width=1, dtype=fx.Int32, mask=live, cache_modifier=SYS))))
                    for g_ in got:
                        out(*g_)
                    buffer_ops.buffer_store(ep_, cr, blk, mask=tx == 0)
                if const_expr(stamps):
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                stamp(5)

            # SiTU of row fragment kz + 4 wave: gate and up slabs summed in slice order, fp32 to the end
            for i_ in range_constexpr((MT + 15) // 16):
                SW = 4 if MT <= 4 else 2 if MT <= 8 else 1  # waves a fragment
                sm, part, EN = kz + 4 * (wave // SW) + 16 * i_, wave % SW, 4 // SW
                if (sm < MT) & (tile < ST):
                    sgu = []
                    for p in range_constexpr(2):
                        v = None
                        for k in range_constexpr(KS):
                            q = Vec(buffer_ops.buffer_load(psr, s_off(k, sm, p) * 4, vec_width=4, dtype=fx.Int32, cache_modifier=SLAB)).bitcast(fx.Float32)
                            v = q if v is None else v + q
                        if const_expr(ROUND_GU):
                            v = Vec.from_elements([_f32(fx.Int32(z) << 16) for z in _unpack(v.to(fx.BFloat16).bitcast(fx.Int32))], fx.Float32)
                        sgu.append(v)
                    h = []
                    def el(v, e):  # element e of this wave's share
                        x_ = fx.Float32(v[e])
                        for q_ in range_constexpr(1, SW):
                            x_ = (part == q_).select(fx.Float32(v[q_ * EN + e]), x_)
                        return x_
                    for e in range_constexpr(EN):
                        gg, uu = el(sgu[0], e), el(sgu[1], e)
                        a = fx.Float32(2.0) * tanh_libm(gg * fx.Float32(0.25))
                        a = a * (fx.Float32(1.0) + tanh_libm(gg * fx.Float32(0.5)))
                        h.append(a * (fx.Float32(25.0) * tanh_libm(uu * fx.Float32(1.0 / 25.0))))
                    hw = Vec.from_elements(h if EN > 1 else h * 2, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
                    if const_expr(EN < 4):
                        hw = fx.Int32(hw[0])
                    if const_expr(EN == 1):
                        hw = hw.to(fx.Int16)
                    def hoff(dw):  # offset of this wave's share in units of the stored type
                        return dw if EN == 4 else dw + part if EN == 2 else dw * 2 + part
                    if const_expr(sd):  # tile layout of the product below: [row tile][32 columns][8 columns][row] x 16 B
                        sor = buffer_ops.create_buffer_resource_from_addr(arg_so, num_records_bytes=MT * 16 * (SI * 2))
                        buffer_ops.buffer_store(hw, sor, hoff((((sm * 24 + tile // 2) * 4 + (tile % 2) * 2 + g // 2) * 16 + l16) * 4 + (g % 2) * 2), mask=(sm * 16 + l16) < i32_m, cache_modifier=SC1)
                    else:
                        sor = buffer_ops.create_buffer_resource_from_addr(arg_so, num_records_bytes=i32_m * (SI * 2))
                        buffer_ops.buffer_store(hw, sor, hoff((sm * 16 + l16) * (SI // 2) + tile * 8 + g * 2), mask=(sm * 16 + l16) < i32_m)
            if const_expr(sd):
                if (kz < MT) & (tile < ST):  # one count per group that wrote shared outputs, after its stores have landed
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()
                    if wave == 0:  # the last writer tells the readers, on 28 lines
                        if _atomic_add(arg_fl + fx.Int64(240 * 4), 1) + 1 == tag * (ST * min(KS, MT)):
                            gor = buffer_ops.create_buffer_resource_from_addr(arg_c, num_records_bytes=TILES * CNT_STRIDE)
                            buffer_ops.buffer_store(tag, gor, lane * (CNT_STRIDE // 4) + 2 + MT, mask=lane < 28, cache_modifier=SC1)
            fx.gpu.barrier()
            if bid >= GRID - NBL:
                exchange(GRID - 1 - bid)
            if const_expr(WIDE):
                # a group routes TPG tokens, one a wave; the waves then share the masks of the expert sort in LDS
                ntg = (i32_m + (TPG - 1)) // TPG
                if bid < ntg:
                    tok = bid + wave * ntg
                    mine_ = (wave < TPG) & (tok < i32_m)
                    ep_res = buffer_ops.create_buffer_resource_from_addr(arg_aux, num_records_bytes=WIDE_WORKSPACE * 4)
                    ep = fx.Int32(buffer_ops.buffer_load(ep_res, WIDE_IDS + bid, vec_width=1, dtype=fx.Int32, cache_modifier=SC1 | 1)) + 1
                    par = fx.Int32(ep & 1)
                    out_bytes = fx.Int64(i32_m) * fx.Int64(i32_os) * 4
                    owr = buffer_ops.create_buffer_resource_from_addr(arg_ow, num_records_bytes=out_bytes)
                    oir = buffer_ops.create_buffer_resource_from_addr(arg_oid, num_records_bytes=out_bytes)
                    br = buffer_ops.create_buffer_resource_from_addr(arg_bias, num_records_bytes=RN * 4)
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.gpu.barrier()  # every wave has read the epoch and is done with the LDS of the products
                    out_id = fx.Int32(0)
                    out_w = fx.Float32(0.0)
                    if mine_:
                        sums = [Vec.filled(4, 0.0, fx.Float32) for _ in range_constexpr(NQ)]
                        stale = fx.Int32(1)
                        while stale != 0:
                            qdiff = fx.Int32(0)
                            now = []
                            for qv in range_constexpr(NQ):
                                ok_ = (lane < 32) if qv == NQ - 1 else (lane < 64)
                                qacc = None
                                for s_ in range_constexpr(KS):
                                    qp = Vec(buffer_ops.buffer_load(rpr, (s_ * MR_ALLOC + tok) * RN + 256 * qv + 4 * lane, vec_width=4, dtype=fx.Int32, mask=ok_, cache_modifier=SC1 | 1))
                                    for ee in range_constexpr(4):
                                        qdiff = qdiff | ok_.select((fx.Int32(qp[ee]) ^ tag) & 1, fx.Int32(0))
                                    qw = Vec.from_elements([fx.Int32(qp[ee]) & fx.Int32(-2) for ee in range_constexpr(4)], fx.Int32).bitcast(fx.Float32)
                                    qacc = qw if qacc is None else qacc + qw
                                now.append(qacc)
                            sums = now
                            stale = _popcount(_ballot(qdiff != 0))
                            fx.rocdl.s_sleep(POLL_SLEEP)
                        st = topk_new(lane)
                        for qv in range_constexpr(NQ):
                            for sg, ky in topk_q_keys(sums[qv], br, lane, qv):
                                st.sig.append(sg)
                                st.key.append(ky)
                        topk_pivot(st, smem, wave, lane)
                        if st.nc <= MAXC:
                            topk_fast_write(st, smem, wave, lane)
                            topk_rank_start(st, smem, wave, lane)
                            rank = fx.Int32(0)
                            e = fx.Int32(0)
                            while e < st.nc:
                                rank = topk_rank_step(rank, e, st, smem, wave)
                                e = e + RANK_UNROLL
                            out_id, out_w = topk_finish(rank, lane < st.nc, st.mysig, st.myid, lane, smem, wave, owr, oir, tok,
                                                        i32_os, i32_scale)
                        else:
                            ss = topk_slow_select(st)
                            if ss.total_ties != ss.need:
                                topk_tie_masks(ss, smem, wave, lane)
                            rank, mysig, myid = topk_slow_out(ss, smem, wave, lane)
                            out_id, out_w = topk_finish(rank, lane < TOPK, mysig, myid, lane, smem, wave, owr, oir, tok, i32_os, i32_scale)
                    ids_res = buffer_ops.create_buffer_resource_from_addr(arg_aux, num_records_bytes=WIDE_IDS * 4)
                    buffer_ops.buffer_store(out_id | (par << 31), ids_res, tok * TOPK + lane, mask=mine_ & (lane < TOPK), cache_modifier=SC1)
                    buffer_ops.buffer_store(ep, ep_res, WIDE_IDS + bid, mask=tx == 0, cache_modifier=SC1)
                    zeros = Vec.from_elements([fx.Int32(0)] * 4, fx.Int32)
                    for i in range_constexpr(-(-MASK_B // 4096)):
                        at_ = (i * 4 + wave) * 1024
                        llvm.store(_raw(zeros), _lds_ptr(lds_base + at_ + lane * 16), alignment=16)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    nwords = i32_m * TOPK
                    WVECS = WIDE_IDS // 1024  # id vectors a lane: the waves share the list
                    idw = [Vec.filled(4, 0, fx.Int32) for _ in range_constexpr(WVECS)]
                    stale = fx.Int32(1)
                    while stale != 0:
                        bad = fx.Int32(0)
                        loaded = []
                        for it in range_constexpr(WVECS):
                            wi = ((it * 4 + wave) * 64 + lane) * 4
                            inside = wi < nwords
                            v = Vec(buffer_ops.buffer_load(ids_res, wi, vec_width=4, dtype=fx.Int32, mask=inside, cache_modifier=SC1 | 1))
                            for ee in range_constexpr(4):
                                bad = bad | inside.select(((fx.Int32(v[ee]) >> 31) & 1) ^ par, fx.Int32(0))
                            loaded.append(v)
                        idw = loaded
                        stale = _popcount(_ballot(bad != 0))
                        fx.rocdl.s_sleep(POLL_SLEEP)
                    for it in range_constexpr(WVECS):
                        if (it * 4 + wave) * 256 < nwords:
                            for ee in range_constexpr(4):
                                wi = ((it * 4 + wave) * 64 + lane) * 4 + ee
                                inside = wi < nwords
                                t_ = wi >> 4
                                ex = fx.Int32(idw[it][ee]) & 1023
                                lds_or(inside.select(lds_base + (ex * MWORDS + (t_ >> 5)) * 4, lds_base + MASK_B + 4096 + (wave * 64 + lane) * 4),
                                       inside.select(fx.Int32(1) << (t_ & 31), fx.Int32(0)))
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    cap_bytes = fx.Int64(i32_cap) * 4
                    if wave == 0:
                        ac = aux_counts(lds_base, lane, MWORDS)
                        aux_publish_cum(ac, lds_base, fx.Int32(0), lane, MWORDS)
                        if bid == 0:
                            sei_r = buffer_ops.create_buffer_resource_from_addr(arg_sei, num_records_bytes=cap_bytes)
                            nv_r = buffer_ops.create_buffer_resource_from_addr(arg_nv, num_records_bytes=8)
                            buffer_ops.buffer_store(ac.total, nv_r, 0, mask=lane == 0, cache_modifier=SC1)
                            buffer_ops.buffer_store(i32_m, nv_r, 1, mask=lane == 0, cache_modifier=SC1)
                            maxb = aux_max_blocks(ac)
                            blk = fx.Int32(0)
                            while blk < maxb:
                                aux_expert_blocks(ac, blk, lane, sei_r)
                                blk = blk + 1
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if mine_:  # the pair's row: the expert's first row + the lower tokens in its mask
                        first = fx.Int32(llvm.load(T.i32, _lds_ptr(lds_base + MASK_B + out_id * 4), alignment=4))
                        ws_ = [Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + out_id * (MWORDS * 4) + 16 * i), alignment=16)) for i in range_constexpr(MWORDS // 4)]
                        tw, low = tok >> 5, (fx.Int32(1) << (tok & 31)) - fx.Int32(1)
                        row_ = first
                        for i in range_constexpr(MWORDS):
                            word = fx.Int32(ws_[i // 4][i % 4])
                            row_ = row_ + fx.Int32(fx.math.ctpop((tw > i).select(word, (tw == i).select(word & low, fx.Int32(0)))))
                        sti_r = buffer_ops.create_buffer_resource_from_addr(arg_sti, num_records_bytes=cap_bytes)
                        sw_r = buffer_ops.create_buffer_resource_from_addr(arg_sw, num_records_bytes=cap_bytes)
                        mi_r = buffer_ops.create_buffer_resource_from_addr(arg_mi, num_records_bytes=cap_bytes)
                        rs_r = buffer_ops.create_buffer_resource_from_addr(arg_rs, num_records_bytes=fx.Int64(i32_m) * 64)
                        keep = lane < TOPK
                        buffer_ops.buffer_store(tok | (lane << 24), sti_r, row_, mask=keep, cache_modifier=SC1)
                        buffer_ops.buffer_store(out_w, sw_r, row_, mask=keep, cache_modifier=SC1)
                        buffer_ops.buffer_store(tok, mi_r, row_, mask=keep, cache_modifier=SC1)
                        buffer_ops.buffer_store(row_, rs_r, tok * TOPK + lane, mask=keep, cache_modifier=SC1)
            if const_expr(not WIDE):
                # up to 32 rows: K slices 2 and 3 have no activation to compute, their groups are free first
                FREE = MT <= 2 and XCDL
                tok = (bid % 16 + 16 * (bid // 32)) if FREE else bid
                if ((bid < 64) & (kz >= 2) & (tok < i32_m)) if FREE else (bid < i32_m):
                    if const_expr(AUX):  # this call's id parity (the sort workspace's own epoch: it serves one M)
                        ep_res = buffer_ops.create_buffer_resource_from_addr(arg_aux, num_records_bytes=(IDS_WORDS + 256) * 4)
                        ep = fx.Int32(buffer_ops.buffer_load(ep_res, EPOCH_BASE + tok, vec_width=1, dtype=fx.Int32,
                                                             cache_modifier=SC1 | 1)) + 1
                    out_bytes = fx.Int64(i32_m) * fx.Int64(i32_os) * 4
                    owr = buffer_ops.create_buffer_resource_from_addr(arg_ow, num_records_bytes=out_bytes)
                    oir = buffer_ops.create_buffer_resource_from_addr(arg_oid, num_records_bytes=out_bytes)
                    br = buffer_ops.create_buffer_resource_from_addr(arg_bias, num_records_bytes=RN * 4)
                    # wave ``wave`` takes the experts 256 wave + 4 lane + j (its 14 slab loads: one wave's load path moves
                    # about 25 GB/s, so the four waves share the token's 50 KB) and loads again until all its words carry
                    # this call's parity
                    qv = wave
                    qvalid = (qv != NQ - 1) | (lane < 32)
                    qsum = Vec.filled(4, 0.0, fx.Float32)
                    qbias = Vec(buffer_ops.buffer_load(br, 256 * qv + 4 * lane, vec_width=4, dtype=fx.Float32, mask=qvalid))
                    stale = fx.Int32(1)
                    iters = fx.Int32(0)
                    while stale != 0:
                        qparts = [Vec(buffer_ops.buffer_load(rpr, (s * MR_ALLOC + tok) * RN + 256 * qv + 4 * lane,
                                                             vec_width=4, dtype=fx.Int32, mask=qvalid,
                                                             cache_modifier=SC1 | 1)) for s in range_constexpr(KS)]
                        qdiff = fx.Int32(0)
                        qacc = None
                        for s in range_constexpr(KS):
                            for ee in range_constexpr(4):
                                qdiff = qdiff | (fx.Int32(qparts[s][ee]) ^ tag)
                            qw = Vec.from_elements([fx.Int32(qparts[s][ee]) & fx.Int32(-2) for ee in range_constexpr(4)],
                                                   fx.Int32).bitcast(fx.Float32)
                            qacc = qw if qacc is None else qacc + qw
                        qsum = qacc
                        stale = _popcount(_ballot(qvalid.select(qdiff & 1, fx.Int32(0)) != 0))
                        iters = iters + 1
                        fx.rocdl.s_sleep(POLL_SLEEP)
                    mine = topk_q_keys(qsum, br, lane, qv, qbias)
                    xaddr = xch_base + (wave * 64 + lane) * 32
                    llvm.store(_raw(Vec.from_elements([sg.bitcast(fx.Int32) for sg, _k in mine], fx.Int32)), _lds_ptr(xaddr),
                               alignment=16)
                    llvm.store(_raw(Vec.from_elements([fx.Int32(key) for _s, key in mine], fx.Int32)), _lds_ptr(xaddr + 16),
                               alignment=16)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                    fx.gpu.barrier()
                    if wave == 0:
                        if const_expr(SKEL & 2):
                            sgv = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(xch_base + lane * 32), alignment=16))
                            buffer_ops.buffer_store(fx.Int32(sgv[0]), owr, tok * i32_os + lane, mask=lane < TOPK)
                        else:
                            st = topk_new(lane)
                            for q in range_constexpr(NQ):
                                sgv = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(xch_base + (q * 64 + lane) * 32), alignment=16))
                                kyv = Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(xch_base + (q * 64 + lane) * 32 + 16), alignment=16))
                                for j in range_constexpr(4):
                                    st.sig.append(fx.Int32(sgv[j]).bitcast(fx.Float32))
                                    st.key.append(fx.Uint32(kyv[j]))
                            topk_pivot(st, smem, wave, lane)
                            out_id = fx.Int32(0)
                            out_w = fx.Float32(0.0)
                            if st.nc <= MAXC:
                                topk_fast_write(st, smem, wave, lane)
                                topk_rank_start(st, smem, wave, lane)
                                rank = fx.Int32(0)
                                e = fx.Int32(0)
                                while e < st.nc:
                                    rank = topk_rank_step(rank, e, st, smem, wave)
                                    e = e + RANK_UNROLL
                                out_id, out_w = topk_finish(rank, lane < st.nc, st.mysig, st.myid, lane, smem, wave, owr, oir, tok,
                                                            i32_os, i32_scale)
                            else:
                                ss = topk_slow_select(st)
                                if ss.total_ties != ss.need:
                                    topk_tie_masks(ss, smem, wave, lane)
                                rank, mysig, myid = topk_slow_out(ss, smem, wave, lane)
                                out_id, out_w = topk_finish(rank, lane < TOPK, mysig, myid, lane, smem, wave, owr, oir, tok, i32_os, i32_scale)
                            if const_expr(AUX):
                                # publish the token's 16 expert ids (tagged with the call's parity), load every token's ids until
                                # all carry the parity, OR their bits into the expert masks (LDS) and write the token's 16 rows
                                ids_res = buffer_ops.create_buffer_resource_from_addr(arg_aux, num_records_bytes=IDS_WORDS * 4)
                                par = fx.Int32(ep & 1)
                                buffer_ops.buffer_store(ep, ep_res, EPOCH_BASE + tok, mask=lane == 0, cache_modifier=SC1)
                                buffer_ops.buffer_store(out_id | (par << 31), ids_res, tok * TOPK + lane, mask=lane < TOPK,
                                                        cache_modifier=SC1)
                                stamp(5)
                                aux_zero_masks(lds_base, lane, MWORDS)
                                nwords = i32_m * TOPK
                                idw = [Vec.filled(4, 0, fx.Int32) for _ in range_constexpr(IDS_VECS)]
                                stale = fx.Int32(1)
                                while stale != 0:
                                    bad = fx.Int32(0)
                                    loaded = []
                                    for it in range_constexpr(IDS_VECS):
                                        wi = (it * 64 + lane) * 4
                                        inside = wi < nwords
                                        v = Vec(buffer_ops.buffer_load(ids_res, wi, vec_width=4, dtype=fx.Int32, mask=inside,
                                                                       cache_modifier=SC1 | 1))
                                        for ee in range_constexpr(4):
                                            bad = bad | inside.select(((fx.Int32(v[ee]) >> 31) & 1) ^ par, fx.Int32(0))
                                        loaded.append(v)
                                    idw = loaded
                                    stale = _popcount(_ballot(bad != 0))
                                    fx.rocdl.s_sleep(POLL_SLEEP)
                                stamp(6)
                                for it in range_constexpr(IDS_VECS):
                                    if it * 256 < nwords:  # a vector row with ids (uniform): the others have none to OR
                                        for ee in range_constexpr(4):
                                            wi = (it * 64 + lane) * 4 + ee
                                            inside = wi < nwords
                                            t_ = wi >> 4
                                            ex = fx.Int32(idw[it][ee]) & 1023
                                            # lanes past the last id OR zero into a slot of their own (one address for all of
                                            # them would serialise the atomic)
                                            lds_or(inside.select(lds_base + (ex * MWORDS + (t_ >> 5)) * 4,
                                                                 lds_base + MASK_B + 4096 + lane * 4),
                                                   inside.select(fx.Int32(1) << (t_ & 31), fx.Int32(0)))
                                fx.rocdl.s_waitcnt(lgkmcnt=0)
                                fx.rocdl.sched_barrier(0)
                                ac = aux_counts(lds_base, lane, MWORDS)
                                aux_publish_cum(ac, lds_base, wave, lane, MWORDS)
                                row = aux_pair_row(lds_base, wave, out_id, tok, MWORDS)
                                cap_bytes = fx.Int64(i32_cap) * 4
                                sti_r = buffer_ops.create_buffer_resource_from_addr(arg_sti, num_records_bytes=cap_bytes)
                                sw_r = buffer_ops.create_buffer_resource_from_addr(arg_sw, num_records_bytes=cap_bytes)
                                mi_r = buffer_ops.create_buffer_resource_from_addr(arg_mi, num_records_bytes=cap_bytes)
                                rs_r = buffer_ops.create_buffer_resource_from_addr(arg_rs, num_records_bytes=fx.Int64(i32_m) * 64)
                                keep = lane < TOPK
                                buffer_ops.buffer_store(tok | (lane << 24), sti_r, row, mask=keep, cache_modifier=SC1)
                                buffer_ops.buffer_store(out_w, sw_r, row, mask=keep, cache_modifier=SC1)
                                buffer_ops.buffer_store(tok, mi_r, row, mask=keep, cache_modifier=SC1)
                                buffer_ops.buffer_store(row, rs_r, tok * TOPK + lane, mask=keep, cache_modifier=SC1)
                                if tok == 0:
                                    sei_r = buffer_ops.create_buffer_resource_from_addr(arg_sei, num_records_bytes=cap_bytes)
                                    nv_r = buffer_ops.create_buffer_resource_from_addr(arg_nv, num_records_bytes=8)
                                    buffer_ops.buffer_store(ac.total, nv_r, 0, mask=lane == 0, cache_modifier=SC1)
                                    buffer_ops.buffer_store(i32_m, nv_r, 1, mask=lane == 0, cache_modifier=SC1)
                                    maxb = aux_max_blocks(ac)
                                    blk = fx.Int32(0)
                                    while blk < maxb:
                                        aux_expert_blocks(ac, blk, lane, sei_r)
                                        blk = blk + 1

        def shared_role():
            if const_expr(sd):
                # shared experts' down projection: 64 columns a group from the last group down (groups 0..rows-1 carry the
                # tokens' top-16). The weights load while the counter fills; all counted groups are resident.
                # At most 224 - NBL - N3 rows (the host checks it): tokens, this product and the exchange each have groups of
                # their own. Above that a launch of its own is faster than groups with two jobs (3 to 5 us at 108 to 128 rows).
                sp = GRID - NBL - 1 - bid
                if (sp >= 0) & (sp < N3):
                    c0 = sp * 64 + wave * 16
                    dw = buffer_ops.create_buffer_resource_from_addr(arg_wd, num_records_bytes=NSH * KSH * 2)
                    dx = buffer_ops.create_buffer_resource_from_addr(arg_so, num_records_bytes=MT * 16 * (KSH * 2))
                    do = buffer_ops.create_buffer_resource_from_addr(arg_sh, num_records_bytes=i32_m * (NSH * 2))
                    wo = ((c0 + l16) * KSH + g * 8) // 2
                    xo = lane * 4
                    HS = 12 if MT <= 8 else 8 if MT <= 12 or 8 * MT * 1024 <= LDS else 4  # K steps staged in the group's LDS at a time; every wave loads a quarter of them
                    NL = (HS * MT + 3) // 4
                    assert HS * MT * 1024 <= LDS
    
                    def lw(h):
                        return [buffer_ops.buffer_load(dw, wo, vec_width=4, dtype=fx.Int32, soffset_bytes=(h * HS + k) * 64, cache_modifier=2) for k in range_constexpr(HS)]
    
                    def lxs(h):
                        out = []
                        for i in range_constexpr(NL):
                            jj = fx.Int32(i * 4) + wave
                            jj = (jj < HS * MT).select(jj, fx.Int32(HS * MT - 1))
                            so = fx.Int32(fx.rocdl.readfirstlane(T.i32, ((jj % MT) * SSH + h * HS + jj // MT) * 1024))
                            out.append(Vec(buffer_ops.buffer_load(dx, xo, vec_width=4, dtype=fx.Int32, soffset_bytes=so)))
                        return out
    
                    def stage(v):
                        for i in range_constexpr(NL):
                            jj = fx.Int32(i * 4) + wave
                            jj = (jj < HS * MT).select(jj, fx.Int32(HS * MT - 1))
                            llvm.store(_raw(v[i]), _lds_ptr(lds_base + jj * 1024 + lane * 16), alignment=16)
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        fx.gpu.barrier()
    
                    wv = lw(0)
                    gor = buffer_ops.create_buffer_resource_from_addr(arg_c, num_records_bytes=TILES * CNT_STRIDE)
                    stale = (wave == 0).select(fx.Int32(1), fx.Int32(0))
                    while stale != 0:
                        seen = fx.Int32(buffer_ops.buffer_load(gor, (sp // 4) * (CNT_STRIDE // 4) + 2 + MT, vec_width=1, dtype=fx.Int32, mask=lane == 0, cache_modifier=SC1 | 1))
                        stale = _popcount(_ballot((lane == 0) & (seen != tag)))
                        fx.rocdl.s_sleep(POLL_SLEEP)
                    fx.gpu.barrier()
                    xv = lxs(0)
                    da = [None] * MT
                    for h in range_constexpr(SSH // HS):
                        xn, wn = None, None
                        if const_expr(h + 1 < SSH // HS):
                            xn = lxs(h + 1)
                        stage(xv)
                        if const_expr(h + 1 < SSH // HS):
                            wn = lw(h + 1)
                        # fragments read ahead of their products: two K steps, or half a step above 12 row tiles (registers)
                        CH = MT if not WIDE else (MT + 1) // 2
                        parts_ = [(k, t0) for k in range(HS) for t0 in range(0, MT, CH)]

                        def rf(at):
                            k, t0 = at
                            return [Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + (k * MT + t) * 1024 + lane * 16), alignment=16)) for t in range_constexpr(t0, min(MT, t0 + CH))]

                        AH = 1 if WIDE else 2
                        fq = [rf(at) for at in parts_[:AH]]
                        for i, (k, t0) in enumerate(parts_):
                            if const_expr(i + AH < len(parts_)):
                                fq.append(rf(parts_[i + AH]))
                            fr = fq.pop(0)
                            for t in range_constexpr(len(fr)):
                                da[t0 + t] = mfma_agpr(wv[k], fr[t], da[t0 + t])
                        fx.rocdl.s_waitcnt(lgkmcnt=0)
                        fx.gpu.barrier()  # every wave has read this stage
                        xv, wv = xn, wn
                    dv = [Vec(v) for v in (hold(da) if MT > 1 else hold(da * 2)[:1])]
                    for t in range_constexpr(MT):
                        buffer_ops.buffer_store(Vec.from_elements([pk_bf16(dv[t][0], dv[t][1]), pk_bf16(dv[t][2], dv[t][3])], fx.Int32), do,
                                                ((t * 16 + l16) * NSH + c0 + g * 4) // 2, mask=(t * 16 + l16) < i32_m)

        def shared_own(U, unit0, live, tail):
            # U units of 16 columns a wave, the whole K in one stage; the weights are on their way while the count is awaited
            dw = buffer_ops.create_buffer_resource_from_addr(arg_wd, num_records_bytes=live.select(fx.Int32(NSH * KSH * 2), fx.Int32(0)))
            dx = buffer_ops.create_buffer_resource_from_addr(arg_so, num_records_bytes=MT * 16 * (KSH * 2))
            do = buffer_ops.create_buffer_resource_from_addr(arg_sh, num_records_bytes=i32_m * (NSH * 2))
            wv = [[buffer_ops.buffer_load(dw, (((unit0 + u) * 16 + l16) * KSH + g * 8) // 2, vec_width=4, dtype=fx.Int32, soffset_bytes=k * 64, cache_modifier=2) for k in range_constexpr(SSH)] for u in range_constexpr(U)]
            gor = buffer_ops.create_buffer_resource_from_addr(arg_c, num_records_bytes=TILES * CNT_STRIDE)
            stale = (wave == 3).select(fx.Int32(1), fx.Int32(0))
            while stale != 0:
                seen = fx.Int32(buffer_ops.buffer_load(gor, (bid % 28) * (CNT_STRIDE // 4) + 2 + MT, vec_width=1, dtype=fx.Int32, mask=lane == 0, cache_modifier=SC1 | 1))
                stale = _popcount(_ballot((lane == 0) & (seen != tag)))
                fx.rocdl.s_sleep(POLL_SLEEP)
            fx.gpu.barrier()
            NL = SSH * MT // 4
            xv = []
            for i in range_constexpr(NL):
                jj = i * 4 + wave  # [K step][row tile]
                so = fx.Int32(fx.rocdl.readfirstlane(T.i32, ((jj % MT) * SSH + jj // MT) * 1024))
                xv.append(Vec(buffer_ops.buffer_load(dx, lane * 4, vec_width=4, dtype=fx.Int32, soffset_bytes=so)))
            for i in range_constexpr(NL):
                llvm.store(_raw(xv[i]), _lds_ptr(lds_base + (i * 4 + wave) * 1024 + lane * 16), alignment=16)
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            rf = lambda k: [Vec(llvm.load(T.vec(4, T.i32), _lds_ptr(lds_base + (k * MT + t) * 1024 + lane * 16), alignment=16)) for t in range_constexpr(MT)]
            da = [None] * (U * MT)
            fq = [rf(0), rf(1)]
            for k in range_constexpr(SSH):
                if const_expr(k + 2 < SSH):
                    fq.append(rf(k + 2))
                fr = fq.pop(0)
                for u in range_constexpr(U):
                    for t in range_constexpr(MT):
                        da[u * MT + t] = mfma_agpr(wv[u][k], fr[t], da[u * MT + t])
            dv = [Vec(v) for v in (hold(da) if len(da) > 1 else hold(da * 2)[:1])]
            for u in range_constexpr(U):
                for t in range_constexpr(MT):
                    v = dv[u * MT + t]
                    buffer_ops.buffer_store(Vec.from_elements([pk_bf16(v[0], v[1]), pk_bf16(v[2], v[3])], fx.Int32), do,
                                            ((t * 16 + l16) * NSH + (unit0 + u) * 16 + g * 4) // 2, mask=live & ((t * 16 + l16) < i32_m))


        if const_expr(OWN):
            if bid < GRID:
                tile_role()
                NTG = 64  # K slices 2 and 3, ids from 64 on: no activation, no token, no exchange
                tg = ((bid // 32) - 2) * 16 + bid % 16
                if (kz >= 2) & (tg >= 0) & (tg < NTG):
                    shared_own(1, 128 * 2 + tg * 3 + wave, wave < 3, 0)
            if bid >= GRID:
                shared_own(2, ((bid - GRID) * 4 + wave) * 2, wave < 4, 0)
                fx.gpu.barrier()
                buffer_ops.buffer_store(tag, flags, tagw, mask=tx == 0, cache_modifier=SC1)
        else:
            tile_role()
            shared_role()
        if const_expr(stamps):
            fx.rocdl.s_waitcnt(vmcnt=0)
            fx.gpu.barrier()
            stamp(7)

    @flyc.jit
    def launch(arg_x: fx.Int64, arg_w: fx.Int64, arg_q: fx.Int64, arg_s: fx.Int64, arg_o: fx.Int64,
               arg_p: fx.Int64, arg_c: fx.Int64, arg_wr: fx.Int64, arg_pr: fx.Int64, arg_fl: fx.Int64, arg_bias: fx.Int64, arg_ow: fx.Int64, arg_oid: fx.Int64, arg_aux: fx.Int64, arg_sti: fx.Int64, arg_sw: fx.Int64, arg_sei: fx.Int64, arg_nv: fx.Int64, arg_mi: fx.Int64, arg_rs: fx.Int64, arg_ws: fx.Int64, arg_ps: fx.Int64, arg_so: fx.Int64, arg_wd: fx.Int64, arg_sh: fx.Int64, arg_ctr: fx.Int64, p0: fx.Int64, p1: fx.Int64, p2: fx.Int64, p3: fx.Int64, p4: fx.Int64, p5: fx.Int64, p6: fx.Int64, p7: fx.Int64, i32_rank: fx.Int32,
               i32_m: fx.Int32, i32_os: fx.Int32, i32_scale: fx.Int32, i32_cap: fx.Int32, stream: fx.Stream):
        kernel(arg_x, arg_w, arg_q, arg_s, arg_o, arg_p, arg_c, arg_wr, arg_pr, arg_fl, arg_bias, arg_ow, arg_oid, arg_aux, arg_sti, arg_sw, arg_sei, arg_nv, arg_mi, arg_rs, arg_ws, arg_ps, arg_so, arg_wd, arg_sh, arg_ctr, p0, p1, p2, p3, p4, p5, p6, p7, i32_rank, i32_m, i32_os, i32_scale, i32_cap).launch(
            grid=(GRID + OWN, 1, 1), block=(64 * NWV, 1, 1), stream=stream)

    return launch


