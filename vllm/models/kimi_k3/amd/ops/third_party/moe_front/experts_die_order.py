# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The routed experts in one launch (`fused.py` of amd-kernels) with the workgroups in
another order.

An expert with more than 16 rows has two or more row blocks behind each other and each
block reads all of its weights. Workgroups go to the 8 compute dies in turn (id modulo
8), so in the plain order the next block reads the same weight tile on another die, from
memory again: 6% of the bytes at 216 rows. Here weight tile t of all blocks of a run of
64 lies on one die and the second read hits its L2. Same tiles, same arithmetic, same
bits; all groups of stage 1 still come before those of stage 2 (no deadlock)."""
import functools
import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.warm_up import launcher
from amd_kernels.moe.mxfp4_h3584_i3072_e896_top16.common import H, I, TOPK
from amd_kernels.moe.mxfp4_h3584_i3072_e896_top16.gemm1 import compile_gemm1_tile
from amd_kernels.moe.mxfp4_h3584_i3072_e896_top16.gemm2 import NB1, compile_gemm2_tile
RUN = 64  # blocks a run


def order1(rb, blocks):
    """12 tiles a block: tiles 0..7 on dies 0..7; tiles 8..11 on dies 0..3 (blocks 0..31 of the run) or 4..7 (32..63)"""
    c, r = rb // (RUN * 12), rb % (RUN * 12)
    line, die = r // 8, r % 8
    j, q = line // 3, line % 3
    b = (q < 2).select(2 * j + q, (die < 4).select(j, j + RUN // 2))
    t = (q < 2).select(die, 8 + die % 4)
    return ((c + 1) * RUN <= blocks).select((c * RUN + b) * 12 + t, rb)


def order2(rb, blocks):
    """7 tiles a block: tiles 0..6 of blocks 0..55 on dies 0..6, all tiles of blocks 56..63 on die 7"""
    c, r = rb // (RUN * 7), rb % (RUN * 7)
    line, die = r // 8, r % 8
    b, t = (die < 7).select(line, 56 + line // 7), (die < 7).select(die, line % 7)
    return ((c + 1) * RUN <= blocks).select((c * RUN + b) * 7 + t, rb)


@functools.cache
@launcher
def compile_fused(*, kw=4, pf1=3, tn2=512, bm=16, scales2=0, name_suffix=""):
    assert (kw, tn2, bm) == (4, 512, 16)
    # scales2: weights whose block scales come in 2 bits: 1 = gate and up, 2 = down
    s1, s2 = ({"scales2": True} if scales2 & b else {} for b in (1, 2))
    t1, nb1 = compile_gemm1_tile(kw=kw, pf=pf1, bm=bm, signal_ready=True, **s1)
    t2, nb2 = compile_gemm2_tile(tn=tn2, bm=bm, wait_for=nb1, **s2)
    assert (nb1, nb2, NB1) == (12, 7, 12)
    name = f"moe_experts_die_order_a4w4_situv2_h{H}_i{I}_top{TOPK}_bm{bm}_kw{kw}_pf{pf1}_tn{tn2}{f'_s{scales2}' if scales2 else ''}{name_suffix}"

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, 4 * 4 * 64 * 16, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, S13: fx.Tensor, W2: fx.Tensor, S2: fx.Tensor,
               Q: fx.Tensor, QS: fx.Tensor, SL: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor,
               NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, ready: fx.Int64):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        blocks = rows // bm
        n1 = blocks * nb1
        if bid < n1:
            t1(base, order1(bid, blocks), A, AS, W13, S13, Q, QS, IDS, EIDS, NV, m, rows, ready)
        if bid >= n1:
            t2(order2(bid - n1, blocks), Q, QS, W2, S2, SL, IDS, WT, EIDS, NV, m, rows, ready)

    @flyc.jit
    def launch(A: fx.Tensor, AS: fx.Tensor, W13: fx.Tensor, S13: fx.Tensor, W2: fx.Tensor, S2: fx.Tensor,
               Q: fx.Tensor, QS: fx.Tensor, SL: fx.Tensor, IDS: fx.Tensor, WT: fx.Tensor, EIDS: fx.Tensor,
               NV: fx.Tensor, m: fx.Int32, rows: fx.Int32, ready: fx.Int64, stream: fx.Stream):
        kernel(A, AS, W13, S13, W2, S2, Q, QS, SL, IDS, WT, EIDS, NV, m, rows, ready).launch(
            grid=(rows // bm * (nb1 + nb2), 1, 1), block=(256, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch
