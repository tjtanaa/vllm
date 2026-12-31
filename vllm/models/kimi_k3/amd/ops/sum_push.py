# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The top-16 sum of the experts with its stores going into the owners' mailboxes.

AITER's moe_reduction (dense bf16, streaming loads) sums the 16 slots of one token a
workgroup, in fp32, slot 0 first, and stores BF16. Here workgroup g sums the token of
owner (rank + 1 + g) % 8 that lands in that owner's own row g // 8, so neighbours in
the queue write over different links. It stores the row into this rank's slot of the
owner's mailbox: the bytes that _push_sum_rs_fast would have copied there. Tokens from
T on (padding) count as 0, as in the push.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T

BLOCK, V, WORLD = 512, 8, 8
# store_policy 17 = sc0 sc1: write through to system scope, the bits of the stores of
# _push_sum_rs_fast (Triton .wt)


@functools.cache
def compile_sum_push(topk, N, load_policy=2, store_policy=17):
    assert N % V == 0 and N <= BLOCK * V

    @flyc.kernel(
        name=f"moe_sum_push_bf16_t{topk}_n{N}_l{load_policy}_s{store_policy}",
        known_block_size=[BLOCK, 1, 1],
    )
    def kernel(
        X: fx.Pointer,
        peers: fx.Pointer,
        rank: fx.Int32,
        rows: fx.Int32,
        Cr: fx.Int32,
        tokens: fx.Int32,
    ):
        g, tid = fx.Int32(gpu.block_id("x")), fx.Int32(gpu.thread_id("x"))
        ptr = lambda t, a, n: fx.inttoptr(
            fx.PointerType.get(t, address_space=fx.AddressSpace.Global, alignment=n), a
        )
        first = lambda v: fx.Int32(rocdl.readfirstlane(T.i32, v))
        o, q = (rank + fx.Int32(1) + g) & fx.Int32(WORLD - 1), g >> fx.Int32(3)
        # Two block-cyclic chunks: token = chunk * 8 Cr + owner * Cr + row in the chunk
        chunk = (q >= Cr).select(fx.Int32(1), fx.Int32(0))
        t = q + o * Cr + chunk * Cr * fx.Int32(WORLD - 1)
        live = t < tokens
        row = fx.Int64(live.select(t, fx.Int32(0)))
        ld, st = (
            fx.make_copy_atom(rocdl.BufferCopy128b(load_policy), fx.BFloat16),
            fx.make_copy_atom(rocdl.BufferCopy128b(store_policy), fx.BFloat16),
        )

        def view(addr, nbytes):
            v = fx.make_view(
                ptr(fx.BFloat16.ir_type, addr, 2), fx.make_layout((1, N), (N, 1))
            )
            return rocdl.make_buffer_tensor(v, num_records_bytes=fx.Int64(nbytes))

        pt = ptr(T.i32, fx.Int64(ptrtoint(peers)), 4)
        lo, hi = first(pt[o * fx.Int32(2)]), first(pt[o * fx.Int32(2) + fx.Int32(1)])
        base = (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))
        src = view(fx.Int64(ptrtoint(X)) + row * fx.Int64(topk * N * 2), topk * N * 2)
        dst = view(
            base + fx.Int64(rank * (rows >> fx.Int32(3)) + q) * fx.Int64(N * 2), N * 2
        )
        mn, tv = fx.make_layout_tv(
            fx.make_layout((1, BLOCK), (1, 1)), fx.make_layout((1, V), (1, 1))
        )
        a, b = (
            fx.make_tiled_copy(ld, tv, mn).get_slice(tid),
            fx.make_tiled_copy(st, tv, mn).get_slice(tid),
        )

        def one():
            s = a.partition_S(fx.slice(fx.zipped_divide(src, mn), (None, (0, 0))))
            d = b.partition_D(fx.slice(fx.zipped_divide(dst, mn), (None, (0, 0))))
            fr = [fx.make_fragment_like(s) for _ in range_constexpr(topk)]
            for k in range_constexpr(topk):
                fx.copy(ld, s, fr[k], soffset=fx.Int32(k * N))
            acc = fx.full(V, 0.0, fx.Float32)
            for k in range_constexpr(topk):
                acc = acc + fx.Vector(fx.memref_load_vec(fr[k])).to(fx.Float32)
            acc = live.select(acc, fx.full(V, 0.0, fx.Float32))
            out = fx.make_fragment_like(d)
            fx.memref_store_vec(acc.to(fx.BFloat16), out)
            fx.copy(st, out, d)

        if tid * fx.Int32(V) < fx.Int32(N):
            one()

    @flyc.jit
    def launch(
        X: fx.Pointer,
        peers: fx.Pointer,
        rank: fx.Int32,
        rows: fx.Int32,
        Cr: fx.Int32,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(X, peers, rank, rows, Cr, tokens).launch(
            grid=(fx.Int64(rows), 1, 1), block=(BLOCK, 1, 1), stream=stream
        )

    return launch


def fits(world, rows, N):
    return world == WORLD and rows % (WORLD * 16) == 0 and N % V == 0 and N <= BLOCK * V


def sum_push(X, peers, rank, rows, chunks=2, store_policy=17, stream=None):
    """X [tokens, topk, N] BF16 slots; peers: int64 [8] mailbox addresses. Rank r's slot
    of owner o is rows [r R, (r + 1) R) of o's mailbox, R = rows / 8."""
    import torch
    from aiter.ops.flydsl.moe_kernels import _run_compiled, ptr_arg

    tokens, topk, N = X.shape
    assert (
        chunks == 2
        and rows % (WORLD * 2 * 8) == 0
        and tokens <= rows
        and X.is_contiguous()
        and X.dtype == torch.bfloat16
    )
    _run_compiled(
        compile_sum_push(topk, N, 2, store_policy),
        (
            ptr_arg(X),
            ptr_arg(peers),
            rank,
            rows,
            rows // 16,
            tokens,
            stream or torch.cuda.current_stream(),
        ),
    )
