# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert sort of a large prefill step in three launches (ROCm, FlyDSL).

Same outputs as AITER's sort, in the same order and bit for bit. AITER takes four
launches, and its last one loads the weights of a thread one by one, each behind
a branch. That is a chain of memory waits, so beside the all-gathers of the
sequence-parallel prefill it takes 5 times as long as alone (81 against 15 us a
layer at 7K tokens on 8 MI355X). Here every launch loads all it needs at once:

count: a workgroup takes 32 tokens, ORs a token bit into one LDS word per expert
    and writes a byte count per expert.
offset: a workgroup takes four experts and scans their counts over all blocks.
place: 32 tokens again. A pair's row is the expert's start + the block's offset +
    the number of earlier tokens of the block in the word. More workgroups write
    the padding rows and the valid counts. For AITER's MXFP4 second product
    (output_aux="opus") it also writes the token of each row and each pair's row.

`sort_scales` is AITER's sort of the activation scales without its slow path,
which starts between 7K and 9K tokens.
"""

import contextlib
import functools

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)

THREADS = 256
BLOCK_TOKENS = 32
# Below, AITER's sort is about as fast; above, the 16-bit fields and the tests end.
MIN_TOKENS, MAX_TOKENS = 1024, 16384


@functools.lru_cache(maxsize=32)
def _build(E: int, K: int, U: int, tier: int, device: int, aux: bool = False):
    """The three kernels and their launcher. tier: token blocks a thread of
    `offset` takes; device only keys the cache. aux: `place` also writes the token
    of every row and the row of every pair."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.moe_sorting_kernel import (
        _dpp_intra_wave_prefix_sum,
    )
    from flydsl._mlir.dialects import llvm
    from flydsl.expr import range_constexpr

    TH, BT = THREADS, BLOCK_TOKENS
    PAIRS, WORDS, SHIFT = BT * K // TH, E // 4, U.bit_length() - 1
    LOW = 0x00FF00FF

    def lds_or(ptr, value):
        llvm.AtomicRMWOp(
            llvm.AtomicBinOp._or,
            ptr.llvm_ptr,
            fx.Int32(value).ir_value(),
            llvm.AtomicOrdering.monotonic,
            syncscope="workgroup",
            alignment=4,
        )

    def wave_scan(x):
        return _dpp_intra_wave_prefix_sum(x, fx.thread_idx.x % 64, 64)

    @fx.struct
    class CountLds:
        mask: fx.Array[fx.Int32, 1024]

    @fx.struct
    class OffsetLds:
        part: fx.Array[fx.Int32, 8 * tier]

    @fx.struct
    class PlaceLds:
        mask: fx.Array[fx.Int32, 1024]
        off: fx.Array[fx.Int32, 1024]
        start: fx.Array[fx.Int32, 1024]
        tot: fx.Array[fx.Int32, 1024]
        part: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=f"k3sp_sort_count_e{E}_k{K}", known_block_size=[TH, 1, 1])
    def count(ids: fx.Tensor, cnt: fx.Tensor, T: fx.Int32):
        mask = fx.SharedAllocator().allocate(CountLds).peek().mask.ptr
        t, b = fx.thread_idx.x, fx.block_idx.x
        zero = fx.Int32(0)
        pairs = []
        for k in range_constexpr(PAIRS):
            p = t + k * TH
            tok = b * BT + p // K
            ok = tok < T
            pairs.append((p // K, ok, fx.Int32(ids[ok.select(tok * K + p % K, zero)])))
        for k in range_constexpr(4):
            mask[t + k * TH] = 0
        fx.gpu.barrier()
        for r, ok, e in pairs:
            if ok:
                lds_or(mask + e, fx.Int32(1) << r)
        fx.gpu.barrier()
        if t < WORDS:
            word = fx.Int32(0)
            for k in range_constexpr(4):
                n = fx.Int32(fx.ctpop(fx.Int32(mask[t * 4 + k])))
                word = word | (n << (8 * k))
            cnt[b * WORDS + t] = word

    @flyc.kernel(name=f"k3sp_sort_offset_e{E}_t{tier}", known_block_size=[TH, 1, 1])
    def offset(cnt: fx.Tensor, off: fx.Tensor, tot: fx.Tensor, NB: fx.Int32):
        part = fx.SharedAllocator().allocate(OffsetLds).peek().part.ptr
        t, x = fx.thread_idx.x, fx.block_idx.x
        lane, wave = t % 64, t // 64
        zero = fx.Int32(0)
        # Experts 4x and 4x + 2 in the 16-bit halves of a, the others in b.
        blocks = []
        for k in range_constexpr(tier):
            j = t + k * TH
            ok = j < NB
            c = ok.select(fx.Int32(cnt[ok.select(j * WORDS + x, zero)]), zero)
            blocks.append((j, ok, c & LOW, (c >> 8) & LOW))
        scans = []
        for k, (_j, _ok, a, b) in enumerate(blocks):
            ia, ib = wave_scan(a), wave_scan(b)
            if lane == 63:
                part[(k * 4 + wave) * 2] = ia
                part[(k * 4 + wave) * 2 + 1] = ib
            scans.append((ia, ib))
        fx.gpu.barrier()
        parts = []
        for q in range_constexpr(4 * tier):
            parts.append((fx.Int32(part[q * 2]), fx.Int32(part[q * 2 + 1])))
        for k, (j, ok, a, b) in enumerate(blocks):
            ba, bb = fx.Int32(0), fx.Int32(0)
            for q in range_constexpr(4 * tier):
                before = fx.Int32(q) < wave + k * 4
                ba = ba + before.select(parts[q][0], zero)
                bb = bb + before.select(parts[q][1], zero)
            if ok:
                off[(j * WORDS + x) * 2] = ba + scans[k][0] - a
                off[(j * WORDS + x) * 2 + 1] = bb + scans[k][1] - b
        if t == 0:
            sa, sb = fx.Int32(0), fx.Int32(0)
            for q in range_constexpr(4 * tier):
                sa = sa + parts[q][0]
                sb = sb + parts[q][1]
            tot[x * 2] = sa
            tot[x * 2 + 1] = sb

    @flyc.kernel(
        name=f"k3sp_sort_place_e{E}_k{K}_u{U}" + "_aux" * aux,
        known_block_size=[TH, 1, 1],
    )
    def place(
        ids: fx.Tensor,
        w: fx.Tensor,
        off: fx.Tensor,
        tot: fx.Tensor,
        out_ids: fx.Tensor,
        out_w: fx.Tensor,
        out_experts: fx.Tensor,
        num_valid: fx.Tensor,
        out_tokens: fx.Tensor,
        out_rows: fx.Tensor,
        T: fx.Int32,
        NB: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(PlaceLds).peek()
        mask, offs, part = lds.mask.ptr, lds.off.ptr, lds.part.ptr
        starts, tots = lds.start.ptr, lds.tot.ptr
        t, b = fx.thread_idx.x, fx.block_idx.x
        lane, wave = t % 64, t // 64
        zero = fx.Int32(0)
        rows = b < NB
        # Every load of the launch, before anything waits for one.
        pairs = []
        for k in range_constexpr(PAIRS):
            p = t + k * TH
            tok = b * BT + p // K
            ok = rows & (tok < T)
            q = ok.select(tok * K + p % K, zero)
            pairs.append((p, tok, ok, fx.Int32(ids[q]), fx.Float32(w[q])))
        inside = t < WORDS
        x = inside.select(t, zero)
        o = (inside & rows).select(b * WORDS + t, zero)
        ta, tb = fx.Int32(tot[x * 2]), fx.Int32(tot[x * 2 + 1])
        oa, ob = fx.Int32(off[o * 2]), fx.Int32(off[o * 2 + 1])

        ta, tb = inside.select(ta, zero), inside.select(tb, zero)
        c = [ta & 0xFFFF, tb & 0xFFFF, (ta >> 16) & 0xFFFF, (tb >> 16) & 0xFFFF]
        d = [oa & 0xFFFF, ob & 0xFFFF, (oa >> 16) & 0xFFFF, (ob >> 16) & 0xFFFF]
        n = [(v + (U - 1)) >> SHIFT for v in c]
        mine = n[0] + n[1] + n[2] + n[3]
        upto = wave_scan(mine)
        if lane == 63:
            part[wave] = upto
        for k in range_constexpr(4):
            mask[t * 4 + k] = 0
            offs[t * 4 + k] = d[k]
            tots[t * 4 + k] = c[k]
        fx.gpu.barrier()
        base, total = fx.Int32(0), fx.Int32(0)
        for q in range_constexpr(4):
            v = fx.Int32(part[q])
            total = total + v
            base = base + (fx.Int32(q) < wave).select(v, zero)
        s = base + upto - mine
        for k in range_constexpr(4):
            starts[t * 4 + k] = s
            s = s + n[k]
        for p, _tok, ok, e, _x in pairs:
            if ok:
                lds_or(mask + e, fx.Int32(1) << (p // K))
        fx.gpu.barrier()
        if rows:
            spots = []
            for p, _tok, ok, e, _x in pairs:
                e = ok.select(e, zero)
                earlier = fx.Int32(mask[e]) & ((fx.Int32(1) << (p // K)) - 1)
                spots.append(
                    (fx.Int32(starts[e]) << SHIFT)
                    + fx.Int32(offs[e])
                    + fx.Int32(fx.ctpop(earlier))
                )
            for (p, tok, ok, e, v), z in zip(pairs, spots):
                if ok:
                    out_ids[z] = ((p % K) << 24) | tok
                    out_w[z] = v
                    if aux:
                        out_tokens[z] = tok
                        out_rows[tok * K + p % K] = z
                    # A block's first row is always a pair.
                    if (z & (U - 1)) == 0:
                        out_experts[z >> SHIFT] = e
        else:
            e = (b - NB) * (TH // U) + t // U
            u = t % U
            live = e < E
            e = live.select(e, zero)
            cnt_e = fx.Int32(tots[e])
            r = cnt_e & (U - 1)
            z = ((fx.Int32(starts[e]) + (cnt_e >> SHIFT)) << SHIFT) + u
            if live & (r > 0) & (u >= r):
                out_ids[z] = (K << 24) | T
                out_w[z] = fx.Float32(0.0)
                if aux:
                    out_tokens[z] = T
            if (b == NB) & (t == 0):
                num_valid[0] = total << SHIFT
                num_valid[1] = T

    @flyc.jit
    def launch(
        ids: fx.Tensor,
        w: fx.Tensor,
        cnt: fx.Tensor,
        off: fx.Tensor,
        tot: fx.Tensor,
        out_ids: fx.Tensor,
        out_w: fx.Tensor,
        out_experts: fx.Tensor,
        num_valid: fx.Tensor,
        out_tokens: fx.Tensor,
        out_rows: fx.Tensor,
        T: fx.Int32,
        NB: fx.Int32,
        NP: fx.Int32,
        stream: fx.Stream,
    ):
        count(ids, cnt, T).launch(grid=(NB, 1, 1), block=(TH, 1, 1), stream=stream)
        offset(cnt, off, tot, NB).launch(
            grid=(WORDS, 1, 1), block=(TH, 1, 1), stream=stream
        )
        place(
            ids, w, off, tot, out_ids, out_w, out_experts, num_valid,
            out_tokens, out_rows, T, NB,
        ).launch(grid=(NP, 1, 1), block=(TH, 1, 1), stream=stream)  # fmt: skip

    return launch


def moe_sort(
    topk_ids, topk_weights, num_experts: int, block_size: int, aux: bool = False
):
    """(sorted ids, sorted weights, expert of each block, [valid rows, tokens]).
    aux adds AITER's two tables: the token of each row (T: padding) and the row of
    each (token, slot)."""
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    T, K = topk_ids.shape
    E, U, dev = num_experts, block_size, topk_ids.device
    ints = functools.partial(torch.empty, dtype=torch.int32, device=dev)
    blocks = cdiv(T * K + E * U - K, U)
    NB, WORDS = cdiv(T, BLOCK_TOKENS), E // 4
    ids, experts, valid = ints(blocks * U), ints(blocks), ints(2)
    weights = torch.empty(blocks * U, dtype=torch.float32, device=dev)
    tokens, places = (ints(blocks * U), ints(T * K)) if aux else (ids, ids)
    cnt, off, tot = ints(NB * WORDS), ints(NB * WORDS * 2), ints(WORDS * 2)
    _run_compiled(
        _build(E, K, U, cdiv(NB, THREADS), dev.index or 0, aux),
        topk_ids.reshape(-1),
        topk_weights.reshape(-1),
        cnt,
        off,
        tot,
        ids,
        weights,
        experts,
        valid,
        tokens,
        places,
        T,
        NB,
        NB + cdiv(E * U, THREADS),
        fx.Stream(torch.cuda.current_stream(dev)),
    )
    return (ids, weights, experts, valid) + ((tokens, places) if aux else ())


@triton.jit
def _sort_scales(
    ids_ptr, scale_ptr, out_ptr, valid_ptr, T, C: tl.constexpr, BC: tl.constexpr
):
    """One tile of 32 sorted rows: 8 columns in 256 bytes; a dword holds rows r and
    r + 16 of columns c and c + 4."""
    base = tl.program_id(0) * 32
    if base < tl.load(valid_ptr):
        c = tl.arange(0, BC)
        tok = tl.load(ids_ptr + base + tl.arange(0, 32)) & 0xFFFFFF
        x = tl.load(
            scale_ptr + tok[:, None] * C + c[None, :],
            mask=(tok < T)[:, None] & (c < C)[None, :],
            other=0,
        ).to(tl.int32)
        x = tl.permute(tl.reshape(x, [2, 16, BC // 8, 2, 4]), (2, 4, 1, 3, 0))
        x = tl.reshape(x, [BC // 8, 4, 16, 4])
        shift = tl.arange(0, 4) * 8
        x = tl.sum(x << shift[None, None, None, :], axis=3)
        o = tl.arange(0, BC * 8)
        tl.store(out_ptr + base * C // 4 + o, tl.reshape(x, [BC * 8]), mask=o < C * 8)


def sort_scales(scale, sorted_ids, num_valid_ids, token_num: int):
    """Activation scales [tokens, C] in the sorted, tiled order of the experts."""
    rows, C = sorted_ids.shape[0], scale.shape[1]
    out = torch.empty((rows, C), dtype=scale.dtype, device=scale.device)
    _sort_scales[(rows // 32,)](
        sorted_ids,
        scale.view(torch.uint8),
        out.view(torch.int32),
        num_valid_ids,
        token_num,
        C=C,
        BC=triton.next_power_of_2(C),
    )
    return out


def sort_supported(topk_ids, topk_weights, num_experts: int, block_size) -> bool:
    return (
        MIN_TOKENS <= topk_ids.shape[0] <= MAX_TOKENS
        and topk_ids.shape[1] == 16
        and num_experts % 4 == 0
        and num_experts <= 1024
        and block_size in (16, 32, 64, 128, 256)
        and topk_ids.dtype == torch.int32
        and topk_weights.dtype == torch.float32
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
    )


@contextlib.contextmanager
def prefill_sort():
    """AITER's MoE calls inside use these sorts where they cover the call."""
    from aiter import fused_moe as fm

    if not envs.VLLM_K3_SP_MOE_SORT:
        yield
        return
    stock, stock_scales = fm._moe_sorting_impl, fm.mxfp4_moe_sort_fwd

    def sort(
        topk_ids,
        topk_weights,
        num_experts,
        model_dim,
        moebuf_dtype,
        block_size,
        expert_mask=None,
        num_local_tokens=None,
        dispatch_policy=0,
        **kw,
    ):
        plain = not (
            dispatch_policy
            or kw.get("return_local_topk_ids")
            or kw.get("output_aux") not in (None, False, "opus")
            or kw.get("output") is not None
            or kw.get("accumulate", True)
        )
        if (
            plain
            and expert_mask is None
            and num_local_tokens is None
            and sort_supported(topk_ids, topk_weights, num_experts, block_size)
        ):
            unused = torch.empty((0, 0), dtype=moebuf_dtype, device=topk_ids.device)
            logger.info_once("Kimi-K3 prefill: own expert sort in three launches")
            aux = kw.get("output_aux") == "opus"
            r = moe_sort(topk_ids, topk_weights, num_experts, block_size, aux)
            return *r[:4], unused, *r[4:]
        if topk_ids.shape[0] >= MIN_TOKENS:
            logger.warning_once(
                "Kimi-K3 prefill: AITER's expert sort runs, not ours. It is several "
                "times slower beside the all-gathers."
            )
        return stock(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            **kw,
        )

    def scales(scale, sorted_ids, num_valid_ids, token_num, cols):
        if (
            token_num >= MIN_TOKENS
            and scale.shape == (token_num, cols // 32)
            and cols % 256 == 0
            and sorted_ids.shape[0] % 32 == 0
            and scale.is_contiguous()
        ):
            return sort_scales(scale, sorted_ids, num_valid_ids, token_num)
        return stock_scales(
            scale,
            sorted_ids=sorted_ids,
            num_valid_ids=num_valid_ids,
            token_num=token_num,
            cols=cols,
        )

    fm._moe_sorting_impl, fm.mxfp4_moe_sort_fwd = sort, scales
    try:
        yield
    finally:
        fm._moe_sorting_impl, fm.mxfp4_moe_sort_fwd = stock, stock_scales
