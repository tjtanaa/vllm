# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reduce-scatter / all-gather over symmetric memory for Kimi-K3's
sequence-parallel prefill on ROCm (TP8 MI355X, xGMI).

Rank r owns rows [r*R, (r+1)*R) of a [T, N] tensor (R = T / world):

  rs_rows(x [T, N])     -> [R, N]     own rows of the sum over ranks
  rs_cols(x [T, N])     -> [T, N/W]   own column block of the sum, plus the
                                      per-row sum of squares of that block
  ag_rows(x_own [R, N]) -> [T, N]     every owner's rows
  allreduce_vec(v [T])  -> [T]        fp32 vector all-reduce

Reduce-scatters push (remote stores) from an ordinary local tensor into each
owner's slot of its symmetric buffer, then each owner sums its slots locally in
fp32 in a fixed order, so producers need not write into symmetric memory and
every sum is independent of the schedule. All-gathers copy the own rows into
the local symmetric buffer and pull every owner's rows into ordinary memory:
pulling disturbs concurrent compute less than pushing, and storing into the
symmetric buffer from the local GPU is slow. Each collective is a barrier
(every peer is done with the buffer's previous contents), the copy kernel on a
fixed number of workgroups (the rest of the GPU stays free for overlapped
compute), a barrier, and the local reduction. Buffers are per name and hold
max_rows x max_width elements; callers pick names so that one buffer is never
used by two collectives at once.

rs_chunk (the chunked reduce-scatter) differs on its fast path: chunk j's
local sum can run beside chunk j+1's push in the same launch, the last chunk
pushes its tail beside the sum of its first rows (one more barrier), and the
entry barrier is skipped after a same-shape rs_chunk sequence earlier in the
same forward (begin_forward).
"""

import torch
import torch.distributed._symmetric_memory as symm_mem

from vllm import envs
from vllm.triton_utils import tl, triton

BR = 8
# Workgroups per rank of ag_pull: enough to fill the links with 16-byte loads
# and 16-row tiles, and few enough to leave the GPU to the GEMM beside the pull.
_PULL_CTAS_PER_RANK = 5
# Workgroups per rank of ag_fields' pull. Nothing runs beside it.
_FIELD_CTAS_PER_RANK = 8
# Workgroups per rank of cols_chunk when nothing runs beside it. Beside a product
# the extra ones wait for a free compute unit and hold the push up.
_COLS_CTAS_PER_RANK_ALONE = 16
# Workgroups that sum the previous chunk beside rs_chunk's push.
_SUM_CTAS = 64
# rs_chunk pushes its last chunk as Cr - Cr/_TAIL_DIV own rows, then the rest
# beside the first part's sum, when Cr >= _TAIL_MIN_CR. Below that the extra
# barrier costs what the hidden sum saves.
_TAIL_DIV = 4
_TAIL_MIN_CR = 768


@triton.jit
def _peer(ptrs, p, ELEM: tl.constexpr):
    return tl.load(ptrs + p).to(tl.pointer_type(ELEM))


@triton.jit
def _slot_sum(
    buf_ptr, off, m, slot_stride, WORLD: tl.constexpr, BR: tl.constexpr,
    BN: tl.constexpr,
):  # fmt: skip
    """fp32 sum of the [BR, BN] tile at off over the WORLD slots, slot 0 first."""
    acc = tl.zeros([BR, BN], tl.float32)
    for s in tl.static_range(WORLD):
        acc += tl.load(buf_ptr + s * slot_stride + off, mask=m, other=0.0).to(
            tl.float32
        )
    return acc


@triton.jit
def _push_rs_rows(
    src_ptr,
    src_stride,
    src_rows,
    dst_ptrs,
    dst_base,
    R,
    N,
    n_tiles,
    rank,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """dst[o] rows dst_base .. = src rows of owner o (src rows o*R .., rows
    past src_rows read as 0); consecutive tiles go to different owners."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_ct = N // BC
    for t in range(pid, n_tiles, nprog):
        o = (rank + 1 + t) % WORLD
        tt = t // WORLD
        rt = tt // n_ct
        ct = tt % n_ct
        rr = rt * BR + tl.arange(0, BR)
        c = ct * BC + tl.arange(0, BC)
        g = o * R + rr
        v = tl.load(
            src_ptr + g[:, None].to(tl.int64) * src_stride + c[None, :],
            mask=(g < src_rows)[:, None],
            other=0.0,
        )
        tl.store(
            _peer(dst_ptrs, o, tl.bfloat16)
            + (dst_base + rr)[:, None].to(tl.int64) * N
            + c[None, :],
            v,
        )


@triton.jit
def _push_loop(
    src_ptr,
    src_stride,
    src_rows,
    pb,
    o,
    dst_base,
    R,
    N,
    n_tiles,
    pid,
    nprog,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Tiles pid, pid + nprog, .. of one owner o: load the local rows, store
    them 16 bytes a lane, write-through, into o's buffer at pb. The next
    tile's load is issued before the current tile's store."""
    n_ct = N // BC
    rb = tl.arange(0, BR)
    cb = tl.arange(0, BC)
    tt = pid // WORLD
    rr = (tt // n_ct) * BR + rb
    c = (tt % n_ct) * BC + cb
    g = o * R + rr
    v = tl.load(
        src_ptr + g[:, None].to(tl.int64) * src_stride + c[None, :],
        mask=((g < src_rows) & (pid < n_tiles))[:, None],
        other=0.0,
    )
    for t in range(pid, n_tiles, nprog):
        tn = t + nprog
        ttn = tn // WORLD
        rn = (ttn // n_ct) * BR + rb
        cn = (ttn % n_ct) * BC + cb
        gn = o * R + rn
        vn = tl.load(
            src_ptr + gn[:, None].to(tl.int64) * src_stride + cn[None, :],
            mask=((gn < src_rows) & (tn < n_tiles))[:, None],
            other=0.0,
        )
        dst = pb + (dst_base + rr)[:, None].to(tl.int64) * N + c[None, :]
        dst = tl.max_contiguous(tl.multiple_of(dst, [1, 16]), [1, BC])
        tl.store(dst, v, cache_modifier=".wt")
        v = vn
        rr = rn
        c = cn


@triton.jit
def _push_sum_rs_fast(
    src_ptr,
    src_stride,
    src_rows,
    dst_a32,
    dst_base,
    R,
    N,
    n_tiles,
    rank,
    ctas,
    sum_buf,
    sum_out,
    Cr,
    slot_stride,
    n_sum_tiles,
    n_sum_progs,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    BN: tl.constexpr,
):
    """Programs [0, ctas) push: _push_rs_rows (same tiles, same bytes) on a
    grid of ctas, a multiple of WORLD, so each workgroup's tiles all go to one
    owner and its peer pointer is loaded once. dst_a32[p] is peer p's buffer
    address / 32: the hints in _push_loop restore the 16-byte alignment an
    integer-to-pointer cast loses, so the remote stores are 16 bytes a lane,
    write-through. Programs [ctas, ctas + n_sum_progs) run _sum_slots over the
    previous chunk's slots (Cr rows at sum_buf, every slot already complete),
    which no peer touches while this chunk is pushed, so the local sum hides
    under the remote stores; a grid of ctas only pushes."""
    pid = tl.program_id(0)
    if pid < ctas:
        o = (rank + 1 + pid) % WORLD
        pb = (tl.load(dst_a32 + o) * 32).to(tl.pointer_type(tl.bfloat16))
        _push_loop(
            src_ptr,
            src_stride,
            src_rows,
            pb,
            o,
            dst_base,
            R,
            N,
            n_tiles,
            pid,
            ctas,
            WORLD,
            BR,
            BC,
        )
    else:
        n_cn = tl.cdiv(N, BN)
        sr = tl.arange(0, BR)
        sc = tl.arange(0, BN)
        for u in range(pid - ctas, n_sum_tiles, n_sum_progs):
            r2 = (u // n_cn) * BR + sr
            c2 = (u % n_cn) * BN + sc
            m = (r2[:, None] < Cr) & (c2[None, :] < N)
            off = r2[:, None].to(tl.int64) * N + c2[None, :]
            acc = _slot_sum(sum_buf, off, m, slot_stride, WORLD, BR, BN)
            tl.store(sum_out + off, acc.to(tl.bfloat16), mask=m)


@triton.jit
def _push_rs_cols(
    src_ptr,
    src_stride,
    dst_ptrs,
    rank,
    T,
    CW,
    n_tiles,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """dst[o] slot `rank` ([T, CW] at rank*T) = src[:, o*CW:(o+1)*CW]; one
    tile spans the whole column block (BC >= CW)."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    c = tl.arange(0, BC)
    cm = (c < CW)[None, :]
    for t in range(pid, n_tiles, nprog):
        o = (rank + 1 + t) % WORLD
        rr = (t // WORLD) * BR + tl.arange(0, BR)
        v = tl.load(
            src_ptr + rr[:, None].to(tl.int64) * src_stride + (o * CW + c)[None, :],
            mask=cm,
        )
        tl.store(
            _peer(dst_ptrs, o, tl.bfloat16)
            + (rank * T + rr)[:, None].to(tl.int64) * CW
            + c[None, :],
            v,
            mask=cm,
        )


@triton.jit
def _sum_slots(
    buf_ptr,
    out_ptr,
    ss_ptr,
    rows,
    N,
    slot_stride,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BN: tl.constexpr,
    SUMSQ: tl.constexpr,
):
    """out[i, :] = sum over slots s of buf[s*slot_stride + i*N + :] in fp32;
    SUMSQ (one column tile only) also writes sum(out^2) per row."""
    rt = tl.program_id(0)
    rr = rt * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    m = (rr[:, None] < rows) & (c[None, :] < N)
    off = rr[:, None].to(tl.int64) * N + c[None, :]
    y = _slot_sum(buf_ptr, off, m, slot_stride, WORLD, BR, BN).to(tl.bfloat16)
    tl.store(out_ptr + off, y, mask=m)
    if SUMSQ:
        yf = y.to(tl.float32)
        tl.store(ss_ptr + rr, tl.sum(yf * yf, axis=1), mask=rr < rows)


@triton.jit
def _pull_ag_rows(
    buf_ptrs,
    out_ptr,
    rank,
    R,
    Cr,
    src0,
    dst0,
    C,
    N,
    n_tiles,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Rows dst0 + o*C .. of out (C rows per owner o) = o's buffer rows
    o*R + src0 ..; consecutive tiles read different owners. Whole tensor:
    C = R, src0 = dst0 = 0."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n_ct = N // BC
    for t in range(pid, n_tiles, nprog):
        o = (rank + 1 + t) % WORLD
        tt = t // WORLD
        rt = tt // n_ct
        ct = tt % n_ct
        rr = rt * BR + tl.arange(0, BR)
        c = ct * BC + tl.arange(0, BC)
        src = (o * R + src0 + rr)[:, None].to(tl.int64) * N + c[None, :]
        dst = (dst0 + o * C + rr)[:, None].to(tl.int64) * N + c[None, :]
        tl.store(out_ptr + dst, tl.load(_peer(buf_ptrs, o, tl.bfloat16) + src))


@triton.jit
def _pull_rows(
    src_a32,
    out_a32,
    rank,
    R,
    Cr,
    src0,
    dst0,
    N,
    n_tiles,
    ctas,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Rows dst0 + o*Cr .. (Cr of them) of out = rows o*R + src0 .. of owner o's
    buffer. ctas is a multiple of WORLD, so a workgroup reads from one owner.
    Addresses come in 32-byte units: the hints give back the 16-byte alignment
    that a cast from an integer loses (without them the loads are 2 bytes)."""
    pid = tl.program_id(0)
    o = (rank + 1 + pid) % WORLD
    pb = (tl.load(src_a32 + o) * 32).to(tl.pointer_type(tl.bfloat16))
    ob = (out_a32 * 32).to(tl.pointer_type(tl.bfloat16))
    n_ct = N // BC
    rb = tl.arange(0, BR)
    cb = tl.arange(0, BC)
    for t in range(pid, n_tiles, ctas):
        tt = t // WORLD
        rr = (tt // n_ct) * BR + rb
        c = (tt % n_ct) * BC + cb
        m = (rr < Cr)[:, None]
        src = pb + (o * R + src0 + rr)[:, None].to(tl.int64) * N + c[None, :]
        dst = ob + (dst0 + o * Cr + rr)[:, None].to(tl.int64) * N + c[None, :]
        src = tl.max_contiguous(tl.multiple_of(src, [1, 16]), [1, BC])
        dst = tl.max_contiguous(tl.multiple_of(dst, [1, 16]), [1, BC])
        tl.store(dst, tl.load(src, mask=m, other=0.0), mask=m)


@triton.jit
def _cols_tile(
    src_ptr,
    src_stride,
    src_rows,
    src_row,
    K,
    t,
    n_tiles,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Tile t of _push_cols (0 past n_tiles and src_rows), its rows and columns."""
    tt = t // WORLD
    n_ct = K // BC
    rr = (tt // n_ct) * BR + tl.arange(0, BR)
    c = (tt % n_ct) * BC + tl.arange(0, BC)
    g = src_row + rr
    v = tl.load(
        src_ptr + g[:, None].to(tl.int64) * src_stride + c[None, :],
        mask=((t < n_tiles) & (g < src_rows))[:, None],
        other=0.0,
    )
    return v, rr, c


@triton.jit
def _push_cols(
    src_ptr,
    src_stride,
    src_rows,
    dst_a32,
    rank,
    dst_row,
    src_row,
    Cr,
    K,
    n_tiles,
    ctas,
    WORLD: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    NEXT: tl.constexpr = False,
):
    """Rows dst_row .. dst_row + Cr, columns rank*K .. (rank+1)*K of owner o's
    [R, WORLD * K] buffer = src rows src_row + o*Cr .. (rows past src_rows are
    0). ctas is a multiple of WORLD, so a workgroup serves one owner. NEXT: the
    load of a workgroup's next tile goes out before the store of this one."""
    pid = tl.program_id(0)
    o = (rank + 1 + pid) % WORLD
    pb = (tl.load(dst_a32 + o) * 32).to(tl.pointer_type(tl.bfloat16))
    src_row = src_row + o * Cr
    if NEXT:
        v, rr, c = _cols_tile(
            src_ptr, src_stride, src_rows, src_row, K, pid, n_tiles, WORLD, BR, BC
        )
    for t in range(pid, n_tiles, ctas):
        t_load = t + ctas if NEXT else t
        v_load, rr_load, c_load = _cols_tile(
            src_ptr, src_stride, src_rows, src_row, K, t_load, n_tiles, WORLD, BR, BC
        )
        if not NEXT:
            v, rr, c = v_load, rr_load, c_load
        dst = (
            pb
            + (dst_row + rr)[:, None].to(tl.int64) * (K * WORLD)
            + (rank * K + c)[None, :]
        )
        dst = tl.max_contiguous(tl.multiple_of(dst, [1, 16]), [1, BC])
        tl.store(dst, v, cache_modifier=".wt")
        if NEXT:
            v, rr, c = v_load, rr_load, c_load


@triton.jit
def _copy_rows(
    src_ptr, src_stride, dst_ptr, rows, N, BR: tl.constexpr, BC: tl.constexpr
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    m = (r < rows)[:, None] & (c < N)[None, :]
    v = tl.load(src_ptr + r[:, None].to(tl.int64) * src_stride + c[None, :], mask=m)
    tl.store(dst_ptr + r[:, None].to(tl.int64) * N + c[None, :], v, mask=m)


@triton.jit
def _push_vec(src_ptr, dst_ptrs, rank, T, WORLD: tl.constexpr, BLOCK: tl.constexpr):
    """dst[p] slot rank ([T] fp32 at rank*T) = src, for every p."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(src_ptr + i, mask=i < T)
    for p in tl.static_range(WORLD):
        tl.store(_peer(dst_ptrs, p, tl.float32) + rank * T + i, v, mask=i < T)


@triton.jit
def _sum_vec(buf_ptr, out_ptr, T, WORLD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.float32)
    for s in tl.static_range(WORLD):
        acc += tl.load(buf_ptr + s * T + i, mask=i < T, other=0.0)
    tl.store(out_ptr + i, acc, mask=i < T)


@triton.jit
def _pack_fields(
    vals, scales, ids, weights, dst_ptr, R,
    V: tl.constexpr, S: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    BR: tl.constexpr, BC: tl.constexpr,
):  # fmt: skip
    """Dst row r = [vals | scales | ids | weights] of row r, in 32-bit words."""
    r = (tl.program_id(0) * BR + tl.arange(0, BR))[:, None]
    m = r < R
    c = (tl.program_id(1) * BC + tl.arange(0, BC))[None, :]
    mv = m & (c < V)
    tl.store(dst_ptr + r * N + c, tl.load(vals + r * V + c, mask=mv), mask=mv)
    if tl.program_id(1) == 0:
        e = tl.arange(0, 32)[None, :]
        ms, mk = m & (e < S), m & (e < K)
        d = dst_ptr + r * N + V + e
        tl.store(d, tl.load(scales + r * S + e, mask=ms), mask=ms)
        tl.store(d + S, tl.load(ids + r * K + e, mask=mk), mask=mk)
        tl.store(d + S + K, tl.load(weights + r * K + e, mask=mk), mask=mk)


@triton.jit
def _pull_fields(
    src_a32, vals, scales, ids, weights, rank, R, Cr, n_rt, ctas,
    V: tl.constexpr, S: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    WORLD: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr,
):  # fmt: skip
    """_pull_rows for all chunks of the rows of _pack_fields, into the four tensors
    in token order. n_rt: row tiles of one chunk of one owner."""
    pid = tl.program_id(0)
    o = (rank + 1 + pid) % WORLD
    pb = (tl.load(src_a32 + o) * 32).to(tl.pointer_type(tl.int32))
    cb = tl.arange(0, BC)[None, :]
    for t in range(pid // WORLD, (R // Cr) * n_rt, ctas // WORLD):
        j = t // n_rt
        rr = (t % n_rt) * BR + tl.arange(0, BR)
        m = (rr < Cr)[:, None]
        src = pb + (o * R + j * Cr + rr)[:, None].to(tl.int64) * N
        d = ((j * WORLD + o) * Cr + rr)[:, None]
        for i in tl.static_range(N // BC):
            c = i * BC + cb
            p = tl.max_contiguous(tl.multiple_of(src + c, [1, 16]), [1, BC])
            x = tl.load(p, mask=m, other=0)
            tl.store(vals + d * V + c, x, mask=m & (c < V))
            if (i + 1) * BC > V:
                e = c - V
                tl.store(scales + d * S + e, x, mask=m & (e >= 0) & (e < S))
                e -= S
                tl.store(ids + d * K + e, x, mask=m & (e >= 0) & (e < K))
                e -= K
                tl.store(weights + d * K + e, x, mask=m & (e >= 0) & (e < K))


def _bc(n):
    for bc in (512, 256, 128, 64):
        if n % bc == 0:
            return bc
    raise ValueError(f"width {n} is not a multiple of 64")


class _Buf:
    def __init__(self, numel, dtype, dev, group_name):
        self.t = symm_mem.empty((numel,), device=dev, dtype=dtype)
        self.h = symm_mem.rendezvous(self.t, group_name)
        self.ptrs = torch.tensor(self.h.buffer_ptrs, device=dev, dtype=torch.int64)
        # Peer buffer addresses in 32-byte units for _push_sum_rs_fast, whose
        # alignment hint needs them. Every rank must take the same rs_chunk
        # path (they run different numbers of barriers), so a base that is not
        # 32-byte aligned is an error, not a per-rank fallback.
        bp = list(self.h.buffer_ptrs)
        assert all(x % 32 == 0 for x in bp), "symm_mem peer bases must be 32B aligned"
        self.a32 = (
            torch.tensor([x // 32 for x in bp], device=dev, dtype=torch.int64)
            if dtype == torch.bfloat16
            else None
        )
        # (R, k, N) of a complete rs_chunk sequence while it is the buffer's
        # last user in this forward; _buf clears it for every other use.
        self.tag = None
        self.prev_tag = None
        # Fixed at chunk 0 of an rs_chunk sequence for all of its chunks.
        self.rs_fast = self.rs_defer = False


class _PlainBuf(_Buf):
    """A buffer in plain device memory that the peers map by hipIpc, so that the
    copy engines can read it (SdmaCopies); its barrier is a small symmetric one."""

    def __init__(self, numel, dev, tp):
        from vllm.models.kimi_k3.amd.ops.sdma_copies import SdmaCopies
        from vllm.models.kimi_k3.amd.ops.weight_stream import _peer_addresses

        super().__init__(64, torch.bfloat16, dev, tp.device_group.group_name)
        self._barrier_mem = self.t  # self.h needs it
        self.t = torch.empty(numel, device=dev, dtype=torch.bfloat16)
        (self.addresses,) = _peer_addresses([self.t], tp)
        assert all(a % 32 == 0 for a in self.addresses)
        self.ptrs = torch.tensor(self.addresses, device=dev, dtype=torch.int64)
        self.a32 = self.ptrs // 32
        rank = tp.rank_in_group
        peers = {r: a for r, a in enumerate(self.addresses) if r != rank}
        self.copies = SdmaCopies(rank, self.addresses[rank], peers, dev)


class SPCollectives:
    """Symmetric buffers are per name, each max_rows * max_width bf16 elements
    (max_rows * world fp32 for allreduce_vec)."""

    def __init__(
        self, group_name, rank, world, max_rows, dev, max_width=7168, sdma_tp=None
    ):
        self.group_name, self.rank, self.world, self.dev = group_name, rank, world, dev
        self.max_rows, self.max_width = max_rows, max_width
        self.bufs: dict[str, _Buf] = {}
        self.copies = None
        if sdma_tp is not None:  # a TP group: the all-gathers' buffer for SdmaCopies
            plain = _PlainBuf(max_rows * max_width, dev, sdma_tp)
            self.bufs["x"], self.copies = plain, plain.copies

    def begin_forward(self):
        """Call at the start of every forward, eager or captured. A graph holds
        one forward, so an rs_chunk entry-barrier skip never depends on host
        state from outside it (a replay can follow any eager sequence)."""
        for b in self.bufs.values():
            b.tag = None

    def _buf(self, name, numel, dtype=torch.bfloat16, width=None):
        """The buffer `name`, its rs_chunk tag moved to prev_tag."""
        b = self.bufs.get(name)
        if b is None:
            cap = self.max_rows * (
                (width or self.max_width) if dtype == torch.bfloat16 else self.world
            )
            b = self.bufs[name] = _Buf(cap, dtype, self.dev, self.group_name)
        assert b.t.numel() >= numel and b.t.dtype == dtype, (name, numel, b.t.numel())
        b.prev_tag, b.tag = b.tag, None
        return b

    def _barrier(self, b):
        b.h.barrier(channel=0)

    def rs_rows(self, x, name, ctas, rows=None, out=None):
        """x: [T, N] partial, any local tensor; T may be below `rows` (the
        padded row count), the missing rows count as 0."""
        N = x.shape[1]
        rows = x.shape[0] if rows is None else rows
        R = rows // self.world
        assert rows % (self.world * BR) == 0 and x.stride(1) == 1 and x.shape[0] <= rows
        b = self._buf(name, rows * N)
        bc = _bc(N)
        self._barrier(b)
        _push_rs_rows[(ctas,)](
            x,
            x.stride(0),
            x.shape[0],
            b.ptrs,
            self.rank * R,
            R,
            N,
            (R // BR) * (N // bc) * self.world,
            self.rank,
            WORLD=self.world,
            BR=BR,
            BC=bc,
            num_warps=4,
        )
        self._barrier(b)
        out = (
            torch.empty(R, N, device=self.dev, dtype=torch.bfloat16)
            if out is None
            else out
        )
        _sum_slots[(R // BR, triton.cdiv(N, 512))](
            b.t,
            out,
            out,
            R,
            N,
            R * N,
            WORLD=self.world,
            BR=BR,
            BN=512,
            SUMSQ=False,
            num_warps=4,
        )
        return out

    def rs_cols(self, x, name, ctas, out=None, ss=None):
        """-> (own column block [T, N / world] of the sum, fp32 per-row sum of
        squares of that block)."""
        T, N = x.shape
        CW = N // self.world
        assert T % BR == 0 and x.stride(1) == 1 and CW <= 1024
        b = self._buf(name, T * N)
        self._barrier(b)
        _push_rs_cols[(ctas,)](
            x,
            x.stride(0),
            b.ptrs,
            self.rank,
            T,
            CW,
            (T // BR) * self.world,
            WORLD=self.world,
            BR=BR,
            BC=triton.next_power_of_2(CW),
            num_warps=4,
        )
        self._barrier(b)
        out = (
            torch.empty(T, CW, device=self.dev, dtype=torch.bfloat16)
            if out is None
            else out
        )
        ss = torch.empty(T, device=self.dev, dtype=torch.float32) if ss is None else ss
        _sum_slots[(T // BR, 1)](
            b.t,
            out,
            ss,
            T,
            CW,
            T * CW,
            WORLD=self.world,
            BR=BR,
            BN=triton.next_power_of_2(CW),
            SUMSQ=True,
            num_warps=4,
        )
        return out, ss

    def ag_rows(self, x_own, name, ctas, out=None):
        """-> out [T, N], every owner's rows: own rows are copied into the
        local symmetric buffer, then every rank pulls all owners' rows into
        `out` (ordinary memory, which concurrent compute tolerates better than
        pushes, and stores into the symmetric buffer are slow)."""
        R, N = x_own.shape
        assert R % BR == 0 and x_own.stride(1) == 1
        T = R * self.world
        b = self._buf(name, T * N)
        full = b.t[: T * N].view(T, N)
        bc = _bc(N)
        out = (
            torch.empty(T, N, device=self.dev, dtype=torch.bfloat16)
            if out is None
            else out
        )
        self._barrier(b)  # every peer is done reading the previous contents
        self._stage(x_own, full[self.rank * R : (self.rank + 1) * R])
        self._barrier(b)  # every owner's rows are in place
        _pull_ag_rows[(ctas,)](
            b.ptrs,
            out,
            self.rank,
            R,
            R,
            0,
            0,
            R,
            N,
            (R // BR) * (N // bc) * self.world,
            WORLD=self.world,
            BR=BR,
            BC=bc,
            num_warps=4,
        )
        return out

    @staticmethod
    def _stage(x, dst):
        rows, N = x.shape
        _copy_rows[(triton.cdiv(rows, 8), triton.cdiv(N, 512))](
            x, x.stride(0), dst, rows, N, BR=8, BC=512, num_warps=4
        )

    # Block-cyclic chunks: the batch is k chunks of C = T / k rows; rank r owns
    # rows [j C + r Cr, j C + (r+1) Cr) of chunk j (Cr = C / world), stored
    # locally as rows [j Cr, (j+1) Cr) of an [R, N] tensor.

    def _push_fast(
        self, b, src, src_rows, dst_base, Cr, rows, ctas, slot_stride,
        sum_row=0, out=None, sum_rows=0,
    ):  # fmt: skip
        """Rows [0, rows) of every owner's Cr-row block of src (owner o's row
        rr is src[o Cr + rr]) to its slot rows dst_base .., on ctas workgroups;
        with sum_rows, up to _SUM_CTAS more write out[sum_row:sum_row +
        sum_rows] = the sum of those slot rows."""
        N = src.shape[1]
        n_sum = (sum_rows // BR) * triton.cdiv(N, 512)
        S = min(_SUM_CTAS, n_sum)
        _push_sum_rs_fast[(ctas + S,)](
            src,
            src.stride(0),
            src_rows,
            b.a32,
            dst_base,
            Cr,
            N,
            (rows // BR) * (N // _bc(N)) * self.world,
            self.rank,
            ctas,
            b.t[sum_row * N :],
            b.t if out is None else out[sum_row : sum_row + sum_rows],
            sum_rows,
            slot_stride,
            n_sum,
            S,
            WORLD=self.world,
            BR=BR,
            BC=_bc(N),
            BN=512,
            num_warps=4,
        )

    def _sum_rows(self, b, lo, hi, out, slot_stride):
        """out[lo:hi] = the sum of slot rows [lo, hi)."""
        N = out.shape[1]
        _sum_slots[((hi - lo) // BR, triton.cdiv(N, 512))](
            b.t[lo * N :],
            out[lo:hi],
            out,
            hi - lo,
            N,
            slot_stride,
            WORLD=self.world,
            BR=BR,
            BN=512,
            SUMSQ=False,
            num_warps=4,
        )

    def rs_chunk(self, x, name, ctas, j, k, R, out, defer_sum=True):
        """x: chunk j's [<= C, N] partial in token order -> out[j Cr:(j+1) Cr]
        (own rows of the sum). Chunk 0 also waits until every peer is done with
        the buffer's previous contents, unless they came from a same-shape
        rs_chunk sequence earlier in this forward (begin_forward).

        Chunk 0 fixes the path for the whole sequence. The fast one needs
        ctas % world == 0 on every chunk; with defer_sum, chunk j's local sum
        runs inside chunk j+1's push launch (the last chunk sums its own), so
        `out` is complete only after the call for chunk k-1."""
        N = x.shape[1]
        Cr = R // k
        assert x.stride(1) == 1 and Cr % BR == 0
        b = self._buf(name, R * self.world * N)
        key = (R, k, N)
        if j == 0:
            b.rs_fast = ctas % self.world == 0
            b.rs_defer = b.rs_fast and defer_sum
            if b.prev_tag != key:
                # Skipped right after a complete rs_chunk sequence of the same
                # key (R fixes the slot base) in this forward: every peer summed
                # its chunk-0 rows before that sequence's final barrier, and the
                # chunk >= 1 rows it may still be summing are written only after
                # the next barrier. Every rank runs the same host sequence, so
                # all skip or none does. Needs k >= 2.
                self._barrier(b)
        else:
            assert not b.rs_fast or ctas % self.world == 0, (ctas, self.world)
        base = self.rank * R + j * Cr
        ss = R * N
        if not b.rs_fast:
            bc = _bc(N)
            _push_rs_rows[(ctas,)](
                x,
                x.stride(0),
                x.shape[0],
                b.ptrs,
                base,
                Cr,
                N,
                (Cr // BR) * (N // bc) * self.world,
                self.rank,
                WORLD=self.world,
                BR=BR,
                BC=bc,
                num_warps=4,
            )
            self._barrier(b)
            self._sum_rows(b, j * Cr, (j + 1) * Cr, out, ss)
        else:
            defer = b.rs_defer and j >= 1
            t = 0
            if defer and j == k - 1 and Cr >= _TAIL_MIN_CR:
                t = (Cr // _TAIL_DIV) // BR * BR
            H = Cr - t
            if defer:
                self._push_fast(
                    b, x, x.shape[0], base, Cr, H, ctas, ss,
                    (j - 1) * Cr, out, Cr,
                )  # fmt: skip
            else:
                self._push_fast(b, x, x.shape[0], base, Cr, H, ctas, ss)
            self._barrier(b)
            if t:
                # Tail rows [H, Cr) of every owner: the source view starts H
                # rows in, so owner o's row rr is x[o Cr + H + rr]. The peers'
                # sums of rows [0, H) read rows this push does not write.
                self._push_fast(
                    b, x[H:], max(x.shape[0] - H, 0), base + H, Cr, t, ctas, ss,
                    j * Cr, out, H,
                )  # fmt: skip
                self._barrier(b)
            if j == k - 1 or not b.rs_defer:
                self._sum_rows(b, j * Cr + H if t else j * Cr, (j + 1) * Cr, out, ss)
        if j == k - 1 and k >= 2:
            b.tag = key

    def ag_stage(self, x_own, name):
        """Own rows [R, N] into the local buffer for ag_pull (one barrier each side)."""
        R, N = x_own.shape
        b = self._buf(name, R * self.world * N)
        self._barrier(b)
        self._stage(x_own, b.t[self.rank * R * N : (self.rank + 1) * R * N].view(R, N))
        self._barrier(b)

    def ag_stage_half(self, x_part, name, row0, R, enter):
        """ag_stage for own rows [row0, row0 + len(x_part)). enter: with the barrier
        in front, needed once per gather."""
        n, N = x_part.shape
        b = self._buf(name, R * self.world * N)
        if enter:
            self._barrier(b)
        base = (self.rank * R + row0) * N
        self._stage(x_part, b.t[base : base + n * N].view(n, N))
        self._barrier(b)

    def ag_pull(self, name, out, j, k, R, engines=False):
        """out[j C:(j+1) C] (token order) = every owner's local rows
        [j Cr, (j+1) Cr) staged by ag_stage. out starts at a 32-byte address.
        engines: by the copy engines, for a pull beside a product."""
        N = out.shape[1]
        Cr = R // k
        b = self._buf(name, R * self.world * N)
        if engines and N % 512 == 0 and self.copies is not None and self.copies.on:
            assert isinstance(b, _PlainBuf)
            row, C = 2 * N, Cr * self.world
            blocks = [
                (
                    b.addresses[o] + (o * R + j * Cr) * row,
                    out.data_ptr() + (j * C + o * Cr) * row,
                )
                for o in range(self.world)
            ]
            self.copies.pull(blocks, Cr, N, _PULL_CTAS_PER_RANK * self.world)
            return
        bc, br = _bc(N), 2 * BR
        assert out.data_ptr() % 32 == 0
        ctas = _PULL_CTAS_PER_RANK * self.world
        _pull_rows[(ctas,)](
            b.a32,
            out.data_ptr() // 32,
            self.rank,
            R,
            Cr,
            j * Cr,
            j * Cr * self.world,
            N,
            triton.cdiv(Cr, br) * (N // bc) * self.world,
            ctas,
            WORLD=self.world,
            BR=br,
            BC=bc,
            num_warps=4,
        )

    def ag_fields(self, vals, scales, ids, weights, *, k):
        """All-gather of the routed experts' inputs [R, .] of every rank in token
        order (block-cyclic in k chunks): 32-bit views of MXFP4 values, their
        scales, the expert ids and weights. One launch packs them into the
        symmetric buffer and one pull unpacks them. Runs on the current stream."""
        R, V = vals.shape
        S, K = scales.shape[1], ids.shape[1]
        N = triton.cdiv(V + S + 2 * K, 256) * 256
        assert R % (k * BR) == 0 and S <= 32 and K <= 32 and V + S + 2 * K <= N
        assert all(t.is_contiguous() for t in (vals, scales, ids, weights))
        T, Cr = R * self.world, R // k
        b = self._buf("f", T * N * 2, width=N * 2)
        self._barrier(b)  # every peer is done with the previous contents
        n = {"V": V, "S": S, "K": K, "N": N}
        mine = b.t[self.rank * R * N * 2 :].view(torch.int32)
        _pack_fields[(triton.cdiv(R, 16), triton.cdiv(V, 256))](
            vals, scales, ids, weights, mine, R, **n, BR=16, BC=256, num_warps=4
        )
        self._barrier(b)
        out = [
            torch.empty(T, w, dtype=torch.int32, device=self.dev) for w in (V, S, K, K)
        ]
        ctas = _FIELD_CTAS_PER_RANK * self.world
        _pull_fields[(ctas,)](
            b.a32, *out, self.rank, R, Cr, triton.cdiv(Cr, 16), ctas,
            **n, WORLD=self.world, BR=16, BC=256, num_warps=4,
        )  # fmt: skip
        return out

    def rs_enter(self, name, numel, key):
        """The entry barrier of a following rs_chunk sequence of the same key
        (R, k, N), which then skips its own."""
        b = self._buf(name, numel)
        self._barrier(b)
        b.tag = key

    def slots_enter(self, name, numel):
        """Before other kernels store into the slots of `name` (ops/sum_push.py):
        every peer is done with the previous contents. No rs_chunk tag: behind
        slots_sum a peer may still read, so the next user needs its own barrier."""
        b = self._buf(name, numel)
        self._barrier(b)
        return b.ptrs

    def slots_sum(self, name, out):
        """Behind those stores: out = own rows [R, N] of the sum over the ranks."""
        R, N = out.shape
        b = self._buf(name, R * self.world * N)
        self._barrier(b)
        self._sum_rows(b, 0, R, out, R * N)

    def cols_chunk(self, x, name, ctas, j, k, R, alone=False):
        """X [<= R * world, K]: this rank's column block, in token order. Returns
        own rows [R, world * K] in the symmetric buffer, of which chunk j is
        complete after this call. Every rank must have read the rows before it
        issues the buffer's next collective. alone: no other kernel runs beside
        the push, so it may use more workgroups than ctas."""
        K, Cr = x.shape[1], R // k
        next_load = envs.VLLM_K3_SP_COLS_NEXT_LOAD
        if next_load and alone:
            ctas = max(ctas, _COLS_CTAS_PER_RANK_ALONE * self.world)
        assert x.stride(1) == 1 and Cr % BR == 0 and ctas % self.world == 0
        b = self._buf(name, R * self.world * K)
        if j == 0:
            self._barrier(b)
        bc = next(n for n in (256, 128, 64) if K % n == 0)
        _push_cols[(ctas,)](
            x,
            x.stride(0),
            x.shape[0],
            b.a32,
            self.rank,
            j * Cr,
            j * Cr * self.world,
            Cr,
            K,
            (Cr // BR) * (K // bc) * self.world,
            ctas,
            WORLD=self.world,
            BR=BR,
            BC=bc,
            NEXT=next_load,
            num_warps=4,
        )
        self._barrier(b)
        return b.t[: R * self.world * K].view(R, self.world * K)

    def allreduce_vec(self, v, name, out=None):
        T = v.numel()
        b = self._buf(name, T * self.world, torch.float32)
        self._barrier(b)
        _push_vec[(triton.cdiv(T, 1024),)](
            v, b.ptrs, self.rank, T, WORLD=self.world, BLOCK=1024, num_warps=4
        )
        self._barrier(b)
        out = torch.empty_like(v) if out is None else out
        _sum_vec[(triton.cdiv(T, 1024),)](
            b.t, out, T, WORLD=self.world, BLOCK=1024, num_warps=4
        )
        return out
