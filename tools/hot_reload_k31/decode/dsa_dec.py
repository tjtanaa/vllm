# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""DSA layer of a pure decode step at TP8 / DCP8 (Kimi K3.1): the launches between the projections, fused. Target: vllm.models.kimi_k3.amd.dsa:KimiK3DSAAttention.forward
Uses the amd-kernels package as vLLM PR #69172 does (norms + KV insert, query gather, top-k gather + merge, sparse MLA, LSE combine + W_UV + gate). That PR needs the
MXFP4 indexer for the prologue; here the FP8 indexer keeps its format, with one kernel after the idea of PR #67847 (key LayerNorm + quant + store, query quant, weights).
Every other step (prefill, mixed, over 256 rows, no graph with a KV connector) runs the stock forward.
The three kernels that wait for other ranks (gather, merge, combine) get a deadline here: stock, the merge carries on after 65 s with wrong candidates and tells
nobody, the other two poll for ever. A rank that gives up sets a sticky alarm on all eight ranks, so that all stop (after a6's p_ares.py), and one word of host
memory that the eight workers share (a4's idea): AsyncOutput.get_output looks at it behind the step's tokens and raises before they leave the worker. No copy, no
launch. That reader is no target of its own: the check step of a swap samples nothing, so the engine would refuse it as "did not run". It is installed at the first
use, works only while this file is swapped in, and without it the kernels are not used.
Targets: python:vllm.models.kimi_k3.amd.dsa:KimiK3DSAAttention.forward, and for steps under the specialized decode (mono_on, batch 1 and 2) also
python:vllm.models.kimi_k3.amd.specialized_decode.runtime.layers:MlaOpsLayer.launch, where K2 runs o_proj."""

import functools
import os
import sys
import weakref

import regex as re
import torch

import vllm.models.kimi_k3.amd.latent_moe_runner as keep  # holds what must outlive a swap
from vllm.forward_context import get_forward_context
from vllm.models.kimi_k3.amd import dsa as D
from vllm.triton_utils import tl, triton

LOG = D.logger
MAX_ROWS = 256
EXACT_W = False  # True: W_UK and W_UV as in the checkpoint (bf16). False: the values the stock layer multiplies with, which are MXFP4 with VLLM_ROCM_USE_AITER_FP4BMM=1


@triton.jit
def _quant(x, eps, floor_scaled: tl.constexpr):
    """e4m3 codes and the power-of-two scale >= amax / 448 of the last axis. The scale comes from the exponent bits, as in the stock C++ kernel."""
    amax = tl.max(tl.abs(x), 1)
    s = (
        tl.maximum(amax, eps) / 448.0
        if floor_scaled
        else tl.maximum(amax, eps) * (1.0 / 448.0)
    )
    bits = s.to(tl.int32, bitcast=True)
    e = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (e << 23).to(tl.float32, bitcast=True)
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)
    return tl.clamp(x * inv[:, None], -448.0, 448.0).to(tl.float8e4nv), scale


@triton.jit(
    do_not_specialize=["num_q", "QS", "WS", "KS", "CS", "weight_scale", "softmax_scale"]
)
def _index_qk(
    Q,
    W,
    QOut,
    WOut,
    K,
    NormW,
    NormB,
    Vals,
    Scales,
    Slots,
    num_q,
    weight_scale,
    softmax_scale,
    QS,
    WS,
    KS,
    CS,
    EPS: tl.constexpr,
    H: tl.constexpr,
    HB: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, 128)
    if pid < num_q * (H // HB):
        row = pid // (H // HB)
        heads = pid % (H // HB) * HB + tl.arange(0, HB)
        x = tl.load(Q + row * QS + heads[:, None] * 128 + cols[None, :]).to(tl.float32)
        q, scale = _quant(x, 1.0e-10, False)
        tl.store(QOut + (row * H + heads[:, None]) * 128 + cols[None, :], q)
        # keeps the projection dtype's rounding of the head weight before the FP32 products, as the stock kernel
        w = (tl.load(W + row * WS + heads).to(tl.float32) * weight_scale).to(
            W.dtype.element_ty
        )
        tl.store(WOut + row * H + heads, w.to(tl.float32) * scale * softmax_scale)
    else:
        row = pid - num_q * (H // HB)
        slot = tl.load(Slots + row).to(tl.int64)
        if slot >= 0:
            x = tl.load(K + row * KS + cols).to(tl.float32)
            c = x - tl.sum(x, 0) / 128.0
            r = tl.rsqrt(tl.sum(c * c, 0) / 128.0 + EPS)
            y = c * r * tl.load(NormW + cols).to(tl.float32) + tl.load(NormB + cols).to(
                tl.float32
            )
            y = y.to(K.dtype.element_ty).to(tl.float32)
            v, scale = _quant(y[None, :], 1.0e-4, True)
            page, off = slot // 64, slot % 64
            tl.store(Vals + page * CS + off * 128 + cols[None, :], v)
            tl.store(Scales + page * (CS // 4) + off + tl.arange(0, 1), scale)


def index_qk(ix, q, w, k, cache, slots):
    """FP8 query, scaled head weights; the keys go to the indexer cache. Same values as per_token_group_quant_fp8 + _index_weights_kernel + the LayerNorm +
    indexer_k_quant_and_cache_triton (4 launches)."""
    n, h, d = q.shape
    norm = ix.k_index_norm
    if norm.weight_bf16 is None or norm.weight_bf16.dtype != k.dtype:
        norm.weight_bf16, norm.bias_bf16 = (
            norm.weight.to(k.dtype),
            norm.bias.to(k.dtype),
        )
    q8 = torch.empty((n, h, d), dtype=torch.float8_e4m3fn, device=q.device)
    out = torch.empty((n, h), dtype=torch.float32, device=q.device)
    flat = cache.view(cache.shape[0], -1)
    _index_qk[(n * (h // 8) + slots.numel(),)](
        q,
        w,
        q8,
        out,
        k,
        norm.weight_bf16,
        norm.bias_bf16,
        flat[:, : 64 * d].view(torch.float8_e4m3fn),
        flat[:, 64 * d :].view(torch.float32),
        slots,
        n,
        ix.indexer_weight_scale,
        ix.index_softmax_scale,
        q.stride(0),
        w.stride(0),
        k.stride(0),
        cache.stride(0),
        EPS=norm.eps,
        H=h,
        HB=8,
    )
    return q8, out


WAIT_S = 60.0  # longer than any kernel build on one rank only, shorter than vLLM's 300 s execute timeout
WORDS = keep.__dict__.setdefault(
    "_wait_words", {}
)  # name -> (int32 [n] in host memory, not zero: a rank gave up a wait; function: is its file swapped in)
KEPT = keep.__dict__.setdefault(
    "_a0_dsa", {}
)  # communicators by version of their source: made once, collective

GIVE_UP = '''

WAIT_TICKS = %d  # s_memrealtime runs at 100 MHz


def _give_up(t0, mine, every):
    """1 when this wait is over its deadline or any rank has given up; then the host word and the alarm of all ranks are set, and have landed, before anything
    else is sent. An alarm is 16 bytes: [set, 0, address of the host word (64 bit)]."""
    from amd_kernels.common import buffer_ops
    from flydsl._mlir.dialects import llvm as _l

    ptr = fx.inttoptr(fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4), fx.Int64(mine))
    seen = fx.Int32(_l.LoadOp(T.i32, ptr.llvm_ptr, alignment=4, ordering=_l.AtomicOrdering.monotonic, syncscope="").result)
    now = fx.Int64(_l.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))
    late = (seen != 0) | ((now - t0) > fx.Int64(WAIT_TICKS))
    host = fx.inttoptr(fx.PointerType.get(T.i64, address_space=fx.AddressSpace.Global, alignment=8), fx.Int64(mine) + 8)
    host = fx.Int64(_l.LoadOp(T.i64, host.llvm_ptr, alignment=8, ordering=_l.AtomicOrdering.monotonic, syncscope="").result)
    for a in (host, *every):
        r = buffer_ops.create_buffer_resource_from_addr(fx.Int64(a), num_records_bytes=4)
        buffer_ops.buffer_store(fx.Int32(1), r, 0, mask=late, cache_modifier=0x11)
    fx.rocdl.s_waitcnt(vmcnt=0)
    return late.select(fx.Int32(1), fx.Int32(0))


def _time():
    from flydsl._mlir.dialects import llvm as _l

    return fx.Int64(_l.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))

'''


def _swap(s, reps):
    for a, b in reps:
        assert s.count(a) == 1, (s.count(a), a[:90])
        s = s.replace(a, b)
    return s


def _merge_source(s):
    """Seven waits, all bounded by a count (`spinX < SPIN_LIMIT`): the count becomes -1 when the wait is given up. spin0 only delays the start."""
    names = ["spin5", "spin4", "spin1", "spin_f", "spin_g", "spin6", "spin9", "spin8"]
    for n in names:
        s = _swap(s, [(f"({n} < SPIN_LIMIT)", f"({n} >= 0)")])
        s, k = re.subn(
            rf"^( *){n} = {n} \+ 1$",
            rf"\g<0>\n\1if ({n} & 255) == 0:\n\1    {n} = (_give_up(t_start, own_pool + ALARM_OFF, [p_ + ALARM_OFF for p_ in pools]) != 0).select(fx.Int32(-1), {n})",
            s,
            flags=re.M,
        )
        assert k == 1, n
    return _swap(
        s,
        [
            (
                "SPIN_LIMIT = 1 << 28\n",
                "SPIN_LIMIT = 1 << 28\nALARM_OFF = 12608  # spare bytes behind the first region\n"
                + GIVE_UP % int(WAIT_S * 1e8),
            ),
            (
                'name="dcp8_topk_gather_merge_top2048"',
                f'name="dcp8_topk_gather_merge_top2048_deadline{int(WAIT_S * 10)}"',
            ),
        ],
    )


def _gather_source(s):
    """Two waits: a producer's for the peers' start of the call before, and the consumers' rounds, whose decision must be the same for a whole workgroup."""
    return _swap(
        s,
        [
            (
                "NTHR = 256\nNW = 4\n",
                "NTHR = 256\nNW = 4\nALARM_OFF = 2048  # in the free-word page, behind the eight words\n"
                + GIVE_UP % int(WAIT_S * 1e8),
            ),
            (
                "        par = DATA_OFF +",
                "        t_start = _time()\n        every = [b_ + ALARM_OFF for b_ in bases]\n        par = DATA_OFF +",
            ),
            (
                "                            spin_from(mine + FREE_OFF + fx.Int64(tx * (LINE * 4)), epoch, ffree)\n",
                """                            polls = fx.Int32(0)
                            while ((ffree - epoch) < 0) & (polls >= 0):
                                ffree = flag_read(mine + FREE_OFF + fx.Int64(tx * (LINE * 4)))
                                polls = polls + 1
                                if (polls & 255) == 0:
                                    polls = (_give_up(t_start, mine + ALARM_OFF, every) != 0).select(fx.Int32(-1), polls)
""",
            ),
            (
                "                todo = fx.Int32(0)\n                while todo == 0:\n",
                """                todo = fx.Int32(0)
                polls = fx.Int32(0)
                while todo == 0:
                    polls = polls + 1
                    if tx == 0:
                        gone = fx.Int32(0)
                        if (polls & 63) == 0:
                            gone = _give_up(t_start, mine + ALARM_OFF, every)
                        fx.ptr_store(Vec.from_elements([gone], fx.Int32), ip + (okb + ntb * ncbh))
""",
            ),
            (
                "                    todo = fx.Int32(fx.rocdl.readfirstlane(T.i32, nt_))\n",
                """                    gone_ = Vec(fx.ptr_load(ip + (okb + ntb * ncbh), result_type=Vec.make_type(1, fx.Int32)))[0]
                    nt_ = (gone_ != 0).select(fx.Int32(full) - done, nt_)
                    todo = fx.Int32(fx.rocdl.readfirstlane(T.i32, nt_))
""",
            ),
            (
                '+ ("" if lay else "_rowmajor")',
                f'+ ("" if lay else "_rowmajor") + "_deadline{int(WAIT_S * 10)}"',
            ),
        ],
    )


def _combine_source(s):
    """The deadline, and a fix of the installed kernel: every wave of a workgroup reads the call's number for itself, but thread 0 reported "this workgroup has read it"
    without waiting for the other waves. The last workgroup may then advance the number, and a late wave takes the other pool: old data, no error."""
    read = "            fx.rocdl.s_waitcnt(vmcnt=0)\n            fx.gpu.barrier()  # all waves have the number\n"
    pools = [
        "            dst = pool_dst + fx.Int64(seq & 1) * i64_slot_bytes\n",
        "            mine = pool_me + fx.Int64(seq & 1) * i64_slot_bytes\n",
    ]
    stop = "{0}    polls = polls + 1\n{0}    if (polls & 255) == 0:\n{0}        pending = pending & (_give_up(t_start, me_ctl + ALARM_OFF, every) == 0)\n"
    a = "                while pending:\n                    fv = _volatile_load_v4(addr)\n"
    a_end = "                        | ((wid + 3 < base) & ((fv[3] - seq) < 0))\n                    )\n            fx.gpu.barrier()\n"
    b = "                while pending:\n                    fv = _volatile_load_v4(me_ctl + word * 4)\n                    pending = lane_ok & (((fv[0] - seq) < 0) | ((fv[1] - seq) < 0) | ((fv[2] - seq) < 0) | ((fv[3] - seq) < 0))\n"
    pad, zero = " " * 16, "                polls = fx.Int32(0)\n"
    return _swap(
        s,
        [
            (p + "            if tx == 0:\n", p + read + "            if tx == 0:\n")
            for p in pools
        ]
        + [
            (
                "LOG2E = 1.4426950408889634\n",
                "LOG2E = 1.4426950408889634\nALARM_OFF = 6144  # behind the start words\n"
                + GIVE_UP % int(WAIT_S * 1e8),
            ),
            (
                '        neg_inf = fx.Float32(float("-inf"))\n',
                '        neg_inf = fx.Float32(float("-inf"))\n        t_start = _time()\n        every = [fx.Int64(tab[8 + r_]) + ALARM_OFF for r_ in range_constexpr(WORLD)]\n',
            ),
            (a, zero + a),
            (
                a_end,
                a_end.replace(
                    "            fx.gpu.barrier()\n",
                    stop.format(pad) + "            fx.gpu.barrier()\n",
                ),
            ),
            (b, zero + b + stop.format(pad)),
            (
                '("_gate" if gated else "")',
                f'("_gate" if gated else "") + "_read_barrier_deadline{int(WAIT_S * 10)}"',
            ),
        ],
    )


@functools.cache
def modules(page=64):
    """(gather comm, gather host, merge host, combine host, KV insert host, version): the installed package with a deadline on every wait, and the KV insert for
    pages of `page` tokens (it knows 64 only; this hybrid model has 1152, so that a page also holds a KDA state). Files in a directory on sys.path and
    PYTHONPATH, so that amd-kernels' compile workers (fresh interpreters) find the kernels by name."""
    import hashlib
    import importlib
    import tempfile

    import amd_kernels

    root = os.path.dirname(amd_kernels.__file__)
    G, M, C = (
        "attention/dcp8_q_bproj_wuk_gather_h96_kv512",
        "collectives/dcp8_topk_gather_merge_top2048",
        "attention/dcp8_lse_combine_vup_mla_h12_kv512",
    )
    I = "attention/dsa_prologue_qkv_a_norm_kv_insert_h7168/qkv_a_norm_kv_insert"  # noqa: E741

    def text(p, f):  # relative imports made absolute
        here = ["amd_kernels", *p.split("/")]
        return re.sub(
            r"^from (\.+)(\w*) import",
            lambda m: (
                f"from {'.'.join(here[: len(here) + 1 - len(m[1])] + [m[2]] * bool(m[2]))} import"
            ),
            open(f"{root}/{p}/{f}.py").read(),
            flags=re.M,
        )

    dot = lambda p: "amd_kernels." + p.replace("/", ".")  # noqa: E731
    src = {
        "push": _gather_source(text(G, "kernel_q_push")),
        "gcomm": _swap(
            text(G, "comm"),
            [
                (
                    f"from {dot(G)} import kernel_q_push as KP",
                    "import a0w_TAG_push as KP",
                )
            ],
        ),
        "ghost": _swap(
            text(G, "host"),
            [
                (f"from {dot(G)}.comm import", "from a0w_TAG_gcomm import"),
                ('h96_kv512/latent"', 'h96_kv512/latent_deadline_TAG"'),
                ('h96_kv512/q"', 'h96_kv512/q_deadline_TAG"'),
            ],
        ),
        "mkernel": _merge_source(text(M, "kernel")),
        "mhost": _swap(
            text(M, "host"),
            [(f"from {dot(M)}.kernel import", "from a0w_TAG_mkernel import")],
        ),
        "ckernel": _combine_source(text(C, "kernel")),
        "chost": _swap(
            text(C, "host"),
            [
                (f"from {dot(C)}.kernel import", "from a0w_TAG_ckernel import"),
                (
                    '"attention/dcp8_lse_combine_vup_mla_h12_kv512"',
                    '"attention/dcp8_lse_combine_vup_mla_h12_kv512_deadline_TAG"',
                ),
            ],
        ),
        "ikernel": _swap(
            text(I, "kernel"),
            [
                ("fx.Int64(slot // 64)", f"fx.Int64(slot // {page})"),
                ("(slot % 64)", f"(slot % {page})"),
                (
                    'name = "dsa_qkv_a_norm_kv_insert_h7168"',
                    f'name = "dsa_qkv_a_norm_kv_insert_h7168_p{page}"',
                ),
            ],
        ),
        "ihost": _swap(
            text(I, "host"),
            [
                (
                    f"from {dot(I)} import kernel as _kernel",
                    "import a0w_TAG_ikernel as _kernel",
                ),
                ("kv_cache.shape[1] == 64", f"kv_cache.shape[1] == {page}"),
                ('insert_h7168:qkv_a"', 'insert_h7168_TAG:qkv_a"'),
            ],
        ),
    }
    tag = hashlib.sha1("".join(src.values()).encode()).hexdigest()[:10]
    d = os.path.join(tempfile.gettempdir(), f"a0-waits-{os.getuid()}-{tag}")
    os.makedirs(d, exist_ok=True)
    for n, t in src.items():  # eight ranks write the same bytes
        p = f"{d}/a0w_{tag}_{n}.py"
        with open(f"{p}.{os.getpid()}", "w") as f:
            f.write(t.replace("TAG", tag))
        os.replace(f"{p}.{os.getpid()}", p)
    if d not in sys.path:
        sys.path.append(d)
        os.environ["PYTHONPATH"] = os.pathsep.join(
            filter(None, (os.environ.get("PYTHONPATH"), d))
        )
    return *(
        importlib.import_module(f"a0w_{tag}_{n}")
        for n in ("gcomm", "ghost", "mhost", "chost", "ihost")
    ), tag


def _shared_word(rank, group):
    """One int32 of host memory that the eight workers and their GPUs share: (numpy view, device address). Collective. From a4's p_moe_dec2.py."""
    import ctypes
    import mmap
    import tempfile

    import numpy as np
    from amd_kernels.common.hip_runtime import load_hip_runtime

    dist, box = torch.distributed, [None]
    if rank == 0:
        fd, box[0] = tempfile.mkstemp(prefix="vllm-dsa-alarm-", dir="/dev/shm")
        os.ftruncate(fd, mmap.PAGESIZE)
        os.close(fd)
    dist.broadcast_object_list(
        box, src=min(dist.get_process_group_ranks(group)), group=group, device="cpu"
    )
    with open(box[0], "r+b") as f:
        word = np.frombuffer(
            mmap.mmap(f.fileno(), mmap.PAGESIZE), dtype=np.int32
        )  # the view keeps the mapping alive
    dist.barrier(group=group)
    if rank == 0:
        os.unlink(box[0])
    keep.__dict__.setdefault("_wait_maps", []).append(
        word
    )  # never unmapped: a later mapping at the same address could not be registered (error 712)
    hip, dev = load_hip_runtime(), ctypes.c_void_p()
    hip.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    hip.hipHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    rc = hip.hipHostRegister(
        word.ctypes.data, mmap.PAGESIZE, 2
    ) or hip.hipHostGetDevicePointer(
        ctypes.byref(dev), word.ctypes.data, 0
    )  # 2: mapped
    bad = torch.tensor([rc], dtype=torch.int32)
    dist.all_reduce(bad, op=dist.ReduceOp.MAX, group=group)
    if int(bad):
        raise RuntimeError(f"cannot map the alarm word into the GPUs: {rc}")
    return word, dev.value


def make_comms(rank, group, device, page=64):
    """Collective: (merge, gather, combine, KV insert), each a function; the device alarms of the first three; the host word."""
    from amd_kernels import warm_up
    from amd_kernels.collectives.dcp8_topk_gather_merge_top2048.ipc import (
        _DevicePointer,
    )

    gcomm, ghost, mhost, chost, ihost, _ = modules(page)
    warm_up.set_workers(8)  # eight ranks compile at the same time
    word = lambda p: torch.as_tensor(_DevicePointer(p, 16), device=device).view(
        torch.int32
    )  # noqa: E731
    merge, gather, combine = (
        mhost.TopkGatherMerge(rank, group, device),
        gcomm.QueryGatherComm(rank, group, device, "q"),
        chost.DcpVupCombine(rank, group, device, max_tokens=MAX_ROWS),
    )
    alarms = {
        "merge": word(merge.ptrs[rank] + 12608),
        "gather": word(gather.bufs[rank] + 2048),
        "combine": word(int(combine.table[8 + rank]) + 6144),
    }
    host, address = _shared_word(rank, group)
    for a in alarms.values():
        a.zero_()
        a.view(torch.int64)[1] = address
    torch.cuda.synchronize()
    torch.distributed.barrier(group=group)  # before any rank can wait
    merge.warmup()
    return (
        (
            merge,
            functools.partial(ghost.q_b_allgather_wuk_all_heads, gather),
            functools.partial(chost.dcp8_lse_combine_vup, combine),
            ihost.qkv_a_norm_kv_insert,
        ),
        alarms,
        host,
    )


def _swapped_in():
    from vllm.models.kimi_k3.amd.specialized_decode.runtime.layers import MlaOpsLayer

    return hasattr(D.KimiK3DSAAttention.forward, "_a0_dsa") or hasattr(
        MlaOpsLayer.launch, "_a0_dsa"
    )


def _reader_in_place():
    from vllm.v1.worker.gpu.async_utils import AsyncOutput

    return hasattr(AsyncOutput.get_output, "_reads_words")


def _install_reader():
    """Once per process: get_output raises when a word is set: a failed step, on which the engine stops all workers. It reads whatever WORDS holds, so other files can
    add theirs; an entry counts only while its file is swapped in. The step's tokens depend on all its kernels, so a word set in the step is there before them."""
    from vllm.v1.worker.gpu.async_utils import AsyncOutput

    if _reader_in_place():
        return
    stock = AsyncOutput.get_output

    @functools.wraps(stock)
    def get_output(self):
        out = stock(self)
        for name, (word, active) in WORDS.items():
            if word[0] and active():
                raise RuntimeError(
                    f"{name}: a rank gave up an in-kernel wait; the step's tokens are discarded and the engine stops"
                )
        return out

    get_output._reads_words = True
    AsyncOutput.get_output = get_output


def _agree(ok):
    """Collective: True on all ranks or on none."""
    from vllm.distributed import get_dcp_group

    t = torch.tensor([bool(ok)], dtype=torch.int32)
    torch.distributed.all_reduce(
        t, op=torch.distributed.ReduceOp.MIN, group=get_dcp_group().cpu_group
    )
    return bool(t)


def _comms(page):
    """Collective. Every rank gets here in the same call, and all take the kernels or none does."""
    if "comms" not in _STATE:
        from vllm.distributed import get_dcp_group, get_tensor_model_parallel_world_size

        dcp, why = get_dcp_group(), None
        a = (dcp.rank_in_group, dcp.cpu_group, dcp.device)
        try:
            from amd_kernels.attention import mla_decode_common as mla
            from amd_kernels.collectives import topk_gather_merge_common as gm

            if not dcp.world_size == get_tensor_model_parallel_world_size() == 8:
                why = "needs TP = DCP = 8"
            why = (
                why
                or mla.q_gather_comm_blocker(
                    *a, "q", q_lora=1536, q_b_rows=2304, heads=96
                )
                or gm.topk_gather_merge_comm_blocker(*a, topk=2048)
            )
            why = why or mla.lse_combine_comm_blocker(
                *a, heads=96, v_head=128, kv_lora=512, max_tokens=MAX_ROWS
            )
            tag = why or modules(page)[-1]
        except (ImportError, AssertionError) as e:  # another amd-kernels version
            why = repr(e)
        if not _agree(why is None):
            LOG.warning(
                "DSA decode kernels not used, stock forward stays: %s",
                why or "another rank cannot",
            )
            _STATE["comms"] = False
        else:
            if not _agree(
                tag in KEPT and not KEPT[tag][2][0]
            ):  # a word left from a failure: the ranks' call counts may differ since, so all start again
                old = torch.get_default_dtype()
                torch.set_default_dtype(torch.float32)
                try:
                    KEPT[tag] = make_comms(*a, page)
                finally:
                    torch.set_default_dtype(old)
            _STATE["comms"], _, word = KEPT[tag]
            _STATE["word"] = word
            WORDS["DSA decode kernels"] = word, _swapped_in
            _install_reader()
            _refill_on_reload()
            LOG.info(
                "DSA decode kernels on, KV pages of %d tokens, waits end after %.0f s",
                page,
                WAIT_S,
            )
    return _STATE["comms"]


_STATE = {}


def _refill_on_reload():
    """MLAAttention's own post-load hook runs at the end of every load and reload, after the last write to the weights. The packed weights are refilled in place
    there, as vLLM's refill_derived does: captured graphs read them by address. One permanent wrapper per process, which calls the newest version of `_refill`."""
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    keep._a0_dsa_refill = _refill
    hook = MLAAttention.process_weights_after_loading
    if getattr(hook, "_refills_dsa", False):
        return

    @functools.wraps(hook)
    def process_weights_after_loading(self):
        hook(self)
        keep._a0_dsa_refill(self)

    process_weights_after_loading._refills_dsa = True
    MLAAttention.process_weights_after_loading = process_weights_after_loading


@torch.inference_mode()
def _refill(layer):
    kept = layer.__dict__.get("_dsa_dec_w")
    if kept is None:
        return
    _, w, owner = kept
    if w and _swapped_in():
        for old, new in zip(w, _pack(owner()), strict=True):
            old.copy_(new)
    else:
        del layer._dsa_dec_w  # no graph uses it, the next eager step makes it again


def _bf16(linear):
    w = getattr(linear, "weight", None)
    return w is not None and w.dtype == torch.bfloat16


def _uk_uv(layer):
    """This rank's W_UK [12, 128, 512] and W_UV [12, 512, 128] in bf16, read out of the layer's own projections with the identity, whatever format they use."""
    if EXACT_W:
        from vllm.model_executor.layers.attention.mla_attention import split_kv_b_proj

        uk, uv = split_kv_b_proj(
            layer.kv_b_proj, torch.bfloat16, 512, layer.num_heads, 128, 128
        )  # [512, heads, 128] each
        return uk.permute(1, 2, 0), uv.transpose(0, 1)
    h, dev = layer.num_heads, layer.kv_b_proj.weight.device
    eye = lambda k, w: torch.eye(k, w, dtype=torch.bfloat16, device=dev)[
        :, None
    ].repeat(1, h, 1)  # noqa: E731
    uk = layer._prepare_mqa_query(eye(128, 192), qrep_decode=False, gather_query=False)
    uk = uk[0] if isinstance(uk, tuple) else uk[..., :512]
    uv = torch.empty(512, h * 128, dtype=torch.bfloat16, device=dev)
    layer._v_up_proj(eye(512, 512), out=uv)
    return uk.transpose(0, 1), uv.view(512, h, 128).transpose(0, 1)


def _pack(self):
    """This layer's packed weights: [qkv_a | wk | wv] in one matrix, q_b, W_UK and W_UV of all 96 heads. Collective."""
    from amd_kernels.attention import mla_decode_common as mla

    from vllm.distributed import get_dcp_group

    ix, (uk, uv) = self.dsa_indexer, _uk_uv(self.mla_attn.mla_attn)
    every = lambda t: get_dcp_group().all_gather(t.contiguous(), dim=0)  # noqa: E731
    return (
        torch.cat(
            [
                self.fused_qkv_a_proj.weight.data,
                ix.wk_index.weight.data,
                ix.wv_index.weight.data,
            ]
        ),
        mla.pack_q_b(self.q_b_proj.weight.data.contiguous()),
        mla.pack_w_uk(every(uk)),
        mla.prepare_w_uv(every(uv)),
    )


def _weights(self):
    """The packed weights, made once per layer, collective. False: not for these kernels; all ranks decide the same."""
    layer = self.mla_attn.mla_attn
    w = layer.__dict__.get("_dsa_dec_w")
    w = w[1] if w is not None and w[0] == EXACT_W else None
    if w is None and not torch.cuda.is_current_stream_capturing():
        ix = self.dsa_indexer
        w = _agree(
            all(
                map(
                    _bf16,
                    (self.fused_qkv_a_proj, self.q_b_proj, ix.wk_index, ix.wv_index),
                )
            )
            and hasattr(ix.k_index_norm, "weight_bf16")
        )
        if w:
            w = _pack(self)
        else:
            LOG.warning_once(
                "DSA decode kernels need bf16 linears on every rank, stock forward stays"
            )
        layer._dsa_dec_w = EXACT_W, w, weakref.ref(self)
    return w


def _plan(self, hidden):
    """(attention metadata, indexer metadata, KV slots, weights, comms) of a step these kernels serve, else None. The same answer on all ranks."""
    ctx = get_forward_context()
    w, ix = self.mla_attn, self.dsa_indexer
    layer = w.mla_attn
    meta = ctx.attn_metadata
    if not isinstance(meta, dict) or not isinstance(ctx.slot_mapping, dict):
        return None
    m, im = meta.get(layer.layer_name), meta.get(ix.k_cache.prefix)
    slots = ctx.slot_mapping.get(layer.layer_name)
    if m is None or im is None or slots is None or m.num_prefills or im.num_prefills:
        return None
    from vllm.config import CUDAGraphMode
    from vllm.distributed.kv_transfer import has_kv_transfer_group

    if has_kv_transfer_group() and ctx.cudagraph_runtime_mode != CUDAGraphMode.FULL:
        return None  # the stock op waits for the connector's layer load
    n, impl, dec = m.num_actual_tokens, layer.impl, im.decode
    if not (
        1 <= n <= MAX_ROWS
        and n <= hidden.shape[0]
        and hidden.dtype == torch.bfloat16
        and (
            self.num_local_heads,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
        )
        == (12, 1536, 512, 128, 64, 128)
        and (ix.index_num_heads, ix.index_head_dim, ix.topk_tokens, ix.use_fp4)
        == (32, 128, 2048, False)
        and ix.dcp_scores is not None
        and n <= ix.dcp_scores.shape[0]
        and im.num_decode_tokens == n
        and im.slot_mapping.numel() <= n
        and dec is not None
        and not dec.requires_padding
        and dec.seq_lens.numel() == n
        and dec.block_table.shape[0] == n
        and impl.dcp_world_size == 8
        and impl.dcp_scores is not None
        and not impl.use_hisparse
        and layer.kv_cache_dtype == "fp8_ds_mla"
        and layer.writes_kv_cache
        and layer.hisparse_cache is None
        and not layer.use_pcp
        and layer.kv_cache is not None
        and layer.kv_cache.numel()
        and layer.kv_cache.shape[1:] == (m.block_size, 656)
        and layer.kv_cache.stride(0) % 656 == layer.kv_cache.stride(0) % 16 == 0
        and ix.k_cache.kv_cache.shape[1]
        == 64  # the indexer has its own pages, slots and table
        and getattr(m, "shardq", None) is None
        and not w.dcp_q_replicate
        and w.rotary_emb is None
        and w.g_proj is not None
        and not hasattr(layer.kv_b_proj, "apply_mla_absorbed_kv_b_lora")
    ):
        LOG.warning_once(
            "DSA decode kernels: this step's layout is not covered, stock forward (rows %d, KV cache %s, page %d)",
            n,
            getattr(layer.kv_cache, "shape", None),
            m.block_size,
        )
        return None
    if "comms" not in _STATE and torch.cuda.is_current_stream_capturing():
        return None
    comms = _comms(m.block_size)
    if comms and not _reader_in_place():  # someone put the stock AsyncOutput back
        return None
    weights = comms and _weights(self)
    return (m, im, slots, weights, comms) if weights else None


def _topk(self, im, q8, weights, n):
    """The stock scorer and select of a decode step (dsa._indexer)."""
    ix, dec, op = self.dsa_indexer, im.decode, self.dsa_indexer.indexer_op
    group = op.dcp_world_size * op._parallel_config.cp_kv_cache_interleave_size
    logits = D.rocm_fp8_paged_mqa_logits(
        q8[:, None],
        ix.k_cache.kv_cache.unsqueeze(-2),
        weights,
        dec.seq_lens,
        dec.block_table,
        dec.schedule_metadata,
        max_model_len=(ix.max_model_len + group - 1)
        // group
        * op._parallel_config.cp_kv_cache_interleave_size,
        cache_layout="NORMAL",
    )
    top, scores = ix.topk_indices_buffer[:n], ix.dcp_scores[:n]
    D.rocm_aiter_ops.indexer_top_k_decode(
        logits,
        1,
        dec.seq_lens.reshape(-1),
        top,
        top.shape[1],
        stable=True,
        values=scores,
    )
    return top, scores


def _fused(self, hidden, plan, skip_o_proj=False):
    from amd_kernels.attention import mla_decode_common as mla

    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    m, im, slots, (w_a, w_qb, w_uk, w_uv), (merge, gather, combine, insert) = plan
    ix, layer, n, total = (
        self.dsa_indexer,
        self.mla_attn.mla_attn,
        m.num_actual_tokens,
        hidden.shape[0],
    )
    hidden = hidden[:n]
    new = lambda *shape, dtype=torch.bfloat16: torch.empty(
        shape, dtype=dtype, device=hidden.device
    )  # noqa: E731

    # not rocm_unquantized_gemm: from 10 rows its result for this width changes from call to call (error 3.8e-3 against 1.7e-3 here)
    row = torch.nn.functional.linear(
        hidden, w_a
    )  # [q 1536 | kv 512 | k_pe 64 | index key 128 | index weights 32]
    q_c, kv_c = new(n, 1536), new(n, 512)
    insert(
        row,
        self.q_a_layernorm.weight.data,
        self.kv_a_layernorm.weight.data,
        self.q_a_layernorm.variance_epsilon,
        q_c,
        kv_c,
        layer.kv_cache.view(torch.uint8),
        slots.flatten()[:n],
    )
    # sent before the indexer: the peers' parts arrive while this rank scores
    q = gather(q_c, w_qb, w_uk)
    index_q = ix.wq_index(q_c)[0].view(n, 32, 128)
    q8, weights = index_qk(
        ix,
        index_q,
        row[:, 2240:2272],
        row[:, 2112:2240],
        ix.k_cache.kv_cache,
        im.slot_mapping,
    )
    top, scores = _topk(self, im, q8, weights, n)

    kv_rows, stride = flat_kv_row_view(layer.kv_cache, m.block_size)
    pages = m._dcp_token_pages
    if pages is None or pages.shape[0] != n:
        pages = m._dcp_token_pages = m.block_table[m.req_id_per_token[:n]]
    csr, ptr = new(n * 2048, dtype=torch.int32), new(n + 1, dtype=torch.int32)
    merge(scores, top, pages, csr, ptr, m.block_size, stride)
    latent, lse = mla.fp8_sparse_mla_decode(
        q, kv_rows.view(torch.uint8), ptr, csr, layer.impl.scale
    )

    gate = self.g_proj(hidden)[0]
    out = new(total, 1536)
    lens = m.decode.seq_lens if m.decode is not None else m.seq_lens[: m.num_decodes]
    combine(
        latent,
        lse,
        w_uv,
        out[:n].view(n, 12, 128),
        lens,
        m.query_start_loc[: m.num_decodes + 1],
        gate,
    )
    if total > n:
        out[n:] = 0
    return out if skip_o_proj else self.o_proj(out)[0]


def _stops_all(f):
    """VLLM reads only rank 0's exception. Any other rank would go on one call behind its peers, and its flags then belong to the wrong call: so its exception sets the word."""

    @functools.wraps(f)
    def run(*a, **k):
        try:
            return f(*a, **k)
        except Exception:
            if _STATE.get("word") is not None:
                _STATE["word"][0] = 1
            raise

    return run


def make_function(original):
    if original.__name__ == "launch":
        return _launch(original)

    @_stops_all
    def forward(self, positions, hidden_states):
        plan = _plan(self, hidden_states)
        return (
            original(self, positions, hidden_states)
            if plan is None
            else _fused(self, hidden_states, plan)
        )

    forward._a0_dsa = True
    return forward


def _launch(original):
    """MlaOpsLayer.launch with the fused kernels up to o_proj's input."""
    from vllm.models.kimi_k3.amd.linear import _apply_attn_res
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import layers as L

    @_stops_all
    def launch(self, step, positions, prefix_sum, block_residual, prefix_delta):
        layer = self.layer
        plan = (
            _plan(layer.self_attn, prefix_sum)
            if isinstance(layer.self_attn, D.KimiK3DSAAttention)
            else None
        )  # the same rows and dtype as the hidden states
        if plan is None:
            return original(
                self, step, positions, prefix_sum, block_residual, prefix_delta
            )
        if self.first:
            self.runner.step_begin()
        hidden = _apply_attn_res(
            prefix_sum,
            block_residual,
            layer.self_attention_res_proj,
            layer.self_attention_res_norm,
            layer.prev_valid_blocks,
            delta=prefix_delta,
            output_norm=layer.input_layernorm,
            quant_key=layer.self_attn.get_input_quant_key(),
        )
        return (
            prefix_sum,
            block_residual,
            L._k2(
                layer,
                self.runner,
                _fused(layer.self_attn, hidden, plan, skip_o_proj=True),
                prefix_sum,
                block_residual,
            ),
        )

    launch._a0_dsa = True
    return launch
