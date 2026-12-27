# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""Kimi K3.1 latent MoE layer for steps of 1..192 rows at TP8 on MI355X, on the amd-kernels chain. Port of vLLM PR #69172 (akr_moe.py, branch
k31-amd-tracking) to a hot patch; kernels: Inferact/amd-kernels.
  router + top-16 + sort (1 launch), down_proj + MXFP4 quant (1), gemm1 + gemm2 (1), latent all-reduce + slot sum + norm + up_proj (1, 8 ranks; above
  64 rows the slot sum is its own launch). Shared experts: stock kernels on the aux stream, from the end of the router on.
  Up to 112 rows router and down_proj run side by side on half the GPU each (down_proj: the kernel's source with K in 2 slices instead of 4).
Target: python:vllm.models.kimi_k3.amd.linear:KimiMoE.forward. More rows, other shapes, other GPUs, FP8 weights a kernel does not take: stock code.
The 8-rank launch has a deadline (WAIT_S): when a peer never arrives the step fails and the engine stops, read from one word of shared host memory (no cost per step)."""

import contextlib
import ctypes
import functools
import hashlib
import importlib.util
import mmap
import os
import sys
import tempfile

import numpy as np
import torch

import vllm.models.kimi_k3.amd.latent_moe_runner as keep  # holds what must outlive a swap: communicator, sort tensors
from vllm.logger import init_logger

log = init_logger("vllm.a4_moe_dec")
WAIT_S = 60.0  # longer than any host stall or kernel build on one rank
MAX_M, SIDE_M, FOLD_M, TOPK, HIDDEN, LATENT = 192, 112, 64, 16, 7168, 3584
P = keep.__dict__.setdefault("_a4_dec", {})  # shared with a6's p_ares.py ("defer")
for _k, _v in (("tail4", None), ("aux", {}), ("ran4", set())):
    P.setdefault(_k, _v)


def _lib():
    from amd_kernels.gemm import bf16_common
    from amd_kernels.moe import latent_moe_common

    return latent_moe_common, bf16_common


def _tp():
    from vllm.distributed.parallel_state import get_tp_group

    return get_tp_group()


def _same_on_all_ranks(ok):
    """Every rank must take the same path: the tail kernel waits for its peers."""
    t = torch.tensor([int(ok)])
    torch.distributed.all_reduce(
        t, op=torch.distributed.ReduceOp.MIN, group=_tp().cpu_group
    )
    return bool(t.item())


def _expert_weights(moe):
    r = moe.experts.routed_experts
    w13, w2 = getattr(r, "w13_weight", None), getattr(r, "w2_weight", None)
    w13, w2 = (
        r.w13_weight_packed if w13 is None else w13,
        r.w2_weight_packed if w2 is None else w2,
    )
    return w13.data, r.w13_weight_scale.data, w2.data, r.w2_weight_scale.data


def _operands(moe):
    t = moe.experts.routed_output_transform
    return (
        moe.gate.weight.data,
        moe.gate.e_score_correction_bias.data,
        moe.routed_expert_down_proj.weight.data,
        t.norm.weight.data,
        t.up_proj.weight.data,
        *_expert_weights(moe),
    )


def _refusal(moe):
    """Why this layer cannot run the chain (None: it can). Meaning of the layer, not its speed."""
    r = moe.experts
    ro, act, c = r.router, getattr(moe.shared_experts, "act_fn", None), r.moe_config
    checks = [
        (
            getattr(r, "_tail_shardable", False)
            and r._up_proj_preshard
            and not r._fused_output_is_reduced,
            "no sharded up_proj",
        ),
        (
            moe.moe_hidden_size == LATENT and moe.gate.weight.shape == (896, HIDDEN),
            "other shapes",
        ),
        (moe.latent_moe_use_norm, "no latent norm"),
        (
            ro.scoring_func == "sigmoid"
            and ro.renormalize
            and ro.routed_scaling_factor == 1.0
            and ro.top_k == TOPK,
            "other routing",
        ),
        (
            ro.num_expert_group == ro.topk_group == 1 and ro.eplb_state is None,
            "grouped routing or EPLB",
        ),
        (
            (getattr(act, "beta", None), getattr(act, "linear_beta", None))
            == (4.0, 25.0),
            "other SiTU constants",
        ),
        (
            c.tp_size == 8
            and c.ep_size == 1
            and not c.is_sequence_parallel
            and not c.is_lora_enabled,
            "needs plain TP8",
        ),
    ]
    return next((why for ok, why in checks if not ok), None)


class _State:
    pass


def _build(moe):
    """Views of the layer's weights plus which kernels take them; False: the layer stays on the stock code. Collective."""
    why, s = None, _State()
    try:
        lib, gl = _lib()
        why = _refusal(moe) if lib.available() else "needs gfx950 with FlyDSL"
        if why is None:
            ops = _operands(moe)
            s.ptrs, (s.gate, s.bias, s.down, s.norm, s.up) = (
                [t.data_ptr() for t in ops],
                ops[:5],
            )
            why = lib.moe_weights_blocker(*ops[5:])
        if why is None:
            s.w = lib.moe_weights(*ops[5:])
            s.eps = float(moe.experts.routed_output_transform.norm.variance_epsilon)
            s.router = (
                s.gate.dtype == torch.bfloat16
                and lib.router_sigmoid_bias_topk_weight_blocker(
                    s.gate, s.bias, topk=TOPK
                )
                is None
            )
            s.quant = (
                s.down.dtype == torch.bfloat16
                and gl.bf16_latent_down_mxfp4_quant_weight_reason(s.down, None) is None
            )
    except (ImportError, AttributeError) as e:
        why = repr(e)
    if not _same_on_all_ranks(why is None):
        log.warning(
            "a4 MoE decode chain off for layer %s: %s",
            moe.layer_idx,
            why or "a peer rank refused",
        )
        return False
    s.router, s.quant = _same_on_all_ranks(s.router), _same_on_all_ranks(s.quant)
    if P["tail4"] is None:  # collective
        tp, c = _tp(), None
        try:
            why = lib.latent_tail_comm_blocker(
                tp.rank_in_group,
                tp.cpu_group,
                s.up.device,
                up_rows=HIDDEN // 8,
                latent=LATENT,
            )
            host = None if why else _tail_host()
        except (
            ImportError,
            AssertionError,
            AttributeError,
        ) as e:  # another amd-kernels version
            why = repr(e)
        if _same_on_all_ranks(why is None):
            c = host.LatentTailComm(tp.rank_in_group, tp.cpu_group, s.up.device)
            why = _add_shared_word(c, tp)
            if why is not None:  # agreed by all ranks
                c.close()
        P["tail4"] = (
            c if why is None and c is not None else why or "a peer rank refused"
        )
        if why is None and c is not None:
            _install_reader()
    s.comm = P["tail4"]
    s.tail = not isinstance(s.comm, str)
    log.info_once(
        "a4 MoE decode chain on: router %s, down+quant %s, latent tail %s",
        s.router,
        s.quant,
        s.tail or P["tail4"],
    )
    return s


FIRST = [
    True
]  # no eager call yet since this swap (the file is executed anew at each swap)


def _state(moe):
    if FIRST[0] and not torch.cuda.is_current_stream_capturing():
        FIRST[0], c = False, P["tail4"]
        if (
            c is not None
            and not isinstance(c, str)
            and not _same_on_all_ranks(c.word[0] == 0)
        ):
            P["tail4"] = (
                None  # an earlier swap failed on some rank: the ranks' call counts may differ, so start with a new communicator
            )
    s = moe.__dict__.get("_a4_dec4_state")
    if torch.cuda.is_current_stream_capturing():
        return s or None
    if s is None or (
        s
        and (
            s.comm is not P["tail4"] or s.ptrs != [t.data_ptr() for t in _operands(moe)]
        )
    ):  # first call, new weights or communicator
        s = moe.__dict__["_a4_dec4_state"] = _build(moe)
    return s or None


def _module(near, tag, src):
    """`src` as a new module in the package of `near` (relative imports work; the name holds the hash of the source)."""
    name = f"{near.__name__.rsplit('.', 1)[0]}.{tag}_{hashlib.sha1(src.encode()).hexdigest()[:8]}"
    if name not in sys.modules:
        path = os.path.join(tempfile.mkdtemp(prefix="a4-moe-"), "m.py")
        with open(path, "w") as f:
            f.write(src)
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = m = importlib.util.module_from_spec(spec)
        setattr(sys.modules[name.rsplit(".", 1)[0]], name.rsplit(".", 1)[1], m)
        spec.loader.exec_module(m)
    return sys.modules[name]


def _swap(mod, reps):
    with open(mod.__file__) as f:
        s = f.read()
    for a, b in reps:
        assert s.count(a) == 1, (s.count(a), a[:90])
        s = s.replace(a, b)
    return s


@functools.cache
def _down2():
    """amd-kernels' down_proj + quant kernel with K in 2 slices instead of 4: 112 workgroups. Each of a tile's two workgroups quantizes two column blocks."""
    from amd_kernels.gemm.bf16_latent_down_mxfp4_quant_k7168_n3584 import kernel

    return _module(
        kernel,
        "kernel_a4",
        _swap(
            kernel,
            [
                ("and KS == 4 and", "and KS in (2, 4) and"),
                ("        cb = kz // 2\n", ""),
                ("        def epilogue():\n", "        def epilogue(cb):\n"),
                (
                    "            epilogue()\n",
                    "            for c_ in range_constexpr(4 // KS):\n                epilogue(kz // 2 if KS == 4 else fx.Int32(c_))\n",
                ),
            ],
        ),
    )


GIVE_UP = """
{i}    polls = polls + 1
{i}    if (polls & 63) == 0:
{i}        now = _now()
{i}        t0 = (polls == 64).select(now, t0)
{i}        stop = ((flag_load(mine + BUF_BYTES) != 0) | (now - t0 > fx.Int64(WAIT_TICKS))).select(fx.Int32(1), fx.Int32(0))
{i}if stop != 0:
{i}    for d_ in range_constexpr(WORLD):
{i}        flag_store(bs[d_] + BUF_BYTES, fx.Int32(1))
{i}    flag_store(arg_ts, fx.Int32(1))
{i}    fx.rocdl.s_waitcnt(vmcnt=0)
"""
# the asm holds the value in place: without it the compiler may move the load behind the barrier
EPOCH = """            e = fx.Int32(llvm.inline_asm(T.i32, [fx.as_ir_value(fx.Int32(fx.rocdl.readfirstlane(T.i32, epoch(rb))))], "s_mov_b32 $0, $1", "=s,s", has_side_effects=True))
            fx.gpu.barrier()
"""
START = "polls, t0, stop = fx.Int32(0), fx.Int64(0), fx.Int32(0)\n"


@functools.cache
def _tail_host(wait_s=WAIT_S, extra=()):
    """amd-kernels' latent tail with a deadline on both waits (a6's pattern). A rank that gives up, or sees that another one did, sets a sticky alarm word at
    all eight ranks and one in host memory before it sends anything else; the sum of squares it owns becomes NaN, so the rows it could not reduce are NaN everywhere.
    Also closes a race of the original: every wave of an all-reduce workgroup reads the epoch, wave 0 advances it at its end. A sender wave that starts late
    could read the next epoch and announce data that is not there yet. Now no wave goes on before all have read it. `extra`: replacements for tests."""
    from amd_kernels.moe.allreduce_latent_rmsnorm_up_proj_h3584_n896_ranks8 import (
        host,
        tail_kernel,
    )

    def spin(ind, cond):
        old = f"{ind}if {cond}:\n{ind}    spin_load(mine + F1 + (fx.Int64(row) * WORLD + fx.Int64(lane)) * 4, e)\n"
        i = ind + "    "
        return old, (
            f"{ind}if {cond}:\n{i}flag = flag_load(mine + F1 + (fx.Int64(row) * WORLD + fx.Int64(lane)) * 4)\n{i}while ((flag - e) < 0) & (stop == 0):\n"
            f"{i}    flag = flag_load(mine + F1 + (fx.Int64(row) * WORLD + fx.Int64(lane)) * 4)"
            + GIVE_UP.format(i=i)
        )

    i20, i24 = " " * 20, " " * 24
    peers = f"{i24}flag_store(sel8(lane, bs) + F1 + (fx.Int64(row) * WORLD + fx.Int64(i32_me)) * 4, e)\n"
    old, new = spin(i20, "(lane < WORLD) & (lane != i32_me) & wrow")
    head, body = old.split("\n", 1)
    k = _swap(
        tail_kernel,
        [
            ("            e = epoch(rb)\n", EPOCH),
            spin(i20, "(lane < WORLD) & wrow"),
            (
                head + "\n" + peers + body,
                new.replace(head + "\n", head + "\n" + peers, 1),
            ),
            (
                "            if rb < i32_nrb:\n",
                "            " + START + "            if rb < i32_nrb:\n",
            ),
            (
                "                ssq = wave_sum_lane63(ssq)\n",
                "                ssq = wave_sum_lane63((stop != 0).select(fx.Float32(float('nan')), ssq))\n",
            ),
            (
                "                        miss = poll_f2()\n                        while miss != 0:\n",
                "                        miss = poll_f2()\n                        "
                + START
                + "                        while (miss != 0) & (stop == 0):\n",
            ),
            (
                '                            llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)\n                            miss = poll_f2()\n',
                '                            llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)\n                            miss = poll_f2()'
                + GIVE_UP.format(i=i24),
            ),
            ("sel8, spin_load,", "sel8, spin_load, flag_load,"),
            ('name = f"latent_tail_h3584', 'name = f"latent_tail_deadline_h3584'),
            (
                "def _lds_ptr(",
                f"""WAIT_TICKS = {int(wait_s * 1e8)}  # s_memrealtime runs at 100 MHz


def _now():
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def _lds_ptr(""",
            ),
        ],
    )
    for a, b in extra:
        assert k.count(a) == 1, a
        k = k.replace(a, b)
    kernel = _module(tail_kernel, "tail_kernel_a4", k)
    return _module(
        host,
        "host_a4",
        _swap(
            host,
            [
                (
                    "from . import tail_kernel as T",
                    f"from . import {kernel.__name__.rsplit('.', 1)[1]} as T",
                ),
                (
                    "allocate_shared_buffer_and_handle(T.BUF_BYTES)",
                    "allocate_shared_buffer_and_handle(T.BUF_BYTES + 4096)",
                ),
                (
                    "        self.buf_table =",
                    "        from .ipc import as_tensor\n        self.alarm = as_tensor(ptr + T.BUF_BYTES, 16, device).view(torch.int32)\n        self.alarm.zero_()\n        self.buf_table =",
                ),
                (
                    "        ts = 0 if self.ts is None else self.ts.data_ptr()\n",
                    "        ts = self.host_alarm\n",
                ),
                ("rb, bool(ts), groups", "rb, False, groups"),
                ('NAME = "moe/', f'NAME = "{os.urandom(3).hex()}/moe/'),
            ],
        ),
    )


@functools.cache
def _down2_kernel(mt):
    return _down2().compile_bf16_latent_down_mxfp4_quant_k7168_n3584(mt, 2, 0, 0, 0)


def _down2_quant(x, w):
    from amd_kernels.gemm.bf16_latent_down_mxfp4_quant_k7168_n3584 import host

    m, st = x.shape[0], torch.cuda.current_stream()
    codes = torch.empty(m, LATENT // 2, dtype=torch.uint8, device=x.device).view(
        torch.float4_e2m1fn_x2
    )
    scales = torch.empty(m, LATENT // 32, dtype=torch.uint8, device=x.device).view(
        torch.float8_e8m0fnu
    )
    part, cnt = host._workspace(x.device, (st.cuda_stream, "ks2"))
    host._run(
        _down2_kernel((m + 15) // 16),
        x.data_ptr(),
        w.data_ptr(),
        codes.data_ptr(),
        scales.data_ptr(),
        codes.data_ptr(),
        part.data_ptr(),
        cnt.data_ptr(),
        m,
        st,
    )
    return codes, scales


@contextlib.contextmanager
def _set(table, key, value):
    old = table.get(key)
    table[key] = value
    try:
        yield
    finally:
        if old is None:
            del table[key]
        else:
            table[key] = old


def _route(moe, s, x):
    lib, _ = _lib()
    runner, m = moe.experts, x.shape[0]
    if s.router:
        aux = P["aux"].get((x.device.index, m))
        if aux is None:
            aux = P["aux"][x.device.index, m] = lib.router_aux(
                s.gate, m, x.device, topk=TOPK, zero_moe_buf=False
            )
        lib.router_sigmoid_bias_topk(
            x, s.gate, s.bias, 1.0, topk=TOPK, shuffled=False, aux=aux
        )
        return lib.moe_sort_from_aux(aux, weights=s.w)
    w, ids = runner.router.select_experts(
        hidden_states=x,
        router_logits=moe.gate(x)[0],
        topk_indices_dtype=runner._quant_method.topk_indices_dtype,
    )
    return lib.moe_sort(ids, w, weights=s.w)


def _down(moe, s, x):
    from amd_kernels.gemm.bf16_latent_down_mxfp4_quant_k7168_n3584 import host

    lib, gl = _lib()
    if s.quant:  # its same-XCC exchange counts on an otherwise idle GPU; the shared experts may run beside it
        with _set(host._XCD_LOCAL, x.device.index, False):
            return gl.bf16_latent_down_mxfp4_quant(x, s.down, shuffled=False)
    y = moe.routed_expert_down_proj(x)
    return lib.quantize_moe_activations(
        (y[0] if isinstance(y, tuple) else y).contiguous(), weights=s.w
    )


def _chain(moe, s, x):
    from amd_kernels.moe.router_sigmoid_bias_top16_e896_h7168 import host as rh

    lib, _ = _lib()
    runner, m, cur, aux = (
        moe.experts,
        x.shape[0],
        torch.cuda.current_stream(),
        moe.experts._shared_experts._stream,
    )
    fold = s.tail and m <= FOLD_M
    start, routed, done = moe.__dict__.setdefault(
        "_a4_ev3", [torch.cuda.Event() for _ in range(3)]
    )
    # Both kernels wait inside for their own workgroups, so all of them must fit on the GPU together: 112 + 112 workgroups, 28 of the 32 CUs of
    # every XCC. The router cannot be cut that small above 112 rows.
    if aux is None:
        sort = _route(moe, s, x)
        q = _down(moe, s, x)
        shared = moe.shared_experts(x)
    elif s.router and s.quant and m <= SIDE_M:
        start.record(cur)
        q = _down2_quant(x, s.down)
        with torch.cuda.stream(aux):
            start.wait(aux)
            with _set(rh.CONFIG_BY_MT, (m + 15) // 16, (8, 4, 1)):
                sort = _route(moe, s, x)
            routed.record(aux)
            shared = moe.shared_experts(x)
            done.record(aux)
        routed.wait(cur)
    else:
        sort = _route(moe, s, x)
        start.record(cur)
        q = _down(moe, s, x)
        with torch.cuda.stream(aux):
            start.wait(aux)
            shared = moe.shared_experts(x)
            done.record(aux)
    y = lib.mxfp4_moe_experts(*q, s.w, sort, reduce=not fold)
    if (
        aux is not None
    ):  # joined before the 8-rank kernel: nothing else may hold compute units while it waits for its peers
        done.wait(cur)
    if not s.tail:
        return runner._shard_up_proj_tail(y, shared, None)
    c = s.comm
    mine = shared.narrow(1, c.rank * (HIDDEN // 8), HIDDEN // 8)
    if fold:
        c._launch(
            y, s.norm, s.up, mine, mine, s.eps, reverse_sorted=sort.reverse_sorted
        )
    else:
        c._launch(y, s.norm, s.up, mine, mine, s.eps)
    if P.get("defer"):  # p_ares_dec.py: the next layer's AttnRes kernel sums the ranks
        shared._a4_partial = True
        return shared
    return runner._maybe_reduce_final_output(shared, None, output_is_reduced=False)


def _swapped_in():
    from vllm.models.kimi_k3.amd import linear

    return hasattr(linear.KimiMoE.forward, "_a4_moe")


def _add_shared_word(c, tp):
    """`c.word` (numpy view) and `c.host_alarm` (device address): one int32 in host memory that all eight worker processes and their GPUs see. Returns None or
    why it failed, the same decision on every rank."""
    box, why = [None], None
    try:
        if tp.rank_in_group == 0:
            fd, box[0] = tempfile.mkstemp(prefix="vllm-moe-alarm-", dir="/dev/shm")
            os.ftruncate(fd, mmap.PAGESIZE)
            os.close(fd)
    except OSError as e:
        why = repr(e)
    torch.distributed.broadcast_object_list(
        box,
        src=min(torch.distributed.get_process_group_ranks(tp.cpu_group)),
        group=tp.cpu_group,
        device="cpu",
    )
    try:
        from amd_kernels.common.hip_runtime import load_hip_runtime

        with open(box[0], "r+b") as f:
            c.word = np.frombuffer(mmap.mmap(f.fileno(), mmap.PAGESIZE), dtype=np.int32)
        P.setdefault("words", []).append(
            c.word
        )  # never unmapped: the page stays registered with the GPUs, also when a new communicator replaces this one
        hip, dev = load_hip_runtime(), ctypes.c_void_p()
        hip.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        hip.hipHostGetDevicePointer.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        rc = hip.hipHostRegister(
            c.word.ctypes.data, mmap.PAGESIZE, 2
        ) or hip.hipHostGetDevicePointer(
            ctypes.byref(dev), c.word.ctypes.data, 0
        )  # 2: mapped
        c.host_alarm = dev.value
        why = why or (f"hipHostRegister: {rc}" if rc else None)
    except (OSError, TypeError, ValueError, AttributeError) as e:
        why = why or repr(e)
    ok = _same_on_all_ranks(why is None)  # everyone has opened the file by now
    if tp.rank_in_group == 0 and box[0]:
        os.unlink(box[0])
    return None if ok else why or "a peer rank could not map the alarm word"


def _install_reader():
    """get_output looks at one word of host memory (no launch, no copy, no event) behind the step's tokens and raises: a failed step, on which the engine
    stops all workers. Installed once per process; inert when this file is swapped out."""
    from vllm.v1.worker.gpu.async_utils import AsyncOutput

    if P.get("reader3"):
        return
    P["reader3"], stock = True, AsyncOutput.get_output

    @functools.wraps(stock)
    def get_output(self):
        out = stock(self)
        if getattr(P["tail4"], "word", (0,))[0] and _swapped_in():
            raise RuntimeError(
                "the MoE all-reduce gave up waiting for a rank; the step's tokens are discarded and the engine stops"
            )
        return out

    AsyncOutput.get_output = get_output


def make_function(original):
    def forward(self, hidden_states):
        if not (
            hidden_states.dim() == 2
            and 1 <= hidden_states.shape[0] <= MAX_M
            and hidden_states.dtype == torch.bfloat16
            and self.tp_size == 8
            and hidden_states.shape[1] == HIDDEN
        ):
            return original(self, hidden_states)
        s = _state(self)
        if s is None:
            return original(self, hidden_states)
        # the kernels keep buffers per stream and row count: make them in an eager call, never inside a capture
        key = (torch.cuda.current_stream().cuda_stream, hidden_states.shape[0])
        if torch.cuda.is_current_stream_capturing():
            if key not in P["ran4"]:
                log.warning_once(
                    "a4 MoE decode chain: graph of %d rows captured without an eager run before it (VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=1?): stock MoE",
                    key[1],
                )
                return original(self, hidden_states)
        try:
            out = _chain(self, s, hidden_states.contiguous())
            P["ran4"].add(key)
            return out
        except Exception:  # this rank may have missed a launch its peers made: vLLM would go on when it is not rank 0, with call counts that differ
            if s.tail:
                s.comm.word[0] = 1
            raise

    forward._a4_moe = True
    return forward
