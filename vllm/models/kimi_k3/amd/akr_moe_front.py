# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The first kernels of an MoE decode layer (`akr_moe.forward`) in one launch: router,
top-16, expert sort, latent down projection + MXFP4 quant, shared experts.

Split form (4 or 8 TP ranks): each rank multiplies only its own columns of the latent
down projection and the ranks exchange the quantized blocks inside the launch. Every
rank ends with the same codes, scales and expert list as without the split.

Rules of the exchange:
- Every rank launches the same row counts in the same order. The decode steps do; the
  latent all-reduce of the same layer already needs it.
- A late rank only makes its peers wait. The wait has no time limit, like the other
  rank-to-rank kernels of the layer: after a limit the step would go on with wrong
  codes.
- All 224 workgroups of a launch must be on the card at the same time (true without the
  split too). So no other waiting kernel may run beside it: no second process on the
  card, no rank-to-rank kernel on another stream.
- The call number lives in device memory (`Comm.ctr`) and starts at 0 on all ranks in
  `prepare`. If one rank fails between two launches, the numbers no longer agree:
  restart the engine, as for the other rank-to-rank kernels.

Switches (read at load, the two that end in _LOW at every call; a captured graph
keeps the form it was captured with):
- VLLM_KIMI_AKR_MOE_FRONT=0: separate launches, as before.
- VLLM_KIMI_AKR_MOE_SPLIT_DOWN=0: one launch, each rank computes all columns.
- VLLM_KIMI_AKR_MOE_SHARED_DOWN_IN_FRONT=0: the shared down projection stays a
  launch of its own.
- VLLM_KIMI_AKR_MOE_SHARED_DOWN_LOW=0: the same, only at 16 rows or fewer. Inside, it
  saves a launch a layer (4 to 5 us); only split_low.py takes it there.
- VLLM_KIMI_AKR_MOE_FRONT_WIDE=0: 193 to 384 rows (split form only) go back to the
  stock runner.
- VLLM_KIMI_AKR_MOE_FRONT_LOW=0: up to 96 rows run the kernel of split.py again
  (8 ranks; same bits, 1.5 us a launch slower at 17 to 32 rows).
- VLLM_KIMI_AKR_EXPERTS_TN512=0: 256 instead of 512 output columns a group in the
  routed experts.
- VLLM_KIMI_AKR_EXPERTS_DIE_ORDER=0: above 96 rows the routed experts' groups start in
  plain order again. Same bits; by compute die, an expert with more than 16 rows reads
  its weights the second time from L2: -2 us a launch at 126 rows, -6 at 216.
- VLLM_KIMI_AKR_EXPERTS_SCALES2=all|w13|off (default all): the routed experts read the
  weights' block scales in 2 bits, for the gate and up weights (w13) or for all three.
  Same output bits. The stock scales stay for the unfused path, so w13 costs 22 MB and
  all 48 MB a layer and rank: 2.0 and 4.4 GB for 92 layers. A fixed
  --kv-cache-memory-bytes has to go down by that much.
"""

import functools
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MAX_M = 192
WIDE_MAX_M = 384  # the split form
LOW_TILES = 6  # row tiles (96 rows) up to which split_low.py was measured
DIE_ORDER_ROWS = 97  # experts: groups ordered by compute die from here on
LATENT, HIDDEN, SHARED, EXPERTS = 3584, 7168, 768, 896
_OFF = ("0", "false", "off", "no", "none")


def _on(name: str) -> bool:
    return os.environ.get(f"VLLM_KIMI_AKR_{name}", "").strip().lower() not in _OFF


def _kernels():
    from amd_kernels.gemm.bf16_latent_down_mxfp4_quant_k7168_n3584 import (
        host as down,
    )
    from amd_kernels.moe.router_sigmoid_bias_top16_e896_h7168 import host as router

    return down, router


class Comm:
    """One uncached mailbox per rank, mapped on every peer, and this rank's call
    numbers. A collective: every rank, before graph capture."""

    def __init__(self, rank: int, world: int, group, device: torch.device) -> None:
        import torch.distributed as dist
        from amd_kernels.common import hip_runtime as ops

        from vllm.models.kimi_k3.amd.ops.third_party.moe_front import split

        self.rank, self.world = rank, world
        self.ctr = torch.zeros(1024, dtype=torch.int32, device=device)
        self.block, handle = ops.allocate_shared_buffer_and_handle(
            split.box_bytes(world, split.MT_MAX)
        )
        handles: list = [None] * world
        dist.all_gather_object(handles, handle, group=group)
        boxes = [
            self.block if r == rank else ops.open_mem_handle(h)
            for r, h in enumerate(handles)
        ]
        self.rot = [boxes[(rank + d) % world] for d in range(world)]
        self.rot += [0] * (8 - world)
        torch.accelerator.synchronize(device)
        dist.barrier(group=group)


@functools.cache
def _split_kernel(
    tiles: int, xcd_local: bool, world: int, shared_down: bool, low: bool = False
):
    from vllm.models.kimi_k3.amd.ops.third_party.moe_front import split, split_low

    form = split_low if low and xcd_local else split
    return form.compile_front(tiles, 4, int(xcd_local), world, sd=int(shared_down))


def low_on() -> bool:
    """Whether split_low.py takes its rows. Read at every call, so that a hot swap of
    this function changes the kernel."""
    return _on("MOE_FRONT_LOW")


def shared_down_low_on() -> bool:
    """Whether split_low.py runs the shared down projection at 16 rows or fewer too.
    Read at every call, for a hot swap as `low_on`."""
    return _on("MOE_SHARED_DOWN_LOW")


def _launch_split(
    comm, x, w_down, w_router, bias, codes, scales, top_w, top_id, aux, w_shared,
    act, w_shared_down, shared, ws, low,
):  # fmt: skip
    down, router = _kernels()
    m = x.shape[0]
    p = lambda t: 0 if t is None else t.data_ptr()  # noqa: E731
    first = comm.rank * (LATENT // comm.world) * HIDDEN * 2
    partial, count, slabs, flags, sort_ws, shared_slabs = ws
    down._run(
        _split_kernel(
            (m + 15) // 16, down._xcd_local(x.device), comm.world, shared is not None,
            low,
        ),
        p(x), p(w_down) + first, p(codes), p(scales), p(codes), p(partial), p(count),
        p(w_router), p(slabs), p(flags), p(bias), p(top_w), p(top_id), p(sort_ws),
        *(p(aux[k]) for k in (
            "sorted_token_ids", "sorted_weights", "sorted_expert_ids",
            "num_valid_ids", "m_indices", "reverse_sorted",
        )),
        p(w_shared), p(shared_slabs), p(act), p(w_shared_down), p(shared),
        p(comm.ctr), *comm.rot, comm.rank, m, top_w.stride(0), router._bits(1.0),
        router.aux_capacity(m), torch.cuda.current_stream(),
    )  # fmt: skip


class Front:
    def __init__(self, comm: Comm | None, rows: list[int], device) -> None:
        from vllm.models.kimi_k3.amd.ops.third_party.moe_front import frk, split

        _, router = _kernels()
        self.comm = comm
        self.rows = frozenset(rows)
        self.shared_lo = 17  # below: split_low.py only (`shared_down_low_on`)
        self.shared_hi = 0
        if _on("MOE_SHARED_DOWN_IN_FRONT"):
            # 224 groups: 0..rows-1 route tokens, 112 // world exchange, 112 multiply
            self.shared_hi = 112 if comm is None else 112 - 112 // comm.world
        self.wide_shared_hi = 0
        if self.shared_hi and comm is not None:
            self.wide_shared_hi = split.wide_shared_max(comm.world)

        def z(n, dtype=torch.int32):
            return torch.zeros(n, dtype=dtype, device=device)

        top = (max(rows) + 15) // 16
        partial = z(frk.partial_bytes(top, 4), torch.uint8)
        count = z(frk.TILES * frk.CNT_STRIDE, torch.uint8)
        shared_slabs = z(56 * 4 * 2 * top * 1024, torch.uint8)
        # The kernels keep their call tags in these buffers, so a buffer belongs to one
        # kernel: the flags to a tile count and form, the sort workspace to a row count.
        # split_low.py has its own, and so has each of its two forms at 16 rows or
        # fewer, so that a hot swap may go to another kernel and back.
        slabs, flags = {}, {}
        self.ws = {}
        forms = [(m, False, self.shared_down(m)) for m in rows]
        for m in filter(self.low_fits, rows):
            both = m < self.shared_lo and self.shared_hi > 0
            insides = (False, True) if both else (self.shared_down(m),)
            forms += [(m, True, inside) for inside in insides]
        for m, is_low, inside in forms:
            tiles = (m + 15) // 16
            key = (tiles, inside, is_low)
            if key not in flags:
                slabs[key], flags[key] = z(4 * 16 * tiles * EXPERTS), z(512)
            self.ws[m, is_low, inside] = (
                partial,
                count,
                slabs[key],
                flags[key],
                z(router.WORKSPACE_WORDS if m <= MAX_M else split.WIDE_WORKSPACE),
                shared_slabs,
            )

    def low_fits(self, m: int) -> bool:
        return self.comm is not None and self.comm.world == 8 and m <= 16 * LOW_TILES

    def shared_down(self, m: int, low: bool = False) -> bool:
        if m > MAX_M:
            return m <= self.wide_shared_hi
        if m < self.shared_lo:
            return low and self.shared_hi > 0 and shared_down_low_on()
        return self.shared_lo <= m <= self.shared_hi

    def __call__(self, moe, x: torch.Tensor, aux: dict):
        """(codes, scales, shared experts' output [m, hidden])"""
        m, dev = x.shape[0], x.device
        gate, shared = moe.gate, moe.shared_experts
        w_down = moe.experts.routed_input_transform.weight.data
        low = self.low_fits(m) and low_on()
        inside = self.shared_down(m, low)

        def new(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, dtype=dtype, device=dev)

        codes = new(m, LATENT // 2, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        scales = new(m, LATENT // 32, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        top_w, top_id = new(m, 16, dtype=torch.float32), new(m, 16, dtype=torch.int32)
        act = new((m + 15) // 16 * 16 if inside else m, SHARED)
        out = new(m, HIDDEN) if inside else None
        head = (
            x, w_down, gate.weight.data, gate.e_score_correction_bias.data, codes,
            scales, top_w, top_id, aux, shared.gate_up_proj.weight.data, act,
        )  # fmt: skip
        w_out = shared.down_proj.weight.data
        if self.comm is not None:
            _launch_split(self.comm, *head, w_out, out, self.ws[m, low, inside], low)
        elif inside:
            from vllm.models.kimi_k3.amd.ops.third_party.moe_front import fsh

            fsh.launch(*head, w_out, out, self.ws[m, False, inside])
        else:
            from vllm.models.kimi_k3.amd.ops.third_party.moe_front import frh

            frh.launch(*head, self.ws[m, False, inside])
        return codes, scales, out if inside else shared.down_proj(act)[0]


front: Front | None = None


def takes(m: int) -> bool:
    return front is not None and m in front.rows


def _reason(moe) -> str | None:
    """Config-level reasons only: every rank gets the same answer."""
    st = moe._akr_state
    if not (st.router_ok and st.down_ok):
        return "needs the router and down-projection kernels"
    shared = moe.shared_experts
    tp = shared.down_proj.tp_size
    want = {
        "router": (moe.gate.weight, (EXPERTS, HIDDEN)),
        "latent down": (
            moe.experts.routed_input_transform.weight,
            (LATENT, HIDDEN),
        ),
        "shared gate_up": (shared.gate_up_proj.weight, (2 * SHARED, HIDDEN)),
        "shared down": (shared.down_proj.weight, (HIDDEN, SHARED)),
    }
    for name, (w, shape) in want.items():
        if tuple(w.shape) != shape or w.dtype != torch.bfloat16:
            return f"MoE front: {name} weight {tuple(w.shape)} {w.dtype} (tp {tp})"
    return None


def prepare(moes: list, rows: list[int], aux_of) -> None:
    """After `akr_moe.prepare`: mailboxes, work buffers and one launch per row count, so
    that nothing is allocated or compiled inside a graph capture. A TP collective."""
    global front
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.models.kimi_k3.amd import akr_config

    if front is not None or not moes or not _on("MOE_FRONT"):
        return
    why = next((r for r in map(_reason, moes) if r is not None), None)
    if akr_config.unsupported_reason("moe", why):
        return
    tp = get_tp_group()
    dev = moes[0].gate.weight.device
    comm = None
    if _on("MOE_SPLIT_DOWN") and tp.world_size in (4, 8):
        comm = Comm(tp.rank_in_group, tp.world_size, tp.cpu_group, dev)
    wide = comm is not None and _on("MOE_FRONT_WIDE")
    top = WIDE_MAX_M if wide else MAX_M
    rows = sorted({m for m in rows if 1 <= m <= top})
    if rows[-1] > MAX_M:
        from amd_kernels.moe.mxfp4_h3584_i3072_e896_top16 import host as experts

        # sizes the experts' work buffers and their check; the kernels take any count
        experts.MAX_M = WIDE_MAX_M
        experts._WORK.clear()  # nothing is captured yet
    with torch.inference_mode():
        new = Front(comm, rows, dev)
        for m in rows:
            x = torch.zeros(m, HIDDEN, dtype=torch.bfloat16, device=dev)
            new(moes[0], x, aux_of(moes[0], m))
        torch.accelerator.synchronize()
    front = new
    logger.info(
        "Kimi-K3 MoE front: one launch, latent down projection %s, shared down "
        "projection inside at %d..%d rows, %d row counts up to %d",
        f"split over {comm.world} ranks" if comm is not None else "on every rank",
        1 if new.shared_down(1, new.low_fits(1) and low_on()) else new.shared_lo,
        new.shared_hi,
        len(rows),
        rows[-1],
    )


def routed_experts(lib, *args, **kwargs):
    """`lib.mxfp4_moe_experts` with 512 output columns a workgroup."""
    if not _on("EXPERTS_TN512") or not _on("MOE_FRONT"):
        return lib.mxfp4_moe_experts(*args, **kwargs)
    from amd_kernels.moe.mxfp4_h3584_i3072_e896_top16 import fused, host

    compile_fused = fused.compile_fused
    if args[0].shape[0] >= DIE_ORDER_ROWS and _on("EXPERTS_DIE_ORDER"):
        from vllm.models.kimi_k3.amd.ops.third_party.moe_front import experts_die_order

        compile_fused = experts_die_order.compile_fused
        logger.info_once(
            "Kimi-K3 routed experts: groups ordered by compute die from %d rows",
            DIE_ORDER_ROWS,
        )
    original = host.compile_fused
    host.compile_fused = functools.partial(compile_fused, tn2=512)
    try:
        return lib.mxfp4_moe_experts(*args, **kwargs)
    finally:
        host.compile_fused = original


def pack_scales(weights) -> None:
    """Give one layer's expert weights a second copy of their block scales in 2 bits (no
    loss), which the decode kernel reads instead: 4% fewer bytes a launch. Runs at load,
    before the KV cache is sized and before graph capture."""
    mode = os.environ.get("VLLM_KIMI_AKR_EXPERTS_SCALES2", "all").strip().lower()
    if mode in ("", *_OFF):
        return
    if mode not in ("w13", "all"):
        raise ValueError(
            f"VLLM_KIMI_AKR_EXPERTS_SCALES2={mode!r}: expected off, w13 or all"
        )
    if not hasattr(weights, "pack_scales"):
        logger.warning_once(
            "Kimi-K3 routed experts: this amd-kernels has no 2-bit block scales"
        )
        return
    if not weights.pack_scales(down=mode == "all"):
        logger.warning(
            "Kimi-K3 routed experts: a weight row spans more than 3 exponents, this "
            "layer keeps 8-bit block scales"
        )
        return
    logger.info_once("Kimi-K3 routed experts: weight block scales in 2 bits (%s)", mode)
