# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Put the routed experts' weights into fast GPU memory at load time.

On MI355X the same expert kernel on the same bytes takes about 7% longer when the
weights sit in some parts of the memory. The parts are large (runs of several
layers) and differ between processes, so they are measured, not computed: time
every layer, fill the free memory with candidate blocks of one layer, time those
too, and copy slow layers into fast blocks. All other blocks go back to the
driver before the KV cache is sized, so no KV memory is lost.

This must run after the quant methods have finished the weights and before anyone
keeps an address of them (kernel states, graphs, handles for other ranks). Such
code calls `addresses_taken`; `place` does nothing after that.

Every rank decides alone, without collectives. `VLLM_KIMI_EXPERT_PLACEMENT=0`
turns it off, `=all` also runs it where another engine reads the same weights (the
specialized decode without the own expert kernel of `akr_moe`). Any failure leaves the
weights where they are.
"""

import os
import statistics
import time

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Move only if the slow group is this much slower than the fast one ...
MIN_GAP = 0.04
# ... and two halves of the samples differ by less than this part of the gap.
MAX_NOISE = 0.2
# Free memory that the candidate blocks never take.
RESERVE = 6 << 30
_ALIGN = 4096
_ROWS, _ROUNDS, _CALLS = 96, 10, 6

_taken: list[str] = []


def addresses_taken(who: str) -> None:
    """Weights must not move any more: `who` keeps their addresses."""
    if who not in _taken:
        _taken.append(who)


def _mode() -> str:
    return os.environ.get("VLLM_KIMI_EXPERT_PLACEMENT", "1").strip().lower()


def enabled() -> bool:
    return _mode() not in ("0", "false", "off", "no")


def two_groups(times: list[float]) -> tuple[float, float]:
    """(median of the fast group, median of the slow group) for the split that
    separates the times best."""
    t = sorted(times)
    n, total = len(t), sum(t)
    best, cut, left = -1.0, 1, 0.0
    for i in range(1, n):
        left += t[i - 1]
        gap = (total - left) / (n - i) - left / i
        if (score := i * (n - i) * gap * gap) > best:
            best, cut = score, i
    return statistics.median(t[:cut]), statistics.median(t[cut:])


def plan(
    layers: list[tuple[float, float]], free: list[tuple[float, float]]
) -> tuple[list[tuple[int, int]], str]:
    """Pairs (layer, free block) to move, the slowest layer into the fastest block,
    and one line that says why. Every time is given twice, from two halves of the
    samples; a block counts as slow or fast only if both agree."""
    both = layers + free
    if len(both) < 2:
        return [], "too few blocks to compare"
    fast, slow = two_groups([(a + b) / 2 for a, b in both])
    gap = slow - fast
    text = f"fast {fast:.1f} us, slow {slow:.1f} us"
    if gap < MIN_GAP * fast:
        return [], f"{text}: no clear difference"
    noise = statistics.median(abs(a - b) for a, b in both)
    if noise > MAX_NOISE * gap:
        return [], f"{text}, noise {noise:.1f} us: too noisy"
    mid = (fast + slow) / 2
    bad = sorted((-sum(t), i) for i, t in enumerate(layers) if min(t) > mid)
    good = sorted((sum(t), i) for i, t in enumerate(free) if max(t) < mid)
    pairs = [(i, j) for (_, i), (_, j) in zip(bad, good)]
    return pairs, f"{text}, {len(bad)} slow layers, {len(good)} fast free blocks"


def layer_bytes(params: list[torch.nn.Parameter]) -> int:
    return sum(-(-p.nbytes // _ALIGN) * _ALIGN for p in params)


def views(block: torch.Tensor, params: list[torch.nn.Parameter]) -> list[torch.Tensor]:
    """Tensors like `params` in the bytes of `block`."""
    out, at = [], 0
    for p in params:
        out.append(block[at : at + p.nbytes].view(p.dtype).view(p.shape))
        at += -(-p.nbytes // _ALIGN) * _ALIGN
    return out


def _fill(block: torch.Tensor, params: list[torch.nn.Parameter]) -> None:
    for n, p in zip(views(block, params), params):
        n.copy_(p.data)


def _uses(t: torch.Tensor) -> int:
    return torch._C._storage_Use_Count(t.untyped_storage()._cdata)


def is_shared(p: torch.nn.Parameter) -> bool:
    """Whether another tensor uses the memory of `p`; it would stay behind."""
    alone = torch.nn.Parameter(torch.empty(1, device=p.device), requires_grad=False)
    return _uses(p) > _uses(alone) or p.untyped_storage().nbytes() != p.nbytes


def move(params: list[torch.nn.Parameter], block: torch.Tensor) -> bool:
    """Copy `params` into `block` and let them point there; False (and nothing
    changed) if a byte differs or somebody else already uses their memory."""
    if any(is_shared(p) for p in params):
        return False
    _fill(block, params)
    new, u8 = views(block, params), torch.uint8
    if not all(torch.equal(n.view(u8), p.data.view(u8)) for n, p in zip(new, params)):
        return False
    for n, p in zip(new, params):
        p.data = n
    return True


class _Probe:
    """Times the routed experts' kernel on the weights of one layer: skewed routing
    of a decode step. Eager only: the kernel keeps a workspace per stream, which must
    not land in the memory pool of a graph."""

    def __init__(self, params: list[torch.nn.Parameter], experts: int, hidden, topk):
        from amd_kernels.moe import latent_moe_common as lib

        dev = params[0].device
        g = torch.Generator(device=dev).manual_seed(7)
        rank = torch.randperm(experts, device=dev, generator=g) + 1
        u = torch.rand(_ROWS, experts, device=dev, generator=g).clamp_min(1e-9)
        ids = (-0.8 * rank.log() - (-u.log()).log()).topk(topk, dim=1).indices
        prob = torch.randn(_ROWS, topk, device=dev, generator=g).softmax(1)
        x = 0.5 * torch.randn(_ROWS, hidden, device=dev, generator=g)
        self.lib, w = lib, lib.moe_weights(*(p.data for p in params))
        self.sort = lib.moe_sort(ids.int().contiguous(), prob, weights=w)
        self.x = lib.quantize_moe_activations(x.to(torch.bfloat16), weights=w)
        self.out = torch.empty(_ROWS, hidden, dtype=torch.bfloat16, device=dev)

    def run(self, w) -> None:
        self.lib.mxfp4_moe_experts(*self.x, w, self.sort, self.out)

    def time(self, tensors: list[list[torch.Tensor]]) -> list[tuple[float, float]]:
        """Microseconds a call on each set of weights, from the even and from the odd
        rounds. Rounds go forward and backward, so a drift hits all sets alike."""
        ws = [self.lib.moe_weights(*t) for t in tensors]
        if not ws:
            return []
        for _ in range(5):
            self.run(ws[0])
        marks: list[list] = [[] for _ in ws]
        for r in range(_ROUNDS):
            order = range(len(ws))
            for i in reversed(order) if r // 2 % 2 else order:
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                self.run(ws[i])  # keeps the queue filled while the timer starts
                a.record()
                for _ in range(_CALLS):
                    self.run(ws[i])
                b.record()
                marks[i].append((a, b))
        torch.accelerator.synchronize()

        def med(m):
            return statistics.median(a.elapsed_time(b) for a, b in m) * 1e3 / _CALLS

        return [(med(m[::2]), med(m[1::2])) for m in marks]


def _show(times: list[tuple[float, float]]) -> str:
    return " ".join(f"{(a + b) / 2:.0f}" for a, b in times)


def _mean(times: list[tuple[float, float]], which: list[int]) -> float:
    return statistics.fmean([sum(times[i]) / 2 for i in which] or [0.0])


@torch.no_grad()
def _place(sets: list[list[torch.nn.Parameter]], probe) -> None:
    start = time.perf_counter()
    dev = sets[0][0].device
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    before = probe.time([[p.data for p in s] for s in sets])
    free0 = torch.accelerator.get_memory_info(dev)[0]
    size = layer_bytes(sets[0])
    blocks = []
    while torch.accelerator.get_memory_info(dev)[0] >= RESERVE + size:
        blocks.append(torch.empty(size, dtype=torch.uint8, device=dev))
        _fill(blocks[-1], sets[0])
    free = probe.time([views(b, sets[0]) for b in blocks])
    pairs, why = plan(before, free)
    moved = [i for i, j in pairs if move(sets[i], blocks[j])]
    rest = [i for i in range(len(sets)) if i not in moved]
    blocks.clear()
    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    after = probe.time([[p.data for p in s] for s in sets]) if pairs else before
    # The card runs 1-2% slower for some seconds after the copies: the layers that
    # did not move show that drift.
    logger.info(
        "Kimi-K3 expert placement: moved %d of %d layers in %.1f s (%s; %d could not "
        "move). Expert kernel: moved layers %.1f -> %.1f us, the others %.1f -> %.1f "
        "us. Free memory %.2f -> %.2f GiB. Free blocks: %s. Layers before: %s. Layers "
        "after: %s",
        len(moved),
        len(sets),
        time.perf_counter() - start,
        why,
        len(pairs) - len(moved),
        _mean(before, moved),
        _mean(after, moved),
        _mean(before, rest),
        _mean(after, rest),
        free0 / 2**30,
        torch.accelerator.get_memory_info(dev)[0] / 2**30,
        _show(free),
        _show(before),
        _show(after),
    )


def place(moes: list) -> None:
    """Move slow expert layers of `moes` (KimiMoE) into fast free memory."""
    from vllm.models.kimi_k3.amd import akr_moe, akr_switch

    if not enabled():
        return
    if _mode() != "all":
        # only the layers that run the own expert kernel, which is also the probe
        moes = [m for m in moes if m._akr_moe] if akr_switch.on("EXPERTS") else []
    if not moes:
        return
    if _taken:
        logger.warning(
            "Kimi-K3 expert placement: skipped, addresses of the weights are already "
            "in use by %s",
            ", ".join(_taken),
        )
        return
    try:
        sets = [akr_moe.expert_params(m.experts) for m in moes]
        if tuple(sets[0][0].shape) not in akr_moe._moe().mxfp4_moe_experts_shapes():
            logger.info("Kimi-K3 expert placement: skipped, no kernel to time them")
            return
        shapes = {tuple((p.shape, p.dtype, p.device) for p in s) for s in sets}
        if len(shapes) != 1 or sets[0][0].device.type != "cuda":
            logger.info("Kimi-K3 expert placement: skipped, layers are not alike")
            return
        probe = _Probe(
            sets[0],
            sets[0][0].shape[0],
            moes[0].moe_hidden_size,
            moes[0].experts.moe_config.experts_per_token,
        )
        _place(sets, probe)
    except Exception:
        # A layer changes its address only after its copy was compared.
        logger.warning("Kimi-K3 expert placement: failed, skipped", exc_info=True)
    finally:
        torch.accelerator.empty_cache()
