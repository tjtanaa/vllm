# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The cached KV fetched ahead by the copy engines must equal the gather that it
replaces, in graph replays whose contexts change every step."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.utils import multi_gpu_test
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="The copy engines are driven through ROCr"
)

SPARSE, KDA, ROWS, BYTES = 4, 3, 60000, 656


class _Group:
    def __init__(self, world):
        self.world, self.calls = world, 0

    def all_gather(self, x, dim=0):
        self.calls += 1
        out = torch.empty(self.world, *x.shape, dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x.contiguous())
        return out.flatten(0, 1)


def _worker(rank: int, world: int, port: int) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    from vllm import forward_context
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.models.kimi_k3.amd.ops.early_kv import EarlyKV
    from vllm.models.kimi_k3.amd.ops.sp_collectives import SPCollectives

    tp = SimpleNamespace(
        world_size=world,
        rank_in_group=rank,
        device_group=dist.group.WORLD,
        cpu_group=dist.new_group(backend="gloo"),
    )
    comm = SPCollectives(dist.group.WORLD.group_name, rank, world, 64 * world, dev)
    kv = EarlyKV(tp, dev, 40000 * BYTES)
    group = _Group(world)
    gen = torch.Generator(device=dev).manual_seed(rank)
    caches = [
        torch.randint(0, 256, (ROWS, BYTES), dtype=torch.uint8, device=dev)
        for _ in range(SPARSE)
    ]
    own = torch.ones(64, 7168, device=dev, dtype=torch.bfloat16)
    step = SimpleNamespace(ctx=object(), md=None, got=[], want=[], served=0)
    forward_context.get_forward_context = lambda: step.ctx  # type: ignore[assignment]

    def sparse(d):
        """The eager part of sparse layer d: store the new rows, then gather."""
        if step.md is None:
            return
        md, cache = step.md, caches[d]
        cache[md.new] = torch.randint(
            0, 256, (len(md.new), BYTES), dtype=torch.uint8, device=dev, generator=gen
        )
        want = group.all_gather(cache.index_select(0, md.slots))
        got = kv.gather(cache, 64, md, md.slots, md.total, group)
        step.served += got is not None
        if got is not None:
            step.got.append(got.clone())
            step.want.append(want)

    # An eager forward first, as in the server's warm-up: it makes the buffers.
    kv.begin(replay=False)
    comm.ag_rows(own, "x", 64)
    kv.fire()
    graph = BreakableCUDAGraphCapture()
    with torch.cuda.stream(torch.cuda.Stream(dev)), graph:
        kv.begin(replay=True)
        parts = kv.parts

        def at_replay():
            if BreakableCUDAGraphCapture.current() is None:
                kv.start(parts, sum(map(len, parts)))

        graph.add_eager(at_replay)
        for d in range(SPARSE):
            for _ in range(KDA):
                comm.ag_rows(own, "x", 64)
                kv.fire()
            kv.sparse_layer()
            graph.add_eager(lambda d=d: sparse(d))
        own.mul(2)

    def metadata(seq_lens, query_lens):
        """Rank-local rows; every context lies at its own place in the cache."""
        rows = [-(-n // world) for n in seq_lens]
        perm = torch.randperm(ROWS, generator=torch.Generator().manual_seed(sum(rows)))
        slots, new, o = perm[: sum(rows)], [], 0
        for n, q, r in zip(seq_lens, query_lens, rows):
            have = len(range(rank, n - q, world))
            new.append(slots[o + have : o + len(range(rank, n, world))])
            o += r
        return SimpleNamespace(
            prefill_seq_lens=tuple(seq_lens),
            prefill_query_lens=tuple(query_lens),
            cp_kv_cache_interleave_size=1,
            slots=slots.to(dev),
            new=torch.cat(new).to(dev),
            total=sum(rows),
        )

    w = world
    steps = [
        ([20000 * w], [4000]),  # the first step only learns the caches
        ([20000 * w], [4000]),
        ([9000 * w + 5, 11000 * w + 3, 700], [1000, 3001, 700]),
        ([4000 * w], [2000]),  # little is cached: gathered as before
        ([39000 * w], [16000]),
        ([41000 * w], [16000]),  # over the staging buffer: gathered as before
        ([30001 * w - 1, 5000 * w], [1, 8000]),
    ] + [([(10000 + 997 * i) * w + i], [1 + 531 * i]) for i in range(25)]
    # Prepared before, so that the host runs ahead of the GPU.
    mds = [metadata(*s) for s in steps]
    served = []
    for md in mds:
        step.ctx, step.md, step.served = object(), md, 0
        graph.replay()
        served.append(step.served)
    want = [0, 3, 3, 0, 3, 0, 3] + [3] * 25
    assert served == want, (rank, served)
    for i, (got, ref) in enumerate(zip(step.got, step.want)):
        assert torch.equal(got, ref), (rank, i)
    # A step without this graph, and one that uses nothing, leave no signal behind.
    step.ctx = object()
    assert kv.gather(caches[0], 64, mds[1], mds[1].slots, mds[1].total, group) is None
    step.md = None
    for _ in range(12):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("world", [2, 4, 8])
def test_early_kv_equals_gather(world: int) -> None:
    if torch.cuda.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_worker, args=(world, 29591 + world), nprocs=world)
