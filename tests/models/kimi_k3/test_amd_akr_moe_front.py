# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE front in one launch: the split over the ranks changes no bit of the output."""

import socket
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from vllm.models.kimi_k3.amd import akr_moe_front

pytest.importorskip("amd_kernels")

WORLD = 4
# 84 rows: the last size with the shared down projection inside; 192: the largest
ROWS = [1, 16, 48, 84, 88, 192]


def _on_gfx950() -> bool:
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def _layer(device, gen):
    def w(*shape):
        x = torch.randn(*shape, device=device, generator=gen) * 0.02
        return SimpleNamespace(data=x.to(torch.bfloat16))

    down = w(7168, 768)

    class Down:
        weight = down

        def __call__(self, x):
            return torch.mm(x, down.data.t()), None

    bias = torch.randn(896, device=device, generator=gen) * 0.02
    return SimpleNamespace(
        gate=SimpleNamespace(
            weight=w(896, 7168), e_score_correction_bias=SimpleNamespace(data=bias)
        ),
        experts=SimpleNamespace(
            routed_input_transform=SimpleNamespace(weight=w(3584, 7168))
        ),
        shared_experts=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=w(1536, 7168)), down_proj=Down()
        ),
    )


def _outputs(out, aux) -> dict:
    codes, scales, shared = out
    n = int(aux["num_valid_ids"][0])
    return {
        "codes": codes.view(torch.uint8),
        "scales": scales.view(torch.uint8),
        "shared": shared,
        "tokens": aux["sorted_token_ids"][:n],
        "weights": aux["sorted_weights"][:n],
        "experts": aux["sorted_expert_ids"][: n // 16],
        "reverse": aux["reverse_sorted"],
    }


def _rank_main(rank: int, port: int) -> None:
    import torch.distributed as dist
    from amd_kernels.moe.router_sigmoid_bias_top16_e896_h7168 import host as router

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    torch.accelerator.set_device_index(rank)
    dev = torch.device("cuda", rank)
    gen = torch.Generator(device=dev).manual_seed(3)
    layer = _layer(dev, gen)
    comm = akr_moe_front.Comm(rank, WORLD, dist.group.WORLD, dev)
    split = akr_moe_front.Front(comm, ROWS, dev)
    whole = akr_moe_front.Front(None, ROWS, dev)
    for call in range(3):  # both mailbox slots, and the first one again
        for m in ROWS:
            x = torch.randn(m, 7168, device=dev, generator=gen).to(torch.bfloat16)
            auxes = [router.make_aux(m, dev, False) for _ in range(2)]
            got = _outputs(split(layer, x, auxes[0]), auxes[0])
            want = _outputs(whole(layer, x, auxes[1]), auxes[1])
            for name, v in want.items():
                if name == "shared" and whole.shared_down(m) != split.shared_down(m):
                    # the separate product here is torch.mm: another summation order
                    torch.testing.assert_close(got[name], v, rtol=2e-2, atol=1e-3)
                else:
                    assert torch.equal(got[name], v), (rank, call, m, name)
    dist.barrier()
    dist.destroy_process_group()


# One card a rank: all workgroups of a launch must be resident at the same time, so two
# processes that run the front on one card can block each other.
@pytest.mark.skipif(
    not _on_gfx950() or torch.accelerator.device_count() < WORLD,
    reason=f"needs {WORLD} gfx950 GPUs",
)
def test_split_front_matches_whole_front_on_every_rank():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_rank_main, (port,), nprocs=WORLD)
