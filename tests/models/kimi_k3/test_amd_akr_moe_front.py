# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE front in one launch: same expert list and MXFP4 output, bit for bit, as the
separate kernels; the shared experts are close to FP32 and equal on every rank."""

import socket
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp

from vllm.models.kimi_k3.amd import akr_moe_front

pytest.importorskip("amd_kernels")

WORLD = 4
# 84 rows: the last size with the shared down projection inside; 192: the largest
ROWS = [1, 16, 48, 84, 88, 192]
ERR = 0.05  # 0.004 to 0.016 measured


def _on_gfx950() -> bool:
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def _layer(device, gen):
    def w(*shape):
        x = torch.randn(*shape, device=device, generator=gen) * 0.02
        return x.to(torch.bfloat16)

    down = w(7168, 768)

    class Down:
        weight = down
        tp_size = WORLD

        def __call__(self, x):
            return torch.mm(x, down.t()), None

    bias = torch.randn(896, device=device, generator=gen) * 0.02
    return SimpleNamespace(
        _akr_state=SimpleNamespace(router_ok=True, down_ok=True),
        gate=SimpleNamespace(weight=w(896, 7168), e_score_correction_bias=bias),
        experts=SimpleNamespace(
            routed_input_transform=SimpleNamespace(weight=w(3584, 7168))
        ),
        shared_experts=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=w(1536, 7168)), down_proj=Down()
        ),
    )


def _separate(layer, x, aux):
    from amd_kernels.gemm import bf16_common
    from amd_kernels.moe import latent_moe_common

    gate, shared = layer.gate, layer.shared_experts
    bias = gate.e_score_correction_bias.data
    latent_moe_common.router_sigmoid_bias_topk(
        x, gate.weight.data, bias, 1.0, topk=16, shuffled=False, aux=aux
    )
    codes, scales = bf16_common.bf16_latent_down_mxfp4_quant(
        x, layer.experts.routed_input_transform.weight.data, shuffled=False
    )
    g, up = (x.float() @ shared.gate_up_proj.weight.data.float().t()).chunk(2, dim=1)
    # SiTU GLU with beta 4 and linear beta 25
    act = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(up / 25))
    return codes, scales, act @ shared.down_proj.weight.data.float().t()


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
    group = SimpleNamespace(
        rank_in_group=rank, world_size=WORLD, cpu_group=dist.group.WORLD
    )
    with patch("vllm.distributed.parallel_state.get_tp_group", lambda: group):
        akr_moe_front.prepare(
            [layer], ROWS, lambda moe, m: router.make_aux(m, dev, False)
        )
    front = akr_moe_front.front
    assert front is not None and all(map(akr_moe_front.takes, ROWS))
    for call in range(3):  # both mailbox slots, and the first one again
        for m in ROWS:
            x = torch.randn(m, 7168, device=dev, generator=gen).to(torch.bfloat16)
            auxes = [router.make_aux(m, dev, False) for _ in range(2)]
            got = _outputs(front(layer, x, auxes[0]), auxes[0])
            want = _outputs(_separate(layer, x, auxes[1]), auxes[1])
            shared, ref = got.pop("shared"), want.pop("shared")
            weights, ref_weights = got.pop("weights"), want.pop("weights")
            for name, v in want.items():
                assert torch.equal(got[name], v), (rank, call, m, name)
            # 1 to 5% of the weights differ in the last bits
            torch.testing.assert_close(weights, ref_weights, rtol=1e-6, atol=0)
            # worst column against the mean column norm; a lost column gives about 1
            err = (shared.float() - ref).norm(dim=0).max() / ref.square().mean().sqrt()
            assert err / m**0.5 < ERR, (rank, call, m, float(err / m**0.5))
            every = [torch.empty_like(shared.cpu()) for _ in range(WORLD)]
            dist.all_gather(every, shared.cpu())
            assert all(torch.equal(e, every[0]) for e in every), (call, m)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [1, 2, 16])
def test_other_group_sizes_keep_the_separate_kernels(world):
    layer = _layer("cpu", torch.Generator().manual_seed(3))
    group = SimpleNamespace(rank_in_group=0, world_size=world, cpu_group=None)
    with patch("vllm.distributed.parallel_state.get_tp_group", lambda: group):
        akr_moe_front.prepare([layer], ROWS, None)
    assert akr_moe_front.front is None and not akr_moe_front.takes(1)


# One card a rank: all workgroups of a launch must be resident at the same time, so two
# processes that run the front on one card can block each other.
@pytest.mark.skipif(
    not _on_gfx950() or torch.accelerator.device_count() < WORLD,
    reason=f"needs {WORLD} gfx950 GPUs",
)
def test_front_matches_the_separate_kernels_on_every_rank():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_rank_main, (port,), nprocs=WORLD)
