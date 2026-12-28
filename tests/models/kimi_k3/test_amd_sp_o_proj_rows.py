# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA o_proj on own rows of the sequence-parallel prefill: one or two products."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.kimi_k3.amd import sequence_parallel as sp_mod
from vllm.platforms import current_platform

WORLD = 8


@pytest.mark.parametrize(
    ("rows", "switch", "expected"),
    [
        (7040, "1", True),
        (7040, "0", False),
        (8192, "1", False),
        (9216, "1", True),
        (10240, "1", True),
        (10240, "0", False),
        (11264, "1", False),
        (16384, "1", False),
    ],
)
def test_one_piece_only_at_its_step_sizes(monkeypatch, rows, switch, expected):
    monkeypatch.setenv("VLLM_K3_SP_O_PROJ_ONE_PIECE", switch)
    seen: list[bool] = []

    def rows_gemm(x, rows, w, one):
        seen.append(one)
        return x

    sp = SimpleNamespace(
        world=WORLD, stream=SimpleNamespace(proj=lambda w: w), rows_gemm=rows_gemm
    )
    o_proj = SimpleNamespace(weight=torch.zeros(1), return_bias=False)
    result: list[torch.Tensor] = []
    x = torch.zeros(1)
    assert sp_mod._o_proj_rows(sp, o_proj, rows, result)(x) is x
    assert seen == [expected]
    assert len(result) == 1 and result[0] is x


@pytest.mark.skipif(
    not (current_platform.is_rocm() and torch.cuda.is_available()),
    reason="Needs a ROCm GPU",
)
def test_one_product_has_the_rows_of_two():
    R, K, N = 128, 64, 256
    own = torch.randn(R, WORLD * K, device="cuda", dtype=torch.bfloat16)
    buf = torch.zeros_like(own)

    def cols_chunk(x, name, ctas, j, k, rows, alone):
        r = slice(j * rows // k, (j + 1) * rows // k)
        buf[r] = own[r]
        return buf

    sp = SimpleNamespace(
        world=WORLD,
        side=torch.cuda.Stream(),
        comm=SimpleNamespace(cols_chunk=cols_chunk),
    )
    w = torch.randn(N, WORLD * K, device="cuda", dtype=torch.bfloat16)
    ref = own.double() @ w.double().t()
    for one in (False, True):
        buf.zero_()
        out = sp_mod._SPState.rows_gemm(sp, own[:, :K], R * WORLD, w, one)
        err = (out.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()
        assert err < 5e-3, one
