# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The added AITER GEMM rows are picked, run, and lose no accuracy."""

import pytest
import torch

from vllm._aiter_ops import is_aiter_found
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_rocm()
        and is_aiter_found()
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    ),
    reason="The rows are for MI355X",
)


def _error(y: torch.Tensor, x: torch.Tensor, w: torch.Tensor) -> float:
    want = x.double() @ w.double().t()
    return float((y.double() - want).norm() / want.norm())


@pytest.mark.parametrize(
    ("rows", "n", "k", "libtype"),
    [
        (129, 7168, 1536, "flydsl"),
        (161, 7168, 768, "flydsl"),
        (255, 7168, 1536, "flydsl"),
        (1280, 3584, 7168, "torch"),
    ],
)
def test_added_row_serves_shape(monkeypatch, rows, n, k, libtype):
    from aiter import tuned_gemm

    from vllm.models.kimi_k3.amd.gemm_rows import add_gemm_rows

    monkeypatch.delenv("AITER_CONFIG_GEMM_BF16", raising=False)
    add_gemm_rows()
    dtype = "torch.bfloat16"
    config = tuned_gemm.get_GEMM_A16W16_config(rows, n, k, False, dtype, dtype)
    assert config["libtype"] == libtype

    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    got = tuned_gemm.gemm_a16w16(x, w)
    assert _error(got, x, w) <= 1.02 * _error(torch.mm(x, w.t()), x, w)
