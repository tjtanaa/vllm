# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1's rows for AITER's tuned BF16 GEMM table (MI355X, 256 CUs)."""

import os

_KEY = ("gfx950", 256)
_TILE = "flydsl_hgemm_abf16_wbf16_bf16_%s_bias0_ktail0_gm0_pft_gfx950"
# Last row count served by each tile, from 129 rows.
_SMALL_TILES = (
    (144, "t48x64x64x4_ks1_w1x2x1"),
    (192, "t64x64x64x4_ks1_w2x1x1"),
    (255, "t96x64x64x4_ks1_w2x2x1"),
)


def _row(libtype: str, kernel: str) -> dict:
    return dict(libtype=libtype, solidx=0, splitK=0, us=0.0, kernelName=kernel)


def add_gemm_rows() -> None:
    """Add the rows to AITER's loaded table, unless the user chose the table."""
    if os.environ.get("AITER_CONFIG_GEMM_BF16"):
        return
    from aiter import tuned_gemm

    table = tuned_gemm.get_GEMM_A16W16_config_()

    def key(m: int, n: int, k: int) -> tuple:
        dtype = "torch.bfloat16"
        return (*_KEY, m, n, k, False, dtype, dtype, False, False)

    # KDA and DSA o_proj, shared experts' down_proj: the table has no row that
    # fits 129-144, 161-176 and 193-255 tokens.
    for n, k in ((7168, 1536), (7168, 768)):
        for m in (*range(129, 145), *range(161, 177), *range(193, 256)):
            tile = next(t for last, t in _SMALL_TILES if m <= last)
            table.setdefault(key(m, n, k), _row("flydsl", _TILE % tile))
    # Routed experts' input projection: its 51 MB weight is never cached, and
    # the table's kernels, tuned on a cached one, read it slower than hipBLASLt.
    # Sequence-parallel prefill has multiples of 16 own rows.
    for m in range(128, 1281, 16):
        table[key(m, 3584, 7168)] = _row("torch", "native")
    tuned_gemm.get_GEMM_A16W16_config.cache_clear()
