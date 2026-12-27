# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MLA prefill over fp8_ds_mla rows: `kimi_sparse_mla_prefill` vs AITER.

Every query row has its own sorted top-k rows of a KV cache that is larger than
the last-level cache.

    python benchmarks/kernels/benchmark_sparse_mla_prefill_rocm.py --rows 8192
"""

import argparse
import statistics
import time

import torch

from vllm.models.kimi_k3.amd.ops.sparse_mla_prefill import (
    RECORD_BYTES,
    can_use_sparse_mla_prefill,
    kimi_sparse_mla_prefill,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[256, 1024, 8192])
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--kv-rows", type=int, default=1 << 20)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()

    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd

    kv = torch.randint(0, 64, (args.kv_rows, 1, RECORD_BYTES), dtype=torch.uint8)
    kv[..., 512:528] = torch.ones(4).view(torch.uint8)
    kv = kv.cuda()
    scale = 192**-0.5
    for rows in args.rows:
        q = torch.randn(rows, 96, 576, dtype=torch.bfloat16, device="cuda")
        out = torch.empty(rows, 96, 512, dtype=torch.bfloat16, device="cuda")
        indptr = torch.arange(rows + 1, dtype=torch.int32, device="cuda") * args.topk
        indices = torch.randint(args.kv_rows, (rows, args.topk), device="cuda")
        indices = indices.sort(dim=1).values.flatten().int()

        def aiter(q=q, out=out, indptr=indptr, indices=indices) -> None:
            sparse_mla_fwd(q, kv, indptr, indices, scale, has_invalid=False, out=out)

        def ours(q=q, out=out, indptr=indptr, indices=indices) -> None:
            kimi_sparse_mla_prefill(q, kv, out, indptr, indices, scale)

        assert can_use_sparse_mla_prefill(q, kv, out, indptr, indices)
        for name, fn in (("aiter", aiter), ("kimi_sparse_mla_prefill", ours)):
            fn()
            times = []
            for _ in range(args.repeats):
                torch.accelerator.synchronize()
                start = time.perf_counter()
                fn()
                torch.accelerator.synchronize()
                times.append((time.perf_counter() - start) * 1e6)
            print(f"rows={rows} {name:20s} {statistics.median(times):10.1f} us")


if __name__ == "__main__":
    main()
