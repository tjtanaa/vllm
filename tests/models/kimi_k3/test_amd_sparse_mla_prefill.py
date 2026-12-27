# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The 96-head sparse MLA prefill kernel against an fp64 reference, and the
inputs its guard refuses."""

import pytest
import torch

from vllm.models.kimi_k3.amd.ops import sparse_mla_prefill as sparse_mla
from vllm.platforms import current_platform

HEADS, LATENT, ROPE = 96, 512, 64
SCALE = 192**-0.5


def _kernel_available() -> bool:
    return (
        current_platform.is_rocm()
        and torch.cuda.is_available()
        and sparse_mla.is_sparse_mla_prefill_supported()
    )


requires_kernel = pytest.mark.skipif(
    not _kernel_available(), reason="needs a gfx950 build with kimi_sparse_mla_prefill"
)


def _records(num_slots: int) -> torch.Tensor:
    latent = (torch.randn(num_slots, LATENT) * 0.3).to(torch.float8_e4m3fn)
    scales = torch.exp2(torch.randint(-6, 1, (num_slots, 4)).float())
    rope = (torch.randn(num_slots, ROPE) * 0.5).to(torch.bfloat16)
    parts = [x.contiguous().view(torch.uint8) for x in (latent, scales, rope)]
    return torch.cat(parts, dim=1)


def _inputs(lengths: list[int], num_slots: int = 4096) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(0)
    indptr = torch.tensor([0, *lengths]).cumsum(0).int()
    indices = torch.randint(num_slots, (max(int(indptr[-1]), 1),), dtype=torch.int32)
    q = torch.randn(len(lengths), HEADS, LATENT + ROPE, dtype=torch.bfloat16)
    return q, _records(num_slots), indptr, indices


def _reference(q, kv, indptr, indices, scale: float) -> torch.Tensor:
    latent = kv[:, :LATENT].contiguous().view(torch.float8_e4m3fn).float().double()
    scales = kv[:, LATENT : LATENT + 16].contiguous().view(torch.float32).double()
    rope = kv[:, LATENT + 16 :].contiguous().view(torch.bfloat16).double()
    latent = latent * scales.repeat_interleave(128, dim=1)
    keys = torch.cat((latent, rope), dim=1)
    out = q.new_zeros((q.shape[0], HEADS, LATENT), dtype=torch.float64)
    for row, (begin, end) in enumerate(zip(indptr[:-1], indptr[1:], strict=True)):
        ids = indices[begin:end].long()
        weights = torch.softmax(q[row].double() @ keys[ids].T * scale, dim=-1)
        out[row] = weights @ latent[ids]
    return out


def _run(q, kv, indptr, indices, scale: float) -> torch.Tensor:
    out = torch.full_like(q[..., :LATENT], float("nan"))
    assert sparse_mla.can_use_sparse_mla_prefill(q, kv, out, indptr, indices)
    sparse_mla.kimi_sparse_mla_prefill(q, kv, out, indptr, indices, scale)
    return out


def _assert_close(out: torch.Tensor, ref: torch.Tensor) -> None:
    # Relative error per (row, head): FP8 rows and bf16 weights give about 2e-3.
    error = (out.double() - ref).norm(dim=-1)
    assert (error <= 1e-2 * ref.norm(dim=-1)).all(), error.max()


@requires_kernel
def test_matches_reference_over_row_lengths() -> None:
    """Row lengths around the 16-key groups and the 64-key tiles, mixed in one
    call with more rows than workgroups; empty rows give zeros, also when the
    unused cache row 0 holds NaN."""
    lengths = [0, 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129, 191, 500, 1000, 2048]
    q, kv, indptr, indices = _inputs(lengths * 20)
    kv[0] = 0x7F
    args = [x.cuda() for x in (q, kv, indptr, indices.clamp(min=1))]
    _assert_close(_run(*args, SCALE), _reference(*args, SCALE))


@requires_kernel
def test_later_tiles_can_outgrow_the_first() -> None:
    """The softmax reference comes from the first 64 keys; scores of later keys
    that pass it by more than 64 in log2 rescale the running sums."""
    q, kv, indptr, indices = _inputs([256] * 200)
    q[:] = 1.0
    small, large = kv[:2048], kv[2048:]
    small[:, :LATENT] = torch.zeros(1, dtype=torch.float8_e4m3fn).view(torch.uint8)
    large[:, :LATENT] = large[:, :LATENT] & 0x7F  # positive latents
    rank = torch.arange(len(indices)) % 256
    indices = indices % 2048 + torch.where(rank < 128, 0, 2048).int()
    args = [x.cuda() for x in (q, kv, indptr, indices)]
    _assert_close(_run(*args, 4.0), _reference(*args, 4.0))


@requires_kernel
def test_strided_query_and_output() -> None:
    q, kv, indptr, indices = (x.cuda() for x in _inputs([300] * 200))
    wide_q = q.new_zeros(200, HEADS, 640)
    wide_q[..., : LATENT + ROPE] = q
    wide_out = torch.full_like(wide_q, 7.0)
    out = wide_out[..., :LATENT]
    sparse_mla.kimi_sparse_mla_prefill(
        wide_q[..., : LATENT + ROPE], kv, out, indptr, indices, SCALE
    )
    assert torch.equal(out, _run(q, kv, indptr, indices, SCALE))
    assert (wide_out[..., LATENT:] == 7.0).all()


@pytest.mark.cpu_test
def test_guard_refuses_unsupported_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sparse_mla, "is_sparse_mla_prefill_supported", lambda: True)
    rows = sparse_mla.MIN_ROWS

    def supported(
        rows=rows,
        heads=HEADS,
        kv_rows=8,
        kv_width=656,
        index_dtype=torch.int32,
        spare=0,
    ):
        return sparse_mla.can_use_sparse_mla_prefill(
            torch.empty(rows, heads, LATENT + ROPE, dtype=torch.bfloat16),
            torch.empty(kv_rows, 1, kv_width, dtype=torch.uint8),
            torch.empty(rows, heads, LATENT, dtype=torch.bfloat16),
            torch.empty(rows + 1 + spare, dtype=index_dtype),
            torch.empty(8, dtype=index_dtype),
        )

    assert supported()
    assert not supported(rows=rows - 1)
    assert not supported(heads=12)
    assert not supported(kv_width=576)
    assert not supported(kv_rows=0)
    assert not supported(spare=8)
    assert not supported(index_dtype=torch.int64)
