# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ROCm kernels of the indexer's decode lengths match the torch path."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla import indexer
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder

pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and torch.cuda.is_available()),
    reason="The kernels run on ROCm only",
)

# The last request is padding: its rows become negative.
SEQ_LENS = [5000, 1, 1279, 1280, 1281, 10240, 77777, 0] * 5


def _both(monkeypatch, fn):
    got = fn().clone()
    with monkeypatch.context() as m:
        m.setattr(indexer.current_platform, "is_rocm", lambda: False)
        want = fn().clone()
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("interleave", [1, 64])
@pytest.mark.parametrize("in_place", [False, True])
def test_dcp_local_seq_lens(monkeypatch, interleave, in_place):
    lens = torch.tensor(SEQ_LENS, dtype=torch.int32, device="cuda") - 3
    localize = DeepseekV32IndexerMetadataBuilder._dcp_localize_decode_seq_lens
    for rank in (0, 7):
        builder = SimpleNamespace(
            dcp_world_size=8,
            dcp_rank=rank,
            dcp_rank_tensor=torch.tensor(rank, dtype=torch.int32, device="cuda"),
            cp_kv_cache_interleave_size=interleave,
            decode_seq_lens_buffer=torch.zeros_like(lens),
        )
        _both(
            monkeypatch,
            lambda b=builder: localize(b, lens.clone(), lens.numel(), in_place),
        )


def test_uniform_global_decode_seq_lens(monkeypatch):
    lens = torch.tensor(SEQ_LENS, dtype=torch.int32, device="cuda")
    n, decode_len = lens.numel(), 4
    rows = n * decode_len
    arange = torch.arange(rows, dtype=torch.int32, device="cuda")
    builder = SimpleNamespace(
        use_adaptive_verification=False,
        global_decode_seq_lens_buffer=torch.zeros_like(arange),
        arange_buffer=arange,
    )
    decode_lens = torch.full((n,), decode_len, dtype=torch.int32)
    _both(
        monkeypatch,
        lambda: DeepseekV32IndexerMetadataBuilder._prepare_global_decode_seq_lens(
            builder,
            lens,
            decode_lens.cuda(),
            decode_lens,
            arange[:n] * decode_len,
            rows,
            False,
            decode_len,
        ),
    )
