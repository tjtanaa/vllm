# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph capture takes what the sequence-parallel prefill returns, without a GPU.

The real capture code, the real forward and the real drafter setup check run; layers
and collectives are stubs. Switches come from the environment, so a server's start
settings can be tested as they are: K3_CAPTURE_SIZES=4,8,...,16384 with its variables.
"""

import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.models.kimi_k3.amd import akr_draft, sequence_parallel
from vllm.models.kimi_k3.amd import linear as lin
from vllm.v1.worker.gpu import cudagraph_utils as cg

H, WORLD, LAYERS, AUX_LAYERS = 8, 8, 6, (2, 4, 6)
SIZES = [
    int(x)
    for x in os.environ.get("K3_CAPTURE_SIZES", "4,96,192,1408,6016,16384").split(",")
]


class _Layers(torch.nn.Module):
    start_layer, end_layer = 0, LAYERS
    aux_hidden_state_layers = AUX_LAYERS
    output_attn_res_proj = output_attn_res_norm = None

    def __init__(self):
        super().__init__()
        self.layers = [None] * LAYERS
        self.config = SimpleNamespace(attn_res_block_size=2)
        self._k3_sp_supported = True
        self.sp_steps = 0

    def embed_input_ids(self, ids):
        return ids[:, None].expand(-1, H).float()

    def forward(self, input_ids, positions, **kwargs):
        if sequence_parallel.eligible(self, len(input_ids), None, None):
            self.sp_steps += 1
            return sequence_parallel.forward(self, input_ids, positions, None)
        h = self.embed_input_ids(input_ids)
        return h, [h + i for i in AUX_LAYERS]


def _gather(own: torch.Tensor) -> torch.Tensor:
    return own.repeat(WORLD, 1)


def _state() -> sequence_parallel._SPState:
    sp = object.__new__(sequence_parallel._SPState)
    sp.rank, sp.world, sp.max_rows, sp.stream, sp.early_kv = (
        1,
        WORLD,
        1 << 20,
        None,
        None,
    )
    sp.comm = SimpleNamespace(begin_forward=lambda: None, copies=None)
    sp.ag = _gather  # type: ignore[method-assign]
    return sp


def _capture(monkeypatch, sizes=SIZES, short_full=False):
    model = _Layers()
    own = akr_draft._own_rows_target(model, SimpleNamespace(num_aux=len(AUX_LAYERS)))
    if own is not None:
        own._k3_sp_aux_own_rows = True
    monkeypatch.setattr(sequence_parallel, "_state", _state())
    monkeypatch.setattr(
        sequence_parallel, "_layer", lambda sp, lin, layer, pos, h, r, d, *a: (h, r, h)
    )
    monkeypatch.setattr(lin, "_apply_attn_res", lambda h, *a, **k: h)
    monkeypatch.setattr(lin.akr_final, "applied", lambda m: False)
    monkeypatch.setattr(cg, "prepare_inputs_to_capture", lambda *a, **k: (None, None))
    monkeypatch.setattr(cg, "set_forward_context", lambda *a, **k: nullcontext())

    def capture(self, create_forward_fn, desc_):
        for descs in self._capture_descs.values():
            for d in descs:
                create_forward_fn(d, warmup=True)(CUDAGraphMode.NONE)

    monkeypatch.setattr(cg.CudaGraphManager, "capture", capture)
    m = object.__new__(cg.ModelCudaGraphManager)
    PW, FULL = CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL
    m._capture_descs = {
        PW: [cg.BatchExecutionDescriptor(PW, n, None) for n in sorted(sizes)[::-1]],
        FULL: [
            cg.BatchExecutionDescriptor(FULL, n, n, 1)
            for n in sorted(sizes)[::-1]
            if n <= 192 or short_full
        ],
    }
    m.use_breakable_cg, m.cudagraph_mode = False, CUDAGraphMode.FULL
    m.is_first_pp_rank = m.is_last_pp_rank = True
    m.max_num_reqs, m.ubatch_runner = 48, None
    m.vllm_config = SimpleNamespace(  # type: ignore[assignment]
        parallel_config=SimpleNamespace(data_parallel_size=1)
    )
    m.hidden_states, m.aux_hidden_states, m.intermediate_tensors = None, [], None
    n = max(sizes)
    buffers = SimpleNamespace(
        input_ids=torch.arange(n), positions=torch.arange(n), is_padding=torch.ones(n)
    )
    state = SimpleNamespace(prepare_dummy_inputs=lambda *a: {})
    m.capture(
        model, state, buffers, None, None, [], None, use_aux_hidden_state_outputs=True
    )
    return m, model


def test_capture_with_the_environment(monkeypatch) -> None:
    m, model = _capture(monkeypatch)
    wide = [n for n in SIZES if n >= envs.VLLM_K3_SP_PREFILL_MIN_TOKENS]
    assert model.sp_steps == (len(wide) if envs.VLLM_K3_SP_PREFILL else 0)
    assert len(m.aux_hidden_states) == len(AUX_LAYERS)
    # The replay of the widest FULL graph reads its rows from these buffers.
    n = max((n for n in SIZES if n <= 192), default=0)
    for x, i in zip(m.aux_hidden_states, AUX_LAYERS):
        assert x.shape == (max(SIZES), H)
        assert torch.equal(x[:n, 0], torch.arange(n).float() + i)


@pytest.mark.parametrize("own_rows", ["0", "1"])
def test_capture_sequence_parallel(monkeypatch, own_rows: str) -> None:
    monkeypatch.setenv("VLLM_K3_SP_PREFILL", "1")
    monkeypatch.setenv("VLLM_K3_SP_PREFILL_MIN_TOKENS", "1000")
    monkeypatch.setenv("VLLM_K3_SP_DRAFT_OWN_ROWS", own_rows)
    test_capture_with_the_environment(monkeypatch)


def test_full_graph_needs_all_rows(monkeypatch) -> None:
    monkeypatch.setenv("VLLM_K3_SP_PREFILL", "1")
    monkeypatch.setenv("VLLM_K3_SP_DRAFT_OWN_ROWS", "1")
    with pytest.raises(RuntimeError, match="expanded size"):
        _capture(monkeypatch, [6016], short_full=True)
