# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 KDA decode step with 5 drafts as one launch (kda_six_rows.cu): in_proj, f_b,
conv, delta rule and gated RMSNorm, on pure spec-verify steps of LO to HI rows, 6 rows a
request. It replaces two launches: in_proj, then the `kda` route of akr_kda.py.

One state a step: the kernel stores the full recurrent state only behind the first row
of a request, which is always kept. Rows 2 to 6 leave a record (key, decay, error) in
their own slot, and the next step applies the records of the accepted rows with the
same operations. A tag a slot and head says which slots hold a record. Everything else
that reads a state needs it whole:
- the model runner copies a state into the next block only from a step that started at
  most 11 tokens before a block border; requests within `NEAR` tokens of one store all
  six states (in the kernel);
- every step that `step` does not take is preceded by `fill`, which turns the records of
  the accepted rows into states. The metadata builder does it before the forward
  (`before_step`), except for the steps that `takes` leaves to `step`. If such a step
  reaches `KimiK3DeltaAttention._forward` after all (no full graph, or `step` returned
  None), the fill is done there. A graph of fewer rows holds no fill: `takes` sees the
  graph's rows at capture and in the metadata of every step that replays it.

Off switch: VLLM_KIMI_AKR_KDA_SIX_ROWS=0, read when a graph is captured. Without a build
`step` returns None and the caller keeps the stock path.
"""

import ctypes
import logging
import os
from typing import Any

import torch

from vllm.models.kimi_k3.amd import kda_in_core

logger = logging.getLogger(__name__)
LO, HI, Q, NEAR = 66, 216, 6, 16
SOURCE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "kda_six_rows.cu")
_lib: Any = None
_failed = False
_tags: dict = {}  # (pointer, slots) of a recurrent state -> int32 [slots * 12]
_tables: dict = {}  # states of a KV cache group -> their and their tags' addresses
_work: dict = {}  # device -> sums of 250 workgroups, counters that are never reset
_said: set = set()


class Core(ctypes.Structure):
    _fields_ = [
        *kda_in_core.Core._fields_,
        ("pos", ctypes.c_void_p),
        ("psz", ctypes.c_int),
        ("block", ctypes.c_int),
        ("near", ctypes.c_int),
        ("tag", ctypes.c_void_p),
        ("q", ctypes.c_int),
    ]


def on() -> bool:
    return os.environ.get("VLLM_KIMI_AKR_KDA_SIX_ROWS", "1") != "0"


def setup(layer) -> bool:
    """Whether the layer can run the kernel (static properties); builds it."""
    global _lib, _failed
    if not on() or not kda_in_core.fits(layer):
        return False
    if _lib is None and not _failed:
        try:
            _lib = kda_in_core.load(SOURCE)
        except Exception as err:
            _failed = True
            logger.warning("Kimi-K3 KDA six rows: no build, stock path: %r", err)
    return _lib is not None


def takes(m, rows: int) -> bool:
    """Whether `step` takes a step of `rows` rows with the metadata `m`."""
    idx = m.spec_state_indices_tensor
    return (
        idx is not None
        and not m.num_prefills
        and not m.num_decodes
        and LO <= rows <= HI
        and idx.shape[1] == Q
        and m.uniform_spec_sequence_length == Q
        and m.num_actual_tokens == Q * m.num_spec_decodes == rows
        and idx.dtype == torch.int32
    )


def _key(state) -> tuple[int, int]:
    return state.data_ptr(), state.shape[0]


def fill(states, m) -> None:
    """The records of the accepted rows of `m`'s spec requests become full states, and
    the tags of their slots go. `states`: recurrent states of one KV cache group."""
    table = tuple(
        (s.data_ptr(), _tags[_key(s)].data_ptr()) for s in states if _key(s) in _tags
    )
    idx, acc = m.spec_state_indices_tensor, m.num_accepted_tokens
    if not table or not m.num_spec_decodes or idx is None or acc is None:
        return
    if idx.shape[1] != Q:  # other draft counts never leave records
        return
    assert idx.dtype == acc.dtype == torch.int32
    if table not in _tables:
        _tables[table] = torch.tensor(table, dtype=torch.int64).to(states[0].device)
    v = ctypes.c_void_p
    err = _lib.kda_fill(
        v(_tables[table].data_ptr()),
        len(table),
        v(idx.data_ptr()),
        idx.stride(0),
        v(acc.data_ptr()),
        m.num_spec_decodes,
        ctypes.c_long(states[0].stride(0) * 4),
        Q,
        v(torch.cuda.current_stream().cuda_stream),
    )
    if err:
        raise RuntimeError(f"kda_fill: HIP error {err}")


def before_step(layers, m, block_size: int) -> None:
    """From the metadata builder of a KV cache group, before each forward. Never inside
    a capture: a replay would clear the tags and the counters made here."""
    layers = [x for x in layers if getattr(x, "_kda_six_rows", False)]
    if not layers:
        return
    states = [x.kv_cache[1] for x in layers]
    if on():
        device = states[0].device
        for s in states:
            if _key(s) not in _tags:
                _tags[_key(s)] = torch.zeros(
                    s.shape[0] * 12, dtype=torch.int32, device=device
                )
        if device not in _work:
            _work[device] = (
                torch.zeros(250 * 14 * 8 * 1024, dtype=torch.uint8, device=device),
                torch.zeros(256 * 1088, dtype=torch.int32, device=device),
            )
        for x in layers:
            x.kda_block_size = block_size
    idx = m.spec_state_indices_tensor
    # A full graph has the rows of its padded batch, and they decide who runs the step.
    if idx is not None and not (
        on() and takes(m, m.num_actual_tokens) and LO <= idx.numel() <= HI
    ):
        fill(states, m)


def step(layer, x, positions) -> torch.Tensor | None:
    """The input of o_proj, [rows, 12, 128], when this step ran as one launch, else
    None: nothing was launched and the caller goes on as before."""
    if not isinstance(x, torch.Tensor) or x.dim() != 2 or not LO <= x.shape[0] <= HI:
        return None
    m = kda_in_core.spec_metadata(layer) if on() else None
    if m is None or m.num_accepted_tokens is None or not takes(m, x.shape[0]):
        return None
    conv, state = layer.kv_cache
    conv, acc = conv.transpose(-1, -2), m.num_accepted_tokens
    if (
        x.device not in _work
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or acc.dtype != torch.int32
        or (conv.dtype, state.dtype) != (torch.bfloat16, torch.float32)
        or conv.stride(1) != 1
    ):
        return None
    part, counters = _work[x.device]
    out = torch.empty((x.shape[0], 12, 128), dtype=x.dtype, device=x.device)
    base = kda_in_core.core_args(layer, m, conv, state, acc, out)
    core = Core(**{f[0]: getattr(base, f[0]) for f in kda_in_core.Core._fields_}, q=Q)
    tags = _tags.get(_key(state))
    if tags is not None and positions is not None and positions.dim() == 1:
        core.pos, core.psz = positions.data_ptr(), positions.element_size() // 4
        core.block, core.near = layer.kda_block_size, NEAR
        core.tag = tags.data_ptr()
    v = ctypes.c_void_p
    err = _lib.kda_in_core(
        v(x.data_ptr()),
        x.stride(0),
        v(layer.in_proj_qkvgfab.weight.data_ptr()),
        v(part.data_ptr()),
        v(counters.data_ptr()),
        ctypes.byref(core),
        v(torch.cuda.current_stream().cuda_stream),
    )
    if err:
        raise RuntimeError(f"kda_six_rows: HIP error {err}")
    if x.shape[0] not in _said:
        _said.add(x.shape[0])
        logger.info(
            "Kimi-K3 KDA six rows: in_proj and core in one launch at %d rows, "
            "one state a request: %s",
            x.shape[0],
            bool(core.tag),
        )
    return out
