# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The attention half of a Kimi-K3 KDA layer up to o_proj as one launch for a few rows
(kda_entry_core.cu): the launch of `kda_entry` and the KDA decode core (`akr_kda`)
behind it. The core's workgroups load the states and weights while the product runs.

It takes pure spec-verify steps of at most `MAX_ROWS` rows, 4, 6 or 8 rows a request,
with one state slot a token. For any other step `run` returns None with nothing
launched and the layer goes on as before. Prefix, bank and conv states get the same
bits as from the two launches; recurrent states and the output may differ by rounding.

Built with hipcc at load (20 s, once a node); one rank without a build turns it off on
all. Off switch: VLLM_KIMI_AKR_KDA_ENTRY_CORE=0. A hot swap can replace `on`.

With one request a head's state rows are split over four workgroups. Read at load:
VLLM_KIMI_AKR_KDA_ENTRY_QUARTERS=0 goes back to two.
"""

import ctypes
import hashlib
import logging
import os
from types import SimpleNamespace

import torch

from vllm.models.kimi_k3.amd import akr_runtime, kda_entry, kda_in_core

logger = logging.getLogger(__name__)
MAX_ROWS, QUERY_ROWS = 16, (4, 6, 8)
GROUPS, ALL_GROUPS = 200, 256  # of the product; compute units of the card
# Two sets of sums, 200 workgroups x 16 KB each, all bits set = empty; words of the
# launch parity, the finished core units, the sums of squares of 24 heads and, from word
# 5120, two sets of 12 heads x 4 quarters x 32 sums.
SUM_BYTES, WORDS = 2 * GROUPS * 16 * 1024, 8192
SOURCE = os.path.join(os.path.dirname(kda_entry.SOURCE), "kda_entry_core.cu")
_lib: ctypes.CDLL | None = None
_work: tuple[torch.Tensor, torch.Tensor] | None = None
_query_rows = 0


def on() -> bool:
    """The switch, read at every call: a graph keeps what it was captured with."""
    return os.environ.get("VLLM_KIMI_AKR_KDA_ENTRY_CORE", "1") != "0"


def fits(rows: int, requests: int) -> bool:
    """Whether every workgroup of the launch gets a compute unit of its own."""
    if requests <= 2:
        return rows <= MAX_ROWS
    first = -(-rows // 8) * 8 + -(-requests * 12 // 8) * 8
    return rows <= MAX_ROWS and first + GROUPS <= ALL_GROUPS


def _split() -> int:
    """Workgroups a head in a step of one request."""
    return 2 if os.environ.get("VLLM_KIMI_AKR_KDA_ENTRY_QUARTERS", "1") == "0" else 4


def _build(rows: int, query_rows: int) -> bool:
    """Build or load the extension for mailboxes of `rows` rows."""
    global _lib
    try:
        # The source includes kda_entry.cu, so the name of the build has to follow both.
        with open(kda_entry.SOURCE, "rb") as f:
            tag = hashlib.sha256(f.read()).hexdigest()[:16]
        _lib = kda_in_core.load(
            SOURCE,
            f"-DMAXR={rows}",
            f"-DQ={query_rows}",
            f"-DSPL1={_split()}",
            f"-DWORDS={WORDS}",
            f"-DENTRY_{tag}",
        )
        _lib.kda_entry_core.argtypes = [
            ctypes.POINTER(kda_entry._Entry),
            ctypes.POINTER(kda_in_core.Core),
            ctypes.c_void_p,
        ]
        _lib.kda_entry_core.restype = ctypes.c_int
    except Exception as err:
        _lib = None
        logger.warning("Kimi-K3 KDA entry and core in one launch: no build: %r", err)
    return _lib is not None


def setup(layers, query_rows: int) -> int:
    """Prepare the layers `kda_entry.setup` took; the number of them. `query_rows`: rows
    a request in a spec-verify step. A TP collective: every rank, same order, after
    `kda_entry.setup`."""
    global _work, _query_rows
    for layer in layers:
        layer._kda_entry_core = False
    layers = [x for x in layers if x._kda_entry_flag and kda_in_core.fits(x.self_attn)]
    if not on() or not layers or query_rows not in QUERY_ROWS:
        return 0
    from amd_kernels.norm.allreduce_attnres_rmsnorm_h7168_ranks8 import kernel

    from vllm.distributed.parallel_state import get_tp_group

    group = get_tp_group().cpu_group
    if not kda_entry._agree(_build(kernel.MAX_ROWS, query_rows), group):
        return 0
    device = layers[0].self_attn.in_proj_qkvgfab.weight.device
    _work = (
        torch.full((SUM_BYTES,), 255, dtype=torch.uint8, device=device),
        torch.zeros(WORDS, dtype=torch.int32, device=device),
    )
    _query_rows = query_rows
    for layer in layers:
        layer._kda_entry_core = True
    _warm_up(layers[-1])
    logger.info(
        "Kimi-K3 KDA entry and core in one launch on %d layers, %d rows a request, up "
        "to %d rows, %d workgroups a head with one request",
        len(layers),
        query_rows,
        MAX_ROWS,
        _split(),
    )
    return len(layers)


def _padding(requests: int, q: int, device) -> SimpleNamespace:
    """The metadata of a step of padding requests: state slot 0, nothing is kept."""
    kw = dict(dtype=torch.int32, device=device)
    return SimpleNamespace(
        spec_state_indices_tensor=torch.zeros(requests, q, **kw),
        num_accepted_tokens=torch.ones(requests, **kw),
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=requests,
        num_actual_tokens=requests * q,
        uniform_spec_sequence_length=q,
    )


def _warm_up(layer) -> None:
    """One launch with padding requests (state slot 0, nothing is kept) a form."""
    w, q = layer.self_attn.in_proj_qkvgfab.weight, _query_rows
    kw = dict(device=w.device)
    for n in range(1, MAX_ROWS // q + 1):
        if not fits(n * q, n):
            continue
        x = torch.zeros(n * q, kda_entry.K, dtype=w.dtype, **kw)
        bank = torch.zeros(n * q, kda_entry.BANK_ROWS, kda_entry.K, dtype=w.dtype, **kw)
        conv = torch.zeros(1, q + 2, 4608, dtype=w.dtype, **kw).transpose(-1, -2)
        state = torch.zeros(1, 12, 128, 128, dtype=torch.float32, **kw)
        m = _padding(n, q, w.device)
        if _launch(layer, x, bank, torch.zeros_like(x), m, conv, state) is None:
            raise RuntimeError("KDA entry and core: the warm-up call was not taken")
    torch.accelerator.synchronize()


def _launch(layer, prefix, bank, partial, m, conv, state) -> torch.Tensor | None:
    idx, acc = m.spec_state_indices_tensor, m.num_accepted_tokens
    rows, q = partial.shape[0], _query_rows
    if (
        idx is None
        or acc is None
        or m.num_prefills
        or m.num_decodes
        or idx.shape[1] != q
        or m.uniform_spec_sequence_length != q
        or not m.num_actual_tokens == q * m.num_spec_decodes == rows
        or not fits(rows, m.num_spec_decodes)
        or (idx.dtype, acc.dtype) != (torch.int32, torch.int32)
        or (conv.dtype, state.dtype) != (torch.bfloat16, torch.float32)
        or conv.stride(1) != 1
    ):
        return None
    assert _lib is not None and _work is not None
    # no output of the product: the core adds the sums itself
    made = kda_entry.arguments(layer, prefix, bank, partial, _work, out=None)
    if made is None:
        return None
    entry, _hidden = made
    out = torch.empty((rows, 12, 128), dtype=partial.dtype, device=partial.device)
    core = kda_in_core.core_args(layer.self_attn, m, conv, state, acc, out)
    stream = torch.cuda.current_stream().cuda_stream
    err = _lib.kda_entry_core(ctypes.byref(entry), ctypes.byref(core), stream)
    if err:
        raise RuntimeError(f"kda_entry_core: HIP error {err}")
    return out


def run(layer, prefix, bank, partial) -> torch.Tensor | None:
    """The input of o_proj, [rows, 12, 128], of a KDA decoder layer; arguments and side
    effects as `kda_entry.run`, and the states of the step are written. None: nothing
    was launched."""
    if not layer._kda_entry_core or not 0 < partial.shape[0] <= MAX_ROWS or not on():
        return None
    if akr_runtime.attnres_comm is None:
        return None
    m = kda_in_core.spec_metadata(layer.self_attn)
    if m is None:
        return None
    conv, state = layer.self_attn.kv_cache
    return _launch(layer, prefix, bank, partial, m, conv.transpose(-1, -2), state)
