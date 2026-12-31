# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA input projections on a rank's own rows under SP ShardQ.

With VLLM_K3_SP_SHARDQ=1 a rank selects the top-k of its own prefill rows and
attends only these, but every rank still gathered the 7168 wide layer input and
projected all rows. Only the KV cache and the indexer key cache need all rows.
Here a rank projects its own rows and gathers just these two (704 columns).
The query, the indexer query and the head weights of other ranks' rows stay
undefined.

A captured graph cannot know which rows a later step reads, so the indexer op,
which runs eagerly in every step, calls `complete` first: it fills the decode
rows, or all rows if the step does not select the top-k of own rows only.
"""

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.v1.attention.ops import rocm_sp_shardq as sp_shardq

logger = init_logger(__name__)

# Multiple of the column block of the all-gather's pull kernel.
_AG_COLS = 256


def _plain(linear) -> bool:
    return (
        type(linear.quant_method).__name__ == "UnquantizedLinearMethod"
        and getattr(linear, "bias", None) is None
        and linear.weight.dtype == torch.bfloat16
    )


def supported(layer) -> bool:
    """Whether the MLA wrapper `layer` can work with its own rows' inputs."""
    ind = getattr(layer, "indexer", None)
    return (
        envs.VLLM_K3_SP_DSA_OWN_INPUTS
        and ind is not None
        and getattr(layer, "ms_state", None) is not None
        and ind.use_fp4
        # These search the top-k of every row on every rank.
        and not ind.shardq_layer_name
        and not envs.VLLM_ROCM_MLA_FP8_KV
        and all(
            _plain(m)
            for m in (
                layer.fused_qkv_a_proj,
                ind.wq_index,
                ind.wk_index,
                ind.wv_index,
            )
        )
    )


class OwnInputs:
    """One DSA layer call. x_own: this rank's rows, chunk by chunk; `chunks`: their
    token rows in the T token step (padded to `rows`). While entered, the
    layer's input projections compute own rows only."""

    def __init__(self, sp, layer, x_own: torch.Tensor, rows: int, T: int):
        self.sp, self.layer, self.T = sp, layer, T
        self.x_own = x_own.contiguous()
        self.chunk_rows = x_own.shape[0] // len(sp.own_rows(rows))
        self.chunks = [
            slice(min(s.start, T), min(s.stop, T)) for s in sp.own_rows(rows)
        ]
        self.x = self._spread(self.x_own)
        self.index_q: torch.Tensor | None = None
        self.index_v: torch.Tensor | None = None
        self._key: torch.Tensor | None = None
        # Up to that size the layer takes q's and the KV's norm as one launch.
        fused = layer.fuse_qkv_rmsnorm_max_tokens if layer.fuse_qkv_rmsnorm else 0
        self.joined = envs.VLLM_K3_SP_DSA_OWN_JOINED and fused < T
        self._q: torch.Tensor | None = None  # own rows, for the next q norm
        if fused < T:
            logger.info_once(
                "Kimi-K3 prefill: DSA input projections of own rows: %s",
                "one buffer, no copy" if self.joined else "copied to all rows (served)",
            )

    def _spread(self, y: torch.Tensor) -> torch.Tensor:
        """Own rows at their token rows; the other rows are undefined."""
        out = y.new_empty(self.T, y.shape[1])
        for j, s in enumerate(self.chunks):
            a = j * self.chunk_rows
            out[s] = y[a : a + s.stop - s.start]
        return out

    def _qkv(self, _):
        layer = self.layer
        y = F.linear(self.x_own, layer.fused_qkv_a_proj.weight)
        key = F.linear(self.x_own, layer.indexer.wk_index.weight)
        nq, nk = layer.q_lora_rank, key.shape[1]
        n_kv = y.shape[1] - nq
        send = F.pad(torch.cat((y[:, nq:], key), 1), (0, -(n_kv + nk) % _AG_COLS))
        got = self.sp.ag(send)[: self.T]
        self._key = got[:, n_kv : n_kv + nk].contiguous()
        return torch.cat((self._spread(y[:, :nq]), got[:, :n_kv]), 1), None

    def _qkv_joined(self, _):
        """_qkv without a copy of the whole step: both products write one buffer
        [q | kv | key | pad]. The gather lands nq values behind the start of its
        memory, so that a view with the gather's row stride is the [q | kv] tensor
        that the layer splits. That view's q columns hold other values: _q_norm
        takes q from the own rows."""
        layer, sp, x = self.layer, self.sp, self.x_own
        wa, wk = layer.fused_qkv_a_proj.weight, layer.indexer.wk_index.weight
        R, nq, na, nk = x.shape[0], layer.q_lora_rank, wa.shape[0], wk.shape[0]
        N = -(-(na - nq + nk) // _AG_COLS) * _AG_COLS
        y = x.new_empty(R, nq + N)
        torch.mm(x, wa.t(), out=y[:, :na])
        torch.mm(x, wk.t(), out=y[:, na : na + nk])
        memory = x.new_empty(nq + R * sp.world * N)
        got = memory[nq:].view(R * sp.world, N)
        # sp.ag of rows with a stride, into `got`.
        sp.on_side(lambda: sp.comm.ag_stage(y[:, nq:], "x"))
        for j in range(2):
            ev = sp.on_side(lambda j=j: sp.comm.ag_pull("x", got, j, 2, R))
        torch.cuda.current_stream().wait_event(ev)
        self._key = got[: self.T, na - nq : na - nq + nk].contiguous()
        self._q, self._fuse = y[:, :nq], layer.fuse_qkv_rmsnorm
        layer.fuse_qkv_rmsnorm = False  # until _q_norm
        return memory.as_strided((self.T, na), (N, 1), 0), None

    def _q_norm(self, q_c: torch.Tensor) -> torch.Tensor:
        own, self._q = self._q, None
        if own is None:
            return self._norm(q_c)
        self.layer.fuse_qkv_rmsnorm = self._fuse
        return self._spread(self._norm(own))

    def _wk(self, _):
        key, self._key = self._key, None
        assert key is not None, "the indexer key is gathered with qkv_a"
        return key, None

    def _own_rows_of(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = x.new_empty(self.T, weight.shape[0])
        for s in self.chunks:
            if s.stop > s.start:
                torch.mm(x[s], weight.t(), out=out[s])
        return out

    def _wq(self, q_c):
        from vllm.utils.torch_utils import weak_ref_tensor

        out = self._own_rows_of(q_c, self.layer.indexer.wq_index.weight)
        self.index_q = weak_ref_tensor(out)
        return out, None

    def _wv(self, x):
        from vllm.utils.torch_utils import weak_ref_tensor

        out = self._own_rows_of(x, self.layer.indexer.wv_index.weight)
        self.index_v = weak_ref_tensor(out)
        return out, None

    def __enter__(self):
        ind = self.layer.indexer
        if self.joined:
            self._norm = self.layer.q_a_layernorm.forward
            self.layer.q_a_layernorm.forward = self._q_norm
        qkv = self._qkv_joined if self.joined else self._qkv
        self.layer.fused_qkv_a_proj.forward = qkv
        ind.wk_index.forward = self._wk
        ind.wq_index.forward = self._wq
        ind.wv_index.forward = self._wv
        return self.x

    def __exit__(self, *exc):
        ind = self.layer.indexer
        if self.joined:
            del self.layer.q_a_layernorm.forward
        if self._q is not None:  # an error before the norm
            self.layer.fuse_qkv_rmsnorm, self._q = self._fuse, None
        for m in (
            self.layer.fused_qkv_a_proj,
            ind.wk_index,
            ind.wq_index,
            ind.wv_index,
        ):
            del m.forward
        # Kept with the graph from here on: no strong reference to its memory.
        del self.x, self.x_own

    def fill(self, st: dict, n: int) -> None:
        """Rows [0, n) of the layer input and of all that is computed from it."""
        from vllm.distributed import get_tp_group
        from vllm.models.kimi_k3.amd.dsa import _ms_prologue

        layer, ind, x = self.layer, self.layer.indexer, st["x"]
        assert self.index_q is not None and self.index_v is not None
        part = x.new_zeros(n, x.shape[1])
        for s in self.chunks:
            part[s.start : min(s.stop, n)] = x[s.start : min(s.stop, n)]
        x[:n] = part = get_tp_group().all_reduce(part)
        qkv = F.linear(part, layer.fused_qkv_a_proj.weight)
        q_c = _ms_prologue(qkv, qkv, layer.ms_name)[0]
        st["q_c"][:n] = q_c
        self.index_q[:n] = F.linear(q_c, ind.wq_index.weight)
        self.index_v[:n] = F.linear(part, ind.wv_index.weight)


def begin(sp, layer, x_own: torch.Tensor, rows: int, T: int) -> OwnInputs | None:
    """For the layer call opened by sp_shardq.begin; None: gather the input."""
    if not supported(layer) or not sp_shardq.will_capture(layer, T):
        return None
    logger.info_once(
        "VLLM_K3_SP_DSA_OWN_INPUTS: DSA input projections on own rows; only the "
        "KV and the indexer keys are gathered."
    )
    return sp_shardq.set_own_inputs(OwnInputs(sp, layer, x_own, rows, T))


def complete(
    prefix: str, index_q: torch.Tensor, own_rows: list | None, num_decode: int
) -> None:
    """Before the indexer op reads index_q and the head weights. own_rows: what
    own_topk_rows said for the step; None: every row is read."""
    st = sp_shardq.find_own_inputs(prefix, index_q)
    if st is None:
        return
    n = num_decode if own_rows is not None else st["T"]
    if n:
        st["own"].fill(st, n)
