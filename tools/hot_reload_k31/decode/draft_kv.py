# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""QK norm + RoPE + KV cache write of the DFlash / DSpark draft in one launch each, on ROCm with TRITON_ATTN. vLLM has this fusion for CUDA with
FlashInfer (PR #72349); for ROCm PR #75359 (open) fuses norm and RoPE of the query block, not the cache write and not the context path. Two targets:
python:vllm.model_executor.models.qwen3_dflash:DFlashQwen3Attention.forward
  query block, per layer: copy, norm, copy, norm, RoPE, cache write -> 1 launch (new Triton kernel, same steps and rounding).
python:vllm.model_executor.models.qwen3_dflash:DFlashQwen3Model.precompute_and_store_context_kv
  context rows, all layers: copy, norm, repeat, RoPE, one cache write per layer -> 1 launch: vLLM's own store_context_kv, which writes the same
  cache layout as TRITON_ATTN uses.
bf16 model and bf16 cache, full NeoX RoPE, any number of requests and draft tokens. Every other case (fp8 cache, v_scale, DCP) runs the original."""

import torch

from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.models.common.ops.draft_context_kv import (
    shared_slot_mapping,
    store_context_kv,
)
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["ROWS", "NUM_SLOTS"])
def _draft_qkv_kernel(
    QKV,
    STRIDE,
    Q_OUT,
    Q_WEIGHT,
    K_WEIGHT,
    POSITIONS,
    ROPE,
    CACHE,
    SLOTS,
    ROWS,
    NUM_SLOTS,
    BLOCK_STRIDE,
    HEAD_STRIDE,
    TOKEN_STRIDE,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    head = tl.program_id(1)
    col = tl.arange(0, DIM)
    is_q = head < Q_HEADS
    mask = (row[:, None] < ROWS) & (col[None, :] < DIM)
    x = tl.load(QKV + row[:, None] * STRIDE + head * DIM + col[None, :], mask, 0).to(
        tl.float32
    )
    q_weight = tl.load(Q_WEIGHT + col).to(tl.float32)
    k_weight = tl.load(K_WEIGHT + col).to(tl.float32)
    weight = tl.where(is_q, q_weight, k_weight)
    x = x * tl.rsqrt(tl.sum(x * x, 1) / DIM + EPS)[:, None] * weight[None, :]
    x = x.to(QKV.dtype.element_ty).to(tl.float32)
    half: tl.constexpr = DIM // 2
    second = col >= half
    other = tl.gather(x, tl.broadcast_to(((col + half) % DIM)[None, :], (4, DIM)), 1)
    position = tl.load(POSITIONS + row, row < ROWS, 0).to(tl.int64)
    cosine = tl.load(
        ROPE + position[:, None] * DIM + (col % half)[None, :], mask, 0
    ).to(tl.float32)
    sine = tl.load(
        ROPE + position[:, None] * DIM + half + (col % half)[None, :], mask, 0
    ).to(tl.float32)
    x = tl.where(
        second[None, :],
        tl.fma(other, sine, x * cosine),
        tl.fma(x, cosine, -other * sine),
    )
    if is_q:
        tl.store(
            Q_OUT + row[:, None] * (Q_HEADS * DIM) + head * DIM + col[None, :], x, mask
        )
    else:
        slot = tl.load(SLOTS + row, (row < ROWS) & (row < NUM_SLOTS), -1).to(tl.int64)
        kv_mask = mask & (slot[:, None] >= 0)
        address = (
            slot[:, None] // PAGE * BLOCK_STRIDE
            + slot[:, None] % PAGE * TOKEN_STRIDE
            + (head - Q_HEADS) * HEAD_STRIDE
            + col[None, :]
        )
        value = tl.load(
            QKV + row[:, None] * STRIDE + (head + KV_HEADS) * DIM + col[None, :],
            kv_mask,
            0,
        )
        tl.store(CACHE + address, x, kv_mask)
        tl.store(CACHE + address + DIM, value, kv_mask)


def _plain(attn_module):
    """This layer's norm, RoPE and cache are the ones the kernels compute."""
    attn, rope = attn_module.attn, attn_module.rotary_emb
    return (
        attn.attn_backend.get_name() == "TRITON_ATTN"
        and attn.kv_sharing_target_layer_name is None
        and attn.impl.dcp_world_size == 1
        and attn.kv_cache_dtype in ("auto", "bfloat16")
        and not attn.impl._is_per_token_head_quant
        and attn_module.v_scale is None
        and attn.query_quant is None
        and all(
            type(n) is RMSNorm
            and n.has_weight
            and n.variance_size_override is None
            and n.weight.dtype == torch.bfloat16
            for n in (attn_module.q_norm, attn_module.k_norm)
        )
        and attn_module.q_norm.variance_epsilon == attn_module.k_norm.variance_epsilon
        and isinstance(rope, RotaryEmbedding)
        and type(rope).forward_cuda is RotaryEmbedding.forward_cuda
        and rope.is_neox_style
        and rope.rotary_dim == attn_module.head_dim
        and attn_module.head_dim in (32, 64, 128, 256)
    )


def _cache_ok(cache, heads, dim):
    return (
        cache is not None
        and cache.dim() == 4
        and cache.dtype == torch.bfloat16
        and cache.shape[1] == heads
        and cache.shape[3] == 2 * dim
        and cache.stride(3) == 1
    )


def draft_qkv(
    qkv, q_weight, k_weight, positions, rope, cache, slots, q_heads, kv_heads, dim, eps
):
    q = torch.empty((qkv.shape[0], q_heads * dim), dtype=qkv.dtype, device=qkv.device)
    _draft_qkv_kernel[(triton.cdiv(qkv.shape[0], 4), q_heads + kv_heads)](
        qkv,
        qkv.stride(0),
        q,
        q_weight,
        k_weight,
        positions,
        rope,
        cache,
        slots,
        qkv.shape[0],
        slots.numel(),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        DIM=dim,
        PAGE=cache.shape[2],
        EPS=eps,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q


def _forward(original):
    def forward(self, positions, hidden_states):
        if (
            not _plain(self)
            or hidden_states.dtype != torch.bfloat16
            or positions.dim() != 1
            or positions.dtype != torch.int64
        ):
            return original(self, positions, hidden_states)
        slots, cache, rope = (
            get_attention_context(self.attn.layer_name)[3],
            self.attn.kv_cache,
            self.rotary_emb.cos_sin_cache,
        )
        if (
            slots is None
            or slots.stride(0) != 1
            or rope.dtype != torch.bfloat16
            or not _cache_ok(cache, self.num_kv_heads, self.head_dim)
        ):
            return original(self, positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        q = draft_qkv(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            positions,
            rope,
            cache,
            slots,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.q_norm.variance_epsilon,
        )
        output, _ = self.o_proj(self.attn(q, None, None))
        return output

    return forward


def _context(original):
    tables = {}

    def precompute_and_store_context_kv(
        self, context_states, context_positions, context_slot_mapping=None
    ):
        slots, caches = (
            shared_slot_mapping(context_slot_mapping),
            [a.kv_cache for a in self._attn_layers],
        )
        key = tuple(c.data_ptr() if c is not None else 0 for c in caches)
        plain = (
            slots is not None
            and slots.stride(0) == 1
            and context_states.dtype == torch.bfloat16
            and all(_plain(layer.self_attn) for layer in self.layers)
            and self._rope_cos_sin_cache.dtype == torch.bfloat16
            and all(_cache_ok(c, self._num_kv_heads, self._head_dim) for c in caches)
            and len({(c.shape, c.stride()) for c in caches}) == 1
            and (
                key in tables or not torch.cuda.is_current_stream_capturing()
            )  # a graph must not replay the copy of the pointer table
        )
        if not plain:
            return original(
                self, context_states, context_positions, context_slot_mapping
            )
        if key not in tables:
            tables[key] = torch.tensor(
                key, dtype=torch.int64, device=context_states.device
            )
        kv = self._project_context_kv_token_major(
            context_states,
            context_states.shape[0],
            self._num_attn_layers,
            self._num_kv_heads,
            self._head_dim,
        )
        store_context_kv(
            kv.contiguous(),
            self._k_norm_weights,
            context_positions,
            self._rope_cos_sin_cache,
            tables[key],
            slots,
            caches[0],
            self._rms_norm_eps,
        )

    return precompute_and_store_context_kv


def make_function(original):
    return {"forward": _forward, "precompute_and_store_context_kv": _context}[
        original.__name__
    ](original)
