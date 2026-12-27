# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""Sparse MLA query: the W_UK bmm writes its 512 columns straight into the 576-wide query rows; only the 64 RoPE columns are copied."""

import torch

from vllm._aiter_ops import rocm_aiter_ops


def make_function(original):
    def _prepare_mqa_query(
        self, mqa_q, qrep_decode, fused_q_heads=None, gather_query=None
    ):
        row = getattr(self.impl, "q_concat_buffer", None)
        m, n, L = mqa_q.shape[0], mqa_q.shape[1], self.kv_lora_rank
        # gather_query is only passed by forward_impl, which reads the query right away. prepare_mqa_query keeps it across other
        # users of the shared workspace, so it must not get a view of q_concat_buffer.
        if (
            gather_query is None
            or m < 256
            or row is None
            or row.dtype != torch.bfloat16
            or mqa_q.dtype != torch.bfloat16
            or fused_q_heads is not None
            or self.kv_cache_dtype != "fp8_ds_mla"
            or not self.is_aiter_triton_fp4_bmm_enabled
            or self.q_pad_num_heads is not None
            or self.impl.supports_quant_query_input
            or self.impl.dcp_world_size > 1
            or getattr(self.impl, "use_hisparse", False)
            or row.ndim != 3
            or m > row.shape[0]
            or tuple(row.shape[1:]) != (n, L + self.qk_rope_head_dim)
        ):
            return original(
                self,
                mqa_q,
                qrep_decode,
                fused_q_heads,
                True if gather_query is None else gather_query,
            )
        row = row[:m]
        q, q_pe = mqa_q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q = q.transpose(0, 1)
        rocm_aiter_ops.batched_gemm_a16wfp4(
            q,
            self.W_K,
            self.W_K_scale,
            row[..., :L],
            transpose_bm=True,
            prequant=True,
            y_scale=self._q_scale,
        )
        self._apply_lora_projection(q, row[..., :L], is_query=True)
        row[..., L:].copy_(q_pe)
        return row

    return _prepare_mqa_query
