# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""KDA layer of a prefill-only step: amd-kernels#53 (kda_prefill_h96_d128: conv + prologue, chunk scan), then the gated RMSNorm and the FP8
per-token quantization of o_proj's input in one launch. Every other step (decode, mixed, spec, graph capture) runs the stock forward."""

import torch
from einops import rearrange

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
    kFp8DynamicTokenSym,
)
from vllm.models.kimi_k3.amd.ops.kda_chunk import _hip_checkpoint_state_indices
from vllm.triton_utils import tl, triton


@triton.jit
def _gated_norm_quant_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    out_ptr,
    scale_ptr,
    eps,
    stride_g: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    QUANT_MAX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BH)[:, None]
    off = h * D + tl.arange(0, D)[None, :]
    mask = h < H
    x = tl.load(x_ptr + row * (H * D) + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + tl.arange(0, D)).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / D) + eps)
    # sigmoid(g) with the 1 ulp hardware reciprocal instead of an IEEE division
    gate = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        "=v,v",
        [1.0 + tl.exp2(g * -1.4426950408889634)],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    y = x * (rstd[:, None] * w[None, :]) * gate
    # Keep the BF16 rounding of the separate norm.
    y = y.to(x_ptr.dtype.element_ty).to(tl.float32)
    amax = tl.max(tl.max(tl.abs(y), axis=1), axis=0)
    scale = tl.maximum(amax, 1e-10) * (1.0 / QUANT_MAX)
    # AITER's per-token quantizer divides through v_rcp_f32; ties must round the same way.
    inv = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [scale], dtype=tl.float32, is_pure=True, pack=1
    )
    y = tl.minimum(tl.maximum(y * inv, -QUANT_MAX), QUANT_MAX)
    tl.store(scale_ptr + row, scale)
    tl.store(out_ptr + row * (H * D) + off, y.to(out_ptr.dtype.element_ty), mask=mask)


AKR = "/hr/agents/a5/akr3"  # amd-kernels#53 (450a01b) under its own package name, with the faster state walk (scan.py): same results bit for bit
PKG = "kda_prefill_h96_d128w"


def _kernels():
    """(blocker, host module), or None if this machine does not have the kernel: then the layer keeps the stock forward."""
    import importlib
    import logging
    import os

    try:
        import amd_kernels.attention as pkg
        from amd_kernels.attention.kda_common import prefill as route

        path = AKR + "/amd_kernels/attention"
        if path not in pkg.__path__ and os.path.isdir(path):
            pkg.__path__.append(path)
        name = "amd_kernels.attention." + PKG
        host = importlib.import_module(name + ".host")
        route._ROUTES.hosts.setdefault(
            (96, 128), name
        )  # the installed amd-kernels is older than the PR
        return route.kda_prefill_blocker, host
    except (ImportError, AttributeError) as e:
        logging.getLogger("vllm").warning(
            "KDA prefill kernel not available, stock forward stays: %r", e
        )
        return None


KERNELS = _kernels()


def _metadata(self):
    """The metadata of this layer if the step has only prefills and this path serves the layer, else None."""
    if torch.cuda.is_current_stream_capturing() or not is_forward_context_available():
        return None
    md = get_forward_context().attn_metadata
    m = md.get(self.prefix) if isinstance(md, dict) else None
    norm = self.o_norm
    ok = (
        m is not None
        and m.spec_sequence_masks is None
        and m.num_prefills > 0
        and m.num_decodes == 0
        and m.chunk_indices is not None
        and get_input_quant_key(self.o_proj) == kFp8DynamicTokenSym
        and norm.activation == "sigmoid"
        and norm.weight is not None
        and norm.bias is None
        and (self.local_num_heads, self.head_dim) == (96, 128)
        and self.gate_lower_bound is not None
    )
    return m if ok else None


def _step(m, host):
    """int32 / dense forms of the step's metadata and the kernel's chunk table, made once per step and shared by the layers."""
    step = getattr(m, "_h96_step", None)
    if step is None:
        cu = m.non_spec_query_start_loc.to(torch.int32)
        rows = m.non_spec_state_indices_tensor.to(torch.int32).contiguous()
        ci, co = m.chunk_indices.to(torch.int32), m.chunk_offsets.to(torch.int64)
        step = m._h96_step = (
            cu,
            rows,
            m.has_initial_state,
            ci,
            co,
            host._prologue.chunk_table(cu, ci, rows, m.has_initial_state),
        )
    return step


def _recurrence(self, m, mixed, g1, beta, g2, out):
    """Conv + recurrence of the step into `out`, before the norm. False, with nothing written, if the kernel does not serve the call."""
    blocker, host = KERNELS
    t = m.num_actual_tokens
    conv_state, state = self.kv_cache
    if not is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)
    w = (
        self.decode_conv1d_weight
    )  # [3, 4, 12288], refreshed by process_weights_after_loading
    if w is None:
        w = self.conv1d.weight
        w = (
            w.view(3, self.local_projection_size, w.size(-1))
            .transpose(1, 2)
            .contiguous()
        )
    w = w.float()
    cu, rows, has, ci, co, table = _step(m, host)
    ck = getattr(m, "checkpoint", None)
    kw = (
        {}
        if ck is None
        else dict(
            checkpoint_state=state,
            checkpoint_offsets=ck.checkpoint_offsets.to(torch.int32),
            checkpoint_rows=_hip_checkpoint_state_indices(ck.state_indices),
        )
    )
    mixed, g1, beta, g2, dst = mixed[:t], g1[:t], beta[:t], g2[:t], out[:t]
    why = blocker(
        mixed,
        g1,
        beta,
        g2,
        self.A_log,
        self.dt_bias,
        w,
        conv_state,
        state,
        rows,
        has,
        cu,
        ci,
        co,
        self.o_norm.weight,
        self.o_norm.eps,
        dst,
        self.gate_lower_bound,
        table=table,
        **kw,
    )
    if why is not None:
        return False
    ws = host._prologue.prologue(
        mixed,
        g1,
        beta,
        self.A_log,
        self.dt_bias,
        self.gate_lower_bound,
        self.head_dim**-0.5,
        w,
        conv_state,
        rows,
        has,
        cu,
        ci,
        table=table,
    )
    host.chunk_scan(ws, cu, co, state, rows, has, dst, **kw)
    if ck is not None:
        self._checkpoint_exporter.export(
            ck, raw_qkv=mixed, conv_state=conv_state, cu_seqlens=cu
        )
    return True


def make_function(original):
    if KERNELS is None:
        return original

    def forward(self, hidden_states, positions):
        m = _metadata(self)
        if m is None:
            return original(self, hidden_states, positions)
        lp, h, d = self.local_projection_size, self.local_num_heads, self.head_dim
        projected = self.in_proj_qkvgfab(hidden_states)[0]
        n = projected.shape[0]
        mixed, g2, f_a, beta = projected.split(
            [3 * lp, lp, d, h, self.in_proj_padding], dim=-1
        )[:4]
        g1 = rearrange(self.f_b_proj(f_a)[0], "n (h d) -> n h d", d=d)
        gate = rearrange(g2, "n (h d) -> n h d", d=d)
        out = torch.empty((n, h, d), dtype=projected.dtype, device=projected.device)
        if not _recurrence(self, m, mixed, g1, beta, gate, out):
            self._forward(
                mixed_qkv=mixed,
                g1=g1[None],
                g2=gate,
                beta=beta[None],
                core_attn_out=out[None],
            )
            return self.o_proj(out.view(n, h * d))[0]
        norm = self.o_norm
        data = torch.empty(
            (n, h * d), dtype=kFp8DynamicTokenSym.dtype, device=out.device
        )
        scale = torch.empty((n, 1), dtype=torch.float32, device=out.device)
        _gated_norm_quant_kernel[(n,)](
            out,
            g2,
            norm.weight,
            data,
            scale,
            norm.eps,
            stride_g=g2.stride(0),
            H=h,
            D=d,
            BH=triton.next_power_of_2(h),
            QUANT_MAX=get_fp8_min_max()[1],
            num_warps=4,
            num_stages=1,
        )
        return self.o_proj(
            QuantizedActivation(
                data, scale, out.dtype, torch.Size((n, h * d)), kFp8DynamicTokenSym
            )
        )[0]

    return forward
