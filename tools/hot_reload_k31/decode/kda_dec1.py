# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""KDA layer in a draft-verify step (every request has 1 + drafts tokens, TP8 = 12 heads per rank): amd-kernels' kda_decode_fb_gate_spec does the gate
projection f_b, the causal convolution, the recurrence with its state snapshots and the gated RMSNorm in one launch. The copy under AKR adds the
(dim, state_len) conv layout to it. Every other step (prefill, mixed, plain decode) runs the stock code."""

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention

AKR = "/hr/agents/a5/akd"
PKG = "kda_decode_fb_gate_spec_ds_h12_d128"


def _kernel():
    """The kernel's host module, or None if this machine does not have it: then the layer keeps the stock forward."""
    import importlib
    import logging
    import os

    try:
        import amd_kernels.attention as pkg

        path = AKR + "/amd_kernels/attention"
        if path not in pkg.__path__ and os.path.isdir(path):
            pkg.__path__.append(path)
        return importlib.import_module(f"amd_kernels.attention.{PKG}.host")
    except (ImportError, AttributeError) as e:
        logging.getLogger("vllm").warning(
            "KDA decode kernel not available, stock forward stays: %r", e
        )
        return None


KERNEL = _kernel()


def _refill_on_reload():
    """The layer's own post-load hook runs at the end of every load and reload, after the last write to the weights. Refill in place: captured
    graphs hold the address of the copy."""
    hook = KimiK3DeltaAttention.process_weights_after_loading
    if getattr(hook, "_refills_f_b", False):
        return

    def process_weights_after_loading(self):
        w = self.__dict__.get("_f_b_bf16")
        hook(self)
        if w is not None:
            self._f_b_bf16 = w.copy_(_read_f_b(self))

    process_weights_after_loading._refills_f_b = True
    KimiK3DeltaAttention.process_weights_after_loading = process_weights_after_loading


@torch.no_grad()
def _read_f_b(self):
    return (
        self.f_b_proj(
            torch.eye(self.head_dim, dtype=torch.bfloat16, device=self.A_log.device)
        )[0]
        .t()
        .contiguous()
    )


def _f_b_weight(self):
    """The gate projection's weight as dense bf16 [1536, 128]. An online FP8 weight is read out through its own linear with the identity (which FP8
    holds exactly), once, whatever layout its kernel uses. None while a graph is captured: the eager warm-up run before it makes the copy."""
    w = self.f_b_proj.weight
    d = self.head_dim
    if w.dtype == torch.bfloat16:
        return (
            w
            if w.shape == (self.local_projection_size, d) and w.is_contiguous()
            else None
        )
    w = self.__dict__.get("_f_b_bf16")
    if w is None and not torch.cuda.is_current_stream_capturing():
        w = self._f_b_bf16 = _read_f_b(self)
    return w


def _fused(self, projected, out):
    """The step in one launch. False, with nothing written, if the kernel does not serve it."""
    m = get_forward_context().attn_metadata.get(self.prefix)
    if (
        m is None
        or m.spec_sequence_masks is None
        or m.num_prefills
        or m.num_decodes
        or m.num_accepted_tokens is None
        or self.decode_conv1d_weight is None
        or self.conv1d.bias is not None
        or self.o_norm.activation != "sigmoid"
        or self.o_norm.weight is None
        or getattr(self.o_norm, "bias", None) is not None
    ):
        return False
    n, seqs = m.num_actual_tokens, m.num_spec_decodes
    conv_state, state = self.kv_cache
    if conv_state.shape[1] != 3 * self.local_projection_size:  # (state_len, dim) layout
        conv_state = conv_state.transpose(-1, -2)
    f_b = _f_b_weight(self)
    cu, rows, acc = (
        m.spec_query_start_loc[: seqs + 1],
        m.spec_state_indices_tensor[:seqs],
        m.num_accepted_tokens[:seqs],
    )
    if (
        f_b is None
        or not cu.dtype == rows.dtype == acc.dtype == torch.int32
        or not 1 <= rows.shape[1] <= KERNEL.MAX_TOKENS
        or KERNEL.blocker(
            projected[:n], f_b, conv_state, state, rows, self.o_norm.weight, out[:n]
        )
        is not None
    ):
        return False
    KERNEL.kda_decode_fb_gate_spec(
        projected[:n],
        f_b,
        self.A_log,
        self.dt_bias,
        self.gate_lower_bound,
        self.decode_conv1d_weight,
        conv_state,
        state,
        cu,
        rows,
        acc,
        self.o_norm.weight,
        self.o_norm.eps,
        out[:n],
    )
    return True


@eager_break_during_capture
def _core(self, projected, out):
    if get_forward_context().attn_metadata is None or _fused(self, projected, out):
        return
    lp, h, d = self.local_projection_size, self.local_num_heads, self.head_dim
    mixed, g2, f_a, beta = projected.split(
        [3 * lp, lp, d, h, projected.shape[1] - 4 * lp - d - h], dim=-1
    )[:4]
    g1 = self.f_b_proj(f_a)[0].view(1, -1, h, d)
    self._forward(
        mixed_qkv=mixed,
        g1=g1,
        g2=g2.unflatten(-1, (h, d)),
        beta=beta[None],
        core_attn_out=out[None],
    )


def make_function(original):
    if KERNEL is None:
        return original
    _refill_on_reload()

    def forward(self, hidden_states, positions):
        if (
            (self.local_num_heads, self.head_dim) != (12, 128)
            or self.gate_lower_bound is None
            or not self.num_spec
        ):
            return original(self, hidden_states, positions)
        projected = self.in_proj_qkvgfab(hidden_states)[0]
        out = torch.empty(
            (projected.shape[0], 12, 128),
            dtype=projected.dtype,
            device=projected.device,
        )
        _core(self, projected, out)
        return self.o_proj(out.flatten(1))[0]

    return forward
