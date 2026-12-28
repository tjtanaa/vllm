# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host side of kdk.py."""
import torch
from . import kdk
def core(qkv, f_a, beta, out_gate, alog, bias, state, offsets, slots, weight, correction, key_gate, out, lb, eps, fb, cstate, cweight, accepted):
    """qkv: raw rows of in_proj; f_a rows; cstate [slots, dim, len] bf16; cweight f32 [dim, 4]"""
    import flydsl.compiler as flyc
    assert cweight.dtype == torch.float32 and cweight.is_contiguous() and fb.is_contiguous() and slots.dtype == accepted.dtype == offsets.dtype == torch.int32 and accepted.stride(0) == 1
    l = kdk.build(correction.shape[2], weight.dtype == torch.float32); p = lambda t: t.data_ptr()
    a = (*(p(t) for t in (qkv, f_a, beta, out_gate, alog, bias, state, offsets, slots, weight, correction, key_gate, out)), qkv.stride(0), f_a.stride(0), beta.stride(0), out_gate.stride(0), state.stride(0), slots.stride(0), out.stride(0),
         float(lb), float(eps), p(fb), p(cstate), p(cweight), p(accepted), cstate.stride(0), cstate.stride(1), cstate.stride(2), slots.numel(), torch.cuda.current_stream())
    c = getattr(l, "_cf", None)
    if c is None: l._cf = flyc.compile(l, *a)
    else: c(*a)
    return out
