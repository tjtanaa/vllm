# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""host side of frk.py (rough)"""
import sys, functools, struct, torch
from . import fsk as frk
from amd_kernels.gemm.bf16_latent_down_mxfp4_quant_k7168_n3584 import host as DH
from amd_kernels.moe.router_sigmoid_bias_top16_e896_h7168 import host as RH
WS = {}; XPF = 4; WHAT = 9
@functools.cache
def kern(mt, xcd): return frk.compile_front(mt, 4, int(xcd), XPF, WHAT)
def launch(x, wd, wr, bias, codes, scales, ow, oid, aux, wsh, so, wdn, sh, ws=None):
    m = x.shape[0]; mt = (m + 15) // 16; assert so.numel() >= mt * 16 * 768; st = torch.cuda.current_stream(); dev = x.device; k = (dev.index, st.cuda_stream, m)
    if ws is None and k not in WS:
        z = lambda n, t: torch.zeros(n, dtype=t, device=dev)
        WS[k] = (z(frk.partial_bytes(mt, 4), torch.uint8), z(frk.TILES * frk.CNT_STRIDE, torch.uint8), z(4 * 16 * mt * 896, torch.int32), z(256, torch.int32), z(RH.WORKSPACE_WORDS, torch.int32), z(56 * 4 * 2 * mt * 1024, torch.uint8))
    p, c, pr, fl, aw, ps = ws or WS[k]
    DH._run(kern(mt, DH._xcd_local(dev)), x.data_ptr(), wd.data_ptr(), codes.data_ptr(), scales.data_ptr(), codes.data_ptr(), p.data_ptr(), c.data_ptr(),
            wr.data_ptr(), pr.data_ptr(), fl.data_ptr(), bias.data_ptr(), ow.data_ptr(), oid.data_ptr(), aw.data_ptr(), aux["sorted_token_ids"].data_ptr(), aux["sorted_weights"].data_ptr(),
            aux["sorted_expert_ids"].data_ptr(), aux["num_valid_ids"].data_ptr(), aux["m_indices"].data_ptr(), aux["reverse_sorted"].data_ptr(), wsh.data_ptr(), ps.data_ptr(), so.data_ptr(), wdn.data_ptr(), sh.data_ptr(), m, ow.stride(0), RH._bits(1.0), RH.aux_capacity(m), st)
    return pr
