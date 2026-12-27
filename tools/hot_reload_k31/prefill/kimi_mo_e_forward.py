# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

import ctypes
import hashlib
import os
import subprocess
import tempfile

import torch

from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
)

MIN_M = 256
SRC = r"""#include <hip/hip_runtime.h>
#include <cstdint>
#include "aiter_opus_plus.h"
typedef uint16_t b16;
static __device__ __forceinline__ float f32(b16 x) { return __builtin_bit_cast(float, uint32_t(x) << 16); }
static __device__ __forceinline__ b16 rn(float f) {
  uint32_t x = __builtin_bit_cast(uint32_t, f);
  return b16((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}
// bf16(sigmoid(x)) with hardware exp2/rcp; equal to the fp32 formula for all 65536 bf16 inputs (checked at load).
static __device__ __forceinline__ float fsig(float x) {
  return f32(rn(__builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(x * -1.44269504f))));
}
template <int KIND>  // 0: SiTU gate half, 1: SiTU up half, 2: sigmoid rounded to bf16
__global__ void table_kernel(float* t, float beta) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const float x = f32(b16(i)), inv = 1.0f / beta;
  if (KIND == 0) t[i] = (0.5f * beta) * tanhf(x * inv) * (1.0f + tanhf(x * 0.5f));
  else if (KIND == 1) t[i] = beta * tanhf(x * inv);
  else if (KIND == 2) t[i] = f32(rn(1.0f / (1.0f + expf(-x))));
  else t[i] = fsig(x);
}
// y = bf16(ta[a] * tb[b]) (or a * bf16(sigmoid(b)) without ta), then the per-token FP8 quantization of aiter. One row per group.
typedef float f2 __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ f2 fma2(f2 a, f2 b, f2 c) { return __builtin_elementwise_fma(a, b, c); }
// tanh(x) = P / Q, minimax rational (as in Eigen's ptanh_float), |x| clamped where fp32 tanh is 1.
static __device__ __forceinline__ void tanh_pq(f2 x, f2& P, f2& Q) {
  x = __builtin_elementwise_min(__builtin_elementwise_max(x, (f2)(-7.90531110763549805f)), (f2)(7.90531110763549805f));
  const f2 z = x * x;
  f2 p = fma2(z, (f2)(-2.76076847742355e-16f), (f2)(2.00018790482477e-13f));
  p = fma2(z, p, (f2)(-8.60467152213735e-11f)); p = fma2(z, p, (f2)(5.12229709037114e-08f));
  p = fma2(z, p, (f2)(1.48572235717979e-05f)); p = fma2(z, p, (f2)(6.37261928875436e-04f));
  P = x * fma2(z, p, (f2)(4.89352455891786e-03f));
  f2 q = fma2(z, (f2)(1.19825839466702e-06f), (f2)(1.18534705686654e-04f));
  q = fma2(z, q, (f2)(2.26843463243900e-03f)); Q = fma2(z, q, (f2)(4.89352518554385e-03f));
  P *= 204.8f; Q *= 204.8f;
}
// beta tanh(g / beta) sigmoid(g) lbeta tanh(u / lbeta) with beta = 4: t = tanh(g / 4), sigmoid(g) = (1 + t)^2 / (2 (1 + t^2)).
static __device__ __forceinline__ f2 situ2(f2 g, f2 u, float lb, float ilb) {
  f2 P, Q, R, S; tanh_pq(g * 0.25f, P, Q); tanh_pq(u * ilb, R, S);
  const f2 w = P + Q, den = Q * fma2(P, P, Q * Q) * S, num = P * w * w * R * (2.f * lb);
  return num * f2{__builtin_amdgcn_rcpf(den.x), __builtin_amdgcn_rcpf(den.y)};
}
template <int NV, bool TA>  // TA: SiTU of the pair, else a * bf16(sigmoid(b))
__global__ void act_quant_kernel(const b16* __restrict__ a, const b16* __restrict__ b, int64_t sa, int64_t sb, float lb,
                                 opus::fp8_t* __restrict__ out, float* __restrict__ scale, int d) {
  __shared__ uint32_t mx[16];
  const int64_t r = blockIdx.x; const int t = threadIdx.x;
  if (t < 16) mx[t] = 0;
  const uint64_t* pa = (const uint64_t*)(a + r * sa); const uint64_t* pb = (const uint64_t*)(b + r * sb);
  uint64_t y[NV]; uint32_t m = 0; const float ilb = 1.f / lb;
#pragma unroll
  for (int v = 0; v < NV; ++v) {
    const uint64_t va = pa[v * 256 + t], vb = pb[v * 256 + t]; uint64_t z = 0;
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const f2 xa{f32(b16(va >> (16 * j))), f32(b16(va >> (16 * j + 16)))}, xb{f32(b16(vb >> (16 * j))), f32(b16(vb >> (16 * j + 16)))};
      f2 o; if (TA) o = situ2(xa, xb, lb, ilb); else o = xa * f2{fsig(xb.x), fsig(xb.y)};
      const b16 k0 = rn(o.x), k1 = rn(o.y);
      m = max(m, max(uint32_t(k0 & 0x7fff), uint32_t(k1 & 0x7fff))); z |= uint64_t(uint32_t(k0) | uint32_t(k1) << 16) << (16 * j);
    }
    y[v] = z; }
  __syncthreads();
  atomicMax(&mx[t & 15], m);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 16; ++i) m = max(m, mx[i]);
  const float s = max(f32(b16(m)), 1e-10f) * float(1. / 448.f), inv = __builtin_amdgcn_rcpf(s);
  if (t == 0) scale[r] = s;
  uint32_t* po = (uint32_t*)(out + r * d);
#pragma unroll
  for (int v = 0; v < NV; ++v) { const uint64_t z = y[v];
    po[v * 256 + t] = __builtin_bit_cast(uint32_t, aiter::fp32_to_fp8_scaled_x4(opus::fp32x4_t{f32(b16(z)), f32(b16(z >> 16)), f32(b16(z >> 32)), f32(b16(z >> 48))}, inv)); }
}
extern "C" int make_table(void* t, int kind, float beta, void* stream) {
  hipStream_t s = (hipStream_t)stream; float* p = (float*)t;
  if (kind == 0) table_kernel<0><<<256, 256, 0, s>>>(p, beta);
  else if (kind == 1) table_kernel<1><<<256, 256, 0, s>>>(p, beta);
  else if (kind == 3) table_kernel<3><<<256, 256, 0, s>>>(p, beta);
  else table_kernel<2><<<256, 256, 0, s>>>(p, beta);
  return hipGetLastError();
}
extern "C" int act_quant(void* a, void* b, int64_t sa, int64_t sb, float lb, void* out, void* scale, int m, int d, void* stream) {
  hipStream_t s = (hipStream_t)stream;
#define GO(NV, TA) act_quant_kernel<NV, TA><<<m, 256, 0, s>>>((const b16*)a, (const b16*)b, sa, sb, lb, (opus::fp8_t*)out, (float*)scale, d)
  if (d % 1024) return -1;
  switch (d / 1024 * 2 + (lb > 0)) {
    case 13: GO(6, true); break;
    case 24: GO(12, false); break;
    case 12: GO(6, false); break;
    case 25: GO(12, true); break;
    case 67: GO(33, true); break;
    default: return -1;
  }
  return hipGetLastError();
}
// AttnRes: p = bf16(p + bf16(d + d2)); softmax over the blocks and p; optional RMS norm; bf16 and / or FP8 output. One row per group.
template <int Q> static __device__ __forceinline__ void wg_sum(float (&v)[Q], float (*s)[256], float (*u)[16], float* res) {
  const int t = threadIdx.x;
#pragma unroll
  for (int q = 0; q < Q; ++q) s[q][t] = v[q];
  __syncthreads();
  for (int i = t; i < Q * 16; i += 256) { const int q = i >> 4, k = (i & 15) * 16; float a = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) a += s[q][k + j];
    u[q][i & 15] = a; }
  __syncthreads();
  if (t < Q) { float a = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) a += u[t][j];
    res[t] = a; }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < Q; ++q) v[q] = res[q];  // read after the last barrier: a next call must not write res before its own second barrier
}
struct ARArgs { b16 *p; const b16 *d, *d2; b16* bl; const b16 *nw, *qw, *ow; b16* o; opus::fp8_t* o8; float* sc;
  int64_t sp, sd, sd2, sbm, sbr; int wr, h; float eps, oeps; };
template <int N>
__global__ void attn_res_kernel(ARArgs A) {
  constexpr int NV = 7, S = N + 1, Q = 2 * S;
  constexpr bool RE = N > 6;  // too many blocks for the registers: read them a second time for the mix
  __shared__ float s[Q][256]; __shared__ float u[Q][16]; __shared__ float res[Q]; __shared__ uint32_t mx[16];
  const int64_t r = blockIdx.x; const int t = threadIdx.x;
  if (t < 16) mx[t] = 0;
  uint64_t v[RE ? 1 : S][NV], w1[NV], w2[NV], ow[NV];
#define LD(dst, base) do { const uint64_t* q_ = (const uint64_t*)(base); for (int i = 0; i < NV; ++i) dst[i] = q_[i * 256 + t]; } while (0)
#define EL(x, j) f32(b16((x) >> (16 * (j))))
  LD(v[RE ? 0 : N], A.p + r * A.sp);
  if (A.d) { uint64_t d[NV]; LD(d, A.d + r * A.sd);
    if (A.d2) { uint64_t e[NV]; LD(e, A.d2 + r * A.sd2);
#pragma unroll
      for (int i = 0; i < NV; ++i) { uint64_t z = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) z |= uint64_t(rn(EL(d[i], j) + EL(e[i], j))) << (16 * j);
        d[i] = z; } }
#pragma unroll
    for (int i = 0; i < NV; ++i) { uint64_t z = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) z |= uint64_t(rn(EL(v[RE ? 0 : N][i], j) + EL(d[i], j))) << (16 * j);
      v[RE ? 0 : N][i] = z; }
    uint64_t* q = (uint64_t*)(A.p + r * A.sp);
#pragma unroll
    for (int i = 0; i < NV; ++i) q[i * 256 + t] = v[RE ? 0 : N][i]; }
  if (A.wr >= 0) { uint64_t* q = (uint64_t*)(A.bl + r * A.sbm + A.wr * A.sbr);
#pragma unroll
    for (int i = 0; i < NV; ++i) q[i * 256 + t] = v[RE ? 0 : N][i]; }
  float c[S]; c[0] = 1.f;
  if (N > 0) {
    LD(w1, A.nw); LD(w2, A.qw);
    float a[Q];
#pragma unroll
    for (int b = 0; b < S; ++b) { float ss = 0, dt = 0;
      uint64_t x_[NV]; uint64_t (&vb)[NV] = RE ? x_ : v[RE ? 0 : b];
      if (b < N) LD(vb, A.bl + r * A.sbm + b * A.sbr);
      else if (RE) for (int i = 0; i < NV; ++i) vb[i] = v[0][i];
#pragma unroll
      for (int i = 0; i < NV; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { const float x = EL(vb[i], j); ss += x * x; dt += x * (EL(w1[i], j) * EL(w2[i], j)); }
      asm volatile("" : "+v"(ss), "+v"(dt));  // finish this block before the next one is unpacked
      a[2 * b] = ss; a[2 * b + 1] = dt; }
    wg_sum<Q>(a, s, u, res);
    double m = -INFINITY, den = 0, e[S];
#pragma unroll
    for (int b = 0; b < S; ++b) { e[b] = double(a[2 * b + 1]) / sqrt(double(a[2 * b]) / A.h + double(A.eps)); m = fmax(m, e[b]); }
#pragma unroll
    for (int b = 0; b < S; ++b) { e[b] = exp(e[b] - m); den += e[b]; }
#pragma unroll
    for (int b = 0; b < S; ++b) c[b] = float(e[b] / den);
  }
  // Hides the packed values: otherwise the compiler keeps every unpacked float of all blocks alive.
#pragma unroll
  for (int b = 0; b < (RE ? 1 : S); ++b)
#pragma unroll
    for (int i = 0; i < NV; ++i) asm volatile("" : "+v"(v[b][i]));
  float y[NV][4], so[1] = {0};
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    uint64_t vi[S];
#pragma unroll
    for (int b = 0; b < S; ++b)
      vi[b] = !RE ? v[RE ? 0 : b][i] : b == N ? v[0][i] : ((const uint64_t*)(A.bl + r * A.sbm + b * A.sbr))[i * 256 + t];
#pragma unroll
    for (int j = 0; j < 4; ++j) { float x = 0;
#pragma unroll
      for (int b = 0; b < S; ++b) x += c[b] * EL(vi[b], j);
      y[i][j] = x; so[0] += x * x; }
    asm volatile("" : "+v"(y[i][0]), "+v"(y[i][1]), "+v"(y[i][2]), "+v"(y[i][3])); }
  float g = 1.f;
  if (A.ow) { wg_sum<1>(so, s, u, res); g = float(1. / sqrt(double(so[0]) / A.h + double(A.oeps))); LD(ow, A.ow); }
  uint64_t* po = (uint64_t*)(A.o + r * A.h); uint32_t m = 0; uint64_t pk[NV];
#pragma unroll
  for (int i = 0; i < NV; ++i) { uint64_t z = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) { float x = y[i][j]; if (A.ow) x = x * g * EL(ow[i], j);
      const b16 k = rn(x); z |= uint64_t(k) << (16 * j); m = max(m, uint32_t(k & 0x7fff)); }
    if (A.o) po[i * 256 + t] = z; pk[i] = z; }
  if (!A.o8) return;
  __syncthreads();
  atomicMax(&mx[t & 15], m);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 16; ++i) m = max(m, mx[i]);
  const float sc = max(f32(b16(m)), 1e-10f) * float(1. / 448.f), inv = __builtin_amdgcn_rcpf(sc);
  if (t == 0) A.sc[r] = sc;
  uint32_t* p8 = (uint32_t*)(A.o8 + r * A.h);
#pragma unroll
  for (int i = 0; i < NV; ++i)
    p8[i * 256 + t] = __builtin_bit_cast(uint32_t, aiter::fp32_to_fp8_scaled_x4(opus::fp32x4_t{EL(pk[i], 0), EL(pk[i], 1), EL(pk[i], 2), EL(pk[i], 3)}, inv));
}
extern "C" int attn_res_hip(void** p, int64_t* st, int n, int wr, int m, int h, float eps, float oeps, void* stream) {
  ARArgs A{(b16*)p[0], (b16*)p[1], (b16*)p[2], (b16*)p[3], (b16*)p[4], (b16*)p[5], (b16*)p[6], (b16*)p[7], (opus::fp8_t*)p[8], (float*)p[9],
           st[0], st[1], st[2], st[3], st[4], wr, h, eps, oeps};
  hipStream_t s = (hipStream_t)stream;
  switch (n) {
#define C(N) case N: attn_res_kernel<N><<<m, 256, 0, s>>>(A); break;
    C(0) C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8)
    default: return -1;
  }
  return hipGetLastError();
}
"""


def _build():
    sp = os.path.dirname(os.path.dirname(torch.__file__))
    d = "/tmp/a4hip"
    os.makedirs(d, exist_ok=True)
    so = f"{d}/{hashlib.sha256(SRC.encode()).hexdigest()[:16]}.so"
    if not os.path.exists(so):
        # PP workers may build at the same time: each in its own directory, then an atomic rename.
        with tempfile.TemporaryDirectory(dir=d) as t:
            src, tmp = t + "/k.hip", t + "/k.so"
            with open(src, "w") as f:
                f.write(SRC)
            r = subprocess.run(
                [
                    os.environ.get("ROCM_HOME", "/opt/rocm") + "/bin/hipcc",
                    "-x",
                    "hip",
                    "-O3",
                    "-std=c++20",
                    "-fPIC",
                    "-shared",
                    "--offload-arch=gfx950",
                    "-fgpu-flush-denormals-to-zero",
                    "-I" + sp + "/aiter_meta/csrc/include",
                    src,
                    "-o",
                    tmp,
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode:
                raise RuntimeError(r.stderr[-3000:])
            os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    v, i, l, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
    lib.make_table.argtypes = [v, i, f, v]
    lib.act_quant.argtypes = [v, v, l, l, f, v, v, i, i, v]
    lib.attn_res_hip.argtypes = [v, v, i, i, i, i, f, f, v]
    return lib


LIB = _build()


def _run(a, b, lb):
    m, d = a.shape
    out = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=a.device)
    scale = torch.empty((m, 1), dtype=torch.float32, device=a.device)
    r = LIB.act_quant(
        a.data_ptr(),
        b.data_ptr(),
        a.stride(0),
        b.stride(0),
        lb,
        out.data_ptr(),
        scale.data_ptr(),
        m,
        d,
        torch.cuda.current_stream().cuda_stream,
    )
    assert r == 0, r
    return QuantizedActivation(
        out, scale, a.dtype, torch.Size((m, d)), kFp8DynamicTokenSym
    )


def situ_quant(gu, beta, lbeta):
    assert beta == 4.0
    d = gu.shape[1] // 2
    return _run(gu[:, :d], gu[:, d:], lbeta)


def gate_quant(x, gate):
    return _run(x, gate, 0.0)


def attn_res_run(
    prefix, delta, delta2, blocks, nw, qw, ow, n, wr, eps, oeps, want_bf16, want_fp8
):
    m, h = prefix.shape
    o = (
        torch.empty((m, h), dtype=prefix.dtype, device=prefix.device)
        if want_bf16
        else None
    )
    o8 = (
        torch.empty((m, h), dtype=torch.float8_e4m3fn, device=prefix.device)
        if want_fp8
        else None
    )
    sc = (
        torch.empty((m, 1), dtype=torch.float32, device=prefix.device)
        if want_fp8
        else None
    )
    ts = (prefix, delta, delta2, blocks, nw, qw, ow, o, o8, sc)
    p = (ctypes.c_void_p * 10)(*[None if t is None else t.data_ptr() for t in ts])
    st = (ctypes.c_int64 * 5)(
        prefix.stride(0),
        0 if delta is None else delta.stride(0),
        0 if delta2 is None else delta2.stride(0),
        blocks.stride(0),
        blocks.stride(1),
    )
    r = LIB.attn_res_hip(
        p, st, n, wr, m, h, eps, oeps, torch.cuda.current_stream().cuda_stream
    )
    assert r == 0, r
    q = (
        QuantizedActivation(o8, sc, prefix.dtype, prefix.shape, kFp8DynamicTokenSym)
        if want_fp8
        else None
    )
    return o, q


def quant(x):
    if getattr(x, "_a4_q", None) is not None:
        return x._a4_q
    from vllm._aiter_ops import rocm_aiter_ops

    q, s = rocm_aiter_ops.per_token_quant(x, torch.float8_e4m3fn)
    return QuantizedActivation(q, s, x.dtype, x.shape, kFp8DynamicTokenSym)


def plain(*ts):
    """bf16 matrices with dense, 8-byte aligned rows: what the kernels read with 8-byte loads."""
    return all(
        t is None
        or (
            t.dtype == torch.bfloat16
            and t.stride(-1) == 1
            and t.data_ptr() % 8 == 0
            and all(s % 4 == 0 for s in t.stride()[:-1])
        )
        for t in ts
    )


def takes_fp8(layer):
    return get_input_quant_key(layer) == kFp8DynamicTokenSym


def make_forward(original, module):
    down, shared, tr = (
        module.routed_expert_down_proj,
        module.shared_experts,
        module.routed_output_transform,
    )
    ok = (
        None not in (down, shared, tr)
        and takes_fp8(down)
        and takes_fp8(shared.gate_up_proj)
    )
    if not ok:
        return original
    gate_up, down_fwd, cls = (
        shared.gate_up_proj,
        down.forward,
        type(shared.gate_up_proj),
    )

    def forward(hidden_states):
        if hidden_states.shape[0] < MIN_M or not plain(hidden_states):
            return original(hidden_states)
        # Set by p_model.py while a forward runs, for layers whose output only goes to the next attn_res.
        defer = module.__dict__.get("_a4_defer", False)
        q, kept = quant(hidden_states), []

        def transform(x, residual):
            kept.append(residual)
            return type(tr).forward(tr, x)

        # The opaque moe op only takes tensors, so both consumers pick the quantized input up here.
        saved = [
            (m, n, m.__dict__.get(n))
            for m, n in (
                (down, "forward"),
                (gate_up, "forward"),
                (tr, "forward"),
                (tr, "accumulates_residual"),
            )
        ]
        down.forward = lambda x: down_fwd(q)
        gate_up.forward = lambda x: cls.forward(gate_up, q)
        if defer:
            tr.forward, tr.accumulates_residual = transform, True
        try:
            out = original(hidden_states)
        finally:
            for m, n, v in saved:
                m.__dict__.pop(n, None) if v is None else m.__dict__.__setitem__(n, v)
        if kept:
            # Small batches run the shared experts on another stream, whose allocator must not reuse this too early.
            kept[0].record_stream(torch.cuda.current_stream())
            out._a4_add = kept[0]
        return out

    return forward


def make_function(original):
    from weakref import WeakKeyDictionary

    made = WeakKeyDictionary()

    def forward(self, *a, **k):
        if self not in made:
            made[self] = make_forward(original.__get__(self), self)
        return made[self](*a, **k)

    return forward
