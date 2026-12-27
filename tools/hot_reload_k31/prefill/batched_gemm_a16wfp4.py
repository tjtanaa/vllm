# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""Batched GEMM of MLA (W_UK and W_UV), bf16 activations x MXFP4 weights, bit-identical to AITER's Triton batched_gemm_a16wfp4: the
quantized rows, the weights and the products stay in the registers of one wave, and results leave as full cache lines."""

import ctypes
import hashlib
import os
import subprocess
import tempfile

import torch

SRC = r"""#include <hip/hip_runtime.h>
#include <cstdint>
// Y[m, b] = X[m, b] @ W[b]^T, X bf16 quantized to MXFP4 on the fly, W MXFP4. One wave holds all of W[b] in registers and walks over
// 16-row tiles. A lane owns 32 consecutive K values of one row, which is one MXFP4 block, so quantizing needs no exchange.
#ifndef TILES
#define TILES 16
#endif
typedef uint32_t u32;
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int i8 __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef u32 b8 __attribute__((ext_vector_type(2)));
typedef __bf16 b2 __attribute__((ext_vector_type(2)));
#define G_ __attribute__((address_space(1)))
#define FI __device__ __forceinline__
#define UNROLL _Pragma("unroll")
struct P { const char *x, *w, *ws; char* y; const float* ys; int64_t xb, xm, wb, wn, sb, sn, sk, yb, ym; int M; };  // strides in bytes
FI i8 wide(i4 x) { return __builtin_shufflevector(x, x, 0, 1, 2, 3, -1, -1, -1, -1); }
FI u32 pk(float a, float b) { u32 r; asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
FI float amax2(float m, u32 w) { return __builtin_fmaxf(m, __builtin_fmaxf(__builtin_fabsf(__uint_as_float(w << 16)), __builtin_fabsf(__uint_as_float(w & 0xffff0000u)))); }
template <int KS, int NG> __global__ __launch_bounds__(64) void bmm(P p) {
  __shared__ __align__(16) char mem[NG * 512]; const auto buf = (__attribute__((address_space(3))) char*)mem;
  const int L = threadIdx.x, row = L % 16, c = L / 16;
    const int hb = blockIdx.x, t0 = blockIdx.y * TILES, nt
 = (p.M + 15) / 16;
  i4 W[NG][KS]; int S[NG][KS]; const float inv = p.ys ? 1.0f / *p.ys : 1.0f;
  UNROLL for (int n = 0; n < NG; ++n) UNROLL for (int k = 0; k < KS; ++k) {
    W[n][k] = *(const G_ i4*)(p.w + hb * p.wb + (n * 16 + row) * p.wn + k * 64 + c * 16);
    S[n][k] = *((const G_ uint8_t*)p.ws + hb * p.sb + (n * 16 + row) * p.sn + (k * 4 + c) * p.sk); }
  i4 X[KS][4];
  auto get = [&](int t) { const int r = t * 16 + row; const G_ char* s = (const G_ char*)p.x + hb * p.xb + (r < p.M ? r : p.M - 1) * p.xm + c * 64;
    UNROLL for (int k = 0; k < KS; ++k) UNROLL for (int i = 0; i < 4; ++i) X[k][i] = *(const G_ i4*)(s + k * 256 + i * 16); };
  get(t0);
  for (int t = t0;;) {
    i4 a[KS]; int sa[KS];
    UNROLL for (int k = 0; k < KS; ++k) {
      float m = 0; UNROLL for (int i = 0; i < 4; ++i) UNROLL for (int j = 0; j < 4; ++j) m = amax2(m, X[k][i][j]);
      int e = int((__float_as_uint(m) + 0x200000) >> 23) - 2; e = e < 0 ? 0 : e; sa[k] = e;     // 2^floor(log2(rounded max)) / 4
      const float sc = __uint_as_float(u32(e < 1 ? 1 : e) << 23);
      UNROLL for (int i = 0; i < 4; ++i) { u32 q = 0;  // 8 values
#define Q_(j) { const u32 z = X[k][i][j]; q = __builtin_amdgcn_cvt_scalef32_pk_fp4_bf16(q, __builtin_bit_cast(b2, z), sc, j); }
        Q_(0); Q_(1); Q_(2); Q_(3); a[k][i] = q; }
    }
    const int me = t; const bool more = ++t < t0 + TILES && t < nt; if (more) get(t);
    // Through local memory, so that every store writes whole rows (64 x 16 bytes in order). The XOR keeps the 16 rows off the same banks.
    const auto lds = [&](int byte, int rw) { return buf + rw * NG * 32 + (byte ^ (rw & 3) * 32); };
    UNROLL for (int n = 0; n < NG; ++n) { f4 C{0, 0, 0, 0};
      UNROLL for (int k = 0; k < KS; ++k) C = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(wide(W[n][k]), wide(a[k]), C, 4, 4, 0, S[n][k], 0, sa[k]);
      C *= inv; *(__attribute__((address_space(3))) b8*)lds(n * 32 + c * 8, row) = b8{pk(C.x, C.y), pk(C.z, C.w)};
}
    __syncthreads();
    UNROLL for (int q = 0; q < NG / 2; ++q) {
      const int at = q * 1024 + L * 16, rw = at / (NG * 32), byte = at % (NG * 32), r = me * 16 + rw;
      const i4 v = *(const __attribute__((address_space(3))) i4*)lds(byte, rw);
      if (r < p.M) *(G_ i4*)((G_ char*)p.y + hb * p.yb + r * p.ym + byte) = v; }
    __syncthreads();
    if (!more) break;
  }
}
extern "C" int bmm_run(P* p, int B, int K, int N, void* stream) {
  const dim3 g(B, (p->M + 16 * TILES - 1) / (16 * TILES));
  if (K == 128 && N == 512) bmm<1, 32><<<g, 64, 0, (hipStream_t)stream>>>(*p);
  else if (K == 512 && N == 128) bmm<4, 8><<<g, 64, 0, (hipStream_t)stream>>>(*p); else return -1;
  return hipGetLastError();
}
"""


class P(ctypes.Structure):
    _fields_ = (
        [(x, ctypes.c_void_p) for x in ("x", "w", "ws", "y", "ys")]
        + [
            (x, ctypes.c_int64)
            for x in ("xb", "xm", "wb", "wn", "sb", "sn", "sk", "yb", "ym")
        ]
        + [("M", ctypes.c_int)]
    )


def _build():
    d = "/tmp/a4hip"
    os.makedirs(d, exist_ok=True)
    so = f"{d}/{hashlib.sha256(SRC.encode()).hexdigest()[:16]}.so"
    if not os.path.exists(so):
        # Several workers may build at the same time: each in its own directory, then an atomic rename.
        with tempfile.TemporaryDirectory(dir=d) as t:
            with open(t + "/k.hip", "w") as f:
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
                    t + "/k.hip",
                    "-o",
                    t + "/k.so",
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode:
                raise RuntimeError(r.stderr[-3000:])
            os.replace(t + "/k.so", so)
    return ctypes.CDLL(so)


LIB = _build()


def make_function(original):
    def batched_gemm_a16wfp4(
        X, W, w_scale, Y=None, transpose_bm=False, prequant=False, y_scale=None
    ):
        B, M, K = X.shape
        N = W.shape[1]
        ok = (
            transpose_bm
            and prequant
            and M >= 256
            and (K, N) in ((128, 512), (512, 128))
            and tuple(W.shape) == (B, N, K // 2)
            and tuple(w_scale.shape) == (B, N, K // 32)
            and X.dtype == torch.bfloat16
            and W.dtype == w_scale.dtype == torch.uint8
            and X.stride(2) == W.stride(2) == 1
            and (
                Y is None
                or (
                    Y.dtype == torch.bfloat16
                    and tuple(Y.shape) == (M, B, N)
                    and Y.stride(2) == 1
                    and Y.data_ptr() % 4 == 0
                )
            )
            and X.data_ptr() % 4 == 0
            and W.data_ptr() % 4 == 0
            and X.stride(0) % 2 == X.stride(1) % 2 == 0
            and (Y is None or Y.stride(0) % 2 == Y.stride(1) % 2 == 0)
            and W.stride(0) % 4 == W.stride(1) % 4 == 0
            and (
                y_scale is None
                or (y_scale.dtype == torch.float32 and y_scale.numel() == 1)
            )
        )
        if not ok:
            return original(
                X,
                W,
                w_scale,
                Y=Y,
                transpose_bm=transpose_bm,
                prequant=prequant,
                y_scale=y_scale,
            )
        y = (
            torch.empty((M, B, N), dtype=torch.bfloat16, device=X.device)
            if Y is None
            else Y
        )
        p = P(
            X.data_ptr(),
            W.data_ptr(),
            w_scale.data_ptr(),
            y.data_ptr(),
            None if y_scale is None else y_scale.data_ptr(),
            X.stride(0) * 2,
            X.stride(1) * 2,
            W.stride(0),
            W.stride(1),
            w_scale.stride(0),
            w_scale.stride(1),
            w_scale.stride(2),
            y.stride(1) * 2,
            y.stride(0) * 2,
            M,
        )
        r = LIB.bmm_run(
            ctypes.byref(p),
            B,
            K,
            N,
            ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
        )
        assert r == 0, r
        return y

    return batched_gemm_a16wfp4
