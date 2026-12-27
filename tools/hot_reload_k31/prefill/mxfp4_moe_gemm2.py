# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""MoE GEMM2 (a4w4, reduce) and its top-k reduction as two HIP kernels that hand the route rows over in 24 instead of 32 bytes per
16 values (one exponent, 11-bit mantissas: closer to the fp32 rows than bf16). This half: GEMM2. Needs p_red.py too."""

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile

import torch

SRC = r"""#include <hip/hip_runtime.h>
#include <cstdint>
// MoE GEMM2 (a4w4) + top-k reduction. One wave per SIMD, persistent workgroups of 4 waves, tile 128 sorted rows x 512 columns.
// The K loop is a pipeline over 128-wide steps: weights and rows of step s + P are requested while step s computes, also across tiles.
// 32-row groups that hold only sort padding are skipped. Route rows go to the reduction as groups of 16 values with a common
// exponent and 11-bit mantissas (24 bytes, bf16 would take 32): step = 2^-10 of the largest value of the group.
#ifndef P
#define P 2
#endif
#ifndef KSIZE
#define KSIZE 3072  // multiple of 512
#endif
#ifndef GROUPS
#define GROUPS 8
#endif
typedef int i4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32;
typedef const __attribute__((address_space(4))) int* cptr;
#define G_ __attribute__((address_space(1)))
#define FI __device__ __forceinline__
#define UNROLL _Pragma("unroll")
constexpr int BM = 128, NJ = 8, BN = NJ * 64, R = P + 1, NG = BM / 16;
struct Args { const char *aq, *as, *bq, *bs; const int *eids, *cumsum, *ids; const float* w; char* out; int* plan; int M, K, N, topk; };
template <class T> FI T* uni(T* p) {
  const uint64_t x = (uint64_t)p;
  return (T*)(uint64_t(u32(__builtin_amdgcn_readfirstlane(int(x >> 32)))) << 32 | u32(__builtin_amdgcn_readfirstlane(int(x))));
}
FI int uni(int x) { return __builtin_amdgcn_readfirstlane(x); }
typedef int i8 __attribute__((ext_vector_type(8)));
FI i8 wide(i4 x) { return __builtin_shufflevector(x, x, 0, 1, 2, 3, -1, -1, -1, -1); }  // fp4 operands use the low half
template <int BA, int BB> FI f4 mma(i4 w, i4 a, f4 c, int sw, int sa) {  // first operand: weights, second: rows
#define M_(x, y) if constexpr (BA == x && BB == y) return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(wide(w), wide(a), c, 4, 4, x, sw, y, sa)
  M_(0, 0); M_(0, 1); M_(0, 2); M_(0, 3); M_(1, 0); M_(1, 1); M_(1, 2); M_(1, 3);
  M_(2, 0); M_(2, 1); M_(2, 2); M_(2, 3); M_(3, 0); M_(3, 1); M_(3, 2); M_(3, 3);
}
template <int N> FI void wait_vm() { asm volatile("s_waitcnt vmcnt(%0)" : : "n"(N > 63 ? 63 : N) : "memory"); }
FI void dma(const G_ char* src, int lds) {  // 16 bytes per lane, global -> local memory
  __builtin_amdgcn_global_load_lds((G_ void*)src, (__attribute__((address_space(3))) void*)(uintptr_t)u32(lds), 16, 0, 0);
}
// Local reads are assembly: the compiler would wait for the newest global -> local copy, not for the one of this step.
FI void read8(i4* a, int p) {
  asm volatile("ds_read_b128 %0, %8 offset:0\n\tds_read_b128 %1, %8 offset:1024\n\tds_read_b128 %2, %8 offset:2048\n\tds_read_b128 %3, %8 offset:3072\n\tds_read_b128 %4, %8 offset:4096\n\tds_read_b128 %5, %8 offset:5120\n\tds_read_b128 %6, %8 offset:6144\n\tds_read_b128 %7, %8 offset:7168\n\ts_waitcnt lgkmcnt(0)"
               : "=&v"(a[0]), "=&v"(a[1]), "=&v"(a[2]), "=&v"(a[3]), "=&v"(a[4]), "=&v"(a[5]), "=&v"(a[6]), "=&v"(a[7]) : "v"(p) : "memory");
}
constexpr int IDS = 5;                                                              // step that also requests token ids and weights
constexpr int cnt(int s) { return NJ + NG / 4 + (s % 2 ? 0 : NG / 2 + NJ / 2) + (s == IDS ? 2 * NG : 0); }  // loads per step, the A -> LDS ones last
constexpr int later(int s, int KT, bool wrap) { int c = 0; for (int j = 1; j < P; ++j) c += s + j < KT ? cnt(s + j) : wrap ? cnt(s + j - KT) : 0; return c; }
template <int I, int E, class F> FI void sfor(F&& f) { if constexpr (I < E) { f(std::integral_constant<int, I>{}); sfor<I + 1, E>(f); } }
struct Tile { const G_ char *a, *b, *sa, *sb; int m, n, g; };  // g: 32-row groups in use
template <class T> FI G_ T* gl(T* p) { return (G_ T*)uni(p); }
// List of tiles: first block of every pair of blocks of one expert | 32-row groups in use << 24.
__global__ __launch_bounds__(256) void plan_g2(Args A) {
  __shared__ int cnt[4];
  const int t = threadIdx.x, w = t / 64, mb = A.cumsum[0] / 128; int base = 0;
  for (int r = 0; r * 256 < mb; ++r) {
    const int m = r * 256 + t; bool head = false; int g = 0;
    if (m < mb) {
      const int e = A.eids[m]; int c = 0;
      while (c < m && A.eids[m - 1 - c] == e) ++c;
      head = BM == 128 || c % 2 == 0;
      if (head) for (int i = 0; i < (BM == 256 && m + 1 < mb && A.eids[m + 1] == e ? 8 : 4); ++i) {
        const u32 x = A.ids[m * 128 + i * 32]; g += int(x & 0xffffff) < A.M && int(x >> 24) < A.topk; }
      head = head && g;
    }
    const uint64_t k = __ballot(head);
    if (t % 64 == 0) cnt[w] = __popcll(k);
    __syncthreads();
    int o = base + __popcll(k & ((1ull << (t % 64)) - 1));
    for (int i = 0; i < 4; ++i) { if (i < w) o += cnt[i]; base += cnt[i]; }
    if (head) A.plan[1 + o] = m | g << 24;
    __syncthreads();
  }
  if (!t) A.plan[0] = base;
}
typedef u32 u3 __attribute__((ext_vector_type(3)));
// 16 values -> 8-bit exponent + 16 x 11 bits. Exponent code 255: a value was not finite, all 16 read back as NaN.
FI void pack16(const float* v, u32* w) {
  float mx = 0, sum = 0; UNROLL for (int i = 0; i < 16; ++i) { const float a = __builtin_fabsf(v[i]); mx = __builtin_fmaxf(mx, a); sum += a; }
  int e = __builtin_amdgcn_frexp_expf(mx); e = e < -126 ? -126 : e;
  UNROLL for (int i = 0; i < 6; ++i) w[i] = 0;
  w[0] = sum <= 3.4e38f ? u32(e + 126) : 255u;
  UNROLL for (int i = 0; i < 16; ++i) {
    int q = int(__builtin_rintf(__builtin_amdgcn_ldexpf(v[i], 10 - e))); q = q > 1023 ? 1023 : q < -1023 ? -1023 : q;
    const int b = 8 + 11 * i, k = b / 32, sh = b % 32; const u32 x = u32(q) & 0x7ff;
    w[k] |= x << sh; if (sh > 21) w[k + 1] |= x >> (32 - sh); }
}
FI void add16(const u32* w, float* acc) {
  const int c = w[0] & 255; const float sc = c == 255 ? __builtin_nanf("") : __builtin_amdgcn_ldexpf(1.0f, c - 136);
  UNROLL for (int i = 0; i < 16; ++i) {
    const int b = 8 + 11 * i, k = b / 32, sh = b % 32;
    const u32 x = sh > 21 ? __builtin_amdgcn_alignbit(w[k + 1], w[k], sh) : w[k] >> sh;
    acc[i] += float(int(x << 21) >> 21) * sc; }
}
FI u32 pk(float a, float b) { u32 r; asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
// Sum over the routes of a token. Lane: one group of 16 values = columns base + 16 * J + {0..3}, J = 0..3.
template <int TK> __global__ __launch_bounds__(64) void reduce(const char* X, char* Y, int M, int N, int topk) {
  const int id = blockIdx.x * 64 + threadIdx.x, per = N / 16, tok = id / per, c = id % per, rb = per * 24, tk = TK ? TK : topk;
  if (tok >= M) return;
  const G_ char* p = (const G_ char*)X + int64_t(tok) * tk * rb + c * 24; float acc[16];
  UNROLL for (int i = 0; i < 16; ++i) acc[i] = 0;
  auto get = [&](int k, u32* w) { const u3 a = *(const G_ u3*)(p + k * rb), b = *(const G_ u3*)(p + k * rb + 12); w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = b.x; w[4] = b.y; w[5] = b.z; };
  if constexpr (TK) { u32 w[TK][6]; UNROLL for (int k = 0; k < TK; ++k) get(k, w[k]); UNROLL for (int k = 0; k < TK; ++k) add16(w[k], acc); }
  else for (int k = 0; k < tk; ++k) { u32 w[6]; get(k, w); add16(w, acc); }
  G_ char* o = (G_ char*)Y + (int64_t(tok) * N + c / 4 * 64 + c % 4 * 4) * 2;
  UNROLL for (int J = 0; J < 4; ++J) *(G_ uint64_t*)(o + J * 32) = uint64_t(pk(acc[J * 4], acc[J * 4 + 1])) | uint64_t(pk(acc[J * 4 + 2], acc[J * 4 + 3])) << 32;
}
template <int KT>  // K / 128
__global__ __launch_bounds__(256) void gemm2(Args A) {
  __shared__ __align__(16) char lds[R * BM * 64];
  const int L = threadIdx.x % 64, wave = uni(int(threadIdx.x / 64)), wg = blockIdx.x, nwg = gridDim.x;
  const int mb = ((cptr)A.plan)[0], nn = A.N / BN, K = KT * 128, kc = K / 256;
  const int lb = int(uintptr_t(__builtin_addressof(lds[0]))) ;
  // Workgroup i runs on XCD i % 8. Every group of workgroups owns a contiguous range of blocks, so blocks of one expert share an L2.
  const int g = wg % GROUPS, q = wg / GROUPS, per = nwg / GROUPS, m0 = mb * g / GROUPS, tiles = (mb * (g + 1) / GROUPS - m0) * nn;
  auto tile = [&](int j) {
    Tile t; const int x = ((cptr)A.plan)[1 + m0 + j / nn], m = x & 0xffffff, n = j % nn, e = ((cptr)A.eids)[m]; t.m = m; t.n = n; t.g = u32(x) >> 24;
    t.a = gl(A.aq + int64_t(m) * 128 * (K / 2)); t.b = gl(A.bq + (int64_t(e) * A.N + n * BN + wave * NJ * 16) * (K / 2));
    t.sa = gl(A.as + int64_t(m) * 4 * kc * 256); t.sb = gl(A.bs + (int64_t(e) * A.N + n * BN + wave * NJ * 16) / 32 * kc * 256);
    return t; };
  if (q >= tiles) return;
  i4 B[P][NJ]; int SA[P / 2 + 1][NG / 2], SB[P / 2 + 1][NJ / 2]; int id[NG]; float wt[NG]; f4 C[NG][NJ];
  constexpr int SS = P / 2 + 1;
  const int arow = wave * 16 + L / 4, acol = (L % 4) * 16;  // DMA u: lane L brings 16 bytes of row u * 64 + arow
  int slot_i = 0, slot_c = 0;                                // ring slots in local memory: next to fill, next to read
  auto issue = [&](const Tile& t, auto s_) {
    constexpr int s = s_;
    asm volatile("" : : : "memory");  // the wait counts rely on the order of the steps
    UNROLL for (int J = 0; J < NJ; ++J) B[s % P][J] = *(const G_ i4*)(t.b + int64_t(J) * 16 * (K / 2) + s * 1024 + L * 16);
    if constexpr (s % 2 == 0) {
      UNROLL for (int u = 0; u < NG / 2; ++u) SA[(s / 2) % SS][u] = *(const G_ int*)(t.sa + (u < t.g ? u : 0) * kc * 256 + s * 128 + L * 4);
      UNROLL for (int u = 0; u < NJ / 2; ++u) SB[(s / 2) % SS][u] = *(const G_ int*)(t.sb + u * kc * 256 + s * 128 + L * 4); }
    if constexpr (s == IDS)
      UNROLL for (int i = 0; i < NG; ++i) { const int r = t.m * 128 + (i / 2 < t.g ? i : 0) * 16 + L % 16; id[i] = ((const G_ int*)A.ids)[r]; wt[i] = ((const G_ float*)A.w)[r]; }
    // Rows not in use still issue their copy, from one address, so that the number of outstanding loads is a constant.
    UNROLL for (int u = 0; u < NG / 4; ++u)
      dma(u * 2 < t.g ? t.a + (u * 64 + arow) * (K / 2) + s * 64 + acol : t.a, lb + (slot_i * BM + u * 64 + wave * 16) * 64);
    slot_i = slot_i + 1 == R ? 0 : slot_i + 1; };
  Tile cur = tile(q), nxt; int j = q;
  static_assert(KT % P == 0 && (KT / 2) % SS == 0);
  sfor<0, P>([&](auto s) { issue(cur, s); });
  for (;;) {
    j += per; const bool more = j < tiles;
    if (more) nxt = tile(j);
    UNROLL for (int i = 0; i < NG; ++i) UNROLL for (int J = 0; J < NJ; ++J) C[i][J] = f4{0, 0, 0, 0};
    sfor<0, KT>([&](auto s_) {
      constexpr int s = s_;
      if constexpr (later(s, KT, true) == later(s, KT, false)) wait_vm<later(s, KT, false)>();
      else if (more) wait_vm<later(s, KT, true)>(); else wait_vm<later(s, KT, false)>();
      __builtin_amdgcn_s_barrier();
      asm volatile("" : : : "memory");
      const int base = lb + slot_c * BM * 64 + (L % 16) * 64 + (L / 16) * 16;
      slot_c = slot_c + 1 == R ? 0 : slot_c + 1;
      i4 al[NG];
      sfor<0, NG / 8>([&](auto o) { if (o == 0 || o * 4 < cur.g) read8(al + o * 8, base + o * 8192); });
      sfor<0, NG / 4>([&](auto q_) { constexpr int q = q_; if (q * 2 < cur.g) {
        sfor<0, 2>([&](auto h_) { constexpr int h = h_; if (h == 0 || q * 2 + 1 < cur.g)
          sfor<0, NJ>([&](auto J) { sfor<0, 2>([&](auto i) {
            constexpr int k = 2 * (s % 2), G = q * 4 + h * 2 + i;
            C[G][J] = mma<k + J % 2, k + i>(B[s % P][J], al[G], C[G][J], SB[(s / 2) % SS][J / 2], SA[(s / 2) % SS][G / 2]); }); }); }); } });
      if constexpr (s + P < KT) issue(cur, std::integral_constant<int, s + P>{});
      else if (more) issue(nxt, std::integral_constant<int, s + P - KT>{});
    });
    UNROLL for (int i = 0; i < NG; ++i) if (i / 2 < cur.g) {
      const int tok = id[i] & 0xffffff, sl = u32(id[i]) >> 24;
      if (tok < A.M && sl < A.topk) {
#ifndef RAW
        G_ char* o = (G_ char*)A.out + int64_t(tok * A.topk + sl) * (A.N / 16 * 24) + (cur.n * BN / 16 + wave * NJ + L / 16) * 24;
        UNROLL for (int h = 0; h < NJ / 4; ++h, o += 96) {
          float v[16]; u32 w[6];
          UNROLL for (int J = 0; J < 4; ++J) { const f4 y = C[i][h * 4 + J] * wt[i]; v[J * 4] = y.x; v[J * 4 + 1] = y.y; v[J * 4 + 2] = y.z; v[J * 4 + 3] = y.w; }
          pack16(v, w); *(G_ u3*)o = u3{w[0], w[1], w[2]}; *(G_ u3*)(o + 12) = u3{w[3], w[4], w[5]}; }
#else  // fp32 rows, to measure errors
        G_ char* o = (G_ char*)A.out + (int64_t(tok * A.topk + sl) * A.N + cur.n * BN + wave * NJ * 16 + (L / 16) * 4) * 4;
        UNROLL for (int J = 0; J < NJ; ++J) *(G_ f4*)(o + J * 64) = C[i][J] * wt[i];
#endif
      } }
    if (!more) break;
    cur = nxt;
  }
}
extern "C" int gemm2_run(void** p, int M, int K, int N, int topk, int nwg, void* stream) {
  Args A{(char*)p[0], (char*)p[1], (char*)p[2], (char*)p[3], (int*)p[4], (int*)p[5], (int*)p[6], (float*)p[7], (char*)p[8], (int*)p[9], M, K, N, topk};
  plan_g2<<<1, 256, 0, (hipStream_t)stream>>>(A);
  if (K != KSIZE) return -1;
  gemm2<KSIZE / 128><<<nwg, 256, 0, (hipStream_t)stream>>>(A);
  return hipGetLastError();
}
extern "C" int reduce_run(void* x, void* y, int M, int N, int topk, void* stream) {
  const int n = (int64_t(M) * (N / 16) + 63) / 64;
  if (topk == 16) reduce<16><<<n, 64, 0, (hipStream_t)stream>>>((char*)x, (char*)y, M, N, topk); else reduce<0><<<n, 64, 0, (hipStream_t)stream>>>((char*)x, (char*)y, M, N, topk);
  return hipGetLastError();
}
"""


@functools.cache
def lib(K):
    d = "/tmp/a4hip"
    os.makedirs(d, exist_ok=True)
    so = f"{d}/{hashlib.sha256((SRC + str(K)).encode()).hexdigest()[:16]}.so"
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
                    f"-DKSIZE={K}",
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
    l = ctypes.CDLL(so)
    v, i = ctypes.c_void_p, ctypes.c_int
    l.gemm2_run.argtypes = [v, i, i, i, i, i, v]
    l.reduce_run.argtypes = [v, v, i, i, i, v]
    return l


def make_function(original):
    from aiter.ops.flydsl import moe_kernels

    @functools.wraps(original)
    def mxfp4_moe_gemm2(**k):
        M, K, N, T, out = (
            k["M_logical"],
            k["D_INTER"],
            k["D_HIDDEN"],
            k["topk"],
            k["out"],
        )
        out.__dict__.pop("_packed_rows", None)
        # The mark: p_red.py is installed, the stock reduction cannot read these rows.
        # out_scale is only passed by the caller that hands `out` to _run_moe_reduction and to nobody else.
        ok = (
            getattr(moe_kernels._run_moe_reduction, "_reads_packed_rows", False)
            and "out_scale" in k
            and k.get("epilog") == "reduce"
            and k.get("BM") == 128
            and k.get("SBM") in (None, 128)
            and k.get("a_dtype", "fp4") == k.get("b_dtype", "fp4") == "fp4"
            and k.get("out_dtype", "bf16") == "bf16"
            and out.dtype == torch.bfloat16
            and k.get("bias") is None
            and k.get("sorted_weights") is not None
            and not (
                k.get("persist") or k.get("is_ep") or k.get("use_valid_token_count")
            )
            and k.get("stream") in (None, torch.cuda.current_stream())
            and not torch.cuda.is_current_stream_capturing()
            and out.is_contiguous()
            and M >= 1024
            and T <= 255
            and N % 512 == 0
            and K % 512 == 0
            and 1024 <= K <= 4096
        )
        if not ok:
            return original(**k)
        plan = torch.empty(
            k["max_sorted"] // 128 + 2, dtype=torch.int32, device=out.device
        )
        ts = [
            k[x]
            for x in (
                "inter_sorted_quant",
                "inter_sorted_shuffled_scale",
                "w2_u8",
                "w2_scale_u8",
                "sorted_expert_ids",
                "cumsum_tensor",
                "sorted_token_ids",
                "sorted_weights",
            )
        ] + [out, plan]
        r = lib(K).gemm2_run(
            (ctypes.c_void_p * 10)(*[t.data_ptr() for t in ts]),
            M,
            K,
            N,
            T,
            torch.cuda.get_device_properties(out.device).multi_processor_count,
            torch.cuda.current_stream().cuda_stream,
        )
        assert r == 0, r
        out._packed_rows = K
        return out

    return mxfp4_moe_gemm2
