# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa

"""Sparse MLA over fp8_ds_mla rows, a workgroup streams the KV tiles of its query rows through LDS once for all heads (HIP, gfx950)."""

import ctypes
import hashlib
import os
import subprocess
import tempfile

import torch

_h = ctypes.CDLL("libamdhip64.so.7") if False else None


def lib():
    global _h
    if _h is None:
        for l in open("/proc/self/maps"):
            if "libamdhip64" in l:
                _h = ctypes.CDLL(l.split()[-1])
                break
    return _h


def build(src, name, *flags):
    import _rocm_sdk_devel

    root = list(_rocm_sdk_devel.__path__)[0]
    key = hashlib.sha256((src + repr(flags)).encode()).hexdigest()[:16]
    d = f"/tmp/a0k/{key}"
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(d + "/k.co"):
        with tempfile.TemporaryDirectory(
            dir=d
        ) as t:  # PP workers build the same key at once
            open(t + "/k.hip", "w").write(src)
            r = subprocess.run(
                [
                    root + "/bin/hipcc",
                    "--genco",
                    "--offload-arch=gfx950",
                    "-O3",
                    "-std=c++17",
                    "-fapprox-func",
                    "-fgpu-flush-denormals-to-zero",
                    "-ffp-contract=fast",
                    *flags,
                    t + "/k.hip",
                    "-o",
                    t + "/k.co",
                ],
                capture_output=True,
                text=True,
            )
            if r.returncode:
                raise RuntimeError(r.stderr[-6000:])
            os.replace(t + "/k.co", d + "/k.co")
    m, f = ctypes.c_void_p(), ctypes.c_void_p()
    h = lib()
    e = h.hipModuleLoad(ctypes.byref(m), (d + "/k.co").encode())
    assert e == 0, f"load {e}"
    e = h.hipModuleGetFunction(ctypes.byref(f), m, name.encode())
    assert e == 0, f"func {e}"
    return f, d + "/k.co"


def launch(f, grid, block, *args):
    arr = (ctypes.c_void_p * len(args))(
        *[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args]
    )
    e = lib().hipModuleLaunchKernel(
        f,
        grid,
        1,
        1,
        block,
        1,
        1,
        0,
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
        arr,
        None,
    )
    assert e == 0, f"launch {e}"


SRC = r"""#ifndef PT
#define PT 1
#endif
#ifndef DK
#define DK 3
#endif
#ifndef DV
#define DV 4
#endif





#include <hip/hip_runtime.h>
#define LDS __attribute__((address_space(3)))
typedef __bf16 bf2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf8 __attribute__((ext_vector_type(8)));
typedef float f2 __attribute__((ext_vector_type(2)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef unsigned short u2 __attribute__((ext_vector_type(2)));
typedef unsigned short u8s __attribute__((ext_vector_type(8)));
typedef long long i64;
#ifndef H
#define H 96
#endif
#ifndef DK
#define DK 2
#endif
#ifndef DV
#define DV 4
#endif
#define HB (H / 32)
#define W 8
#define T 64
#define NL 6
#define BUF (T * 656)
#define BIAS 40
#define XH 12288
#define AI static __device__ __forceinline__ __attribute__((always_inline))
#define UN _Pragma("clang loop unroll(full)")
#define SB __builtin_amdgcn_sched_barrier(0)
template <class V> AI V ldl(int a) { return *(const LDS V*)(a); }
template <class V> AI void stl(int a, V v) { *(LDS V*)(a) = v; }
AI bf8 cat(bf2 a, bf2 b, bf2 c, bf2 d) { bf8 r; r.s01 = a; r.s23 = b; r.s45 = c; r.s67 = d; return r; }
AI f4 pad(f4 v, int n) { return (f4){n > 0 ? v.x : -1e30f, n > 1 ? v.y : -1e30f, n > 2 ? v.z : -1e30f, n > 3 ? v.w : -1e30f}; }
AI bf2 cv2(int x, float s, int hi) { return hi ? __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(x, s, true) : __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(x, s, false); }
AI bf8 cvt(int lo, int hi, float s) {
  return cat(__builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(lo, s, false), __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(lo, s, true),
             __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(hi, s, false), __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(hi, s, true));
}
AI f4 mfma(bf8 a, bf8 b, f4 c) { return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c, 0, 0, 0); }
AI f4 zero4() { f2 a, b; asm volatile("v_mov_b64 %0, 0\n\tv_mov_b64 %1, 0" : "=v"(a), "=v"(b)); return (f4){a.x, a.y, b.x, b.y}; }  
AI int opq(int a) { asm volatile("" : "+v"(a)); return a; }  
AI int xs_(int a, int c) { int r; asm volatile("v_xor_b32 %0, %2, %1" : "=v"(r) : "v"(a), "s"(c)); return r; }
AI int xor_(int a, int c) { int r; asm volatile("v_xor_b32 %0, %2, %1" : "=v"(r) : "v"(a), "B"(c)); return r; }
AI int lane_id() { int l; asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(l)); return l; }
AI float xlane(float x, int lane, int d) { return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(((lane + d) & 63) * 4, __builtin_bit_cast(int, x))); }

AI void dma(const char* src, int dst) { asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tglobal_load_lds_dwordx4 %0, off" :: "v"(src), "s"(dst) : "memory", "m0"); }
AI void dma0(int w, const char* src, int dst) { asm volatile("s_cmp_lg_u32 %2, 0\n\ts_cbranch_scc1 1f\n\ts_mov_b32 m0, %1\n\ts_nop 0\n\tglobal_load_lds_dwordx4 %0, off\n1:" :: "v"(src), "s"(dst), "s"(w) : "memory", "scc", "m0"); }
AI void sync() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
#ifdef PROF
#define PROF_INIT i64 tm[8] = {}, t0 = __builtin_amdgcn_s_memtime();
#define TK(k) { SB; const i64 x_ = __builtin_amdgcn_s_memtime(); tm[k] += x_ - t0; t0 = x_; SB; }
#else
#define PROF_INIT
#define TK(k)
#endif

template <int V> struct CI { static constexpr int value = V; };
template <int A, int B, class F> AI void ct(F&& f) { if constexpr (A < B) { f(CI<A>{}); ct<A + 1, B>(f); } }
extern "C" __global__ __launch_bounds__(W * 64) __attribute__((amdgpu_flat_work_group_size(W * 64, W * 64)))
void smla(const char* __restrict__ q, const char* __restrict__ kv, const int* __restrict__ idx, const int* __restrict__ ptr, char* __restrict__ out,
          i64 q_row, i64 q_head, i64 o_row, i64 o_head, float c, int n_q) {
  __shared__ __align__(1024) char mem[2 * BUF + 2 * HB * XH + 2048];
  const int base = (int)(size_t)(LDS char*)(mem);
  const int L = threadIdx.x, w = __builtin_amdgcn_readfirstlane(L >> 6), lane = L & 63, t = lane & 15, g = lane >> 4, u = w & 3, hg = w >> 2;
  
  struct Tile { int row, beg, len, tile; __device__ bool last() const { return (tile + 1) * T >= len; } };
  const int G_ = gridDim.x;
  auto start = [&](int row) __attribute__((always_inline)) { Tile d{row, 0, 0, 0}; if (row < n_q) { d.beg = ptr[row]; d.len = ptr[row + 1] - d.beg; } return d; };
  auto next = [&](Tile d) __attribute__((always_inline)) { if (d.last()) return start(d.row + G_); d.tile++; return d; };
  Tile d0 = start(blockIdx.x);
  
  bf8 Q[HB][5];
  auto query = [&](int row) __attribute__((always_inline)) { const int l_ = opq(lane), t = l_ & 15, g = l_ >> 4; ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { {
    const char* qh = q + row * q_row + ((hg * HB + h) * 16 + t) * q_head;
    ct<(0), (2)>([&](auto p_) __device__ __attribute__((always_inline)) { constexpr int p = decltype(p_)::value; { ct<(0), (2)>([&](auto e_) __device__ __attribute__((always_inline)) { constexpr int e = decltype(e_)::value; { Q[h][2 * p + e] = *(const bf8*)(qh + 2 * (128 * u + 64 * p + 16 * g + 8 * e)); } }); } });
    Q[h][4] = *(const bf8*)(qh + 2 * (512 + 32 * (u & 1) + 8 * g));
  } } }); };
  query(d0.row);
  
  
  const int fl = (2 * w + (lane >> 5)) & 7;
  int oa = ((lane & 31) ^ fl) * 16, orr = 528 + ((lane & 7) ^ (lane >> 3) ^ (4 * (w >> 1 & 1))) * 16;
  int id[NL];
  auto index = [&](Tile d) __attribute__((always_inline)) {
    const int lane = opq(threadIdx.x) & 63, kl = 2 * w + (lane >> 5), kr = 8 * w + (lane >> 3);
    const char* const ix = (const char*)(d.len ? idx + d.beg + d.tile * T : ptr); int m = d.len - 1 - d.tile * T; m = d.len ? m : 0;
    ct<(0), (NL)>([&](auto j_) __device__ __attribute__((always_inline)) { constexpr int j = decltype(j_)::value; { { const int p = j < 4 ? kl + 16 * j : j < 5 ? kr : lane; id[j] = *(const int*)(ix + (unsigned)((p < m ? p : m) * 4)); } } });
  };
  auto fetch = [&](Tile d, int b, int j) __attribute__((always_inline)) {
    const unsigned rec = d.len ? 656 : 0;  
    const char* const a = kv + ((unsigned long long)(unsigned)id[j] * rec + (unsigned)(j < 4 ? xs_(oa, j & 1 ? 64 : 0) : j < 5 ? orr : 512));
    if (j < 5) dma(a, b + (8 * j + w) * 1024); else dma0(w, a, b + 40 * 1024);
  };
  f4 O[HB][8]; float l[HB], mref[HB];
  ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { { l[h] = 0.f; mref[h] = 0.f; ct<(0), (8)>([&](auto i_) __device__ __attribute__((always_inline)) { constexpr int i = decltype(i_)::value; { O[h][i] = (f4)(0.f); } }); } } });
  
  
  const int n8 = t >> 1;
  const int av = 128 * u + (16 * (n8 >> 2) + 4 * g + (n8 & 3)) * 512 + 8 * (t & 1) + ((((4 * g + (n8 & 3)) & 7) ^ (4 * (n8 >> 2))) << 4);
  int ak = 128 * u + (t << 9) + ((g ^ (t & 7)) << 4), ar = T * 512 + (t << 7) + ((g ^ (t & 7) ^ (4 * (u & 1))) << 4);
  const int xg = base + 2 * BUF + hg * HB * XH + lane * 16;                      
  const int eg = base + 2 * BUF + hg * HB * XH + lane * 8;                       
  const int misc = base + 2 * BUF + 2 * HB * XH;                                 
  auto misc_t = [&](int wave, int h) __attribute__((always_inline)) { return misc + (wave * HB + h) * 64 + 4 * t; };
  int b = base, seq = 1;
  if (w == 0 && lane == 0) stl<int>(misc + 1536, 0);
  index(d0); ct<(0), (NL)>([&](auto j_) __device__ __attribute__((always_inline)) { constexpr int j = decltype(j_)::value; { fetch(d0, b, j); } });
  Tile d1 = next(d0); index(d1); Tile d2 = next(d1);
  PROF_INIT
  while (true) {
    asm volatile("" : "+v"(ak), "+v"(ar), "+v"(oa), "+v"(orr));  
    const int left = d0.len - d0.tile * T, bn = 2 * base + BUF - b;
    __builtin_amdgcn_s_waitcnt(0x0F70); TK(0)  
    sync(); TK(1)
    f4 S[HB][4]; float sc[4]; i4 kw[10]; bf2 cv[2][4];
    auto yy = [](int i) __attribute__((always_inline)) { return i < 4 ? 2 + i / 2 : i < 7 ? 1 : 0; };
    auto pp = [](int i) __attribute__((always_inline)) { return i < 4 ? i % 2 : (i - 4) % 3; };  
    auto rk = [&](int i) __attribute__((always_inline)) { if (i < 10 && pp(i) == 0) sc[yy(i)] = ldl<float>(b + T * 640 + (16 * (yy(i) ^ u) + t) * 16 + 4 * u); if (i < 10) kw[i] = pp(i) < 2 ? ldl<i4>(xs_(ak, 64 * (pp(i) ^ ((yy(i) ^ u) & 1))) + b + ((yy(i) ^ u) << 13)) : ldl<i4>(xs_(ar, 64 * ((yy(i) ^ u) & 1)) + b + ((yy(i) ^ u) << 11)); };
    auto cq = [&](int i, int x) __attribute__((always_inline)) { if (i < 10 && pp(i) < 2) cv[x >> 2][x & 3] = cv2(kw[i][x >> 1], sc[yy(i)], x & 1); };
    ct<(0), (DK)>([&](auto i_) __device__ __attribute__((always_inline)) { constexpr int i = decltype(i_)::value; { rk(i); } });
    ct<(0), (4)>([&](auto x_) __device__ __attribute__((always_inline)) { constexpr int x = decltype(x_)::value; { cq(0, x); } });
    auto put = [&](int y) __attribute__((always_inline)) { ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { stl<f4>(xg + h * XH + (3 * (y ^ u) + y - 1) * 1024, S[h][y]); } }); };
    
    ct<(0), (10)>([&](auto i_) __device__ __attribute__((always_inline)) { constexpr int i = decltype(i_)::value; { {
      SB;
      const int y = yy(i), p = pp(i), nm = p < 2 ? 2 * HB : HB, per = (4 + HB - 1) / HB;
      if (p == 0) { ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { S[h][y] = (f4)(0.f); } }); }
      rk(i + DK);
      if (i == 2 + PT) put(2);
      if (i == 4 + PT) put(3);
      if (i == 7 + PT) put(1);
      if (i < NL) fetch(d1, bn, i);
      if (i == NL) index(d2);
      ct<(0), (nm)>([&](auto m_) __device__ __attribute__((always_inline)) { constexpr int m = decltype(m_)::value; { {
        const bf8 a = p == 2 ? __builtin_bit_cast(bf8, kw[i]) : cat(cv[m / HB][0], cv[m / HB][1], cv[m / HB][2], cv[m / HB][3]);
        S[m % HB][y] = mfma(a, Q[m % HB][2 * p + m / HB], S[m % HB][y]);
        SB;
        ct<(0), (4)>([&](auto x_) __device__ __attribute__((always_inline)) { constexpr int x = decltype(x_)::value; { if (x / per == m % HB) { if (p < 2 && m < HB) cq(i, x + 4); else cq(i + 1, x); } } });
        SB;
      } } });
    } } });
    TK(2)
    if (d0.last() && d1.row < n_q) query(d1.row);
    
    i2 vw[16]; float sv[16]; bf2 cw[2][4];
    auto rv = [&](int i) __attribute__((always_inline)) { if (i < 16) vw[i] = __builtin_amdgcn_ds_read_tr8_b64_v2i32((LDS i2*)(xor_(b + av, (i >> 1) << 4) + (i & 1) * 32 * 512)); };
    auto cp = [&](int i, int x) __attribute__((always_inline)) { if (i < 16) cw[i & 1][x] = cv2(vw[i][x >> 1], 1.f, x & 1); };
    sync(); TK(3)
    f4 A[HB]; float dl[HB]; unsigned E[HB][2];
    ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { {
      f4 z[3];
      ct<(1), (4)>([&](auto y_) __device__ __attribute__((always_inline)) { constexpr int y = decltype(y_)::value; { z[y - 1] = ldl<f4>(xg + h * XH + (3 * u + y - 1) * 1024); } });
      A[h] = (S[h][0] + z[0] + z[1] + z[2]) * c; SB;
    } } });
    if (left < T) { ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { A[h] = pad(A[h], left - 16 * u - 4 * g); } }); }  
    auto top = [&](float* m) __attribute__((always_inline)) {  
      ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { {
        float v = fmaxf(fmaxf(fmaxf(A[h].x, A[h].y), fmaxf(A[h].z, A[h].w)), -1e20f);  
        v = fmaxf(v, xlane(v, lane, 16)); v = fmaxf(v, xlane(v, lane, 32));
        if (g == 0) stl<float>(misc_t(w, h), v);
      } } });
      sync();
      ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { { m[h] = -1e20f; ct<(0), (4)>([&](auto y_) __device__ __attribute__((always_inline)) { constexpr int y = decltype(y_)::value; { m[h] = fmaxf(m[h], ldl<float>(misc_t(4 * hg + y, h))); } }); } } });
      sync();
    };
    if (d0.tile == 0) top(mref);
    auto weights = [&]() __attribute__((always_inline)) {
      bool big = false;
      ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { {
        const f2 e0 = {__builtin_exp2f(A[h].x - mref[h]), __builtin_exp2f(A[h].y - mref[h])}, e1 = {__builtin_exp2f(A[h].z - mref[h]), __builtin_exp2f(A[h].w - mref[h])};
        const bf2 r0 = __builtin_convertvector(e0, bf2), r1 = __builtin_convertvector(e1, bf2), one = {(__bf16)1.f, (__bf16)1.f};
        dl[h] = __builtin_amdgcn_fdot2_f32_bf16(r1, one, __builtin_amdgcn_fdot2_f32_bf16(r0, one, 0.f, false), false);  
        big |= !(dl[h] < 0x1p64f);
        stl<i2>(eg + h * XH + 3 * u * 1024, (i2){__builtin_bit_cast(int, r0), __builtin_bit_cast(int, r1)});
      } } });
      if (__builtin_amdgcn_ballot_w64(big) != 0 && lane == 0) __atomic_fetch_max((LDS int*)(misc + 1536), seq, __ATOMIC_RELAXED);
    };
    weights();
    sync();
    if (__builtin_expect(ldl<int>(misc + 1536) == seq, 0)) {  
      float m[HB]; top(m);
      ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { { m[h] = fmaxf(m[h], mref[h]); const float al = __builtin_exp2f(mref[h] - m[h]); mref[h] = m[h]; l[h] *= al; ct<(0), (8)>([&](auto i_) __device__ __attribute__((always_inline)) { constexpr int i = decltype(i_)::value; { O[h][i] *= al; } }); } } });
      weights();
      sync();
    }
    ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { l[h] += dl[h]; } });
    TK(4)
    
    
    bf8 P[HB][2];
    {
      i4 ew[HB][2]; unsigned kk[8];
    ct<(0), (16)>([&](auto x_) __device__ __attribute__((always_inline)) { constexpr int x = decltype(x_)::value; { sv[x] = ldl<float>(b + T * 640 + (16 * (x >> 2) + 4 * g + (x & 3)) * 16 + 4 * u); } });
      ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { ct<(0), (2)>([&](auto k_) __device__ __attribute__((always_inline)) { constexpr int k = decltype(k_)::value; { { const i2 e0 = ldl<i2>(eg + h * XH + 6 * k * 1024), e1 = ldl<i2>(eg + h * XH + (6 * k + 3) * 1024); ew[h][k] = (i4){e0.x, e0.y, e1.x, e1.y}; } } }); } });
      ct<(0), (8)>([&](auto x_) __device__ __attribute__((always_inline)) { constexpr int x = decltype(x_)::value; { kk[x] = ((127u + BIAS) << 7) * 0x10001u - (__builtin_bit_cast(unsigned, sv[2 * x]) >> 16 | (__builtin_bit_cast(unsigned, sv[2 * x + 1]) & 0xffff0000u)); } });
      ct<(0), (DV)>([&](auto i_) __device__ __attribute__((always_inline)) { constexpr int i = decltype(i_)::value; { rv(i); } });
      ct<(0), (4)>([&](auto x_) __device__ __attribute__((always_inline)) { constexpr int x = decltype(x_)::value; { cp(0, x); } });
      ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { ct<(0), (2)>([&](auto k_) __device__ __attribute__((always_inline)) { constexpr int k = decltype(k_)::value; { {
        bf2 z[4];
        ct<(0), (4)>([&](auto x_) __device__ __attribute__((always_inline)) { constexpr int x = decltype(x_)::value; { {
          int e = ew[h][k][x]; asm("" : "+v"(e));  
          z[x] = __builtin_bit_cast(bf2, __builtin_elementwise_sub_sat(__builtin_bit_cast(u2, e), __builtin_bit_cast(u2, kk[4 * k + x])));
        } } });
        P[h][k] = cat(z[0], z[1], z[2], z[3]);
      } } }); } });
    }
    TK(5)
    ct<(0), (16)>([&](auto i_) __device__ __attribute__((always_inline)) { constexpr int i = decltype(i_)::value; { {
      SB;
      rv(i + DV);
      const auto v = cw[i & 1];
      const bf8 a = cat(v[0], v[1], v[2], v[3]);
      ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { {
        O[h][i >> 1] = mfma(a, P[h][i & 1], O[h][i >> 1]);
        SB;
        ct<(h * 2), (4)>([&](auto x_) __device__ __attribute__((always_inline)) { constexpr int x = decltype(x_)::value; if constexpr ((x < h * 2 + 2 || h == HB - 1)) { cp(i + 1, x); } });
        SB;
      } } });
    } } });
    TK(6)
    if (d0.last()) {
      
      ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { { l[h] += xlane(l[h], lane, 16); l[h] += xlane(l[h], lane, 32); if (g == 0) stl<float>(misc_t(w, h), l[h]); } } });
      sync();
      const int l_ = opq(lane), t = l_ & 15, g = l_ >> 4;
      const int ow = b + w * 4096 + t * 256 + 8 * g, ol = b + w * 4096 + l_ * 16;
      char* oh = out + d0.row * o_row + (hg * HB * 16 + g) * o_head + 256 * u + 16 * t;
      ct<(0), (HB)>([&](auto h_) __device__ __attribute__((always_inline)) { constexpr int h = decltype(h_)::value; { {
        float sum = 0.f;
        ct<(0), (4)>([&](auto y_) __device__ __attribute__((always_inline)) { constexpr int y = decltype(y_)::value; { sum += ldl<float>(misc_t(4 * hg + y, h)); } });
        const float inv = sum > 0.f ? 0x1p40f / sum : 0.f;
        ct<(0), (8)>([&](auto d_) __device__ __attribute__((always_inline)) { constexpr int d = decltype(d_)::value; { { stl<i2>(ow + 32 * d, __builtin_bit_cast(i2, __builtin_convertvector(O[h][d] * inv, bf4))); O[h][d] = zero4(); SB; } } });
        l[h] = 0.f; i4 y[4];
        ct<(0), (4)>([&](auto n_) __device__ __attribute__((always_inline)) { constexpr int n = decltype(n_)::value; { y[n] = ldl<i4>(ol + n * 1024); } });
        ct<(0), (4)>([&](auto n_) __device__ __attribute__((always_inline)) { constexpr int n = decltype(n_)::value; { *(i4*)(oh + (16 * h + 4 * n) * o_head) = y[n]; } });
      } } });
      if (d1.row >= n_q) break;
    }
    TK(7)
    d0 = d1; d1 = d2; d2 = next(d2); b = bn; seq++;
  }
#ifdef PROF
  if (lane == 0) ct<(0), (8)>([&](auto k_) __device__ __attribute__((always_inline)) { constexpr int k = decltype(k_)::value; { ((i64*)(out + (i64)blockIdx.x * o_row))[8 * w + k] = tm[k]; } });
#endif
  asm volatile("s_waitcnt vmcnt(0)");  
}
"""
BLOCK = 512
FLAGS = (
    "-DDK=3",
    "-DDV=4",
    "-DPT=1",
    "-mllvm",
    "-disable-machine-sink",
    "-mllvm",
    "-instcombine-code-sinking=0",
)
_fn = {}


def _kernel(heads):
    key = heads, torch.cuda.current_device()  # a loaded module belongs to one device
    if key not in _fn:
        _fn[key] = build(SRC, "smla", f"-DH={heads}", *FLAGS)[0]
    return _fn[key]


def make_function(original):
    import ctypes as C

    ptr = lambda x: C.c_void_p(x.data_ptr())
    LL = C.c_longlong

    def triton_sparse_mla_fwd(
        q,
        kv_buffer,
        o,
        sm_scale,
        kv_indptr,
        kv_indices,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        *rest,
        **kw,
    ):
        H = q.shape[1] if q.dim() == 3 else 0
        ok = (
            not rest
            and H in (32, 64, 96)
            and q.shape[0] >= 160
            and q.dtype == torch.bfloat16
            and q.shape[2] == 576
            and kv_lora_rank == 512
            and qk_rope_head_dim == 64
            and q.stride(2) == 1
            and o is not None
            and o.dim() == 3
            and o.shape[:2] == q.shape[:2]
            and o.shape[2] == 512
            and o.dtype == torch.bfloat16
            and o.stride(2) == 1
            and kv_buffer.element_size() == 1
            and kv_buffer.shape[-1] == 656
            and kv_buffer.is_contiguous()
            and kv_buffer.numel() >= 656
            and kv_indptr.dim() == kv_indices.dim() == 1
            and kv_indptr.numel() == q.shape[0] + 1
            # the kernel reads and writes 16 bytes at a time
            and all(
                b % 16 == 0
                for x in (q, o)
                for b in (x.data_ptr(), x.stride(0) * 2, x.stride(1) * 2)
            )
            and kv_buffer.data_ptr() % 16 == 0
            and not kw.get("has_invalid", True)
            and not kw.get("return_lse")
            and kv_indptr.dtype == kv_indices.dtype == torch.int32
            and kw.get("dot_precision") in (None, "bf16")
            and all(
                v is None or k in ("has_invalid", "return_lse", "dot_precision")
                for k, v in kw.items()
            )
            and not torch.cuda.is_current_stream_capturing()
            and q.is_cuda
            and q.device.index == torch.cuda.current_device()
            and all(x.device == q.device for x in (kv_buffer, o, kv_indptr, kv_indices))
        )
        if not ok:
            return original(
                q,
                kv_buffer,
                o,
                sm_scale,
                kv_indptr,
                kv_indices,
                kv_lora_rank,
                qk_rope_head_dim,
                *rest,
                **kw,
            )
        kv_indptr, kv_indices = (
            kv_indptr.contiguous(),
            kv_indices.contiguous(),
        )  # as AITER does; the kernel reads plain int32 arrays
        launch(
            _kernel(H),
            min(q.shape[0], 256),
            BLOCK,
            ptr(q),
            ptr(kv_buffer),
            ptr(kv_indices),
            ptr(kv_indptr),
            ptr(o),
            LL(q.stride(0) * 2),
            LL(q.stride(1) * 2),
            LL(o.stride(0) * 2),
            LL(o.stride(1) * 2),
            C.c_float(sm_scale * 1.4426950408889634),
            C.c_int(q.shape[0]),
        )
        return None

    _kernel(96)
    return triton_sparse_mla_fwd
