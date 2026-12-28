// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Kimi-K3 KDA decode with RecoverSSM, host side: kda_recover.py. Two kernels: the input projection, then the state commit.
//
// BF16 product out[m, 6288] = X[m, 7168] @ W[6288, 7168]^T for 1 <= m <= 384 in one launch, weights read from memory once.
// A workgroup = one tile of NC x 16 columns x one of KS K chunks; WM x WN waves split its rows and columns. RS stages of 64 K in flight, X and W by LDS DMA in whole cache lines.
// FP32 partial sums go to `part`; the KS workgroups of a tile then add them, each its share of the tile, in fixed order, and round once to bf16.
// No workgroup needs another one to be resident (see the hand-off).
#include <hip/hip_runtime.h>
typedef __attribute__((ext_vector_type(4))) unsigned u4;
typedef __attribute__((ext_vector_type(4))) float f4;
typedef __attribute__((ext_vector_type(8))) __bf16 b8;
#define D static __device__ __forceinline__
constexpr int KK = 7168, NN = 6288, XP = 4;  // XP: partial buffer
template <int N> D void vm() { asm volatile("s_waitcnt vmcnt(%0)" ::"n"(N) : "memory"); }
D void dma(const char* s, unsigned v, unsigned lds) { asm volatile("s_mov_b32 m0, %2\n\ts_nop 0\n\tglobal_load_lds_dwordx4 %0, %1" ::"v"(v), "s"(s), "s"(lds) : "memory", "m0"); }
D unsigned uni(unsigned v) { return __builtin_amdgcn_readfirstlane(v); }
D f4 mfma(u4 a, u4 b, f4 c) { return __builtin_amdgcn_mfma_f32_16x16x32_bf16((b8)a, (b8)b, c, 0, 0, 0); }
// (the store's data registers may not be written right behind it, and the compiler does not see that hazard in inline asm)
D void st(void* p, u4 v) { asm volatile("global_store_dwordx4 %0, %1, off sc1\n\ts_nop 1" ::"v"(p), "v"(v) : "memory"); }
D u4 ld(const void* s, unsigned v) { u4 r; asm volatile("global_load_dwordx4 %0, %1, %2 sc1" : "=v"(r) : "v"(v), "s"(s) : "memory"); return r; }
D unsigned bf(float x) { unsigned b; __builtin_memcpy(&b, &x, 4); return (b + 0x7fff + ((b >> 16) & 1)) >> 16; }
template <int MU, int NC, int WM, int WN, int RS, int KS>
__global__ __launch_bounds__(WM * WN * 64, 1) void ip(const char* __restrict__ X, const char* __restrict__ W, u4* part, int* ctr, unsigned short* out, int m, int os, int NT, int xp, int lim) {
  constexpr int WV = WM * WN, WR = MU / WM, NU = NC / WN, XB = (MU * 2 + WV - 1) / WV, WB = (NC * 2 + WV - 1) / WV;
  constexpr int XL = XB * WV * 64, SL = XL + WB * WV * 64, OPS = XB + WB;  // u4 words a stage: X, all; loads a wave and stage
  static_assert(MU % WM == 0 && NC % WN == 0 && RS * OPS <= 63 && RS * SL * 16 <= 163840);
  __shared__ u4 L[RS * SL];
  int id = blockIdx.x, t, c, tx = threadIdx.x, lane = tx & 63, wv = uni(tx >> 6), i = lane & 15, q = lane >> 4, wm = wv / WN, wn = wv % WN;
  { int x = id & 7, j = id >> 3, g = j / KS, F = NT / 8; if (g < F) { t = g * 8 + x; c = j % KS; } else { int y = (j - F * KS) * 8 + x; t = F * 8 + y / KS; c = y % KS; } }
  int k0 = 112 * c / KS, ns = 112 * (c + 1) / KS - k0, c0 = t * NC * 16;
  const char *xs = X + k0 * 128, *ws = W + k0 * 128;
  unsigned xo[XB], wo[WB], base = uni((unsigned)(uintptr_t)&L[0]);
  {  // a block = 8 rows x 64 K; the 16 B chunk k of a row lies at k ^ (row % 8), so that an MFMA operand read hits all banks
    int l = lane >> 3, k = ((lane & 7) ^ l) * 16;
    for (int u = 0; u < XB; u++) xo[u] = min((u * WV + wv) * 8 + l, m - 1) * xp * 2 + k;
    for (int u = 0; u < WB; u++) wo[u] = min(c0 + (u * WV + wv) * 8 + l, NN - 1) * KK * 2 + k;
  }
  f4 C[WR][NU];
  for (int r = 0; r < WR; r++) for (int u = 0; u < NU; u++) C[r][u] = {0, 0, 0, 0};
#define ISSUE(slot, s) { for (int u = 0; u < XB; u++) dma(xs + (s) * 128, xo[u], base + ((slot) * SL + (u * WV + wv) * 64) * 16); \
    for (int u = 0; u < WB; u++) dma(ws + (s) * 128, wo[u], base + ((slot) * SL + XL + (u * WV + wv) * 64) * 16); }
#pragma unroll
  for (int s = 0; s < RS - 1; s++) ISSUE(s, s)
  for (int j0 = 0; j0 < ns; j0 += RS) {
#pragma unroll
    for (int z = 0; z < RS; z++) {
      int j = j0 + z; if (j >= ns) break;
      if (j + RS - 1 <= ns) vm<(RS - 2) * OPS>(); else vm<0>();
      __syncthreads();
      if (j + RS - 1 < ns) ISSUE((z + RS - 1) % RS, j + RS - 1)
      u4 a[2][WR], b[2][NU];
#pragma unroll
      for (int h = 0; h < 2; h++) for (int u = 0; u < NU; u++) b[h][u] = L[z * SL + XL + ((wn * NU + u) * 16 + i) * 8 + ((h * 4 + q) ^ (i & 7))];
#pragma unroll
      for (int h = 0; h < 2; h++) for (int r = 0; r < WR; r++) a[h][r] = L[z * SL + ((wm * WR + r) * 16 + i) * 8 + ((h * 4 + q) ^ (i & 7))];
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int r = 0; r < WR; r++)
#pragma unroll
          for (int u = 0; u < NU; u++) C[r][u] = mfma(b[h][u], a[h][r], C[r][u]);
    }
  }
  constexpr int E = MU * NC, PW = E * 64, BT = (E + WV * KS - 1) / (WV * KS);  // 1 KB entries (16 rows x 16 columns) a tile, words a partial, entries a wave adds
  u4* pt = part + (size_t)t * KS * PW;
  // an MFMA result must not reach a store in inline asm before it is written: the compiler does not see that hazard
#pragma unroll
  for (int r = 0; r < WR; r++) for (int u = 0; u < NU; u++) asm volatile("s_nop 15" : "+v"(C[r][u]));
  asm volatile("s_nop 15\n\ts_nop 15");
#pragma unroll
  for (int r = 0; r < WR; r++) for (int u = 0; u < NU; u++) st(pt + c * PW + ((wm * WR + r) * NC + wn * NU + u) * 64 + lane, (u4)C[r][u]);
  vm<0>(); __syncthreads();
  // Hand-off without an unlimited wait. One word a tile: arrivals (bits 0-7), exits (8-15), given-up shares (16 + c). A workgroup that has stored its sums waits at most
  // `lim` x 10 ns for the others and then does its own share of the additions; after that time it gives the share up and leaves. The atomic order decides: a share given up
  // before the last arrival is done by the last one to arrive (which never waits), later its owner sees the full count and does it itself. The last exit clears the word.
  if (tx == 0) {
    int* wd = ctr + t * 1088; unsigned o = (unsigned)__hip_atomic_fetch_add(wd, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1, mine = 1u << c, ex = 0; bool full = (o & 255) == KS;
    if (full) { mine |= o >> 16; }
    else {
      unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
      while (!full && __builtin_amdgcn_s_memrealtime() - t0 < (unsigned long long)lim) { __builtin_amdgcn_s_sleep(4); full = (__hip_atomic_load(wd, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & 255) == KS; }
      if (!full) { o = (unsigned)__hip_atomic_fetch_add(wd, 256 + (1 << (16 + c)), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); ex = 1; if ((o & 255) != KS) mine = 0; }
    }
    if (!ex) o = (unsigned)__hip_atomic_fetch_add(wd, 256, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (((o >> 8) & 255) == KS - 1) __hip_atomic_store(wd, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    L[0].x = mine;
  }
  __syncthreads();
  unsigned left = uni(L[0].x);
  while (left) {
    int cc = __builtin_ctz(left); left &= left - 1; u4 v[BT][KS];
#pragma unroll
    for (int z = 0; z < BT; z++) { int e = (z * WV + wv) * KS + cc; e = uni(e < E ? e : cc);
#pragma unroll
      for (int k = 0; k < KS; k++) v[z][k] = ld(pt + k * PW + e * 64, lane * 16); }
    vm<0>();
#pragma unroll
    for (int z = 0; z < BT; z++) {
      int e = (z * WV + wv) * KS + cc; if (e >= E) break;
      f4 s = (f4)v[z][0];
#pragma unroll
      for (int k = 1; k < KS; k++) s += (f4)v[z][k];
      int row = e / NC * 16 + i, col = c0 + e % NC * 16 + q * 4;
      if (row < m && col < NN) *(uint2*)(out + (size_t)row * os + col) = make_uint2(bf(s.x) | bf(s.y) << 16, bf(s.z) | bf(s.w) << 16);
    }
  }
}
extern "C" int kda_in_proj(const void* x, int xp, const void* w, void* part, int* ctr, void* out, int m, hipStream_t st) {
#define G(MU, WM, WN, RS) { constexpr int NT = (NN + 127) / 128; ip<MU, 8, WM, WN, RS, 5><<<NT * 5, WM * WN * 64, 0, st>>>((const char*)x, (const char*)w, (u4*)part, ctr, (unsigned short*)out, m, NN, NT, xp, 1000); }
  if (m <= 0 || m > 384) return -1;
  if (m <= 128) G(8, 2, 4, 3) else if (m <= 160) G(10, 2, 4, 3) else if (m <= 192) G(12, 2, 4, 3) else if (m <= 256) G(16, 4, 2, 3) else G(24, 4, 2, 2)
  return (int)hipGetLastError();
}

// Kimi-K3 RecoverSSM: fold the accepted tokens of a step into the FP32 KDA states of all layers of a KV cache group, one launch.
// Same arithmetic, in the same order, as `_commit_kda_state_kernel` (nvidia/ops/recoverssm.py). A workgroup = one layer, request and head (a 128 x 128 state);
// a wave holds 16 value rows. The state is read once and written once, past the caches.
struct Commit {
  const long *state, *corr, *kg, *state_pitch, *corr_pitch, *kg_pitch;  // a layer: base addresses, pitches of a slot or request in elements
  const float *alog, *bias;                                             // [layers, 12], [layers, 12, 128]
  const int *src, *len, *dst, *bdst, *blen;                             // a request: slot, accepted tokens, target slot, boundary slot, tokens before the boundary
  int src_stride, align; float bound; int layers, batch;
};
D float bff(unsigned v) { return __builtin_bit_cast(float, v << 16); }
#define DPP(v, ctrl, rm, old) __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(__builtin_bit_cast(int, old), __builtin_bit_cast(int, v), ctrl, rm, 0xF, true))
D float wsum(float a) {
  a = a + DPP(a, 0x118, 0xF, 0.f); a = a + DPP(a, 0x114, 0xF, 0.f); a = a + DPP(a, 0x112, 0xF, 0.f); a = a + DPP(a, 0x111, 0xF, 0.f);
  a = DPP(a, 0x142, 0xA, a) + a; a = a + DPP(a, 0x143, 0xF, 0.f);
  return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, a), 63));
}
D f4 fma4(f4 a, f4 b, f4 c) { return f4{fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)}; }
constexpr int Q = 4, H = 12;
template <bool ALIGN> __global__ __launch_bounds__(512, 1) void kda_commit(Commit A) {
  __shared__ f4 key[Q * 32], dec[Q * 32];  // normalized key and decay of each token
  __shared__ float cor[Q * 128];
  int tx = threadIdx.x, lane = tx & 63, w = __builtin_amdgcn_readfirstlane(tx >> 6);
  // unit = layer, request, head; a workgroup takes every gridDim.x-th one
  for (int un = blockIdx.x, U = A.layers * A.batch * H; un < U; un += gridDim.x) {
  int h = un % H, b = un / H % A.batch, l = un / H / A.batch;
  int src = A.src[(long)b * A.src_stride], n = A.len[b], dst = A.dst[b];
  if (src <= 0 || n == 0 || dst <= 0) continue;
  int bd = ALIGN ? A.bdst[b] : 0, bl = ALIGN ? A.blen[b] : 0;
  char* base = (char*)A.state[l]; long pitch = A.state_pitch[l] * 4;
  int s = lane & 7, v0 = w * 16 + (lane >> 3) * 2;  // 2 value rows x (4 x 4 keys)
  const f4* ps = (const f4*)(base + src * pitch + (long)h * 65536); f4 S[2][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int k = 0; k < 4; k++) S[i][k] = ps[(v0 + i) * 32 + s + 8 * k];
  long rec = (long)h * Q * 128;
  if (w < n) {  // wave w: token w
    const unsigned* kg = (const unsigned*)(A.kg[l] + ((long)b * A.kg_pitch[l] + 2 * rec + w * 256) * 2);
    unsigned kw = kg[lane], gw = kg[64 + lane]; float k0 = bff(kw & 0xffff), k1 = bff(kw >> 16), g0 = bff(gw & 0xffff), g1 = bff(gw >> 16);
    float a = expf(A.alog[l * H + h]); const float* bp = A.bias + ((long)l * H + h) * 128 + 2 * lane; float2 bi = *(const float2*)bp;
    float r = __builtin_amdgcn_rsqf(wsum(k0 * k0 + k1 * k1) + 1e-6f);
    float *kk = (float*)(key + w * 32) + 2 * lane, *dd = (float*)(dec + w * 32) + 2 * lane;
    kk[0] = k0 * r; kk[1] = k1 * r;
    dd[0] = expf(A.bound * (1.f / (1.f + expf(-(a * (g0 + bi.x)))))); dd[1] = expf(A.bound * (1.f / (1.f + expf(-(a * (g1 + bi.y))))));
    float2 cv = *(const float2*)((const float*)A.corr[l] + (long)b * A.corr_pitch[l] + rec + w * 128 + 2 * lane);
    cor[w * 128 + 2 * lane] = cv.x; cor[w * 128 + 2 * lane + 1] = cv.y;
  }
  __syncthreads();
  f4 *pd = (f4*)(base + dst * pitch + (long)h * 65536), *pb = (f4*)(base + (long)bd * pitch + (long)h * 65536);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    f4 d = {1, 1, 1, 1}, e = {1, 1, 1, 1}, c[2] = {}, u[2] = {};
    for (int t = n - 1; t >= 0; t--) {
      f4 kt = key[t * 32 + s + 8 * k], dt = dec[t * 32 + s + 8 * k];
#pragma unroll
      for (int i = 0; i < 2; i++) { f4 up = cor[t * 128 + v0 + i] * kt; c[i] = fma4(up, d, c[i]); if (ALIGN && t < bl) u[i] = fma4(up, e, u[i]); }
      d *= dt; if (ALIGN && t < bl) e *= dt;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      __builtin_nontemporal_store(fma4(S[i][k], d, c[i]), pd + (v0 + i) * 32 + s + 8 * k);
      if (ALIGN && bd > 0) __builtin_nontemporal_store(fma4(S[i][k], e, u[i]), pb + (v0 + i) * 32 + s + 8 * k);
    }
  }
  __syncthreads();
  }
}
// groups: 0 = a workgroup for each state; else at most so many long-lived ones, which leave room for kernels of another stream
extern "C" int kda_commit_run(const Commit* a, int groups, hipStream_t st) {
  int U = a->layers * a->batch * H; dim3 g(groups > 0 && groups < U ? groups : U);
  if (a->align) kda_commit<true><<<g, 512, 0, st>>>(*a); else kda_commit<false><<<g, 512, 0, st>>>(*a);
  return (int)hipGetLastError();
}
