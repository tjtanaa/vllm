// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Entry of a KDA layer in ONE launch: the stock all-reduce + AttnRes + norm of
// the rows, and the in_proj product that loads its weights meanwhile. The
// product: BF16 out[m, 6288] = X[m, 7168] @ W[6288, 7168]^T, 1 <= m <= 48. Its
// groups read all of W into registers and LDS first, then wait until the m rows
// of X are reported in `flag`, read X and multiply. No deadlock: the m <= 48
// row groups have the first ids, so they are placed before any product group;
// nothing on this card makes them wait except the row groups of the other
// ranks, which are first in their launch too. The product's 200 groups take a
// compute unit each (more than half of its LDS); if some do not fit yet they
// come later. A workgroup = one tile of 256 columns x one of 8 chunks of 896 K;
// wave w owns 32 columns for all rows. FP32 partial sums, hand-off as in a5's
// ip3.cpp.
#include <hip/hip_runtime.h>
typedef __attribute__((ext_vector_type(4))) unsigned u4;
typedef __attribute__((ext_vector_type(4))) float f4;
typedef __attribute__((ext_vector_type(8))) __bf16 b8;
#define D static __device__ __forceinline__
constexpr int KK = 7168, NN = 6288, NT = 25, KS = 8, ST = 14, NU = 2,
              NC = 16;  // tiles, chunks, stages of 64 K a chunk, column blocks
                        // of 16 a wave and a tile
template <int N>
D void vm() {
  asm volatile("s_waitcnt vmcnt(%0)" ::"n"(N) : "memory");
}
D unsigned uni(unsigned v) { return __builtin_amdgcn_readfirstlane(v); }
D f4 mfma(u4 a, u4 b, f4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16((b8)a, (b8)b, c, 0, 0, 0);
}
D void st(void* p, u4 v) {
  asm volatile("global_store_dwordx4 %0, %1, off sc1\n\ts_nop 1" ::"v"(p),
               "v"(v)
               : "memory");
}
D u4 ld(const void* s, unsigned v) {
  u4 r;
  asm volatile("global_load_dwordx4 %0, %1, %2 sc1"
               : "=v"(r)
               : "v"(v), "s"(s)
               : "memory");
  return r;
}
D unsigned bf(float x) {
  unsigned b;
  __builtin_memcpy(&b, &x, 4);
  return (b + 0x7fff + ((b >> 16) & 1)) >> 16;
}
D unsigned long long now() { return __builtin_amdgcn_s_memrealtime(); }
#define AG __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
namespace ax {
constexpr unsigned EM = 0xffffffffu;
constexpr int H = 7168;
D f4 ev(u4 v) { return (f4)(v << 16); }
D f4 od(u4 v) { return (f4)(v & 0xffff0000u); }
D unsigned bf(float x) {
  unsigned b;
  __builtin_memcpy(&b, &x, 4);
  return (b + 0x7fff + ((b >> 16) & 1)) >> 16;
}
D u4 pk(f4 e, f4 o) {
  return u4{bf(e.x) | bf(o.x) << 16, bf(e.y) | bf(o.y) << 16,
            bf(e.z) | bf(o.z) << 16, bf(e.w) | bf(o.w) << 16};
}
D u4 lds_(const void* p) {
  u4 r;
  asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1"
               : "=v"(r)
               : "v"(p)
               : "memory");
  return r;
}  // system scope: a peer writes here
D u4 ldc(const void* p) {
  u4 r;
  asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(r) : "v"(p) : "memory");
  return r;
}
D void sts(void* p, u4 v) {
  asm volatile(
      "s_nop 1\n\tglobal_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1" ::"v"(p),
      "v"(v)
      : "memory");
}
D void sta(void* p, u4 v) {
  asm volatile(
      "s_nop 1\n\tglobal_store_dwordx4 %0, %1, off sc1\n\ts_nop 1" ::"v"(p),
      "v"(v)
      : "memory");
}
D void keep(u4& v) {
  asm volatile("" : "+v"(v));
}  // the value exists only from here on (the compiler does not know that an asm
   // load has not landed yet)
D void vm0() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
template <int C>
D float shr(float a) {
  unsigned x, r;
  __builtin_memcpy(&x, &a, 4);
  r = __builtin_amdgcn_update_dpp(0u, x, C, 0xf, 0xf, true);
  float f;
  __builtin_memcpy(&f, &r, 4);
  return f;
}
D float rl(float a, int l) {
  unsigned x;
  __builtin_memcpy(&x, &a, 4);
  x = __builtin_amdgcn_readlane(x, l);
  float f;
  __builtin_memcpy(&f, &x, 4);
  return f;
}
D bool any(bool b) { return __builtin_amdgcn_ballot_w64(b) != 0; }
// The stock exchange (amd-kernels norm/allreduce_attnres_rmsnorm_h7168_ranks8,
// same mailboxes, call counter, parity, sums, bits), one group of 512 threads a
// row: waves 0-6 send phase 1, bank sums and mix, receive phase 2, prefix,
// norm; wave 7 receives phase 1, reduces its rank's 896 columns, sends phase 2
// (own slice too).
#ifndef MAXR
  #error "MAXR = MAX_ROWS of the stock kernel: the mailboxes are shared with it"
#endif
#ifndef CAP
  #define CAP \
    0ull  // wait for ever, as the stock exchange does; a test sets a limit in
          // 10 ns, then flag[2] says that the values are wrong
#endif
D unsigned pk2(float a, float b) {
  unsigned r;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
  return r;
}
D u4 pkh(f4 e, f4 o) {
  return u4{pk2(e.x, o.x), pk2(e.y, o.y), pk2(e.z, o.z), pk2(e.w, o.w)};
}
D u4 snd(u4 v) {
  return u4{v.x == EM ? EM - 1 : v.x, v.y == EM ? EM - 1 : v.y,
            v.z == EM ? EM - 1 : v.z, v.w == EM ? EM - 1 : v.w};
}
D bool emp(u4 v) { return max(max(v.x, v.y), max(v.z, v.w)) == EM; }
D float hs(f4 v) { return (v.x + v.y) + (v.z + v.w); }
D f4 fm(f4 a, f4 b, f4 c) {
  return f4{__builtin_fmaf(a.x, b.x, c.x), __builtin_fmaf(a.y, b.y, c.y),
            __builtin_fmaf(a.z, b.z, c.z), __builtin_fmaf(a.w, b.w, c.w)};
}
D float ws(float t) {
  t += shr<0x118>(t);
  t += shr<0x114>(t);
  t += shr<0x112>(t);
  t += shr<0x111>(t);
  return (rl(t, 63) + rl(t, 47)) + (rl(t, 31) + rl(t, 15));
}  // lane 63 of the stock wave sum
D float s7(const float* p) {
  return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + p[6]);
}
// kda_entry_core.cu: the compiler moves these registers before KEYS waits for
// them
#ifdef KDA_ENTRY_PARTS
  #define KEYS_WAIT "\n\ts_waitcnt lgkmcnt(0)"
#else
  #define KEYS_WAIT
#endif
struct AxA {
  const char* x;
  char* const* bufs;
  int* cnt;
  const char* pre;
  char* pout;
  char* bank;
  const char *nw, *qk, *ow;
  float eps, oeps;
  int me, real, spre, sbm, sbr, widx;
};
#define RD(z) for (int p = 0; p < 2; p++)
template <int NB, bool FL>
D void arr(const AxA& a, int row, int tx, char* out, float* S, int* cn,
           int* flag) {
  int* err = flag + 2;
  const int lane = tx & 63, wv = tx >> 6;
  int* cr = a.cnt + row;
  typedef __attribute__((ext_vector_type(8))) unsigned s8;
  s8 bl, bh;
  int e;  // pointers and call number: scalar loads, open while the row's data
          // are asked for
  asm volatile(
      "s_load_dwordx8 %0, %3, 0x0\n\ts_load_dwordx8 %1, %3, "
      "0x20\n\ts_load_dword %2, %4, 0x0" KEYS_WAIT
      : "=&s"(bl), "=&s"(bh), "=&s"(e)
      : "s"(a.bufs), "s"(cr)
      : "memory");
  if (tx < 2) cn[tx] = 0;
  __syncthreads();
  // One in-order counter for loads and stores: a load behind a system-scope
  // store waits for that store's acknowledgement. So every load leaves before
  // the first send.
  const char* xr = a.x + (size_t)row * H * 2;
  const u4 E4 = {EM, EM, EM, EM};
  u4 x[2], wn[2], wq[2], wo[2], pv[2], vb[NB ? NB : 1][2];
  char* bk = a.bank + (size_t)row * a.sbm * 2;
  const int c[2] = {tx * 16, (tx + 448) * 16};
  const bool ok1 = lane < 48;
#define BP(d)                                                           \
  (char*)((d) < 4 ? (unsigned long long)bl[(d) * 2 & 7] |               \
                        (unsigned long long)bl[((d) * 2 + 1) & 7] << 32 \
                  : (unsigned long long)bh[(d) * 2 & 7] |               \
                        (unsigned long long)bh[((d) * 2 + 1) & 7] << 32)
  auto bx = [&](int k) {
    unsigned lo = bl[0], hi = bl[1];
#pragma unroll
    for (int d = 1; d < 8; d++) {
      unsigned l_ = d < 4 ? bl[d * 2] : bh[d * 2 - 8],
               h_ = d < 4 ? bl[d * 2 + 1] : bh[d * 2 - 7];
      asm("" : "+s"(l_), "+s"(h_));
      lo = k == d ? l_ : lo;
      hi = k == d ? h_ : hi;
    }
    return (char*)((unsigned long long)lo | (unsigned long long)hi << 32);
  };
#define KEYS                                                         \
  asm volatile("s_waitcnt lgkmcnt(0)"                                \
               : "+s"(bl), "+s"(bh), "+s"(e)::"memory");             \
  char* mine = bx(a.me);                                             \
  const int par = e & 1;                                             \
  auto slot = [&](int ph, int src) {                                 \
    return ((size_t)((ph * 2 + par) * MAXR + row) * 8 + src) * 1792; \
  };
  if (wv == 7) {
    KEYS int ix[2] = {lane, lane + 64};
    u4 own[2], g[2][8];
    char* in = mine + slot(0, 0);
#pragma unroll
    for (int j = 0; j < 2; j++)
      if (!j || ok1) {
        own[j] = ldc(xr + (a.me * 112 + ix[j]) * 16);
#pragma unroll
        for (int r = 0; r < 8; r++)
          if (r != a.me) g[j][r] = lds_(in + r * 1792 + ix[j] * 16);
      }
    vm0();
    unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
    for (;;) {
      bool w = false;
#pragma unroll
      for (int j = 0; j < 2; j++)
#pragma unroll
        for (int r = 0; r < 8; r++) {
          keep(g[j][r]);
          w |= (!j || ok1) && r != a.me && emp(g[j][r]);
        }
      if (!any(w)) break;
      if (CAP && __builtin_amdgcn_s_memrealtime() - t0 > CAP) {
        __hip_atomic_store(err, 2, AG);
        break;
      }
#pragma unroll
      for (int j = 0; j < 2; j++)
        if (!j || ok1)
#pragma unroll
          for (int r = 0; r < 8; r++)
            if (r != a.me) g[j][r] = lds_(in + r * 1792 + ix[j] * 16);
      vm0();
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
      if (!j || ok1) {
        keep(own[j]);
        f4 lo, hi;
#pragma unroll
        for (int r = 0; r < 8; r++) {
          u4 v = r == a.me ? own[j] : g[j][r];
          if (r)
            lo += ev(v), hi += od(v);
          else
            lo = ev(v), hi = od(v);
        }
        u4 v = snd(pkh(lo, hi));
#pragma unroll
        for (int d = 0; d < 8; d++)
          sts(BP(d) + slot(1, d >= a.real ? d : a.me) + ix[j] * 16, v);
#pragma unroll
        for (int r = 0; r < 8; r++)
          if (r != a.me) sts(in + r * 1792 + ix[j] * 16, E4);
      }
    __syncthreads();
    if (lane == 0)
      __hip_atomic_store(
          cr, e + 1, AG);  // everybody has read it: they passed two barriers
    return;
  }
  const int sl = tx / 112, idx = tx % 112;
#pragma unroll
  RD(0) x[p] = ldc(xr + c[p]);
#pragma unroll
  RD(0) {
    wn[p] = ldc(a.nw + c[p]);
    wq[p] = ldc(a.qk + c[p]);
    wo[p] = ldc(a.ow + c[p]);
    pv[p] = ldc(a.pre ? a.pre + (size_t)row * a.spre * 2 + c[p] : a.ow);
  }
#pragma unroll
  for (int b = 0; b < NB; b++)
#pragma unroll
    RD(0) vb[b][p] = ldc(bk + (size_t)b * a.sbr * 2 + c[p]);
  vm<8 + 2 * NB>();
  KEYS
#pragma unroll
  RD(0) {
    keep(x[p]);
    int k = sl + 4 * p;
    sts(bx(k) + slot(0, k >= a.real ? k : a.me) + idx * 16, snd(x[p]));
  }
  vm<2>();
#pragma unroll
  RD(0) {
    keep(wn[p]);
    keep(wq[p]);
    keep(wo[p]);
    keep(pv[p]);
  }
#pragma unroll
  for (int b = 0; b < NB; b++)
#pragma unroll
    RD(0) keep(vb[b][p]);
  f4 w1[2][2], m[2][2];
  const f4 z = {0, 0, 0, 0};
#pragma unroll
  RD(0) {
    w1[p][0] = ev(wn[p]) * ev(wq[p]);
    w1[p][1] = od(wn[p]) * od(wq[p]);
    m[p][0] = m[p][1] = z;
  }
  char* ad[2];
  u4 dl[2];
#pragma unroll
  RD(0) { ad[p] = mine + slot(1, sl + 4 * p) + idx * 16; }
  float mb = -3.0e38f, eb[8], den = 0.f;
  if constexpr (NB > 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) {
      f4 s = z, d = z;
#pragma unroll
      RD(0) {
        f4 v0 = ev(vb[b][p]), v1 = od(vb[b][p]);
        s = fm(v1, v1, fm(v0, v0, s));
        d = fm(v1, w1[p][1], fm(v0, w1[p][0], d));
      }
      float s_ = ws(hs(s)), d_ = ws(hs(d));
      if (lane == 63) S[b * 8 + wv] = s_, S[(8 + b) * 8 + wv] = d_;
    }
    if (lane == 0)
      __hip_atomic_fetch_add(cn, 1, __ATOMIC_RELEASE,
                             __HIP_MEMORY_SCOPE_WORKGROUP);
    while (__hip_atomic_fetch_add(cn, 0, __ATOMIC_ACQUIRE,
                                  __HIP_MEMORY_SCOPE_WORKGROUP) < 7);
    float lb[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) {
      lb[b] = s7(S + (8 + b) * 8) *
              __builtin_amdgcn_rsqf(s7(S + b * 8) * (1.0f / H) + a.eps);
      mb = b ? (lb[b] > mb ? lb[b] : mb) : lb[b];
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
      eb[b] = __builtin_amdgcn_exp2f((lb[b] - mb) * 1.4426950408889634f);
      den = b ? den + eb[b] : eb[b];
    }
#pragma unroll
    for (int b = 0; b < NB; b++)
#pragma unroll
      RD(0) {
        m[p][0] += ev(vb[b][p]) * eb[b];
        m[p][1] += od(vb[b][p]) * eb[b];
      }
  }
  f4 sb = z;
#pragma unroll
  RD(0) sb = fm(m[p][1], m[p][1], fm(m[p][0], m[p][0], sb));
  float sbb = ws(hs(sb));
  unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
  for (;;) {
#pragma unroll
    RD(0) dl[p] = lds_(ad[p]);
    vm0();
    keep(dl[0]);
    keep(dl[1]);
    if (!any(emp(dl[0]) | emp(dl[1]))) break;
    if (CAP && __builtin_amdgcn_s_memrealtime() - t0 > CAP) {
      __hip_atomic_store(err, 3, AG);
      break;
    }
  }
  f4 u[2][2], ss = z, du = z, bu = z;
  char *po = a.pout + (size_t)row * a.spre * 2,
       *bw = bk + (size_t)(a.widx < 0 ? 0 : a.widx) * a.sbr * 2;
#pragma unroll
  RD(0) {
    f4 lo = ev(dl[p]), hi = od(dl[p]);
    if (a.pre) lo += ev(pv[p]), hi += od(pv[p]);
    u4 q = pkh(lo, hi);
    u[p][0] = ev(q);
    u[p][1] = od(q);
    dl[p] = q;
    ss = fm(u[p][1], u[p][1], fm(u[p][0], u[p][0], ss));
    du = fm(u[p][1], w1[p][1], fm(u[p][0], w1[p][0], du));
    bu = fm(u[p][1], m[p][1], fm(u[p][0], m[p][0], bu));
  }
  {
    float q[4] = {ws(hs(ss)), ws(hs(du)), ws(hs(bu)), sbb};
    if (lane == 63)
#pragma unroll
      for (int i = 0; i < 4; i++) S[(16 + i) * 8 + wv] = q[i];
  }
  __syncthreads();
  float ssu = s7(S + 128), dotu = s7(S + 136), bub = s7(S + 144);
  sbb = s7(S + 152);
  float lp = dotu * __builtin_amdgcn_rsqf(ssu * (1.0f / H) + a.eps),
        mm = mb > lp ? mb : lp,
        al = __builtin_amdgcn_exp2f((mb - mm) * 1.4426950408889634f),
        sp = __builtin_amdgcn_exp2f((lp - mm) * 1.4426950408889634f);
  float inv = 1.0f / (al * den + sp), ca = al * inv, cs = sp * inv,
        ssm = ca * ca * sbb + 2.0f * ca * cs * bub + cs * cs * ssu,
        rs = __builtin_amdgcn_rsqf(ssm * (1.0f / H) + a.oeps);
  ca *= rs;
  cs *= rs;
#pragma unroll
  RD(0)
  sta(out + (size_t)row * H * 2 + c[p],
      pkh((m[p][0] * ca + u[p][0] * cs) * ev(wo[p]),
          (m[p][1] * ca + u[p][1] * cs) * od(wo[p])));
  if constexpr (FL) {
    vm0();
    if (lane == 0 && __hip_atomic_fetch_add(cn + 1, 1, __ATOMIC_ACQ_REL,
                                            __HIP_MEMORY_SCOPE_WORKGROUP) == 6)
      __hip_atomic_fetch_add(flag, 1, AG);
  }  // the seventh wave whose part of X is stored
#pragma unroll
  RD(0) {
    sta(po + c[p], dl[p]);
    if (a.widx >= 0) sta(bw + c[p], dl[p]);
    sts(ad[p], E4);
  }
}
}  // namespace ax
using ax::AxA;
// flag: [0] rows of X that are there (added by the launch before), [1]
// workgroups that have seen it, [2] error: a wait passed CAP
constexpr int P0 = 5, DEPTH = 12,
              AHEAD = 5;  // loads a wave may still have open when it looks for
                          // the flag; stages asked for ahead of the product
#define GP(p) ((__attribute__((address_space(1))) void*)const_cast<char*>(p))
#define LP(p) ((__attribute__((address_space(3))) void*)(p))
D int peek(const int* f) {
  int r;
  asm volatile(
      "s_dcache_inv\n\ts_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
      : "=s"(r)
      : "s"(f)
      : "memory");
  return r;
}  // flag: uncached memory; a scalar load does not queue behind the weights
D u4 dpp(u4 keep, u4 from, bool up) {
  u4 r;
#pragma unroll
  for (int e = 0; e < 4; e++)
    r[e] = up ? __builtin_amdgcn_update_dpp(keep[e], from[e], 0x118, 0xF, 0xF,
                                            false)
              : __builtin_amdgcn_update_dpp(keep[e], from[e], 0x108, 0xF, 0xF,
                                            false);
  return r;
}  // up: lanes i >= 8 take lane i - 8; else lanes i < 8 take lane i + 8
constexpr int PMAX(int mu) {
  return mu < 3 ? 14 : 11;
}  // more stages in registers would spill
template <int MU, int SR, int NB>
__global__ __launch_bounds__(512, 1) void ipe(
    AxA ar, const char* __restrict__ X, const char* __restrict__ W, u4* part,
    int* ctr, int* flag, unsigned short* out, int m, int os, int xp, int lim) {
  constexpr int PM = PMAX(MU), SL = ST - SR, XW = MU * 128,
                WW = NC * 128;  // stages in LDS (the first ones); u4 words a
                                // stage of X and of W
  __shared__ u4 L[ST * XW + SL * WW + 4];
  static_assert(sizeof(L) <= 163840 && sizeof(L) > 81920);
  const int G0 = (m + 7) / 8 * 8;
  int id = (int)blockIdx.x - G0, t, c, tx = threadIdx.x, lane = tx & 63,
      wv = uni(tx >> 6), i = lane & 15, q = lane >> 4;
  {
    int x = id & 7, j = id >> 3;
    if (j < 24) {
      t = j / KS * 8 + x;
      c = j % KS;
    } else {
      t = 24;
      c = x;
    }
  }  // the chunks of a tile on one XCD, those of tile 24 on all
  if (id < 0) {  // FIRST in the order of ids: these always have a place, and
                 // only the product's groups wait for them. Writes X, then
                 // raises the flag
    int row = blockIdx.x;
    if (row >= m) return;
    ax::arr<NB, true>(ar, row, tx, const_cast<char*>(X), (float*)L,
                      (int*)&L[64], flag);
    return;
  }
  int c0 = t * NC * 16;
  const char *xs = X + c * ST * 128, *ws = W + c * ST * 128;
  int* go = (int*)&L[ST * XW + SL * WW];
  int l = lane >> 3,
      kx = ((lane & 7) ^ l) * 16;  // in LDS: a block = 8 rows x 64 K, the 16 B
                                   // chunk k of a row lies at k ^ (row % 8)
  u4 R[SR][2][NU];
  unsigned wo[4];
  // One load = 8 rows x one whole line of 128 B; 16 rows x half a line, what
  // the product wants, streams 25% slower (measured). Load h brings: lanes i <
  // 8 row i (h 0) or i + 8, chunk q; lanes i >= 8 row i - 8 (h 0) or i, chunk 4
  // + q. One DPP move a register puts the other halves in place.
  const char* rh[NU][2];
#pragma unroll
  for (int u = 0; u < NU; u++)
#pragma unroll
    for (int h = 0; h < 2; h++)
      rh[u][h] =
          ws +
          (size_t)min(c0 + (wv * NU + u) * 16 + (i & 7) + h * 8, NN - 1) * KK *
              2 +
          (i >> 3) * 64 + q * 16;
#pragma unroll
  for (int u = 0; u < 4; u++)
    wo[u] = min(c0 + (u * 8 + wv) * 8 + l, NN - 1) * KK * 2 + kx;
  // 4 loads of 1 KB a wave and stage, always in stage order
#define WL(s)                                                                \
  {                                                                          \
    if ((s) < SL) {                                                          \
      for (int u = 0; u < 4; u++)                                            \
        __builtin_amdgcn_global_load_lds(                                    \
            GP(ws + (s) * 128 + wo[u]),                                      \
            LP(&L[ST * XW + (s) * WW + (u * 8 + wv) * 64]), 16, 0, 0);       \
    } else                                                                   \
      for (int u = 0; u < NU; u++)                                           \
        for (int h = 0; h < 2; h++)                                          \
          R[(s) < SL ? 0 : (s) - SL][h][u] =                                 \
              __builtin_nontemporal_load((const u4*)(rh[u][h] + (s) * 128)); \
  }
#pragma unroll
  for (int s = 0; s < P0; s++) WL(s)
  constexpr int XN = ST * XW / 64,
                XC = (XN + 7) / 8;  // 1 KB pieces of X, wave wv takes every 8th
                                    // (a wave without one reads the last again)
#define XLOOP                                                            \
  for (int z = 0; z < XC; z++) {                                         \
    int e = min(z * 8 + wv, XN - 1), s = e / (MU * 2), r = e % (MU * 2); \
    __builtin_amdgcn_global_load_lds(                                    \
        GP(xs + min(r * 8 + l, m - 1) * xp * 2 + s * 128 + kx),          \
        LP(&L[e * 64]), 16, 0, 16);                                      \
  }
  int ik = i * 8 + (q ^ (i & 7));
  asm(""
      : "+v"(
          ik));  // place of a lane's chunk h in a tile of LDS: (i * 8 + ((h * 4
                 // + q) ^ (i & 7))) = ik ^ h * 4; one register instead of three
  f4 C[MU][NU];
#pragma unroll
  for (int r = 0; r < MU; r++)
#pragma unroll
    for (int u = 0; u < NU; u++) C[r][u] = {0, 0, 0, 0};
#define A_(s, r, h) L[(s) * XW + (r) * 128 + (ik ^ ((h) * 4))]
#define MUL(s)                                                               \
  {                                                                          \
    _Pragma("unroll") for (int h = 0; h < 2; h++) {                          \
      u4 b[NU];                                                              \
      _Pragma("unroll") for (int u = 0; u < NU; u++) b[u] =                  \
          (s) < SL                                                           \
              ? L[ST * XW + (s) * WW + (wv * NU + u) * 128 + (ik ^ (h * 4))] \
          : h ? dpp(R[(s) < SL ? 0 : (s) - SL][1][u],                        \
                    R[(s) < SL ? 0 : (s) - SL][0][u], false)                 \
              : dpp(R[(s) < SL ? 0 : (s) - SL][0][u],                        \
                    R[(s) < SL ? 0 : (s) - SL][1][u], true);                 \
      _Pragma("unroll") for (int r = 0; r < MU; r++) {                       \
        u4 a = A_(s, r, h);                                                  \
        _Pragma("unroll") for (int u = 0; u < NU; u++) C[r][u] =             \
            mfma(b[u], a, C[r][u]);                                          \
      }                                                                      \
    }                                                                        \
  }
  auto seen =
      [&](bool wait) -> bool {  // the same answer for the whole workgroup
    __syncthreads();
    if (tx < 64) {
      int v = peek(flag);
      if (wait) {
        unsigned long long t0 = now();
        while (v < m) {
          __builtin_amdgcn_s_sleep(1);
          v = peek(flag);
          if (CAP && now() - t0 > CAP) {
            __hip_atomic_store(flag + 2, 1, AG);
            break;
          }
        }
      }
      if (tx == 0) *go = wait || v >= m;
    }
    __syncthreads();
    return uni(*go);
  };
  // X is read behind the stages that were asked for when it came: after P
  // of 14. Then every stage is multiplied as it arrives.
  auto rest = [&]<int P>() {
#pragma unroll
    XLOOP
    constexpr int A0 = P + AHEAD < ST ? P + AHEAD : ST,
                  WC = (A0 - P) *
                       4;  // only AHEAD stages are asked for at once: a wave
                           // whose load does not fit in the queue stands still
#pragma unroll
    for (int s = P; s < A0; s++) WL(s)
    __builtin_amdgcn_s_waitcnt(0x0f70 | (WC & 15) | ((WC >> 4) << 14));
    __syncthreads();
#pragma unroll
    for (int s = 0; s < ST; s++) {
      MUL(s) if (A0 + s < ST) WL(A0 + s)
    }
  };
  bool done = false;
#define STEP(P, PN)                                                   \
  if constexpr ((P) <= PM)                                            \
    if (!done) {                                                      \
      __builtin_amdgcn_s_waitcnt(0x0f70 | (DEPTH & 15) |              \
                                 ((DEPTH >> 4) << 14));               \
      if (seen((P) == PM)) {                                          \
        rest.template operator()<P>();                                \
        done = true;                                                  \
      } else {                                                        \
        _Pragma("unroll") for (int s = P; s < min(PN, PM); s++) WL(s) \
      }                                                               \
    }
  STEP(5, 8)
  STEP(8, 11)
  STEP(11, 14)
  STEP(14, 14)
  if (tx == 0 && __hip_atomic_fetch_add(flag + 1, 1, AG) == NT * KS - 1) {
    __hip_atomic_store(flag + 1, 0, AG);
    __hip_atomic_store(flag, 0, AG);
  }  // all have seen it: ready for the next step
  const int ln = __builtin_amdgcn_mbcnt_hi(
      ~0u, __builtin_amdgcn_mbcnt_lo(
               ~0u, 0u));  // lane, from no register: `lane`, `i` and `q` need
                           // not live through the products
  constexpr int E = MU * NC, PW = E * 64,
                BT = (E + 8 * KS - 1) /
                     (8 * KS);  // 1 KB entries (16 rows x 16 columns) a tile,
                                // words a partial, entries a wave adds
  u4* pt = part + (size_t)t * KS * PW;
#pragma unroll
  for (int r = 0; r < MU; r++)
#pragma unroll
    for (int u = 0; u < NU; u++) asm volatile("s_nop 15" : "+v"(C[r][u]));
  asm volatile("s_nop 15\n\ts_nop 15");
#pragma unroll
  for (int r = 0; r < MU; r++)
#pragma unroll
    for (int u = 0; u < NU; u++)
      st(pt + c * PW + (r * NC + wv * NU + u) * 64 + ln, (u4)C[r][u]);
  vm<0>();
  __syncthreads();
  // Hand-off without an unlimited wait. One word a tile: arrivals (bits 0-7),
  // exits (8-15), given-up shares (16 + c). A workgroup that has stored its
  // sums waits at most `lim` x 10 ns for the others, then adds its own share;
  // after that time it gives the share up and leaves. The atomic order decides:
  // a share given up before the last arrival is done by the last one to arrive
  // (which never waits), later its owner sees the full count and does it
  // itself. The last exit clears the word.
  if (tx == 0) {
    int* wd = ctr + t * 64;
    unsigned o = (unsigned)__hip_atomic_fetch_add(wd, 1, AG) + 1,
             mine = 1u << c, ex = 0;
    bool full = (o & 255) == KS;
    if (full) {
      mine |= o >> 16;
    } else {
      unsigned long long t0 = now();
      while (!full && now() - t0 < (unsigned long long)lim) {
        __builtin_amdgcn_s_sleep(2);
        full = (__hip_atomic_load(wd, AG) & 255) == KS;
      }
      if (!full) {
        o = (unsigned)__hip_atomic_fetch_add(wd, 256 + (1 << (16 + c)), AG);
        ex = 1;
        if ((o & 255) != KS) mine = 0;
      }
    }
    if (!ex) o = (unsigned)__hip_atomic_fetch_add(wd, 256, AG);
    if (((o >> 8) & 255) == KS - 1) __hip_atomic_store(wd, 0, AG);
    L[0].x = mine;
  }
  __syncthreads();
  unsigned left = uni(L[0].x);
  while (left) {
    int cc = __builtin_ctz(left);
    left &= left - 1;
    u4 v[BT][KS];
#pragma unroll
    for (int z = 0; z < BT; z++) {
      int e = (z * 8 + wv) * KS + cc;
      e = uni(e < E ? e : cc);
#pragma unroll
      for (int k = 0; k < KS; k++) v[z][k] = ld(pt + k * PW + e * 64, ln * 16);
    }
    vm<0>();
#pragma unroll
    for (int z = 0; z < BT; z++) {
      int e = (z * 8 + wv) * KS + cc;
      if (e >= E) break;
      f4 s = (f4)v[z][0];
#pragma unroll
      for (int k = 1; k < KS; k++) s += (f4)v[z][k];
      int row = e / NC * 16 + (ln & 15), col = c0 + e % NC * 16 + (ln >> 4) * 4;
      if (row < m && col < NN)
        *(uint2*)(out + (size_t)row * os + col) =
            make_uint2(bf(s.x) | bf(s.y) << 16, bf(s.z) | bf(s.w) << 16);
    }
  }
}
// eps, oeps: of the AttnRes score norm and of the output norm. Returns a HIP
// error, -1: rows, -2: bank depth
struct Entry {
  AxA ar;
  void* X;
  const void* w;
  void* part;
  int *ctr, *flag;
  void* out;
  int m, nb, os, lim;
};
#ifndef KDA_ENTRY_PARTS  // kda_entry_core.cu takes the pieces above, not this
                         // launch
template <int NB>
static void go(const Entry& a, hipStream_t s) {
  const int n = NT * KS + (a.m + 7) / 8 * 8;
  #define G(MU, SR)                                                           \
    ipe<MU, SR, NB><<<n, 512, 0, s>>>(                                        \
        a.ar, (const char*)a.X, (const char*)a.w, (u4*)a.part, a.ctr, a.flag, \
        (unsigned short*)a.out, a.m, a.os, KK, a.lim)
  if (a.m <= 16)
    G(1, 10);
  else if (a.m <= 32)
    G(2, 11);
  else
    G(3, 12);
}
extern "C" int kda_entry(const Entry* a, hipStream_t s) {
  if (a->m <= 0 || a->m > 48) return -1;
  hipGetLastError();  // an old error of this thread is not ours
  switch (a->nb) {
    case 0:
      go<0>(*a, s);
      break;
    case 1:
      go<1>(*a, s);
      break;
    case 2:
      go<2>(*a, s);
      break;
    case 3:
      go<3>(*a, s);
      break;
    case 4:
      go<4>(*a, s);
      break;
    case 5:
      go<5>(*a, s);
      break;
    case 6:
      go<6>(*a, s);
      break;
    case 7:
      go<7>(*a, s);
      break;
    case 8:
      go<8>(*a, s);
      break;
    default:
      return -2;
  }
  return (int)hipGetLastError();
}
#endif
