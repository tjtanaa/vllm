// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// The attention half of a KDA layer up to o_proj in ONE launch, for a few rows:
// the exchange, the norm and the in_proj product of kda_entry.cu, then f_b,
// causal conv, delta rule and gated RMSNorm (the decode core of kda_in_core.cu
// for Q rows a request). Host side: kda_entry_core.py. Q rows a request, one
// state slot a token, at most 16 rows.
//
// A core unit = one request x one head, or half of the head's state rows with 1
// or 2 requests. It has a workgroup from the start (a row group becomes one
// when its row is out): state, weights and history are loaded before the
// product is there, and it adds the partial sums of its columns itself, so the
// product's groups leave as soon as their sums are stored. Placement by id: row
// groups, core units, product groups. The product waits for the row groups only
// and a core unit for the product and its other half only, so the launch goes
// through as long as one compute unit is left beside the first two (at most
// 56). ctr (int32 words, zeroed once): 0 parity of the launch, 32 core units
// that are done, SUMS + .. see `core`. part: two sets of sums, all bits set at
// the start = empty.
#define KDA_ENTRY_PARTS
#include "kda_entry.cu"
#ifndef Q
  #error "Q = rows a request: 4, 6 or 8"
#endif
struct Core {
  const char *fbw, *a_log, *dtb, *cw, *cs, *state, *idx, *acc, *nw;
  unsigned short* out;
  long cs_slot, st_slot;
  int cs_pos, idx_stride, out_stride, nseq;
  float lbc, eps;
};
D float bff(unsigned v) { return __builtin_bit_cast(float, v << 16); }
D float rbf(float x) {
  unsigned b = __builtin_bit_cast(unsigned, x);
  return __builtin_bit_cast(float,
                            (b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000u);
}
D float ex2(float x) { return __builtin_amdgcn_exp2f(x); }
D float sig(float x) {
  return __builtin_amdgcn_rcpf(1.0f + ex2(x * -1.4426950408889634f));
}
#define DPPF(v, ctrl, rm, old)                                                 \
  __builtin_bit_cast(                                                          \
      float, __builtin_amdgcn_update_dpp(__builtin_bit_cast(int, old),         \
                                         __builtin_bit_cast(int, v), ctrl, rm, \
                                         0xF, true))
D float sum8(float v) {
  v = v + DPPF(v, 0xB1, 0xF, 0.f);
  v = v + DPPF(v, 0x4E, 0xF, 0.f);
  v = v + DPPF(v, 0x141, 0xF, 0.f);
  return v;
}
D float wsum(float a) {  // sum over the 64 lanes, in every lane
  a = a + DPPF(a, 0x118, 0xF, 0.f);
  a = a + DPPF(a, 0x114, 0xF, 0.f);
  a = a + DPPF(a, 0x112, 0xF, 0.f);
  a = a + DPPF(a, 0x111, 0xF, 0.f);
  a = DPPF(a, 0x142, 0xA, a) + a;
  a = a + DPPF(a, 0x143, 0xF, 0.f);
  return __builtin_bit_cast(
      float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, a), 63));
}
D f4 fma4(f4 a, f4 b, f4 c) {
  return f4{fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z),
            fmaf(a.w, b.w, c.w)};
}
constexpr int
    LPJ = 1536,
    PWE = NC * 64, NITEM = Q * 161,
    NIT = (NITEM + 511) /
          512;  // PWE: words a partial of the product (one block of 16 rows);
                // items: lines of 4 columns, 5 x 32 a row, then beta
#ifdef TS       // tests: 100 MHz stamps, 8 a workgroup, behind the counters
  #define STAMP(id, k) \
    if (tx == 0) ((unsigned long long*)(ctr + 4096))[(id) * 8 + (k)] = now();
#else
  #define STAMP(id, k)
#endif
struct CoreMem {
  u4 px[(3 + Q) * 5 * 16];
  f4 cw[3 * 4 * 32], sets[Q * 5 * 32];
  float sc[2 * Q], pt[Q * 8], ob[Q * 128];
};
static_assert(sizeof(CoreMem) <= 81920);
// SP: a unit has 64 of the head's 128 state rows, the other half is another
// workgroup; they add their sums of squares through `ctr` + SUMS
constexpr int PALL =
    NT * KS * PWE;  // words of one set of partial sums: two sets take turns,
                    // the product of a launch empties the other one
constexpr int SUMS =
    2048;  // word + (request * 12 + head) * 32 + half * 16 + token: bits of the
           // sum + 1, 0 = not there yet. A wave's loads and stores leave in
           // order, so the sums stand behind its state rows
template <bool SP>
D void core(const Core& A, const u4* part, int* ctr, CoreMem& M, int n, int hv,
            int half, int tx, int units) {
  constexpr int NR = SP ? 1 : 2;  // state rows a lane
  const int lane = tx & 63, w = uni(tx >> 6), s = lane & 7, l16 = lane & 15,
            qd = lane >> 4,
            v0 = (SP ? half * 64 : 0) + (w * 8 + (lane >> 3)) * NR, n0 = n * Q;
  const int me_ = (n * 12 + hv) * (SP ? 2 : 1) + half;
  STAMP(me_, 0)
  // ---- before the product is there: state (NR rows x 16 columns a lane), f_b,
  // conv and norm weights, history rows
  const int* ix = (const int*)A.idx + n * A.idx_stride;
  const int na = ((const int*)A.acc)[n], seed = na > 1 ? na - 1 : 0;
  int slots[Q], slot0;
#pragma unroll
  for (int k = 0; k < Q; k++) slots[k] = ix[k];
  slot0 = slots[0];
#pragma unroll
  for (int k = 1; k < Q; k++) slot0 = seed == k ? slots[k] : slot0;
  f4 S[NR][4];
  {
    const f4* src = (const f4*)(A.state + slot0 * A.st_slot + (long)hv * 65536);
#pragma unroll
    for (int i = 0; i < NR; i++)
#pragma unroll
      for (int k = 0; k < 4; k++) S[i][k] = src[(v0 + i) * 32 + s + 8 * k];
  }
  f4 cwl = {0, 0, 0, 0};
  if (tx < 384)
    cwl = ((const f4*)
               A.cw)[(((tx >> 7) * 4 + ((tx >> 5) & 3)) * LPJ + hv * 128) / 4 +
                     (tx & 31)];
  const float aexp = expf(((const float*)A.a_log)[hv]);
  u4 bfr[4];
#pragma unroll
  for (int kb = 0; kb < 4; kb++)
    bfr[kb] = *(const u4*)(A.fbw + (((long)hv * 128 + 16 * w + l16) * 128 +
                                    32 * kb + 8 * qd) *
                                       2);
  const float dt = ((const float*)A.dtb)[hv * 128 + 16 * w + l16];
  const unsigned nwp = ((const unsigned*)A.nw)[lane];
  const float nw0 = bff(nwp & 0xffff), nw1 = bff(nwp >> 16);
  char* csr = const_cast<char*>(A.cs) + (long)slots[0] * A.cs_slot;
  const int si_h = tx / 48, p_h = (tx % 48) / 16, c16h = tx & 15;
  if (tx < 384) M.cw[tx] = cwl;
  if (tx < 144)
    M.px[(p_h * 5 + si_h) * 16 + c16h] = *(
        const u4*)(csr +
                   ((long)(seed + p_h) * A.cs_pos + si_h * LPJ + hv * 128) * 2 +
                   c16h * 16);  // px: [3 history rows, Q tokens][q k v gate
                                // f_a][128] bf16
  // ---- the product's sums of this head's columns
  STAMP(me_, 1)
  u4 v[NIT][KS];
  int item[NIT];
  unsigned at[NIT];
  const int par = *ctr & 1;
  const u4* pp = part + par * PALL;
#pragma unroll
  for (int z = 0; z < NIT; z++) {
    const int it = z * 512 + tx, u = it < NITEM ? it : tx, j = u % Q,
              sc = u / Q, sg = sc >> 5,
              c = sc < 160 ? (sg < 4 ? (hv & 1) * 128 : 0) + (sc & 31) * 4
                           : 128 + (hv & ~3),
              t = sg < 4 ? sg * 6 + (hv >> 1) : 24;
    item[z] = it;
    at[z] =
        ((t * KS * PWE) + (c >> 4) * 64 + ((c >> 2) & 3) * 16 + n0 + j) * 16;
  }
  // the sums themselves say that they are there: a wave asks again until none
  // of its words is empty
#pragma unroll
  for (int z = 0; z < NIT; z++)
    for (;;) {
#pragma unroll
      for (int k = 0; k < KS; k++) v[z][k] = ld(pp + k * PWE, at[z]);
      vm<0>();
      bool w_ = false;
#pragma unroll
      for (int k = 0; k < KS; k++) {
        ax::keep(v[z][k]);
        w_ |= ax::emp(v[z][k]);
      }
      if (!ax::any(w_)) break;
      __builtin_amdgcn_s_sleep(2);
    }
  STAMP(me_, 2) STAMP(me_, 3) uint2* px2 = (uint2*)M.px;
#pragma unroll
  for (int z = 0; z < NIT; z++) {
    f4 a = (f4)v[z][0];
#pragma unroll
    for (int k = 1; k < KS; k++) a += (f4)v[z][k];
    const int it = item[z], j = it % Q, sc = it / Q;
    if (it < Q * 160)
      px2[((j + 3) * 5 + (sc >> 5)) * 32 + (sc & 31)] =
          make_uint2(bf(a.x) | bf(a.y) << 16, bf(a.z) | bf(a.w) << 16);
    else if (it < NITEM) {
      int e = hv & 3;
      M.sc[2 * j + 1] = sig(rbf(e == 0   ? a.x
                                : e == 1 ? a.y
                                : e == 2 ? a.z
                                         : a.w));
    }
  }
  __syncthreads();
  // ---- gate product, conv + SiLU, norms (wave w < Q has token w)
  float* lds = (float*)M.sets;
  int ar = (l16 & 3) < 2 ? 2 * (l16 >> 2) + (l16 & 1) : 0;
  ar = ar < Q ? ar : 0;
  f4 g4 = {0, 0, 0, 0};
#pragma unroll
  for (int kb = 0; kb < 4; kb++)
    g4 = mfma(M.px[((ar + 3) * 5 + 4) * 16 + 4 * kb + qd], bfr[kb], g4);
#pragma unroll
  for (int e = 0; e < 2; e++) {
    int tq = 2 * qd + e;
    float g = ex2(A.lbc * sig(aexp * (rbf(e ? g4.y : g4.x) + dt)));
    if (tq < Q) lds[(tq * 5 + 3) * 128 + 16 * w + l16] = g;
  }
  if (w < Q) {
    float ys[6];
    const unsigned* px1 = (const unsigned*)M.px;
    const float* cwp = (const float*)M.cw;
#pragma unroll
    for (int si = 0; si < 3; si++) {
      float a[2];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        unsigned wv = px1[((w + k) * 5 + si) * 64 + lane];
        float x[2] = {bff(wv & 0xffff), bff(wv >> 16)};
#pragma unroll
        for (int e = 0; e < 2; e++) {
          float c = cwp[(si * 4 + k) * 128 + 2 * lane + e];
          a[e] = k == 0 ? x[e] * c : fmaf(x[e], c, a[e]);
        }
      }
#pragma unroll
      for (int e = 0; e < 2; e++) ys[2 * si + e] = a[e] * sig(a[e]);
    }
    float qq = wsum(ys[0] * ys[0] + ys[1] * ys[1]),
          kk = wsum(ys[2] * ys[2] + ys[3] * ys[3]),
          qk = wsum(ys[0] * ys[2] + ys[1] * ys[3]);
    float rq = __builtin_amdgcn_rsqf(qq + 1e-6f) * 0.08838834764831845f,
          rk = __builtin_amdgcn_rsqf(kk + 1e-6f);
    int b = w * 640 + 2 * lane;
    unsigned og = px1[((w + 3) * 5 + 3) * 64 + lane];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      lds[b + e] = ys[e] * rq;
      lds[b + 128 + e] = ys[2 + e] * rk;
      lds[b + 256 + e] = ys[4 + e];
    }
    lds[b + 512] = nw0 * sig(bff(og & 0xffff));
    lds[b + 513] = nw1 * sig(bff(og >> 16));
    if (lane == 0) M.sc[2 * w] = qk * (rq * rk);
  }
  __syncthreads();
  // ---- tokens
  STAMP(me_, 4)
#pragma unroll
  for (int t = 0; t < Q; t++) {
    const f4* z = M.sets + t * 160;
    float qkn = M.sc[2 * t], bt = M.sc[2 * t + 1];
    f4 dd[NR][4], sk4[NR], sq4[NR], km[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      f4 am = z[96 + s + 8 * k], qm = z[s + 8 * k];
      km[k] = z[32 + s + 8 * k];
#pragma unroll
      for (int i = 0; i < NR; i++) {
        dd[i][k] = S[i][k] * am;
        f4 d = dd[i][k];
        if (k == 0) {
          sk4[i] = d * km[0];
          sq4[i] = d * qm;
        } else {
          sk4[i] = fma4(d, km[k], sk4[i]);
          sq4[i] = fma4(d, qm, sq4[i]);
        }
      }
    }
    float ss = 0.f;
    f4* dst = (f4*)(const_cast<char*>(A.state) + (long)slots[t] * A.st_slot +
                    (long)hv * 65536);
#pragma unroll
    for (int i = 0; i < NR; i++) {
      float sk = sum8((sk4[i].x + sk4[i].y) + (sk4[i].z + sk4[i].w)),
            sq = sum8((sq4[i].x + sq4[i].y) + (sq4[i].z + sq4[i].w));
      float er = (lds[(t * 5 + 2) * 128 + v0 + i] - sk) * bt, o = sq + er * qkn;
      ss = ss + o * o;
      const f4 e4 = {er, er, er, er};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        S[i][k] = fma4(e4, km[k], dd[i][k]);
        if (slots[t] > 0)
          __builtin_nontemporal_store(S[i][k], dst + (v0 + i) * 32 + s + 8 * k);
      }
      if (s == 0) M.ob[t * 128 + v0 + i] = o;
    }
    float tot = wsum(ss * 0.125f);
    if (lane == 0) M.pt[t * 8 + w] = tot;
  }
  STAMP(me_, 5)
  __syncthreads();
  if constexpr (SP) {
    int* xw = ctr + SUMS + (n * 12 + hv) * 32 + half * 16;
    const int* xr = ctr + SUMS + (n * 12 + hv) * 32 + (1 - half) * 16;
    if (tx < Q) {
      float ts = M.pt[tx * 8];
#pragma unroll
      for (int k = 1; k < 8; k++) ts += M.pt[tx * 8 + k];
      M.pt[tx * 8] = ts;
      const int e = __builtin_bit_cast(int, ts) + 1;
      __hip_atomic_store(xw + tx, e ? e : 1, AG);
    }
    if (tx >= 448 && tx < 448 + Q) {
      int r_;
      while (!(r_ = __hip_atomic_load(xr + tx - 448, AG)));
      __hip_atomic_store(const_cast<int*>(xr) + tx - 448, 0, AG);
      M.sc[tx - 448] = __builtin_bit_cast(float, r_ - 1);
    }
    __syncthreads();
  }
  // ---- new conv rows: 0, 1 from history rows 1, 2; 2 + j from token j. They
  // replace the rows that the other half reads at its start, so they wait for
  // its sums above
  const bool real =
      slots[0] > 0 &&
      half ==
          0;  // slot 0: a padding request of the graph, nothing of it is kept
  if (real && tx < 96) {
    int sk = tx / 32, rk = (tx & 31) / 16;
    *(u4*)(csr + ((long)rk * A.cs_pos + sk * LPJ + hv * 128) * 2 + c16h * 16) =
        M.px[((1 + rk) * 5 + sk) * 16 + c16h];
  }
  if (real && tx < 48 * Q) {
    int sx = tx / (16 * Q), jx = tx % (16 * Q) / 16;
    *(u4*)(csr + ((long)(2 + jx) * A.cs_pos + sx * LPJ + hv * 128) * 2 +
           c16h * 16) = M.px[((jx + 3) * 5 + sx) * 16 + c16h];
  }
#pragma unroll
  for (int t = 0; t < Q; t++) {
    float ts = M.pt[t * 8];
    if (SP) ts += M.sc[t];  // sc: the sums of the other half
#pragma unroll
    for (int k = 1; k < (SP ? 1 : 8); k++) ts += M.pt[t * 8 + k];
    float r = __builtin_amdgcn_rsqf(ts * (1.0f / 128) + A.eps);
    int b = (t * 5 + 4) * 128 + v0;
    unsigned o0 = bf(M.ob[t * 128 + v0] * r * lds[b]),
             o1 = SP ? 0 : bf(M.ob[t * 128 + v0 + 1] * r * lds[b + 1]);
    unsigned short* to = A.out + (long)(n0 + t) * A.out_stride + hv * 128 + v0;
    if (s == 0) {
      if (SP)
        *to = o0;
      else
        *(unsigned*)to = o0 | o1 << 16;
    }
  }
  __syncthreads();
  if (tx == 0 && __hip_atomic_fetch_add(ctr + 32, 1, AG) == units - 1) {
    __hip_atomic_store(ctr + 32, 0, AG);
    __hip_atomic_store(ctr, par + 1, AG);
  }  // every unit has its sums, so every group has read the parity
#ifdef TS
  STAMP(me_, 6) asm volatile("s_waitcnt vmcnt(0)" :: : "memory");
  STAMP(me_, 7)
#endif
}
// kda_entry.cu's `ipe` for one block of 16 rows, up to the store of the partial
// sums; the names are the ones its macros use
template <int NB, bool SP>
__global__ __launch_bounds__(512, 1) void ipc(AxA ar,
                                              const char* __restrict__ X,
                                              const char* __restrict__ W,
                                              u4* part, int* ctr, int* flag,
                                              int m, int xp, Core A) {
  constexpr int MU = 1, SR = 10, PM = PMAX(MU), SL = ST - SR, XW = MU * 128,
                WW = NC * 128;
  __shared__ u4 L[ST * XW + SL * WW + 4];
  static_assert(sizeof(L) <= 163840 && sizeof(L) > 81920);
  const int G0 = (m + 7) / 8 * 8, units = A.nseq * (SP ? 24 : 12),
            G1 = SP ? (A.nseq == 1 ? 32 : 48) : G0 + (units + 7) / 8 * 8;
  int id = (int)blockIdx.x - G1, t, c, tx = threadIdx.x, lane = tx & 63,
      wv = uni(tx >> 6), i = lane & 15, q = lane >> 4;
  if (id < 0) {
    int row = blockIdx.x;
    if (row < m)
      ax::arr<NB, true>(ar, row, tx, const_cast<char*>(X), (float*)L,
                        (int*)&L[64], flag);
    if constexpr (SP) {  // the row groups become core units when their row is
                         // out; the halves of a head on one XCD
      __syncthreads();
      int h = (row >> 4) * 8 + (row & 7);
      if (h < A.nseq * 12)
        core<true>(A, part, ctr, *(CoreMem*)L, h / 12, h % 12, (row >> 3) & 1,
                   tx, units);
    } else if (row >= G0 && row - G0 < units)
      core<false>(A, part, ctr, *(CoreMem*)L, (row - G0) / 12, (row - G0) % 12,
                  0, tx, units);
    return;
  }
  {
    int x = id & 7, j = id >> 3;
    if (j < 24) {
      t = j / KS * 8 + x;
      c = j % KS;
    } else {
      t = 24;
      c = x;
    }
  }
  STAMP(64 + id, 0)
  int c0 = t * NC * 16;
  const char *xs = X + c * ST * 128, *ws = W + c * ST * 128;
  int* go = (int*)&L[ST * XW + SL * WW];
  int l = lane >> 3, kx = ((lane & 7) ^ l) * 16;
  u4 R[SR][2][NU];
  unsigned wo[4];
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
#pragma unroll
  for (int s = 0; s < P0; s++) WL(s)
  constexpr int XN = ST * XW / 64, XC = (XN + 7) / 8;
  int ik = i * 8 + (q ^ (i & 7));
  asm("" : "+v"(ik));
  f4 C[MU][NU];
#pragma unroll
  for (int u = 0; u < NU; u++) C[0][u] = {0, 0, 0, 0};
  auto seen = [&](bool wait) -> bool {
    __syncthreads();
    if (tx < 64) {
      int v = peek(flag);
      if (wait)
        while (v < m) {
          __builtin_amdgcn_s_sleep(1);
          v = peek(flag);
        }
      if (tx == 0) *go = wait || v >= m;
    }
    __syncthreads();
    return uni(*go);
  };
  auto rest = [&]<int P>() {
#pragma unroll
    XLOOP
    constexpr int A0 = P + AHEAD < ST ? P + AHEAD : ST, WC = (A0 - P) * 4;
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
  STEP(5, 8)
  STEP(8, 11)
  STEP(11, 14)
  STEP(14, 14)
  if (tx == 0 && __hip_atomic_fetch_add(flag + 1, 1, AG) == NT * KS - 1) {
    __hip_atomic_store(flag + 1, 0, AG);
    __hip_atomic_store(flag, 0, AG);
  }
  const int ln =
      __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
  const int par = *ctr & 1;
  u4* pt = part + par * PALL + ((size_t)t * KS + c) * PWE;
#pragma unroll
  for (int u = 0; u < NU; u++) asm volatile("s_nop 15" : "+v"(C[0][u]));
  asm volatile("s_nop 15\n\ts_nop 15");
#pragma unroll
  for (int u = 0; u < NU; u++)
    st(pt + (wv * NU + u) * 64 + ln, ax::snd((u4)C[0][u]));
  const u4 E4 = {ax::EM, ax::EM, ax::EM, ax::EM};
  u4* old = part + (PALL - par * PALL) + ((size_t)t * KS + c) * PWE;
#pragma unroll
  for (int u = 0; u < NU; u++) st(old + (wv * NU + u) * 64 + ln, E4);
#ifdef TS
  vm<0>();
  __syncthreads();
#endif
  STAMP(64 + id, 1)
}
// Returns a HIP error, -1: rows, -2: bank depth. Every workgroup of the launch
// has a compute unit of its own
extern "C" int kda_entry_core(const Entry* a, const Core* k, hipStream_t s) {
  const bool sp = k->nseq <= 2;
  const int n =
      NT * KS + (sp ? k->nseq * 16 + 16
                    : (a->m + 7) / 8 * 8 + (k->nseq * 12 + 7) / 8 * 8);
  if (a->m <= 0 || a->m > 16 || a->m != k->nseq * Q || n > 256) return -1;
  hipGetLastError();
  switch (a->nb) {
#define L_(NB, SP)                                                           \
  ipc<NB, SP><<<n, 512, 0, s>>>(a->ar, (const char*)a->X, (const char*)a->w, \
                                (u4*)a->part, a->ctr, a->flag, a->m, KK, *k)
#define C_(NB)       \
  case NB:           \
    if (sp)          \
      L_(NB, true);  \
    else             \
      L_(NB, false); \
    break;
    C_(0) C_(1) C_(2) C_(3) C_(4) C_(5) C_(6) C_(7) C_(8) default : return -2;
  }
  return (int)hipGetLastError();
}
