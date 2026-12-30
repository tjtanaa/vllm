// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Kimi-K3 KDA decode step as ONE launch: in_proj (BF16, out[m, 6288] = X[m,
// 7168] @ W^T), f_b, causal conv, delta rule and gated RMSNorm. Host side:
// kda_in_core.py. 4 rows a request, one state slot a token, m <= 192. With tags
// the step writes one full state a request and records of the other rows (see
// Pre); without (tag = 0) it writes the state of every row.
//
// Product: a workgroup = one tile of 128 columns x one of KS chunks of K; WM x
// WN waves split its rows and columns. RS stages of 64 K are in flight, X and W
// come by LDS DMA in whole cache lines, and W is read from memory once. The
// FP32 partial sums go to `part`; a core unit adds the KS sums of its columns
// in fixed order and rounds once to bf16. Core unit = one request x one head.
//
// No workgroup waits for one that may not have started (compute units can be
// held by another queue, reserved or missing):
//  1. every workgroup counts itself in at its start (`started`, T a launch) and
//  makes its product without waiting for anybody;
//  2. then it stays only if all T of the launch have started; if they have not
//  within LIM it leaves and frees its compute unit;
//  3. core units are drawn by ticket, so one that left took no work along. The
//  last workgroup to start sees the full count and stays;
//  4. who draws a unit waits only for products of started workgroups, and those
//  finish by 1.
// ctr (int32 words, zeroed once, never reset): tile t * 1088 + 160 arrivals;
// STARTW started (int64); TICKW tickets (int64): launch << 20 | next
#include <hip/hip_runtime.h>
typedef __attribute__((ext_vector_type(4))) unsigned u4;
typedef __attribute__((ext_vector_type(4))) float f4;
typedef __attribute__((ext_vector_type(8))) __bf16 b8;
#define D static __device__ __forceinline__
constexpr int STARTW = 250 * 1088, TICKW = 252 * 1088;
constexpr unsigned LIM = 1000;  // of 100 MHz
constexpr int KK = 7168, NN = 6288;
template <int N>
D void vm() {
  asm volatile("s_waitcnt vmcnt(%0)" ::"n"(N) : "memory");
}
D void dma(const char* s, unsigned v, unsigned lds) {
  asm volatile(
      "s_mov_b32 m0, %2\n\ts_nop 0\n\tglobal_load_lds_dwordx4 %0, %1" ::"v"(v),
      "s"(s), "s"(lds)
      : "memory", "m0");
}
D unsigned uni(unsigned v) { return __builtin_amdgcn_readfirstlane(v); }
D f4 mfma(u4 a, u4 b, f4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16((b8)a, (b8)b, c, 0, 0, 0);
}
// (the store's data registers may not be written right behind it, and the
// compiler does not see that hazard in inline asm)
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
struct Core {
  const char *fbw, *a_log, *dtb, *cw, *cs, *state, *idx, *acc, *nw;
  unsigned short* out;
  long cs_slot, st_slot;
  int cs_pos, idx_stride, out_stride, nseq;
  float lbc, eps;
  const char* pos;
  int psz, block, near;
  int* tag;
};
// a request whose first row is within `near` tokens of a block border writes
// all four states: the runner copies the accepted one into the next block
D bool full_(const Core& A, int n) {
  if (!A.tag) return true;
  int q = ((const int*)A.pos)[4L * n * A.psz] % A.block;
  return q < A.near || q >= A.block - A.near;
}
D float bff(unsigned v) { return __builtin_bit_cast(float, v << 16); }
D float rbf(float x) {
  unsigned b = __builtin_bit_cast(unsigned, x);
  return __builtin_bit_cast(float,
                            (b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000u);
}
D float rcpf_(float x) { return __builtin_amdgcn_rcpf(x); }
D float ex2(float x) { return __builtin_amdgcn_exp2f(x); }
D float sig(float x) { return rcpf_(1.0f + ex2(x * -1.4426950408889634f)); }
#define DPP(v, ctrl, rm, old)                                                  \
  __builtin_bit_cast(                                                          \
      float, __builtin_amdgcn_update_dpp(__builtin_bit_cast(int, old),         \
                                         __builtin_bit_cast(int, v), ctrl, rm, \
                                         0xF, true))
D float sum8(float v) {
  v = v + DPP(v, 0xB1, 0xF, 0.f);
  v = v + DPP(v, 0x4E, 0xF, 0.f);
  v = v + DPP(v, 0x141, 0xF, 0.f);
  return v;
}
D float wsum(float a) {  // sum over the 64 lanes, in every lane
  a = a + DPP(a, 0x118, 0xF, 0.f);
  a = a + DPP(a, 0x114, 0xF, 0.f);
  a = a + DPP(a, 0x112, 0xF, 0.f);
  a = a + DPP(a, 0x111, 0xF, 0.f);
  a = DPP(a, 0x142, 0xA, a) + a;
  a = a + DPP(a, 0x143, 0xF, 0.f);
  return __builtin_bit_cast(
      float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, a), 63));
}
constexpr int T4 = 4, LP = 1536;
struct CoreMem {
  u4 px[7 * 5 * 16];
  f4 rec[3 * 96], cw[3 * 4 * 32], sets[T4 * 5 * 32];
  float sc[8], pt[T4 * 8], ob[T4 * 128];
};
// One full state a step: the one after row 0, in the slot of row 0. Rows 1 to 3
// leave a record in their own slot, 1536 bytes a head: key, decay (128 floats
// each), error (128); tag[slot * 12 + head] = 1 says that a slot holds a
// record. The next step takes the state of row 0 and applies the records of the
// accepted rows with the operations of the token loop.
struct Pre {
  f4 S[2][4];
  bool full;
  int nrec, seed, cslot;
  int slots[4];
};
D void core_pre(const Core& A, int n, int hv, int w, int lane,
                Pre& P) {  // the state rows of this lane: 2 rows x 16 columns
  const int* ix = (const int*)A.idx + n * A.idx_stride;
  int na = ((const int*)A.acc)[n];
  for (int k = 0; k < 4; k++) P.slots[k] = ix[k];
  P.seed = na > 1 ? na - 1 : 0;
  int sl = P.seed == 0   ? P.slots[0]
           : P.seed == 1 ? P.slots[1]
           : P.seed == 2 ? P.slots[2]
                         : P.slots[3];
  P.cslot = P.slots[0];
  P.nrec = P.seed && A.tag && A.tag[sl * 12 + hv] ? P.seed : 0;
  int slot0 = P.nrec ? P.slots[0] : sl;
  P.full = full_(A, n);
  int s = lane & 7, v0 = w * 16 + (lane >> 3) * 2;
  const f4* src = (const f4*)(A.state + slot0 * A.st_slot + (long)hv * 65536);
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int k = 0; k < 4; k++) P.S[i][k] = src[(v0 + i) * 32 + s + 8 * k];
}
// partial sums of tile th: part + th * KS * PW, entry (row / 16) * 8 + (column
// % 128) / 16, lane 16 (column % 16 / 4) + row % 16 loads and wait in one asm:
// the compiler may otherwise copy a register before its load has landed
D void ld5(const u4* p, long d, u4 (&v)[5]) {
  asm volatile(
      "global_load_dwordx4 %0, %5, off sc1\n\tglobal_load_dwordx4 %1, %6, off "
      "sc1\n\tglobal_load_dwordx4 %2, %7, off sc1\n\tglobal_load_dwordx4 %3, "
      "%8, off sc1\n\tglobal_load_dwordx4 %4, %9, off sc1\n\ts_waitcnt vmcnt(0)"
      : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4])
      : "v"(p), "v"(p + d), "v"(p + 2 * d), "v"(p + 3 * d), "v"(p + 4 * d)
      : "memory");
}
template <int KS, int PW>
D const u4* paddr(const u4* part, int tile, int row, int c4) {
  return part + ((long)tile * KS) * PW + ((row >> 4) * 8 + (c4 >> 2)) * 64 +
         (c4 & 3) * 16 + (row & 15);
}
// second line only for the lanes with `on`: the others read their first line
// again (L1 hit)
D void ld10(const u4* p, const u4* p2, long d, u4 (&v)[5], u4 (&y)[5]) {
  asm volatile(
      "global_load_dwordx4 %0, %10, off sc1\n\tglobal_load_dwordx4 %1, %11, "
      "off sc1\n\tglobal_load_dwordx4 %2, %12, off sc1\n\tglobal_load_dwordx4 "
      "%3, %13, off sc1\n\tglobal_load_dwordx4 %4, %14, off sc1\n\t"
      "global_load_dwordx4 %5, %15, off sc1\n\tglobal_load_dwordx4 %6, %16, "
      "off sc1\n\tglobal_load_dwordx4 %7, %17, off sc1\n\tglobal_load_dwordx4 "
      "%8, %18, off sc1\n\tglobal_load_dwordx4 %9, %19, off sc1\n\ts_waitcnt "
      "vmcnt(0)"
      : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4]),
        "=&v"(y[0]), "=&v"(y[1]), "=&v"(y[2]), "=&v"(y[3]), "=&v"(y[4])
      : "v"(p), "v"(p + d), "v"(p + 2 * d), "v"(p + 3 * d), "v"(p + 4 * d),
        "v"(p2), "v"(p2 + d), "v"(p2 + 2 * d), "v"(p2 + 3 * d), "v"(p2 + 4 * d)
      : "memory");
}
D f4 add5(u4 (&v)[5]) {
  f4 s = (f4)v[0];
#pragma unroll
  for (int k = 1; k < 5; k++) s += (f4)v[k];
  return s;
}
template <int KS, int PW>
D void core(const Core& A, const u4* part, CoreMem& M, int n, int hv, int tx,
            Pre& P) {
  int lane = tx & 63, w = uni(tx >> 6), s = lane & 7, l16 = lane & 15,
      qd = lane >> 4, v0 = w * 16 + (lane >> 3) * 2, n0 = n * T4;
  // ---- loads: 640 lines of 4 columns [tokens][q k v gate f_a][32]
  static_assert(KS == 5);
  bool on2 = tx < 128, onb = tx >= 128 && tx < 132;
  auto line = [&](int it) {
    int jj = it & 3, c4 = ((it >> 2) & 3) | (((it >> 4) & 7) << 2),
        sg = it >> 7;
    return paddr<KS, PW>(part, sg < 4 ? sg * 12 + hv : 48, n0 + jj, c4);
  };
  auto pk = [&](f4 v) {
    return make_uint2(bf(v.x) | bf(v.y) << 16, bf(v.z) | bf(v.w) << 16);
  };
  f4 cwl = {0, 0, 0, 0};
  if (tx < 384)
    cwl = ((const f4*)
               A.cw)[(((tx >> 7) * 4 + ((tx >> 5) & 3)) * LP + hv * 128) / 4 +
                     (tx & 31)];
  // (a select between the slots would become a select of addresses inside P and
  // put the whole state into scratch memory)
  f4 rcl = {0, 0, 0, 0};
  {
    int rs1 = P.slots[1], rs2 = P.slots[2], rs3 = P.slots[3];
    asm volatile("" : "+v"(rs1), "+v"(rs2), "+v"(rs3));
    if (tx < 288 && P.nrec)
      rcl = ((const f4*)(A.state +
                         (long)(tx < 96    ? rs1
                                : tx < 192 ? rs2
                                           : rs3) *
                             A.st_slot +
                         (long)hv * 65536))[tx % 96];
  }
  float aexp = expf(((const float*)A.a_log)[hv]);
  u4 bfr[4];
#pragma unroll
  for (int kb = 0; kb < 4; kb++)
    bfr[kb] = *(const u4*)(A.fbw + (((long)hv * 128 + 16 * w + l16) * 128 +
                                    32 * kb + 8 * qd) *
                                       2);
  float dt = ((const float*)A.dtb)[hv * 128 + 16 * w + l16];
  unsigned nwp = ((const unsigned*)A.nw)[lane];
  float nw0 = bff(nwp & 0xffff), nw1 = bff(nwp >> 16);
  const char* csr = A.cs + (long)P.cslot * A.cs_slot;
  int si_h = tx / 48, p_h = (tx % 48) / 16, c16h = tx & 15;
  u4 hl = {0, 0, 0, 0};
  if (tx < 144)
    hl = *(const u4*)(csr +
                      ((long)(P.seed + p_h) * A.cs_pos + si_h * LP + hv * 128) *
                          2 +
                      c16h * 16);
  u4 r1[5], r2[5];
  {
    const u4 *q1 = line(tx),
             *q2 = on2   ? line(512 + tx)
                   : onb ? paddr<KS, PW>(part, 49, n0 + (tx & 3), hv >> 2)
                         : q1;
    if (w <= 2)
      ld10(q1, q2, PW, r1, r2);
    else
      ld5(q1, PW, r1);
  }
  uint2 a0 = pk(add5(r1));
  uint2* px2 =
      (uint2*)M.px;  // px: [3 history rows, 4 tokens][q k v gate f_a][128] bf16
  auto pos = [&](int it) {
    int jj = it & 3, c4 = ((it >> 2) & 3) | (((it >> 4) & 7) << 2),
        sg = it >> 7;
    return ((jj + 3) * 5 + sg) * 32 + c4;
  };
  px2[pos(tx)] = a0;
  if (on2) px2[pos(512 + tx)] = pk(add5(r2));
  if (onb) {
    f4 b = add5(r2);
    int e = hv & 3;
    float v = e == 0 ? b.x : e == 1 ? b.y : e == 2 ? b.z : b.w;
    M.sc[2 * (tx & 3) + 1] = sig(rbf(v));
  }
  if (tx < 384) M.cw[tx] = cwl;
  if (tx < 288) M.rec[tx] = rcl;
  if (tx < 144) M.px[(p_h * 5 + si_h) * 16 + c16h] = hl;
  __syncthreads();
  // ---- new conv rows: 0, 1 from history rows 1, 2; 2 + j from token j
  char* csw = (char*)csr;
  if (tx < 96) {
    int sk = tx / 32, rk = (tx & 31) / 16;
    *(u4*)(csw + ((long)rk * A.cs_pos + sk * LP + hv * 128) * 2 + c16h * 16) =
        M.px[((1 + rk) * 5 + sk) * 16 + c16h];
  }
  if (tx < 192) {
    int sx = tx / 64, jx = (tx & 63) / 16;
    *(u4*)(csw + ((long)(2 + jx) * A.cs_pos + sx * LP + hv * 128) * 2 +
           c16h * 16) = M.px[((jx + 3) * 5 + sx) * 16 + c16h];
  }
  // ---- gate product, conv + SiLU, norms (wave w < 4 has token w)
  float* lds = (float*)M.sets;
  int ar = (l16 & 3) < 2 ? 2 * (l16 >> 2) + (l16 & 1) : 0;
  ar = ar < T4 ? ar : 0;
  f4 g4 = {0, 0, 0, 0};
#pragma unroll
  for (int kb = 0; kb < 4; kb++)
    g4 = mfma(M.px[((ar + 3) * 5 + 4) * 16 + 4 * kb + qd], bfr[kb], g4);
#pragma unroll
  for (int e = 0; e < 2; e++) {
    int tq = 2 * qd + e;
    float g = ex2(A.lbc * sig(aexp * (rbf(e ? g4.y : g4.x) + dt)));
    if (tq < T4) lds[(tq * 5 + 3) * 128 + 16 * w + l16] = g;
  }
  if (w < T4) {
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
  // ---- records of the accepted rows, then the tokens
  if (P.nrec)
    for (int j = 0; j < P.nrec; j++) {
      const f4* z = M.rec + j * 96;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        float er = ((const float*)z)[256 + v0 + i];
#pragma unroll
        for (int k = 0; k < 4; k++) {
          f4 dr = P.S[i][k] * z[32 + s + 8 * k], kr = z[s + 8 * k];
          P.S[i][k] = f4{fmaf(er, kr.x, dr.x), fmaf(er, kr.y, dr.y),
                         fmaf(er, kr.z, dr.z), fmaf(er, kr.w, dr.w)};
        }
      }
    }
#pragma unroll
  for (int t = 0; t < T4; t++) {
    const f4* z = M.sets + t * 160;
    float qkn = M.sc[2 * t], bt = M.sc[2 * t + 1];
    f4 dd[2][4], sk4[2], sq4[2], km[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      f4 am = z[96 + s + 8 * k], qm = z[s + 8 * k];
      km[k] = z[32 + s + 8 * k];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        dd[i][k] = P.S[i][k] * am;
        f4 d = dd[i][k];
        if (k == 0) {
          sk4[i] = d * km[0];
          sq4[i] = d * qm;
        } else {
          sk4[i] =
              f4{fmaf(d.x, km[k].x, sk4[i].x), fmaf(d.y, km[k].y, sk4[i].y),
                 fmaf(d.z, km[k].z, sk4[i].z), fmaf(d.w, km[k].w, sk4[i].w)};
          sq4[i] = f4{fmaf(d.x, qm.x, sq4[i].x), fmaf(d.y, qm.y, sq4[i].y),
                      fmaf(d.z, qm.z, sq4[i].z), fmaf(d.w, qm.w, sq4[i].w)};
        }
      }
    }
    float ss = 0.f;
    f4* dst = (f4*)(A.state + (long)P.slots[t] * A.st_slot + (long)hv * 65536);
#pragma unroll
    for (int i = 0; i < 2; i++) {
      float sk = sum8((sk4[i].x + sk4[i].y) + (sk4[i].z + sk4[i].w)),
            sq = sum8((sq4[i].x + sq4[i].y) + (sq4[i].z + sq4[i].w));
      float er = (lds[(t * 5 + 2) * 128 + v0 + i] - sk) * bt, o = sq + er * qkn;
      ss = ss + o * o;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        f4 d = dd[i][k];
        P.S[i][k] = f4{fmaf(er, km[k].x, d.x), fmaf(er, km[k].y, d.y),
                       fmaf(er, km[k].z, d.z), fmaf(er, km[k].w, d.w)};
        if ((t == 0 || P.full) && P.slots[t] > 0)
          __builtin_nontemporal_store(P.S[i][k],
                                      dst + (v0 + i) * 32 + s + 8 * k);
      }
      if (s == 0) {
        M.ob[t * 128 + v0 + i] = o;
        if (t && !P.full && P.slots[t] > 0) ((float*)dst)[256 + v0 + i] = er;
      }
    }
    if (t && w == 0 && P.slots[t] > 0) {
      if (!P.full) dst[lane] = lane < 32 ? z[32 + lane] : z[96 + lane - 32];
      if (lane == 0 && A.tag) A.tag[P.slots[t] * 12 + hv] = !P.full;
    }
    float tot = wsum(ss * 0.125f);
    if (lane == 0) M.pt[t * 8 + w] = tot;
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < T4; t++) {
    float ts = M.pt[t * 8];
#pragma unroll
    for (int k = 1; k < 8; k++) ts += M.pt[t * 8 + k];
    float r = __builtin_amdgcn_rsqf(ts * (1.0f / 128) + A.eps);
    int b = (t * 5 + 4) * 128 + v0;
    unsigned o0 = bf(M.ob[t * 128 + v0] * r * lds[b]),
             o1 = bf(M.ob[t * 128 + v0 + 1] * r * lds[b + 1]);
    if (s == 0)
      *(unsigned*)(A.out + (long)(n0 + t) * A.out_stride + hv * 128 + v0) =
          o0 | o1 << 16;
  }
  __syncthreads();
}

template <int MU, int NC, int WM, int WN, int RS, int KS>
__global__ __launch_bounds__(WM * WN * 64,
                             1) void ip(const char* __restrict__ X,
                                        const char* __restrict__ W, u4* part,
                                        int* ctr, int m, int NT, int xp,
                                        Core A) {
  constexpr int WV = WM * WN, WR = MU / WM, NU = NC / WN,
                XB = (MU * 2 + WV - 1) / WV, WB = (NC * 2 + WV - 1) / WV;
  constexpr int XL = XB * WV * 64, SL = XL + WB * WV * 64,
                OPS = XB +
                      WB;  // u4 words a stage: X, all; loads a wave and stage
  static_assert(MU % WM == 0 && NC % WN == 0 && RS * OPS <= 63 &&
                RS * SL * 16 <= 163840);
  __shared__ u4 L[RS * SL];
  int id = blockIdx.x, t, c, tx = threadIdx.x, lane = tx & 63,
      wv = uni(tx >> 6), i = lane & 15, q = lane >> 4, wm = wv / WN,
      wn = wv % WN;
  {
    int x = id & 7, j = id >> 3, g = j / KS, F = NT / 8;
    if (g < F) {
      t = g * 8 + x;
      c = j % KS;
    } else {
      int y = (j - F * KS) * 8 + x;
      t = F * 8 + y / KS;
      c = y % KS;
    }
  }  // the chunks of a tile on one XCD
  long gen = 0;
  if (tx == 0)
    gen = __hip_atomic_fetch_add((long*)(ctr + STARTW), 1L, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT) /
          (NT * KS);
  int k0 = 112 * c / KS, ns = 112 * (c + 1) / KS - k0, c0 = t * NC * 16;
  const char *xs = X + k0 * 128, *ws = W + k0 * 128;
  unsigned xo[XB], wo[WB], base = uni((unsigned)(uintptr_t)&L[0]);
  {  // a block = 8 rows x 64 K; the 16 B chunk k of a row lies at k ^ (row %
     // 8), so that an MFMA operand read hits all banks
    int l = lane >> 3, k = ((lane & 7) ^ l) * 16;
    for (int u = 0; u < XB; u++)
      xo[u] = min((u * WV + wv) * 8 + l, m - 1) * xp * 2 + k;
    for (int u = 0; u < WB; u++)
      wo[u] = min(c0 + (u * WV + wv) * 8 + l, NN - 1) * KK * 2 + k;
  }
  f4 C[WR][NU];
  for (int r = 0; r < WR; r++)
    for (int u = 0; u < NU; u++) C[r][u] = {0, 0, 0, 0};
#define ISSUE(slot, s)                                          \
  {                                                             \
    for (int u = 0; u < XB; u++)                                \
      dma(xs + (s) * 128, xo[u],                                \
          base + ((slot) * SL + (u * WV + wv) * 64) * 16);      \
    for (int u = 0; u < WB; u++)                                \
      dma(ws + (s) * 128, wo[u],                                \
          base + ((slot) * SL + XL + (u * WV + wv) * 64) * 16); \
  }
#pragma unroll
  for (int s = 0; s < RS - 1; s++) ISSUE(s, s)
  for (int j0 = 0; j0 < ns; j0 += RS) {
#pragma unroll
    for (int z = 0; z < RS; z++) {
      int j = j0 + z;
      if (j >= ns) break;
      if (j + RS - 1 <= ns)
        vm<(RS - 2) * OPS>();
      else
        vm<0>();
      __syncthreads();
      if (j + RS - 1 < ns) ISSUE((z + RS - 1) % RS, j + RS - 1)
      u4 a[2][WR], b[2][NU];
#pragma unroll
      for (int h = 0; h < 2; h++)
        for (int u = 0; u < NU; u++)
          b[h][u] = L[z * SL + XL + ((wn * NU + u) * 16 + i) * 8 +
                      ((h * 4 + q) ^ (i & 7))];
#pragma unroll
      for (int h = 0; h < 2; h++)
        for (int r = 0; r < WR; r++)
          a[h][r] = L[z * SL + ((wm * WR + r) * 16 + i) * 8 +
                      ((h * 4 + q) ^ (i & 7))];
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int r = 0; r < WR; r++)
#pragma unroll
          for (int u = 0; u < NU; u++)
            C[r][u] = mfma(b[h][u], a[h][r], C[r][u]);
    }
  }
  constexpr int E = MU * NC, PW = E * 64,
                BT = (E + WV * KS - 1) /
                     (WV * KS);  // 1 KB entries (16 rows x 16 columns) a tile,
                                 // words a partial, entries a wave adds
  u4* pt = part + (size_t)t * KS * PW;
  // an MFMA result must not reach a store in inline asm before it is written:
  // the compiler does not see that hazard
#pragma unroll
  for (int r = 0; r < WR; r++)
    for (int u = 0; u < NU; u++) asm volatile("s_nop 15" : "+v"(C[r][u]));
  asm volatile("s_nop 15\n\ts_nop 15");
#pragma unroll
  for (int r = 0; r < WR; r++)
    for (int u = 0; u < NU; u++)
      st(pt + c * PW + ((wm * WR + r) * NC + wn * NU + u) * 64 + lane,
         (u4)C[r][u]);
  long sv = 0;
  if (tx == 0) {
    __hip_atomic_fetch_max((long*)(ctr + TICKW), gen << 20, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
    sv = __hip_atomic_load((long*)(ctr + STARTW), __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
  vm<0>();
  __syncthreads();
  {
    int T = NT * KS, w = wv, N = A.nseq * 12, S = N < T ? N : N / T * T,
        S0 = N < T ? N : T, TT = S0 + (N - S);
    Pre P;
    CoreMem& M = *(CoreMem*)L;
    long* tk = (long*)(ctr + TICKW);
    // ticket -> first unit: tickets below S0 are chains of whole rounds (unit,
    // unit + T, ..), then the units left over; TT and above: none
    auto unit = [&](int v) { return v < S0 ? v : v < TT ? S + v - S0 : -1; };
    if (tx == 0) {
      __hip_atomic_fetch_add(ctr + t * 1088 + KS * 32, 1, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
      unsigned long t0 = __builtin_amdgcn_s_memrealtime();
      bool all = true;
      while (sv < (gen + 1) * T) {
        if (__builtin_amdgcn_s_memrealtime() - t0 > LIM) {
          all = false;
          break;
        }
        __builtin_amdgcn_s_sleep(4);
        sv = __hip_atomic_load((long*)(ctr + STARTW), __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
      }
      int v = TT;
      if (all) {
        v = (int)(__hip_atomic_fetch_add(tk, 1L, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT) -
                  (gen << 20));
      }
      L[0] = u4{(unsigned)(int)((gen + 1) * KS), (unsigned)unit(v), 0, 0};
    }
    __syncthreads();
    int goal = (int)L[0].x, un = (int)L[0].y;
    __syncthreads();
    if (un < 0) return;
    bool first = true;
    core_pre(A, un / 12, un % 12, w, lane, P);
    while (true) {
      int hv = un % 12;
      // tiles 48 and 49 (gate, b) serve every unit: seen once
      if (tx < (first ? 6 : 4))
        while (__hip_atomic_load(
                   ctr + (tx < 4 ? tx * 12 + hv : 44 + tx) * 1088 + KS * 32,
                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) -
                   goal <
               0)
          __builtin_amdgcn_s_sleep(8);
      __syncthreads();
      first = false;
      Pre Q;
      int nx = un + T;
      if (nx < S) core_pre(A, nx / 12, nx % 12, w, lane, Q);
      core<KS, PW>(A, part, M, un / 12, hv, tx, P);
      if (nx < S) {
        P = Q;
        un = nx;
        continue;
      }
      if (tx == 0)
        L[0].x = (unsigned)unit(
            (int)(__hip_atomic_fetch_add(tk, 1L, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_AGENT) -
                  (gen << 20)));
      __syncthreads();
      un = (int)L[0].x;
      __syncthreads();
      if (un < 0) break;
      core_pre(A, un / 12, un % 12, w, lane, P);
    }
  }
}
// Before another kernel reads or writes these requests' states: a record of an
// accepted row becomes the full state in its own slot; the tags of the four
// slots go. One launch for all layers of a KV cache group. A workgroup = one
// request x one head, 4 waves of 32 rows, over the layers.
struct Fill {
  const char* state;
  int* tag;
};
__global__ __launch_bounds__(256, 1) void fill(const Fill* __restrict__ F,
                                               int nl, const char* idx,
                                               int idx_stride, const char* acc,
                                               long st_slot) {
  int n = blockIdx.x, hv = blockIdx.y, tx = threadIdx.x, lane = tx & 63,
      w = tx >> 6;
  const int* ix = (const int*)idx + n * idx_stride;
  int na = ((const int*)acc)[n], seed = na > 1 ? (na < 5 ? na - 1 : 3) : 0;
  for (int l = blockIdx.z; l < nl; l += gridDim.z) {
    int* tag = F[l].tag;
    int sl = ix[seed];
    bool on = seed && sl > 0 && tag[sl * 12 + hv];
    __syncthreads();
    if (on) {
      const float *b = (const float*)(F[l].state + ix[0] * st_slot +
                                      (long)hv * 65536),
                  *rc[3];
      for (int j = 0; j < 3; j++)
        rc[j] =
            (const float*)(F[l].state + ix[j + 1] * st_slot + (long)hv * 65536);
      int c = lane * 2;
      float k0[3][2], a0[3][2];
      for (int j = 0; j < seed; j++)
        for (int e = 0; e < 2; e++) {
          k0[j][e] = rc[j][c + e];
          a0[j][e] = rc[j][128 + c + e];
        }
      __shared__ float er[3][128];
      for (int j = 0; j < seed; j++)
        if (tx < 128) er[j][tx] = rc[j][256 + tx];
      asm volatile("" ::: "memory");
      __syncthreads();  // the record is read before its slot is written
      float* o = (float*)(F[l].state + sl * st_slot + (long)hv * 65536);
      for (int r = w * 32; r < w * 32 + 32; r++)
        for (int e = 0; e < 2; e++) {
          float x = b[r * 128 + c + e];
          for (int j = 0; j < seed; j++)
            x = fmaf(er[j][r], k0[j][e], x * a0[j][e]);
          o[r * 128 + c + e] = x;
        }
    }
    __syncthreads();
    if (tx < 4 && ix[tx] > 0) tag[ix[tx] * 12 + hv] = 0;
    __syncthreads();
  }
}
extern "C" int kda_fill(const void* f, int nl, const void* idx, int idx_stride,
                        const void* acc, int n, long st_slot, hipStream_t st) {
  fill<<<dim3(n, 12, nl < 8 ? nl : 8), 256, 0, st>>>(
      (const Fill*)f, nl, (const char*)idx, idx_stride, (const char*)acc,
      st_slot);
  return (int)hipGetLastError();
}
extern "C" int kda_in_core(const void* x, int xp, const void* w, void* part,
                           int* ctr, const Core* a, hipStream_t st) {
  int m = a->nseq * 4;
#define G(MU)                                                           \
  {                                                                     \
    constexpr int NT = (NN + 127) / 128;                                \
    ip<MU, 8, 2, 4, 3, 5><<<NT * 5, 512, 0, st>>>(                      \
        (const char*)x, (const char*)w, (u4*)part, ctr, m, NT, xp, *a); \
  }
  if (m <= 0 || m > 192) return -1;
  if (m <= 128)
    G(8) else if (m <= 160) G(10) else G(12) return (int)hipGetLastError();
}
