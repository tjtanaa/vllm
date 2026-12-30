// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// o_proj and the all-reduce + AttnRes + norm behind it in ONE launch: the product's groups store their columns straight into the owner rank's phase-1 mailbox;
// the row groups sum and mix the bank meanwhile. No deadlock: product groups wait only for the other ranks' products, which
// wait for nobody until they have stored. The at most 32 row groups (two rows each above 32 rows) and the 224 product groups fit the 256 compute units, one each.
// Returns of oproj_exchange: a HIP error, -1: rows, -2: bank depth
#include <hip/hip_runtime.h>
typedef __attribute__((ext_vector_type(4))) unsigned u4;
typedef __attribute__((ext_vector_type(4))) float f4;
typedef __attribute__((ext_vector_type(8))) __bf16 b8;
#define D static __device__ __forceinline__
template <int N> D void vm() { asm volatile("s_waitcnt vmcnt(%0)" ::"n"(N) : "memory"); }
D unsigned uni(unsigned v) { return __builtin_amdgcn_readfirstlane(v); }
D f4 mfma(u4 a, u4 b, f4 c) { return __builtin_amdgcn_mfma_f32_16x16x32_bf16((b8)a, (b8)b, c, 0, 0, 0); }
D void st(void* p, u4 v) { asm volatile("global_store_dwordx4 %0, %1, off sc1\n\ts_nop 1" ::"v"(p), "v"(v) : "memory"); }
D u4 ld(const void* s, unsigned v) { u4 r; asm volatile("global_load_dwordx4 %0, %1, %2 sc1" : "=v"(r) : "v"(v), "s"(s) : "memory"); return r; }
D unsigned bf(float x) { unsigned b; __builtin_memcpy(&b, &x, 4); return (b + 0x7fff + ((b >> 16) & 1)) >> 16; }
D unsigned long long now() { return __builtin_amdgcn_s_memrealtime(); }
#define AG __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT
namespace ax {
constexpr unsigned EM = 0xffffffffu; constexpr int H = 7168;
D f4 ev(u4 v) { return (f4)(v << 16); }
D f4 od(u4 v) { return (f4)(v & 0xffff0000u); }
D unsigned bf(float x) { unsigned b; __builtin_memcpy(&b, &x, 4); return (b + 0x7fff + ((b >> 16) & 1)) >> 16; }
D u4 pk(f4 e, f4 o) { return u4{bf(e.x) | bf(o.x) << 16, bf(e.y) | bf(o.y) << 16, bf(e.z) | bf(o.z) << 16, bf(e.w) | bf(o.w) << 16}; }
D u4 lds_(const void* p) { u4 r; asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1" : "=v"(r) : "v"(p) : "memory"); return r; }   // system scope: a peer writes here
D u4 ldc(const void* p) { u4 r; asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(r) : "v"(p) : "memory"); return r; }
D void sts(void* p, u4 v) { asm volatile("s_nop 1\n\tglobal_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1" ::"v"(p), "v"(v) : "memory"); }
D void sta(void* p, u4 v) { asm volatile("s_nop 1\n\tglobal_store_dwordx4 %0, %1, off sc1\n\ts_nop 1" ::"v"(p), "v"(v) : "memory"); }
D void keep(u4& v) { asm volatile("" : "+v"(v)); }   // the value exists only from here on (the compiler does not know that an asm load has not landed yet)
D void vm0() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
template <int C> D float shr(float a) { unsigned x, r; __builtin_memcpy(&x, &a, 4); r = __builtin_amdgcn_update_dpp(0u, x, C, 0xf, 0xf, true); float f; __builtin_memcpy(&f, &r, 4); return f; }
D float rl(float a, int l) { unsigned x; __builtin_memcpy(&x, &a, 4); x = __builtin_amdgcn_readlane(x, l); float f; __builtin_memcpy(&f, &x, 4); return f; }
D bool any(bool b) { return __builtin_amdgcn_ballot_w64(b) != 0; }
// The stock exchange (amd-kernels norm/allreduce_attnres_rmsnorm_h7168_ranks8, same mailboxes, call counter, parity, sums, bits), one group of 512 threads a row:
// waves 0-6 send phase 1, bank sums and mix, receive phase 2, prefix, norm; wave 7 receives phase 1, reduces its rank's 896 columns, sends phase 2 (own slice too).
#ifndef MAXR
#error "MAXR = MAX_ROWS of the stock kernel: the mailboxes are shared with it"
#endif
#ifndef CAP
#define CAP 0ull   // wait for ever, as the stock exchange does; a test sets a limit in 10 ns, then flag[2] says that the values are wrong
#endif
D unsigned pk2(float a, float b) { unsigned r; asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b)); return r; }
D u4 pkh(f4 e, f4 o) { return u4{pk2(e.x, o.x), pk2(e.y, o.y), pk2(e.z, o.z), pk2(e.w, o.w)}; }
D u4 snd(u4 v) { return u4{v.x == EM ? EM - 1 : v.x, v.y == EM ? EM - 1 : v.y, v.z == EM ? EM - 1 : v.z, v.w == EM ? EM - 1 : v.w}; }
D bool emp(u4 v) { return max(max(v.x, v.y), max(v.z, v.w)) == EM; }
D float hs(f4 v) { return (v.x + v.y) + (v.z + v.w); }
D f4 fm(f4 a, f4 b, f4 c) { return f4{__builtin_fmaf(a.x, b.x, c.x), __builtin_fmaf(a.y, b.y, c.y), __builtin_fmaf(a.z, b.z, c.z), __builtin_fmaf(a.w, b.w, c.w)}; }
D float ws(float t) { t += shr<0x118>(t); t += shr<0x114>(t); t += shr<0x112>(t); t += shr<0x111>(t); return (rl(t, 63) + rl(t, 47)) + (rl(t, 31) + rl(t, 15)); }  // lane 63 of the stock wave sum
D float s7(const float* p) { return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + p[6]); }
struct AxA { char *self; char *const *bufs; int* cnt; const char* pre; char* pout; char* bank; const char *nw, *qk, *ow; float eps, oeps; int me, real, spre, sbm, sbr, widx; };
#define RD(z) for (int p = 0; p < 2; p++)
// RW rows a group of 512 threads. Waves 0-6: bank sums and mix, then phase 2 in, prefix, norm; wave 7 counts the call. Same sums and mailboxes as the stock exchange
template <int NB, int RW>
D void rows(const AxA& a, int row0, int n, int tx, char* out, float* S0, int* cn, int* flag) {
  const int lane = tx & 63, wv = tx >> 6, sl = tx / 112, idx = tx % 112, c[2] = {tx * 16, (tx + 448) * 16}; const u4 E4 = {EM, EM, EM, EM}; const f4 z = {0, 0, 0, 0};
  int e[RW]; char* mine = a.bufs[a.me];
#pragma unroll
  for (int r = 0; r < RW; r++) e[r] = *(volatile int*)(a.cnt + min(row0 + r, n - 1));
  if (tx < RW) cn[tx] = 0;
  __syncthreads();
  if (wv == 7) {
    __syncthreads();   // everybody has read the call numbers: they passed two barriers
    if (lane < RW && row0 + lane < n)
#pragma unroll
      for (int r = 0; r < RW; r++) if (lane == r) __hip_atomic_store(a.cnt + row0 + r, e[r] + 1, AG);
    return;
  }
  u4 wn[2], wq[2], wo[2], pv[RW][2], vb[NB ? NB : 1][2]; f4 w1[2][2], m[RW][2][2]; float mb[RW], den[RW], sbb[RW];
#pragma unroll
  RD(0) { wn[p] = ldc(a.nw + c[p]); wq[p] = ldc(a.qk + c[p]); wo[p] = ldc(a.ow + c[p]); }
#pragma unroll
  for (int r = 0; r < RW; r++) {
    const int row = min(row0 + r, n - 1); const char* bk = a.bank + (size_t)row * a.sbm * 2; float *S = S0 + r * 160, eb[8];
#pragma unroll
    RD(0) pv[r][p] = ldc(a.pre ? a.pre + (size_t)row * a.spre * 2 + c[p] : a.ow);
#pragma unroll
    for (int b = 0; b < NB; b++)
#pragma unroll
      RD(0) vb[b][p] = ldc(bk + (size_t)b * a.sbr * 2 + c[p]);
    vm<0>();
    if (r == 0)
#pragma unroll
      RD(0) { keep(wn[p]); keep(wq[p]); keep(wo[p]); w1[p][0] = ev(wn[p]) * ev(wq[p]); w1[p][1] = od(wn[p]) * od(wq[p]); }
#pragma unroll
    RD(0) { keep(pv[r][p]); m[r][p][0] = m[r][p][1] = z; }
#pragma unroll
    for (int b = 0; b < NB; b++)
#pragma unroll
      RD(0) keep(vb[b][p]);
    mb[r] = -3.0e38f; den[r] = 0.f;
    if constexpr (NB > 0) {
#pragma unroll
      for (int b = 0; b < NB; b++) { f4 s = z, d = z;
#pragma unroll
        RD(0) { f4 v0 = ev(vb[b][p]), v1 = od(vb[b][p]); s = fm(v1, v1, fm(v0, v0, s)); d = fm(v1, w1[p][1], fm(v0, w1[p][0], d)); }
        float s_ = ws(hs(s)), d_ = ws(hs(d)); if (lane == 63) S[b * 8 + wv] = s_, S[(8 + b) * 8 + wv] = d_; }
      if (lane == 0) __hip_atomic_fetch_add(cn + r, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
      while (__hip_atomic_fetch_add(cn + r, 0, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) < 7) ;
      float lb[NB], mx, dn;
#pragma unroll
      for (int b = 0; b < NB; b++) { lb[b] = s7(S + (8 + b) * 8) * __builtin_amdgcn_rsqf(s7(S + b * 8) * (1.0f / H) + a.eps); mx = b ? (lb[b] > mx ? lb[b] : mx) : lb[b]; }
#pragma unroll
      for (int b = 0; b < NB; b++) { eb[b] = __builtin_amdgcn_exp2f((lb[b] - mx) * 1.4426950408889634f); dn = b ? dn + eb[b] : eb[b]; }
#pragma unroll
      for (int b = 0; b < NB; b++)
#pragma unroll
        RD(0) { m[r][p][0] += ev(vb[b][p]) * eb[b]; m[r][p][1] += od(vb[b][p]) * eb[b]; }
      mb[r] = mx; den[r] = dn;
    }
    f4 sb = z;
#pragma unroll
    RD(0) sb = fm(m[r][p][1], m[r][p][1], fm(m[r][p][0], m[r][p][0], sb));
    sbb[r] = ws(hs(sb));
  }
  u4 dl[RW][2]; f4 u[RW][2][2]; char* ad[RW];
#pragma unroll
  for (int r = 0; r < RW; r++) ad[r] = mine + (((size_t)((2 + (e[r] & 1)) * MAXR + min(row0 + r, n - 1)) * 8 + sl) * 1792 + idx * 16);
  unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
  for (;;) {
#pragma unroll
    for (int r = 0; r < RW; r++)
#pragma unroll
      RD(0) dl[r][p] = lds_(ad[r] + p * 4 * 1792);
    vm0(); bool w = false;
#pragma unroll
    for (int r = 0; r < RW; r++) { keep(dl[r][0]); keep(dl[r][1]); w |= row0 + r < n && (emp(dl[r][0]) | emp(dl[r][1])); }
    if (!any(w)) break;
    if (CAP && __builtin_amdgcn_s_memrealtime() - t0 > CAP) { __hip_atomic_store(flag + 2, 3, AG); break; }
  }
#pragma unroll
  for (int r = 0; r < RW; r++) {
    f4 ss = z, du = z, bu = z; char* po = a.pout + (size_t)(row0 + r) * a.spre * 2; float* S = S0 + r * 160;
#pragma unroll
    RD(0) { f4 lo = ev(dl[r][p]), hi = od(dl[r][p]); if (a.pre) lo += ev(pv[r][p]), hi += od(pv[r][p]);
      u4 q = pkh(lo, hi); u[r][p][0] = ev(q); u[r][p][1] = od(q); dl[r][p] = q;
      ss = fm(u[r][p][1], u[r][p][1], fm(u[r][p][0], u[r][p][0], ss)); du = fm(u[r][p][1], w1[p][1], fm(u[r][p][0], w1[p][0], du)); bu = fm(u[r][p][1], m[r][p][1], fm(u[r][p][0], m[r][p][0], bu)); }
    if (row0 + r < n)
#pragma unroll
      RD(0) { sta(po + c[p], dl[r][p]); if (a.widx >= 0) sta(a.bank + (size_t)(row0 + r) * a.sbm * 2 + (size_t)a.widx * a.sbr * 2 + c[p], dl[r][p]); sts(ad[r] + p * 4 * 1792, E4); }
    float q[4] = {ws(hs(ss)), ws(hs(du)), ws(hs(bu)), sbb[r]}; if (lane == 63)
#pragma unroll
      for (int i = 0; i < 4; i++) S[(16 + i) * 8 + wv] = q[i];
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < RW; r++) if (row0 + r < n) {
    float* S = S0 + r * 160; float ssu = s7(S + 128), dotu = s7(S + 136), bub = s7(S + 144), sb_ = s7(S + 152);
    float lp = dotu * __builtin_amdgcn_rsqf(ssu * (1.0f / H) + a.eps), mm = mb[r] > lp ? mb[r] : lp, al = __builtin_amdgcn_exp2f((mb[r] - mm) * 1.4426950408889634f), sp = __builtin_amdgcn_exp2f((lp - mm) * 1.4426950408889634f);
    float inv = 1.0f / (al * den[r] + sp), ca = al * inv, cs = sp * inv, ssm = ca * ca * sb_ + 2.0f * ca * cs * bub + cs * cs * ssu, rs = __builtin_amdgcn_rsqf(ssm * (1.0f / H) + a.oeps); ca *= rs; cs *= rs;
#pragma unroll
    RD(0) sta(out + (size_t)(row0 + r) * H * 2 + c[p], pkh((m[r][p][0] * ca + u[r][p][0] * cs) * ev(wo[p]), (m[r][p][1] * ca + u[r][p][1] * cs) * od(wo[p])));
  }
}
}
using ax::AxA;
constexpr int OG = 224, OK_ = 1536, KS = 3;  // product groups of 32 columns; a wave has 192 K = 3 lines of 128 B
D u4 dpp(u4 keep, u4 from, bool up) { u4 r;
#pragma unroll
  for (int e = 0; e < 4; e++) r[e] = up ? __builtin_amdgcn_update_dpp(keep[e], from[e], 0x118, 0xF, 0xF, false) : __builtin_amdgcn_update_dpp(keep[e], from[e], 0x108, 0xF, 0xF, false);
  return r; }
template <int MR_> D void prod(const AxA& A, const char* Y, long yp, const char* W, unsigned short* O, int t, int tx, int m, f4* P, int* ep) {
  const int lane = tx & 63, w = uni(tx >> 6), i = lane & 15, q = lane >> 4; u4 b[KS][2][2]; const int own = t / 28;
  if (tx < MR_ * 16) { int e = *(volatile int*)(A.cnt + min(tx, m - 1)); ep[tx] = e & 1; }
  const int d8 = (lane >> 2) & 7; char* bd = A.bufs[d8]; char* mine = A.bufs[A.me];   // for the reduce: this lane's source and owner
  char* dst = own == A.me ? A.self : A.bufs[own];
#pragma unroll
  for (int s = 0; s < KS; s++)
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int u = 0; u < 2; u++) b[s][h][u] = __builtin_nontemporal_load((const u4*)(W + ((long)(t * 32 + u * 16 + (i & 7) + h * 8) * OK_ + w * 192 + s * 64) * 2 + (i >> 3) * 64 + q * 16));
  u4 a[KS * 2][MR_];
#pragma unroll
  for (int h = 0; h < KS * 2; h++)
#pragma unroll
    for (int r = 0; r < MR_; r++) a[h][r] = *(const u4*)(Y + (min(r * 16 + i, m - 1) * yp + w * 192 + h * 32 + q * 8) * 2);
#pragma unroll
  for (int r = 0; r < MR_; r++)
#pragma unroll
    for (int u = 0; u < 2; u++) { f4 c = {0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < KS; s++) { c = mfma(dpp(b[s][0][u], b[s][1][u], true), a[2 * s][r], c); c = mfma(dpp(b[s][1][u], b[s][0][u], false), a[2 * s + 1][r], c); }
      P[(w * MR_ + r) * 128 + u * 64 + lane] = c; }
  __syncthreads();
  if (tx < MR_ * 64) {   // a lane = 8 columns, a wave = 16 rows of 64 B
    int r = tx >> 6, row = r * 16 + (lane >> 2), cb = lane & 3, x0 = r * 128 + (cb >> 1) * 64 + (lane >> 2) + (cb & 1) * 32; f4 s0 = P[x0], s1 = P[x0 + 16];
#pragma unroll
    for (int v = 1; v < 8; v++) { s0 += P[v * MR_ * 128 + x0]; s1 += P[v * MR_ * 128 + x0 + 16]; }
    if (row < m) {
      u4 v = {bf(s0.x) | bf(s0.y) << 16, bf(s0.z) | bf(s0.w) << 16, bf(s1.x) | bf(s1.y) << 16, bf(s1.z) | bf(s1.w) << 16};
      if (O) *(u4*)(O + (long)row * 7168 + t * 32 + cb * 8) = v;
      size_t off = own == A.me ? (size_t)row * 1792 : ((size_t)(ep[row] * MAXR + row) * 8 + (own >= A.real ? own : A.me)) * 1792;
      ax::sts(dst + off + (t % 28) * 64 + cb * 16, ax::snd(v)); } }
  // reduce of this rank's 896 columns: line n = row * 28 + (one of 28 lines of 64 B); wave w of group t has line t + 224 w; lane = 16 B x source, and later x owner
  const int n = t + 224 * w, row = n / 28;
  if (row < m) {
    const int cb = lane & 3, lc = (n % 28) * 64 + cb * 16; const unsigned par = ep[row]; const u4 E4 = {ax::EM, ax::EM, ax::EM, ax::EM};
    auto slot = [&](int ph, int src) { return ((size_t)((ph * 2 + par) * MAXR + row) * 8 + src) * 1792; };
    char* in = (d8 == A.me ? A.self + (size_t)row * 1792 : mine + slot(0, d8)) + lc; u4 *T = (u4*)(ep + 64) + w * 32, g; const bool on = lane < 32;
    unsigned long long t1 = now();
    for (;;) { if (on) g = ax::lds_(in); ax::vm0(); ax::keep(g); if (!ax::any(on && ax::emp(g))) break; if (CAP && now() - t1 > CAP) break; }
    if (on) T[lane] = g;
    asm volatile("" ::: "memory"); f4 lo, hi;
#pragma unroll
    for (int r = 0; r < 8; r++) { u4 v = T[r * 4 + cb]; if (r) lo += ax::ev(v), hi += ax::od(v); else lo = ax::ev(v), hi = ax::od(v); }
    if (on) { ax::sts(bd + slot(1, d8 >= A.real ? d8 : A.me) + lc, ax::snd(ax::pkh(lo, hi))); ax::sts(in, E4); }
  }
}
template <int MR_, int NB> __global__ __launch_bounds__(512, 1) void oex(AxA A, const char* Y, long yp, const char* W, unsigned short* O, char* X, int* flag, int m) {
  __shared__ f4 L[MR_ * 1024 + 16 + MR_ * 64]; constexpr int RW = MR_ > 2 ? 2 : 1; const int G0 = (m + 8 * RW - 1) / (8 * RW) * 8, id = (int)blockIdx.x - G0, tx = threadIdx.x;
  if (id < 0) { int row = blockIdx.x * RW; if (row < m) ax::rows<NB, RW>(A, row, m, tx, X, (float*)L, (int*)&L[96], flag); return; }
  prod<MR_>(A, Y, yp, W, O, id, tx, m, L, (int*)&L[MR_ * 1024]);
}
struct OexArgs { AxA ar; const void *y, *w; void *o, *X; int* flag; long yp; int m, nb; };
template <int NB> static void go(const OexArgs& a, hipStream_t s) {
  const int rw = a.m > 32 ? 2 : 1, n = OG + (a.m + 8 * rw - 1) / (8 * rw) * 8;
#define G(R) oex<R, NB><<<n, 512, 0, s>>>(a.ar, (const char*)a.y, a.yp, (const char*)a.w, (unsigned short*)a.o, (char*)a.X, a.flag, a.m)
  if (a.m <= 16) G(1); else if (a.m <= 32) G(2); else if (a.m <= 48) G(3); else G(4);
}
extern "C" int oproj_exchange(const OexArgs* a, hipStream_t s) {
  if (a->m <= 0 || a->m > 56) return -1;  // at 64 rows slower than two launches
  hipGetLastError();
  switch (a->nb) {
#define C(n) case n: go<n>(*a, s); break;
#ifdef SMALL
    C(3)
#else
    C(0) C(1) C(2) C(3) C(4) C(5) C(6) C(7) C(8)
#endif
    default: return -2; }
  return (int)hipGetLastError();
}
