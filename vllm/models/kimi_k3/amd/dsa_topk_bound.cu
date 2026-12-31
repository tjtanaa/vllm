// topk_bound.cu: exact top 2048 of every row (decode, DCP rank-local index
// scores). One group of 1024 threads a row, one pass over the row. A sample of
// 4096 keys gives a bound T0 (about rank 2048 + 4 sigma). Keys >= T0 are packed
// into LDS in the order of their places, the 2048 are chosen there: linear
// bins, then exact inside the bin of the cut, equal keys: lowest places first.
// Every key left out is < T0, and at least 2048 are not, so the result is
// exact. Fewer than 2048 or more than CAP survivors (bad sample): exact rounds
// over the whole row. Nothing is kept between launches.
//
// topk_bound_512: the bound aims at the rank's 512th key. Of 8 ranks, each
// holds about 256 of the global 2048. At most 2048 keys over the bound: they
// are the list, and bnd[row] tells the rank merge how far it reaches. More: the
// exact 2048 as above, and bnd[row] is 0.
#include <hip/hip_runtime.h>
typedef __attribute__((ext_vector_type(4))) unsigned u4;
#define D static __device__ __forceinline__
#define UN _Pragma("unroll")
#ifndef STOP
  #define STOP \
    0  // cut-downs for timing: 1 after the bound, 2 after the pass over the
       // row, 3 after the choice
#endif
#ifndef JP
  #define JP 4  // packs of 4 keys a thread in a chunk
#endif
#ifndef DEP
  #define DEP 2  // chunks in flight
#endif
constexpr int TH = 1024, WV = TH / 64, J = JP, U = TH * J * 4, K = 2048, E = 5,
              CAP = TH * E, FEW = 64, NB = 4096, BT = NB / TH;
struct Args {
  const float* s;
  const int* ends;
  int* oi;
  float* ov;
  long wd, os;
  int m;
  unsigned* slow;
  unsigned* bnd;  // [m], topk_bound_512 only
};
struct L {
  unsigned H[NB];
  int pos[CAP];
  unsigned w[WV], w2[WV];
  unsigned r[4];
};
D unsigned okey(float f) {
  unsigned b = __builtin_bit_cast(unsigned, f);
  return f != f ? 0u : b >> 31 ? ~b : b | 0x80000000u;
}
D unsigned unkey(unsigned k) { return k >> 31 ? k & 0x7fffffffu : ~k; }
D float kf(unsigned k) { return __builtin_bit_cast(float, unkey(k)); }
D unsigned rl(unsigned v, int l) { return __builtin_amdgcn_readlane(v, l); }
template <int C, int M>
D unsigned dp(unsigned a) {
  return __builtin_amdgcn_update_dpp(0u, a, C, M, 0xf, true);
}
D unsigned scan(unsigned x) {
  x += dp<0x111, 0xf>(x);
  x += dp<0x112, 0xf>(x);
  x += dp<0x114, 0xf>(x);
  x += dp<0x118, 0xf>(x);
  x += __builtin_amdgcn_update_dpp(0u, x, 0x142, 0xa, 0xf, false);
  x += __builtin_amdgcn_update_dpp(0u, x, 0x143, 0xc, 0xf, false);
  return x;
}
D unsigned wmax(unsigned x) {
  x = max(x, dp<0x111, 0xf>(x));
  x = max(x, dp<0x112, 0xf>(x));
  x = max(x, dp<0x114, 0xf>(x));
  x = max(x, dp<0x118, 0xf>(x));
  return max(max(rl(x, 15), rl(x, 31)), max(rl(x, 47), rl(x, 63)));
}
// one word a wave in LDS; every wave reads the 16 words by its first 16 lanes
// and adds up in registers
D unsigned gscan(L& S, unsigned c, unsigned& tot) {
  const int t = threadIdx.x, wv = t >> 6, l = t & 63;
  const unsigned a = scan(c), al = rl(a, 63);
  if (l == 0) S.w[wv] = al;
  __syncthreads();
  const unsigned v = l < WV ? S.w[l & (WV - 1)] : 0u, b = scan(v);
  tot = rl(b, 63);
  const unsigned r = a - c + (wv ? rl(b, wv - 1) : 0u);
  __syncthreads();
  return r;
}
D void gmax2(L& S, unsigned& x, unsigned& y) {
  const int t = threadIdx.x, l = t & 63;
  const unsigned a = wmax(x), b = wmax(y);
  if (l == 0) {
    S.w[t >> 6] = a;
    S.w2[t >> 6] = b;
  }
  __syncthreads();
  const unsigned v = l < WV ? S.w[l & (WV - 1)] : 0u,
                 u = l < WV ? S.w2[l & (WV - 1)] : 0u;
  x = wmax(v);
  y = wmax(u);
  __syncthreads();
}
D void zero(L& S) {
  const u4 z = {0, 0, 0, 0};
  ((u4*)S.H)[threadIdx.x] = z;
  __syncthreads();
}
// bin 0 = the largest keys: first bin where the running count reaches `need`,
// the count before it, the count in it
D bool find(L& S, unsigned need, unsigned& bin, unsigned& before,
            unsigned& in) {
  const int t = threadIdx.x;
  __syncthreads();
  const u4 v = ((const u4*)S.H)[t];
  const unsigned s = v.x + v.y + v.z + v.w;
  unsigned tot, a = gscan(S, s, tot);
  if (a < need && a + s >= need) {
    unsigned b = 0;
    if (a + v.x < need) {
      a += v.x;
      b = 1;
      if (a + v.y < need) {
        a += v.y;
        b = 2;
        if (a + v.z < need) {
          a += v.z;
          b = 3;
        }
      }
    }
    S.r[0] = t * BT + b;
    S.r[1] = a;
    S.r[2] = b == 0 ? v.x : b == 1 ? v.y : b == 2 ? v.z : v.w;
  }
  __syncthreads();
  bin = S.r[0];
  before = S.r[1];
  in = S.r[2];
  __syncthreads();
  return tot >= need;
}
#define EACH UN for (int e = 0; e < E; e++)
// of the entries in state 1 the `need` with the largest v become 2, the others
// 0. true: done; false: equal v left in state 1, `need` of them wanted
D bool refine(L& S, const unsigned (&v)[E], int (&st)[E], unsigned& need) {
  unsigned mx = 0, mn = 0;
  EACH if (st[e] == 1) {
    mx = max(mx, v[e]);
    mn = max(mn, ~v[e]);
  }
  gmax2(S, mx, mn);
  unsigned hi = mx, lo = ~mn, bin, before, in;
  int sh;
  for (;;) {
    sh = max(0, 20 - (int)__clz((hi - lo) | 1));
    zero(S);
    EACH if (st[e] == 1) atomicAdd(&S.H[(hi - v[e]) >> sh], 1u);
    find(S, need, bin, before, in);
    need -= before;
    EACH if (st[e] == 1) {
      const unsigned b = (hi - v[e]) >> sh;
      st[e] = b < bin ? 2 : b == bin ? 1 : 0;
    }
    if (need == in) {
      EACH if (st[e] == 1) st[e] = 2;
      return true;
    }
    if (sh == 0) return false;
    hi -= bin << sh;
    const unsigned w = (1u << sh) - 1;
    lo = hi - lo > w ? hi - w : lo;
  }
}
D void put(L& S, const unsigned (&k)[E], const int (&p)[E], const int (&st)[E],
           int* oi, float* ov) {
  const int t = threadIdx.x;
  unsigned c = 0, tot;
  int* const I = (int*)S.H;
  unsigned* const V = S.H + K;  // the bins are free now
  EACH c += st[e] == 2;
  unsigned o = gscan(S, c, tot);
  EACH if (st[e] == 2) {
    I[o & (K - 1)] = p[e];
    V[o & (K - 1)] = unkey(k[e]);
    o++;
  }
  __syncthreads();
  if (t < K / 4) {
    ((u4*)oi)[t] = ((const u4*)I)[t];
    ((u4*)ov)[t] = ((const u4*)V)[t];
  }
}
D void row_load(const float* s, int n, int c, u4 (&v)[J]) {
  const int t = threadIdx.x;  // rows are whole packs long
  UN for (int j = 0; j < J; j++) {
    const int p = c * U + (j * TH + t) * 4;
    v[j] = p < n ? *(const u4*)(s + p) : u4{0, 0, 0, 0};
  }
}
#define KEYS UN for (int j = 0; j < J; j++) UN for (int i = 0; i < 4; i++)
// bit 31 - i of the result: key i of the chunk is >= T. Two instructions a key:
// with 16 waves on one compute unit every instruction counts. NaN: never
D unsigned pass(const u4 (&v)[J], float T) {
  unsigned m = 0;
  KEYS {
    const unsigned x = v[j][i];
    asm("v_cmp_ge_f32_e32 vcc, %1, %2\n\tv_addc_co_u32_e32 %0, vcc, %0, %0, vcc"
        : "+v"(m)
        : "v"(x), "v"(T)
        : "vcc");
  }
  return m << (32 - J * 4);
}
D void whole(L& S, const float* s, int n, int* oi,
             float* ov) {  // bad sample: exact rounds over the row, then the
                           // keys in order of their places
  const int t = threadIdx.x, nc = (n + U - 1) / U;
  unsigned hi = 0xffffffffu, lo = 0, need = K, bin, before, in;
  int sh = 20;
  u4 v[J];
  auto P = [&](int c, int j, int i) { return c * U + (j * TH + t) * 4 + i; };
  for (;;) {
    zero(S);
    for (int c = 0; c < nc; c++) {
      row_load(s, n, c, v);
      KEYS {
        const unsigned k = okey(__builtin_bit_cast(float, (unsigned)v[j][i]));
        if (P(c, j, i) < n && k <= hi && k >= lo)
          atomicAdd(&S.H[(hi - k) >> sh], 1u);
      }
    }
    find(S, need, bin, before, in);
    need -= before;
    hi -= bin << sh;
    const unsigned w = (1u << sh) - 1;
    lo = hi > w ? hi - w : 0u;
    if (sh == 0 || need == in) break;
    sh = max(0, sh - 12);
  }
  unsigned at = 0, tie = 0;
  for (int c = 0; c < nc; c++) {
    row_load(s, n, c, v);
    unsigned a = 0, b = 0, ta, tb;
    unsigned k[J * 4];
    KEYS {
      k[j * 4 + i] = P(c, j, i) < n
                         ? okey(__builtin_bit_cast(float, (unsigned)v[j][i]))
                         : 0u;
      const bool q = P(c, j, i) < n;
      b += q && k[j * 4 + i] <= hi && k[j * 4 + i] >= lo;
    }
    b = tie + gscan(S, b, tb);
    tie += tb;
    unsigned bb = b;
    KEYS {
      const unsigned x = k[j * 4 + i];
      const bool q = P(c, j, i) < n, y = q && x <= hi && x >= lo;
      a += (q && x > hi) || (y && bb < need);
      bb += y;
    }
    unsigned o = at + gscan(S, a, ta);
    at += ta;
    KEYS {
      const unsigned x = k[j * 4 + i];
      const bool q = P(c, j, i) < n, y = q && x <= hi && x >= lo;
      if ((q && x > hi) || (y && b < need)) {
        oi[o] = P(c, j, i);
        ov[o] = __builtin_bit_cast(float, unkey(x));
        o++;
      }
      b += y;
    }
  }
}
template <int WANT>
__global__ __launch_bounds__(TH) void topk_bound_(Args A) {
  constexpr bool SHORT = WANT < K;
  __shared__ __attribute__((aligned(16))) L S;
  const int t = threadIdx.x, row = blockIdx.x, n = min((long)A.ends[row], A.wd),
            nc = (n + U - 1) / U;
  const float* s = A.s + (long)row * A.wd;
  int* oi = A.oi + (long)row * A.os;
  float* ov = A.ov + (long)row * A.os;
  if (n <= K) {
    if (SHORT && t == 0) A.bnd[row] = 0;
    UN for (int j = 0; j < K / TH; j++) {
      const int p = t + j * TH;
      oi[p] = p < n ? p : -1;
      ov[p] = p < n ? s[p] : -INFINITY;
    }
    return;
  }
  float x[4];
  const bool smp = n > CAP;
  const unsigned step = (unsigned)n * 16u;
  float T0 = -INFINITY;  // every (n / 4096)-th key
  if (smp) {
    UN for (int i = 0; i < 4; i++) x[i] =
        s[((unsigned long)(t * 4 + i) * step) >> 16];
  }
  u4 v[DEP][J];
  UN for (int d = 0; d < DEP; d++) row_load(s, n, d, v[d]);
  if (smp) {
    unsigned a = 0, b = 0;
    UN for (int i = 0; i < 4; i++) {
      const bool f = fabsf(x[i]) < 1e30f;
      if (!f)
        x[i] = -INFINITY;
      else {
        a = max(a, okey(x[i]));
        b = max(b, ~okey(x[i]));
      }
    }
    gmax2(S, a, b);
    b = ~b;
    const float top = kf(a), sc = (NB - 1) / (top - kf(b));
    const bool good = a > b && sc > 0.f && sc < 1e30f;
    zero(S);
    UN for (int i = 0; i < 4; i++) {
      const float q = (top - x[i]) * sc;
      atomicAdd(&S.H[q < NB - 1.f ? (int)q : NB - 1], 1u);
    }
    const float want = 4096.f * WANT / n;
    unsigned bin, before, in;
    find(S, (unsigned)(want + (SHORT ? 6.f : 4.f) * sqrtf(want) + 4.f), bin,
         before, in);
    T0 = !good || bin >= NB - 1 ? -INFINITY : top - (bin + 1) / sc;
  }
  if (STOP == 1) {
    if (t == 0) oi[0] = (int)T0;
    return;
  }
  unsigned at = 0;
  for (int c = 0; c < nc; c++) {
    if (c == nc - 1) {  // places behind the row's end: NaN
      KEYS {
        const int p = c * U + (j * TH + t) * 4 + i;
        if (p >= n) v[0][j][i] = 0x7fc00000u;
      }
    }
    unsigned m = pass(v[0], T0), ta;
    if (c + 1 < nc) {
      UN for (int d = 0; d + 1 < DEP; d++) UN for (int j = 0; j < J; j++)
          v[d][j] = v[d + 1][j];
      if (c + DEP < nc) row_load(s, n, c + DEP, v[DEP - 1]);
    }
    unsigned o = at + gscan(S, __builtin_popcount(m), ta);
    at += ta;
    while (m) {
      const int e = __clz(m);
      m &= ~(0x80000000u >> e);
      if (o < CAP) S.pos[o] = c * U + ((e >> 2) * TH + t) * 4 + (e & 3);
      o++;
    }  // thread order inside a chunk: the same in every run
  }
  __syncthreads();
  if (STOP == 2) {
    if (t == 0) oi[0] = at;
    return;
  }
  if (SHORT) {
    const bool cut = T0 > -INFINITY && at <= K;
    // The merge compares the upper 20 bits of a key: from here on none is
    // missing.
    if (t == 0) A.bnd[row] = cut ? (okey(T0) >> 12) + 1 : 0u;
    if (cut) {
      typedef __attribute__((ext_vector_type(2))) unsigned u2;
      u2 ip, vp;
      UN for (int i = 0; i < 2; i++) {
        const int q = t * 2 + i;
        const bool h = q < (int)at;
        const int g = h ? S.pos[q] : 0;
        ip[i] = h ? g : -1;
        vp[i] = h ? __builtin_bit_cast(unsigned, s[g]) : 0xff800000u;
      }
      ((u2*)oi)[t] = ip;
      ((u2*)ov)[t] = vp;
      return;
    }
  }
  if (at < K || at > CAP) {
    if (t == 0 && A.slow) atomicAdd(A.slow, 1u);
    whole(S, s, n, oi, ov);
    return;
  }
  unsigned k[E], np[E];
  int p[E], st[E];
  unsigned mx = 0, mn = 0, need = K, bin, before, in = ~0u;
  EACH {
    const int q = t * E + e;
    const bool h = q < (int)at;
    p[e] = h ? S.pos[q] : 0;
    k[e] = h ? __builtin_bit_cast(unsigned, s[p[e]]) : 0u;
    np[e] = ~(unsigned)p[e];
    st[e] = h;
  }
  EACH if (st[e]) {
    k[e] = okey(__builtin_bit_cast(float, k[e]));
    mx = max(mx, k[e]);
    mn = max(mn, ~k[e]);
  }
  gmax2(S, mx, mn);
  mn = ~mn;
  const float top = kf(mx), sc = (NB - 1) / (top - kf(mn));
  bool done = false;
  if (mx > mn && sc > 0.f && sc < 1e30f) {
    unsigned b[E];
    zero(S);  // linear bins: monotone in the key
    EACH if (st[e]) {
      const float q = (top - kf(k[e])) * sc;
      b[e] = q < NB - 1.f ? (int)q : NB - 1;
      atomicAdd(&S.H[b[e]], 1u);
    }
    find(S, need, bin, before, in);
    need -= before;
    done = need == in;
    EACH if (st[e]) st[e] = b[e] < bin ? 2 : b[e] == bin ? (done ? 2 : 1) : 0;
  }
  if (!done && in <= FEW) {  // the few keys in the bin of the cut: ranked one
                             // against the other, equal keys by their places.
                             // Their order in S.H: by thread
    unsigned a = 0, ta;
    EACH a += st[e] == 1;
    unsigned o = gscan(S, a, ta);
    u4* const F = (u4*)S.H;
    EACH if (st[e] == 1) {
      *(unsigned long long*)&F[o & (FEW - 1)] =
          (unsigned long long)k[e] << 32 | np[e];
      o++;
    }
    __syncthreads();
    if (a) {
      EACH if (st[e] == 1) {
        const unsigned long long me = (unsigned long long)k[e] << 32 | np[e];
        unsigned b = 0;
        for (unsigned i = 0; i < in; i++)
          b += *(const unsigned long long*)&F[i] > me;
        st[e] = b < need ? 2 : 0;
      }
    }
    __syncthreads();
    done = true;
  }
  if (!done) done = refine(S, k, st, need);
  if (!done) refine(S, np, st, need);
  if (STOP == 3) {
    if (t == 0) oi[0] = st[0];
    return;
  }
  put(S, k, p, st, oi, ov);
}
extern "C" int topk_bound(const Args* a, hipStream_t st) {
  topk_bound_<K><<<a->m, TH, 0, st>>>(*a);
  return (int)hipGetLastError();
}
extern "C" int topk_bound_512(const Args* a, hipStream_t st) {
  topk_bound_<512><<<a->m, TH, 0, st>>>(*a);
  return (int)hipGetLastError();
}
