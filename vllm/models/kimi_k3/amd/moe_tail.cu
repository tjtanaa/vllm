// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Latent tail of a MoE layer (16-slot sum, all-reduce over 8 ranks,
// RMSNorm(3584), up projection of 896 columns) for 1..16 rows. Same sums and
// rounding as allreduce_slots_rmsnorm_up_proj of amd-kernels. Host side:
// moe_tail.py. Difference: the data say themselves that they are there (all
// bits set = empty), so a hop is one trip: no wait for the ack, no flag, no
// load behind the flag. Mailboxes in two copies, a call's parity selects one. A
// launch clears the OTHER copy first and has that landed before it sends
// anything: a peer writes there in its next call at the earliest, and it cannot
// end this call without this rank's data. No reader of that copy is left: it
// belongs to the launch before.
#include <hip/hip_runtime.h>
typedef __attribute__((ext_vector_type(4))) unsigned u4;
typedef __attribute__((ext_vector_type(16))) unsigned u16;
typedef __attribute__((ext_vector_type(4))) float f4;
typedef __attribute__((ext_vector_type(8))) __bf16 b8;
#define D static __device__ __forceinline__
#define UN _Pragma("unroll")
constexpr unsigned EM = 0xffffffffu;
constexpr int K = 3584, MR = 16, SL = 896, INB = MR * 8 * SL,
              PARB = 2 * INB +
                     4096;  // of one parity: inbox [row][source][896 B], latent
                            // [row][slice][896 B], squares [row][slice]
#ifndef CAP
  #define CAP 0ull  // tests: a limit in 10 ns, then err = 1
#endif
D unsigned long long now() { return __builtin_amdgcn_s_memrealtime(); }
D void vm0() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
D void keep(u4& v) { asm volatile("" : "+v"(v)); }
D u4 ldc(const void* p) {
  u4 r;
  asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(r) : "v"(p) : "memory");
  return r;
}
D u4 lds_(const void* p) {
  u4 r;
  asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1"
               : "=v"(r)
               : "v"(p)
               : "memory");
  return r;
}
D void sts(void* p, u4 v) {
  asm volatile(
      "s_nop 1\n\tglobal_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1" ::"v"(p),
      "v"(v)
      : "memory");
}
D void st1(void* p, float v) {
  asm volatile(
      "s_nop 1\n\tglobal_store_dword %0, %1, off sc0 sc1\n\ts_nop 1" ::"v"(p),
      "v"(v)
      : "memory");
}
D bool any(bool b) { return __builtin_amdgcn_ballot_w64(b) != 0; }
D bool emp(u4 v) { return max(max(v.x, v.y), max(v.z, v.w)) == EM; }
D f4 ev(u4 v) { return (f4)(v << 16); }
D f4 od(u4 v) { return (f4)(v & 0xffff0000u); }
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
template <int C>
D float shr(float a) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0u, __builtin_bit_cast(unsigned, a), C,
                                         0xf, 0xf, true));
}
D float rl(float a, int l) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_readlane(__builtin_bit_cast(unsigned, a), l));
}
D float ws(float t) {
  t += shr<0x118>(t);
  t += shr<0x114>(t);
  t += shr<0x112>(t);
  t += shr<0x111>(t);
  return (rl(t, 63) + rl(t, 47)) + (rl(t, 31) + rl(t, 15));
}
#ifdef TS  // stamps in err + 16 words: [group][8] x 8 bytes
  #define SM(k)              \
    if (lane == 0 && w == 0) \
      ((unsigned long long*)(a.err + 16))[blockIdx.x * 8 + (k)] = now();
#else
  #define SM(k)
#endif
#ifndef LIGHT
  #define LIGHT \
    1  // 1: a wave polls one row first, the others when that one is there
#endif
D u16 sl16(const void* p) {
  u16 r;
  asm volatile("s_load_dwordx16 %0, %1, 0x0" : "=&s"(r) : "s"(p) : "memory");
  return r;
}  // tables in one scalar load: inline asm that touches memory would make the
   // compiler read an entry again after every load and store
#define TAB(v, i)                                                             \
  (char*)((unsigned long long)v[2 * (i)] | (unsigned long long)v[2 * (i) + 1] \
                                               << 32)
struct Tail {
  char* const* bufs;
  int *cnt, *err;
  const char* sl;
  const int* rs;
  const char *nw, *w, *sh;
  char* out;
  long ssh, sout;
  int me, real, m;
  float eps;
};
#define POLL(LOAD, CHECK)             \
  {                                   \
    unsigned long long t0_ = now();   \
    for (;;) {                        \
      bool no = false;                \
      LOAD vm0();                     \
      CHECK if (!any(no)) break;      \
      if (CAP && now() - t0_ > CAP) { \
        *(volatile int*)a.err = 1;    \
        break;                        \
      }                               \
    }                                 \
  }
template <int NR>
__global__ __launch_bounds__(512, 1) void tail(Tail a) {
  __shared__ u4 F[8 * 16 * 57];
  __shared__ f4 R[512];
  const int tx = threadIdx.x, lane = tx & 63,
            w = __builtin_amdgcn_readfirstlane(tx >> 6), G0 = MR,
            bid = blockIdx.x;
  const bool ok = lane < 56;
  SM(0)
  if (bid < G0) {
    if (bid >= a.m) {
      if (tx == 0) {
        volatile int* c = a.cnt + bid;
        *c = *c + 1;
      }
      return;
    }  // every slot counts every call, whatever its rows: all call numbers are
       // the same
    const int row = bid;
    u16 bt = sl16(a.bufs), ids = sl16(a.rs + row * 16);
    const int e = *(volatile int*)(a.cnt + row), par = e & 1;
    asm volatile("s_waitcnt lgkmcnt(0)" : "+s"(bt), "+s"(ids)::"memory");
    auto bx = [&](int k) {
      unsigned lo_ = bt[0], hi_ = bt[1];
      UN for (int d = 1; d < 8; d++) lo_ = k == d ? bt[2 * d] : lo_,
                                     hi_ = k == d ? bt[2 * d + 1] : hi_;
      return (char*)((unsigned long long)lo_ | (unsigned long long)hi_ << 32);
    };
    char* mine = bx(a.me);
    const u4 E4 = {EM, EM, EM, EM};
    char *old = mine + (size_t)(par ^ 1) * PARB,
         *cur = mine + (size_t)par * PARB;
    u4 v[16], g[8], wn;
    const int src = w >= a.real ? w : a.me;
    UN for (int k = 0; k < 16; k++) {
      const int id = ids[k];
      if (ok) v[k] = ldc(a.sl + (size_t)id * K * 2 + w * SL + lane * 16);
    }
    if (ok) wn = ldc(a.nw + a.me * SL + lane * 16);
    for (int i = row; i < MR;
         i += a.m) {  // all 16 rows: the call before may have had more rows. A
                      // peer ends this call only with every row of this rank,
                      // and a row is sent behind its clears
      const int o = (i * 8 + w) * SL + lane * 16;
      if (ok) {
        sts(old + o, E4);
        sts(old + INB + o, E4);
      }
      if (lane < 2 && w == 0) sts(old + 2 * INB + i * 32 + lane * 16, E4);
    }
    vm0();
    keep(wn);
    __syncthreads();  // the clears of the whole group have landed
    SM(1)
    f4 lo, hi;
    UN for (int k = 0; k < 16; k++) {
      keep(v[k]);
      if (k)
        lo += ev(v[k]), hi += od(v[k]);
      else
        lo = ev(v[k]), hi = od(v[k]);
    }
    if (ok)
      sts(bx(w) + (size_t)par * PARB + (row * 8 + src) * SL + lane * 16,
          snd(pkh(lo, hi)));
    if (w == 0) {
      POLL(
          UN for (int k = 0; k < 8; k++) if (ok) g[k] =
              lds_(cur + (row * 8 + k) * SL + lane * 16);
          , UN for (int k = 0; k < 8; k++) {
            keep(g[k]);
            no |= ok && emp(g[k]);
          })
      UN for (int k = 0; k < 8; k++) {
        if (k)
          lo += ev(g[k]), hi += od(g[k]);
        else
          lo = ev(g[k]), hi = od(g[k]);
      }
      SM(2)
      u4 q = pkh(lo, hi);
      lo = ev(q);
      hi = od(q);
      float s = 0.f;
      UN for (int i = 0; i < 4; i++) s = s + lo[i] * lo[i] + hi[i] * hi[i];
      s = ws(ok ? s : 0.f);
      q = snd(pkh(lo * ev(wn), hi * od(wn)));
      UN for (int d = 0; d < 8; d++) {
        const int sc = d >= a.real ? d : a.me;
        char* to = TAB(bt, d) + (size_t)par * PARB + INB;
        if (ok) sts(to + (row * 8 + sc) * SL + lane * 16, q);
        if (lane == 0) st1(to + INB + (row * 8 + sc) * 4, s);
      }
      SM(3)
    }
    __syncthreads();
    if (tx == 0) *(volatile int*)(a.cnt + row) = e + 1;
    return;
  }
  const int nt = bid - G0, l16 = lane & 15, g = lane >> 4,
            e = *(volatile int*)(a.cnt + 64 + nt), par = e & 1;
  const char* lat = a.bufs[a.me] + (size_t)par * PARB + INB;
  u4 A_[14], x[NR], s0, s1, shv;
  UN for (int s = 0; s < 14; s++) A_[s] = __builtin_nontemporal_load(
      (const u4*)(a.w +
                  ((long)(nt * 16 + l16) * K + w * 448 + g * 8 + 32 * s) * 2));
  const int col = nt * 16 + g * 4, tr = min(l16, a.m - 1);
  if (w == 0)
    shv = u4{0, 0, 0, 0},
    *(uint2*)& shv = *(const uint2*)(a.sh + ((long)tr * a.ssh + col) * 2);
  // the weights are here before the row is: the first look does not stand
  // behind them for long
#ifdef TS
  vm0();
  SM(1)
#endif
  if (LIGHT)
    POLL(__builtin_amdgcn_s_sleep(1);
         if (ok) x[0] = lds_(lat + ((a.m - 1) * 8 + w) * SL + lane * 16);
         , keep(x[0]); no = ok && emp(x[0]);)
  SM(2)
  POLL(
      UN for (int r = 0; r < NR; r++) if (ok) x[r] =
          lds_(lat + (min(r, a.m - 1) * 8 + w) * SL + lane * 16);
      if (w == 0) {
        s0 = lds_(lat + INB + tr * 32);
        s1 = lds_(lat + INB + tr * 32 + 16);
      },
      UN for (int r = 0; r < NR; r++) {
        keep(x[r]);
        no |= ok && emp(x[r]);
      } if (w == 0) {
        keep(s0);
        keep(s1);
        no |= emp(s0) || emp(s1);
      })
  SM(3)
  UN for (int r = 0; r < NR; r++) if (ok) F[(w * 16 + r) * 57 + lane] = x[r];
  __syncthreads();
  f4 c[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
  const int fr = min(l16, NR - 1);
  UN for (int h = 0; h < 2; h++) UN for (int s = 0; s < 7; s++) c[s & 1] =
      __builtin_amdgcn_mfma_f32_16x16x32_bf16(
          (b8)A_[7 * h + s], (b8)F[(w * 16 + fr) * 57 + (h * 7 + s) * 4 + g],
          c[s & 1], 0, 0, 0);
  R[tx] = c[0] + c[1];
  __syncthreads();
  SM(4)
  if (w == 0 && l16 < a.m) {
    f4 t = R[lane];
    UN for (int k = 1; k < 8; k++) t += R[k * 64 + lane];
    f4 p = (f4)s0, q = (f4)s1;
    const float sq = ((p.x + p.y) + (p.z + p.w)) + ((q.x + q.y) + (q.z + q.w)),
                inv = __builtin_amdgcn_rsqf(sq * (1.0f / K) + a.eps);
    const float h[4] = {__builtin_bit_cast(float, shv.x << 16),
                        __builtin_bit_cast(float, shv.x & 0xffff0000u),
                        __builtin_bit_cast(float, shv.y << 16),
                        __builtin_bit_cast(float, shv.y & 0xffff0000u)};
    *(uint2*)(a.out + ((long)l16 * a.sout + col) * 2) =
        make_uint2(pk2(t.x * inv + h[0], t.y * inv + h[1]),
                   pk2(t.z * inv + h[2], t.w * inv + h[3]));
  }
#ifdef TS
  vm0();
  SM(5)
#endif
  if (tx == 0)
    *(volatile int*)(a.cnt + 64 + nt) =
        e + 1;  // after a barrier: every wave has read it
}
extern "C" long moe_tail_bytes() {
  return 2L * PARB;
}  // of a rank's buffer, all bits set at the start; cnt: 128 zeroed words
extern "C" int moe_tail(const Tail* a, hipStream_t s) {
  if (a->m < 1 || a->m > 16) return -1;
  hipGetLastError();
  const int n = MR + 56;
  if (a->m <= 8)
    tail<8><<<n, 512, 0, s>>>(*a);
  else
    tail<16><<<n, 512, 0, s>>>(*a);
  return (int)hipGetLastError();
}
