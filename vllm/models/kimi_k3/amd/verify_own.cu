// Speculative verification on each rank's OWN vocabulary columns (no rank gets
// a full row of logits). Two launches a step:
//  stats : VS / 1024 groups a logits row: max and sum of exp(x - max) of the
//  target (p) and the drafter (q, before temperature) over the own columns, and
//  the two logits of the
//          drafted token if this rank owns it -> one message of 32 bytes to
//          every rank. It waits for nobody. Greedy rows: max and argmax.
//  verify: VS / 1024 groups a request: the messages of all ranks -> the accept
//  test p(x) > u q(x) of rejection_sampler_utils (same draw u: Philox(seed,
//  pos)), then the residual
//          max(p - q, 0) (or p behind the last draft) with the same Gumbel
//          noise on the own columns, one tagged key to every rank, largest key
//          = the token.
// The groups of a row / request meet in rank-local places (`slots`); the last
// one is the leader and alone writes to the other ranks. Many small groups: the
// work is 20480 columns x 200 instructions a row, one group of 1024 threads
// took 40 us for it. Tag = the host's count of these steps (equal on all
// ranks). WHEN A MAILBOX PLACE MAY BE WRITTEN AGAIN: two sets, by the tag's
// lowest bit, so a place of step t is written again in step t + 2. A rank gets
// there only when its verify of step t + 1 has ended; that one waited for the
// stats of step t + 1 of EVERY rank (a step has at least one draft row, `bad`
// refuses others), and a rank launches those after its own verify of step t,
// the last reader of the place, on the same stream. Nothing outside these two
// launches is needed for it. The rank-local slots: written and read by launches
// of one stream, one behind the other, each place once a launch. The largest
// value and the drafted token's logit are bf16 (before temperature) and share a
// word; the reader divides by the temperature: same bits as a division by the
// sender.
#include <hip/hip_runtime.h>
typedef __attribute__((ext_vector_type(4))) unsigned u4;
typedef unsigned long u64;
#define D static __device__ __forceinline__
#define ROLL _Pragma("clang loop unroll(disable)")
constexpr int T = 256, C = 4, W = T * C, KM = 8, RM = 8, NM = 48,
              GM = 20;  // threads a group, columns a thread, columns a group;
                        // at most: drafts, ranks, requests, groups a row
D float bff(unsigned v) { return __builtin_bit_cast(float, v << 16); }
D unsigned bits(float x) { return __builtin_bit_cast(unsigned, x); }
D float flt(unsigned x) { return __builtin_bit_cast(float, x); }
D void put(void* p, u4 v) {
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1" ::"v"(p),
               "v"(v)
               : "memory");
}
D u4 get(const void* p) {
  u4 r;
  asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)"
               : "=&v"(r)
               : "v"(p)
               : "memory");
  return r;
}
#ifndef CAP
  #define CAP \
    6000000000ull  // 60 s of the 100 MHz clock; must stay above any pause of a
                   // queue that ends by itself (5 s seen)
#endif
D void st4(int* p, int v) {
  asm volatile("global_store_dword %0, %1, off sc0 sc1\n\ts_nop 1" ::"v"(p),
               "v"(v)
               : "memory");
}
// A message is two words of 8 bytes, each {value, tag}: only 8 bytes are sure
// to land as one, so BOTH tags are asked for. A wait never ends without its
// message: after CAP it writes `what` (kind | sender << 8 | row << 16) into the
// host's error word and waits on. The host thread that reads the word ends the
// server; no token is ever made from a message that did not come.
D u4 wait_t(const char* p, unsigned tag, int* err, int what) {
  u4 v = get(p);
  if (v.y == tag && v.w == tag) return v;
  unsigned long t0 = __builtin_amdgcn_s_memrealtime();
  bool told = false;
  do {
    __builtin_amdgcn_s_sleep(1);
    v = get(p);
    if (!told && __builtin_amdgcn_s_memrealtime() - t0 > CAP) {
      told = true;
      st4(err, what);
    }
  } while (v.y != tag || v.w != tag);
  return v;
}
D unsigned rotl(unsigned x, int s) { return x << s | x >> (32 - s); }
D unsigned mix(unsigned h, unsigned k) {
  k *= 0xCC9E2D51u;
  k = rotl(k, 15);
  k *= 0x1B873593u;
  h ^= k;
  h = rotl(h, 13);
  return h * 5 + 0xE6546B64u;
}
D float noise(
    unsigned h,
    unsigned col) {  // sample/gumbel.py: murmur3_uniform32, _log1p_neg_stable
  h = mix(h, col) ^ 16;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  float u = (float)(int)(h >> 16) * 1.52587890625e-05f +
            ((float)(int)(h & 0xffff) + 0.5f) * 2.3283064365386963e-10f,
        p = 0.125f;
  constexpr float C[7] = {1.f / 7, 1.f / 6, 1.f / 5, 1.f / 4,
                          1.f / 3, 1.f / 2, 1.f};
#pragma unroll
  for (int k = 0; k < 7; k++) p = C[k] + u * p;
  float l = u < 0.25f ? -u * p : logf(fmaxf(1.f - u, 5.960464477539063e-08f));
  return -logf(-l);
}
D float philox_u(long seed, long pos) {  // triton.language.random.rand(seed,
                                         // pos), lower limit of tl_rand32
  unsigned c0 = (unsigned)pos, c1 = (unsigned)(pos >> 32), c2 = 0, c3 = 0,
           k0 = (unsigned)seed, k1 = (unsigned)((u64)seed >> 32);
  ROLL for (int i = 0; i < 10; i++) {
    unsigned a = c0, b = c2;
    c0 = __umulhi(0xCD9E8D57u, b) ^ c1 ^ k0;
    c2 = __umulhi(0xD2511F53u, a) ^ c3 ^ k1;
    c1 = 0xCD9E8D57u * b;
    c3 = 0xD2511F53u * a;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  int x = (int)c0;
  return fmaxf((float)(x < 0 ? -x - 1 : x) * 4.6566127342e-10f,
               4.6566127342e-10f);
}
D u64 key(float f, unsigned id) {
  if (f != f)
    f = -INFINITY; /* as vLLM does: a row of NaN must still name a column */
  unsigned b = bits(f + 0.f);
  b = b >> 31 ? ~b : b | 0x80000000u;
  return (u64)b << 32 | (0xffffffffu - id);
}
struct Args {
  const char *t, *q;  // own columns, bf16: target [rows, vs], drafter's cache
                      // [states, k, vs]
  const int* draft;
  const int* lpos;
  const long* xmap;
  const long* pos;  // a row: input token, place in its request, state, position
  const int* cu;
  const long* map;  // a request: first row, state
  const float* temp;
  const long* seed;    // a state
  const float* rates;  // accept rates of the synthetic mode or 0 (p, q and the
                       // residual are computed all the same)
  long* sampled;
  int* num;          // [n, w], [n]
  char* const* box;  // a rank: two sets (tag & 1) of [NM * (KM + 1)][RM] 32 B
                     // messages, then [NM][RM] 16 B keys
  char* slots;       // rank-local: [NM * (KM + 1)][GM] 32 B, then [NM][GM] 16 B
  int* err;          // 0, or what a wait is missing; host memory
  long w;
  int n, rows, k, vs, rank, tp, tag, sim;
};
constexpr long KEYS = (long)NM * (KM + 1) * RM * 32,
               BOX = KEYS + (long)NM * RM * 16,
               SKEYS = (long)NM * (KM + 1) * GM * 32,
               SLOTS = SKEYS + (long)NM * GM * 16;
D float unkey(u64 v) {
  unsigned a = (unsigned)(v >> 32);
  return a ? flt(a >> 31 ? a & 0x7fffffffu : ~a) : -INFINITY;
}
D unsigned pair(float mx, float lo) {
  return (bits(mx) & 0xffff0000u) | bits(lo) >> 16;
}
D u4 open_(u4 v, float T) {
  return u4{bits(bff(v.x >> 16) / T), v.z, v.x, bits(bff(v.x & 0xffff) / T)};
}  // {pair, tag, sum or column, tag} -> {max, sum or column, pair, logit}
D float col(uint2 v, int j) {
  return bff((j & 2 ? v.y : v.x) >> (j & 1) * 16 & 0xffff);
}
D void atmax(u64* p, u64 v) {
  __hip_atomic_fetch_max(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}
D void sum2(float (*s)[T], int tx, float& e0,
            float& e1) {  // sums in a fixed order: the same bits in every run;
                          // result in threads 0 to 15
  if (tx < 16) {
    e0 = e1 = 0;
    ROLL for (int f = tx; f < T; f += 16) {
      e0 += s[0][f];
      e1 += s[1][f];
    }
    s[0][tx] = e0;
    s[1][tx] = e1;
  }
  __syncthreads();
  if (tx < 16) {
    e0 = e1 = 0;
    ROLL for (int f = 0; f < 16; f++) {
      e0 += s[0][f];
      e1 += s[1][f];
    }
  }
}
__global__ __launch_bounds__(T, 1) void stats(Args A) {
  __shared__ u64 top[2];
  __shared__ float s[2][T];
  __shared__ u4 M[GM * 2];
  int G = A.vs / W, b = blockIdx.x % (A.rows * G),
      z = blockIdx.x / (A.rows * G), i = b / G, g = b % G, rank = A.rank + z,
      tx = threadIdx.x;
  long m = A.xmap[i];
  int step = A.lpos[i], next = i + 1 < A.rows ? A.lpos[i + 1] : 0,
      d = i + 1 < A.rows ? A.draft[i + 1] : -1;
  if (next == 0) return;  // the row behind the last draft: p is used as it is
  float T0 = A.temp[m];
  bool greedy = T0 == 0.f;
  const char *t = A.t + ((long)z * A.rows + i) * A.vs * 2,
             *q = A.q + (((long)z * A.sim + m) * A.k + step) * A.vs * 2;
  uint2 x = ((const uint2*)t)[g * T + tx], y = ((const uint2*)q)[g * T + tx];
  float iT = greedy ? 1.f : T0;
  if (tx == 0) top[0] = top[1] = 0;
  __syncthreads();
  u64 a = 0, c = 0;
  ROLL for (int j = 0; j < C; j++) {
    u64 v = key(col(x, j), rank * A.vs + g * W + tx * C + j);
    a = v > a ? v : a;
    v = key(col(y, j), 0);
    c = v > c ? v : c;
  }
  atmax(&top[0], a);
  atmax(&top[1], c);
  __syncthreads();
  float m0 = unkey(top[0]), r1 = unkey(top[1]), m1 = r1 / iT, e0 = 0, e1 = 0;
  unsigned id = 0xffffffffu - (unsigned)top[0];
  ROLL for (int j = 0; j < C; j++) {
    e0 += expf(col(x, j) - m0);
    e1 += expf(col(y, j) / iT - m1);
  }
  s[0][tx] = m0 > -INFINITY ? e0 : 0.f;
  s[1][tx] = m1 > -INFINITY ? e1 : 0.f;
  __syncthreads();
  sum2(s, tx, e0, e1);
  float pt = -INFINITY, qt = -INFINITY;
  char* sl = A.slots + z * SLOTS + (long)i * GM * 32;
  if (tx < 2) {
    if (d >= 0 && d / A.vs == rank) {
      d -= rank * A.vs;
      pt = bff(((const unsigned short*)t)[d]);
      qt = bff(((const unsigned short*)q)[d]);
    }
    put(sl + g * 32 + tx * 16,
        tx ? u4{pair(r1, qt), (unsigned)A.tag, bits(e1), (unsigned)A.tag}
           : u4{pair(m0, pt), (unsigned)A.tag, greedy ? id : bits(e0),
                (unsigned)A.tag});
  }
  if (g != G - 1) return;
  if (tx < G * 2)
    M[tx] = open_(wait_t(sl + tx * 16, A.tag, A.err, 1 | tx / 2 << 8 | i << 16),
                  tx & 1 ? iT : 1.f);
  __syncthreads();
  if (tx >= A.tp * 2) return;
  int h = tx & 1;
  u4 o = M[h];
  float mx = -INFINITY, mr = -INFINITY, e = 0;
  u64 best = 0;
  ROLL for (int f = 0; f < G; f++) {
    u4 v = M[2 * f + h];
    mx = fmaxf(mx, flt(v.x));
    mr = fmaxf(mr, bff(v.z >> 16));
    u64 kv = key(flt(v.x), v.y);
    best = kv > best ? kv : best;
  }
  ROLL for (int f = 0; f < G; f++) {
    u4 v = M[2 * f + h];
    e += flt(v.y) * expf(flt(v.x) - mx);
  }
  put(A.box[tx / 2] + (A.tag & 1) * BOX + ((long)i * RM + rank) * 32 + h * 16,
      u4{pair(mr, bff(o.z & 0xffff)), (unsigned)A.tag,
         greedy && !h ? 0xffffffffu - (unsigned)best
                      : bits(mx > -INFINITY ? e : 0.f),
         (unsigned)A.tag});
}
__global__ __launch_bounds__(T, 1) void verify(Args A) {
  __shared__ u4 M[KM * RM * 2];
  __shared__ float U[KM + 1], RT[KM + 1];
  __shared__ int DR[KM + 2];
  __shared__ long PO[KM + 1];
  __shared__ u64 best, win;
  int G = A.vs / W, b = blockIdx.x % (A.n * G), z = blockIdx.x / (A.n * G),
      r = b / G, g = b % G, rank = A.rank + z, tx = threadIdx.x, tp = A.tp,
      st = A.cu[r], nd = A.cu[r + 1] - st - 1;
  long m = A.map[r];
  float T0 = A.temp[m];
  long sd = A.seed[m];
  bool greedy = T0 == 0.f;
  const char* box = A.box[rank] + (A.tag & 1) * BOX;
  if (tx <= nd) {
    long ps = A.pos[st + tx];
    PO[tx] = ps;
    DR[tx] = tx < nd ? A.draft[st + tx + 1] : -1;
    RT[tx] = A.rates && tx < nd ? A.rates[tx] : 0.f;
    U[tx] = philox_u(sd, ps);
  }  // all small inputs at the same time
  if (tx < nd * tp * 2) {
    int e = tx / 2;
    M[tx] = open_(
        wait_t(box + ((long)(st + e / tp) * RM + e % tp) * 32 + (tx & 1) * 16,
               A.tag, A.err, 2 | e % tp << 8 | (st + e / tp) << 16),
        tx & 1 && !greedy ? T0 : 1.f);
  }
  if (tx == 0) best = win = 0;
  __syncthreads();
  int acc = 0;
  float pl = 0, ql = 0;
  long sure = -1;  // every thread of every rank takes the same decision from
                   // the same messages
  ROLL for (int i = 0; i < nd; i++) {
    int d = DR[i], row = i * tp * 2;
    bool ok = d >= 0;
    float u = U[i];
    if (greedy) {
      u64 a = 0;
      ROLL for (int f = 0; f < tp; f++) {
        u4 v = M[row + 2 * f];
        u64 c = key(flt(v.x), v.y);
        a = c > a ? c : a;
      }
      long arg = a ? 0xffffffffu - (unsigned)a : 0;
      ok = ok && (A.rates ? u < RT[i] : arg == d);
      if (!ok) {
        sure = arg;
        break;
      }
    } else {
      if (!ok) break;
      float g0 = -INFINITY, g1 = -INFINITY, l0 = 0, l1 = 0;
      ROLL for (int f = 0; f < tp; f++) {
        g0 = fmaxf(g0, flt(M[row + 2 * f].x));
        g1 = fmaxf(g1, flt(M[row + 2 * f + 1].x));
      }
      ROLL for (int f = 0; f < tp; f++) {
        u4 a = M[row + 2 * f], c = M[row + 2 * f + 1];
        l0 += flt(a.y) * expf(flt(a.x) - g0);
        l1 += flt(c.y) * expf(flt(c.x) - g1);
      }
      pl = g0 + logf(l0);
      ql = g1 + logf(l1);
      int o = row + 2 * (d / A.vs);
      ok = A.rates ? u < RT[i]
                   : flt(M[o].w) - pl > logf(u) + (flt(M[o + 1].w) - ql);
      if (!ok) break;
    }
    acc++;
  }
  bool lead = g == G - 1;
  int row = st + acc;
  if (sure < 0) {
    int c0 = rank * A.vs + g * W + tx * C;
    const uint2 *tr = (const uint2*)(A.t + ((long)z * A.rows + row) * A.vs * 2),
                *qr = (const uint2*)(A.q + (((long)z * A.sim + m) * A.k +
                                            min(acc, A.k - 1)) *
                                               A.vs * 2);
    bool res = acc < nd && DR[acc] >= 0;
    uint2 x = tr[g * T + tx], y = qr[g * T + tx];
    unsigned h = mix(mix(0, (unsigned)sd), (unsigned)((u64)sd >> 32));
    h = mix(h, (unsigned)PO[acc]);
    u64 top = 0;
    ROLL for (int j = 0; j < C; j++) {
      float f = col(x, j);
      if (res) {
        float a = f - pl, e = expf(col(y, j) / T0 - ql - a);
        f = e < 1.f ? a + log1pf(-e) : -INFINITY;
      }
      if (!greedy) f += noise(h, c0 + j);
      u64 v = key(f, c0 + j);
      top = v > top ? v : top;
    }
    atmax(&best, top);
    __syncthreads();
    char* sl = A.slots + z * SLOTS + SKEYS + (long)r * GM * 16;
    if (!lead) {
      if (tx == 0)
        put(sl + g * 16, u4{(unsigned)best, (unsigned)A.tag,
                            (unsigned)(best >> 32), (unsigned)A.tag});
      return;
    }
    if (tx < G - 1) {
      u4 v = wait_t(sl + tx * 16, A.tag, A.err, 3 | tx << 8 | r << 16);
      atmax(&win, (u64)v.x | (u64)v.z << 32);
    }
    __syncthreads();
    if (tx == 0) {
      best = win > best ? win : best;
      win = 0;
    }
    __syncthreads();
    if (tx < tp) {
      put(A.box[tx] + (A.tag & 1) * BOX + KEYS + ((long)r * RM + rank) * 16,
          u4{(unsigned)best, (unsigned)A.tag, (unsigned)(best >> 32),
             (unsigned)A.tag});
      u4 v = wait_t(box + KEYS + ((long)r * RM + tx) * 16, A.tag, A.err,
                    4 | tx << 8 | r << 16);
      atmax(&win, (u64)v.x | (u64)v.z << 32);
    }
    __syncthreads();
    sure = win ? 0xffffffffu - (unsigned)win : 0;
  }
  if (!lead) return;
  long* o = A.sampled + ((long)z * A.n + r) * A.w;
  if (tx < acc) o[tx] = DR[tx];
  if (tx == 0) {
    o[acc] = sure;
    A.num[(long)z * A.n + r] = acc + 1;
  }
}
static int bad(const Args* a) {
  return a->n < 1 || a->n > NM ||
         a->rows <= a->n /* no draft row: see the mailboxes */ || !a->err ||
         a->rows > NM * (KM + 1) || a->k < 1 || a->k > KM || a->tp < 1 ||
         a->tp > RM || a->tag == 0 || a->vs % W || a->vs / W > GM;
}
#define GO(f, groups)                                                 \
  if (bad(a)) return -1;                                              \
  f<<<(groups) * (a->vs / W) * (a->sim ? a->tp : 1), T, 0, st>>>(*a); \
  return (int)hipGetLastError();
extern "C" int own_stats(const Args* a, hipStream_t st) { GO(stats, a->rows) }
extern "C" int own_verify(const Args* a, hipStream_t st) { GO(verify, a->n) }
