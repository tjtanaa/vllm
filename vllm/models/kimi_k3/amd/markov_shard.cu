// DSpark draft chain (Markov bias + Gumbel draw) for n requests over TP ranks,
// ONE launch a rank and draft block. vLLM's path streams all 168 MB of
// markov_w2 once a draft. Here a rank holds only its own 20480 rows (21 MB) in
// registers for all drafts: 256 workgroups x 80 columns. A draft: bias =
// bf16(w1[prev] . w2^T), y = bf16(base + bias) (kept for the rejection test),
// Gumbel noise, best key a request: group -> request's leader group (tagged
// words) -> every rank's mailbox (tagged words) -> every group takes the
// largest key = next prev. Tag = launch * 16 + draft + 1; the launch count is
// read by all groups at their start and raised by group 0 after the last draft,
// which needs all of them. WHEN A PLACE MAY BE WRITTEN AGAIN: a rank's key of
// draft s is sent after ALL its groups have read the mailbox of draft s - 1
// (each gives its best of draft s to the leader first). So a rank that has
// ended a launch knows that every rank has read drafts 0 .. k - 2 of it; the
// place of draft k - 1 >= 1 is written again in the next launch only after
// draft 0 of that launch, which needs a key of every rank's next launch.
// Nothing outside the launches is needed for it. A slot (group, request) is
// written again one draft later, after its group has seen the leader's key made
// from it.
#include <hip/hip_runtime.h>
typedef __attribute__((ext_vector_type(4))) unsigned u4;
typedef __attribute__((ext_vector_type(4))) float f4;
typedef __attribute__((ext_vector_type(8))) __bf16 b8;
typedef unsigned long u64;
#define D static __device__ __forceinline__
constexpr int GC = 80, CB = GC / 16, RK = 512, WV = 4, KB = RK / 32 / WV,
              NM = 48;  // columns a group, blocks of 16, rank, waves, K blocks
                        // a wave, requests
D unsigned uni(unsigned v) { return __builtin_amdgcn_readfirstlane(v); }
D f4 mfma(u4 a, u4 b, f4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16((b8)a, (b8)b, c, 0, 0, 0);
}
D unsigned bf(float x) {
  unsigned b = __builtin_bit_cast(unsigned, x);
  return (b + 0x7fff + ((b >> 16) & 1)) >> 16;
}
D float bff(unsigned v) { return __builtin_bit_cast(float, v << 16); }
D void put(void* p, u64 key,
           unsigned tag) {  // two words of 8 bytes, each with the tag: they may
                            // land one by one
  u4 v = {(unsigned)key, tag, (unsigned)(key >> 32), tag};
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
D u64 wait_key(const char* p, unsigned tag, int* err, int what) {
  u4 v = wait_t(p, tag, err, what);
  return (u64)v.x | (u64)v.z << 32;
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
D float noise(unsigned h, unsigned col) {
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
struct Args {
  const char *w1, *w2, *base;
  const int* ids;
  const long* anchor;
  long* tok;
  const long *map, *pos;
  const float* temp;
  const long* seed;
  char* cache;  // base: [n, k, vs], cache: [states, k, vs] bf16, this rank's
                // columns, by request state
  char* slots;
  char* const* mbox;
  unsigned* epoch;
  int* err;  // slots [groups][NM] 16 B; mbox[rank]: [k][TP][NM] 16 B; one place
             // a draft, because a slow group may still read draft s when a peer
             // is at s + 1
  long tok_stride, map_stride, pos_stride;
  int n, k, vs, rank, tp, sim, states;
};
template <int RT>
__global__ __launch_bounds__(256, 1) void chain(Args A) {
  __shared__ f4 P[WV * RT * CB * 64];
  __shared__ u64 best[NM], win[NM];
  __shared__ unsigned prev[NM], pre[NM], ep;
  int G = A.vs / GC, g = blockIdx.x % G, rank = A.rank + blockIdx.x / G,
      tx = threadIdx.x, lane = tx & 63, w = uni(tx >> 6), i = lane & 15,
      q = lane >> 4, n = A.n, c0 = g * GC;
  // `sim` > 1 (tests): the ranks run as one launch, their buffers one behind
  // the other
  int z = rank - A.rank;
  const char *w2 = A.w2 + (long)z * A.vs * RK * 2,
             *base = A.base + (long)z * n * A.k * A.vs * 2;
  char *cache = A.cache + (long)z * A.states * A.k * A.vs * 2,
       *slots = A.slots + (long)z * G * NM * 16;
  long* tok = A.tok + (long)z * n * A.tok_stride;
  const char* box = A.mbox[rank];
  u4 b[KB][CB];
#pragma unroll
  for (int h = 0; h < KB; h++)
    for (int u = 0; u < CB; u++)
      b[h][u] = *(const u4*)(w2 + (((long)c0 + u * 16 + i) * RK + w * 128 +
                                   h * 32 + q * 8) *
                                      2);
  if (tx == 0)
    ep = __hip_atomic_load(A.epoch + z, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
  if (tx < n) {
    unsigned d0 = (unsigned)A.ids[A.anchor[tx]];
    prev[tx] =
        d0 < (unsigned)(A.vs * A.tp) ? d0 : 0; /* never an address outside w1 */
    best[tx] = win[tx] = 0;
  }
  constexpr int E = RT * CB * 64, IT = (E + 255) / 256;
  for (int s = 0; s < A.k; s++) {
    uint2 bs[IT];
#pragma unroll
    for (int j = 0; j < IT; j++) {
      int e = tx + j * 256, r = min(e / (CB * 64) * 16 + i, n - 1),
          c = e % (CB * 64) / 64 * 16 + q * 4;
      bs[j] = *(
          const uint2*)(base +
                        (((long)r * A.k + s) * A.vs + c0 + min(c, GC - 4)) * 2);
    }
    if (tx < n) {
      long m = A.map[tx * A.map_stride + s], sd = A.seed[m < 0 ? 0 : m];
      unsigned h =
          mix(mix(0, (unsigned)sd), (unsigned)(sd >> 32) ^ (unsigned)s);
      pre[tx] =
          mix(h, (unsigned)(A.pos[tx * A.pos_stride + s] + (1L << 30) - 1));
    }
    __syncthreads();
    unsigned tag = ep * 16 + s + 1;
    u4 a[KB][RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const char* row = A.w1 + (long)prev[min(r * 16 + i, n - 1)] * RK * 2;
#pragma unroll
      for (int h = 0; h < KB; h++)
        a[h][r] = *(const u4*)(row + (w * 128 + h * 32 + q * 8) * 2);
    }
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int u = 0; u < CB; u++) {
        f4 c = {0, 0, 0, 0};
#pragma unroll
        for (int h = 0; h < KB; h++) c = mfma(b[h][u], a[h][r], c);
        P[(w * RT + r) * CB * 64 + u * 64 + lane] = c;
      }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < IT; j++) {
      int e = tx + j * 256;
      if (e >= E) break;
      int r = e / (CB * 64) * 16 + i, c = e % (CB * 64) / 64 * 16 + q * 4;
      if (r >= n) continue;
      f4 v = P[e];
#pragma unroll
      for (int y = 1; y < WV; y++) v += P[y * E + e];
      long m = A.map[r * A.map_stride + s];
      float T = m < 0 ? 0.f : A.temp[m];
      unsigned o[4];
      u64 top = 0;
#pragma unroll
      for (int x = 0; x < 4; x++) {
        unsigned bw = x < 2 ? bs[j].x : bs[j].y;
        o[x] = bf(bff(x & 1 ? bw >> 16 : bw & 0xffff) + bff(bf(v[x])));
        float f = bff(o[x]);
        unsigned id = rank * A.vs + c0 + c + x;
        if (T != 0.f) f = (T == 1.f ? f : f / T) + noise(pre[r], id);
        unsigned fb = __builtin_bit_cast(unsigned, f + 0.f);
        fb = fb >> 31 ? ~fb : fb | 0x80000000u;
        u64 key = (u64)fb << 32 | (0xffffffffu - id);
        top = key > top ? key : top;
      }
      if (m >= 0)
        *(uint2*)(cache + ((m * A.k + s) * A.vs + c0 + c) * 2) =
            make_uint2(o[0] | o[1] << 16, o[2] | o[3] << 16);
      __hip_atomic_fetch_max(&best[r], top, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    __syncthreads();
    if (tx < n) put(slots + ((long)g * NM + tx) * 16, best[tx], tag);
    __syncthreads();
    if (tx < n) best[tx] = 0;
    __syncthreads();
    for (int r = g; r < n; r += G) {  // leader of request r (one round unless
                                      // there are fewer groups than requests)
      for (int f = tx; f < G; f += 256) {
        u64 v = wait_key(slots + ((long)f * NM + r) * 16, tag, A.err,
                         5 | f << 8 | r << 16);
        __hip_atomic_fetch_max(&best[0], v, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_WORKGROUP);
      }
      __syncthreads();
      if (tx < A.tp)
        put(A.mbox[tx] + (((long)s * A.tp + rank) * NM + r) * 16, best[0], tag);
      __syncthreads();
      if (tx == 0) best[0] = 0;
      __syncthreads();
    }
    for (int f = tx; f < n * A.tp; f += 256) {
      int r = f / A.tp;
      u64 v = wait_key(box + (((long)s * A.tp + f % A.tp) * NM + r) * 16, tag,
                       A.err, 6 | f % A.tp << 8 | r << 16);
      __hip_atomic_fetch_max(&win[r], v, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    __syncthreads();
    if (tx < n) {
      unsigned t = 0xffffffffu - (unsigned)win[tx];
      prev[tx] = t;
      win[tx] = 0;
      if (g == 0) tok[tx * A.tok_stride + s] = t;
    }
  }
  if (g == 0 && tx == 0)
    __hip_atomic_store(A.epoch + z, ep + 1, __ATOMIC_RELAXED,
                       __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" int markov_shard(const Args* a, hipStream_t st) {
  // k = 1 is refused: a peer's next launch could overwrite place 0 while a slow
  // group here still reads it (from k = 2 on, a peer's draft 1 needs this
  // rank's next launch)
  if (a->n < 1 || a->n > NM || a->k < 2 || a->k > 8 || a->vs % GC || !a->err)
    return -1;
  int G = a->vs / GC * a->sim;
  if (a->n <= 16)
    chain<1><<<G, 256, 0, st>>>(*a);
  else if (a->n <= 32)
    chain<2><<<G, 256, 0, st>>>(*a);
  else
    chain<3><<<G, 256, 0, st>>>(*a);
  return (int)hipGetLastError();
}
