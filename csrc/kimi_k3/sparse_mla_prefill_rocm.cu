/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Sparse MLA prefill over `fp8_ds_mla` rows for 96 query heads (Kimi K3.1).
 *
 * A KV row is 656 bytes: 512 e4m3 latents, 4 fp32 power-of-two scales (one per
 * 128 latents, at most 2^40) and 64 bf16 RoPE dims. Each query row attends to
 * its own list of KV rows (CSR), which is shared by all its heads.
 *
 * One workgroup streams the selected KV rows of a query row through LDS once
 * for all heads, 64 keys at a time, so HBM traffic does not grow with the head
 * count. It has 8 waves, two per SIMD: one wave alone starts a 16x16 MFMA
 * every 32 cycles, two reach 16. Wave w owns head group w / 4 (half of the
 * heads) and latent quarter u = w % 4 (128 of 512). Per tile:
 *
 *   1. every wave computes its latent quarter's part of all 64 scores;
 *   2. wave u sums the parts of keys 16u .. 16u + 15 and makes their weights;
 *   3. every wave applies all 64 weights to its quarter of the values.
 *
 * The next tile is loaded meanwhile. The softmax reference is the maximum of
 * the row's first tile and the weights are bf16 powers of two relative to it,
 * so later tiles only rescale the running sums if a score passes the reference
 * by 64 (in log2).
 */

#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <type_traits>

#include <hip/hip_runtime.h>

#include <torch/headeronly/core/ScalarType.h>

#include "../torch_utils.h"

#if defined(__gfx950__) || !defined(__HIP_DEVICE_COMPILE__)
  #define ROCM_USE_SPARSE_MLA_PREFILL 1
#endif

namespace {

constexpr int kHeads = 96;
constexpr int kWaves = 8;
constexpr int kLatentDim = 512;
constexpr int kRopeDim = 64;
constexpr int kRecordBytes = 656;

#ifndef ROCM_USE_SPARSE_MLA_PREFILL
__global__ void sparse_mla_prefill_kernel(const char*, const char*, const int*,
                                          const int*, char*, int64_t, int64_t,
                                          int64_t, int64_t, float, int) {
  if (blockIdx.x == 0 && threadIdx.x == 0)
    printf("sparse_mla_prefill needs gfx950\n");
  __builtin_trap();
}
#else

  #define KERNEL_FN static __device__ __forceinline__
  #define KERNEL_LAMBDA __attribute__((always_inline))

using bf16x2 = __bf16 __attribute__((ext_vector_type(2)));
using bf16x4 = __bf16 __attribute__((ext_vector_type(4)));
using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x2 = float __attribute__((ext_vector_type(2)));
using f32x4 = float __attribute__((ext_vector_type(4)));
using i32x2 = int __attribute__((ext_vector_type(2)));
using i32x4 = int __attribute__((ext_vector_type(4)));
using u16x2 = unsigned short __attribute__((ext_vector_type(2)));

constexpr int kTile = 64;        // keys per tile
constexpr int HB = kHeads / 32;  // 16-head blocks per wave
constexpr int kLoads = 6;        // 1 KB LDS DMAs per wave and tile
constexpr int kKeyLead = 3;      // key chunks read ahead of their MFMA
constexpr int kValLead = 4;      // value chunks read ahead of their MFMA
constexpr int kTileBytes = kTile * kRecordBytes;
constexpr int kScoreBytes = 12 * 1024;  // partial scores of one head block
// The key scales are folded into the bf16 weights by exponent arithmetic,
// biased by 2^-kExpBias so that it is a saturating subtract.
constexpr int kExpBias = 40;
constexpr float kPadScore = -1e30f;
// Above kPadScore: a row without keys gets weight 0, not 1.
constexpr float kMinReference = -1e20f;

// The score steps: key groups y = 2 and 3 with latent chunks p = 0 and 1, then
// y = 1 and 0 with p = 0, 1 and the RoPE dims (p = 2).
constexpr int kScoreSteps = 10;
constexpr int y_of(int i) { return i < 4 ? 2 + i / 2 : i < 7 ? 1 : 0; }
constexpr int p_of(int i) { return i < 4 ? i % 2 : (i - 4) % 3; }

// f(A) .. f(B - 1), always unrolled; the argument converts to a constant.
template <int A, int B, class F>
KERNEL_FN void unroll(F&& f) {
  if constexpr (A < B) {
    f(std::integral_constant<int, A>{});
    unroll<A + 1, B>(f);
  }
}

// LDS is addressed by byte offset, so that swizzles are integer xors.
template <class V>
using LdsPtr = __attribute__((address_space(3))) V*;
template <class V>
KERNEL_FN LdsPtr<V> lds_ptr(int addr) {
  return (LdsPtr<V>)(size_t)addr;
}
template <class V>
KERNEL_FN V lds_load(int addr) {
  return *lds_ptr<const V>(addr);
}
template <class V>
KERNEL_FN void lds_store(int addr, V v) {
  *lds_ptr<V>(addr) = v;
}
KERNEL_FN void sched_fence() { __builtin_amdgcn_sched_barrier(0); }

KERNEL_FN bf16x8 concat(bf16x2 a, bf16x2 b, bf16x2 c, bf16x2 d) {
  bf16x8 r;
  r.s01 = a;
  r.s23 = b;
  r.s45 = c;
  r.s67 = d;
  return r;
}
// Two of the four e4m3 values of `x` as bf16, times `scale`.
KERNEL_FN bf16x2 fp8_to_bf16(int x, float scale, bool high) {
  return high ? __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(x, scale, true)
              : __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(x, scale, false);
}
KERNEL_FN f32x4 mfma(bf16x8 a, bf16x8 b, f32x4 acc) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, acc, 0, 0, 0);
}
KERNEL_FN f32x4 mask_tail(f32x4 v, int n) {
  return (f32x4){n > 0 ? v.x : kPadScore, n > 1 ? v.y : kPadScore,
                 n > 2 ? v.z : kPadScore, n > 3 ? v.w : kPadScore};
}
KERNEL_FN float from_lane(float x, int lane, int distance) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_ds_bpermute(((lane + distance) & 63) * 4,
                                          __builtin_bit_cast(int, x)));
}

// Values the compiler must not see through: it would otherwise keep derived
// addresses alive in registers over the whole tile loop and spill.
KERNEL_FN int opaque(int a) {
  asm volatile("" : "+v"(a));
  return a;
}
KERNEL_FN int opaque_xor(int a, int uniform) {
  int r;
  asm volatile("v_xor_b32 %0, %2, %1" : "=v"(r) : "v"(a), "s"(uniform));
  return r;
}
KERNEL_FN f32x4 opaque_zero() {
  f32x2 a, b;
  asm volatile(
      "v_mov_b64 %0, 0\n\t"
      "v_mov_b64 %1, 0"
      : "=v"(a), "=v"(b));
  return (f32x4){a.x, a.y, b.x, b.y};
}

// Loads 16 bytes per lane from memory straight into LDS at `dst` + lane * 16.
KERNEL_FN void dma(const char* src, int dst) {
  asm volatile(
      "s_mov_b32 m0, %1\n\t"
      "s_nop 0\n\t"
      "global_load_lds_dwordx4 %0, off" ::"v"(src),
      "s"(dst)
      : "memory", "m0");
}
KERNEL_FN void dma_on_wave0(int wave, const char* src, int dst) {
  asm volatile(
      "s_cmp_lg_u32 %2, 0\n\t"
      "s_cbranch_scc1 1f\n\t"
      "s_mov_b32 m0, %1\n\t"
      "s_nop 0\n\t"
      "global_load_lds_dwordx4 %0, off\n"
      "1:" ::"v"(src),
      "s"(dst), "s"(wave)
      : "memory", "scc", "m0");
}
KERNEL_FN void wait_dma() { __builtin_amdgcn_s_waitcnt(0x0F70); }  // vmcnt(0)
KERNEL_FN void workgroup_sync() {
  asm volatile(
      "s_waitcnt lgkmcnt(0)\n\t"
      "s_barrier" ::
          : "memory");
}

struct Tile {
  int row, begin, len, tile;
  __device__ bool last() const { return (tile + 1) * kTile >= len; }
};

// Strides are in bytes; `log2_scale` is the attention scale times log2(e).
__global__
__launch_bounds__(kWaves * 64) __attribute__((amdgpu_flat_work_group_size(
    kWaves * 64,
    kWaves *
        64))) void sparse_mla_prefill_kernel(const char* __restrict__ q,
                                             const char* __restrict__ kv,
                                             const int* __restrict__ indices,
                                             const int* __restrict__ indptr,
                                             char* __restrict__ out,
                                             int64_t q_row, int64_t q_head,
                                             int64_t o_row, int64_t o_head,
                                             float log2_scale, int num_rows) {
  // Two tile buffers, then the partial scores / weights of the two head
  // groups, then maxima, sums and the rescale flag.
  __shared__ __align__(
      1024) char lds[2 * kTileBytes + 2 * HB * kScoreBytes + 2048];
  const int base = (int)(size_t)(LdsPtr<char>)(lds);
  const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 6);
  const int lane = threadIdx.x & 63, t = lane & 15, g = lane >> 4;
  const int u = wave & 3, group = wave >> 2;

  // The tiles of rows b, b + grid, b + 2 grid, ... are one stream per
  // workgroup, so the loads for the next row overlap with the end of this one.
  const int grid = gridDim.x;
  auto first_tile = [&](int row) KERNEL_LAMBDA {
    Tile d{row, 0, 0, 0};
    if (row < num_rows) {
      d.begin = indptr[row];
      d.len = indptr[row + 1] - d.begin;
    }
    return d;
  };
  auto next_tile = [&](Tile d) KERNEL_LAMBDA {
    if (d.last()) return first_tile(d.row + grid);
    d.tile++;
    return d;
  };
  Tile cur = first_tile(blockIdx.x);

  // Query: lane (head t, g) holds latents 128u + 64p + 16g + [0, 16) and RoPE
  // dims 32 (u % 2) + 8g + [0, 8).
  bf16x8 Q[HB][5];
  auto load_query = [&](int row) KERNEL_LAMBDA {
    const int l = opaque(lane), t = l & 15, g = l >> 4;
    unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
      const char* head = q + row * q_row + ((group * HB + h) * 16 + t) * q_head;
      unroll<0, 2>([&](auto p) KERNEL_LAMBDA {
        unroll<0, 2>([&](auto e) KERNEL_LAMBDA {
          Q[h][2 * p + e] =
              *(const bf16x8*)(head + 2 * (128 * u + 64 * p + 16 * g + 8 * e));
        });
      });
      Q[h][4] =
          *(const bf16x8*)(head + 2 * (kLatentDim + 32 * (u & 1) + 8 * g));
    });
  };
  load_query(cur.row);

  // DMA plan of wave w: j < 4 loads the latents of 2 keys, j = 4 the RoPE dims
  // of 8 keys, j = 5 the scales of all 64 (wave 0). The 16-byte chunk p of key
  // k is stored at position p ^ f(k), f(k) = (k ^ (k / 4 & 4)) & 7, which
  // keeps the 16 lanes that read one chunk of 16 keys off each other's banks.
  const int swizzle = (2 * wave + (lane >> 5)) & 7;
  int latent_offset = ((lane & 31) ^ swizzle) * 16;
  int rope_offset =
      kLatentDim + 16 + ((lane & 7) ^ (lane >> 3) ^ (4 * (wave >> 1 & 1))) * 16;
  int ids[kLoads];
  auto load_ids = [&](Tile d) KERNEL_LAMBDA {
    const int lane = opaque(threadIdx.x) & 63;
    const int latent_key = 2 * wave + (lane >> 5);
    const int rope_key = 8 * wave + (lane >> 3);
    const char* const src =
        (const char*)(d.len ? indices + d.begin + d.tile * kTile : indptr);
    int last = d.len - 1 - d.tile * kTile;
    last = d.len ? last : 0;
    unroll<0, kLoads>([&](auto j) KERNEL_LAMBDA {
      const int key = j < 4 ? latent_key + 16 * j : j < 5 ? rope_key : lane;
      ids[j] = *(const int*)(src + (unsigned)((key < last ? key : last) * 4));
    });
  };
  auto fetch = [&](Tile d, int buf, int j) KERNEL_LAMBDA {
    // A row without keys loads row 0, a valid address; its scores are padding.
    const unsigned record = d.len ? kRecordBytes : 0;
    const char* const src =
        kv + ((unsigned long long)(unsigned)ids[j] * record +
              (unsigned)(j < 4   ? opaque_xor(latent_offset, j & 1 ? 64 : 0)
                         : j < 5 ? rope_offset
                                 : kLatentDim));
    if (j < 5)
      dma(src, buf + (8 * j + wave) * 1024);
    else
      dma_on_wave0(wave, src, buf + 40 * 1024);
  };

  // Per head block: value sums, weight sum, softmax reference.
  f32x4 O[HB][8];
  float weight_sum[HB], reference[HB];
  unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
    weight_sum[h] = 0.f;
    reference[h] = 0.f;
    unroll<0, 8>([&](auto i) KERNEL_LAMBDA { O[h][i] = (f32x4)(0.f); });
  });

  // Addresses inside a tile buffer. The buffers are 1 KB aligned, so chunk
  // swizzles are plain xors of bits 4 to 6. Scores are kept by y = s ^ u with
  // s the group of 16 keys: wave u makes the weights of y = 0 and adds the
  // RoPE part of y < 2.
  const int half_t = t >> 1;
  const int value_offset =
      128 * u + (16 * (half_t >> 2) + 4 * g + (half_t & 3)) * kLatentDim +
      8 * (t & 1) + ((((4 * g + (half_t & 3)) & 7) ^ (4 * (half_t >> 2))) << 4);
  int key_offset = 128 * u + (t << 9) + ((g ^ (t & 7)) << 4);
  int key_rope_offset =
      kTile * kLatentDim + (t << 7) + ((g ^ (t & 7) ^ (4 * (u & 1))) << 4);
  const int group_scores = base + 2 * kTileBytes + group * HB * kScoreBytes;
  const int scores = group_scores + lane * 16;
  const int weights = group_scores + lane * 8;
  const int misc = base + 2 * kTileBytes + 2 * HB * kScoreBytes;
  const int rescale_flag = misc + 1536;
  auto misc_at = [&](int w, int h)
                     KERNEL_LAMBDA { return misc + (w * HB + h) * 64 + 4 * t; };

  int buf = base, sequence = 1;
  if (wave == 0 && lane == 0) lds_store<int>(rescale_flag, 0);
  load_ids(cur);
  unroll<0, kLoads>([&](auto j) KERNEL_LAMBDA { fetch(cur, buf, j); });
  Tile next = next_tile(cur);
  load_ids(next);
  Tile after = next_tile(next);

  while (true) {
    asm volatile(""
                 : "+v"(key_offset), "+v"(key_rope_offset), "+v"(latent_offset),
                   "+v"(rope_offset));
    const int left = cur.len - cur.tile * kTile;
    const int next_buf = 2 * base + kTileBytes - buf;
    wait_dma();
    workgroup_sync();

    // Scores. S lane (head t, g) holds keys 16s + 4g + [0, 4). The conversions
    // for step i + 1 sit between the MFMAs of step i, half a step ahead.
    f32x4 S[HB][4];
    float key_scale[4];
    i32x4 raw[kScoreSteps];
    bf16x2 key[2][4];
    auto read_key = [&](int i) KERNEL_LAMBDA {
      if (i >= kScoreSteps) return;
      const int s = y_of(i) ^ u;
      if (p_of(i) == 0)
        key_scale[y_of(i)] = lds_load<float>(buf + kTile * (kLatentDim + 128) +
                                             (16 * s + t) * 16 + 4 * u);
      raw[i] = p_of(i) < 2
                   ? lds_load<i32x4>(
                         opaque_xor(key_offset, 64 * (p_of(i) ^ (s & 1))) +
                         buf + (s << 13))
                   : lds_load<i32x4>(opaque_xor(key_rope_offset, 64 * (s & 1)) +
                                     buf + (s << 11));
    };
    auto convert_key = [&](int i, int x) KERNEL_LAMBDA {
      if (i < kScoreSteps && p_of(i) < 2)
        key[x >> 2][x & 3] =
            fp8_to_bf16(raw[i][x >> 1], key_scale[y_of(i)], x & 1);
    };
    auto put_scores = [&](int y) KERNEL_LAMBDA {
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        lds_store<f32x4>(
            scores + h * kScoreBytes + (3 * (y ^ u) + y - 1) * 1024, S[h][y]);
      });
    };
    unroll<0, kKeyLead>([&](auto i) KERNEL_LAMBDA { read_key(i); });
    unroll<0, 4>([&](auto x) KERNEL_LAMBDA { convert_key(0, x); });
    unroll<0, kScoreSteps>([&](auto step) KERNEL_LAMBDA {
      constexpr int i = step;
      sched_fence();
      constexpr int y = y_of(i), p = p_of(i);
      constexpr int num_mfma = p < 2 ? 2 * HB : HB;
      const int per = (4 + HB - 1) / HB;
      if (p == 0)
        unroll<0, HB>([&](auto h) KERNEL_LAMBDA { S[h][y] = (f32x4)(0.f); });
      read_key(i + kKeyLead);
      // Finished scores leave the registers, except the wave's own (y = 0).
      if (i == 3) put_scores(2);
      if (i == 5) put_scores(3);
      if (i == 8) put_scores(1);
      if (i < kLoads) fetch(next, next_buf, i);
      if (i == kLoads) load_ids(after);
      unroll<0, num_mfma>([&](auto m) KERNEL_LAMBDA {
        const auto v = key[m / HB];
        const bf16x8 a = p == 2 ? __builtin_bit_cast(bf16x8, raw[i])
                                : concat(v[0], v[1], v[2], v[3]);
        S[m % HB][y] = mfma(a, Q[m % HB][2 * p + m / HB], S[m % HB][y]);
        sched_fence();
        unroll<0, 4>([&](auto x) KERNEL_LAMBDA {
          if (x / per != m % HB) return;
          if (p < 2 && m < HB)
            convert_key(i, x + 4);
          else
            convert_key(i + 1, x);
        });
        sched_fence();
      });
    });
    if (cur.last() && next.row < num_rows) load_query(next.row);

    i32x2 raw_value[16];
    bf16x2 value[2][4];
    auto read_value = [&](int i) KERNEL_LAMBDA {
      if (i < 16)
        raw_value[i] = __builtin_amdgcn_ds_read_tr8_b64_v2i32(
            lds_ptr<i32x2>(opaque_xor(buf + value_offset, (i >> 1) << 4) +
                           (i & 1) * 32 * kLatentDim));
    };
    auto convert_value = [&](int i, int x) KERNEL_LAMBDA {
      if (i < 16)
        value[i & 1][x] = fp8_to_bf16(raw_value[i][x >> 1], 1.f, x & 1);
    };
    workgroup_sync();

    // Weights of this wave's 16 keys.
    f32x4 A[HB];
    float tile_sum[HB];
    unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
      f32x4 z[3];
      unroll<1, 4>([&](auto y) KERNEL_LAMBDA {
        z[y - 1] =
            lds_load<f32x4>(scores + h * kScoreBytes + (3 * u + y - 1) * 1024);
      });
      A[h] = (S[h][0] + z[0] + z[1] + z[2]) * log2_scale;
      sched_fence();
    });
    if (left < kTile)
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        A[h] = mask_tail(A[h], left - 16 * u - 4 * g);
      });
    // The tile's largest score per head, over the lanes and the four waves.
    auto tile_max = [&](float* m) KERNEL_LAMBDA {
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        float v = fmaxf(fmaxf(fmaxf(A[h].x, A[h].y), fmaxf(A[h].z, A[h].w)),
                        kMinReference);
        v = fmaxf(v, from_lane(v, lane, 16));
        v = fmaxf(v, from_lane(v, lane, 32));
        if (g == 0) lds_store<float>(misc_at(wave, h), v);
      });
      workgroup_sync();
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        m[h] = kMinReference;
        unroll<0, 4>([&](auto y) KERNEL_LAMBDA {
          m[h] = fmaxf(m[h], lds_load<float>(misc_at(4 * group + y, h)));
        });
      });
      workgroup_sync();
    };
    if (cur.tile == 0) tile_max(reference);
    auto make_weights = [&]() KERNEL_LAMBDA {
      bool overflow = false;
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        const f32x2 e0 = {__builtin_amdgcn_exp2f(A[h].x - reference[h]),
                          __builtin_amdgcn_exp2f(A[h].y - reference[h])};
        const f32x2 e1 = {__builtin_amdgcn_exp2f(A[h].z - reference[h]),
                          __builtin_amdgcn_exp2f(A[h].w - reference[h])};
        const bf16x2 r0 = __builtin_convertvector(e0, bf16x2);
        const bf16x2 r1 = __builtin_convertvector(e1, bf16x2);
        const bf16x2 one = {(__bf16)1.f, (__bf16)1.f};
        // The sum is over the rounded weights, the ones the values get.
        tile_sum[h] = __builtin_amdgcn_fdot2_f32_bf16(
            r1, one, __builtin_amdgcn_fdot2_f32_bf16(r0, one, 0.f, false),
            false);
        overflow |= !(tile_sum[h] < 0x1p64f);
        lds_store<i32x2>(
            weights + h * kScoreBytes + 3 * u * 1024,
            (i32x2){__builtin_bit_cast(int, r0), __builtin_bit_cast(int, r1)});
      });
      if (__builtin_amdgcn_ballot_w64(overflow) != 0 && lane == 0)
        __atomic_fetch_max(lds_ptr<int>(rescale_flag), sequence,
                           __ATOMIC_RELAXED);
    };
    make_weights();
    workgroup_sync();
    if (__builtin_expect(lds_load<int>(rescale_flag) == sequence, 0)) {
      float m[HB];
      tile_max(m);
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        m[h] = fmaxf(m[h], reference[h]);
        const float alpha = __builtin_amdgcn_exp2f(reference[h] - m[h]);
        reference[h] = m[h];
        weight_sum[h] *= alpha;
        unroll<0, 8>([&](auto i) KERNEL_LAMBDA { O[h][i] *= alpha; });
      });
      make_weights();
      workgroup_sync();
    }
    unroll<0, HB>([&](auto h) KERNEL_LAMBDA { weight_sum[h] += tile_sum[h]; });

    // Weight times key scale 2^e, as an exponent add: products that would leave
    // the bf16 range become 0.
    bf16x8 P[HB][2];
    {
      float value_scale[16];
      i32x4 w[HB][2];
      unsigned exponent[8];
      unroll<0, 16>([&](auto x) KERNEL_LAMBDA {
        value_scale[x] =
            lds_load<float>(buf + kTile * (kLatentDim + 128) +
                            (16 * (x >> 2) + 4 * g + (x & 3)) * 16 + 4 * u);
      });
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        unroll<0, 2>([&](auto k) KERNEL_LAMBDA {
          const int src = weights + h * kScoreBytes + 6 * k * 1024;
          const i32x2 e0 = lds_load<i32x2>(src);
          const i32x2 e1 = lds_load<i32x2>(src + 3 * 1024);
          w[h][k] = (i32x4){e0.x, e0.y, e1.x, e1.y};
        });
      });
      unroll<0, 8>([&](auto x) KERNEL_LAMBDA {
        const unsigned s0 = __builtin_bit_cast(unsigned, value_scale[2 * x]);
        const unsigned s1 =
            __builtin_bit_cast(unsigned, value_scale[2 * x + 1]);
        exponent[x] = ((127u + kExpBias) << 7) * 0x10001u -
                      (s0 >> 16 | (s1 & 0xffff0000u));
      });
      unroll<0, kValLead>([&](auto i) KERNEL_LAMBDA { read_value(i); });
      unroll<0, 4>([&](auto x) KERNEL_LAMBDA { convert_value(0, x); });
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        unroll<0, 2>([&](auto k) KERNEL_LAMBDA {
          bf16x2 z[4];
          unroll<0, 4>([&](auto x) KERNEL_LAMBDA {
            // Opaque per word: LLVM otherwise takes word 0 for all four.
            int e = w[h][k][x.value];
            asm("" : "+v"(e));
            z[x] = __builtin_bit_cast(
                bf16x2, __builtin_elementwise_sub_sat(
                            __builtin_bit_cast(u16x2, e),
                            __builtin_bit_cast(u16x2, exponent[4 * k + x])));
          });
          P[h][k] = concat(z[0], z[1], z[2], z[3]);
        });
      });
    }

    // Values: O lane (head t, g) holds latents 128u + 16d + 4g + [0, 4).
    unroll<0, 16>([&](auto i) KERNEL_LAMBDA {
      sched_fence();
      read_value(i + kValLead);
      const auto v = value[i & 1];
      const bf16x8 a = concat(v[0], v[1], v[2], v[3]);
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        O[h][i >> 1] = mfma(a, P[h][i & 1], O[h][i >> 1]);
        sched_fence();
        unroll<h * 2, 4>([&](auto x) KERNEL_LAMBDA {
          if constexpr (x < h * 2 + 2 || h == HB - 1) convert_value(i + 1, x);
        });
        sched_fence();
      });
    });

    if (cur.last()) {
      // Every wave is done with this tile, so its LDS transposes the rows of O
      // into full cache lines.
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        weight_sum[h] += from_lane(weight_sum[h], lane, 16);
        weight_sum[h] += from_lane(weight_sum[h], lane, 32);
        if (g == 0) lds_store<float>(misc_at(wave, h), weight_sum[h]);
      });
      workgroup_sync();
      const int l = opaque(lane), t = l & 15, g = l >> 4;
      const int by_head = buf + wave * 4096 + t * 256 + 8 * g;
      const int by_lane = buf + wave * 4096 + l * 16;
      char* head = out + cur.row * o_row + (group * HB * 16 + g) * o_head +
                   256 * u + 16 * t;
      unroll<0, HB>([&](auto h) KERNEL_LAMBDA {
        float sum = 0.f;
        unroll<0, 4>([&](auto y) KERNEL_LAMBDA {
          sum += lds_load<float>(misc_at(4 * group + y, h));
        });
        // A row without keys read row 0, whose latents may be NaN.
        const bool empty = sum == 0.f;
        const float inv = (float)(1ll << kExpBias) / sum;
        unroll<0, 8>([&](auto d) KERNEL_LAMBDA {
          lds_store<i32x2>(
              by_head + 32 * d,
              __builtin_bit_cast(
                  i32x2, __builtin_convertvector(
                             empty ? (f32x4)(0.f) : O[h][d] * inv, bf16x4)));
          O[h][d] = opaque_zero();
          sched_fence();
        });
        weight_sum[h] = 0.f;
        i32x4 y[4];
        unroll<0, 4>([&](auto n) KERNEL_LAMBDA {
          y[n] = lds_load<i32x4>(by_lane + n * 1024);
        });
        unroll<0, 4>([&](auto n) KERNEL_LAMBDA {
          *(i32x4*)(head + (16 * h + 4 * n) * o_head) = y[n];
        });
      });
      if (next.row >= num_rows) break;
    }
    cur = next;
    next = after;
    after = next_tile(after);
    buf = next_buf;
    sequence++;
  }
  wait_dma();  // the last fetch still writes LDS
}
  #undef KERNEL_FN
  #undef KERNEL_LAMBDA
#endif

}  // namespace

void kimi_sparse_mla_prefill(torch::stable::Tensor const& q,
                             torch::stable::Tensor const& kv,
                             torch::stable::Tensor const& indptr,
                             torch::stable::Tensor const& indices,
                             torch::stable::Tensor& out, double scale) {
  using torch::headeronly::ScalarType;

  STD_TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads &&
                      q.size(2) == kLatentDim + kRopeDim &&
                      q.scalar_type() == ScalarType::BFloat16,
                  "sparse_mla_prefill: q must be bf16 [rows, 96, 576]");
  int64_t const num_rows = q.size(0);
  STD_TORCH_CHECK(out.dim() == 3 && out.size(0) == num_rows &&
                      out.size(1) == kHeads && out.size(2) == kLatentDim &&
                      out.scalar_type() == ScalarType::BFloat16,
                  "sparse_mla_prefill: out must be bf16 [rows, 96, 512]");
  STD_TORCH_CHECK(kv.element_size() == 1 && kv.size(-1) == kRecordBytes &&
                      kv.numel() > 0 && kv.is_contiguous(),
                  "sparse_mla_prefill: kv must be contiguous 656-byte rows");
  STD_TORCH_CHECK(
      indptr.scalar_type() == ScalarType::Int &&
          indices.scalar_type() == ScalarType::Int && indptr.is_contiguous() &&
          indices.is_contiguous() && indptr.numel() == num_rows + 1,
      "sparse_mla_prefill: indptr [rows + 1] and indices must be int32");
  // The kernel reads and writes 16 bytes at a time.
  auto const aligned = [](torch::stable::Tensor const& x) {
    return reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
           x.stride(0) % 8 == 0 && x.stride(1) % 8 == 0 && x.stride(2) == 1;
  };
  STD_TORCH_CHECK(
      aligned(q) && aligned(out) &&
          reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0,
      "sparse_mla_prefill: q, kv and out rows must be 16-byte aligned");
  if (num_rows == 0) return;

  torch::stable::accelerator::DeviceGuard const device_guard(
      q.get_device_index());
  hipStream_t const stream = get_current_cuda_stream(q.get_device_index());
  // One workgroup fills a CU; it walks every grid-th row.
  dim3 const grid(static_cast<unsigned>(
      std::min<int64_t>(num_rows, get_device_prop()->multiProcessorCount)));
  constexpr double kLog2E = 1.4426950408889634;
  hipLaunchKernelGGL(sparse_mla_prefill_kernel, grid, dim3(kWaves * 64), 0,
                     stream, static_cast<const char*>(q.data_ptr()),
                     static_cast<const char*>(kv.data_ptr()),
                     static_cast<const int*>(indices.data_ptr()),
                     static_cast<const int*>(indptr.data_ptr()),
                     static_cast<char*>(out.data_ptr()), q.stride(0) * 2,
                     q.stride(1) * 2, out.stride(0) * 2, out.stride(1) * 2,
                     static_cast<float>(scale * kLog2E),
                     static_cast<int>(num_rows));
  hipError_t const error = hipGetLastError();
  STD_TORCH_CHECK(error == hipSuccess, "sparse_mla_prefill launch failed: ",
                  hipGetErrorString(error));
}
