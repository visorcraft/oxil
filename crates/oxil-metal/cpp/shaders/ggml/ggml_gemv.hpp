#pragma once

#include "ggml_fast16.hpp"

#include <string>

namespace oxil::metal {

// High-throughput model-agnostic GGML decode GEMV (`T=1`, `T=2..15`) and split `T=1` / `T=2..4`
// contiguous-chunk `lm_head_argmax` kernels built on `ggml_fast16.hpp`:
// - `16 weights/lane`, `TG=256` (`8 SGs`), compact `half4` SRAM LUTs (`0 B` const cache for IQ2_S),
//   128B `tg_sxor[16]` sign-XOR, 1-cycle `popcount` signs, full FP32 mixed-precision FMA accumulation.
// - Compile-time `<TC>` (`2, 3, 4`) streaming `4-row x TC-token` micro-tiles with `#pragma unroll`
//   constant array indices -> ZERO Metal local-array stack spills across `T=1, 2, 3, 4`!
inline std::string build_ggml_gemv_source(int fixed_type = -1) {
  std::string src = build_ggml_fast16_source(fixed_type, /*compact_iq2s=*/false);
  src += R"(
// Transposes `[4, K]` BF16 -> `[K, 4]` clamped FP16 (`half4`) in ~2 us for L1-resident T=4 GEMV.
kernel void oxil_ggml_transpose_x4(
    const device ushort* x [[buffer(0)]],
    device half4* xt [[buffer(1)]],
    constant uint& K [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= K) return;
  const float4 v = float4(
      m5_bf16_ld(x[tid]),
      m5_bf16_ld(x[K + tid]),
      m5_bf16_ld(x[2u * K + tid]),
      m5_bf16_ld(x[3u * K + tid]));
  xt[tid] = half4(metal::clamp(v, -65504.0f, 65504.0f));
}

struct GgmlLinearParams {
  uint T;
  uint N;
  uint K;
  uint ggml_type;
  uint apply_relu2;
  uint out_f32;
  float clamp_scale;
  float inv_clamp_scale;
};

inline void ggml_store_y(device uint8_t* y, ulong idx, float v, constant GgmlLinearParams& p) {
  if (p.apply_relu2 != 0u) {
    v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
  }
  if (p.out_f32 != 0u) {
    reinterpret_cast<device float*>(y)[idx] = v;
  } else {
    reinterpret_cast<device ushort*>(y)[idx] = m5_bf16_st(v);
  }
}

// High-occupancy T=1 decode GEMV (`TG=256`, `8 SGs`):
// - `Q4_K`: `8 rows/SG` (`64 rows/TG`, 0 B SRAM -> `217+ GB/s`)
// - All other non-TQ1G types: `4 rows/SG` (`32 rows/TG` -> `187-250 GB/s` IQ3_S, `317 GB/s` Q8_0!)
kernel void oxil_ggml_gemv(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_F16_SETUP_LUT(tid, 256u);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);

#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 12
  const uint r0 = tgp * 64u + sg * 8u;
  if (r0 >= p.N) return;
  const uint nr = min(8u, p.N - r0);
  const device uint8_t* base = w + ulong(r0) * row_b;
  const uint n_sb = p.K >> 8u;
  const uint l16 = lane & 15u;
  float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
    const GgmlX16 xv = ggml_load_x16_sb(x, sb, l16);
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const device uint8_t* wr = base + ulong(min(r, nr - 1u)) * row_b;
      a[r] += ggml_fast_dot16_sb(wr, sb, l16, xv, tg_lut, tg_sxor);
    }
  }
#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    if (r < nr) {
      const float v = simd_sum(a[r]);
      if (lane == 0u) ggml_store_y(y, ulong(r0 + r), v, p);
    }
  }
#else
  const uint r0 = tgp * 32u + sg * 4u;
  if (r0 >= p.N) return;
  const uint nr = min(4u, p.N - r0);
  const device uint8_t* w0 = w + ulong(r0) * row_b;
  const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL);
  const device uint8_t* w2 = w0 + ((nr > 2u) ? (2ULL * row_b) : 0ULL);
  const device uint8_t* w3 = w0 + ((nr > 3u) ? (3ULL * row_b) : 0ULL);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

#if OXIL_F16_IS_SB256
  const uint n_sb = p.K >> 8u;
  const uint l16 = lane & 15u;
  for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
    const GgmlX16 xv = ggml_load_x16_sb(x, sb, l16);
    a0 += ggml_fast_dot16_sb(w0, sb, l16, xv, tg_lut, tg_sxor);
    a1 += ggml_fast_dot16_sb(w1, sb, l16, xv, tg_lut, tg_sxor);
    a2 += ggml_fast_dot16_sb(w2, sb, l16, xv, tg_lut, tg_sxor);
    a3 += ggml_fast_dot16_sb(w3, sb, l16, xv, tg_lut, tg_sxor);
  }
#else
  const uint n_b32 = p.K >> 5u;
  const uint hi16 = lane & 1u;
  for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
    const GgmlX16 xv = ggml_load_x16_b32(x, b32, hi16);
    a0 += ggml_fast_dot16_b32(w0, b32, hi16, xv, tg_lut);
    a1 += ggml_fast_dot16_b32(w1, b32, hi16, xv, tg_lut);
    a2 += ggml_fast_dot16_b32(w2, b32, hi16, xv, tg_lut);
    a3 += ggml_fast_dot16_b32(w3, b32, hi16, xv, tg_lut);
  }
#endif

  a0 = simd_sum(a0);
  if (nr > 1u) a1 = simd_sum(a1);
  if (nr > 2u) a2 = simd_sum(a2);
  if (nr > 3u) a3 = simd_sum(a3);
  if (lane == 0u) {
    ggml_store_y(y, ulong(r0), a0, p);
    if (nr > 1u) ggml_store_y(y, ulong(r0 + 1u), a1, p);
    if (nr > 2u) ggml_store_y(y, ulong(r0 + 2u), a2, p);
    if (nr > 3u) ggml_store_y(y, ulong(r0 + 3u), a3, p);
  }
#endif
}

// Fine-grained 1-row/SG GGML GEMV (`4 rows/TG`, `TG=128`) for narrow projections (`N < 256`).
kernel void oxil_ggml_gemv_r1(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_F16_SETUP_LUT(tid, 128u);
  const uint row = tgp * 4u + sg;
  if (row >= p.N) return;
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const device uint8_t* w_row = w + ulong(row) * row_b;
  float acc = 0.0f;
#if OXIL_F16_IS_SB256
  const uint n_sb = p.K >> 8u;
  const uint l16 = lane & 15u;
  for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
    acc += ggml_fast_dot16_sb(w_row, sb, l16, ggml_load_x16_sb(x, sb, l16), tg_lut, tg_sxor);
  }
#else
  const uint n_b32 = p.K >> 5u;
  const uint hi16 = lane & 1u;
  for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
    acc += ggml_fast_dot16_b32(w_row, b32, hi16, ggml_load_x16_b32(x, b32, hi16), tg_lut);
  }
#endif
  acc = simd_sum(acc);
  if (lane == 0u) ggml_store_y(y, ulong(row), acc, p);
}

// Compile-time `<TC>` zero-spill body for `oxil_ggml_gemv_t4` (`TC in {1, 2, 3, 4}`).
template <uint TC>
inline void ggml_gemv_t4_eval(
    const device ushort* x_base, ulong ks,
    const device uint8_t* w0, const device uint8_t* w1,
    const device uint8_t* w2, const device uint8_t* w3,
    device uint8_t* y, constant GgmlLinearParams& p,
    uint r0, uint nr, uint t0, uint lane,
    OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor) {
#if OXIL_F16_HAS_STREAM_T4
  if (TC >= 2u) {
    float4 a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if OXIL_F16_IS_SB256
    const uint n_sb = p.K >> 8u;
    const uint l16 = lane & 15u;
    for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
      ggml_stream_4rows<TC>(w0, w1, w2, w3, sb, l16, x_base, ks, tg_lut, tg_sxor, a);
    }
#else
    const uint n_b32 = p.K >> 5u;
    const uint hi16 = lane & 1u;
    for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
      ggml_stream_4rows<TC>(w0, w1, w2, w3, b32, hi16, x_base, ks, tg_lut, tg_sxor, a);
    }
#endif
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      if (r < nr) {
        const float v0 = simd_sum(a[r].x);
        const float v1 = simd_sum(a[r].y);
        const float v2 = (TC > 2u) ? simd_sum(a[r].z) : 0.0f;
        const float v3 = (TC > 3u) ? simd_sum(a[r].w) : 0.0f;
        if (lane == 0u) {
          ggml_store_y(y, ulong(t0) * ulong(p.N) + ulong(r0 + r), v0, p);
          ggml_store_y(y, ulong(t0 + 1u) * ulong(p.N) + ulong(r0 + r), v1, p);
          if (TC > 2u) ggml_store_y(y, ulong(t0 + 2u) * ulong(p.N) + ulong(r0 + r), v2, p);
          if (TC > 3u) ggml_store_y(y, ulong(t0 + 3u) * ulong(p.N) + ulong(r0 + r), v3, p);
        }
      }
    }
    return;
  }
#endif
  float a[4][TC];
#pragma unroll
  for (uint r = 0u; r < 4u; ++r)
#pragma unroll
    for (uint ti = 0u; ti < TC; ++ti) a[r][ti] = 0.0f;
#pragma unroll
  for (uint ti = 0u; ti < TC; ++ti) {
    const device ushort* xt = x_base + ulong(ti) * ks;
#if OXIL_F16_IS_SB256
    const uint n_sb = p.K >> 8u;
    const uint l16 = lane & 15u;
    for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
      const GgmlX16 xv = ggml_load_x16_sb(xt, sb, l16);
      a[0][ti] += ggml_fast_dot16_sb(w0, sb, l16, xv, tg_lut, tg_sxor);
      a[1][ti] += ggml_fast_dot16_sb(w1, sb, l16, xv, tg_lut, tg_sxor);
      a[2][ti] += ggml_fast_dot16_sb(w2, sb, l16, xv, tg_lut, tg_sxor);
      a[3][ti] += ggml_fast_dot16_sb(w3, sb, l16, xv, tg_lut, tg_sxor);
    }
#else
    const uint n_b32 = p.K >> 5u;
    const uint hi16 = lane & 1u;
    for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
      const GgmlX16 xv = ggml_load_x16_b32(xt, b32, hi16);
      a[0][ti] += ggml_fast_dot16_b32(w0, b32, hi16, xv, tg_lut);
      a[1][ti] += ggml_fast_dot16_b32(w1, b32, hi16, xv, tg_lut);
      a[2][ti] += ggml_fast_dot16_b32(w2, b32, hi16, xv, tg_lut);
      a[3][ti] += ggml_fast_dot16_b32(w3, b32, hi16, xv, tg_lut);
    }
#endif
  }
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    if (r < nr) {
#pragma unroll
      for (uint ti = 0u; ti < TC; ++ti) {
        const float sv = simd_sum(a[r][ti]);
        if (lane == 0u) ggml_store_y(y, ulong(t0 + ti) * ulong(p.N) + ulong(r0 + r), sv, p);
      }
    }
  }
}

// Streaming zero-spill 4-row x TC-token GGML multi-token GEMV (`32 rows/TG`, `TG=256`).
// Grid: {ceil(N / 32), ceil(T / 4), 1}, TG: {256, 1, 1}.
kernel void oxil_ggml_gemv_t4(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_F16_SETUP_LUT(tid, 256u);
  const uint r0 = tgp.x * 32u + sg * 4u;
  const uint t0 = tgp.y * 4u;
  if (r0 >= p.N || t0 >= p.T) return;
  const uint nr = min(4u, p.N - r0);
  const uint tc = min(4u, p.T - t0);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const ulong ks = ulong(p.K);
  const device ushort* x_base = x + ulong(t0) * ks;
  const device uint8_t* w0 = w + ulong(r0) * row_b;
  const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL);
  const device uint8_t* w2 = w0 + ((nr > 2u) ? (2ULL * row_b) : 0ULL);
  const device uint8_t* w3 = w0 + ((nr > 3u) ? (3ULL * row_b) : 0ULL);

  if (tc == 4u) {
    ggml_gemv_t4_eval<4u>(x_base, ks, w0, w1, w2, w3, y, p, r0, nr, t0, lane, tg_lut, tg_sxor);
  } else if (tc == 3u) {
    ggml_gemv_t4_eval<3u>(x_base, ks, w0, w1, w2, w3, y, p, r0, nr, t0, lane, tg_lut, tg_sxor);
  } else if (tc == 2u) {
    ggml_gemv_t4_eval<2u>(x_base, ks, w0, w1, w2, w3, y, p, r0, nr, t0, lane, tg_lut, tg_sxor);
  } else {
    ggml_gemv_t4_eval<1u>(x_base, ks, w0, w1, w2, w3, y, p, r0, nr, t0, lane, tg_lut, tg_sxor);
  }
}

struct GgmlLmHeadArgmaxParams {
  uint T;
  uint V;
  uint K;
  uint n_blocks;
  uint ggml_type;
  uint pad0;
};

// Dedicated T=1 full-bandwidth GGML `lm_head` + Stage-1 argmax (`TG=256`, `8 SGs x 4 rows = 32/step`).
// Grid: {n_blocks, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_ggml_lm_head_argmax_t1(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device float* blk_vals [[buffer(2)]],
    device uint* blk_idxs [[buffer(3)]],
    constant GgmlLmHeadArgmaxParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_F16_SETUP_LUT(tid, 256u);

  const uint chunk = ((p.V + p.n_blocks - 1u) / p.n_blocks + 31u) & ~31u;
  const uint v_begin = tgp * chunk;
  const uint v_end = min(p.V, v_begin + chunk);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  float best_v = -INFINITY;
  uint best_i = 0u;

  for (uint v0 = v_begin + sg * 4u; v0 < v_end; v0 += 32u) {
    const uint nr = min(4u, v_end - v0);
    const device uint8_t* w0 = w + ulong(v0) * row_b;
    const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL);
    const device uint8_t* w2 = w0 + ((nr > 2u) ? (2ULL * row_b) : 0ULL);
    const device uint8_t* w3 = w0 + ((nr > 3u) ? (3ULL * row_b) : 0ULL);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if OXIL_F16_IS_SB256
    const uint n_sb = p.K >> 8u;
    const uint l16 = lane & 15u;
    for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
      const GgmlX16 xv = ggml_load_x16_sb(x, sb, l16);
      a0 += ggml_fast_dot16_sb(w0, sb, l16, xv, tg_lut, tg_sxor);
      a1 += ggml_fast_dot16_sb(w1, sb, l16, xv, tg_lut, tg_sxor);
      a2 += ggml_fast_dot16_sb(w2, sb, l16, xv, tg_lut, tg_sxor);
      a3 += ggml_fast_dot16_sb(w3, sb, l16, xv, tg_lut, tg_sxor);
    }
#else
    const uint n_b32 = p.K >> 5u;
    const uint hi16 = lane & 1u;
    for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
      const GgmlX16 xv = ggml_load_x16_b32(x, b32, hi16);
      a0 += ggml_fast_dot16_b32(w0, b32, hi16, xv, tg_lut);
      a1 += ggml_fast_dot16_b32(w1, b32, hi16, xv, tg_lut);
      a2 += ggml_fast_dot16_b32(w2, b32, hi16, xv, tg_lut);
      a3 += ggml_fast_dot16_b32(w3, b32, hi16, xv, tg_lut);
    }
#endif
    a0 = simd_sum(a0);
    if (nr > 1u) a1 = simd_sum(a1);
    if (nr > 2u) a2 = simd_sum(a2);
    if (nr > 3u) a3 = simd_sum(a3);
    if (lane == 0u) {
      if (a0 > best_v || (a0 == best_v && v0 < best_i)) { best_v = a0; best_i = v0; }
      if (nr > 1u && (a1 > best_v || (a1 == best_v && v0 + 1u < best_i))) { best_v = a1; best_i = v0 + 1u; }
      if (nr > 2u && (a2 > best_v || (a2 == best_v && v0 + 2u < best_i))) { best_v = a2; best_i = v0 + 2u; }
      if (nr > 3u && (a3 > best_v || (a3 == best_v && v0 + 3u < best_i))) { best_v = a3; best_i = v0 + 3u; }
    }
  }

  threadgroup float sh_v[8];
  threadgroup uint sh_i[8];
  if (lane == 0u) { sh_v[sg] = best_v; sh_i[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float bv = sh_v[0]; uint bi = sh_i[0];
    for (uint s = 1u; s < 8u; ++s) {
      if (sh_v[s] > bv || (sh_v[s] == bv && sh_i[s] < bi)) { bv = sh_v[s]; bi = sh_i[s]; }
    }
    blk_vals[tgp] = bv;
    blk_idxs[tgp] = bi;
  }
}

// Compile-time `<TC>` zero-spill body for `oxil_ggml_lm_head_argmax_t4` (`TC in {2, 3, 4}`).
template <uint TC>
inline void ggml_lm_head_t4_eval(
    const device ushort* x, const device uint8_t* w,
    constant GgmlLmHeadArgmaxParams& p,
    uint v_begin, uint v_end, ulong row_b, ulong ks, uint sg, uint lane,
    OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor,
    thread float (&best_v)[4], thread uint (&best_i)[4]) {
  for (uint v0 = v_begin + sg * 4u; v0 < v_end; v0 += 32u) {
    const uint nr = min(4u, v_end - v0);
    const device uint8_t* w0 = w + ulong(v0) * row_b;
    const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL);
    const device uint8_t* w2 = w0 + ((nr > 2u) ? (2ULL * row_b) : 0ULL);
    const device uint8_t* w3 = w0 + ((nr > 3u) ? (3ULL * row_b) : 0ULL);
#if OXIL_F16_HAS_STREAM_T4
    float4 a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if OXIL_F16_IS_SB256
    const uint n_sb = p.K >> 8u;
    const uint l16 = lane & 15u;
    for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
      ggml_stream_4rows<TC>(w0, w1, w2, w3, sb, l16, x, ks, tg_lut, tg_sxor, a);
    }
#else
    const uint n_b32 = p.K >> 5u;
    const uint hi16 = lane & 1u;
    for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
      ggml_stream_4rows<TC>(w0, w1, w2, w3, b32, hi16, x, ks, tg_lut, tg_sxor, a);
    }
#endif
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      if (r < nr) {
        const float sv[4] = {
            simd_sum(a[r].x), simd_sum(a[r].y),
            (TC > 2u) ? simd_sum(a[r].z) : -INFINITY,
            (TC > 3u) ? simd_sum(a[r].w) : -INFINITY};
        if (lane == 0u) {
#pragma unroll
          for (uint ti = 0u; ti < TC; ++ti) {
            if (sv[ti] > best_v[ti] || (sv[ti] == best_v[ti] && v0 + r < best_i[ti])) {
              best_v[ti] = sv[ti]; best_i[ti] = v0 + r;
            }
          }
        }
      }
    }
#else
    float a[4][TC];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r)
#pragma unroll
      for (uint ti = 0u; ti < TC; ++ti) a[r][ti] = 0.0f;
#pragma unroll
    for (uint ti = 0u; ti < TC; ++ti) {
      const device ushort* xt = x + ulong(ti) * ks;
#if OXIL_F16_IS_SB256
      const uint n_sb = p.K >> 8u;
      const uint l16 = lane & 15u;
      for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
        const GgmlX16 xv = ggml_load_x16_sb(xt, sb, l16);
        a[0][ti] += ggml_fast_dot16_sb(w0, sb, l16, xv, tg_lut, tg_sxor);
        a[1][ti] += ggml_fast_dot16_sb(w1, sb, l16, xv, tg_lut, tg_sxor);
        a[2][ti] += ggml_fast_dot16_sb(w2, sb, l16, xv, tg_lut, tg_sxor);
        a[3][ti] += ggml_fast_dot16_sb(w3, sb, l16, xv, tg_lut, tg_sxor);
      }
#else
      const uint n_b32 = p.K >> 5u;
      const uint hi16 = lane & 1u;
      for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
        const GgmlX16 xv = ggml_load_x16_b32(xt, b32, hi16);
        a[0][ti] += ggml_fast_dot16_b32(w0, b32, hi16, xv, tg_lut);
        a[1][ti] += ggml_fast_dot16_b32(w1, b32, hi16, xv, tg_lut);
        a[2][ti] += ggml_fast_dot16_b32(w2, b32, hi16, xv, tg_lut);
        a[3][ti] += ggml_fast_dot16_b32(w3, b32, hi16, xv, tg_lut);
      }
#endif
    }
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      if (r < nr) {
#pragma unroll
        for (uint ti = 0u; ti < TC; ++ti) {
          const float sv = simd_sum(a[r][ti]);
          if (lane == 0u && (sv > best_v[ti] || (sv == best_v[ti] && v0 + r < best_i[ti]))) {
            best_v[ti] = sv; best_i[ti] = v0 + r;
          }
        }
      }
    }
#endif
  }
}

// Dedicated T=2..4 zero-spill contiguous-chunk GGML `lm_head` + Stage-1 argmax (`TG=256`).
// Grid: {n_blocks, 1, 1}, TG: {256, 1, 1}.
kernel void oxil_ggml_lm_head_argmax_t4(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device float* blk_vals [[buffer(2)]],
    device uint* blk_idxs [[buffer(3)]],
    constant GgmlLmHeadArgmaxParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_F16_SETUP_LUT(tid, 256u);

  const uint T = min(p.T, 4u);
  const uint chunk = ((p.V + p.n_blocks - 1u) / p.n_blocks + 31u) & ~31u;
  const uint v_begin = tgp * chunk;
  const uint v_end = min(p.V, v_begin + chunk);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const ulong ks = ulong(p.K);
  float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint best_i[4] = {0u, 0u, 0u, 0u};

  if (T == 4u) {
    ggml_lm_head_t4_eval<4u>(x, w, p, v_begin, v_end, row_b, ks, sg, lane, tg_lut, tg_sxor, best_v, best_i);
  } else if (T == 3u) {
    ggml_lm_head_t4_eval<3u>(x, w, p, v_begin, v_end, row_b, ks, sg, lane, tg_lut, tg_sxor, best_v, best_i);
  } else {
    ggml_lm_head_t4_eval<2u>(x, w, p, v_begin, v_end, row_b, ks, sg, lane, tg_lut, tg_sxor, best_v, best_i);
  }

  threadgroup float sh_v[4][8];
  threadgroup uint sh_i[4][8];
  if (lane == 0u) {
#pragma unroll
    for (uint ti = 0u; ti < 4u; ++ti) {
      sh_v[ti][sg] = best_v[ti];
      sh_i[ti][sg] = best_i[ti];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < T) {
    float bv = sh_v[tid][0];
    uint bi = sh_i[tid][0];
    for (uint s = 1u; s < 8u; ++s) {
      if (sh_v[tid][s] > bv || (sh_v[tid][s] == bv && sh_i[tid][s] < bi)) {
        bv = sh_v[tid][s];
        bi = sh_i[tid][s];
      }
    }
    const ulong idx = ulong(tid) * ulong(p.n_blocks) + ulong(tgp);
    blk_vals[idx] = bv;
    blk_idxs[idx] = bi;
  }
}

#if OXIL_F16_HAS_STREAM_T4
// Dedicated single-path `T == 4` pre-transposed `XT_h16` GEMV (`32 rows/TG`, `TG=256`, full FP32!).
kernel void oxil_ggml_gemv_t4_xt(
    const device half4* xt [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_F16_SETUP_LUT(tid, 256u);
  const uint r0 = tgp * 32u + sg * 4u;
  if (r0 >= p.N) return;
  const uint nr = min(4u, p.N - r0);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const device uint8_t* w0 = w + ulong(r0) * row_b;
  const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL);
  const device uint8_t* w2 = w0 + ((nr > 2u) ? (2ULL * row_b) : 0ULL);
  const device uint8_t* w3 = w0 + ((nr > 3u) ? (3ULL * row_b) : 0ULL);
  float4 a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if OXIL_F16_IS_SB256
  const uint n_sb = p.K >> 8u;
  const uint l16 = lane & 15u;
  for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
    ggml_stream_4rows_xt(w0, w1, w2, w3, sb, l16, xt, tg_lut, tg_sxor, a);
  }
#else
  const uint n_b32 = p.K >> 5u;
  const uint hi16 = lane & 1u;
  for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
    ggml_stream_4rows_xt(w0, w1, w2, w3, b32, hi16, xt, tg_lut, tg_sxor, a);
  }
#endif
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    if (r < nr) {
      const float v0 = simd_sum(a[r].x), v1 = simd_sum(a[r].y);
      const float v2 = simd_sum(a[r].z), v3 = simd_sum(a[r].w);
      if (lane == 0u) {
        ggml_store_y(y, 0ULL * ulong(p.N) + ulong(r0 + r), v0, p);
        ggml_store_y(y, 1ULL * ulong(p.N) + ulong(r0 + r), v1, p);
        ggml_store_y(y, 2ULL * ulong(p.N) + ulong(r0 + r), v2, p);
        ggml_store_y(y, 3ULL * ulong(p.N) + ulong(r0 + r), v3, p);
      }
    }
  }
}

// Dedicated single-path `T == 4` pre-transposed `XT_h16` `lm_head` + Stage-1 argmax (`2.49 ms`!).
kernel void oxil_ggml_lm_head_argmax_t4_xt(
    const device half4* xt [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device float* blk_vals [[buffer(2)]],
    device uint* blk_idxs [[buffer(3)]],
    constant GgmlLmHeadArgmaxParams& p [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_F16_SETUP_LUT(tid, 256u);
  const uint chunk = ((p.V + p.n_blocks - 1u) / p.n_blocks + 31u) & ~31u;
  const uint v_begin = tgp * chunk;
  const uint v_end = min(p.V, v_begin + chunk);
  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  // Keep running per-SG argmax in threadgroup SRAM (not registers!) so the inner `sb` loop
  // keeps minimum register pressure and full multi-TG/CU occupancy (`2.5 ms` on 262K vocab!).
  threadgroup float sh_v[4][8];
  threadgroup uint sh_i[4][8];
  if (lane == 0u) {
#pragma unroll
    for (uint ti = 0u; ti < 4u; ++ti) { sh_v[ti][sg] = -INFINITY; sh_i[ti][sg] = 0u; }
  }

  for (uint v0 = v_begin + sg * 4u; v0 < v_end; v0 += 32u) {
    const uint nr = min(4u, v_end - v0);
    const device uint8_t* w0 = w + ulong(v0) * row_b;
    const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL);
    const device uint8_t* w2 = w0 + ((nr > 2u) ? (2ULL * row_b) : 0ULL);
    const device uint8_t* w3 = w0 + ((nr > 3u) ? (3ULL * row_b) : 0ULL);
    float4 a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if OXIL_F16_IS_SB256
    const uint n_sb = p.K >> 8u;
    const uint l16 = lane & 15u;
    for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
      ggml_stream_4rows_xt(w0, w1, w2, w3, sb, l16, xt, tg_lut, tg_sxor, a);
    }
#else
    const uint n_b32 = p.K >> 5u;
    const uint hi16 = lane & 1u;
    for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
      ggml_stream_4rows_xt(w0, w1, w2, w3, b32, hi16, xt, tg_lut, tg_sxor, a);
    }
#endif
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      if (r < nr) {
        const float sv[4] = {simd_sum(a[r].x), simd_sum(a[r].y), simd_sum(a[r].z), simd_sum(a[r].w)};
        if (lane == 0u) {
#pragma unroll
          for (uint ti = 0u; ti < 4u; ++ti) {
            const float bv = sh_v[ti][sg];
            const uint bi = sh_i[ti][sg];
            if (sv[ti] > bv || (sv[ti] == bv && v0 + r < bi)) {
              sh_v[ti][sg] = sv[ti]; sh_i[ti][sg] = v0 + r;
            }
          }
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 4u) {
    float bv = sh_v[tid][0]; uint bi = sh_i[tid][0];
    for (uint s = 1u; s < 8u; ++s) {
      if (sh_v[tid][s] > bv || (sh_v[tid][s] == bv && sh_i[tid][s] < bi)) { bv = sh_v[tid][s]; bi = sh_i[tid][s]; }
    }
    const ulong idx = ulong(tid) * ulong(p.n_blocks) + ulong(tgp);
    blk_vals[idx] = bv; blk_idxs[idx] = bi;
  }
}
#endif  // OXIL_F16_HAS_STREAM_T4
)";
  if (fixed_type == 144) {
    src += build_ggml_gemv_tq1g_kernel_source();
  }
  return src;
}

}  // namespace oxil::metal
