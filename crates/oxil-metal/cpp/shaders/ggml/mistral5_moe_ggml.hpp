#pragma once

#include "ggml_fast16.hpp"
#include "mistral5_moe_ggml_grp.hpp"

#include <string>

namespace oxil::metal {

namespace detail {

inline std::string ggml_moe_common_structs() {
  return R"(
struct M5MoeGrpParams {
  uint T;
  uint top_k;          // 8..10
  uint latent_dim;     // 768
  uint inter_dim;      // 4096
  float clamp_scale;   // 16.0
  float inv_clamp;     // 1/16.0
  uint num_experts;    // 512
  uint tile_bm;        // 32
};

struct M5GgmlExpertPtrs {
  uint64_t w1;
  uint64_t w2;
  uint w1_type;
  uint w2_type;
};
)";
}

}  // namespace detail

// Four specialized zero-copy GGML MoE decode/dedup kernels (`w1`, `w2_par`, `w1_dedup`, `w2_dedup`):
// - Direct `oxil_m5_moe_w1_ggml`: Half-SIMD `16-lane` (`TG=256`, `128 rows/TG`), zero idle lanes
//   for `K=768` (`3` SBs / `24` b32 blocks), `0 B` const-cache IQ2_S LUT (`1.84x` faster!).
// - Direct `oxil_m5_moe_w2_ggml_par`: `TG=256`, `32 rows/TG` (`8 SGs x 4 rows`, `4x` fewer LUT copies).
// - `w1_dedup` / `w2_dedup`: `TG=128` (`32`/`8` rows/TG) with `InReg4x4_f32` for `T >= 5` / HYPREX.
inline std::string build_mistral5_moe_ggml_decode_source(int fixed_type = -1) {
  std::string src = build_ggml_fast16_source(fixed_type, /*compact_iq2s=*/true);
  src += detail::ggml_moe_common_structs();
  src += R"(
inline float m5_half_simd_sum(float v) {
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 2u);
  v += simd_shuffle_xor(v, 1u);
  return v;
}

inline void m5_ggml_w1_halfsimd_8(
    const device uint8_t* base, ulong row_b, const device ushort* x, device ushort* mid_row_out,
    uint r_base, uint inter_dim, uint latent_dim, float clamp_scale, float inv_clamp,
    uint l16, OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor) {
  (void)tg_lut; (void)tg_sxor;
#if OXIL_F16_IS_SB256
  const uint n_sb = latent_dim >> 8u;
  if (n_sb == 3u) {
    const GgmlX16 x0 = ggml_load_x16_sb(x, 0u, l16);
    const GgmlX16 x1 = ggml_load_x16_sb(x, 1u, l16);
    const GgmlX16 x2 = ggml_load_x16_sb(x, 2u, l16);
    for (uint i = 0u; i < 8u; ++i) {
      const uint r = r_base + i;
      if (r >= inter_dim) return;
      const device uint8_t* wr = base + ulong(r) * row_b;
      float acc = ggml_fast_dot16_sb(wr, 0u, l16, x0, tg_lut, tg_sxor);
      acc      += ggml_fast_dot16_sb(wr, 1u, l16, x1, tg_lut, tg_sxor);
      acc      += ggml_fast_dot16_sb(wr, 2u, l16, x2, tg_lut, tg_sxor);
      acc = m5_half_simd_sum(acc);
      if (l16 == 0u) mid_row_out[r] = m5_bf16_st(m5_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
    return;
  }
  for (uint i = 0u; i < 8u; ++i) {
    const uint r = r_base + i;
    if (r >= inter_dim) return;
    const device uint8_t* wr = base + ulong(r) * row_b;
    float acc = 0.0f;
    for (uint sb = 0u; sb < n_sb; ++sb) {
      acc += ggml_fast_dot16_sb(wr, sb, l16, ggml_load_x16_sb(x, sb, l16), tg_lut, tg_sxor);
    }
    acc = m5_half_simd_sum(acc);
    if (l16 == 0u) mid_row_out[r] = m5_bf16_st(m5_clamped_relu2(acc, clamp_scale, inv_clamp));
  }
#else
  const uint n_b32 = latent_dim >> 5u;
  const uint hi16 = l16 & 1u, b0 = l16 >> 1u;
  if (n_b32 == 24u) {
    const GgmlX16 x0 = ggml_load_x16_b32(x, b0, hi16);
    const GgmlX16 x1 = ggml_load_x16_b32(x, b0 + 8u, hi16);
    const GgmlX16 x2 = ggml_load_x16_b32(x, b0 + 16u, hi16);
    for (uint i = 0u; i < 8u; ++i) {
      const uint r = r_base + i;
      if (r >= inter_dim) return;
      const device uint8_t* wr = base + ulong(r) * row_b;
      float acc = ggml_fast_dot16_b32(wr, b0, hi16, x0, tg_lut);
      acc      += ggml_fast_dot16_b32(wr, b0 + 8u, hi16, x1, tg_lut);
      acc      += ggml_fast_dot16_b32(wr, b0 + 16u, hi16, x2, tg_lut);
      acc = m5_half_simd_sum(acc);
      if (l16 == 0u) mid_row_out[r] = m5_bf16_st(m5_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
    return;
  }
  for (uint i = 0u; i < 8u; ++i) {
    const uint r = r_base + i;
    if (r >= inter_dim) return;
    const device uint8_t* wr = base + ulong(r) * row_b;
    float acc = 0.0f;
    for (uint b32 = b0; b32 < n_b32; b32 += 8u) {
      acc += ggml_fast_dot16_b32(wr, b32, hi16, ggml_load_x16_b32(x, b32, hi16), tg_lut);
    }
    acc = m5_half_simd_sum(acc);
    if (l16 == 0u) mid_row_out[r] = m5_bf16_st(m5_clamped_relu2(acc, clamp_scale, inv_clamp));
  }
#endif
}

inline void m5_ggml_w1_one_slot(
    uint ggml_type, const device uint8_t* base, ulong row_b, const device ushort* x,
    device ushort* mid_row_out, uint r_base, uint inter_dim, uint latent_dim,
    float clamp_scale, float inv_clamp, uint lane, OXIL_F16_LUT_T tg_lut,
    const threadgroup ushort4* tg_sxor) {
  (void)ggml_type; (void)tg_lut; (void)tg_sxor;
#if OXIL_F16_IS_SB256
  const uint n_sb = latent_dim >> 8u, l16 = lane & 15u, hi_sg = lane >> 4u;
  for (uint i = 0u; i < 8u; ++i) {
    const uint r = r_base + i;
    if (r >= inter_dim) return;
    const device uint8_t* wr = base + ulong(r) * row_b;
    float acc = 0.0f;
    for (uint sb = hi_sg; sb < n_sb; sb += 2u)
      acc += ggml_fast_dot16_sb(wr, sb, l16, ggml_load_x16_sb(x, sb, l16), tg_lut, tg_sxor);
    acc = simd_sum(acc);
    if (lane == 0u) mid_row_out[r] = m5_bf16_st(m5_clamped_relu2(acc, clamp_scale, inv_clamp));
  }
#else
  const uint n_b32 = latent_dim >> 5u, hi16 = lane & 1u, b0 = lane >> 1u;
  for (uint i = 0u; i < 8u; ++i) {
    const uint r = r_base + i;
    if (r >= inter_dim) return;
    const device uint8_t* wr = base + ulong(r) * row_b;
    float acc = 0.0f;
    for (uint b32 = b0; b32 < n_b32; b32 += 16u)
      acc += ggml_fast_dot16_b32(wr, b32, hi16, ggml_load_x16_b32(x, b32, hi16), tg_lut);
    acc = simd_sum(acc);
    if (lane == 0u) mid_row_out[r] = m5_bf16_st(m5_clamped_relu2(acc, clamp_scale, inv_clamp));
  }
#endif
}

inline void m5_ggml_w2_one_slot(
    uint ggml_type, const device uint8_t* base, ulong row_b, const device ushort* x,
    device ushort* out_row, float rw, uint r0, uint latent_dim, uint inter_dim,
    uint lane, OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor) {
  (void)ggml_type; (void)tg_lut; (void)tg_sxor;
  if (r0 >= latent_dim) return;
  const bool has_r1 = (r0 + 1u < latent_dim);
  const device uint8_t* w0 = base + ulong(r0) * row_b;
  const device uint8_t* w1 = w0 + (has_r1 ? row_b : 0ULL);
  float a0 = 0.0f, a1 = 0.0f;
#if OXIL_F16_IS_SB256
  const uint n_sb = inter_dim >> 8u, l16 = lane & 15u;
  for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
    const GgmlX16 xv = ggml_load_x16_sb(x, sb, l16);
    a0 += ggml_fast_dot16_sb(w0, sb, l16, xv, tg_lut, tg_sxor);
    if (has_r1) a1 += ggml_fast_dot16_sb(w1, sb, l16, xv, tg_lut, tg_sxor);
  }
#else
  const uint n_b32 = inter_dim >> 5u, hi16 = lane & 1u;
  for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
    const GgmlX16 xv = ggml_load_x16_b32(x, b32, hi16);
    a0 += ggml_fast_dot16_b32(w0, b32, hi16, xv, tg_lut);
    if (has_r1) a1 += ggml_fast_dot16_b32(w1, b32, hi16, xv, tg_lut);
  }
#endif
  a0 = simd_sum(a0); if (has_r1) a1 = simd_sum(a1);
  if (lane == 0u) {
    out_row[r0] = m5_bf16_st(a0 * rw);
    if (has_r1) out_row[r0 + 1u] = m5_bf16_st(a1 * rw);
  }
}

// Compile-time `<NR, CNT>` zero-spill dot over `NR` contiguous rows x `CNT` arbitrary slot inputs.
template <uint NR, uint CNT>
inline void m5_ggml_dot_nrows_cnt(
    const device uint8_t* w_base, ulong row_b, uint cols,
    const device ushort* x0, const device ushort* x1,
    const device ushort* x2, const device ushort* x3,
    uint lane, OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor,
    thread float4 (&a)[NR]) {
  (void)tg_lut; (void)tg_sxor; (void)x2; (void)x3;
#pragma unroll
  for (uint r = 0u; r < NR; ++r) a[r] = float4(0.0f);
#if OXIL_F16_HAS_STREAM_T4
#if OXIL_F16_IS_SB256
  const uint n_sb = cols >> 8u;
  const uint l16 = lane & 15u;
  for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
    ggml_stream_nrows_ptrs<NR, CNT>(w_base, row_b, sb, l16, x0, x1, x2, x3, tg_lut, tg_sxor, a);
  }
#else
  const uint n_b32 = cols >> 5u;
  const uint hi16 = lane & 1u;
  for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
    ggml_stream_nrows_ptrs<NR, CNT>(w_base, row_b, b32, hi16, x0, x1, x2, x3, tg_lut, tg_sxor, a);
  }
#endif
#else
  float tmp[NR][CNT];
#pragma unroll
  for (uint r = 0u; r < NR; ++r)
#pragma unroll
    for (uint ti = 0u; ti < CNT; ++ti) tmp[r][ti] = 0.0f;
#pragma unroll
  for (uint ti = 0u; ti < CNT; ++ti) {
    const device ushort* pt = (ti == 0u) ? x0 : ((ti == 1u) ? x1 : ((ti == 2u) ? x2 : x3));
#if OXIL_F16_IS_SB256
    const uint n_sb = cols >> 8u;
    const uint l16 = lane & 15u;
    for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
      const GgmlX16 xv = ggml_load_x16_sb(pt, sb, l16);
#pragma unroll
      for (uint r = 0u; r < NR; ++r)
        tmp[r][ti] += ggml_fast_dot16_sb(w_base + ulong(r) * row_b, sb, l16, xv, tg_lut, tg_sxor);
    }
#else
    const uint n_b32 = cols >> 5u;
    const uint hi16 = lane & 1u;
    for (uint b32 = (lane >> 1u); b32 < n_b32; b32 += 16u) {
      const GgmlX16 xv = ggml_load_x16_b32(pt, b32, hi16);
#pragma unroll
      for (uint r = 0u; r < NR; ++r)
        tmp[r][ti] += ggml_fast_dot16_b32(w_base + ulong(r) * row_b, b32, hi16, xv, tg_lut);
    }
#endif
  }
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    a[r].x = tmp[r][0];
    a[r].y = (CNT > 1u) ? tmp[r][1] : 0.0f;
    a[r].z = (CNT > 2u) ? tmp[r][2] : 0.0f;
    a[r].w = (CNT > 3u) ? tmp[r][3] : 0.0f;
  }
#endif
}

template <uint CNT>
inline void m5_ggml_w1_dedup_chunk(
    const device uint8_t* base, ulong row_b,
    const device ushort* latent_in, device ushort* mid_out,
    const device uint* sorted_slots, uint b,
    uint r_base, constant M5MoeGrpParams& p, uint lane,
    OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor) {
  const uint sl0 = sorted_slots[b];
  const uint sl1 = (CNT > 1u) ? sorted_slots[b + 1u] : sl0;
  const uint sl2 = (CNT > 2u) ? sorted_slots[b + 2u] : sl0;
  const uint sl3 = (CNT > 3u) ? sorted_slots[b + 3u] : sl0;
  const device ushort* x0 = latent_in + size_t(sl0 / p.top_k) * size_t(p.latent_dim);
  const device ushort* x1 = latent_in + size_t(sl1 / p.top_k) * size_t(p.latent_dim);
  const device ushort* x2 = latent_in + size_t(sl2 / p.top_k) * size_t(p.latent_dim);
  const device ushort* x3 = latent_in + size_t(sl3 / p.top_k) * size_t(p.latent_dim);
#pragma unroll
  for (uint grp = 0u; grp < 2u; ++grp) {
    const uint r0 = r_base + grp * 4u;
    if (r0 >= p.inter_dim) return;
    const uint nr = min(4u, p.inter_dim - r0);
    if (nr == 4u) {
      float4 a[4];
      m5_ggml_dot_nrows_cnt<4u, CNT>(
          base + ulong(r0) * row_b, row_b, p.latent_dim, x0, x1, x2, x3, lane, tg_lut, tg_sxor, a);
#pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const float v0 = simd_sum(a[r].x);
        const float v1 = (CNT > 1u) ? simd_sum(a[r].y) : 0.0f;
        const float v2 = (CNT > 2u) ? simd_sum(a[r].z) : 0.0f;
        const float v3 = (CNT > 3u) ? simd_sum(a[r].w) : 0.0f;
        if (lane == 0u) {
          mid_out[size_t(sl0) * size_t(p.inter_dim) + r0 + r] = m5_bf16_st(m5_clamped_relu2(v0, p.clamp_scale, p.inv_clamp));
          if (CNT > 1u) mid_out[size_t(sl1) * size_t(p.inter_dim) + r0 + r] = m5_bf16_st(m5_clamped_relu2(v1, p.clamp_scale, p.inv_clamp));
          if (CNT > 2u) mid_out[size_t(sl2) * size_t(p.inter_dim) + r0 + r] = m5_bf16_st(m5_clamped_relu2(v2, p.clamp_scale, p.inv_clamp));
          if (CNT > 3u) mid_out[size_t(sl3) * size_t(p.inter_dim) + r0 + r] = m5_bf16_st(m5_clamped_relu2(v3, p.clamp_scale, p.inv_clamp));
        }
      }
    } else {
      for (uint r = 0u; r < nr; ++r) {
        float4 a[1];
        m5_ggml_dot_nrows_cnt<1u, CNT>(
            base + ulong(r0 + r) * row_b, row_b, p.latent_dim, x0, x1, x2, x3, lane, tg_lut, tg_sxor, a);
        const float v0 = simd_sum(a[0].x);
        const float v1 = (CNT > 1u) ? simd_sum(a[0].y) : 0.0f;
        const float v2 = (CNT > 2u) ? simd_sum(a[0].z) : 0.0f;
        const float v3 = (CNT > 3u) ? simd_sum(a[0].w) : 0.0f;
        if (lane == 0u) {
          mid_out[size_t(sl0) * size_t(p.inter_dim) + r0 + r] = m5_bf16_st(m5_clamped_relu2(v0, p.clamp_scale, p.inv_clamp));
          if (CNT > 1u) mid_out[size_t(sl1) * size_t(p.inter_dim) + r0 + r] = m5_bf16_st(m5_clamped_relu2(v1, p.clamp_scale, p.inv_clamp));
          if (CNT > 2u) mid_out[size_t(sl2) * size_t(p.inter_dim) + r0 + r] = m5_bf16_st(m5_clamped_relu2(v2, p.clamp_scale, p.inv_clamp));
          if (CNT > 3u) mid_out[size_t(sl3) * size_t(p.inter_dim) + r0 + r] = m5_bf16_st(m5_clamped_relu2(v3, p.clamp_scale, p.inv_clamp));
        }
      }
    }
  }
}

template <uint CNT>
inline void m5_ggml_w2_dedup_chunk(
    const device uint8_t* base, ulong row_b,
    const device ushort* mid_in, const device float* topk_weights, device ushort* slot_out,
    const device uint* sorted_slots, uint b,
    uint r0, constant M5MoeGrpParams& p, uint lane,
    OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor) {
  if (r0 >= p.latent_dim) return;
  const uint sl0 = sorted_slots[b];
  const uint sl1 = (CNT > 1u) ? sorted_slots[b + 1u] : sl0;
  const uint sl2 = (CNT > 2u) ? sorted_slots[b + 2u] : sl0;
  const uint sl3 = (CNT > 3u) ? sorted_slots[b + 3u] : sl0;
  const device ushort* x0 = mid_in + size_t(sl0) * size_t(p.inter_dim);
  const device ushort* x1 = mid_in + size_t(sl1) * size_t(p.inter_dim);
  const device ushort* x2 = mid_in + size_t(sl2) * size_t(p.inter_dim);
  const device ushort* x3 = mid_in + size_t(sl3) * size_t(p.inter_dim);
  if (r0 + 1u < p.latent_dim) {
    float4 a[2];
    m5_ggml_dot_nrows_cnt<2u, CNT>(
        base + ulong(r0) * row_b, row_b, p.inter_dim, x0, x1, x2, x3, lane, tg_lut, tg_sxor, a);
#pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
      const float v0 = simd_sum(a[r].x);
      const float v1 = (CNT > 1u) ? simd_sum(a[r].y) : 0.0f;
      const float v2 = (CNT > 2u) ? simd_sum(a[r].z) : 0.0f;
      const float v3 = (CNT > 3u) ? simd_sum(a[r].w) : 0.0f;
      if (lane == 0u) {
        slot_out[size_t(sl0) * size_t(p.latent_dim) + r0 + r] = m5_bf16_st(v0 * topk_weights[sl0]);
        if (CNT > 1u) slot_out[size_t(sl1) * size_t(p.latent_dim) + r0 + r] = m5_bf16_st(v1 * topk_weights[sl1]);
        if (CNT > 2u) slot_out[size_t(sl2) * size_t(p.latent_dim) + r0 + r] = m5_bf16_st(v2 * topk_weights[sl2]);
        if (CNT > 3u) slot_out[size_t(sl3) * size_t(p.latent_dim) + r0 + r] = m5_bf16_st(v3 * topk_weights[sl3]);
      }
    }
  } else {
    float4 a[1];
    m5_ggml_dot_nrows_cnt<1u, CNT>(
        base + ulong(r0) * row_b, row_b, p.inter_dim, x0, x1, x2, x3, lane, tg_lut, tg_sxor, a);
    const float v0 = simd_sum(a[0].x);
    const float v1 = (CNT > 1u) ? simd_sum(a[0].y) : 0.0f;
    const float v2 = (CNT > 2u) ? simd_sum(a[0].z) : 0.0f;
    const float v3 = (CNT > 3u) ? simd_sum(a[0].w) : 0.0f;
    if (lane == 0u) {
      slot_out[size_t(sl0) * size_t(p.latent_dim) + r0] = m5_bf16_st(v0 * topk_weights[sl0]);
      if (CNT > 1u) slot_out[size_t(sl1) * size_t(p.latent_dim) + r0] = m5_bf16_st(v1 * topk_weights[sl1]);
      if (CNT > 2u) slot_out[size_t(sl2) * size_t(p.latent_dim) + r0] = m5_bf16_st(v2 * topk_weights[sl2]);
      if (CNT > 3u) slot_out[size_t(sl3) * size_t(p.latent_dim) + r0] = m5_bf16_st(v3 * topk_weights[sl3]);
    }
  }
}

// Half-SIMD Grid {ceil(inter_dim / 128), top_k, T}, TG 256 (16 half-SGs x 8 rows, 0 idle lanes!).
kernel void oxil_m5_moe_w1_ggml(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(2)]],
    device ushort* mid_out [[buffer(3)]],
    constant M5MoeGrpParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tgp.y, t = tgp.z;
  if (slot >= p.top_k || t >= p.T) return;
  const size_t sl = size_t(t) * size_t(p.top_k) + slot;
  const M5GgmlExpertPtrs ep = eptrs[topk_ids[sl]];
  OXIL_F16_SETUP_LUT(tid, 256u);

  const uint hsg = (sg << 1u) | (lane >> 4u);
  const uint l16 = lane & 15u;
  const ulong row_b = ggml_row_bytes(ep.w1_type, p.latent_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w1);
  const device ushort* x = latent_in + size_t(t) * size_t(p.latent_dim);
  device ushort* out_row = mid_out + sl * size_t(p.inter_dim);
  m5_ggml_w1_halfsimd_8(base, row_b, x, out_row, tgp.x * 128u + hsg * 8u,
                        p.inter_dim, p.latent_dim, p.clamp_scale, p.inv_clamp, l16, tg_lut, tg_sxor);
}

// Grid {ceil(latent_dim / 32), top_k, T}, TG 256 (8 SGs x 4 rows) -> weighted `slot_out`.
kernel void oxil_m5_moe_w2_ggml_par(
    const device ushort* mid_in [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(3)]],
    device ushort* slot_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint slot = tgp.y, t = tgp.z;
  if (slot >= p.top_k || t >= p.T) return;
  const size_t sl = size_t(t) * size_t(p.top_k) + slot;
  const M5GgmlExpertPtrs ep = eptrs[topk_ids[sl]];
  OXIL_F16_SETUP_LUT(tid, 256u);

  const uint r0 = tgp.x * 32u + sg * 4u;
  if (r0 >= p.latent_dim) return;
  const uint nr = min(4u, p.latent_dim - r0);
  const ulong row_b = ggml_row_bytes(ep.w2_type, p.inter_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w2);
  const device ushort* x = mid_in + sl * size_t(p.inter_dim);
  device ushort* out_row = slot_out + sl * size_t(p.latent_dim);
  const float rw = topk_weights[sl];
  const device uint8_t* w0 = base + ulong(r0) * row_b;
  const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL);
  const device uint8_t* w2 = w0 + ((nr > 2u) ? (2ULL * row_b) : 0ULL);
  const device uint8_t* w3 = w0 + ((nr > 3u) ? (3ULL * row_b) : 0ULL);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#if OXIL_F16_IS_SB256
  const uint n_sb = p.inter_dim >> 8u;
  const uint l16 = lane & 15u;
  for (uint sb = (lane >> 4u); sb < n_sb; sb += 2u) {
    const GgmlX16 xv = ggml_load_x16_sb(x, sb, l16);
    a0 += ggml_fast_dot16_sb(w0, sb, l16, xv, tg_lut, tg_sxor);
    a1 += ggml_fast_dot16_sb(w1, sb, l16, xv, tg_lut, tg_sxor);
    a2 += ggml_fast_dot16_sb(w2, sb, l16, xv, tg_lut, tg_sxor);
    a3 += ggml_fast_dot16_sb(w3, sb, l16, xv, tg_lut, tg_sxor);
  }
#else
  const uint n_b32 = p.inter_dim >> 5u;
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
    out_row[r0] = m5_bf16_st(a0 * rw);
    if (nr > 1u) out_row[r0 + 1u] = m5_bf16_st(a1 * rw);
    if (nr > 2u) out_row[r0 + 2u] = m5_bf16_st(a2 * rw);
    if (nr > 3u) out_row[r0 + 3u] = m5_bf16_st(a3 * rw);
  }
}

// Indirect Grid {ceil(inter_dim / 32), n_active_experts, 1}, TG 128 (ZERO stack spills!).
kernel void oxil_m5_moe_w1_ggml_dedup(
    const device ushort* latent_in [[buffer(0)]],
    const device uint* active_eids [[buffer(1)]],
    const device uint* active_offsets [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(4)]],
    device ushort* mid_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const M5GgmlExpertPtrs ep = eptrs[active_eids[tgp.y]];
  OXIL_F16_SETUP_LUT(tid, 128u);

  const uint s0 = active_offsets[tgp.y], s1 = active_offsets[tgp.y + 1u];
  const ulong row_b = ggml_row_bytes(ep.w1_type, p.latent_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w1);
  const uint r_base = tgp.x * 32u + sg * 8u;

  if (s1 - s0 == 1u) {
    const uint sl = sorted_slots[s0];
    const device ushort* x = latent_in + size_t(sl / p.top_k) * size_t(p.latent_dim);
    device ushort* out_row = mid_out + size_t(sl) * size_t(p.inter_dim);
    m5_ggml_w1_one_slot(ep.w1_type, base, row_b, x, out_row, r_base,
                        p.inter_dim, p.latent_dim, p.clamp_scale, p.inv_clamp, lane, tg_lut, tg_sxor);
    return;
  }

  for (uint b = s0; b < s1; b += 4u) {
    const uint cnt = min(4u, s1 - b);
    if (cnt == 4u) {
      m5_ggml_w1_dedup_chunk<4u>(base, row_b, latent_in, mid_out, sorted_slots, b, r_base, p, lane, tg_lut, tg_sxor);
    } else if (cnt == 3u) {
      m5_ggml_w1_dedup_chunk<3u>(base, row_b, latent_in, mid_out, sorted_slots, b, r_base, p, lane, tg_lut, tg_sxor);
    } else if (cnt == 2u) {
      m5_ggml_w1_dedup_chunk<2u>(base, row_b, latent_in, mid_out, sorted_slots, b, r_base, p, lane, tg_lut, tg_sxor);
    } else {
      const uint sl = sorted_slots[b];
      const device ushort* x = latent_in + size_t(sl / p.top_k) * size_t(p.latent_dim);
      device ushort* out_row = mid_out + size_t(sl) * size_t(p.inter_dim);
      m5_ggml_w1_one_slot(ep.w1_type, base, row_b, x, out_row, r_base,
                          p.inter_dim, p.latent_dim, p.clamp_scale, p.inv_clamp, lane, tg_lut, tg_sxor);
    }
  }
}

// Indirect Grid {ceil(latent_dim / 8), n_active_experts, 1}, TG 128 (ZERO stack spills!).
kernel void oxil_m5_moe_w2_ggml_dedup(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint* active_eids [[buffer(2)]],
    const device uint* active_offsets [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(5)]],
    device ushort* slot_out [[buffer(6)]],
    constant M5MoeGrpParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const M5GgmlExpertPtrs ep = eptrs[active_eids[tgp.y]];
  OXIL_F16_SETUP_LUT(tid, 128u);

  const uint s0 = active_offsets[tgp.y], s1 = active_offsets[tgp.y + 1u];
  const ulong row_b = ggml_row_bytes(ep.w2_type, p.inter_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w2);
  const uint r0 = tgp.x * 8u + sg * 2u;

  if (s1 - s0 == 1u) {
    const uint sl = sorted_slots[s0];
    const device ushort* x = mid_in + size_t(sl) * size_t(p.inter_dim);
    device ushort* out_row = slot_out + size_t(sl) * size_t(p.latent_dim);
    m5_ggml_w2_one_slot(ep.w2_type, base, row_b, x, out_row, topk_weights[sl],
                        r0, p.latent_dim, p.inter_dim, lane, tg_lut, tg_sxor);
    return;
  }

  for (uint b = s0; b < s1; b += 4u) {
    const uint cnt = min(4u, s1 - b);
    if (cnt == 4u) {
      m5_ggml_w2_dedup_chunk<4u>(base, row_b, mid_in, topk_weights, slot_out, sorted_slots, b, r0, p, lane, tg_lut, tg_sxor);
    } else if (cnt == 3u) {
      m5_ggml_w2_dedup_chunk<3u>(base, row_b, mid_in, topk_weights, slot_out, sorted_slots, b, r0, p, lane, tg_lut, tg_sxor);
    } else if (cnt == 2u) {
      m5_ggml_w2_dedup_chunk<2u>(base, row_b, mid_in, topk_weights, slot_out, sorted_slots, b, r0, p, lane, tg_lut, tg_sxor);
    } else {
      const uint sl = sorted_slots[b];
      const device ushort* x = mid_in + size_t(sl) * size_t(p.inter_dim);
      device ushort* out_row = slot_out + size_t(sl) * size_t(p.latent_dim);
      m5_ggml_w2_one_slot(ep.w2_type, base, row_b, x, out_row, topk_weights[sl],
                          r0, p.latent_dim, p.inter_dim, lane, tg_lut, tg_sxor);
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
