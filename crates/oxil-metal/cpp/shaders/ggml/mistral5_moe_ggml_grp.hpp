#pragma once

#include "ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

// High-occupancy Grouped M-tile W1 & W2 prefill MMA kernels (`BM=32` & `BM=16`, `BN=64`, `BK=64`):
// - `m5_ggml_unpack16_fast`: 0-ULP bit-exact fused 16-element dequantizer using 1-cycle `popcount`
//   signs, `128 B` `tg_sxor[16]` sign-bit XOR on `half4`, and single-read block/sub-block scale
//   sharing across `l0` & `l0+1` for IQ2_XS / IQ2_S / IQ3_S / IQ2_XXS / IQ3_XXS.
// - `BM=16` (`1x4` SG layout along N): ALL 4 simdgroups 100% active for `nb <= 16` (`T <= 640`),
//   plus exact SRAM LUT (`<= 4 KB` for IQ2_XS/IQ3_S/IQ2_XXS/IQ3_XXS) strictly `< 16 KB` (2 TGs/CU!).
// - `BM=32` (`2x2` SG layout): `<= 15.5 KB` (`2 TGs/CU`) with SRAM LUT for `<= 2 KB` grids.
inline std::string build_mistral5_moe_ggml_grp_source(int fixed_type = -1) {
  std::string src = build_ggml_dequant_source(fixed_type, /*use_const_lut=*/true);
  src += R"(
struct M5MoeGrpParams {
  uint T;
  uint top_k;          // 8..10
  uint latent_dim;     // 768
  uint inter_dim;      // 4096
  float clamp_scale;   // 16.0
  float inv_clamp;     // 1/16.0
  uint num_experts;    // 512
  uint tile_bm;        // 16 or 32
};

struct M5GgmlExpertPtrs {
  uint64_t w1;
  uint64_t w2;
  uint w1_type;
  uint w2_type;
};

union M5GgmlGrpSmem {
  struct {
    half As[32][68];
    half Bs[64][68];
  } ab;
  float Cs[32][64];
};

union M5GgmlGrpSmem16 {
  struct {
    half As[16][68];
    half Bs[64][68];
  } ab;
  float Cs[16][64];
};

inline uint m5_grp_iq2_sign_byte(uint idx7) {
  return idx7 | ((popcount(idx7) & 1u) << 7u);
}

inline half4 m5_grp_sxor_h4(half4 v, uint snib, const threadgroup ushort4* sxor) {
  return as_type<half4>(as_type<ushort4>(v) ^ sxor[snib]);
}

// SRAM LUT setup for `BM=32` (`<= 2 KB` grids fit strictly under 16 KB -> 2 TGs/CU!).
#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 21
#define OXIL_GRP32_LUT_T const threadgroup uint*
#define OXIL_GRP32_SETUP_LUT(tid) \
  threadgroup uint tg_lut[512]; \
  for (uint i = (tid); i < 512u; i += 128u) tg_lut[i] = kGgmlIq3sGrid[i]
#define OXIL_GRP32_HAS_LUT 1
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 16
#define OXIL_GRP32_LUT_T const threadgroup uint*
#define OXIL_GRP32_SETUP_LUT(tid) \
  threadgroup uint tg_lut[512]; \
  for (uint i = (tid); i < 512u; i += 128u) tg_lut[i] = kGgmlIq2xxsGrid[i]
#define OXIL_GRP32_HAS_LUT 1
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 18
#define OXIL_GRP32_LUT_T const threadgroup uint*
#define OXIL_GRP32_SETUP_LUT(tid) \
  threadgroup uint tg_lut[256]; \
  for (uint i = (tid); i < 256u; i += 128u) tg_lut[i] = kGgmlIq3xxsGrid[i]
#define OXIL_GRP32_HAS_LUT 1
#else
#define OXIL_GRP32_LUT_T const threadgroup uint*
#define OXIL_GRP32_SETUP_LUT(tid) const threadgroup uint* tg_lut = nullptr
#define OXIL_GRP32_HAS_LUT 0
#endif

// SRAM LUT setup for `BM=16` (`<= 2 KB` grids fit strictly under 14 KB -> higher occupancy;
// `IQ2_XS` 4 KB grid stays in hardware constant L1 cache to avoid 4 KB/TG copy overhead on short K).
#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 21
#define OXIL_GRP16_SETUP_LUT(tid) \
  threadgroup uint tg_lut[512]; \
  for (uint i = (tid); i < 512u; i += 128u) tg_lut[i] = kGgmlIq3sGrid[i]
#define OXIL_GRP16_HAS_LUT 1
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 16
#define OXIL_GRP16_SETUP_LUT(tid) \
  threadgroup uint tg_lut[512]; \
  for (uint i = (tid); i < 512u; i += 128u) tg_lut[i] = kGgmlIq2xxsGrid[i]
#define OXIL_GRP16_HAS_LUT 1
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 18
#define OXIL_GRP16_SETUP_LUT(tid) \
  threadgroup uint tg_lut[256]; \
  for (uint i = (tid); i < 256u; i += 128u) tg_lut[i] = kGgmlIq3xxsGrid[i]
#define OXIL_GRP16_HAS_LUT 1
#else
#define OXIL_GRP16_SETUP_LUT(tid) const threadgroup uint* tg_lut = nullptr
#define OXIL_GRP16_HAS_LUT 0
#endif

inline void m5_ggml_load_as32(
    const device ushort* src,
    const threadgroup uint* batch_row,
    uint nb, uint src_cols, uint kb, uint tid,
    threadgroup half (&As)[32][68]) {
  const uint n_loads = (nb > 24u) ? 512u : ((nb > 16u) ? 384u : ((nb > 8u) ? 256u : 128u));
  for (uint idx = tid; idx < n_loads; idx += 128u) {
    const uint a_r = idx >> 4u;
    const uint a_c = (idx & 15u) << 2u;
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&As[a_r][a_c]);
    if (a_r < nb) {
      const ushort4 v = *reinterpret_cast<const device ushort4*>(
          src + size_t(batch_row[a_r]) * size_t(src_cols) + size_t(kb + a_c));
      *dst = half4(
          metal::clamp(m5_bf16_ld(v.x), -65504.0f, 65504.0f),
          metal::clamp(m5_bf16_ld(v.y), -65504.0f, 65504.0f),
          metal::clamp(m5_bf16_ld(v.z), -65504.0f, 65504.0f),
          metal::clamp(m5_bf16_ld(v.w), -65504.0f, 65504.0f));
    } else {
      *dst = half4(0.0h);
    }
  }
}

inline void m5_ggml_load_as16(
    const device ushort* src,
    const threadgroup uint* batch_row,
    uint nb, uint src_cols, uint kb, uint tid,
    threadgroup half (&As)[16][68]) {
  const uint n_loads = (nb > 8u) ? 256u : 128u;
  for (uint idx = tid; idx < n_loads; idx += 128u) {
    const uint a_r = idx >> 4u;
    const uint a_c = (idx & 15u) << 2u;
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&As[a_r][a_c]);
    if (a_r < nb) {
      const ushort4 v = *reinterpret_cast<const device ushort4*>(
          src + size_t(batch_row[a_r]) * size_t(src_cols) + size_t(kb + a_c));
      *dst = half4(
          metal::clamp(m5_bf16_ld(v.x), -65504.0f, 65504.0f),
          metal::clamp(m5_bf16_ld(v.y), -65504.0f, 65504.0f),
          metal::clamp(m5_bf16_ld(v.z), -65504.0f, 65504.0f),
          metal::clamp(m5_bf16_ld(v.w), -65504.0f, 65504.0f));
    } else {
      *dst = half4(0.0h);
    }
  }
}

// Fused 0-ULP 16-element unpack into `Bs[r][q*16 .. q*16+15]` (single scale/header read + popcount + sxor).
template <bool USE_TG_LUT>
inline void m5_ggml_unpack16_fast(
    uint ggml_type, const device uint8_t* base, ulong row_b, uint gn, uint N,
    uint g, uint q, uint r,
    const threadgroup uint* tg_lut, const threadgroup ushort4* tg_sxor,
    threadgroup half (&Bs)[64][68]) {
  (void)tg_lut; (void)tg_sxor;
  threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&Bs[r][q << 4u]);
  if (gn >= N) {
    dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
    return;
  }
  const device uint8_t* w_row = base + ulong(gn) * row_b;
  const uint b32 = (g << 1u) + (q >> 1u);
  const uint l0 = (q & 1u) << 1u;
  const uint sb = b32 >> 3u;
  const uint ib32 = b32 & 7u;

#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 17
  const device uint8_t* blk = w_row + ulong(sb) * 74ULL;
  const float d = ggml_ld_f16(blk);
  const uint sc_b = uint(blk[66u + ib32]);
  const float dl = d * (0.5f + float((l0 == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u))) * 0.25f;
  const uint qpair = ggml_ld_u32(blk + 2u + (ib32 * 4u + l0) * 2u);
  const uint q0 = qpair & 0xFFFFu, q1 = qpair >> 16u;
  const uint idx0 = q0 & 511u, idx1 = q1 & 511u;
  const uint s0 = m5_grp_iq2_sign_byte(q0 >> 9u);
  const uint s1 = m5_grp_iq2_sign_byte(q1 >> 9u);
  const uint g00 = USE_TG_LUT ? tg_lut[2u * idx0]      : kGgmlIq2xsGrid[2u * idx0];
  const uint g01 = USE_TG_LUT ? tg_lut[2u * idx0 + 1u] : kGgmlIq2xsGrid[2u * idx0 + 1u];
  const uint g10 = USE_TG_LUT ? tg_lut[2u * idx1]      : kGgmlIq2xsGrid[2u * idx1];
  const uint g11 = USE_TG_LUT ? tg_lut[2u * idx1 + 1u] : kGgmlIq2xsGrid[2u * idx1 + 1u];
  dst[0] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g00)) * dl), s0 & 0xFu, tg_sxor);
  dst[1] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g01)) * dl), s0 >> 4u,  tg_sxor);
  dst[2] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g10)) * dl), s1 & 0xFu, tg_sxor);
  dst[3] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g11)) * dl), s1 >> 4u,  tg_sxor);
  return;
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 22
  const device uint8_t* blk = w_row + ulong(sb) * 82ULL;
  const float d = ggml_ld_f16(blk);
  const uint sc_b = uint(blk[74u + ib32]);
  const float dl = d * (0.5f + float((l0 == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u))) * 0.25f;
  const uint qh_b = uint(blk[66u + ib32]);
  const uint q2 = uint(ggml_ld_u16(blk + 2u + ib32 * 4u + l0));
  const uint s2 = uint(ggml_ld_u16(blk + 34u + ib32 * 4u + l0));
  const uint idx0 = (q2 & 0xFFu) | ((qh_b << (8u - 2u * l0)) & 0x300u);
  const uint idx1 = (q2 >> 8u)   | ((qh_b << (6u - 2u * l0)) & 0x300u);
  const uint s0 = s2 & 0xFFu, s1 = s2 >> 8u;
  const uint g00 = kGgmlIq2sGrid[2u * idx0], g01 = kGgmlIq2sGrid[2u * idx0 + 1u];
  const uint g10 = kGgmlIq2sGrid[2u * idx1], g11 = kGgmlIq2sGrid[2u * idx1 + 1u];
  dst[0] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g00)) * dl), s0 & 0xFu, tg_sxor);
  dst[1] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g01)) * dl), s0 >> 4u,  tg_sxor);
  dst[2] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g10)) * dl), s1 & 0xFu, tg_sxor);
  dst[3] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g11)) * dl), s1 >> 4u,  tg_sxor);
  return;
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 21
  const device uint8_t* blk = w_row + ulong(sb) * 110ULL;
  const float d = ggml_ld_f16(blk);
  const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
  const uint sc_n = ((ib32 & 1u) == 0u) ? (sc_b & 0xFu) : (sc_b >> 4u);
  const float db = d * float(1u + 2u * sc_n);
  const uint qh_b = uint(blk[66u + ib32]);
  const uint q4 = ggml_ld_u32(blk + 2u + ib32 * 8u + 2u * l0);
  const uint s2 = uint(ggml_ld_u16(blk + 74u + ib32 * 4u + l0));
  const uint i0a = (q4 & 0xFFu)         | ((qh_b << (8u - 2u * l0)) & 256u);
  const uint i0b = ((q4 >> 8u)  & 0xFFu) | ((qh_b << (7u - 2u * l0)) & 256u);
  const uint i1a = ((q4 >> 16u) & 0xFFu) | ((qh_b << (6u - 2u * l0)) & 256u);
  const uint i1b = (q4 >> 24u)           | ((qh_b << (5u - 2u * l0)) & 256u);
  const uint g0a = USE_TG_LUT ? tg_lut[i0a] : kGgmlIq3sGrid[i0a];
  const uint g0b = USE_TG_LUT ? tg_lut[i0b] : kGgmlIq3sGrid[i0b];
  const uint g1a = USE_TG_LUT ? tg_lut[i1a] : kGgmlIq3sGrid[i1a];
  const uint g1b = USE_TG_LUT ? tg_lut[i1b] : kGgmlIq3sGrid[i1b];
  dst[0] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g0a)) * db), s2 & 0xFu,         tg_sxor);
  dst[1] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g0b)) * db), (s2 >> 4u) & 0xFu, tg_sxor);
  dst[2] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g1a)) * db), (s2 >> 8u) & 0xFu, tg_sxor);
  dst[3] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g1b)) * db), s2 >> 12u,         tg_sxor);
  return;
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 16
  const device uint8_t* blk = w_row + ulong(sb) * 66ULL;
  const float d = ggml_ld_f16(blk);
  const uint aux1 = ggml_ld_u32(blk + 2u + ib32 * 8u + 4u);
  const float db = d * (0.5f + float(aux1 >> 28u)) * 0.25f;
  const uint q2 = uint(ggml_ld_u16(blk + 2u + ib32 * 8u + l0));
  const uint idx0 = q2 & 0xFFu, idx1 = q2 >> 8u;
  const uint s0 = m5_grp_iq2_sign_byte((aux1 >> (7u * l0)) & 127u);
  const uint s1 = m5_grp_iq2_sign_byte((aux1 >> (7u * (l0 + 1u))) & 127u);
  const uint g00 = USE_TG_LUT ? tg_lut[2u * idx0]      : kGgmlIq2xxsGrid[2u * idx0];
  const uint g01 = USE_TG_LUT ? tg_lut[2u * idx0 + 1u] : kGgmlIq2xxsGrid[2u * idx0 + 1u];
  const uint g10 = USE_TG_LUT ? tg_lut[2u * idx1]      : kGgmlIq2xxsGrid[2u * idx1];
  const uint g11 = USE_TG_LUT ? tg_lut[2u * idx1 + 1u] : kGgmlIq2xxsGrid[2u * idx1 + 1u];
  dst[0] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g00)) * db), s0 & 0xFu, tg_sxor);
  dst[1] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g01)) * db), s0 >> 4u,  tg_sxor);
  dst[2] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g10)) * db), s1 & 0xFu, tg_sxor);
  dst[3] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g11)) * db), s1 >> 4u,  tg_sxor);
  return;
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 18
  const device uint8_t* blk = w_row + ulong(sb) * 98ULL;
  const float d = ggml_ld_f16(blk);
  const uint aux32 = ggml_ld_u32(blk + 66u + ib32 * 4u);
  const float db = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
  const uint q4 = ggml_ld_u32(blk + 2u + ib32 * 8u + 2u * l0);
  const uint s0 = m5_grp_iq2_sign_byte((aux32 >> (7u * l0)) & 127u);
  const uint s1 = m5_grp_iq2_sign_byte((aux32 >> (7u * (l0 + 1u))) & 127u);
  const uint g0a = USE_TG_LUT ? tg_lut[q4 & 0xFFu]          : kGgmlIq3xxsGrid[q4 & 0xFFu];
  const uint g0b = USE_TG_LUT ? tg_lut[(q4 >> 8u) & 0xFFu]  : kGgmlIq3xxsGrid[(q4 >> 8u) & 0xFFu];
  const uint g1a = USE_TG_LUT ? tg_lut[(q4 >> 16u) & 0xFFu] : kGgmlIq3xxsGrid[(q4 >> 16u) & 0xFFu];
  const uint g1b = USE_TG_LUT ? tg_lut[q4 >> 24u]           : kGgmlIq3xxsGrid[q4 >> 24u];
  dst[0] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g0a)) * db), s0 & 0xFu, tg_sxor);
  dst[1] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g0b)) * db), s0 >> 4u,  tg_sxor);
  dst[2] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g1a)) * db), s1 & 0xFu, tg_sxor);
  dst[3] = m5_grp_sxor_h4(half4(float4(as_type<uchar4>(g1b)) * db), s1 >> 4u,  tg_sxor);
  return;
#else
  (void)sb; (void)ib32;
  float4 lo, hi;
  ggml_decode_8(ggml_type, w_row, b32, l0, nullptr, nullptr, lo, hi);
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 0 || OXIL_GGML_FIXED_TYPE == 30
  dst[0] = half4(metal::clamp(lo, -65504.0f, 65504.0f));
  dst[1] = half4(metal::clamp(hi, -65504.0f, 65504.0f));
#else
  dst[0] = half4(lo);
  dst[1] = half4(hi);
#endif
  ggml_decode_8(ggml_type, w_row, b32, l0 + 1u, nullptr, nullptr, lo, hi);
#if !defined(OXIL_GGML_FIXED_TYPE) || OXIL_GGML_FIXED_TYPE == 0 || OXIL_GGML_FIXED_TYPE == 30
  dst[2] = half4(metal::clamp(lo, -65504.0f, 65504.0f));
  dst[3] = half4(metal::clamp(hi, -65504.0f, 65504.0f));
#else
  dst[2] = half4(lo);
  dst[3] = half4(hi);
#endif
#endif
}

inline void m5_ggml_mma_step_32x64(
    threadgroup M5GgmlGrpSmem& smem,
    uint sg_m, uint sg_n, bool ok_m0, bool ok_m1,
    thread simdgroup_float8x8 (&acc)[2][4]) {
  if (!ok_m0) return;
#pragma unroll
  for (uint kk = 0u; kk < 64u; kk += 8u) {
    simdgroup_half8x8 ma0, mb[4];
    simdgroup_load(ma0, &smem.ab.As[sg_m][kk], 68u);
#pragma unroll
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8u][kk], 68u, ulong2(0), true);
#pragma unroll
    for (uint j = 0u; j < 4u; ++j)
      simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
    if (ok_m1) {
      simdgroup_half8x8 ma1;
      simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][kk], 68u);
#pragma unroll
      for (uint j = 0u; j < 4u; ++j)
        simdgroup_multiply_accumulate(acc[1][j], ma1, mb[j], acc[1][j]);
    }
  }
}

// 1x4 SG layout along N (`sg_m = 0`, `sg_n = sg * 16`): ALL 4 SGs active for `nb = 1..16`!
inline void m5_ggml_mma_step_16x64(
    threadgroup M5GgmlGrpSmem16& smem,
    uint sg_n, bool ok_m1,
    thread simdgroup_float8x8 (&acc)[2][2]) {
#pragma unroll
  for (uint kk = 0u; kk < 64u; kk += 8u) {
    simdgroup_half8x8 ma0, mb0, mb1;
    simdgroup_load(ma0, &smem.ab.As[0][kk], 68u);
    simdgroup_load(mb0, &smem.ab.Bs[sg_n][kk], 68u, ulong2(0), true);
    simdgroup_load(mb1, &smem.ab.Bs[sg_n + 8u][kk], 68u, ulong2(0), true);
    simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
    simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
    if (ok_m1) {
      simdgroup_half8x8 ma1;
      simdgroup_load(ma1, &smem.ab.As[8][kk], 68u);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
  }
}

// Grouped M-tile W1 (BM=32, BN=64, BK=64) with fast fused unpack + 2 TGs/CU occupancy.
kernel void oxil_m5_moe_w1_ggml_grp(
    const device ushort* latent_in [[buffer(0)]],
    const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(3)]],
    device ushort* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.inter_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const M5GgmlExpertPtrs ep = eptrs[td.x];

  threadgroup M5GgmlGrpSmem smem;
  threadgroup uint batch_sl[32];
  threadgroup uint batch_row[32];
  threadgroup ushort4 tg_sxor[16];
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_row[tid] = (tid < nb) ? (sl / p.top_k) : 0u;
  }
  if (tid < 16u) {
    tg_sxor[tid] = (ushort4(tid) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u);
  }
  OXIL_GRP32_SETUP_LUT(tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_b = ggml_row_bytes(ep.w1_type, p.latent_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w1);
  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  const bool ok_m0 = (sg_m < nb);
  const bool ok_m1 = (sg_m + 8u < nb);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint g = 0u; g < (p.latent_dim >> 6u); ++g) {
    m5_ggml_load_as32(latent_in, batch_row, nb, p.latent_dim, g << 6u, tid, smem.ab.As);
    m5_ggml_unpack16_fast<OXIL_GRP32_HAS_LUT != 0>(
        ep.w1_type, base, row_b, n0 + b_r, p.inter_dim, g, b_q, b_r, tg_lut, tg_sxor, smem.ab.Bs);
    m5_ggml_unpack16_fast<OXIL_GRP32_HAS_LUT != 0>(
        ep.w1_type, base, row_b, n0 + b_r + 32u, p.inter_dim, g, b_q, b_r + 32u, tg_lut, tg_sxor, smem.ab.Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m5_ggml_mma_step_32x64(smem, sg_m, sg_n, ok_m0, ok_m1, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ok_m0) {
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[0][j], &smem.Cs[sg_m][sg_n + j * 8u], 64u);
    if (ok_m1) {
      for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[1][j], &smem.Cs[sg_m + 8u][sg_n + j * 8u], 64u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nb * 64u; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gn = n0 + c;
    if (gn < p.inter_dim) {
      mid_out[size_t(batch_sl[r]) * size_t(p.inter_dim) + size_t(gn)] =
          m5_bf16_st(m5_clamped_relu2(smem.Cs[r][c], p.clamp_scale, p.inv_clamp));
    }
  }
}

// Grouped M-tile W2 (BM=32, BN=64, BK=64) with fast fused unpack + 2 TGs/CU occupancy.
kernel void oxil_m5_moe_w2_ggml_grp(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(4)]],
    device ushort* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.latent_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const M5GgmlExpertPtrs ep = eptrs[td.x];

  threadgroup M5GgmlGrpSmem smem;
  threadgroup uint batch_sl[32];
  threadgroup float batch_rw[32];
  threadgroup ushort4 tg_sxor[16];
  if (tid < 32u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_rw[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
  }
  if (tid < 16u) {
    tg_sxor[tid] = (ushort4(tid) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u);
  }
  OXIL_GRP32_SETUP_LUT(tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_b = ggml_row_bytes(ep.w2_type, p.inter_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w2);
  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  const bool ok_m0 = (sg_m < nb);
  const bool ok_m1 = (sg_m + 8u < nb);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint g = 0u; g < (p.inter_dim >> 6u); ++g) {
    m5_ggml_load_as32(mid_in, batch_sl, nb, p.inter_dim, g << 6u, tid, smem.ab.As);
    m5_ggml_unpack16_fast<OXIL_GRP32_HAS_LUT != 0>(
        ep.w2_type, base, row_b, n0 + b_r, p.latent_dim, g, b_q, b_r, tg_lut, tg_sxor, smem.ab.Bs);
    m5_ggml_unpack16_fast<OXIL_GRP32_HAS_LUT != 0>(
        ep.w2_type, base, row_b, n0 + b_r + 32u, p.latent_dim, g, b_q, b_r + 32u, tg_lut, tg_sxor, smem.ab.Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m5_ggml_mma_step_32x64(smem, sg_m, sg_n, ok_m0, ok_m1, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ok_m0) {
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[0][j], &smem.Cs[sg_m][sg_n + j * 8u], 64u);
    if (ok_m1) {
      for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[1][j], &smem.Cs[sg_m + 8u][sg_n + j * 8u], 64u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nb * 64u; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gn = n0 + c;
    if (gn < p.latent_dim) {
      slot_out[size_t(batch_sl[r]) * size_t(p.latent_dim) + size_t(gn)] =
          m5_bf16_st(smem.Cs[r][c] * batch_rw[r]);
    }
  }
}

// Grouped M-tile W1 (BM=16, BN=64, BK=64, 1x4 SG layout): ALL 4 SGs active + 4KB SRAM LUT (<16KB!).
kernel void oxil_m5_moe_w1_ggml_grp_m16(
    const device ushort* latent_in [[buffer(0)]],
    const device uint2* tile_descs [[buffer(1)]],
    const device uint* sorted_slots [[buffer(2)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(3)]],
    device ushort* mid_out [[buffer(4)]],
    constant M5MoeGrpParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.inter_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const M5GgmlExpertPtrs ep = eptrs[td.x];

  threadgroup M5GgmlGrpSmem16 smem;
  threadgroup uint batch_sl[16];
  threadgroup uint batch_row[16];
  threadgroup ushort4 tg_sxor[16];
  if (tid < 16u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_row[tid] = (tid < nb) ? (sl / p.top_k) : 0u;
    tg_sxor[tid] = (ushort4(tid) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u);
  }
  OXIL_GRP16_SETUP_LUT(tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_b = ggml_row_bytes(ep.w1_type, p.latent_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w1);
  const uint sg_n = sg * 16u;
  const bool ok_m1 = (8u < nb);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 2u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint g = 0u; g < (p.latent_dim >> 6u); ++g) {
    m5_ggml_load_as16(latent_in, batch_row, nb, p.latent_dim, g << 6u, tid, smem.ab.As);
    m5_ggml_unpack16_fast<OXIL_GRP16_HAS_LUT != 0>(
        ep.w1_type, base, row_b, n0 + b_r, p.inter_dim, g, b_q, b_r, tg_lut, tg_sxor, smem.ab.Bs);
    m5_ggml_unpack16_fast<OXIL_GRP16_HAS_LUT != 0>(
        ep.w1_type, base, row_b, n0 + b_r + 32u, p.inter_dim, g, b_q, b_r + 32u, tg_lut, tg_sxor, smem.ab.Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m5_ggml_mma_step_16x64(smem, sg_n, ok_m1, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc[0][0], &smem.Cs[0][sg_n], 64u);
  simdgroup_store(acc[0][1], &smem.Cs[0][sg_n + 8u], 64u);
  if (ok_m1) {
    simdgroup_store(acc[1][0], &smem.Cs[8][sg_n], 64u);
    simdgroup_store(acc[1][1], &smem.Cs[8][sg_n + 8u], 64u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nb * 64u; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gn = n0 + c;
    if (gn < p.inter_dim) {
      mid_out[size_t(batch_sl[r]) * size_t(p.inter_dim) + size_t(gn)] =
          m5_bf16_st(m5_clamped_relu2(smem.Cs[r][c], p.clamp_scale, p.inv_clamp));
    }
  }
}

// Grouped M-tile W2 (BM=16, BN=64, BK=64, 1x4 SG layout): ALL 4 SGs active + 4KB SRAM LUT (<16KB!).
kernel void oxil_m5_moe_w2_ggml_grp_m16(
    const device ushort* mid_in [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    const device M5GgmlExpertPtrs* eptrs [[buffer(4)]],
    device ushort* slot_out [[buffer(5)]],
    constant M5MoeGrpParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.latent_dim) return;
  const uint2 td = tile_descs[tgp.y];
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const M5GgmlExpertPtrs ep = eptrs[td.x];

  threadgroup M5GgmlGrpSmem16 smem;
  threadgroup uint batch_sl[16];
  threadgroup float batch_rw[16];
  threadgroup ushort4 tg_sxor[16];
  if (tid < 16u) {
    const uint sl = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
    batch_sl[tid] = sl;
    batch_rw[tid] = (tid < nb) ? topk_weights[sl] : 0.0f;
    tg_sxor[tid] = (ushort4(tid) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u);
  }
  OXIL_GRP16_SETUP_LUT(tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_b = ggml_row_bytes(ep.w2_type, p.inter_dim);
  const device uint8_t* base = reinterpret_cast<const device uint8_t*>(ep.w2);
  const uint sg_n = sg * 16u;
  const bool ok_m1 = (8u < nb);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 2u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint g = 0u; g < (p.inter_dim >> 6u); ++g) {
    m5_ggml_load_as16(mid_in, batch_sl, nb, p.inter_dim, g << 6u, tid, smem.ab.As);
    m5_ggml_unpack16_fast<OXIL_GRP16_HAS_LUT != 0>(
        ep.w2_type, base, row_b, n0 + b_r, p.latent_dim, g, b_q, b_r, tg_lut, tg_sxor, smem.ab.Bs);
    m5_ggml_unpack16_fast<OXIL_GRP16_HAS_LUT != 0>(
        ep.w2_type, base, row_b, n0 + b_r + 32u, p.latent_dim, g, b_q, b_r + 32u, tg_lut, tg_sxor, smem.ab.Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m5_ggml_mma_step_16x64(smem, sg_n, ok_m1, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc[0][0], &smem.Cs[0][sg_n], 64u);
  simdgroup_store(acc[0][1], &smem.Cs[0][sg_n + 8u], 64u);
  if (ok_m1) {
    simdgroup_store(acc[1][0], &smem.Cs[8][sg_n], 64u);
    simdgroup_store(acc[1][1], &smem.Cs[8][sg_n + 8u], 64u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nb * 64u; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gn = n0 + c;
    if (gn < p.latent_dim) {
      slot_out[size_t(batch_sl[r]) * size_t(p.latent_dim) + size_t(gn)] =
          m5_bf16_st(smem.Cs[r][c] * batch_rw[r]);
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
