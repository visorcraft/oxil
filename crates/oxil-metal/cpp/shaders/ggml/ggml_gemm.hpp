#pragma once

#include "ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

// High-occupancy fused on-the-fly GGML dense prefill MMA kernel (`BM=32, BN=64, BK=64`):
// Uses `constant`-cache grids (`0 B` SRAM LUT -> `13.1 KB` total < `16 KB` -> 2 TGs/CU!),
// L2 `SW=4` band swizzle, `128 B` `tg_sxor[16]` + 1-cycle `popcount` signs, and single-scale
// fused 16-element unpack into SRAM `Bs[64][68]` with FP32 `simdgroup_float8x8` accumulators.
inline std::string build_ggml_gemm_source(int fixed_type = -1) {
  std::string src = build_ggml_dequant_source(fixed_type, /*use_const_lut=*/true);
  src += R"(
struct GgmlDenseGemmParams {
  uint T;
  uint N;
  uint K;
  uint ggml_type;
  uint apply_relu2;
  uint out_f32;
  float clamp_scale;
  float inv_clamp_scale;
};

union GgmlDenseSmem {
  struct {
    half As[32][68];
    half Bs[64][68];
  } ab;
  float Cs[32][64];
};

inline uint ggml_dense_iq2_sign_byte(uint idx7) {
  return idx7 | ((popcount(idx7) & 1u) << 7u);
}

inline half4 ggml_dense_sxor_h4(half4 v, uint snib, const threadgroup ushort4* sxor) {
  return as_type<half4>(as_type<ushort4>(v) ^ sxor[snib]);
}

inline void ggml_dense_load_as32(
    const device ushort* x_in,
    uint t0, uint nt, uint K, uint kb, uint tid,
    threadgroup half (&As)[32][68]) {
  const uint n_loads = (nt > 24u) ? 512u : ((nt > 16u) ? 384u : ((nt > 8u) ? 256u : 128u));
  for (uint idx = tid; idx < n_loads; idx += 128u) {
    const uint a_r = idx >> 4u;
    const uint a_c = (idx & 15u) << 2u;
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&As[a_r][a_c]);
    if (a_r < nt) {
      const ushort4 v = *reinterpret_cast<const device ushort4*>(
          x_in + size_t(t0 + a_r) * size_t(K) + size_t(kb + a_c));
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

inline void ggml_dense_unpack16_rowmajor64(
    uint ggml_type, const device uint8_t* base, ulong row_b, uint gn, uint N,
    uint g, uint q, uint r, const threadgroup ushort4* tg_sxor,
    threadgroup half (&Bs)[64][68]) {
  (void)tg_sxor;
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
  const uint s0 = ggml_dense_iq2_sign_byte(q0 >> 9u);
  const uint s1 = ggml_dense_iq2_sign_byte(q1 >> 9u);
  dst[0] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq2xsGrid[2u * idx0]))      * dl), s0 & 0xFu, tg_sxor);
  dst[1] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq2xsGrid[2u * idx0 + 1u])) * dl), s0 >> 4u,  tg_sxor);
  dst[2] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq2xsGrid[2u * idx1]))      * dl), s1 & 0xFu, tg_sxor);
  dst[3] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq2xsGrid[2u * idx1 + 1u])) * dl), s1 >> 4u,  tg_sxor);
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
  dst[0] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq2sGrid[2u * idx0]))      * dl), s0 & 0xFu, tg_sxor);
  dst[1] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq2sGrid[2u * idx0 + 1u])) * dl), s0 >> 4u,  tg_sxor);
  dst[2] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq2sGrid[2u * idx1]))      * dl), s1 & 0xFu, tg_sxor);
  dst[3] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq2sGrid[2u * idx1 + 1u])) * dl), s1 >> 4u,  tg_sxor);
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
  const uint i0a = (q4 & 0xFFu)          | ((qh_b << (8u - 2u * l0)) & 256u);
  const uint i0b = ((q4 >> 8u)  & 0xFFu) | ((qh_b << (7u - 2u * l0)) & 256u);
  const uint i1a = ((q4 >> 16u) & 0xFFu) | ((qh_b << (6u - 2u * l0)) & 256u);
  const uint i1b = (q4 >> 24u)           | ((qh_b << (5u - 2u * l0)) & 256u);
  dst[0] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq3sGrid[i0a])) * db), s2 & 0xFu,         tg_sxor);
  dst[1] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq3sGrid[i0b])) * db), (s2 >> 4u) & 0xFu, tg_sxor);
  dst[2] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq3sGrid[i1a])) * db), (s2 >> 8u) & 0xFu, tg_sxor);
  dst[3] = ggml_dense_sxor_h4(half4(float4(as_type<uchar4>(kGgmlIq3sGrid[i1b])) * db), s2 >> 12u,         tg_sxor);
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

// Grid: {ceil(N / 64), ceil(T / 32), 1}, TG: {128, 1, 1}.
kernel void oxil_ggml_gemm_mma(
    const device ushort* x_in [[buffer(0)]],
    const device uint8_t* w_in [[buffer(1)]],
    device uint8_t* y_out [[buffer(2)]],
    constant GgmlDenseGemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint SW = 4u;
  const uint grid_n = (p.N + 63u) >> 6u;
  const uint grid_m = (p.T + 31u) >> 5u;
  const uint lin = tgp.y * grid_n + tgp.x;
  const uint grp = lin / (SW * grid_n);
  const uint rem = lin - grp * (SW * grid_n);
  const uint sw_m = metal::min(SW, grid_m - grp * SW);
  const uint t0 = (grp * SW + (rem % sw_m)) * 32u;
  const uint n0 = (rem / sw_m) * 64u;
  if (n0 >= p.N || t0 >= p.T) return;
  const uint nt = min(32u, p.T - t0);

  threadgroup GgmlDenseSmem smem;
  threadgroup ushort4 tg_sxor[16];
  if (tid < 16u) {
    tg_sxor[tid] = (ushort4(tid) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_b = ggml_row_bytes(p.ggml_type, p.K);
  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  const bool ok_m0 = (sg_m < nt);
  const bool ok_m1 = (sg_m + 8u < nt);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint g = 0u; g < (p.K >> 6u); ++g) {
    ggml_dense_load_as32(x_in, t0, nt, p.K, g << 6u, tid, smem.ab.As);
    ggml_dense_unpack16_rowmajor64(p.ggml_type, w_in, row_b, n0 + b_r, p.N, g, b_q, b_r, tg_sxor, smem.ab.Bs);
    ggml_dense_unpack16_rowmajor64(p.ggml_type, w_in, row_b, n0 + b_r + 32u, p.N, g, b_q, b_r + 32u, tg_sxor, smem.ab.Bs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ok_m0) {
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ok_m0) {
    for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[0][j], &smem.Cs[sg_m][sg_n + j * 8u], 64u);
    if (ok_m1) {
      for (uint j = 0u; j < 4u; ++j) simdgroup_store(acc[1][j], &smem.Cs[sg_m + 8u][sg_n + j * 8u], 64u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nt * 64u; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gn = n0 + c;
    if (gn >= p.N) continue;
    float v = smem.Cs[r][c];
    if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
    const ulong out_idx = ulong(t0 + r) * ulong(p.N) + ulong(gn);
    if (p.out_f32 != 0u) {
      reinterpret_cast<device float*>(y_out)[out_idx] = v;
    } else {
      reinterpret_cast<device ushort*>(y_out)[out_idx] = m5_bf16_st(v);
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
