#pragma once

#include "mistral5_common.hpp"

#include <string>

namespace oxil::metal {

// High-throughput `simdgroup_matrix` tiled GEMM for pre-dequantized FP16 weight tiles [N, K]:
// Identical geometry to `oxil_m5_bf16_gemm_mma` (BM=64, BN=64, BK=32, L2 SW=4 band swizzle,
// 10.0 KB SRAM -> 2 TGs/core!), but loads pre-clamped `half4` weights directly into `Bs` with
// ZERO BF16->FP32->clamp->FP16 conversion per M-tile AND 11-bit mantissa precision (vs 8-bit BF16)!
// Grid: {ceil(N/64), ceil(T/64), 1}, TG: {128, 1, 1}.
inline std::string build_mistral5_f16_gemm_source() {
  std::string src = build_mistral5_preamble();
  src += R"(
struct M5F16GemmParams {
  uint T;
  uint N;
  uint K;
  uint apply_relu2;
  uint out_f32;
  uint col_start;
  uint y_stride;
  uint pad0;
  float clamp_scale;
  float inv_clamp_scale;
};

kernel void oxil_m5_f16_gemm_mma(
    const device ushort* x [[buffer(0)]],
    const device half* w [[buffer(1)]],
    device uint8_t* y_raw [[buffer(2)]],
    constant M5F16GemmParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 64u, BN = 64u, BK = 32u, STRIDE = 40u, SW = 4u;
  const uint grid_n = (p.N + 63u) >> 6u;
  const uint grid_m = (p.T + 63u) >> 6u;
  const uint lin = tgp.y * grid_n + tgp.x;
  const uint grp = lin / (SW * grid_n);
  const uint rem = lin - grp * (SW * grid_n);
  const uint sw_m = metal::min(SW, grid_m - grp * SW);
  const uint m0 = (grp * SW + (rem % sw_m)) * BM;
  const uint n0 = (rem / sw_m) * BN;
  if (n0 >= p.N || m0 >= p.T) return;

  alignas(16) threadgroup half As[BM * STRIDE];
  alignas(16) threadgroup half Bs[BN * STRIDE];

  const uint sg_m = (sg >> 1u) * 32u;
  const uint sg_n = (sg & 1u) * 32u;
  const uint lane = tid & 31u;
  const uint r0 = tid >> 3u;
  const uint c4 = (tid & 7u) << 2u;

  simdgroup_float8x8 acc[4][4];
#pragma unroll
  for (uint i = 0u; i < 4u; ++i)
#pragma unroll
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (uint kb = 0u; kb < p.K; kb += BK) {
    const uint gk = kb + c4;
    const bool k_ok = ((gk + 3u) < p.K);
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint r = s * 16u + r0;
      const uint gm = m0 + r;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(As + r * STRIDE + c4);
      if (gm < p.T && k_ok) {
        const float4 xf = m5_bf16x4_ld(*reinterpret_cast<const device ushort4*>(
            x + size_t(gm) * size_t(p.K) + size_t(gk)));
        *dst = half4(metal::clamp(xf, -65504.0f, 65504.0f));
      } else {
        *dst = half4(0.0h);
      }
    }
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint r = s * 16u + r0;
      const uint gn = n0 + r;
      threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(Bs + r * STRIDE + c4);
      if (gn < p.N && k_ok) {
        *dst = *reinterpret_cast<const device half4*>(w + size_t(gn) * size_t(p.K) + size_t(gk));
      } else {
        *dst = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup half* xs_sg = As + sg_m * STRIDE;
    const threadgroup half* ws_sg = Bs + sg_n * STRIDE;
#pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 ma[4], mb[4];
#pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        simdgroup_load(ma[i], xs_sg + (i * 8u) * STRIDE + kk, STRIDE);
        simdgroup_load(mb[i], ws_sg + (i * 8u) * STRIDE + kk, STRIDE, ulong2(0), true);
      }
#pragma unroll
      for (uint i = 0u; i < 4u; ++i)
#pragma unroll
        for (uint j = 0u; j < 4u; ++j)
          simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(As) + sg * 256u;
  const uint m_sg = m0 + sg_m;
  const uint n_sg = n0 + sg_n;
  for (uint im = 0u; im < 4u; ++im) {
    const uint m_row_base = m_sg + im * 8u;
    const bool sg_ok = (m_row_base < p.T);
    if (sg_ok) {
      simdgroup_store(acc[im][0], out_s + 0u,   8u);
      simdgroup_store(acc[im][1], out_s + 64u,  8u);
      simdgroup_store(acc[im][2], out_s + 128u, 8u);
      simdgroup_store(acc[im][3], out_s + 192u, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_ok) {
      const uint m_cnt = metal::min(8u, p.T - m_row_base);
      for (uint e = lane; e < 64u; e += 32u) {
        const uint r = e >> 3u, c = e & 7u;
        if (r < m_cnt) {
          const size_t row_off = size_t(m_row_base + r) * size_t(p.y_stride) + size_t(p.col_start);
#pragma unroll
          for (uint j = 0u; j < 4u; ++j) {
            const uint gn = n_sg + j * 8u + c;
            if (gn < p.N) {
              float v = out_s[j * 64u + e];
              if (p.apply_relu2 != 0u) v = m5_clamped_relu2(v, p.clamp_scale, p.inv_clamp_scale);
              if (p.out_f32 != 0u) reinterpret_cast<device float*>(y_raw)[row_off + size_t(gn)] = v;
              else reinterpret_cast<device ushort*>(y_raw)[row_off + size_t(gn)] = m5_bf16_st(v);
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
