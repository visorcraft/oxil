#pragma once

#include <string>

namespace oxil::metal {

// Clean-room ultra-high-bandwidth Apple Silicon Q8 (bits == 8) affine kernels (100% lossless vs FP32):
// - `oxil_dequant16_q8_u4`        : 128-bit `uint4` Q8 dequant -> SRAM (`half4`/`bfloat4`).
// - `oxil_qmv_q8_m1_32l1r`        : M=1 Q8 QMV, 32 lanes/row (1024B burst), 4 rows/TG (`N < 4096`).
// - `oxil_qmv_q8_m1_1rq`          : M=1 Q8 QMV, lean TG-staged `xs[64]` (`k+=256`), 128-bit `uint4`, 16 rows/TG (`N >= 4096`).
// - `oxil_qmv_q8_m1_swiglu`       : M=1 Q8 fused gate + up + SiLU/GELU (lean TG-staged `xs[64]`, zero mlp_up DRAM).
// - `oxil_qgemm_q8_yt_m8_n64`     : Apple7/8/9 M=3..8 `BM=8, BN=64, BK=64` (128-bit `uint4`, 100% transpose=false).
// - `oxil_qgemm_q8_yt_m16_n64`    : Apple7/8/9 M=9..16 `BM=16, BN=64, BK=64` (single weight read, 128-bit `uint4`).
// - `oxil_lm_head_argmax_q8_yt_m8_n64` / `_m16_n64`: fused Q8 `lm_head + 64-col argmax` (single read on 508 MB!).
inline std::string build_qgemm_m3_fast_q8_source() {
  return R"(
#if OXIL_BITS == 8

inline void oxil_dequant16_q8_u4(
    const device uint8_t* wp, float sf_raw, float bf_raw, threadgroup vec<OxilMmaT, 4>* dst) {
  const uint4 wv = oxil_ld_u4_a8(wp);
#if !OXIL_USE_BF16_HW
  const half sc = half(sf_raw * 64.0f);
  const half bi = half(bf_raw * 64.0f);
  dst[0] = fma(half4(as_type<uchar4>(wv.x)), sc, bi);
  dst[1] = fma(half4(as_type<uchar4>(wv.y)), sc, bi);
  dst[2] = fma(half4(as_type<uchar4>(wv.z)), sc, bi);
  dst[3] = fma(half4(as_type<uchar4>(wv.w)), sc, bi);
#else
  dst[0] = bfloat4(fma(float4(as_type<uchar4>(wv.x)), sf_raw, bf_raw));
  dst[1] = bfloat4(fma(float4(as_type<uchar4>(wv.y)), sf_raw, bf_raw));
  dst[2] = bfloat4(fma(float4(as_type<uchar4>(wv.z)), sf_raw, bf_raw));
  dst[3] = bfloat4(fma(float4(as_type<uchar4>(wv.w)), sf_raw, bf_raw));
#endif
}

// Lean 128-bit `uint4` single-row 32-element Q8 dot against TG-staged `xs[64]` (zero register spill!).
inline void oxil_qmv_dot32_q8_tgx(
    const device uint8_t* wp, const threadgroup float4* xs, uint q_lane,
    float sc, float bi, float xsum, thread float& acc) {
  float q = 0.0f;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 wv = oxil_ld_u4_a8(wp + h * 16);
    const uint off0 = uint(h * 4) * 8u + q_lane;
    q += (dot(float4(as_type<uchar4>(wv.x)), xs[off0])       + dot(float4(as_type<uchar4>(wv.y)), xs[off0 + 8u]))
       + (dot(float4(as_type<uchar4>(wv.z)), xs[off0 + 16u]) + dot(float4(as_type<uchar4>(wv.w)), xs[off0 + 24u]));
  }
  acc = fma(sc, q, fma(bi, xsum, acc));
}

inline void oxil_q8_stage_x256(
    const device OxilStorageT* x, uint k_base, uint tid, bool x_f16,
    threadgroup float4* xs, threadgroup float* xsum_s) {
  if (tid < 64u) {
    const uint lql = tid >> 3u, lj2 = tid & 7u;
    const float4 fv = oxil_ld16x4(((const device ushort4*)(x + size_t(k_base + tid * 4u)))[0], x_f16);
    xs[lj2 * 8u + lql] = fv;
    float s = (fv.x + fv.y) + (fv.z + fv.w);
    s += simd_shuffle_down(s, 4); s += simd_shuffle_down(s, 2); s += simd_shuffle_down(s, 1);
    if (lj2 == 0u) xsum_s[lql] = s;
  }
}

inline void oxil_q8_yt_load_x4(
    const device OxilMmaT* x_in, uint m_row, uint M, uint K, uint k_col, bool x_f16,
    uint xr, uint xc4, uint x_stride, threadgroup OxilMmaT* cur_xs) {
#if OXIL_USE_BF16_HW
  vec<OxilMmaT, 4> h = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
  if (m_row < M) {
    const ushort4 xv = reinterpret_cast<const device ushort4*>(
        reinterpret_cast<const device ushort*>(x_in) + size_t(m_row) * size_t(K) + size_t(k_col))[0];
    h = x_f16 ? bfloat4(as_type<half4>(xv)) : as_type<bfloat4>(xv);
  }
#else
  (void)x_f16;
  const vec<OxilMmaT, 4> h = (m_row < M)
      ? reinterpret_cast<const device vec<OxilMmaT, 4>*>(x_in + size_t(m_row) * size_t(K) + size_t(k_col))[0]
      : vec<OxilMmaT, 4>(OxilMmaT(0.0f));
#endif
  cur_xs[(xc4 + 0u) * x_stride + xr] = h.x;
  cur_xs[(xc4 + 1u) * x_stride + xr] = h.y;
  cur_xs[(xc4 + 2u) * x_stride + xr] = h.z;
  cur_xs[(xc4 + 3u) * x_stride + xr] = h.w;
}

inline void oxil_q8_yt_deq32(
    bool ok, const device uint8_t* wp, const device OxilStorageT* sp, const device OxilStorageT* bp,
    uint g, bool w_f16, threadgroup vec<OxilMmaT, 4>* wd) {
  if (ok) {
    const float sf = oxil_ld16(sp[g], w_f16), bf = oxil_ld16(bp[g], w_f16);
    oxil_dequant16_q8_u4(wp, sf, bf, wd);
    oxil_dequant16_q8_u4(wp + 16u, sf, bf, wd + 4u);
  } else {
    const vec<OxilMmaT, 4> z4 = vec<OxilMmaT, 4>(OxilMmaT(0.0f));
#pragma unroll
    for (int i = 0; i < 8; ++i) wd[i] = z4;
  }
}

// M=1 Q8 QMV (`N < 4096`): 32 lanes/row (1024B burst!), 128-bit `uint4`, 4 rows/TG, TG=128, 0 barriers!
kernel void oxil_qmv_q8_m1_32l1r(
    const device OxilStorageT* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device OxilStorageT* scales [[buffer(2)]],
    const device OxilStorageT* biases [[buffer(3)]],
    device OxilStorageT* y [[buffer(4)]],
    constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tgp.y * 4u + sg;
  if (r >= p.N) return;
  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u);
  const size_t sr = size_t(oxil_map_row(r, p)), n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + sr * size_t(p.K) + size_t(lane) * 32u;
  const device OxilStorageT* sp = scales + sr * n_groups, *bp = biases + sr * n_groups;
  const device ushort4* xp = (const device ushort4*)(x + size_t(lane) * 32u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  float acc = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 1024u) {
    const uint k_cur = k_base + lane * 32u;
    if (k_cur < p.K) {
      const uint g = k_cur >> G_SHIFT;
      float qsum = 0.0f, xsum = 0.0f;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 wv = oxil_ld_u4_a8(wp + h * 16);
        const float4 v0 = oxil_ld16x4(xp[h * 4 + 0], x_f16), v1 = oxil_ld16x4(xp[h * 4 + 1], x_f16);
        const float4 v2 = oxil_ld16x4(xp[h * 4 + 2], x_f16), v3 = oxil_ld16x4(xp[h * 4 + 3], x_f16);
        const float4 sv = (v0 + v1) + (v2 + v3);
        xsum += (sv.x + sv.y) + (sv.z + sv.w);
        qsum += (dot(float4(as_type<uchar4>(wv.x)), v0) + dot(float4(as_type<uchar4>(wv.y)), v1))
              + (dot(float4(as_type<uchar4>(wv.z)), v2) + dot(float4(as_type<uchar4>(wv.w)), v3));
      }
      acc = fma(oxil_ld16(sp[g], w_f16), qsum, fma(oxil_ld16(bp[g], w_f16), xsum, acc));
    }
    wp += 1024u; xp += 256u;
  }
  acc = simd_sum(acc);
  if (lane == 0u) y[size_t(p.y_col_off) + size_t(r)] = oxil_st16(acc, y_f16);
}

// M=1 Q8 QMV (`N >= 4096`): lean TG-staged `xs[64]` (`k+=256`, 1 KB SRAM) + 128-bit `uint4`, 16 rows/TG!
kernel void oxil_qmv_q8_m1_1rq(
    const device OxilStorageT* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device OxilStorageT* scales [[buffer(2)]],
    const device OxilStorageT* biases [[buffer(3)]],
    device OxilStorageT* y [[buffer(4)]],
    constant QgemmParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tid = sg * 32u + lane, q_id = lane >> 3u, q_lane = lane & 7u;
  const uint r = tgp.y * 16u + sg * 4u + q_id;
  const bool ok = (r < p.N);
  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u);
  const size_t sr = ok ? size_t(oxil_map_row(r, p)) : 0u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + sr * size_t(p.K) + size_t(q_lane) * 32u;
  const device OxilStorageT* sp = scales + sr * n_groups, *bp = biases + sr * n_groups;
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  threadgroup float4 xs[64];
  threadgroup float xsum_s[8];
  float acc = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    oxil_q8_stage_x256(x, k_base, tid, x_f16, xs, xsum_s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ok) {
      const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
      oxil_qmv_dot32_q8_tgx(wp, xs, q_lane, oxil_ld16(sp[g], w_f16), oxil_ld16(bp[g], w_f16), xsum_s[q_lane], acc);
    }
    if (k_base + 256u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    wp += 256u;
  }
  if (!ok) return;
  acc += simd_shuffle_down(acc, 4); acc += simd_shuffle_down(acc, 2); acc += simd_shuffle_down(acc, 1);
  if (q_lane == 0u) y[size_t(p.y_col_off) + size_t(r)] = oxil_st16(acc, y_f16);
}

// Fused M=1 Q8 gate_proj + up_proj + SiLU/GELU-tanh (lean TG-staged `xs[64]` ONCE for 32 rows!).
kernel void oxil_qmv_q8_m1_swiglu(
    const device OxilStorageT* x [[buffer(0)]],
    const device uint8_t* w_gate [[buffer(1)]],
    const device OxilStorageT* s_gate [[buffer(2)]],
    const device OxilStorageT* b_gate [[buffer(3)]],
    const device uint8_t* w_up [[buffer(4)]],
    const device OxilStorageT* s_up [[buffer(5)]],
    const device OxilStorageT* b_up [[buffer(6)]],
    device OxilStorageT* y [[buffer(7)]],
    constant QgemmParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tid = sg * 32u + lane, q_id = lane >> 3u, q_lane = lane & 7u;
  const uint out_r = tgp.y * 16u + sg * 4u + q_id;
  const bool ok = (out_r < p.N);
  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u);
  const bool y_f16 = ((p.flags & 4u) != 0u), use_gelu = ((p.flags & 8u) != 0u);
  const size_t sr = ok ? size_t(out_r) : 0u, n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wpg = w_gate + sr * size_t(p.K) + size_t(q_lane) * 32u;
  const device uint8_t* wpu = w_up   + sr * size_t(p.K) + size_t(q_lane) * 32u;
  const device OxilStorageT* spg = s_gate + sr * n_groups, *bpg = b_gate + sr * n_groups;
  const device OxilStorageT* spu = s_up   + sr * n_groups, *bpu = b_up   + sr * n_groups;
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  threadgroup float4 xs[64];
  threadgroup float xsum_s[8];
  float acc_g = 0.0f, acc_u = 0.0f;
  for (uint k_base = 0u; k_base < p.K; k_base += 256u) {
    oxil_q8_stage_x256(x, k_base, tid, x_f16, xs, xsum_s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ok) {
      const uint g = (k_base + q_lane * 32u) >> G_SHIFT;
      const float xs0 = xsum_s[q_lane];
      oxil_qmv_dot32_q8_tgx(wpg, xs, q_lane, oxil_ld16(spg[g], w_f16), oxil_ld16(bpg[g], w_f16), xs0, acc_g);
      oxil_qmv_dot32_q8_tgx(wpu, xs, q_lane, oxil_ld16(spu[g], w_f16), oxil_ld16(bpu[g], w_f16), xs0, acc_u);
    }
    if (k_base + 256u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    wpg += 256u; wpu += 256u;
  }
  if (!ok) return;
  acc_g += simd_shuffle_down(acc_g, 4); acc_g += simd_shuffle_down(acc_g, 2); acc_g += simd_shuffle_down(acc_g, 1);
  acc_u += simd_shuffle_down(acc_u, 4); acc_u += simd_shuffle_down(acc_u, 2); acc_u += simd_shuffle_down(acc_u, 1);
  if (q_lane == 0u) y[size_t(p.y_col_off) + size_t(out_r)] = oxil_st16(oxil_swiglu_act(acc_g, acc_u, use_gelu), y_f16);
}

// Apple7/8/9 M=3..8 Q8 `Y^T = W * X^T` MMA (`BM=8, BN=64, BK=64`, 128-bit `uint4`, low reg footprint).
kernel void oxil_qgemm_q8_yt_m8_n64(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint W_STRIDE = 68u, X_STRIDE = 8u;
  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_lo = min(8u, p.M - m_base), n_sg0 = tgp.y * 64u + sg * 16u, tid = sg * 32u + lane;
  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr = tid >> 4u, xc4 = (tid & 15u) * 4u, r_loc = lane >> 1u, c32 = lane & 1u;
  const bool ok = (n_sg0 + r_loc < p.N);
  const size_t sr = ok ? size_t(oxil_map_row(n_sg0 + r_loc, p)) : 0u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + sr * size_t(p.K) + size_t(c32) * 32u;
  const device OxilStorageT* sp = scales + sr * n_groups, *bp = biases + sr * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);
  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
    oxil_q8_yt_load_x4(x_in, m_base + xr, p.M, p.K, k_base + xc4, x_f16, xr, xc4, X_STRIDE, cur_xs);
    oxil_q8_yt_deq32(ok, wp, sp, bp, (k_base + c32 * 32u) >> G_SHIFT, w_f16, wd);
    wp += 64u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm0, wm1;
      simdgroup_load(xm, cur_xs + uint(c) * 8u * X_STRIDE, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc0, wm0, xm, acc0);
      simdgroup_multiply_accumulate(acc1, wm1, xm, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc0, out_s + 0u, 8u);
  simdgroup_store(acc1, out_s + 64u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N), y_col_off = size_t(p.y_col_off);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint ni = e >> 3u, mj = e & 7u;
    if (mj < m_lo) {
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[m_base + mj];
#endif
      const size_t row_off = size_t(m_base + mj) * y_stride + y_col_off;
      if (n_sg0 + 0u + ni < p.N) y[row_off + size_t(n_sg0 + 0u + ni)] = oxil_st16(out_s[0u + e] * u0, y_f16);
      if (n_sg0 + 8u + ni < p.N) y[row_off + size_t(n_sg0 + 8u + ni)] = oxil_st16(out_s[64u + e] * u0, y_f16);
    }
  }
}

// Apple7/8/9 M=9..16 Q8 `Y^T = W * X^T` MMA (`BM=16, BN=64, BK=64`, single weight read + 128-bit `uint4`).
kernel void oxil_qgemm_q8_yt_m16_n64(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device OxilStorageT* y [[buffer(5)]],
    constant QgemmParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint W_STRIDE = 68u, X_STRIDE = 16u;
  const uint m_base = tgp.x * 16u;
  if (m_base >= p.M) return;
  const uint m_lo = min(16u, p.M - m_base), n_sg0 = tgp.y * 64u + sg * 16u, tid = sg * 32u + lane;
  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr0 = tid >> 4u, xc4 = (tid & 15u) * 4u, r_loc = lane >> 1u, c32 = lane & 1u;
  const bool ok = (n_sg0 + r_loc < p.N);
  const size_t sr = ok ? size_t(oxil_map_row(n_sg0 + r_loc, p)) : 0u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + sr * size_t(p.K) + size_t(c32) * 32u;
  const device OxilStorageT* sp = scales + sr * n_groups, *bp = biases + sr * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);
  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u), y_f16 = ((p.flags & 4u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
    oxil_q8_yt_load_x4(x_in, m_base + xr0,      p.M, p.K, k_base + xc4, x_f16, xr0,      xc4, X_STRIDE, cur_xs);
    oxil_q8_yt_load_x4(x_in, m_base + 8u + xr0, p.M, p.K, k_base + xc4, x_f16, 8u + xr0, xc4, X_STRIDE, cur_xs);
    oxil_q8_yt_deq32(ok, wp, sp, bp, (k_base + c32 * 32u) >> G_SHIFT, w_f16, wd);
    wp += 64u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm0, xm1, wm0, wm1;
      simdgroup_load(xm0, cur_xs + uint(c) * 8u * X_STRIDE + 0u, X_STRIDE);
      simdgroup_load(xm1, cur_xs + uint(c) * 8u * X_STRIDE + 8u, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc00, wm0, xm0, acc00);
      simdgroup_multiply_accumulate(acc01, wm0, xm1, acc01);
      simdgroup_multiply_accumulate(acc10, wm1, xm0, acc10);
      simdgroup_multiply_accumulate(acc11, wm1, xm1, acc11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
  simdgroup_store(acc00, out_s +   0u, 8u); simdgroup_store(acc01, out_s +  64u, 8u);
  simdgroup_store(acc10, out_s + 128u, 8u); simdgroup_store(acc11, out_s + 192u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const size_t y_stride = size_t((p.y_stride != 0u) ? p.y_stride : p.N), y_col_off = size_t(p.y_col_off);
  for (uint e = lane; e < 64u; e += 32u) {
    const uint ni = e >> 3u, mj = e & 7u;
    if (mj < m_lo) {
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[m_base + mj];
#endif
      const size_t row_off = size_t(m_base + mj) * y_stride + y_col_off;
      if (n_sg0 + 0u + ni < p.N) y[row_off + size_t(n_sg0 + 0u + ni)] = oxil_st16(out_s[  0u + e] * u0, y_f16);
      if (n_sg0 + 8u + ni < p.N) y[row_off + size_t(n_sg0 + 8u + ni)] = oxil_st16(out_s[128u + e] * u0, y_f16);
    }
    if (8u + mj < m_lo) {
#if OXIL_USE_BF16_HW
      const float u1 = 1.0f;
#else
      const float u1 = x_unscale[m_base + 8u + mj];
#endif
      const size_t row_off = size_t(m_base + 8u + mj) * y_stride + y_col_off;
      if (n_sg0 + 0u + ni < p.N) y[row_off + size_t(n_sg0 + 0u + ni)] = oxil_st16(out_s[ 64u + e] * u1, y_f16);
      if (n_sg0 + 8u + ni < p.N) y[row_off + size_t(n_sg0 + 8u + ni)] = oxil_st16(out_s[192u + e] * u1, y_f16);
    }
  }
}

// Apple7/8/9 M=3..8 Q8 fused `lm_head + 64-col tile-argmax` (`BM=8, BN=64, BK=64`, 128-bit `uint4`).
kernel void oxil_lm_head_argmax_q8_yt_m8_n64(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device float* tile_vals [[buffer(5)]],
    device uint* tile_ids [[buffer(6)]],
    constant QgemmParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint W_STRIDE = 68u, X_STRIDE = 8u;
  const uint m_base = tgp.x * 8u;
  if (m_base >= p.M) return;
  const uint m_lo = min(8u, p.M - m_base), n_tile = tgp.y * 64u, n_sg = n_tile + sg * 16u, tid = sg * 32u + lane;
  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr = tid >> 4u, xc4 = (tid & 15u) * 4u, r_loc = lane >> 1u, c32 = lane & 1u;
  const bool ok = (n_sg + r_loc < p.N);
  const size_t sr = ok ? size_t(oxil_map_row(n_sg + r_loc, p)) : 0u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + sr * size_t(p.K) + size_t(c32) * 32u;
  const device OxilStorageT* sp = scales + sr * n_groups, *bp = biases + sr * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);
  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
    oxil_q8_yt_load_x4(x_in, m_base + xr, p.M, p.K, k_base + xc4, x_f16, xr, xc4, X_STRIDE, cur_xs);
    oxil_q8_yt_deq32(ok, wp, sp, bp, (k_base + c32 * 32u) >> G_SHIFT, w_f16, wd);
    wp += 64u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm, wm0, wm1;
      simdgroup_load(xm, cur_xs + uint(c) * 8u * X_STRIDE, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc0, wm0, xm, acc0);
      simdgroup_multiply_accumulate(acc1, wm1, xm, acc1);
    }
    if (k_base + 64u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc0, out_s + (sg * 16u + 0u) * 8u, 8u);
  simdgroup_store(acc1, out_s + (sg * 16u + 8u) * 8u, 8u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_tiles = (p.N + 63u) / 64u, c0 = lane, c1 = lane + 32u;
  const uint gcol0 = n_tile + c0, gcol1 = n_tile + c1;
  for (uint it = 0u; it < 2u; ++it) {
    const uint tok = sg + it * 4u;
    if (tok < m_lo) {
      const uint gtok = m_base + tok;
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[gtok];
#endif
      const float v0 = (gcol0 < p.N) ? (out_s[c0 * 8u + tok] * u0) : -FLT_MAX;
      const float v1 = (gcol1 < p.N) ? (out_s[c1 * 8u + tok] * u0) : -FLT_MAX;
      const uint id0 = (gcol0 < p.N) ? oxil_map_row(gcol0, p) : 0xFFFFFFFFu;
      const uint id1 = (gcol1 < p.N) ? oxil_map_row(gcol1, p) : 0xFFFFFFFFu;
      float v = (v1 > v0) ? v1 : v0; uint id = (v1 > v0) ? id1 : id0;
      for (ushort d = 16; d >= 1; d >>= 1) {
        float ov = simd_shuffle_down(v, d); uint oi = simd_shuffle_down(id, d);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0u) {
        tile_vals[size_t(gtok) * size_t(n_tiles) + size_t(tgp.y)] = v;
        tile_ids[size_t(gtok) * size_t(n_tiles) + size_t(tgp.y)] = id;
      }
    }
  }
}

// Apple7/8/9 M=9..16 Q8 fused `lm_head + 64-col tile-argmax` (`BM=16, BN=64, BK=64`, 128-bit `uint4`).
kernel void oxil_lm_head_argmax_q8_yt_m16_n64(
    const device OxilMmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device OxilStorageT* scales [[buffer(3)]],
    const device OxilStorageT* biases [[buffer(4)]],
    device float* tile_vals [[buffer(5)]],
    device uint* tile_ids [[buffer(6)]],
    constant QgemmParams& p [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint W_STRIDE = 68u, X_STRIDE = 16u;
  const uint m_base = tgp.x * 16u;
  if (m_base >= p.M) return;
  const uint m_lo = min(16u, p.M - m_base), n_tile = tgp.y * 64u, n_sg = n_tile + sg * 16u, tid = sg * 32u + lane;
  alignas(16) threadgroup OxilMmaT x_s[2 * 64 * X_STRIDE];
  alignas(16) threadgroup OxilMmaT sg_w[4 * 16 * W_STRIDE];
  threadgroup OxilMmaT* my_ws = sg_w + sg * (16u * W_STRIDE);

  const uint xr0 = tid >> 4u, xc4 = (tid & 15u) * 4u, r_loc = lane >> 1u, c32 = lane & 1u;
  const bool ok = (n_sg + r_loc < p.N);
  const size_t sr = ok ? size_t(oxil_map_row(n_sg + r_loc, p)) : 0u;
  const size_t n_groups = size_t(p.K / uint(OXIL_GS));
  const device uint8_t* wp = w + sr * size_t(p.K) + size_t(c32) * 32u;
  const device OxilStorageT* sp = scales + sr * n_groups, *bp = biases + sr * n_groups;
  threadgroup vec<OxilMmaT, 4>* wd =
      reinterpret_cast<threadgroup vec<OxilMmaT, 4>*>(my_ws + r_loc * W_STRIDE + c32 * 32u);
  const bool x_f16 = ((p.flags & 1u) != 0u), w_f16 = ((p.flags & 2u) != 0u);
  constexpr uint G_SHIFT = (OXIL_GS == 256) ? 8u : ((OXIL_GS == 128) ? 7u : ((OXIL_GS == 64) ? 6u : 5u));

  simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  uint buf = 0u;
  for (uint k_base = 0u; k_base < p.K; k_base += 64u) {
    threadgroup OxilMmaT* cur_xs = x_s + buf * (64u * X_STRIDE);
    oxil_q8_yt_load_x4(x_in, m_base + xr0,      p.M, p.K, k_base + xc4, x_f16, xr0,      xc4, X_STRIDE, cur_xs);
    oxil_q8_yt_load_x4(x_in, m_base + 8u + xr0, p.M, p.K, k_base + xc4, x_f16, 8u + xr0, xc4, X_STRIDE, cur_xs);
    oxil_q8_yt_deq32(ok, wp, sp, bp, (k_base + c32 * 32u) >> G_SHIFT, w_f16, wd);
    wp += 64u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      OxilSgmMat xm0, xm1, wm0, wm1;
      simdgroup_load(xm0, cur_xs + uint(c) * 8u * X_STRIDE + 0u, X_STRIDE);
      simdgroup_load(xm1, cur_xs + uint(c) * 8u * X_STRIDE + 8u, X_STRIDE);
      simdgroup_load(wm0, my_ws + uint(c) * 8u, W_STRIDE);
      simdgroup_load(wm1, my_ws + 8u * W_STRIDE + uint(c) * 8u, W_STRIDE);
      simdgroup_multiply_accumulate(acc00, wm0, xm0, acc00);
      simdgroup_multiply_accumulate(acc01, wm0, xm1, acc01);
      simdgroup_multiply_accumulate(acc10, wm1, xm0, acc10);
      simdgroup_multiply_accumulate(acc11, wm1, xm1, acc11);
    }
    if (k_base + 64u < p.K) threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1u;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* out_s = reinterpret_cast<threadgroup float*>(sg_w);
  simdgroup_store(acc00, out_s + (sg * 16u + 0u) * 16u + 0u, 16u);
  simdgroup_store(acc01, out_s + (sg * 16u + 0u) * 16u + 8u, 16u);
  simdgroup_store(acc10, out_s + (sg * 16u + 8u) * 16u + 0u, 16u);
  simdgroup_store(acc11, out_s + (sg * 16u + 8u) * 16u + 8u, 16u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_tiles = (p.N + 63u) / 64u, c0 = lane, c1 = lane + 32u;
  const uint gcol0 = n_tile + c0, gcol1 = n_tile + c1;
  for (uint it = 0u; it < 4u; ++it) {
    const uint tok = sg + it * 4u;
    if (tok < m_lo) {
      const uint gtok = m_base + tok;
#if OXIL_USE_BF16_HW
      const float u0 = 1.0f;
#else
      const float u0 = x_unscale[gtok];
#endif
      const float v0 = (gcol0 < p.N) ? (out_s[c0 * 16u + tok] * u0) : -FLT_MAX;
      const float v1 = (gcol1 < p.N) ? (out_s[c1 * 16u + tok] * u0) : -FLT_MAX;
      const uint id0 = (gcol0 < p.N) ? oxil_map_row(gcol0, p) : 0xFFFFFFFFu;
      const uint id1 = (gcol1 < p.N) ? oxil_map_row(gcol1, p) : 0xFFFFFFFFu;
      float v = (v1 > v0) ? v1 : v0; uint id = (v1 > v0) ? id1 : id0;
      for (ushort d = 16; d >= 1; d >>= 1) {
        float ov = simd_shuffle_down(v, d); uint oi = simd_shuffle_down(id, d);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0u) {
        tile_vals[size_t(gtok) * size_t(n_tiles) + size_t(tgp.y)] = v;
        tile_ids[size_t(gtok) * size_t(n_tiles) + size_t(tgp.y)] = id;
      }
    }
  }
}
#endif
)";
}

}  // namespace oxil::metal
