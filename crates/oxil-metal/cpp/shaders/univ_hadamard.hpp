#pragma once

#include <string>

namespace oxil::metal {

// Pure Metal 3.1/3.2/4.0 exact 512-point normalized Sylvester Fast Walsh-Hadamard Transform
// (`H_512 / sqrt(512)`), per-channel F32 `in_scale` / `out_scale` scaling, and in-place
// weightless RMSNorm for rotated Muse Glimmer checkpoints (Loyal Puli 1.5 TQ1_G).
inline std::string build_univ_hadamard_source(bool bf16_hw) {
  std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
  src += bf16_hw
      ? "inline float uh_bf_ld(ushort v) { return float(as_type<bfloat>(v)); }\n"
        "inline ushort uh_bf_st(float v) { return as_type<ushort>(bfloat(v)); }\n"
      : "inline float uh_bf_ld(ushort v) { return as_type<float>(uint(v) << 16u); }\n"
        "inline ushort uh_bf_st(float v) {\n"
        "  uint u = as_type<uint>(v);\n"
        "  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;\n"
        "  u += 0x7FFFu + ((u >> 16u) & 1u);\n"
        "  return ushort(u >> 16u);\n"
        "}\n";
  src += R"(
struct UnivHadamardParams {
  uint M;
  uint K;
  uint has_in_scale;
  uint scale_after;  // 0: fwht(x * in_scale) [linears]; 1: fwht(x) * in_scale [token_embd]
};

// Exact 9-stage Sylvester FWHT-512 (`H_512 / sqrt(512)`), safe both out-of-place and in-place!
// Grid: {K / 512, M, 1}, TG: {256, 1, 1} (`2 KB` threadgroup SRAM).
kernel void univ_in_scale_fwht512(
    const device ushort* x_in [[buffer(0)]],
    const device float* in_scale [[buffer(1)]],
    device ushort* x_out [[buffer(2)]],
    constant UnivHadamardParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tgp.y;
  const uint blk_base = tgp.x * 512u;
  if (row >= p.M || blk_base + 512u > p.K) return;

  threadgroup float sm[512];
  const size_t row_off = size_t(row) * size_t(p.K) + size_t(blk_base);
  const uint c0 = blk_base + tid;
  const uint c1 = c0 + 256u;

  float v0 = uh_bf_ld(x_in[row_off + size_t(tid)]);
  float v1 = uh_bf_ld(x_in[row_off + size_t(tid + 256u)]);
  if (p.has_in_scale != 0u && p.scale_after == 0u) {
    v0 *= in_scale[c0];
    v1 *= in_scale[c1];
  }
  sm[tid] = v0;
  sm[tid + 256u] = v1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
  for (uint s = 0u; s < 9u; ++s) {
    const uint half_len = 1u << s;
    const uint block = tid >> s;
    const uint offset = tid & (half_len - 1u);
    const uint a = (block << (s + 1u)) | offset;
    const uint b = a | half_len;
    const float va = sm[a];
    const float vb = sm[b];
    sm[a] = va + vb;
    sm[b] = va - vb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr float kInvSqrt512 = 0.04419417382415922f;
  float o0 = sm[tid] * kInvSqrt512;
  float o1 = sm[tid + 256u] * kInvSqrt512;
  if (p.has_in_scale != 0u && p.scale_after != 0u) {
    o0 *= in_scale[c0];
    o1 *= in_scale[c1];
  }
  x_out[row_off + size_t(tid)] = uh_bf_st(o0);
  x_out[row_off + size_t(tid + 256u)] = uh_bf_st(o1);
}

struct UnivOutScaleParams {
  uint M;
  uint N;
  uint pad0;
  uint pad1;
};

// In-place per-channel F32 output scale (`y[m, n] *= out_scale[n]`).
// Grid: {ceil(N / 256), M, 1}, TG: {256, 1, 1}.
kernel void univ_mul_out_scale(
    device ushort* y [[buffer(0)]],
    const device float* out_scale [[buffer(1)]],
    constant UnivOutScaleParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint n = gid.x;
  const uint m = gid.y;
  if (n >= p.N || m >= p.M) return;
  const size_t idx = size_t(m) * size_t(p.N) + size_t(n);
  y[idx] = uh_bf_st(uh_bf_ld(y[idx]) * out_scale[n]);
}

struct UnivWeightlessNormParams {
  uint M;
  uint H;
  float eps;
  uint pad0;
};

// In-place weightless RMSNorm (`x /= sqrt(mean(x^2) + eps)`), used after rotated `token_embd`.
// Grid: {1, M, 1}, TG: {256, 1, 1}.
kernel void univ_weightless_rmsnorm_inplace(
    device ushort* x [[buffer(0)]],
    constant UnivWeightlessNormParams& p [[buffer(1)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  if (row >= p.M) return;
  device ushort* rp = x + size_t(row) * size_t(p.H);
  float ss = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const float v = uh_bf_ld(rp[c]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += sm[i];
  const float inv = metal::rsqrt(tot / float(p.H) + p.eps);
  for (uint c = tid; c < p.H; c += 256u) {
    rp[c] = uh_bf_st(uh_bf_ld(rp[c]) * inv);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
