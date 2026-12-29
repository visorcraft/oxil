#pragma once

#include "ggml/ggml_dequant.hpp"

#include <string>

namespace oxil::metal {

// Zero-copy Native GGML Metal kernels for Qwen 4 (`qwen4exp`) & Qwen3.8-Flash-Next:
// - `oxil_q4_ggml_embed` / `oxil_q4_ggml_embed_buf` (dequant + tile across HC streams)
// - `oxil_q4_ggml_moe_route` / `oxil_q4_ggml_moe_sh_swiglu` (type-agnostic router + shared SwiGLU)
// - `oxil_q4_ggml_moe_w1_fused` / `_gate_raw` / `_up_swiglu` / `_down_combine` (per-GGML-type)

inline std::string build_qwen4_ggml_route_source() {
  return R"(
#include <metal_stdlib>
using namespace metal;

inline float q4g_bf16_ld(ushort v) { return as_type<float>(uint32_t(v) << 16u); }
inline ushort q4g_bf16_st(float v) {
  if ((as_type<uint32_t>(v) & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  uint32_t u = as_type<uint32_t>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}
inline float q4g_sigmoid(float x) {
  const float e = metal::precise::exp(-metal::abs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}
inline float q4g_silu(float x) { return x * q4g_sigmoid(x); }

struct Q4GgmlRouteParams {
  uint M;
  uint NE;
  uint TOPK;
  uint norm_topk_prob;
  uint has_packed_sg;
  uint sh_ni;
  uint pad0;
  uint pad1;
};

// Grid: {1, M, 1}, TG: {256, 1, 1}. Supports NE <= 512, TOPK <= 16.
kernel void oxil_q4_ggml_moe_route(
    const device ushort* rlogits [[buffer(0)]],
    const device ushort* sh_in [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_w [[buffer(3)]],
    device float* sh_gate_out [[buffer(4)]],
    constant Q4GgmlRouteParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tok = tgp.y;
  if (tok >= p.M) return;
  const uint stride = p.NE + ((p.has_packed_sg != 0u) ? 1u : 0u);
  const device ushort* row = rlogits + size_t(tok) * size_t(stride);

  threadgroup float vals[512];
  float lmax = -FLT_MAX;
  for (uint e = tid; e < p.NE; e += 256u) {
    const float v = q4g_bf16_ld(row[e]);
    vals[e] = v;
    lmax = metal::max(lmax, v);
  }
  threadgroup float sm[8];
  lmax = simd_max(lmax);
  if (lane == 0u) sm[sg] = lmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = -FLT_MAX;
  for (int i = 0; i < 8; ++i) gmax = metal::max(gmax, sm[i]);

  float lsum = 0.0f;
  for (uint e = tid; e < p.NE; e += 256u) {
    const float ex = metal::precise::exp(vals[e] - gmax);
    vals[e] = ex;
    lsum += ex;
  }
  lsum = simd_sum(lsum);
  if (lane == 0u) sm[sg] = lsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gsum = 0.0f;
  for (int i = 0; i < 8; ++i) gsum += sm[i];
  const float inv_all = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
  for (uint e = tid; e < p.NE; e += 256u) {
    vals[e] *= inv_all;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint sel_id[16];
    float sel_w[16];
    float top_sum = 0.0f;
    for (uint k = 0u; k < p.TOPK; ++k) {
      float bv = -1.0f;
      uint bi = 0u;
      for (uint e = 0u; e < p.NE; ++e) {
        const float v = vals[e];
        if (v > bv) { bv = v; bi = e; }
      }
      sel_id[k] = bi;
      sel_w[k] = bv;
      vals[bi] = -2.0f;
      top_sum += bv;
    }
    const float norm_mul = (p.norm_topk_prob != 0u && top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
    const size_t base = size_t(tok) * size_t(p.TOPK);
    for (uint k = 0u; k < p.TOPK; ++k) {
      topk_ids[base + k] = sel_id[k];
      topk_w[base + k] = sel_w[k] * norm_mul;
    }
    const float raw_sg = (p.has_packed_sg != 0u) ? q4g_bf16_ld(row[p.NE]) : q4g_bf16_ld(sh_in[tok]);
    sh_gate_out[tok] = q4g_sigmoid(raw_sg);
  }
}

// Grid: {(sh_ni + 255) / 256, M, 1}, TG: {256, 1, 1}.
kernel void oxil_q4_ggml_moe_sh_swiglu(
    const device ushort* sh_gu [[buffer(0)]],
    device ushort* sh_act [[buffer(1)]],
    constant Q4GgmlRouteParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint c = tgp.x * 256u + tid;
  const uint tok = tgp.y;
  if (c >= p.sh_ni || tok >= p.M) return;
  const device ushort* row = sh_gu + size_t(tok) * size_t(2u * p.sh_ni);
  const float g = q4g_bf16_ld(row[c]);
  const float u = q4g_bf16_ld(row[p.sh_ni + c]);
  sh_act[size_t(tok) * size_t(p.sh_ni) + size_t(c)] = q4g_bf16_st(q4g_silu(g) * u);
}
)";
}

// Per-GGML-type specialized Qwen4 embed + 3D MoE SwiGLU + fused Down/Combine kernels.
inline std::string build_qwen4_ggml_type_source(int fixed_type) {
  std::string src = build_ggml_dequant_source(fixed_type, /*use_const_lut=*/true);
  src += R"(
inline float q4g_t_silu(float x) {
  const float e = metal::precise::exp(-metal::abs(x));
  const float sig = (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
  return x * sig;
}

inline float q4g_dot_ggml_row(
    const device ushort* xr, const device uint8_t* w_base,
    size_t row_idx, uint K, uint ggml_type, uint lane) {
  const ulong rb = ggml_row_bytes(ggml_type, K);
  const device uint8_t* row_ptr = w_base + ulong(row_idx) * rb;
  const uint n_c8 = K >> 3u;
  float acc = 0.0f;
  for (uint c8 = lane; c8 < n_c8; c8 += 32u) {
    const uint b32 = c8 >> 2u;
    const uint l = c8 & 3u;
    float4 w_lo, w_hi;
    ggml_decode_8(ggml_type, row_ptr, b32, l, nullptr, nullptr, w_lo, w_hi);
    const uint k0 = c8 * 8u;
    const ushort4 x0 = reinterpret_cast<const device ushort4*>(xr + k0)[0];
    const ushort4 x1 = reinterpret_cast<const device ushort4*>(xr + k0 + 4u)[0];
    const float4 xf0 = float4(m5_bf16_ld(x0.x), m5_bf16_ld(x0.y), m5_bf16_ld(x0.z), m5_bf16_ld(x0.w));
    const float4 xf1 = float4(m5_bf16_ld(x1.x), m5_bf16_ld(x1.y), m5_bf16_ld(x1.z), m5_bf16_ld(x1.w));
    acc += dot(xf0, w_lo) + dot(xf1, w_hi);
  }
  return simd_sum(acc);
}

struct Q4GgmlEmbedParams {
  uint tok_ids[32];
  uint L;
  uint H;
  uint HC;
  uint ggml_type;
};

// Grid: {1, L, 1}, TG: {256, 1, 1}. Decodes row `tok_ids[tok]` and tiles across `HC` streams.
kernel void oxil_q4_ggml_embed(
    const device uint8_t* w [[buffer(0)]],
    device ushort* hyper_out [[buffer(1)]],
    constant Q4GgmlEmbedParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  if (tok >= p.L) return;
  const uint tid_tok = p.tok_ids[tok];
  const ulong rb = ggml_row_bytes(p.ggml_type, p.H);
  const device uint8_t* row_ptr = w + ulong(tid_tok) * rb;
  const uint n_c8 = p.H >> 3u;
  for (uint c8 = tid; c8 < n_c8; c8 += 256u) {
    float4 w_lo, w_hi;
    ggml_decode_8(p.ggml_type, row_ptr, c8 >> 2u, c8 & 3u, nullptr, nullptr, w_lo, w_hi);
    const ushort4 b0 = ushort4(m5_bf16_st(w_lo.x), m5_bf16_st(w_lo.y), m5_bf16_st(w_lo.z), m5_bf16_st(w_lo.w));
    const ushort4 b1 = ushort4(m5_bf16_st(w_hi.x), m5_bf16_st(w_hi.y), m5_bf16_st(w_hi.z), m5_bf16_st(w_hi.w));
    const uint k0 = c8 * 8u;
    for (uint s = 0u; s < p.HC; ++s) {
      device ushort* dst = hyper_out + (size_t(tok) * size_t(p.HC) + size_t(s)) * size_t(p.H) + size_t(k0);
      reinterpret_cast<device ushort4*>(dst)[0] = b0;
      reinterpret_cast<device ushort4*>(dst)[1] = b1;
    }
  }
}

struct Q4GgmlEmbedBufParams {
  uint M;
  uint H;
  uint HC;
  uint ggml_type;
};

// Grid: {1, M, 1}, TG: {256, 1, 1}. Prefill variant reading `tok_ids` from device buffer.
kernel void oxil_q4_ggml_embed_buf(
    const device uint8_t* w [[buffer(0)]],
    const device uint* tok_ids [[buffer(1)]],
    device ushort* hyper_out [[buffer(2)]],
    constant Q4GgmlEmbedBufParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint tok = tgp.y;
  if (tok >= p.M) return;
  const uint tid_tok = tok_ids[tok];
  const ulong rb = ggml_row_bytes(p.ggml_type, p.H);
  const device uint8_t* row_ptr = w + ulong(tid_tok) * rb;
  const uint n_c8 = p.H >> 3u;
  for (uint c8 = tid; c8 < n_c8; c8 += 256u) {
    float4 w_lo, w_hi;
    ggml_decode_8(p.ggml_type, row_ptr, c8 >> 2u, c8 & 3u, nullptr, nullptr, w_lo, w_hi);
    const ushort4 b0 = ushort4(m5_bf16_st(w_lo.x), m5_bf16_st(w_lo.y), m5_bf16_st(w_lo.z), m5_bf16_st(w_lo.w));
    const ushort4 b1 = ushort4(m5_bf16_st(w_hi.x), m5_bf16_st(w_hi.y), m5_bf16_st(w_hi.z), m5_bf16_st(w_hi.w));
    const uint k0 = c8 * 8u;
    for (uint s = 0u; s < p.HC; ++s) {
      device ushort* dst = hyper_out + (size_t(tok) * size_t(p.HC) + size_t(s)) * size_t(p.H) + size_t(k0);
      reinterpret_cast<device ushort4*>(dst)[0] = b0;
      reinterpret_cast<device ushort4*>(dst)[1] = b1;
    }
  }
}

struct Q4GgmlMoeW1Params {
  uint M;
  uint top_k;
  uint NI;
  uint H;
  uint ggml_type;
  uint fused_gu; // 1: w_g holds [E, 2*NI, H]; 0: w_g holds [E, NI, H], w_u holds [E, NI, H] (same type!)
  uint pad0;
  uint pad1;
};

// Grid: {(NI + 3) / 4, top_k, M}, TG: {128, 1, 1}. Single-pass SwiGLU when gate & up share type or are fused.
kernel void oxil_q4_ggml_moe_w1_fused(
    const device ushort* x [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device uint8_t* w_g [[buffer(2)]],
    const device uint8_t* w_u [[buffer(3)]],
    device ushort* act_out [[buffer(4)]],
    constant Q4GgmlMoeW1Params& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tgp.x * 4u + sg;
  const uint slot = tgp.y;
  const uint tok = tgp.z;
  if (r >= p.NI || slot >= p.top_k || tok >= p.M) return;
  const size_t sidx = size_t(tok) * size_t(p.top_k) + size_t(slot);
  const uint eid = topk_ids[sidx];
  const device ushort* xr = x + size_t(tok) * size_t(p.H);
  const size_t g_row = (p.fused_gu != 0u)
      ? (size_t(eid) * size_t(2u * p.NI) + size_t(r))
      : (size_t(eid) * size_t(p.NI) + size_t(r));
  const size_t u_row = (p.fused_gu != 0u)
      ? (size_t(eid) * size_t(2u * p.NI) + size_t(p.NI + r))
      : (size_t(eid) * size_t(p.NI) + size_t(r));
  const float gv = q4g_dot_ggml_row(xr, w_g, g_row, p.H, p.ggml_type, lane);
  const float uv = (p.fused_gu != 0u)
      ? q4g_dot_ggml_row(xr, w_g, u_row, p.H, p.ggml_type, lane)
      : q4g_dot_ggml_row(xr, w_u, u_row, p.H, p.ggml_type, lane);
  if (lane == 0u) {
    act_out[sidx * size_t(p.NI) + size_t(r)] = m5_bf16_st(q4g_t_silu(gv) * uv);
  }
}

// Grid: {(NI + 3) / 4, top_k, M}, TG: {128, 1, 1}. Separate-type Pass 1: writes raw gate into `act_out`.
kernel void oxil_q4_ggml_moe_w1_gate_only(
    const device ushort* x [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device uint8_t* w_g [[buffer(2)]],
    device ushort* act_out [[buffer(3)]],
    constant Q4GgmlMoeW1Params& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tgp.x * 4u + sg;
  const uint slot = tgp.y;
  const uint tok = tgp.z;
  if (r >= p.NI || slot >= p.top_k || tok >= p.M) return;
  const size_t sidx = size_t(tok) * size_t(p.top_k) + size_t(slot);
  const uint eid = topk_ids[sidx];
  const device ushort* xr = x + size_t(tok) * size_t(p.H);
  const float gv = q4g_dot_ggml_row(xr, w_g, size_t(eid) * size_t(p.NI) + size_t(r), p.H, p.ggml_type, lane);
  if (lane == 0u) {
    act_out[sidx * size_t(p.NI) + size_t(r)] = m5_bf16_st(gv);
  }
}

// Grid: {(NI + 3) / 4, top_k, M}, TG: {128, 1, 1}. Separate-type Pass 2: reads gate in-place, writes silu(g)*up.
kernel void oxil_q4_ggml_moe_w1_up_swiglu(
    const device ushort* x [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device uint8_t* w_u [[buffer(2)]],
    device ushort* act_inout [[buffer(3)]],
    constant Q4GgmlMoeW1Params& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tgp.x * 4u + sg;
  const uint slot = tgp.y;
  const uint tok = tgp.z;
  if (r >= p.NI || slot >= p.top_k || tok >= p.M) return;
  const size_t sidx = size_t(tok) * size_t(p.top_k) + size_t(slot);
  const uint eid = topk_ids[sidx];
  const device ushort* xr = x + size_t(tok) * size_t(p.H);
  const float uv = q4g_dot_ggml_row(xr, w_u, size_t(eid) * size_t(p.NI) + size_t(r), p.H, p.ggml_type, lane);
  if (lane == 0u) {
    const size_t idx = sidx * size_t(p.NI) + size_t(r);
    const float gv = m5_bf16_ld(act_inout[idx]);
    act_inout[idx] = m5_bf16_st(q4g_t_silu(gv) * uv);
  }
}

struct Q4GgmlMoeDownParams {
  uint M;
  uint top_k;
  uint NI;
  uint H;
  uint ggml_type;
  uint has_shared;
  uint pad0;
  uint pad1;
};

// Grid: {(H + 3) / 4, 1, M}, TG: {128, 1, 1}. Fused routed Down + weighted combine + gated shared expert!
kernel void oxil_q4_ggml_moe_down_combine(
    const device ushort* act [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_w [[buffer(2)]],
    const device uint8_t* w_d [[buffer(3)]],
    const device ushort* sh_out [[buffer(4)]],
    const device float* sh_gate [[buffer(5)]],
    device ushort* mlp_out [[buffer(6)]],
    constant Q4GgmlMoeDownParams& p [[buffer(7)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tgp.x * 4u + sg;
  const uint tok = tgp.z;
  if (col >= p.H || tok >= p.M) return;
  float total = 0.0f;
  for (uint slot = 0u; slot < p.top_k; ++slot) {
    const size_t sidx = size_t(tok) * size_t(p.top_k) + size_t(slot);
    const uint eid = topk_ids[sidx];
    const float wt = topk_w[sidx];
    const device ushort* ar = act + sidx * size_t(p.NI);
    const float dv = q4g_dot_ggml_row(ar, w_d, size_t(eid) * size_t(p.H) + size_t(col), p.NI, p.ggml_type, lane);
    total = fma(wt, dv, total);
  }
  if (lane == 0u) {
    if (p.has_shared != 0u) {
      total = fma(sh_gate[tok], m5_bf16_ld(sh_out[size_t(tok) * size_t(p.H) + size_t(col)]), total);
    }
    mlp_out[size_t(tok) * size_t(p.H) + size_t(col)] = m5_bf16_st(total);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
