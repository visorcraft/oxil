#pragma once

#include "ggml/ggml_dequant.hpp"
#include "univ_ops.hpp"

#include <string>

namespace oxil::metal {

// Pure Metal 3.1/3.2/4.0 kernels for Gemma 4 26B-A4B parallel Dense + 128-expert GeGLU MoE:
// - Router RMSNorm + (1/sqrt(H)) * router_scale prep
// - Exact FP32 Top-K (K <= 16, E <= 512) + softmax(topk) * per_expert_scale
// - 3D stacked MLX affine (2/3/4/5/6/8-bit) & dense BF16/F16 SwitchGeGLU (separate or fused gate_up)
// - Fused post_ffn_norm_1(mlp) + post_ffn_norm_2(moe) combine
inline std::string build_univ_moe_affine_source(bool use_bf16_hw) {
  std::string src = build_univ_common_header(use_bf16_hw);
  src += R"(
inline float univ_gelu_tanh(float x) {
  const float c0 = 0.7978845608f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + metal::precise::tanh(c0));
}

inline uint univ_moe_unpack_q(const device uint8_t* row, uint k, uint bits) {
  const uint bp = k * bits;
  const uint byte_pos = bp >> 3u;
  const uint shift = bp & 7u;
  const uint mask = (1u << bits) - 1u;
  uint w = uint(row[byte_pos]);
  if (shift + bits > 8u) w |= uint(row[byte_pos + 1u]) << 8u;
  return (w >> shift) & mask;
}

struct UnivRouterPrepParams {
  uint M;
  uint H;
  float eps;
  float inv_sqrt_h;
  uint scale_is_f16;
  uint has_scale;
  uint pad0;
  uint pad1;
};

// Grid: {1, M, 1}, TG: {256, 1, 1}.
kernel void univ_gemma4_router_prep(
    const device OxilBfT* x [[buffer(0)]],
    const device ushort* r_scale [[buffer(1)]],
    device OxilBfT* out [[buffer(2)]],
    constant UnivRouterPrepParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  if (row >= p.M) return;
  const device OxilBfT* xr = x + size_t(row) * size_t(p.H);
  device OxilBfT* yr = out + size_t(row) * size_t(p.H);
  float ss = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const float v = bf_ld(xr[c]);
    ss = fma(v, v, ss);
  }
  threadgroup float sm[8];
  ss = simd_sum(ss);
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int i = 0; i < 8; ++i) tot += sm[i];
  const float factor = metal::rsqrt(tot / float(p.H) + p.eps) * p.inv_sqrt_h;
  const bool f16 = (p.scale_is_f16 != 0u);
  for (uint c = tid; c < p.H; c += 256u) {
    const float sc = (p.has_scale != 0u) ? bf_or_f16_ld(r_scale[c], f16) : 1.0f;
    yr[c] = bf_st(bf_ld(xr[c]) * factor * sc);
  }
}

struct UnivRouterTopkParams {
  uint M;
  uint num_experts;
  uint top_k;
  uint has_per_expert_scale;
};

// Exact FP32 top-K selection (E <= 512, K <= 16) + softmax(topk_logits) * per_expert_scale[id].
// Grid: {1, M, 1}, TG: {32, 1, 1}.
kernel void univ_gemma4_router_topk(
    const device OxilBfT* logits [[buffer(0)]],
    const device float* per_expert_scale [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    constant UnivRouterTopkParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  if (row >= p.M) return;
  const device OxilBfT* lr = logits + size_t(row) * size_t(p.num_experts);
  float vals[16];
  uint idxs[16];
  const uint n_chunks = (p.num_experts + 31u) >> 5u;
  for (uint c = 0u; c < 16u; ++c) {
    const uint e = c * 32u + lane;
    idxs[c] = e;
    vals[c] = (c < n_chunks && e < p.num_experts) ? bf_ld(lr[e]) : -1e30f;
  }

  uint sel_id[16];
  float sel_val[16];
  const uint K = metal::min(p.top_k, 16u);
  for (uint k = 0u; k < K; ++k) {
    float bv = -1e30f;
    uint bi = 0xFFFFFFFFu;
    for (uint c = 0u; c < n_chunks; ++c) {
      if (vals[c] > bv || (vals[c] == bv && idxs[c] < bi)) {
        bv = vals[c];
        bi = idxs[c];
      }
    }
    const float gmax = simd_max(bv);
    const uint win_i = simd_min((bv == gmax) ? bi : 0xFFFFFFFFu);
    sel_id[k] = win_i;
    sel_val[k] = gmax;
    for (uint c = 0u; c < n_chunks; ++c) {
      if (idxs[c] == win_i) vals[c] = -1e30f;
    }
  }

  if (lane == 0u) {
    float mx = sel_val[0];
    for (uint k = 1u; k < K; ++k) mx = metal::max(mx, sel_val[k]);
    float ex[16];
    float sum = 0.0f;
    for (uint k = 0u; k < K; ++k) {
      ex[k] = metal::precise::exp(sel_val[k] - mx);
      sum += ex[k];
    }
    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    device uint* dst_i = topk_ids + size_t(row) * size_t(K);
    device float* dst_w = topk_weights + size_t(row) * size_t(K);
    for (uint k = 0u; k < K; ++k) {
      const uint eid = sel_id[k];
      const float pes = (p.has_per_expert_scale != 0u) ? per_expert_scale[eid] : 1.0f;
      dst_i[k] = eid;
      dst_w[k] = (ex[k] * inv_s) * pes;
    }
  }
}

struct UnivMoeAffineW1Params {
  uint M;
  uint top_k;
  uint moe_inter;
  uint H;
  uint g_bits;
  uint g_gs;
  uint g_is_f16;
  uint u_bits;
  uint u_gs;
  uint u_is_f16;
  uint fused_gu; // 1 = gate_w holds [E, 2*moe_inter, H] (rows 0..I gate, I..2I up)
  uint pad0;
};

inline float univ_moe_dot_affine_row(
    const device OxilBfT* xr, const device uint8_t* w_base,
    const device ushort* s_base, const device ushort* b_base,
    size_t row_idx, uint K, uint bits, uint gs, bool is_f16, uint lane) {
  float acc = 0.0f;
  if (bits == 0u) {
    const device ushort* wr = reinterpret_cast<const device ushort*>(w_base) + row_idx * size_t(K);
    for (uint k = lane; k < K; k += 32u) {
      acc = fma(bf_ld(xr[k]), bf_or_f16_ld(wr[k], is_f16), acc);
    }
  } else {
    const size_t w_rb = size_t(K) * size_t(bits) / 8u;
    const size_t ng = size_t(K / gs);
    const device uint8_t* wr = w_base + row_idx * w_rb;
    const device ushort* sr = s_base + row_idx * ng;
    const device ushort* br = b_base + row_idx * ng;
    for (uint k = lane; k < K; k += 32u) {
      const uint g = k / gs;
      const float q = float(univ_moe_unpack_q(wr, k, bits));
      const float wv = fma(q, bf_or_f16_ld(sr[g], is_f16), bf_or_f16_ld(br[g], is_f16));
      acc = fma(bf_ld(xr[k]), wv, acc);
    }
  }
  return simd_sum(acc);
}

// Grid: {(moe_inter + 3) / 4, top_k, M}, TG: {128, 1, 1}.
kernel void univ_moe_affine_geglu_w1(
    const device OxilBfT* x [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device uint8_t* g_w [[buffer(2)]],
    const device ushort* g_s [[buffer(3)]],
    const device ushort* g_b [[buffer(4)]],
    const device uint8_t* u_w [[buffer(5)]],
    const device ushort* u_s [[buffer(6)]],
    const device ushort* u_b [[buffer(7)]],
    device OxilBfT* act_out [[buffer(8)]],
    constant UnivMoeAffineW1Params& p [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tgp.x * 4u + sg;
  const uint slot = tgp.y;
  const uint tok = tgp.z;
  if (r >= p.moe_inter || slot >= p.top_k || tok >= p.M) return;
  const uint eid = topk_ids[size_t(tok) * size_t(p.top_k) + size_t(slot)];
  const device OxilBfT* xr = x + size_t(tok) * size_t(p.H);
  const size_t g_row = (p.fused_gu != 0u)
      ? (size_t(eid) * size_t(2u * p.moe_inter) + size_t(r))
      : (size_t(eid) * size_t(p.moe_inter) + size_t(r));
  const size_t u_row = (p.fused_gu != 0u)
      ? (size_t(eid) * size_t(2u * p.moe_inter) + size_t(p.moe_inter + r))
      : (size_t(eid) * size_t(p.moe_inter) + size_t(r));
  const float gv = univ_moe_dot_affine_row(xr, g_w, g_s, g_b, g_row, p.H, p.g_bits, p.g_gs, p.g_is_f16 != 0u, lane);
  const float uv = (p.fused_gu != 0u)
      ? univ_moe_dot_affine_row(xr, g_w, g_s, g_b, u_row, p.H, p.g_bits, p.g_gs, p.g_is_f16 != 0u, lane)
      : univ_moe_dot_affine_row(xr, u_w, u_s, u_b, u_row, p.H, p.u_bits, p.u_gs, p.u_is_f16 != 0u, lane);
  if (lane == 0u) {
    act_out[(size_t(tok) * size_t(p.top_k) + size_t(slot)) * size_t(p.moe_inter) + size_t(r)] =
        bf_st(univ_gelu_tanh(gv) * uv);
  }
}

struct UnivMoeAffineDownParams {
  uint M;
  uint top_k;
  uint moe_inter;
  uint H;
  uint d_bits;
  uint d_gs;
  uint d_is_f16;
  uint pad0;
};

// Grid: {(H + 3) / 4, 1, M}, TG: {128, 1, 1}.
kernel void univ_moe_affine_down(
    const device OxilBfT* act [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device uint8_t* d_w [[buffer(3)]],
    const device ushort* d_s [[buffer(4)]],
    const device ushort* d_b [[buffer(5)]],
    device OxilBfT* out [[buffer(6)]],
    constant UnivMoeAffineDownParams& p [[buffer(7)]],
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
    const float wt = topk_weights[sidx];
    const device OxilBfT* ar = act + sidx * size_t(p.moe_inter);
    const size_t d_row = size_t(eid) * size_t(p.H) + size_t(col);
    const float dv = univ_moe_dot_affine_row(ar, d_w, d_s, d_b, d_row, p.moe_inter, p.d_bits, p.d_gs, p.d_is_f16 != 0u, lane);
    total = fma(wt, dv, total);
  }
  if (lane == 0u) {
    out[size_t(tok) * size_t(p.H) + size_t(col)] = bf_st(total);
  }
}

struct UnivGemma4CombineParams {
  uint M;
  uint H;
  float eps;
  uint n1_is_f16;
  uint n2_is_f16;
  uint pad0;
  uint pad1;
  uint pad2;
};

// Fused `out = post_ffn_norm_1(mlp_out) + post_ffn_norm_2(moe_out)` (Gemma 4 26B-A4B).
// Grid: {1, M, 1}, TG: {256, 1, 1}.
kernel void univ_gemma4_ffn_combine(
    const device OxilBfT* mlp_out [[buffer(0)]],
    const device ushort* norm1_w [[buffer(1)]],
    const device OxilBfT* moe_out [[buffer(2)]],
    const device ushort* norm2_w [[buffer(3)]],
    device OxilBfT* combined [[buffer(4)]],
    constant UnivGemma4CombineParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tgp.y;
  if (row >= p.M) return;
  const size_t base = size_t(row) * size_t(p.H);
  const device OxilBfT* m1 = mlp_out + base;
  const device OxilBfT* m2 = moe_out + base;
  device OxilBfT* dst = combined + base;
  float ss1 = 0.0f, ss2 = 0.0f;
  for (uint c = tid; c < p.H; c += 256u) {
    const float v1 = bf_ld(m1[c]);
    const float v2 = bf_ld(m2[c]);
    ss1 = fma(v1, v1, ss1);
    ss2 = fma(v2, v2, ss2);
  }
  threadgroup float sm1[8], sm2[8];
  ss1 = simd_sum(ss1);
  ss2 = simd_sum(ss2);
  if (lane == 0u) { sm1[sg] = ss1; sm2[sg] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t1 = 0.0f, t2 = 0.0f;
  for (int i = 0; i < 8; ++i) { t1 += sm1[i]; t2 += sm2[i]; }
  const float inv1 = metal::rsqrt(t1 / float(p.H) + p.eps);
  const float inv2 = metal::rsqrt(t2 / float(p.H) + p.eps);
  const bool f1 = (p.n1_is_f16 != 0u), f2 = (p.n2_is_f16 != 0u);
  for (uint c = tid; c < p.H; c += 256u) {
    const float h1 = bf_ld(bf_st(bf_ld(m1[c]) * inv1 * bf_or_f16_ld(norm1_w[c], f1)));
    const float h2 = bf_ld(bf_st(bf_ld(m2[c]) * inv2 * bf_or_f16_ld(norm2_w[c], f2)));
    dst[c] = bf_st(h1 + h2);
  }
}
)";
  return src;
}

// Per-GGML-type specialized SwitchGeGLU kernels (supports all 19 OXIL GGML types, separate or fused gate_up).
inline std::string build_univ_moe_ggml_source(int fixed_type) {
  std::string src = build_ggml_dequant_source(fixed_type, /*use_const_lut=*/true);
  src += R"(
inline float univ_ggml_gelu_tanh(float x) {
  const float c0 = 0.7978845608f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + metal::precise::tanh(c0));
}

inline float univ_moe_dot_ggml_row(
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

struct UnivMoeGgmlW1Params {
  uint M;
  uint top_k;
  uint moe_inter;
  uint H;
  uint g_type;
  uint u_type;
  uint fused_gu;
  uint pad0;
};

// Grid: {(moe_inter + 3) / 4, top_k, M}, TG: {128, 1, 1}.
kernel void univ_moe_ggml_geglu_w1(
    const device ushort* x [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device uint8_t* g_w [[buffer(2)]],
    const device uint8_t* u_w [[buffer(3)]],
    device ushort* act_out [[buffer(4)]],
    constant UnivMoeGgmlW1Params& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r = tgp.x * 4u + sg;
  const uint slot = tgp.y;
  const uint tok = tgp.z;
  if (r >= p.moe_inter || slot >= p.top_k || tok >= p.M) return;
  const uint eid = topk_ids[size_t(tok) * size_t(p.top_k) + size_t(slot)];
  const device ushort* xr = x + size_t(tok) * size_t(p.H);
  const size_t g_row = (p.fused_gu != 0u)
      ? (size_t(eid) * size_t(2u * p.moe_inter) + size_t(r))
      : (size_t(eid) * size_t(p.moe_inter) + size_t(r));
  const size_t u_row = (p.fused_gu != 0u)
      ? (size_t(eid) * size_t(2u * p.moe_inter) + size_t(p.moe_inter + r))
      : (size_t(eid) * size_t(p.moe_inter) + size_t(r));
  const float gv = univ_moe_dot_ggml_row(xr, g_w, g_row, p.H, p.g_type, lane);
  const float uv = (p.fused_gu != 0u)
      ? univ_moe_dot_ggml_row(xr, g_w, u_row, p.H, p.g_type, lane)
      : univ_moe_dot_ggml_row(xr, u_w, u_row, p.H, p.u_type, lane);
  if (lane == 0u) {
    act_out[(size_t(tok) * size_t(p.top_k) + size_t(slot)) * size_t(p.moe_inter) + size_t(r)] =
        m5_bf16_st(univ_ggml_gelu_tanh(gv) * uv);
  }
}

struct UnivMoeGgmlDownParams {
  uint M;
  uint top_k;
  uint moe_inter;
  uint H;
  uint d_type;
  uint pad0;
  uint pad1;
  uint pad2;
};

// Grid: {(H + 3) / 4, 1, M}, TG: {128, 1, 1}.
kernel void univ_moe_ggml_down(
    const device ushort* act [[buffer(0)]],
    const device uint* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device uint8_t* d_w [[buffer(3)]],
    device ushort* out [[buffer(4)]],
    constant UnivMoeGgmlDownParams& p [[buffer(5)]],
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
    const float wt = topk_weights[sidx];
    const device ushort* ar = act + sidx * size_t(p.moe_inter);
    const size_t d_row = size_t(eid) * size_t(p.H) + size_t(col);
    const float dv = univ_moe_dot_ggml_row(ar, d_w, d_row, p.moe_inter, p.d_type, lane);
    total = fma(wt, dv, total);
  }
  if (lane == 0u) {
    out[size_t(tok) * size_t(p.H) + size_t(col)] = m5_bf16_st(total);
  }
}
)";
  return src;
}

}  // namespace oxil::metal
