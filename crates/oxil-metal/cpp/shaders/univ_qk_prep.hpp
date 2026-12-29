#pragma once

#include <string>

namespace oxil::metal {

// Fused Q/K/V RMSNorm + qk_scale_factor + NeoX/Interleaved/Proportional RoPE + BF16/TQ4/q4_asym KV write.
// Supports head_dim in {64, 128, 256, 512}, Gemma 4 proportional RoPE (`rotary_dim < head_dim` with
// full-head_dim frequency base and `(i, i + D/2)` pairing), and Gemma 4 weightless V RMSNorm (`has_rope & 2`).
inline std::string build_univ_qk_prep_source() {
  return R"(
struct UnivQkPrepParams {
  uint M;
  uint n_q;
  uint n_kv;
  uint head_dim;
  uint pos_base;
  uint kv_cap;          // total allocated slots in KV cache
  uint is_sliding;      // 1 -> slot = pos % kv_cap, 0 -> slot = pos
  uint has_rope;        // bit0: apply RoPE, bit1: apply weightless RMSNorm to V (Gemma 4)
  float neg_log2_step;  // -2.0 * log2(rope_theta) / head_dim (full head_dim even for proportional RoPE!)
  float rms_eps;
  float qk_scale_factor; // 3.87 for Muse Glimmer, 1.0 otherwise
  uint qk_norm_mode;    // 0 = none, 1 = weightless, 2 = weighted w, 3 = weighted (1+w)
  uint qk_norm_is_f16;
  uint kv_mode;         // 0 = BF16, 1 = TQ4 sym, 2 = q4_gs32_zpf16 asym
  uint interleaved_rope; // 0 = NeoX split-half, 1 = GGUF interleaved (2i, 2i+1)
  uint rotary_dim;      // 0 = full head_dim; else proportional RoPE rotates pairs idx < rotary_dim/2
  // Wave 2A trailing fields (16B aligned, total struct size = 80 B):
  uint q_kvh_major;     // 0 = [M, n_q, D] in-place, 1 = [n_kv, M, gqa, D] into buffer(8)
  uint tree_active;     // 0 = linear RoPE pos_base+tok, 1 = tree RoPE pos_base+depth[tok]
  uint depth_packed[2]; // 16 x 4-bit tree depths for tok 0..15
};

inline void univ_apply_rope(
    thread float (&vals)[16], uint n_blks, uint half_blks, uint rotary_half, uint rope_pos,
    float neg_log2_step, uint interleaved, uint lane) {
  if (interleaved != 0u) {
    for (uint b = 0u; b < n_blks; ++b) {
      const float partner = simd_shuffle_xor(vals[b], 1u);
      const uint pair_idx = (b * 32u + lane) >> 1u;
      if (pair_idx >= rotary_half) continue;
      const float ang = float(rope_pos) * metal::precise::exp2(float(pair_idx) * neg_log2_step);
      float ca = 1.0f;
      const float sa = metal::precise::sincos(ang, ca);
      vals[b] = ((lane & 1u) == 0u) ? (vals[b] * ca - partner * sa) : (vals[b] * ca + partner * sa);
    }
    return;
  }
  for (uint b = 0u; b < half_blks; ++b) {
    const uint idx = b * 32u + lane;
    if (idx >= rotary_half) continue;
    const float ang = float(rope_pos) * metal::precise::exp2(float(idx) * neg_log2_step);
    float ca = 1.0f;
    const float sa = metal::precise::sincos(ang, ca);
    const float x0 = vals[b], x1 = vals[b + half_blks];
    vals[b] = x0 * ca - x1 * sa;
    vals[b + half_blks] = x1 * ca + x0 * sa;
  }
}

// Grid: {1, n_q + 2*n_kv, M}, TG: {32, 1, 1}. Supports head_dim in {64, 128, 256, 512}.
kernel void univ_qk_prep_and_kv_write(
    device OxilBfT* q_buf [[buffer(0)]],
    const device OxilBfT* k_in [[buffer(1)]],
    const device OxilBfT* v_in [[buffer(2)]],
    const device ushort* q_norm_w [[buffer(3)]],
    const device ushort* k_norm_w [[buffer(4)]],
    device uint8_t* k_cache [[buffer(5)]],
    device uint8_t* v_cache [[buffer(6)]],
    constant UnivQkPrepParams& p [[buffer(7)]],
    device OxilBfT* q_kvh_out [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint tg = tgp.y;
  const uint tok = tgp.z;
  const uint D = p.head_dim;
  const uint n_blks = D >> 5u; // 2, 4, 8, or 16
  const uint half_blks = n_blks >> 1u;
  const uint rotary_half = (p.rotary_dim > 0u && p.rotary_dim < D) ? (p.rotary_dim >> 1u) : (D >> 1u);
  const bool do_rope = (p.has_rope & 1u) != 0u;
  const bool do_v_norm = (p.has_rope & 2u) != 0u;
  const uint kv_pos = p.pos_base + tok;
  const uint tok_depth = (p.tree_active != 0u && tok < 16u)
      ? ((p.depth_packed[tok >> 3u] >> ((tok & 7u) * 4u)) & 0xFu) : tok;
  const uint rope_pos = p.pos_base + tok_depth;
  const uint slot = (p.is_sliding != 0u) ? (kv_pos % p.kv_cap) : kv_pos;
  const size_t kv_head_bytes = size_t(univ_kv_head_bytes(D, p.kv_mode));
  const bool nf16 = (p.qk_norm_is_f16 != 0u);

  if (tg < p.n_q) {
    const uint h = tg;
    device OxilBfT* qh = q_buf + (size_t(tok) * size_t(p.n_q) + size_t(h)) * size_t(D);
    float vals[16];
    float ss = 0.0f;
    for (uint b = 0u; b < n_blks; ++b) {
      const float v = bf_ld(qh[b * 32u + lane]);
      vals[b] = v;
      ss = fma(v, v, ss);
    }
    if (p.qk_norm_mode != 0u) {
      const float inv = metal::rsqrt(simd_sum(ss) / float(D) + p.rms_eps);
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        float wt = 1.0f;
        if (p.qk_norm_mode == 2u) wt = bf_or_f16_ld(q_norm_w[d], nf16);
        else if (p.qk_norm_mode == 3u) wt = 1.0f + bf_or_f16_ld(q_norm_w[d], nf16);
        vals[b] = bf_ld(bf_st(vals[b] * inv * wt)) * p.qk_scale_factor;
      }
    } else if (p.qk_scale_factor != 1.0f) {
      for (uint b = 0u; b < n_blks; ++b) vals[b] *= p.qk_scale_factor;
    }
    if (do_rope) {
      univ_apply_rope(vals, n_blks, half_blks, rotary_half, rope_pos, p.neg_log2_step, p.interleaved_rope, lane);
    }
    device OxilBfT* qdst = qh;
    if (p.q_kvh_major != 0u) {
      const uint gqa = p.n_q / p.n_kv;
      const uint kvh = h / gqa;
      const uint gh = h - kvh * gqa;
      qdst = q_kvh_out + ((size_t(kvh) * size_t(p.M) + size_t(tok)) * size_t(gqa) + size_t(gh)) * size_t(D);
    }
    for (uint b = 0u; b < n_blks; ++b) {
      qdst[b * 32u + lane] = bf_st(vals[b]);
    }
  } else if (tg < p.n_q + p.n_kv) {
    const uint h = tg - p.n_q;
    const device OxilBfT* kh = k_in + (size_t(tok) * size_t(p.n_kv) + size_t(h)) * size_t(D);
    float vals[16];
    float ss = 0.0f;
    for (uint b = 0u; b < n_blks; ++b) {
      const float v = bf_ld(kh[b * 32u + lane]);
      vals[b] = v;
      ss = fma(v, v, ss);
    }
    if (p.qk_norm_mode != 0u) {
      const float inv = metal::rsqrt(simd_sum(ss) / float(D) + p.rms_eps);
      for (uint b = 0u; b < n_blks; ++b) {
        const uint d = b * 32u + lane;
        float wt = 1.0f;
        if (p.qk_norm_mode == 2u) wt = bf_or_f16_ld(k_norm_w[d], nf16);
        else if (p.qk_norm_mode == 3u) wt = 1.0f + bf_or_f16_ld(k_norm_w[d], nf16);
        vals[b] = bf_ld(bf_st(vals[b] * inv * wt));
      }
    }
    if (do_rope) {
      univ_apply_rope(vals, n_blks, half_blks, rotary_half, rope_pos, p.neg_log2_step, p.interleaved_rope, lane);
    }
    device uint8_t* dst = k_cache + (size_t(h) * size_t(p.kv_cap) + size_t(slot)) * kv_head_bytes;
    if (p.kv_mode == 0u) {
      device OxilBfT* dst_bf = reinterpret_cast<device OxilBfT*>(dst);
      for (uint b = 0u; b < n_blks; ++b) dst_bf[b * 32u + lane] = bf_st(vals[b]);
    } else if (p.kv_mode == 1u) {
      quantize_tq4_head(vals, dst, D, lane);
    } else {
      quantize_q4_asym_head(vals, dst, D, lane);
    }
  } else {
    const uint h = tg - p.n_q - p.n_kv;
    const device OxilBfT* vh = v_in + (size_t(tok) * size_t(p.n_kv) + size_t(h)) * size_t(D);
    float vals[16];
    float ss = 0.0f;
    for (uint b = 0u; b < n_blks; ++b) {
      const float v = bf_ld(vh[b * 32u + lane]);
      vals[b] = v;
      if (do_v_norm) ss = fma(v, v, ss);
    }
    if (do_v_norm) {
      const float inv = metal::rsqrt(simd_sum(ss) / float(D) + p.rms_eps);
      for (uint b = 0u; b < n_blks; ++b) vals[b] = bf_ld(bf_st(vals[b] * inv));
    }
    device uint8_t* dst = v_cache + (size_t(h) * size_t(p.kv_cap) + size_t(slot)) * kv_head_bytes;
    if (p.kv_mode == 0u) {
      device OxilBfT* dst_bf = reinterpret_cast<device OxilBfT*>(dst);
      for (uint b = 0u; b < n_blks; ++b) dst_bf[b * 32u + lane] = bf_st(vals[b]);
    } else if (p.kv_mode == 1u) {
      quantize_tq4_head(vals, dst, D, lane);
    } else {
      quantize_q4_asym_head(vals, dst, D, lane);
    }
  }
}
)";
}

}  // namespace oxil::metal
