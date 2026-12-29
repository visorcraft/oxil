#pragma once

#include "qwen4_moe_common.hpp"
#include "qwen4_moe_fast.hpp"

#include <string>

namespace oxil::metal {

// Dedicated HYPREX indirect-pointer MoE shaders for tiered Qwen4 layers (`decode L=1..16` &
// `prefill M=2..512`). Preserves 0-ULP bit-exact arithmetic with full-RAM shaders while keeping
// all full-RAM / pinned-layer shaders 100% untouched.

inline std::string build_qwen4_moe_hyprex_decode_source(
    bool use_bf16_hw, bool act_is_f16, int bits_r, int gs_r) {
  std::string src = build_qwen4_moe_common_source(use_bf16_hw, act_is_f16, bits_r, gs_r, 4, 64);
  src += build_qwen4_moe_fast_source();

  src += R"(
struct Q4HyprexExpertPtrs {
  ulong gu_w;
  ulong gu_s;
  ulong gu_b;
  ulong dn_w;
  ulong dn_s;
  ulong dn_b;
};

// Decode/Verify gate_up + SwiGLU for ANY bucket (`meta_small`, `meta_big`, `meta_big16`, `cnt=1..16`).
// Grid: {1, gu_ny, u_count}, TG: {64, 1, 1}.
kernel void oxil_q4_moe_hyprex_gu(
    const device OxilActT* x [[buffer(0)]],
    const device Q4HyprexExpertPtrs* eptrs [[buffer(1)]],
    const device uint* slot_info [[buffer(2)]],
    const device uint* meta [[buffer(3)]],
    device OxilActT* act_out [[buffer(4)]],
    constant Q4MoeParams& p [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint u = tgp.z;
  const uint expert = meta[u * 3u + 0u];
  if (expert == 0xFFFFFFFFu || expert >= p.NE) return;
  const uint start = meta[u * 3u + 1u];
  const uint count = meta[u * 3u + 2u];
  const bool wf16 = (p.rt_f16 != 0u);
  const Q4HyprexExpertPtrs ep = eptrs[expert];
  const device uint8_t* w_base = reinterpret_cast<const device uint8_t*>(ep.gu_w);
  const device ushort* s_base = reinterpret_cast<const device ushort*>(ep.gu_s);
  const device ushort* b_base = reinterpret_cast<const device ushort*>(ep.gu_b);

  if (p.gu_q4_fast != 0u) {
    const uint q_id = lane >> 3u, q_lane = lane & 7u;
    const uint r = tgp.y * 8u + sg * 4u + q_id;
    if (r >= p.NI) return;
    const size_t rg = size_t(r), ru = size_t(p.NI + r);
    for (uint off = 0u; off < count; off += 2u) {
      const uint c2 = min(2u, count - off);
      const uint st = start + off;
      const uint tok0 = slot_info[st * 2u];
      const uint tok1 = (c2 == 2u) ? slot_info[(st + 1u) * 2u] : tok0;
      const device OxilActT* x0 = x + size_t(tok0) * size_t(p.H);
      const device OxilActT* x1 = x + size_t(tok1) * size_t(p.H);
      q4_moe_gu_small_fast<OXIL_BITS_R, OXIL_GS_R>(
          w_base, s_base, b_base, x0, x1, rg, ru, r, p.H, c2, wf16, q_lane, st, p.NI, act_out);
    }
    return;
  }

  const uint r0 = tgp.y * 4u + sg * 2u;
  if (r0 >= p.NI) return;
  const bool has_r1 = (r0 + 1u < p.NI);
  const size_t rg0 = size_t(r0), rg1 = has_r1 ? (rg0 + 1u) : rg0;
  const size_t ru0 = size_t(p.NI + r0), ru1 = has_r1 ? (ru0 + 1u) : ru0;
  for (uint off = 0u; off < count; off += 2u) {
    const uint c2 = min(2u, count - off);
    const uint st = start + off;
    const uint tok0 = slot_info[st * 2u];
    const uint tok1 = (c2 == 2u) ? slot_info[(st + 1u) * 2u] : tok0;
    const device OxilActT* x0 = x + size_t(tok0) * size_t(p.H);
    const device OxilActT* x1 = x + size_t(tok1) * size_t(p.H);
    float g0_0 = 0.0f, g1_0 = 0.0f, u0_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, g1_1 = 0.0f, u0_1 = 0.0f, u1_1 = 0.0f;
#if OXIL_BITS_R == 0
    const size_t rb = size_t(p.H) * 2u;
    for (uint k_base = 0u; k_base < p.H; k_base += 512u) {
      const uint k = k_base + lane * 16u;
      if (k < p.H) {
        float xt0[16];
        (void)q4_load_xt16<0>(x0 + k, xt0);
        const size_t ko = size_t(k) * 2u;
        g0_0 += q4_qdot16<0>(w_base + rg0 * rb + ko, xt0, 0.0f, 0.0f, 0.0f, wf16);
        u0_0 += q4_qdot16<0>(w_base + ru0 * rb + ko, xt0, 0.0f, 0.0f, 0.0f, wf16);
        if (has_r1) {
          g1_0 += q4_qdot16<0>(w_base + rg1 * rb + ko, xt0, 0.0f, 0.0f, 0.0f, wf16);
          u1_0 += q4_qdot16<0>(w_base + ru1 * rb + ko, xt0, 0.0f, 0.0f, 0.0f, wf16);
        }
        if (c2 == 2u) {
          float xt1[16];
          (void)q4_load_xt16<0>(x1 + k, xt1);
          g0_1 += q4_qdot16<0>(w_base + rg0 * rb + ko, xt1, 0.0f, 0.0f, 0.0f, wf16);
          u0_1 += q4_qdot16<0>(w_base + ru0 * rb + ko, xt1, 0.0f, 0.0f, 0.0f, wf16);
          if (has_r1) {
            g1_1 += q4_qdot16<0>(w_base + rg1 * rb + ko, xt1, 0.0f, 0.0f, 0.0f, wf16);
            u1_1 += q4_qdot16<0>(w_base + ru1 * rb + ko, xt1, 0.0f, 0.0f, 0.0f, wf16);
          }
        }
      }
    }
#else
    const size_t rb = size_t(p.H) * size_t(OXIL_BITS_R) / 8u;
    const size_t ng = size_t(p.H / uint(OXIL_GS_R));
    for (uint k_base = 0u; k_base < p.H; k_base += 512u) {
      const uint k = k_base + lane * 16u;
      if (k < p.H) {
        const uint g = k / uint(OXIL_GS_R);
        float xt0[16];
        const float sx0 = q4_load_xt16<OXIL_BITS_R>(x0 + k, xt0);
        const size_t ko = size_t(k) * size_t(OXIL_BITS_R) / 8u;
        const float sg0 = w16_ld(s_base[rg0 * ng + g], wf16), bg0 = w16_ld(b_base[rg0 * ng + g], wf16);
        const float su0 = w16_ld(s_base[ru0 * ng + g], wf16), bu0 = w16_ld(b_base[ru0 * ng + g], wf16);
        g0_0 += q4_qdot16<OXIL_BITS_R>(w_base + rg0 * rb + ko, xt0, sg0, bg0, sx0);
        u0_0 += q4_qdot16<OXIL_BITS_R>(w_base + ru0 * rb + ko, xt0, su0, bu0, sx0);
        float sg1 = 0.0f, bg1 = 0.0f, su1 = 0.0f, bu1 = 0.0f;
        if (has_r1) {
          sg1 = w16_ld(s_base[rg1 * ng + g], wf16); bg1 = w16_ld(b_base[rg1 * ng + g], wf16);
          su1 = w16_ld(s_base[ru1 * ng + g], wf16); bu1 = w16_ld(b_base[ru1 * ng + g], wf16);
          g1_0 += q4_qdot16<OXIL_BITS_R>(w_base + rg1 * rb + ko, xt0, sg1, bg1, sx0);
          u1_0 += q4_qdot16<OXIL_BITS_R>(w_base + ru1 * rb + ko, xt0, su1, bu1, sx0);
        }
        if (c2 == 2u) {
          float xt1[16];
          const float sx1 = q4_load_xt16<OXIL_BITS_R>(x1 + k, xt1);
          g0_1 += q4_qdot16<OXIL_BITS_R>(w_base + rg0 * rb + ko, xt1, sg0, bg0, sx1);
          u0_1 += q4_qdot16<OXIL_BITS_R>(w_base + ru0 * rb + ko, xt1, su0, bu0, sx1);
          if (has_r1) {
            g1_1 += q4_qdot16<OXIL_BITS_R>(w_base + rg1 * rb + ko, xt1, sg1, bg1, sx1);
            u1_1 += q4_qdot16<OXIL_BITS_R>(w_base + ru1 * rb + ko, xt1, su1, bu1, sx1);
          }
        }
      }
    }
#endif
    g0_0 = simd_sum(g0_0); u0_0 = simd_sum(u0_0);
    if (has_r1) { g1_0 = simd_sum(g1_0); u1_0 = simd_sum(u1_0); }
    if (lane == 0u) {
      act_out[size_t(st) * size_t(p.NI) + size_t(r0)] = q4_moe_swiglu_val(g0_0, u0_0);
      if (has_r1) act_out[size_t(st) * size_t(p.NI) + size_t(r0 + 1u)] = q4_moe_swiglu_val(g1_0, u1_0);
    }
    if (c2 == 2u) {
      g0_1 = simd_sum(g0_1); u0_1 = simd_sum(u0_1);
      if (has_r1) { g1_1 = simd_sum(g1_1); u1_1 = simd_sum(u1_1); }
      if (lane == 0u) {
        act_out[size_t(st + 1u) * size_t(p.NI) + size_t(r0)] = q4_moe_swiglu_val(g0_1, u0_1);
        if (has_r1) act_out[size_t(st + 1u) * size_t(p.NI) + size_t(r0 + 1u)] = q4_moe_swiglu_val(g1_1, u1_1);
      }
    }
  }
}

// Decode/Verify down_proj for ANY bucket (`meta_small`, `meta_big`, `meta_big16`, `cnt=1..16`).
// Grid: {1, dn_ny, u_count}, TG: {64, 1, 1}.
kernel void oxil_q4_moe_hyprex_down(
    const device OxilActT* act [[buffer(0)]],
    const device Q4HyprexExpertPtrs* eptrs [[buffer(1)]],
    const device uint* meta [[buffer(2)]],
    device OxilActT* out_slots [[buffer(3)]],
    constant Q4MoeParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint u = tgp.z;
  const uint expert = meta[u * 3u + 0u];
  if (expert == 0xFFFFFFFFu || expert >= p.NE) return;
  const uint start = meta[u * 3u + 1u];
  const uint count = meta[u * 3u + 2u];
  const bool wf16 = (p.rt_f16 != 0u);
  const Q4HyprexExpertPtrs ep = eptrs[expert];
  const device uint8_t* w_base = reinterpret_cast<const device uint8_t*>(ep.dn_w);
  const device ushort* s_base = reinterpret_cast<const device ushort*>(ep.dn_s);
  const device ushort* b_base = reinterpret_cast<const device ushort*>(ep.dn_b);

  if (p.dn_q4_fast != 0u && p.NI == 512u) {
    const uint h_base = tgp.y * 32u + sg * 16u;
    if (h_base >= p.H) return;
    for (uint off = 0u; off < count; off += 2u) {
      const uint c2 = min(2u, count - off);
      const uint st = start + off;
      const device OxilActT* a0 = act + size_t(st) * size_t(p.NI);
      const device OxilActT* a1 = (c2 == 2u) ? (act + size_t(st + 1u) * size_t(p.NI)) : a0;
      q4_moe_down_ni512_fast<OXIL_BITS_R, OXIL_GS_R>(
          w_base, s_base, b_base, a0, a1, 0u, h_base, p.H, c2, wf16, lane, st, out_slots);
    }
    return;
  }

  if (p.dn_q4_fast != 0u) {
    const uint h_id = lane >> 4u, h_lane = lane & 15u;
    const uint ra_idx = tgp.y * 8u + sg * 4u + h_id * 2u;
    if (ra_idx >= p.H) return;
    const bool okb = (ra_idx + 1u < p.H);
    const size_t ra = size_t(ra_idx), rb_row = okb ? (ra + 1u) : ra;
    for (uint off = 0u; off < count; off += 2u) {
      const uint c2 = min(2u, count - off);
      const uint st = start + off;
      const device OxilActT* a0 = act + size_t(st) * size_t(p.NI);
      const device OxilActT* a1 = (c2 == 2u) ? (act + size_t(st + 1u) * size_t(p.NI)) : a0;
      q4_moe_down_gen_fast<OXIL_BITS_R, OXIL_GS_R>(
          w_base, s_base, b_base, a0, a1, ra, rb_row, ra_idx, okb, p.H, p.NI, c2, wf16, h_lane, st, out_slots);
    }
    return;
  }

  const uint r0 = tgp.y * 4u + sg * 2u;
  if (r0 >= p.H) return;
  const bool has_r1 = (r0 + 1u < p.H);
  const size_t rr0 = size_t(r0), rr1 = has_r1 ? (rr0 + 1u) : rr0;
  for (uint off = 0u; off < count; off += 2u) {
    const uint c2 = min(2u, count - off);
    const uint st = start + off;
    const device OxilActT* a0 = act + size_t(st) * size_t(p.NI);
    const device OxilActT* a1 = (c2 == 2u) ? (act + size_t(st + 1u) * size_t(p.NI)) : a0;
    float y0_0 = 0.0f, y1_0 = 0.0f, y0_1 = 0.0f, y1_1 = 0.0f;
#if OXIL_BITS_R == 0
    const size_t rb = size_t(p.NI) * 2u;
    for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
      const uint k = k_base + lane * 16u;
      if (k < p.NI) {
        float xt0[16];
        (void)q4_load_xt16<0>(a0 + k, xt0);
        const size_t ko = size_t(k) * 2u;
        y0_0 += q4_qdot16<0>(w_base + rr0 * rb + ko, xt0, 0.0f, 0.0f, 0.0f, wf16);
        if (has_r1) y1_0 += q4_qdot16<0>(w_base + rr1 * rb + ko, xt0, 0.0f, 0.0f, 0.0f, wf16);
        if (c2 == 2u) {
          float xt1[16];
          (void)q4_load_xt16<0>(a1 + k, xt1);
          y0_1 += q4_qdot16<0>(w_base + rr0 * rb + ko, xt1, 0.0f, 0.0f, 0.0f, wf16);
          if (has_r1) y1_1 += q4_qdot16<0>(w_base + rr1 * rb + ko, xt1, 0.0f, 0.0f, 0.0f, wf16);
        }
      }
    }
#else
    const size_t rb = size_t(p.NI) * size_t(OXIL_BITS_R) / 8u;
    const size_t ng = size_t(p.NI / uint(OXIL_GS_R));
    for (uint k_base = 0u; k_base < p.NI; k_base += 512u) {
      const uint k = k_base + lane * 16u;
      if (k < p.NI) {
        const uint g = k / uint(OXIL_GS_R);
        float xt0[16];
        const float sx0 = q4_load_xt16<OXIL_BITS_R>(a0 + k, xt0);
        const size_t ko = size_t(k) * size_t(OXIL_BITS_R) / 8u;
        const float s0 = w16_ld(s_base[rr0 * ng + g], wf16), b0 = w16_ld(b_base[rr0 * ng + g], wf16);
        y0_0 += q4_qdot16<OXIL_BITS_R>(w_base + rr0 * rb + ko, xt0, s0, b0, sx0);
        float s1 = 0.0f, b1 = 0.0f;
        if (has_r1) {
          s1 = w16_ld(s_base[rr1 * ng + g], wf16); b1 = w16_ld(b_base[rr1 * ng + g], wf16);
          y1_0 += q4_qdot16<OXIL_BITS_R>(w_base + rr1 * rb + ko, xt0, s1, b1, sx0);
        }
        if (c2 == 2u) {
          float xt1[16];
          const float sx1 = q4_load_xt16<OXIL_BITS_R>(a1 + k, xt1);
          y0_1 += q4_qdot16<OXIL_BITS_R>(w_base + rr0 * rb + ko, xt1, s0, b0, sx1);
          if (has_r1) y1_1 += q4_qdot16<OXIL_BITS_R>(w_base + rr1 * rb + ko, xt1, s1, b1, sx1);
        }
      }
    }
#endif
    y0_0 = simd_sum(y0_0);
    if (has_r1) y1_0 = simd_sum(y1_0);
    if (lane == 0u) {
      out_slots[size_t(st) * size_t(p.H) + size_t(r0)] = act_st(y0_0);
      if (has_r1) out_slots[size_t(st) * size_t(p.H) + size_t(r0 + 1u)] = act_st(y1_0);
    }
    if (c2 == 2u) {
      y0_1 = simd_sum(y0_1);
      if (has_r1) y1_1 = simd_sum(y1_1);
      if (lane == 0u) {
        out_slots[size_t(st + 1u) * size_t(p.H) + size_t(r0)] = act_st(y0_1);
        if (has_r1) out_slots[size_t(st + 1u) * size_t(p.H) + size_t(r0 + 1u)] = act_st(y1_1);
      }
    }
  }
}
)";
  return src;
}

inline std::string build_qwen4_moe_hyprex_prefill_source(
    bool use_bf16_hw, bool act_is_f16, int bits_r, int gs_r) {
  std::string src = build_qwen4_act_preamble(use_bf16_hw, act_is_f16);
  src += build_qwen4_quant_helpers_source(use_bf16_hw);
  src += "#define OXIL_MP_BITS " + std::to_string(bits_r) + "\n";
  src += "#define OXIL_MP_GS " + std::to_string(gs_r) + "\n";

  src += R"(
struct Q4MoePrefillParams {
  uint M;
  uint H;
  uint NI;
  uint NE;
  uint TOPK;
  uint has_packed_sg;
  uint rt_f16;
  uint norm_topk_prob;
  uint tile_m;
  uint sh_ni;
  uint _pad0;
  uint _pad1;
};

struct Q4HyprexExpertPtrs {
  ulong gu_w;
  ulong gu_s;
  ulong gu_b;
  ulong dn_w;
  ulong dn_s;
  ulong dn_b;
};

inline OxilActT q4_hx_swiglu(float g_s, float u_s) {
  const float gv = act_ld(act_st(g_s));
  const float uv = act_ld(act_st(u_s));
  const float sig = act_ld(act_st(oxil_sigmoid(gv)));
  return act_st(act_ld(act_st(gv * sig)) * uv);
}

inline float q4_hx_half_simd_max(float v) {
  v = metal::max(v, simd_shuffle_xor(v, 8));
  v = metal::max(v, simd_shuffle_xor(v, 4));
  v = metal::max(v, simd_shuffle_xor(v, 2));
  v = metal::max(v, simd_shuffle_xor(v, 1));
  return v;
}

union Q4HxGuSmem {
  struct {
    OxilQ4MmaT As[32u][72u];
    OxilQ4MmaT Bs[32u][72u];
  } ab;
  float Cs[32u][32u];
};

// Indirect MMA gate_up + SwiGLU reading per-expert GPU addresses from `eptrs[eid]`.
// Indirect Grid: {ceil(NI / 16), n_tiles, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_moe_hyprex_prefill_gu_mma(
    const device OxilQ4MmaT* x_in [[buffer(0)]],
    const device float* x_unscale [[buffer(1)]],
    const device Q4HyprexExpertPtrs* eptrs [[buffer(2)]],
    const device uint2* tile_descs [[buffer(3)]],
    const device uint* sorted_slots [[buffer(4)]],
    device OxilActT* act_out [[buffer(5)]],
    constant Q4MoePrefillParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, STRIDE = 72u;
  const uint pair0 = tgp.x * 16u;
  if (pair0 >= p.NI) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const uint tid = sg * 32u + lane;

  const Q4HyprexExpertPtrs ep = eptrs[eid];
  const device uint8_t* rt_w = reinterpret_cast<const device uint8_t*>(ep.gu_w);
  const device ushort* rt_s = reinterpret_cast<const device ushort*>(ep.gu_s);
  const device ushort* rt_b = reinterpret_cast<const device ushort*>(ep.gu_b);

  alignas(16) threadgroup Q4HxGuSmem smem;
  threadgroup uint batch_tok[32];
  if (tid < 32u) batch_tok[tid] = (tid < nb) ? (sorted_slots[b0 + tid] / p.TOPK) : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_gu = sg & 1u;
  const bool ok_m0 = (sg_m < nb);
  const bool ok_m1 = (sg_m + 8u < nb);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;
  const uint is_up = b_r >> 4u;
  const uint col_n = pair0 + (b_r & 15u);
  const bool col_ok = (col_n < p.NI);
  const size_t row_in_mat = size_t(is_up * p.NI + (col_ok ? col_n : 0u));
  const bool wf16 = (p.rt_f16 != 0u);
#if OXIL_Q4_BF16_MMA
  const device OxilActT* x_raw = reinterpret_cast<const device OxilActT*>(x_in);
#endif

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 2u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint n_loads = (nb > 24u) ? 512u : ((nb > 16u) ? 384u : ((nb > 8u) ? 256u : 128u));
  for (uint k_base = 0u; k_base < p.H; k_base += BK) {
    for (uint idx = tid; idx < n_loads; idx += 128u) {
      const uint ar = idx >> 4u;
      const uint ac = (idx & 15u) << 2u;
      threadgroup vec<OxilQ4MmaT, 4>* xd =
          reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(&smem.ab.As[ar][ac]);
      if (ar < nb) {
        const size_t xoff = size_t(batch_tok[ar]) * size_t(p.H) + size_t(k_base + ac);
#if !OXIL_Q4_BF16_MMA
        xd[0] = reinterpret_cast<const device half4*>(x_in + xoff)[0];
#elif !OXIL_ACT_F16
        xd[0] = reinterpret_cast<const device bfloat4*>(x_raw + xoff)[0];
#else
        xd[0] = bfloat4(q4_act_ld4(x_raw + xoff));
#endif
      } else {
        xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      }
    }
    threadgroup vec<OxilQ4MmaT, 4>* wd =
        reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(&smem.ab.Bs[b_r][b_q * 16u]);
    if (col_ok) {
      const uint k0 = k_base + b_q * 16u;
#if OXIL_MP_BITS == 0
      q4_dequant16_sram<0>(rt_w + (row_in_mat * size_t(p.H) + size_t(k0)) * 2u, 0.0f, 0.0f, wd, wf16);
#else
      const size_t rb = size_t(p.H) * size_t(OXIL_MP_BITS) / 8u;
      const size_t ng = size_t(p.H / uint(OXIL_MP_GS));
      const uint g = k0 / uint(OXIL_MP_GS);
      q4_dequant16_sram<OXIL_MP_BITS>(
          rt_w + row_in_mat * rb + size_t(k0) * size_t(OXIL_MP_BITS) / 8u,
          w16_ld(rt_s[row_in_mat * ng + size_t(g)], wf16),
          w16_ld(rt_b[row_in_mat * ng + size_t(g)], wf16), wd);
#endif
    } else {
      wd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      wd[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok_m0) {
#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        OxilQ4Sgm ma0, mb0, mb1;
        simdgroup_load(ma0, &smem.ab.As[sg_m][kk], STRIDE);
        simdgroup_load(mb0, &smem.ab.Bs[sg_gu * 16u + 0u][kk], STRIDE, ulong2(0, 0), true);
        simdgroup_load(mb1, &smem.ab.Bs[sg_gu * 16u + 8u][kk], STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
        if (ok_m1) {
          OxilQ4Sgm ma1;
          simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][kk], STRIDE);
          simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
          simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (ok_m0) {
    simdgroup_store(acc[0][0], &smem.Cs[sg_m][sg_gu * 16u + 0u], 32u);
    simdgroup_store(acc[0][1], &smem.Cs[sg_m][sg_gu * 16u + 8u], 32u);
    if (ok_m1) {
      simdgroup_store(acc[1][0], &smem.Cs[sg_m + 8u][sg_gu * 16u + 0u], 32u);
      simdgroup_store(acc[1][1], &smem.Cs[sg_m + 8u][sg_gu * 16u + 8u], 32u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < nb * 16u; idx += 128u) {
    const uint r = idx >> 4u;
    const uint c = idx & 15u;
    const uint col = pair0 + c;
    if (col < p.NI) {
#if !OXIL_Q4_BF16_MMA
      const float sc = x_unscale[batch_tok[r]];
      act_out[size_t(b0 + r) * size_t(p.NI) + size_t(col)] =
          q4_hx_swiglu(smem.Cs[r][c] * sc, smem.Cs[r][16u + c] * sc);
#else
      act_out[size_t(b0 + r) * size_t(p.NI) + size_t(col)] =
          q4_hx_swiglu(smem.Cs[r][c], smem.Cs[r][16u + c]);
#endif
    }
  }
}

union Q4HxDownSmem {
  struct {
    OxilQ4MmaT As[32u][72u];
    OxilQ4MmaT Bs[64u][72u];
  } ab;
  float Cs[32u][64u];
};

// Indirect MMA down_proj reading per-expert GPU addresses from `eptrs[eid]`.
// Indirect Grid: {ceil(H / 64), n_tiles, 1}, TG: {128, 1, 1}.
kernel void oxil_q4_moe_hyprex_prefill_down_mma(
    const device OxilActT* act_in [[buffer(0)]],
    const device Q4HyprexExpertPtrs* eptrs [[buffer(1)]],
    const device uint2* tile_descs [[buffer(2)]],
    const device uint* sorted_slots [[buffer(3)]],
    device OxilActT* out_slots [[buffer(4)]],
    constant Q4MoePrefillParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BK = 64u, STRIDE = 72u;
  const uint n0 = tgp.x * 64u;
  if (n0 >= p.H) return;
  const uint2 td = tile_descs[tgp.y];
  const uint eid = td.x;
  const uint b0 = td.y >> 8u;
  const uint nb = td.y & 0xFFu;
  const uint tid = sg * 32u + lane;

  const Q4HyprexExpertPtrs ep = eptrs[eid];
  const device uint8_t* rt_w = reinterpret_cast<const device uint8_t*>(ep.dn_w);
  const device ushort* rt_s = reinterpret_cast<const device ushort*>(ep.dn_s);
  const device ushort* rt_b = reinterpret_cast<const device ushort*>(ep.dn_b);

  alignas(16) threadgroup Q4HxDownSmem smem;
  threadgroup uint batch_sl[32];
  if (tid < 32u) batch_sl[tid] = (tid < nb) ? sorted_slots[b0 + tid] : 0u;
#if !OXIL_Q4_BF16_MMA
  threadgroup float x_inv[32];
  threadgroup float x_unscale[32];
  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint r = pass * 8u + (tid >> 4u);
    const uint c4 = (tid & 15u) * 4u;
    float mx = 0.0f;
    if (r < nb) {
      const device OxilActT* ap = act_in + size_t(b0 + r) * size_t(p.NI) + size_t(c4);
      for (uint kb = 0u; kb < p.NI; kb += BK) {
        const float4 fv = metal::abs(q4_act_ld4(ap + size_t(kb)));
        mx = metal::max(mx, metal::max(metal::max(fv.x, fv.y), metal::max(fv.z, fv.w)));
      }
    }
    mx = q4_hx_half_simd_max(mx);
    if ((tid & 15u) == 0u && r < 32u) {
      x_inv[r] = (r < nb && mx > 1e-30f) ? (1024.0f / mx) : 0.0f;
      x_unscale[r] = (r < nb && mx > 1e-30f) ? (mx / (1024.0f * 64.0f)) : 0.0f;
    }
  }
#endif
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sg_m = (sg >> 1u) * 16u;
  const uint sg_n = (sg & 1u) * 32u;
  const bool ok_m0 = (sg_m < nb);
  const bool ok_m1 = (sg_m + 8u < nb);
  const uint b_r = tid >> 2u;
  const uint b_q = tid & 3u;
  const bool wf16 = (p.rt_f16 != 0u);

  simdgroup_float8x8 acc[2][4];
  for (uint i = 0u; i < 2u; ++i)
    for (uint j = 0u; j < 4u; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint n_loads = (nb > 24u) ? 512u : ((nb > 16u) ? 384u : ((nb > 8u) ? 256u : 128u));
  for (uint k_base = 0u; k_base < p.NI; k_base += BK) {
    for (uint idx = tid; idx < n_loads; idx += 128u) {
      const uint ar = idx >> 4u;
      const uint ac = (idx & 15u) << 2u;
      threadgroup vec<OxilQ4MmaT, 4>* xd =
          reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(&smem.ab.As[ar][ac]);
      if (ar < nb) {
        const device OxilActT* ap = act_in + size_t(b0 + ar) * size_t(p.NI) + size_t(k_base + ac);
#if !OXIL_Q4_BF16_MMA
        xd[0] = half4(q4_act_ld4(ap) * x_inv[ar]);
#elif !OXIL_ACT_F16
        xd[0] = reinterpret_cast<const device bfloat4*>(ap)[0];
#else
        xd[0] = bfloat4(q4_act_ld4(ap));
#endif
      } else {
        xd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      }
    }
    for (uint h2 = 0u; h2 < 2u; ++h2) {
      const uint rr = b_r + h2 * 32u;
      const uint gn = n0 + rr;
      threadgroup vec<OxilQ4MmaT, 4>* wd =
          reinterpret_cast<threadgroup vec<OxilQ4MmaT, 4>*>(&smem.ab.Bs[rr][b_q * 16u]);
      if (gn < p.H) {
        const size_t row = size_t(gn);
        const uint k0 = k_base + b_q * 16u;
#if OXIL_MP_BITS == 0
        q4_dequant16_sram<0>(rt_w + (row * size_t(p.NI) + size_t(k0)) * 2u, 0.0f, 0.0f, wd, wf16);
#else
        const size_t rb = size_t(p.NI) * size_t(OXIL_MP_BITS) / 8u;
        const size_t ng = size_t(p.NI / uint(OXIL_MP_GS));
        const uint g = k0 / uint(OXIL_MP_GS);
        q4_dequant16_sram<OXIL_MP_BITS>(
            rt_w + row * rb + size_t(k0) * size_t(OXIL_MP_BITS) / 8u,
            w16_ld(rt_s[row * ng + size_t(g)], wf16),
            w16_ld(rt_b[row * ng + size_t(g)], wf16), wd);
#endif
      } else {
        wd[0] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[1] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
        wd[2] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f)); wd[3] = vec<OxilQ4MmaT, 4>(OxilQ4MmaT(0.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok_m0) {
#pragma unroll
      for (uint kk = 0u; kk < 64u; kk += 8u) {
        OxilQ4Sgm ma0, mb[4];
        simdgroup_load(ma0, &smem.ab.As[sg_m][kk], STRIDE);
#pragma unroll
        for (uint j = 0u; j < 4u; ++j)
          simdgroup_load(mb[j], &smem.ab.Bs[sg_n + j * 8u][kk], STRIDE, ulong2(0, 0), true);
#pragma unroll
        for (uint j = 0u; j < 4u; ++j)
          simdgroup_multiply_accumulate(acc[0][j], ma0, mb[j], acc[0][j]);
        if (ok_m1) {
          OxilQ4Sgm ma1;
          simdgroup_load(ma1, &smem.ab.As[sg_m + 8u][kk], STRIDE);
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

  for (uint idx = tid; idx < nb * 64u; idx += 128u) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    const uint gn = n0 + c;
    if (gn < p.H) {
#if !OXIL_Q4_BF16_MMA
      out_slots[size_t(batch_sl[r]) * size_t(p.H) + size_t(gn)] = act_st(smem.Cs[r][c] * x_unscale[r]);
#else
      out_slots[size_t(batch_sl[r]) * size_t(p.H) + size_t(gn)] = act_st(smem.Cs[r][c]);
#endif
    }
  }
}
)";
  return src;
}

}  // namespace oxil::metal
