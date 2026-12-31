#import "oxil_qwen4_hyprex_internal.hpp"
#import "oxil_qwen4.hpp"
#import "oxil_qgemm.hpp"

#include "oxil-metal/src/ffi.rs.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace oxil::metal {

namespace {

void encode_q4_hyprex_shared(
    OxilCommandStream& st,
    OxilArena& arena,
    const Qwen4LayerDesc& ly,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L,
    std::uint32_t H,
    std::uint32_t sh_ni,
    bool f16,
    bool need_pre) {
  encode_q4_linear(st, arena, ly.moe.sh_gate_up, sc.mixed_in, sc.fitq_moe_sh_gu, L, sc, f16, f16, need_pre);
  st.barrier();
  st.set_pipeline(get_fitq_aux_pso("oxil_q4_fitq_swiglu_split", f16));
  st.set_buffer(sc.fitq_moe_sh_gu, 0);
  st.set_buffer(sc.fitq_moe_sh_act, 1);
  st.set_bytes(&sh_ni, sizeof(sh_ni), 2);
  st.dispatch(MTLSizeMake((sh_ni + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
  st.barrier();
  const BufRef sh_slot_dst{
      sc.moe_slots.mtl_buf,
      sc.moe_slots.offset + 256ULL * static_cast<std::uint64_t>(H) * 2ULL,
      static_cast<std::uint64_t>(L) * static_cast<std::uint64_t>(H) * 2ULL};
  encode_q4_linear(st, arena, ly.moe.sh_down, sc.fitq_moe_sh_act, sh_slot_dst, L, sc, f16, f16, false);
  st.barrier();
}

void encode_q4_hyprex_routed_meta(
    OxilCommandStream& st,
    const Qwen4ScratchRefs& sc,
    const BufRef& eptrs_ref,
    const BufRef& meta_ref,
    std::uint32_t u_cnt,
    id<MTLComputePipelineState> gu_pso,
    id<MTLComputePipelineState> dn_pso,
    std::uint32_t gu_ny,
    std::uint32_t dn_ny,
    Q4HyprexMoeParams mp,
    bool gu_is_f16,
    bool dn_is_f16) {
  if (u_cnt == 0u) return;
  mp.rt_f16 = gu_is_f16 ? 1u : 0u;
  st.set_pipeline(gu_pso);
  st.set_buffer(sc.mixed_in, 0);
  st.set_buffer(eptrs_ref, 1);
  st.set_buffer(sc.moe_slot_info, 2);
  st.set_buffer(meta_ref, 3);
  st.set_buffer(sc.moe_act, 4);
  st.set_bytes(&mp, sizeof(mp), 5);
  st.dispatch(MTLSizeMake(1, gu_ny, u_cnt), MTLSizeMake(64, 1, 1));
  st.barrier();

  mp.rt_f16 = dn_is_f16 ? 1u : 0u;
  st.set_pipeline(dn_pso);
  st.set_buffer(sc.moe_act, 0);
  st.set_buffer(eptrs_ref, 1);
  st.set_buffer(meta_ref, 2);
  st.set_buffer(sc.moe_slots, 3);
  st.set_bytes(&mp, sizeof(mp), 4);
  st.dispatch(MTLSizeMake(1, dn_ny, u_cnt), MTLSizeMake(64, 1, 1));
  st.barrier();
}

}  // namespace

void run_q4_moe_hyprex_decode(
    Qwen4Runtime& rt,
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L,
    std::uint64_t step_ple_buf,
    std::uint64_t logits_out_buf,
    std::uint64_t oracle_out_buf,
    std::uint64_t hidden_out_buf,
    std::uint64_t slot_info_shared_off,
    std::uint64_t meta_s_shared_off,
    std::uint64_t meta_b_shared_off,
    std::uint64_t meta_b16_shared_off) {
  auto* hx = reinterpret_cast<Qwen4HyprexState*>(plan.hyprex_handle);
  if (!hx || !hx->arena || ly.moe.hyprex_tiered_idx < 0) {
    throw std::runtime_error("oxil-q4-hyprex: missing HYPREX state on tiered decode layer");
  }
  const std::uint32_t t_idx = static_cast<std::uint32_t>(ly.moe.hyprex_tiered_idx);
  const auto& m = ly.moe;
  const std::uint32_t H = plan.hidden_size;
  const std::uint32_t NI = m.intermediate_size;
  const std::uint32_t sh_ni = m.sh_gate_up.out_features / 2u;
  const bool f16 = plan.act_is_f16;
  const auto& lm = hx->layers[t_idx];

  // Phase 1 (GPU, tiny ~25 us): prescale + router + sh_gate + route_pack ONLY.
  // Moving Shared FFN into Pass 1 overlaps `Shared + HIT experts` with SSD MISS reads!
  const std::uint32_t r_flags = (f16 ? 5u : 0u) | (m.router.is_f16 ? 2u : 0u);
  const std::uint32_t sg_flags = (f16 ? 5u : 0u) | (m.sh_gate.is_f16 ? 2u : 0u);
  const std::uint32_t sh_gu_flags = (f16 ? 5u : 0u) | (m.sh_gate_up.is_f16 ? 2u : 0u);
  const bool need_pre =
      qgemm_needs_prescale(stream.using_metal4(), L, m.router.out_features, m.router.in_features,
                           m.router.bits, m.router.group_size, 0u, r_flags, m.router.w_off) ||
      (!m.has_packed_sg &&
       qgemm_needs_prescale(stream.using_metal4(), L, m.sh_gate.out_features, m.sh_gate.in_features,
                            m.sh_gate.bits, m.sh_gate.group_size, 0u, sg_flags, m.sh_gate.w_off)) ||
      qgemm_needs_prescale(stream.using_metal4(), L, m.sh_gate_up.out_features,
                           m.sh_gate_up.in_features, m.sh_gate_up.bits, m.sh_gate_up.group_size,
                           0u, sh_gu_flags, m.sh_gate_up.w_off);
  if (need_pre) {
    encode_prescale_x(stream, sc.mixed_in, sc.x_mma, sc.x_unscale, L, H, f16);
    stream.barrier();
  }
  encode_q4_linear(stream, arena, m.router, sc.mixed_in, sc.moe_rlogits, L, sc, f16, f16, need_pre);
  if (!m.has_packed_sg) {
    encode_q4_linear(stream, arena, m.sh_gate, sc.mixed_in, sc.moe_sh_in, L, sc, f16, f16, need_pre);
  }
  stream.barrier();

  auto fast_bits = [](std::uint32_t b) noexcept {
    return b == 0u || b == 2u || b == 3u || b == 4u || b == 6u || b == 8u;
  };
  const std::uint32_t gu_q4 = (fast_bits(lm.gu_bits) && (H & 255u) == 0u) ? 1u : 0u;
  const std::uint32_t dn_q4 = (fast_bits(lm.dn_bits) && (NI & 511u) == 0u) ? 1u : 0u;
  Q4HyprexMoeParams mp{
      L, H, NI, m.num_experts, m.top_k, m.has_packed_sg ? 1u : 0u,
      lm.gu_is_f16 ? 1u : 0u, 0u, m.norm_topk_prob ? 1u : 0u, gu_q4, dn_q4, 1u};

  const char* route_fn = (m.num_experts <= 256u) ? "oxil_q4_moe_route_pack_256" : "oxil_q4_moe_route_pack";
  stream.set_pipeline(get_q4_moe_pso(route_fn, f16, lm.gu_bits, lm.gu_gs, 4u, 64u));
  stream.set_buffer(sc.moe_rlogits, 0);
  stream.set_buffer(sc.moe_sh_in, 1);
  stream.set_buffer(sc.moe_slot_info, 2);
  stream.set_buffer(sc.moe_slot_w, 3);
  stream.set_buffer(sc.moe_meta_s, 4);
  stream.set_buffer(sc.moe_meta_b, 5);
  stream.set_buffer(sc.moe_sh_out, 6);
  stream.set_buffer(sc.moe_indirect, 7);
  stream.set_bytes(&mp, sizeof(mp), 8);
  stream.set_buffer(sc.moe_meta_b16, 9);
  stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
  stream.commit_and_wait();

  const auto* slot_info_p = static_cast<const std::uint32_t*>(arena.shared_ptr(slot_info_shared_off));
  const auto* meta_s_p = static_cast<const std::uint32_t*>(arena.shared_ptr(meta_s_shared_off));
  const auto* meta_b_p = static_cast<const std::uint32_t*>(arena.shared_ptr(meta_b_shared_off));
  const auto* meta_b16_p = static_cast<const std::uint32_t*>(arena.shared_ptr(meta_b16_shared_off));
  const std::uint32_t u_s = meta_s_p[257u * 3u];
  const std::uint32_t u_b = meta_b_p[95u * 3u];
  const std::uint32_t u_b16 = meta_b16_p[35u * 3u];

  // Collect unique routed expert IDs + multi-token PACER/H-OPT hints (`meta_b`, `meta_b16`).
  bool seen[512] = {};
  hx->tmp_eids.clear();
  const std::uint32_t total = L * m.top_k;
  const std::uint32_t* tok_exps = slot_info_p + 768u;
  for (std::uint32_t i = 0u; i < total; ++i) {
    const std::uint32_t e = tok_exps[i];
    if (e < m.num_experts && !seen[e]) {
      seen[e] = true;
      hx->tmp_eids.push_back(e);
    }
  }
  if (L > 1u && (u_b > 0u || u_b16 > 0u)) {
    std::uint32_t hot_multi[256];
    std::size_t n_hm = 0u;
    auto collect_multi = [&](const std::uint32_t* mp_arr, std::uint32_t u_cnt) {
      for (std::uint32_t u = 0u; u < u_cnt && n_hm < 256u; ++u) {
        const std::uint32_t e = mp_arr[u * 3u];
        if (e < m.num_experts) hot_multi[n_hm++] = e;
      }
    };
    collect_multi(meta_b_p, u_b);
    collect_multi(meta_b16_p, u_b16);
    if (n_hm > 0u) hx->arena->hint_future_experts(t_idx, hot_multi, n_hm, 16u);
  }

  const std::size_t n_uniq = hx->tmp_eids.size();
  if (hx->tmp_addrs.size() < n_uniq) hx->tmp_addrs.resize(n_uniq);
  std::uint8_t is_hit[512] = {};
  HyprexSplitExecPlan split_plan;
  hx->arena->plan_split_layer(
      t_idx, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data(), is_hit, split_plan);

  const std::uint32_t gu_ny = (gu_q4 != 0u) ? ((NI + 7u) / 8u) : ((NI + 3u) / 4u);
  const std::uint32_t dn_ny =
      (dn_q4 != 0u && NI == 512u) ? ((H + 31u) / 32u)
                                  : ((dn_q4 != 0u) ? ((H + 7u) / 8u) : ((H + 3u) / 4u));
  id<MTLComputePipelineState> gu_pso =
      q4_hyprex_dec_pso("oxil_q4_moe_hyprex_gu", f16, lm.gu_bits, lm.gu_gs);
  id<MTLComputePipelineState> dn_pso =
      q4_hyprex_dec_pso("oxil_q4_moe_hyprex_down", f16, lm.dn_bits, lm.dn_gs);

  auto encode_combine = [&](OxilCommandStream& st) {
    mp.rt_f16 = lm.dn_is_f16 ? 1u : 0u;
    st.set_pipeline(get_q4_moe_pso("oxil_q4_moe_combine", f16, lm.dn_bits, lm.dn_gs, 4u, 64u));
    st.set_buffer(sc.moe_slots, 0);
    st.set_buffer(sc.moe_slot_info, 1);
    st.set_buffer(sc.moe_slot_w, 2);
    st.set_buffer(sc.moe_sh_out, 3);
    st.set_buffer(sc.mlp_out, 4);
    st.set_bytes(&mp, sizeof(mp), 5);
    st.dispatch(MTLSizeMake((H + 255u) / 256u, L, 1), MTLSizeMake(256, 1, 1));
    st.barrier();
  };

  // Fast path A (100% HIT or `OXIL_HYPREX_SYNC=1`): single fused CB for Shared + ALL routed + combine!
  if (split_plan.n_misses == 0u || !hyprex_async_overlap_enabled()) {
    if (split_plan.n_misses > 0u) {
      (void)hx->arena->load_split_misses(split_plan, hx->tmp_eids.data(), hx->tmp_addrs.data());
    }
    Q4HyprexExpertPtrsGpu* dst =
        hx->eptrs_host + static_cast<std::size_t>(t_idx) * static_cast<std::size_t>(hx->experts_per_layer);
    hx->write_eptrs_to(t_idx, dst, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data());
    stream.begin();
    rt.attach_transient_residency(
        stream, nullptr, caches, step_ple_buf, logits_out_buf, oracle_out_buf, hidden_out_buf,
        plan.hyprex_handle);
    q4_hyprex_mark_m3_slabs(stream, *hx);
    encode_q4_hyprex_shared(stream, arena, ly, sc, L, H, sh_ni, f16, need_pre);
    const BufRef eptrs_ref = hx->layer_eptrs_ref(t_idx);
    encode_q4_hyprex_routed_meta(stream, sc, eptrs_ref, sc.moe_meta_s, u_s, gu_pso, dn_pso, gu_ny, dn_ny, mp, lm.gu_is_f16, lm.dn_is_f16);
    encode_q4_hyprex_routed_meta(stream, sc, eptrs_ref, sc.moe_meta_b, u_b, gu_pso, dn_pso, gu_ny, dn_ny, mp, lm.gu_is_f16, lm.dn_is_f16);
    encode_q4_hyprex_routed_meta(stream, sc, eptrs_ref, sc.moe_meta_b16, u_b16, gu_pso, dn_pso, gu_ny, dn_ny, mp, lm.gu_is_f16, lm.dn_is_f16);
    encode_combine(stream);
    return;
  }

  // Split-Pass HIT-First Overlap (or Shared-only overlap when `n_hits == 0` / split disabled):
  // Partition `(expert, start, count)` work units into Pass 1 (HITs) & Pass 2 (MISSes).
  std::uint8_t hit_lut[512] = {};
  if (hyprex_split_pass_enabled() && split_plan.n_hits > 0u) {
    for (std::size_t i = 0u; i < n_uniq; ++i) {
      if (is_hit[i]) hit_lut[hx->tmp_eids[i]] = 1u;
    }
  }
  auto* p1_meta = reinterpret_cast<std::uint32_t*>(hx->split_host + kQ4SplitP1MetaOff);
  auto* p2_meta = reinterpret_cast<std::uint32_t*>(hx->split_host + kQ4SplitP2MetaOff);
  std::uint32_t n_p1 = 0u, n_p2 = 0u;
  auto partition_meta = [&](const std::uint32_t* src, std::uint32_t cnt) {
    for (std::uint32_t u = 0u; u < cnt; ++u) {
      const std::uint32_t e = src[u * 3u + 0u];
      if (e >= m.num_experts) continue;
      if (hit_lut[e] != 0u && n_p1 < 512u) {
        p1_meta[n_p1 * 3u + 0u] = e;
        p1_meta[n_p1 * 3u + 1u] = src[u * 3u + 1u];
        p1_meta[n_p1 * 3u + 2u] = src[u * 3u + 2u];
        ++n_p1;
      } else if (n_p2 < 512u) {
        p2_meta[n_p2 * 3u + 0u] = e;
        p2_meta[n_p2 * 3u + 1u] = src[u * 3u + 1u];
        p2_meta[n_p2 * 3u + 2u] = src[u * 3u + 2u];
        ++n_p2;
      }
    }
  };
  partition_meta(meta_s_p, u_s);
  partition_meta(meta_b_p, u_b);
  partition_meta(meta_b16_p, u_b16);

  auto* p1_eptrs = reinterpret_cast<Q4HyprexExpertPtrsGpu*>(hx->split_host + kQ4SplitP1EptrsOff);
  auto* p2_eptrs = reinterpret_cast<Q4HyprexExpertPtrsGpu*>(hx->split_host + kQ4SplitP2EptrsOff);
  if (n_p1 > 0u) {
    hx->write_eptrs_to(t_idx, p1_eptrs, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data(), is_hit, 1u);
  }
  const BufRef p1_eptrs_ref = hx->split_ref(kQ4SplitP1EptrsOff, 24576u);
  const BufRef p2_eptrs_ref = hx->split_ref(kQ4SplitP2EptrsOff, 24576u);
  const BufRef p1_meta_ref = hx->split_ref(kQ4SplitP1MetaOff, 6144u);
  const BufRef p2_meta_ref = hx->split_ref(kQ4SplitP2MetaOff, 6144u);

  if (stream.using_metal4() && !OxilContext::instance().m4_poisoned()) {
    OxilCommandStream& aux = rt.ensure_hyprex_aux_m4();
    aux.wait_and_check_committed();
    aux.begin();
    rt.attach_transient_residency(
        aux, nullptr, caches, step_ple_buf, logits_out_buf, oracle_out_buf, hidden_out_buf,
        plan.hyprex_handle);
    encode_q4_hyprex_shared(aux, arena, ly, sc, L, H, sh_ni, f16, need_pre);
    encode_q4_hyprex_routed_meta(aux, sc, p1_eptrs_ref, p1_meta_ref, n_p1, gu_pso, dn_pso, gu_ny, dn_ny, mp, lm.gu_is_f16, lm.dn_is_f16);
    aux.commit();

    bool bypass_changed = false;
    try {
      bypass_changed = hx->arena->load_split_misses(split_plan, hx->tmp_eids.data(), hx->tmp_addrs.data());
    } catch (...) {
      aux.wait_and_check_committed();
      throw;
    }
    if (bypass_changed) aux.wait_and_check_committed();
    hx->write_eptrs_to(
        t_idx, p2_eptrs, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data(),
        (n_p1 > 0u) ? is_hit : nullptr, 0u);

    stream.wait_for(aux);
    stream.begin();
    rt.attach_transient_residency(
        stream, nullptr, caches, step_ple_buf, logits_out_buf, oracle_out_buf, hidden_out_buf,
        plan.hyprex_handle);
    stream.barrier_queue_dispatch();
    encode_q4_hyprex_routed_meta(stream, sc, p2_eptrs_ref, p2_meta_ref, n_p2, gu_pso, dn_pso, gu_ny, dn_ny, mp, lm.gu_is_f16, lm.dn_is_f16);
    encode_combine(stream);
    return;
  }

  // Metal 3 fallback with Split-Pass HIT-first + Shared async overlap.
  stream.begin();
  q4_hyprex_mark_m3_slabs(stream, *hx);
  encode_q4_hyprex_shared(stream, arena, ly, sc, L, H, sh_ni, f16, need_pre);
  encode_q4_hyprex_routed_meta(stream, sc, p1_eptrs_ref, p1_meta_ref, n_p1, gu_pso, dn_pso, gu_ny, dn_ny, mp, lm.gu_is_f16, lm.dn_is_f16);
  stream.commit();
  try {
    (void)hx->arena->load_split_misses(split_plan, hx->tmp_eids.data(), hx->tmp_addrs.data());
  } catch (...) {
    stream.wait_and_check_committed();
    throw;
  }
  stream.wait_and_check_committed();
  hx->write_eptrs_to(
      t_idx, p2_eptrs, hx->tmp_eids.data(), n_uniq, hx->tmp_addrs.data(),
      (n_p1 > 0u) ? is_hit : nullptr, 0u);
  stream.begin();
  q4_hyprex_mark_m3_slabs(stream, *hx);
  encode_q4_hyprex_routed_meta(stream, sc, p2_eptrs_ref, p2_meta_ref, n_p2, gu_pso, dn_pso, gu_ny, dn_ny, mp, lm.gu_is_f16, lm.dn_is_f16);
  encode_combine(stream);
}

}  // namespace oxil::metal
