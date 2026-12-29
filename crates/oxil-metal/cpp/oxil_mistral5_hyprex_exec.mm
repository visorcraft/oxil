#import "oxil_mistral5_hyprex.hpp"
#import "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_m5.rs.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace oxil::metal {

namespace {

inline BufRef mk_hx_buf(id<MTLBuffer> b, std::size_t off = 0u) noexcept {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline BufRef mk_hx_ref(const M5BufRef& r) noexcept {
  return mk_hx_buf(r.buf, r.off);
}

struct M5HxRouterParamsHost {
  std::uint32_t T, num_experts, top_k, bias_on_score;
  float routed_scale, pad0;
};

struct M5HxWideFusedParamsHost {
  std::uint32_t T, D, num_streams, has_extra, has_read2, pad0;
  float max_forget, eps;
};

struct M5HxMoeParamsHost {
  std::uint32_t T, top_k, latent_dim, inter_dim;
  float clamp_scale, inv_clamp;
  std::uint32_t num_experts, pad1;
};

// Disjoint 256-byte aligned sub-regions inside `eng.hyprex_split_buf` (128 KiB total).
// Pass 1 (`aux`) ONLY reads `kP1*`; Pass 2 (`s`) ONLY reads `kP2*` -> ZERO cache-line contention!
constexpr std::size_t kM5SplitP1EptrsOff = 0u;       // 48 KiB (512 * 80 B = 40960 B)
constexpr std::size_t kM5SplitP2EptrsOff = 49152u;   // 48 KiB
constexpr std::size_t kM5SplitP1EidsOff  = 98304u;   // 2 KiB (512 u32)
constexpr std::size_t kM5SplitP1OffsOff  = 100352u;  // 2.5 KiB (516 u32)
constexpr std::size_t kM5SplitP1SlotsOff = 102912u;  // 1 KiB (256 u32)
constexpr std::size_t kM5SplitP2EidsOff  = 106496u;  // 2 KiB (512 u32)
constexpr std::size_t kM5SplitP2OffsOff  = 108544u;  // 2.5 KiB (516 u32)
constexpr std::size_t kM5SplitP2SlotsOff = 111104u;  // 1 KiB (256 u32), ends at 112128 <= 131072

void fill_hyprex_expert_ptrs_at(
    const Mistral5EngineImpl& eng,
    const M5GpuBlock& b,
    id<MTLBuffer> dst_buf,
    std::size_t dst_off,
    std::uint32_t tli,
    const std::uint32_t* uniq,
    std::size_t u_cnt,
    const std::uint64_t* gpu_addrs,
    const std::uint8_t* filter_mask,
    std::uint8_t filter_want) {
  auto* base_ptr = static_cast<std::uint8_t*>(dst_buf.contents) + dst_off;
  if (b.expert_format == 0u) {
    struct GpuMxfp4 { std::uint64_t w1, s1, w2, s2; };
    auto* eptrs = reinterpret_cast<GpuMxfp4*>(base_ptr);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      if (filter_mask && filter_mask[ui] != filter_want) continue;
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuMxfp4{
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off,
          base + sp.subs[2].dst_off, base + sp.subs[3].dst_off,
      };
    }
  } else if (b.expert_format == kM5ExpertGgml) {
    struct GpuGgmlExpert { std::uint64_t w1, w2; std::uint32_t t1, t2; };
    auto* eptrs = reinterpret_cast<GpuGgmlExpert*>(base_ptr);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      if (filter_mask && filter_mask[ui] != filter_want) continue;
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuGgmlExpert{
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off, sp.meta0, sp.meta1,
      };
    }
  } else if (b.expert_format == 1u) {
    struct GpuQ3 { std::uint64_t w1q, w1s, w1b, w2q, w2s, w2b; };
    auto* eptrs = reinterpret_cast<GpuQ3*>(base_ptr);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      if (filter_mask && filter_mask[ui] != filter_want) continue;
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuQ3{
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off, base + sp.subs[2].dst_off,
          base + sp.subs[3].dst_off, base + sp.subs[4].dst_off, base + sp.subs[5].dst_off,
      };
    }
  } else if (b.expert_format == 2u) {
    struct GpuFitq {
      std::uint64_t w1w, w1r, w1i, w1o, w2w, w2r, w2i, w2o;
      std::uint32_t w1_code, w1_rot_in, w2_code, w2_rot_in;
    };
    auto* eptrs = reinterpret_cast<GpuFitq*>(base_ptr);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      if (filter_mask && filter_mask[ui] != filter_want) continue;
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuFitq{
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off,
          base + sp.subs[2].dst_off, base + sp.subs[3].dst_off,
          base + sp.subs[4].dst_off, base + sp.subs[5].dst_off,
          base + sp.subs[6].dst_off, base + sp.subs[7].dst_off,
          sp.meta0 & 0xFFFFu, sp.meta0 >> 16u, sp.meta1 & 0xFFFFu, sp.meta1 >> 16u,
      };
    }
  } else if (b.expert_format == kM5ExpertAffine) {
    struct GpuAffine { std::uint64_t w1, s1, b1, w2, s2, b2; std::uint32_t m1, m2; };
    auto* eptrs = reinterpret_cast<GpuAffine*>(base_ptr);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      if (filter_mask && filter_mask[ui] != filter_want) continue;
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuAffine{
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off, base + sp.subs[2].dst_off,
          base + sp.subs[3].dst_off, base + sp.subs[4].dst_off, base + sp.subs[5].dst_off,
          sp.meta0, sp.meta1,
      };
    }
  }
}

void fill_hyprex_expert_ptrs(
    const Mistral5EngineImpl& eng,
    const M5GpuBlock& b,
    std::uint32_t tli,
    const std::uint32_t* uniq,
    std::size_t u_cnt,
    const std::uint64_t* gpu_addrs) {
  fill_hyprex_expert_ptrs_at(
      eng, b, b.expert_ptrs_buf, 0u, tli, uniq, u_cnt, gpu_addrs, nullptr, 0u);
}

std::size_t dedup_topk_ids(
    const std::uint32_t* topk_ids,
    std::size_t total_slots,
    std::uint32_t num_experts,
    std::uint32_t* uniq_out,
    std::uint32_t* multi_out = nullptr,
    std::size_t* multi_cnt_out = nullptr) noexcept {
  std::uint16_t cnt[512] = {};
  std::size_t u_cnt = 0u;
  std::size_t m_cnt = 0u;
  for (std::size_t i = 0u; i < total_slots; ++i) {
    const std::uint32_t eid = topk_ids[i];
    if (eid < num_experts) {
      const std::uint16_t prev = cnt[eid]++;
      if (prev == 0u) {
        uniq_out[u_cnt++] = eid;
      } else if (prev == 1u && multi_out) {
        multi_out[m_cnt++] = eid;
      }
    }
  }
  if (multi_cnt_out) *multi_cnt_out = m_cnt;
  return u_cnt;
}

// Builds CPU-side compact active-expert dedup buckets (`eids`, `offs`, `slots`) for a subset
// (`want_hit = 1` for HITs, `want_hit = 0` for MISSes) in ~1 us, chunking `c > 4` into `<= 4`.
std::uint32_t build_split_dedup_buckets(
    const std::uint32_t* topk_ids,
    std::size_t total_slots,
    std::uint32_t num_experts,
    const std::uint32_t* uniq,
    std::size_t u_cnt,
    const std::uint8_t* is_hit,
    std::uint8_t want_hit,
    std::uint32_t* dst_eids,
    std::uint32_t* dst_offs,
    std::uint32_t* dst_slots) noexcept {
  std::uint8_t sel[512] = {};
  std::uint16_t cnt[512] = {};
  for (std::size_t i = 0u; i < u_cnt; ++i) {
    if (is_hit[i] == want_hit) sel[uniq[i]] = 1u;
  }
  for (std::size_t i = 0u; i < total_slots; ++i) {
    const std::uint32_t e = topk_ids[i];
    if (e < num_experts && sel[e]) ++cnt[e];
  }
  std::uint32_t cur[512] = {};
  std::uint32_t n_act = 0u;
  std::uint32_t run = 0u;
  constexpr std::uint32_t kMaxC = 4u;
  for (std::uint32_t e = 0u; e < num_experts; ++e) {
    const std::uint32_t c = cnt[e];
    if (c == 0u) continue;
    cur[e] = run;
    for (std::uint32_t off = 0u; off < c; off += kMaxC) {
      dst_eids[n_act] = e;
      dst_offs[n_act] = run + off;
      ++n_act;
    }
    run += c;
  }
  dst_offs[n_act] = run;
  for (std::size_t i = 0u; i < total_slots; ++i) {
    const std::uint32_t e = topk_ids[i];
    if (e < num_experts && sel[e]) {
      dst_slots[cur[e]++] = static_cast<std::uint32_t>(i);
    }
  }
  return n_act;
}

void encode_m5_split_dedup_pass(
    OxilCommandStream& s,
    const M5MoePsos& mps,
    const Mistral5EngineImpl& eng,
    id<MTLBuffer> sc,
    const M5ScratchLayout& L,
    id<MTLBuffer> split_buf,
    std::size_t eptrs_off,
    std::size_t eids_off,
    std::size_t offs_off,
    std::size_t slots_off,
    std::uint32_t n_act,
    std::uint32_t T) {
  if (n_act == 0u) return;
  const M5HxMoeParamsHost mp{
      T, eng.moe_top_k, eng.moe_latent_dim, eng.moe_inter_dim,
      eng.relu2_clamp, 1.0f / eng.relu2_clamp, eng.moe_num_experts, 0u};
  s.set_pipeline(mps.w1_dedup);
  s.set_buffer(mk_hx_buf(sc, L.mws_lat), 0u);
  s.set_buffer(mk_hx_buf(split_buf, eids_off), 1u);
  s.set_buffer(mk_hx_buf(split_buf, offs_off), 2u);
  s.set_buffer(mk_hx_buf(split_buf, slots_off), 3u);
  s.set_buffer(mk_hx_buf(split_buf, eptrs_off), 4u);
  s.set_buffer(mk_hx_buf(sc, L.ws2), 5u);
  s.set_bytes(&mp, sizeof(mp), 6u);
  s.dispatch(MTLSizeMake((eng.moe_inter_dim + 31u) / 32u, n_act, 1u), MTLSizeMake(128u, 1u, 1u));
  s.barrier();

  s.set_pipeline(mps.w2_dedup);
  s.set_buffer(mk_hx_buf(sc, L.ws2), 0u);
  s.set_buffer(mk_hx_buf(sc, L.mws_w), 1u);
  s.set_buffer(mk_hx_buf(split_buf, eids_off), 2u);
  s.set_buffer(mk_hx_buf(split_buf, offs_off), 3u);
  s.set_buffer(mk_hx_buf(split_buf, slots_off), 4u);
  s.set_buffer(mk_hx_buf(split_buf, eptrs_off), 5u);
  s.set_buffer(mk_hx_buf(sc, L.ws1), 6u);
  s.set_bytes(&mp, sizeof(mp), 7u);
  s.dispatch(MTLSizeMake((eng.moe_latent_dim + 7u) / 8u, n_act, 1u), MTLSizeMake(128u, 1u, 1u));
  s.barrier();
}

void encode_m5_split_finalize(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& eng,
    const M5GpuBlock& b,
    id<MTLBuffer> sc,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  struct { std::uint32_t T, top_k, latent_dim; float eps; } rnp{
      T, eng.moe_top_k, eng.moe_latent_dim, eng.norm_eps};
  s.set_pipeline(psos.moe_w2_reduce_rmsnorm);
  s.set_buffer(mk_hx_buf(sc, L.ws1), 0u);
  s.set_buffer(mk_hx_ref(b.moe_latent_norm), 1u);
  s.set_buffer(mk_hx_buf(sc, L.ws7), 2u);
  s.set_bytes(&rnp, sizeof(rnp), 3u);
  s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  s.barrier();

  m5_encode_linear(s, psos, sc, L.ws7, b.moe_up, sc, L.upd1, T, false, false, eng.relu2_clamp);
  s.barrier();
}

}  // namespace

void m5_hyprex_run_moe_block(
    Mistral5EngineImpl& eng,
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const M5GpuBlock& b,
    std::size_t stage_idx,
    const std::uint32_t* slot_ids,
    std::size_t n_slots,
    const M5ScratchLayout& L,
    std::uint32_t T,
    bool is_prefill,
    bool any_probe) {
  id<MTLBuffer> sc = eng.scratch_buf;
  m5_encode_moe_router_and_shared(
      s, psos, eng,
      b.moe_gate, b.moe_router_bias_f32, b.moe_down, b.shared_w1, b.shared_w2,
      sc, L.norm1, sc, L.norm2, sc, L.upd2, L, T);
  s.commit_and_wait();
  if (any_probe) m5_cal_record_pre_moe(b.block_idx, b.shared_w1.out_dim, eng, L, T);

  const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(
      static_cast<const std::uint8_t*>(sc.contents) + L.ws9);
  std::uint32_t uniq[512];
  const std::size_t u_cnt =
      dedup_topk_ids(topk_ids, std::size_t(T) * eng.moe_top_k, eng.moe_num_experts, uniq);

  std::uint64_t gpu_addrs[512];
  const std::uint32_t tli = static_cast<std::uint32_t>(b.hyprex_layer_idx);
  const bool bypass_changed = eng.hyprex->resolve_layer(tli, uniq, u_cnt, is_prefill, gpu_addrs);
  if (bypass_changed) {
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);

  s.begin();
  eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
  m5_encode_moe_routed_tail(
      s, psos, eng,
      b.moe_up, b.moe_latent_norm,
      b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
      b.fitq_shared_w1_isign,
      sc, L.upd1, L, T);
  if (any_probe) {
    s.commit_and_wait();
    m5_cal_record_post_moe(b.block_idx, b.expert_format, eng, L, T);
    s.begin();
    eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
  }
}

bool m5_hyprex_async_mode_a_enabled() noexcept {
  const char* v = std::getenv("OXIL_HYPREX_SYNC");
  return !(v && v[0] != '\0' && v[0] != '0');
}

void m5_hyprex_run_block_async_mode_a(
    Mistral5EngineImpl& eng,
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const M5GpuBlock& b,
    std::size_t stage_idx,
    const std::uint32_t* slot_ids,
    std::size_t n_slots,
    const M5ScratchLayout& L,
    std::uint32_t T,
    const std::function<void(OxilCommandStream&)>& encode_mixer) {
  id<MTLBuffer> sc = eng.scratch_buf;

  // 1. Append early shortcut router (`L.norm2 -> L.mws_{gate,lat,ids,w}`) onto the already-open
  //    command buffer `s`, then sync to read `topk_ids` before GDP/DSA starts.
  m5_encode_linear(s, psos, sc, L.norm2, b.moe_gate, sc, L.mws_gate, T, false, true, eng.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm2, b.moe_down, sc, L.mws_lat, T, false, false, eng.relu2_clamp);
  s.barrier();
  {
    const M5HxRouterParamsHost rp{
        T, eng.moe_num_experts, eng.moe_top_k, eng.moe_bias_on_score ? 1u : 0u,
        eng.moe_routed_scale, 0u};
    s.set_pipeline(psos.moe_router);
    s.set_buffer(mk_hx_buf(sc, L.mws_gate), 0u);
    s.set_buffer(mk_hx_ref(b.moe_router_bias_f32), 1u);
    s.set_buffer(mk_hx_buf(sc, L.mws_ids), 2u);
    s.set_buffer(mk_hx_buf(sc, L.mws_w), 3u);
    s.set_bytes(&rp, sizeof(rp), 4u);
    s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.commit_and_wait();

  const std::size_t total_slots = std::size_t(T) * eng.moe_top_k;
  const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(
      static_cast<const std::uint8_t*>(sc.contents) + L.mws_ids);
  std::uint32_t uniq[512];
  std::uint32_t multi_eids[512];
  std::size_t multi_cnt = 0u;
  const std::size_t u_cnt = dedup_topk_ids(
      topk_ids, total_slots, eng.moe_num_experts, uniq,
      (T >= 2u) ? multi_eids : nullptr, &multi_cnt);

  const std::uint32_t tli = static_cast<std::uint32_t>(b.hyprex_layer_idx);
  if (multi_cnt > 0u) {
    // PACER / H-OPT: protect recurring multi-token experts in MTP/batch steps from eviction.
    eng.hyprex->hint_future_experts(tli, multi_eids, multi_cnt, 8u);
  }

  M5ScratchLayout L_tail = L;
  L_tail.ws0 = L.mws_lat;
  L_tail.ws9 = L.mws_ids;
  L_tail.ws10 = L.mws_w;

  auto encode_mixer_and_shared = [&](OxilCommandStream& st) {
    encode_mixer(st);
    const M5HxWideFusedParamsHost wfp{
        T, eng.dim, eng.num_residuals, 0u, 0u, 0u, eng.wide_max_forget, eng.norm_eps};
    st.set_pipeline(psos.wide_write_read_norm);
    st.set_buffer(mk_hx_buf(sc, L.streams), 0u);
    st.set_buffer(mk_hx_buf(sc, L.upd1), 1u);
    st.set_buffer(mk_hx_buf(sc, L.upd1), 2u);
    st.set_buffer(mk_hx_ref(b.attn_write_logit), 3u);
    st.set_buffer(mk_hx_ref(b.attn_ret_logit), 4u);
    st.set_buffer(mk_hx_ref(b.ffn_read_logit), 5u);
    st.set_buffer(mk_hx_ref(b.ffn_norm), 6u);
    st.set_buffer(mk_hx_buf(sc, L.norm1), 7u);
    st.set_buffer(mk_hx_ref(b.ffn_read_logit), 8u);
    st.set_buffer(mk_hx_ref(b.ffn_norm), 9u);
    st.set_buffer(mk_hx_buf(sc, L.upd2), 10u);
    st.set_bytes(&wfp, sizeof(wfp), 11u);
    st.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    st.barrier();

    m5_encode_linear(st, psos, sc, L.norm1, b.shared_w1, sc, L.ws1, T, true, false, eng.relu2_clamp);
    st.barrier();
    m5_encode_linear(st, psos, sc, L.ws1, b.shared_w2, sc, L.upd2, T, false, false, eng.relu2_clamp);
    st.barrier();
  };

  std::uint64_t gpu_addrs[512];

  // 2a. 100% cache hit fast path: single fused CB for Mixer + Shared + Routed Tail!
  if (eng.hyprex->maybe_shrink_bypass_on_decode()) {
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  if (eng.hyprex->try_resolve_hits_only(tli, uniq, u_cnt, gpu_addrs)) {
    fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);
    s.begin();
    eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
    encode_mixer_and_shared(s);
    m5_encode_moe_routed_tail(
        s, psos, eng,
        b.moe_up, b.moe_latent_norm,
        b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
        b.fitq_shared_w1_isign,
        sc, L.upd1, L_tail, T);
    return;
  }

  // 2b. HYPREX v2 Split-Pass HIT-First Async Overlap:
  //     When both HITs and MISSes exist (`n_hits > 0 && n_misses > 0`), pin HITs immediately and
  //     submit `Mixer + Shared + HIT routed experts` asynchronously on `aux` WHILE the CPU runs
  //     `F_NOCACHE QD=8 pread` for ONLY the MISS experts (`SSD || (Mixer + Shared + HITs)`), then
  //     run ONLY the MISS experts + deterministic `moe_w2_reduce_rmsnorm` + `up` on `s` (`0-ULP`).
  const bool can_split =
      hyprex_split_pass_enabled() && b.expert_format != 2u && T <= 15u &&
      total_slots <= 256u && eng.hyprex_split_buf != nil;
  const bool use_2stream =
      s.using_metal4() && eng.hyprex_aux_stream && eng.hyprex_aux_stream->using_metal4();

  if (can_split) {
    std::uint8_t is_hit[512] = {};
    HyprexSplitExecPlan split_plan;
    eng.hyprex->plan_split_layer(tli, uniq, u_cnt, gpu_addrs, is_hit, split_plan);
    if (split_plan.bypass_shrank) {
#if OXIL_HAS_METAL32_SDK
      eng.engine_res_dirty = true;
#endif
    }
    if (split_plan.n_hits > 0u && split_plan.n_misses > 0u) {
      auto* sb = static_cast<std::uint8_t*>(eng.hyprex_split_buf.contents);
      const std::uint32_t n_hit_act = build_split_dedup_buckets(
          topk_ids, total_slots, eng.moe_num_experts, uniq, u_cnt, is_hit, 1u,
          reinterpret_cast<std::uint32_t*>(sb + kM5SplitP1EidsOff),
          reinterpret_cast<std::uint32_t*>(sb + kM5SplitP1OffsOff),
          reinterpret_cast<std::uint32_t*>(sb + kM5SplitP1SlotsOff));
      const std::uint32_t n_miss_act = build_split_dedup_buckets(
          topk_ids, total_slots, eng.moe_num_experts, uniq, u_cnt, is_hit, 0u,
          reinterpret_cast<std::uint32_t*>(sb + kM5SplitP2EidsOff),
          reinterpret_cast<std::uint32_t*>(sb + kM5SplitP2OffsOff),
          reinterpret_cast<std::uint32_t*>(sb + kM5SplitP2SlotsOff));
      fill_hyprex_expert_ptrs_at(
          eng, b, eng.hyprex_split_buf, kM5SplitP1EptrsOff, tli, uniq, u_cnt, gpu_addrs, is_hit, 1u);
      const M5MoePsos mps = m5_moe_psos(psos, b.expert_format, b.fitq_w1_code, b.fitq_w2_code);

      if (use_2stream) {
        OxilCommandStream& aux = *eng.hyprex_aux_stream;
        aux.wait_and_check_committed();
        aux.begin();
        eng.sync_residency_and_attach_stage_slots(aux, stage_idx, slot_ids, n_slots);
        encode_mixer_and_shared(aux);
        encode_m5_split_dedup_pass(
            aux, mps, eng, sc, L, eng.hyprex_split_buf,
            kM5SplitP1EptrsOff, kM5SplitP1EidsOff, kM5SplitP1OffsOff, kM5SplitP1SlotsOff,
            n_hit_act, T);
        aux.commit();

        bool bypass_changed = false;
        try {
          bypass_changed = eng.hyprex->load_split_misses(split_plan, uniq, gpu_addrs);
        } catch (...) {
          aux.wait_and_check_committed();
          throw;
        }
        if (bypass_changed) {
          aux.wait_and_check_committed();
#if OXIL_HAS_METAL32_SDK
          eng.engine_res_dirty = true;
#endif
        }
        fill_hyprex_expert_ptrs_at(
            eng, b, eng.hyprex_split_buf, kM5SplitP2EptrsOff, tli, uniq, u_cnt, gpu_addrs, is_hit, 0u);

        s.wait_for(aux);
        s.begin();
        eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
        s.barrier_queue_dispatch();
        encode_m5_split_dedup_pass(
            s, mps, eng, sc, L, eng.hyprex_split_buf,
            kM5SplitP2EptrsOff, kM5SplitP2EidsOff, kM5SplitP2OffsOff, kM5SplitP2SlotsOff,
            n_miss_act, T);
        encode_m5_split_finalize(s, psos, eng, b, sc, L, T);
        return;
      }

      // Metal 3 fallback with Split-Pass HIT-first overlap.
      s.begin();
      eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
      encode_mixer_and_shared(s);
      encode_m5_split_dedup_pass(
          s, mps, eng, sc, L, eng.hyprex_split_buf,
          kM5SplitP1EptrsOff, kM5SplitP1EidsOff, kM5SplitP1OffsOff, kM5SplitP1SlotsOff,
          n_hit_act, T);
      s.commit();
      bool bypass_changed = false;
      try {
        bypass_changed = eng.hyprex->load_split_misses(split_plan, uniq, gpu_addrs);
      } catch (...) {
        s.wait_and_check_committed();
        throw;
      }
      s.wait_and_check_committed();
      if (bypass_changed) {
#if OXIL_HAS_METAL32_SDK
        eng.engine_res_dirty = true;
#endif
      }
      fill_hyprex_expert_ptrs_at(
          eng, b, eng.hyprex_split_buf, kM5SplitP2EptrsOff, tli, uniq, u_cnt, gpu_addrs, is_hit, 0u);
      s.begin();
      eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
      encode_m5_split_dedup_pass(
          s, mps, eng, sc, L, eng.hyprex_split_buf,
          kM5SplitP2EptrsOff, kM5SplitP2EidsOff, kM5SplitP2OffsOff, kM5SplitP2SlotsOff,
          n_miss_act, T);
      encode_m5_split_finalize(s, psos, eng, b, sc, L, T);
      return;
    }

    // All-MISS case (0 HITs) after `plan_split_layer`: overlap `Mixer + Shared` with miss fetch.
    if (use_2stream) {
      OxilCommandStream& aux = *eng.hyprex_aux_stream;
      aux.wait_and_check_committed();
      aux.begin();
      eng.sync_residency_and_attach_stage_slots(aux, stage_idx, slot_ids, n_slots);
      encode_mixer_and_shared(aux);
      aux.commit();
      bool bypass_changed = false;
      try {
        bypass_changed = eng.hyprex->load_split_misses(split_plan, uniq, gpu_addrs);
      } catch (...) {
        aux.wait_and_check_committed();
        throw;
      }
      if (bypass_changed) {
        aux.wait_and_check_committed();
#if OXIL_HAS_METAL32_SDK
        eng.engine_res_dirty = true;
#endif
      }
      fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);
      s.wait_for(aux);
      s.begin();
      eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
      s.barrier_queue_dispatch();
      m5_encode_moe_routed_tail(
          s, psos, eng, b.moe_up, b.moe_latent_norm, b.expert_ptrs_buf, b.expert_format,
          b.fitq_w1_code, b.fitq_w2_code, b.fitq_shared_w1_isign, sc, L.upd1, L_tail, T);
      return;
    }
    s.begin();
    eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
    encode_mixer_and_shared(s);
    s.commit();
    bool bypass_changed = false;
    try {
      bypass_changed = eng.hyprex->load_split_misses(split_plan, uniq, gpu_addrs);
    } catch (...) {
      s.wait_and_check_committed();
      throw;
    }
    s.wait_and_check_committed();
    if (bypass_changed) {
#if OXIL_HAS_METAL32_SDK
      eng.engine_res_dirty = true;
#endif
    }
    fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);
    s.begin();
    eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
    m5_encode_moe_routed_tail(
        s, psos, eng, b.moe_up, b.moe_latent_norm, b.expert_ptrs_buf, b.expert_format,
        b.fitq_w1_code, b.fitq_w2_code, b.fitq_shared_w1_isign, sc, L.upd1, L_tail, T);
    return;
  }

  // 2c. Legacy Mode A Overlap (`OXIL_HYPREX_SPLIT_PASS=0`, FITQ, or `T >= 16`).
  if (use_2stream) {
    OxilCommandStream& aux = *eng.hyprex_aux_stream;
    aux.wait_and_check_committed();
    aux.begin();
    eng.sync_residency_and_attach_stage_slots(aux, stage_idx, slot_ids, n_slots);
    encode_mixer_and_shared(aux);
    aux.commit();

    bool bypass_changed = false;
    try {
      bypass_changed = eng.hyprex->resolve_layer(tli, uniq, u_cnt, false, gpu_addrs);
    } catch (...) {
      aux.wait_and_check_committed();
      throw;
    }
    if (bypass_changed) {
      aux.wait_and_check_committed();
#if OXIL_HAS_METAL32_SDK
      eng.engine_res_dirty = true;
#endif
    }
    fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);

    s.wait_for(aux);
    s.begin();
    eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
    s.barrier_queue_dispatch();
    m5_encode_moe_routed_tail(
        s, psos, eng,
        b.moe_up, b.moe_latent_norm,
        b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
        b.fitq_shared_w1_isign,
        sc, L.upd1, L_tail, T);
    return;
  }

  s.begin();
  eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
  encode_mixer_and_shared(s);
  s.commit();
  bool bypass_changed = false;
  try {
    bypass_changed = eng.hyprex->resolve_layer(tli, uniq, u_cnt, false, gpu_addrs);
  } catch (...) {
    s.wait_and_check_committed();
    throw;
  }
  s.wait_and_check_committed();
  if (bypass_changed) {
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);
  s.begin();
  eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
  m5_encode_moe_routed_tail(
      s, psos, eng,
      b.moe_up, b.moe_latent_norm,
      b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
      b.fitq_shared_w1_isign,
      sc, L.upd1, L_tail, T);
}

}  // namespace oxil::metal
