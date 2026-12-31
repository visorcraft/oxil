#import "oxil_hyprex.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace oxil::metal {

namespace {

constexpr float kDlfuDecay16 = 0.92292976f;  // 0.995^16 applied every 16 decode steps

}  // namespace

void HyprexArena::maybe_decay_decode_scores() noexcept {
  ++decode_ticks_;
  if ((decode_ticks_ & 15u) == 0u) {
    for (float& sc : scores_) sc *= kDlfuDecay16;
  }
}

void HyprexArena::hint_future_experts(
    std::uint32_t tiered_layer_idx,
    const std::uint32_t* eids,
    std::size_t n_eids,
    std::uint64_t horizon_steps) noexcept {
  if (legacy_evict_ || tiered_layer_idx >= n_tiered_layers_ || !eids || n_eids == 0u) return;
  const std::size_t layer_base = std::size_t(tiered_layer_idx) * std::size_t(experts_per_layer_);
  const std::uint64_t until = step_id_ + std::max<std::uint64_t>(1u, horizon_steps);
  for (std::size_t i = 0u; i < n_eids; ++i) {
    const std::uint32_t eid = eids[i];
    if (eid >= experts_per_layer_) continue;
    std::uint64_t& h = hint_until_step_[layer_base + eid];
    if (until > h) h = until;
  }
}

void HyprexArena::record_hit_and_promote(
    std::size_t gidx, std::uint32_t slot, std::uint64_t pin_id) noexcept {
  ++slot_hits_[slot];
  if (legacy_evict_ || hot_quota_ == 0u || slot_zone_[slot] != 0u) return;
  // Promote from STAGE -> HOT on 2nd resident hit (or strong DLFU history >= 1.8).
  if (slot_hits_[slot] < 2u && scores_[gidx] < 1.8f) return;

  if (hot_count_ < hot_quota_) {
    slot_zone_[slot] = 1u;
    ++hot_count_;
    return;
  }

  // HOT is at quota: demote the coldest unpinned, non-hint-protected HOT slot if strictly colder.
  std::int32_t cold_slot = -1;
  float cold_score = std::numeric_limits<float>::infinity();
  std::uint64_t cold_tick = std::numeric_limits<std::uint64_t>::max();
  for (std::uint32_t s = 0u; s < free_cursor_; ++s) {
    if (slot_zone_[s] != 1u || pinned_step_[s] == pin_id) continue;
    const std::int32_t old_g = slot_to_expert_[s];
    if (old_g < 0) continue;
    const std::size_t og = static_cast<std::size_t>(old_g);
    if (hint_until_step_[og] >= pin_id) continue;
    const float sc = scores_[og];
    const std::uint64_t tk = last_tick_[og];
    if (sc < cold_score || (sc == cold_score && tk < cold_tick)) {
      cold_score = sc;
      cold_tick = tk;
      cold_slot = static_cast<std::int32_t>(s);
    }
  }
  if (cold_slot >= 0 && scores_[gidx] > cold_score) {
    slot_zone_[static_cast<std::size_t>(cold_slot)] = 0u;
    slot_zone_[slot] = 1u;
  }
}

void HyprexArena::select_eviction_victims(
    std::size_t need, std::uint64_t pin_id, std::vector<std::uint32_t>& out_slots) const {
  out_slots.clear();
  if (need == 0u || free_cursor_ == 0u) return;

  struct Victim {
    std::uint8_t tier;     // 0: STAGE unhinted, 1: HOT unhinted, 2: hinted (PACER/H-OPT)
    float score;
    std::uint64_t tick;
    std::uint32_t slot;
  };
  std::vector<Victim> cands;
  cands.reserve(free_cursor_);
  for (std::uint32_t s = 0u; s < free_cursor_; ++s) {
    if (pinned_step_[s] == pin_id) continue;
    const std::int32_t old_g = slot_to_expert_[s];
    if (old_g < 0) {
      cands.push_back(Victim{0u, -1.0f, 0u, s});
      continue;
    }
    const std::size_t og = static_cast<std::size_t>(old_g);
    const float sc = scores_[og];
    const std::uint64_t tk = last_tick_[og];
    std::uint8_t tier = 0u;
    if (!legacy_evict_) {
      if (hint_until_step_[og] >= pin_id) {
        // PACER / H-OPT: keep hinted experts protected unless every non-hinted slot is exhausted.
        tier = 2u;
      } else if (slot_zone_[s] != 0u) {
        // Mira 2-zone: evict STAGE (~20%) before touching HOT (~80%) working set.
        tier = 1u;
      }
    }
    cands.push_back(Victim{tier, sc, tk, s});
  }

  const std::size_t take = std::min<std::size_t>(need, cands.size());
  if (take == 0u) return;

  auto cmp = [](const Victim& a, const Victim& b) {
    if (a.tier != b.tier) return a.tier < b.tier;
    if (a.score != b.score) return a.score < b.score;
    return a.tick < b.tick;
  };
  if (take < cands.size()) {
    std::nth_element(
        cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(take), cands.end(), cmp);
  }
  out_slots.reserve(take);
  for (std::size_t k = 0u; k < take; ++k) {
    out_slots.push_back(cands[k].slot);
  }
}

bool HyprexArena::try_resolve_hits_only(
    std::uint32_t tiered_layer_idx,
    const std::uint32_t* uniq_eids,
    std::size_t n_uniq,
    std::uint64_t* out_gpu_addrs) noexcept {
  if (tiered_layer_idx >= n_tiered_layers_) return false;
  if (n_uniq == 0u) return true;
  const std::size_t layer_base = std::size_t(tiered_layer_idx) * std::size_t(experts_per_layer_);
  for (std::size_t i = 0u; i < n_uniq; ++i) {
    const std::uint32_t eid = uniq_eids[i];
    if (eid >= experts_per_layer_ || expert_to_slot_[layer_base + eid] < 0) {
      return false;
    }
  }
  ++step_id_;
  maybe_decay_decode_scores();
  for (std::size_t i = 0u; i < n_uniq; ++i) {
    const std::size_t gidx = layer_base + uniq_eids[i];
    scores_[gidx] += 1.0f;
    last_tick_[gidx] = step_id_;
    const std::uint32_t slot = static_cast<std::uint32_t>(expert_to_slot_[gidx]);
    pinned_step_[slot] = step_id_;
    record_hit_and_promote(gidx, slot, step_id_);
    const std::uint32_t si = slot / slots_per_slab_;
    const std::uint32_t li = slot % slots_per_slab_;
    out_gpu_addrs[i] = slabs_[si].gpu_addr + std::uint64_t(li) * slot_stride_;
  }
  hits_.fetch_add(n_uniq, std::memory_order_relaxed);
  return true;
}

void HyprexArena::plan_split_layer(
    std::uint32_t tiered_layer_idx,
    const std::uint32_t* uniq_eids,
    std::size_t n_uniq,
    std::uint64_t* out_gpu_addrs,
    std::uint8_t* out_is_hit,
    HyprexSplitExecPlan& plan_out,
    bool is_prefill) {
  if (tiered_layer_idx >= n_tiered_layers_) {
    throw std::runtime_error("oxil-hyprex: tiered_layer_idx out of range");
  }
  plan_out.tiered_layer_idx = tiered_layer_idx;
  plan_out.n_hits = 0u;
  plan_out.n_misses = 0u;
  plan_out.is_prefill = is_prefill;
  plan_out.bypass_shrank = false;
  plan_out.miss_positions.clear();
  if (n_uniq == 0u) return;

  plan_out.bypass_shrank = !is_prefill && maybe_shrink_bypass_on_decode();
  ++step_id_;
  if (!is_prefill) {
    maybe_decay_decode_scores();
  }
  plan_out.pinned_step_id = step_id_;

  const std::size_t layer_base = std::size_t(tiered_layer_idx) * std::size_t(experts_per_layer_);
  plan_out.miss_positions.reserve(n_uniq);
  for (std::size_t i = 0u; i < n_uniq; ++i) {
    const std::uint32_t eid = uniq_eids[i];
    if (eid >= experts_per_layer_) {
      throw std::runtime_error("oxil-hyprex: expert id out of range");
    }
    const std::size_t gidx = layer_base + eid;
    if (!is_prefill) {
      scores_[gidx] += 1.0f;
      last_tick_[gidx] = step_id_;
    }
    const std::int32_t slot = expert_to_slot_[gidx];
    if (slot >= 0) {
      const std::uint32_t s_u = static_cast<std::uint32_t>(slot);
      pinned_step_[s_u] = step_id_;
      if (!is_prefill) {
        record_hit_and_promote(gidx, s_u, step_id_);
      }
      const std::uint32_t si = s_u / slots_per_slab_;
      const std::uint32_t li = s_u % slots_per_slab_;
      out_gpu_addrs[i] = slabs_[si].gpu_addr + std::uint64_t(li) * slot_stride_;
      out_is_hit[i] = 1u;
      ++plan_out.n_hits;
    } else {
      out_gpu_addrs[i] = 0ULL;
      out_is_hit[i] = 0u;
      plan_out.miss_positions.push_back(static_cast<std::uint32_t>(i));
    }
  }
  plan_out.n_misses = static_cast<std::uint32_t>(plan_out.miss_positions.size());
  if (plan_out.n_hits > 0u) {
    hits_.fetch_add(plan_out.n_hits, std::memory_order_relaxed);
  }
}

bool HyprexArena::load_split_misses(
    const HyprexSplitExecPlan& plan,
    const std::uint32_t* uniq_eids,
    std::uint64_t* out_gpu_addrs) {
  if (plan.miss_positions.empty()) return plan.bypass_shrank;
  const bool bypass_changed = load_miss_subset(
      plan.tiered_layer_idx, uniq_eids, plan.miss_positions,
      plan.is_prefill, plan.pinned_step_id, out_gpu_addrs);
  return plan.bypass_shrank || bypass_changed;
}

bool HyprexArena::load_miss_subset(
    std::uint32_t tiered_layer_idx,
    const std::uint32_t* uniq_eids,
    const std::vector<std::uint32_t>& miss_pos,
    bool is_prefill,
    std::uint64_t pin_id,
    std::uint64_t* out_gpu_addrs) {
  if (miss_pos.empty()) return false;
  misses_.fetch_add(miss_pos.size(), std::memory_order_relaxed);

  const std::size_t layer_base = std::size_t(tiered_layer_idx) * std::size_t(experts_per_layer_);
  bool bypass_changed = false;

  // Transactional Plan: pick arena or `PrefillBypass` slots WITHOUT mutating the cache directory.
  const bool allow_evict = !is_prefill;
  const bool allow_free_fill = (!is_prefill || decode_ticks_ == 0u);

  struct PlannedLoad {
    std::uint32_t pos;
    std::uint32_t slot;
    std::uint32_t new_gidx;
    std::int32_t old_gidx;
  };
  std::vector<PlannedLoad> arena_loads;
  arena_loads.reserve(miss_pos.size());
  std::vector<std::uint32_t> bypass_miss_indices;

  std::uint32_t next_free = free_cursor_;
  std::size_t m_idx = 0u;
  if (allow_free_fill) {
    while (m_idx < miss_pos.size() && next_free < num_slots_) {
      const std::uint32_t pos = miss_pos[m_idx++];
      const std::uint32_t eid = uniq_eids[pos];
      const std::uint32_t slot = next_free++;
      arena_loads.push_back(PlannedLoad{
          pos, slot, static_cast<std::uint32_t>(layer_base + eid), -1});
    }
  }

  const std::size_t rem_misses = miss_pos.size() - m_idx;
  if (rem_misses > 0u) {
    if (allow_evict && free_cursor_ > 0u) {
      std::vector<std::uint32_t> victims;
      select_eviction_victims(rem_misses, pin_id, victims);
      for (std::uint32_t slot : victims) {
        const std::uint32_t pos = miss_pos[m_idx++];
        const std::uint32_t eid = uniq_eids[pos];
        arena_loads.push_back(PlannedLoad{
            pos, slot, static_cast<std::uint32_t>(layer_base + eid), slot_to_expert_[slot]});
      }
    }
    while (m_idx < miss_pos.size()) {
      bypass_miss_indices.push_back(miss_pos[m_idx++]);
    }
  }

  if (!bypass_miss_indices.empty()) {
    if (ensure_bypass_capacity(static_cast<std::uint32_t>(bypass_miss_indices.size()))) {
      bypass_changed = true;
    }
    prefill_bypass_loads_.fetch_add(bypass_miss_indices.size(), std::memory_order_relaxed);
  }

  // Flatten all sub-tensor I/O tasks and execute in parallel with F_NOCACHE QD=8.
  std::vector<IoTask> tasks;
  tasks.reserve((arena_loads.size() + bypass_miss_indices.size()) * 4u);

  auto enqueue_expert = [&](std::uint32_t pos, std::uint8_t* dst_host, std::uint64_t dst_gpu) {
    out_gpu_addrs[pos] = dst_gpu;
    const auto& sp = specs_[layer_base + uniq_eids[pos]];
    for (std::uint32_t k = 0u; k < sp.n_sub; ++k) {
      const auto& sub = sp.subs[k];
      const auto& sf = shard_fds_[sub.shard_idx];
      tasks.push_back(IoTask{
          sf.fd,
          sub.file_off,
          sf.file_size,
          sub.bytes,
          dst_host + sub.dst_off,
      });
    }
  };

  for (const auto& pl : arena_loads) {
    const std::uint32_t si = pl.slot / slots_per_slab_;
    const std::uint32_t li = pl.slot % slots_per_slab_;
    const std::size_t byte_off = std::size_t(li) * slot_stride_;
    enqueue_expert(pl.pos, slabs_[si].host_ptr + byte_off, slabs_[si].gpu_addr + byte_off);
  }

  std::size_t b_slab = 0u;
  std::uint32_t b_local = 0u;
  for (std::uint32_t pos : bypass_miss_indices) {
    while (b_slab < bypass_slabs_.size() && b_local >= bypass_slabs_[b_slab].slot_count) {
      ++b_slab;
      b_local = 0u;
    }
    const std::size_t byte_off = std::size_t(b_local) * slot_stride_;
    enqueue_expert(
        pos,
        bypass_slabs_[b_slab].host_ptr + byte_off,
        bypass_slabs_[b_slab].gpu_addr + byte_off);
    ++b_local;
  }

  try {
    execute_io_batch(tasks);
  } catch (...) {
    for (const auto& pl : arena_loads) {
      if (pl.old_gidx >= 0) {
        expert_to_slot_[static_cast<std::size_t>(pl.old_gidx)] = -1;
        slot_to_expert_[pl.slot] = -1;
      }
      if (slot_zone_[pl.slot] != 0u) {
        slot_zone_[pl.slot] = 0u;
        if (hot_count_ > 0u) --hot_count_;
      }
      slot_hits_[pl.slot] = 0u;
    }
    throw;
  }

  // Commit directory mutations ONLY after every sub-tensor pread succeeded.
  // Newly admitted misses always start in STAGE (`slot_zone = 0`, `slot_hits = 1`).
  free_cursor_ = next_free;
  for (const auto& pl : arena_loads) {
    if (pl.old_gidx >= 0) {
      expert_to_slot_[static_cast<std::size_t>(pl.old_gidx)] = -1;
    }
    if (slot_zone_[pl.slot] != 0u) {
      slot_zone_[pl.slot] = 0u;
      if (hot_count_ > 0u) --hot_count_;
    }
    expert_to_slot_[pl.new_gidx] = static_cast<std::int32_t>(pl.slot);
    slot_to_expert_[pl.slot] = static_cast<std::int32_t>(pl.new_gidx);
    slot_hits_[pl.slot] = 1u;
    pinned_step_[pl.slot] = pin_id;
  }
  return bypass_changed;
}

bool HyprexArena::resolve_layer(
    std::uint32_t tiered_layer_idx,
    const std::uint32_t* uniq_eids,
    std::size_t n_uniq,
    bool is_prefill,
    std::uint64_t* out_gpu_addrs) {
  if (tiered_layer_idx >= n_tiered_layers_) {
    throw std::runtime_error("oxil-hyprex: tiered_layer_idx out of range");
  }
  if (n_uniq == 0u) return false;

  const bool bypass_shrank = !is_prefill && maybe_shrink_bypass_on_decode();

  ++step_id_;
  if (!is_prefill) {
    maybe_decay_decode_scores();
  }

  const std::size_t layer_base = std::size_t(tiered_layer_idx) * std::size_t(experts_per_layer_);
  std::vector<std::uint32_t> miss_pos;
  miss_pos.reserve(n_uniq);
  std::uint64_t step_hits = 0u;

  for (std::size_t i = 0u; i < n_uniq; ++i) {
    const std::uint32_t eid = uniq_eids[i];
    if (eid >= experts_per_layer_) {
      throw std::runtime_error("oxil-hyprex: expert id out of range");
    }
    const std::size_t gidx = layer_base + eid;
    if (!is_prefill) {
      scores_[gidx] += 1.0f;
      last_tick_[gidx] = step_id_;
    }
    const std::int32_t slot = expert_to_slot_[gidx];
    if (slot >= 0) {
      const std::uint32_t s_u = static_cast<std::uint32_t>(slot);
      pinned_step_[s_u] = step_id_;
      if (!is_prefill) {
        record_hit_and_promote(gidx, s_u, step_id_);
      }
      const std::uint32_t si = s_u / slots_per_slab_;
      const std::uint32_t li = s_u % slots_per_slab_;
      out_gpu_addrs[i] = slabs_[si].gpu_addr + std::uint64_t(li) * slot_stride_;
      ++step_hits;
    } else {
      miss_pos.push_back(static_cast<std::uint32_t>(i));
    }
  }

  if (step_hits > 0u) hits_.fetch_add(step_hits, std::memory_order_relaxed);
  if (miss_pos.empty()) return bypass_shrank;
  const bool bypass_alloc =
      load_miss_subset(tiered_layer_idx, uniq_eids, miss_pos, is_prefill, step_id_, out_gpu_addrs);
  return bypass_shrank || bypass_alloc;
}

}  // namespace oxil::metal
