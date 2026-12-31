#pragma once

#import "oxil_qwen4_hyprex.hpp"
#import "oxil_context.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace oxil::metal {

struct Q4HyprexExpertPtrsGpu {
  std::uint64_t gu_w;
  std::uint64_t gu_s;
  std::uint64_t gu_b;
  std::uint64_t dn_w;
  std::uint64_t dn_s;
  std::uint64_t dn_b;
};
static_assert(sizeof(Q4HyprexExpertPtrsGpu) == 48u);

// Disjoint 256-byte aligned regions inside `split_buf` (64 KiB): Pass 1 (`aux`) ONLY reads `P1*`,
// Pass 2 (`stream`) ONLY reads `P2*` -> ZERO cache-line contention across concurrent streams!
constexpr std::size_t kQ4SplitBufBytes   = 65536u;
constexpr std::size_t kQ4SplitP1EptrsOff = 0u;      // 512 * 48 B = 24576 B
constexpr std::size_t kQ4SplitP2EptrsOff = 24576u;  // 512 * 48 B = 24576 B
constexpr std::size_t kQ4SplitP1MetaOff  = 49152u;  // 512 * 12 B = 6144 B
constexpr std::size_t kQ4SplitP2MetaOff  = 57344u;  // 512 * 12 B = 6144 B (end 63488 <= 65536)

// Disjoint 256-byte aligned regions inside `prefill_split_buf` (256 KiB): Pass 1 (`aux`) ONLY
// reads `P1*` + `slots[0..n_p1_slots)`, Pass 2 (`stream`) ONLY reads `P2*` + `slots[n_p1_slots..)`.
constexpr std::uint32_t kQ4PreMaxTiles      = 2048u;
constexpr std::uint32_t kQ4PreMaxSlots      = 32768u;
constexpr std::size_t kQ4PreSplitBufBytes   = 262144u;
constexpr std::size_t kQ4PreSplitP1EptrsOff = 0u;      // 512 * 48 B = 24576 B
constexpr std::size_t kQ4PreSplitP2EptrsOff = 24576u;  // 512 * 48 B = 24576 B
constexpr std::size_t kQ4PreSplitP1TilesOff = 49152u;  // 2048 * 8 B = 16384 B
constexpr std::size_t kQ4PreSplitP2TilesOff = 65536u;  // 2048 * 8 B = 16384 B
constexpr std::size_t kQ4PreSplitSlotsOff   = 81920u;  // 32768 * 4 B = 131072 B (end 212992 <= 262144)

struct Q4HyprexLayerMeta {
  std::uint32_t gu_bits = 0u;
  std::uint32_t gu_gs = 64u;
  bool gu_is_f16 = false;
  std::uint32_t dn_bits = 0u;
  std::uint32_t dn_gs = 64u;
  bool dn_is_f16 = false;
  std::uint32_t o_gu_s = 0u;
  std::uint32_t o_gu_b = 0u;
  std::uint32_t o_dn_w = 0u;
  std::uint32_t o_dn_s = 0u;
  std::uint32_t o_dn_b = 0u;
};

struct Q4HyprexMoeParams {
  std::uint32_t L, H, NI, NE, TOPK, has_packed_sg, rt_f16, sh_f16, norm_topk_prob, gu_q4_fast,
      dn_q4_fast, skip_shared;
};

struct Qwen4HyprexState {
  std::unique_ptr<HyprexArena> arena;
  std::vector<Q4HyprexLayerMeta> layers;
  std::uint32_t experts_per_layer = 0u;
  std::uint32_t pinned_layers = 0u;
  std::uint64_t dense_resident_bytes = 0u;
  id<MTLBuffer> eptrs_buf = nil;
  Q4HyprexExpertPtrsGpu* eptrs_host = nullptr;
  id<MTLBuffer> split_buf = nil;
  std::uint8_t* split_host = nullptr;
  id<MTLBuffer> prefill_split_buf = nil;
  std::uint8_t* prefill_split_host = nullptr;
  std::vector<std::uint64_t> tmp_addrs;
  std::vector<std::uint32_t> tmp_eids;

  ~Qwen4HyprexState() {
    if (OxilContext::instance().m4_poisoned()) {
      auto retired = std::make_shared<std::vector<id<MTLBuffer>>>();
      if (eptrs_buf) { retired->push_back(eptrs_buf); eptrs_buf = nil; }
      if (split_buf) { retired->push_back(split_buf); split_buf = nil; }
      if (prefill_split_buf) { retired->push_back(prefill_split_buf); prefill_split_buf = nil; }
      if (!retired->empty()) OxilContext::instance().retire_owned(std::move(retired));
    }
    eptrs_buf = nil;
    split_buf = nil;
    prefill_split_buf = nil;
  }

  BufRef layer_eptrs_ref(std::uint32_t tiered_idx) const noexcept {
    const std::uint64_t off =
        static_cast<std::uint64_t>(tiered_idx) * static_cast<std::uint64_t>(experts_per_layer) *
        sizeof(Q4HyprexExpertPtrsGpu);
    return BufRef{
        reinterpret_cast<std::uint64_t>((__bridge void*)eptrs_buf),
        off,
        static_cast<std::uint64_t>(experts_per_layer) * sizeof(Q4HyprexExpertPtrsGpu)};
  }

  BufRef split_ref(std::size_t off, std::size_t bytes) const noexcept {
    return BufRef{reinterpret_cast<std::uint64_t>((__bridge void*)split_buf), off, bytes};
  }

  BufRef prefill_split_ref(std::size_t off, std::size_t bytes) const noexcept {
    return BufRef{reinterpret_cast<std::uint64_t>((__bridge void*)prefill_split_buf), off, bytes};
  }

  void write_eptrs_to(
      std::uint32_t tiered_idx,
      Q4HyprexExpertPtrsGpu* dst,
      const std::uint32_t* uniq_eids,
      std::size_t n_uniq,
      const std::uint64_t* addrs,
      const std::uint8_t* mask = nullptr,
      std::uint8_t want = 0u) const noexcept {
    const auto& lm = layers[tiered_idx];
    for (std::size_t i = 0u; i < n_uniq; ++i) {
      if (mask && mask[i] != want) continue;
      const std::uint32_t eid = uniq_eids[i];
      if (eid >= experts_per_layer) continue;
      const std::uint64_t base = addrs[i];
      dst[eid] = Q4HyprexExpertPtrsGpu{
          base,
          (lm.gu_bits > 0u) ? (base + lm.o_gu_s) : base,
          (lm.gu_bits > 0u) ? (base + lm.o_gu_b) : base,
          base + lm.o_dn_w,
          (lm.dn_bits > 0u) ? (base + lm.o_dn_s) : (base + lm.o_dn_w),
          (lm.dn_bits > 0u) ? (base + lm.o_dn_b) : (base + lm.o_dn_w)};
    }
  }

  bool stage_layer(
      std::uint32_t tiered_idx,
      const std::uint32_t* uniq_eids,
      std::size_t n_uniq,
      bool is_prefill) {
    if (tiered_idx >= layers.size() || n_uniq == 0u) return false;
    if (tmp_addrs.size() < n_uniq) tmp_addrs.resize(n_uniq);
    const bool bypass_changed =
        arena->resolve_layer(tiered_idx, uniq_eids, n_uniq, is_prefill, tmp_addrs.data());
    Q4HyprexExpertPtrsGpu* dst =
        eptrs_host + static_cast<std::size_t>(tiered_idx) * static_cast<std::size_t>(experts_per_layer);
    write_eptrs_to(tiered_idx, dst, uniq_eids, n_uniq, tmp_addrs.data());
    return bypass_changed;
  }
};

id<MTLComputePipelineState> q4_hyprex_dec_pso(
    const char* fn, bool act_is_f16, std::uint32_t bits_r, std::uint32_t gs_r);
void q4_hyprex_mark_m3_slabs(OxilCommandStream& stream, const Qwen4HyprexState& hx);

}  // namespace oxil::metal
