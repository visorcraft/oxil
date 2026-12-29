#include "oxil_univ_moe.hpp"
#include "oxil_ggml.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"
#include "shaders/univ_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {

struct UnivRouterPrepParamsHost {
  std::uint32_t M, H;
  float eps, inv_sqrt_h;
  std::uint32_t scale_is_f16, has_scale, pad0, pad1;
};

struct UnivRouterTopkParamsHost {
  std::uint32_t M, num_experts, top_k, has_per_expert_scale;
};

struct UnivMoeAffineW1ParamsHost {
  std::uint32_t M, top_k, moe_inter, H;
  std::uint32_t g_bits, g_gs, g_is_f16, u_bits, u_gs, u_is_f16, fused_gu, pad0;
};

struct UnivMoeAffineDownParamsHost {
  std::uint32_t M, top_k, moe_inter, H, d_bits, d_gs, d_is_f16, pad0;
};

struct UnivMoeGgmlW1ParamsHost {
  std::uint32_t M, top_k, moe_inter, H, g_type, u_type, fused_gu, pad0;
};

struct UnivMoeGgmlDownParamsHost {
  std::uint32_t M, top_k, moe_inter, H, d_type, pad0, pad1, pad2;
};

struct UnivGemma4CombineParamsHost {
  std::uint32_t M, H;
  float eps;
  std::uint32_t n1_is_f16, n2_is_f16, pad0, pad1, pad2;
};

struct UnivMoeRmsParamsHost {
  std::uint32_t M, H;
  float eps;
  std::uint32_t zero_centered, weightless, is_f16, has_residual, skip_norm, emit_prescale;
  std::uint32_t pad0, pad1, pad2;
};

inline float read_elem_f32(const char* ptr, std::size_t idx, bool is_f32, bool is_f16) noexcept {
  if (is_f32) {
    float v = 0.0f;
    std::memcpy(&v, ptr + idx * 4u, 4u);
    return v;
  }
  std::uint16_t bits = 0u;
  std::memcpy(&bits, ptr + idx * 2u, 2u);
  return oxil_half_to_f32_cpu(bits, !is_f16);
}

}  // namespace

float univ_read_scalar_f32(
    const std::vector<UnivShardMap>& shards, const UnivBufDesc& d, float fallback) {
  if (!d.present || d.shard >= shards.size()) return fallback;
  const UnivShardMap& sm = shards[d.shard];
  const std::size_t nb = d.is_f32 ? 4u : 2u;
  if (!sm.mmap_ptr || d.off > sm.mmap_len || nb > sm.mmap_len - d.off) return fallback;
  return read_elem_f32(static_cast<const char*>(sm.mmap_ptr) + d.off, 0u, d.is_f32, d.is_f16);
}

BufRef univ_map_vec_to_f32(
    UnivEngineImpl& eng, const std::vector<UnivShardMap>& shards, id<MTLDevice> dev,
    const UnivBufDesc& d, std::uint32_t elems) {
  if (!d.present || elems == 0u || d.shard >= shards.size()) return BufRef{};
  const UnivShardMap& sm = shards[d.shard];
  const std::size_t src_b = std::size_t(elems) * (d.is_f32 ? 4u : 2u);
  if (!sm.mmap_ptr || d.off > sm.mmap_len || src_b > sm.mmap_len - d.off) {
    throw std::runtime_error("oxil-metal univ moe: vector slice exceeds shard length");
  }
  const std::size_t dst_b = ((std::size_t(elems) * 4u) + 15u) & ~std::size_t(15u);
  id<MTLBuffer> buf = [dev newBufferWithLength:dst_b options:MTLResourceStorageModeShared];
  if (!buf) throw std::runtime_error("oxil-metal univ moe: f32 vector buffer alloc failed");
  const char* src = static_cast<const char*>(sm.mmap_ptr) + d.off;
  auto* dst = static_cast<float*>(buf.contents);
  for (std::uint32_t i = 0u; i < elems; ++i) {
    dst[i] = read_elem_f32(src, i, d.is_f32, d.is_f16);
  }
  OxilContext::instance().pin_weight_buffer(buf);
  eng.owned_bufs.push_back(buf);
  return OxilArena::wrap(buf, 0u, std::uint64_t(elems) * 4ULL);
}

void univ_map_layer_moe(
    UnivEngineImpl& eng,
    std::vector<UnivShardMap>& shards,
    UnivAlignedSlabAlloc& slab,
    id<MTLDevice> dev,
    const UnivMoeDesc& md,
    std::uint32_t hidden_size,
    UnivGpuMoe& gm,
    UnivGpuLinear (*map_lin_fn)(UnivEngineImpl&, std::vector<UnivShardMap>&, UnivAlignedSlabAlloc&, id<MTLDevice>, const UnivLinearDesc&),
    UnivGpuNorm (*map_nrm_fn)(std::vector<UnivShardMap>&, UnivAlignedSlabAlloc&, id<MTLDevice>, const UnivBufDesc&, std::uint32_t)) {
  if (!md.enabled) return;
  eng.has_moe_layers = true;
  gm.enabled = true;
  gm.num_experts = md.num_experts;
  gm.top_k = md.top_k;
  gm.moe_inter = md.moe_inter;
  gm.router_proj = map_lin_fn(eng, shards, slab, dev, md.router_proj);
  gm.router_scale = map_nrm_fn(shards, slab, dev, md.router_scale, hidden_size);
  gm.has_per_expert_scale = md.per_expert_scale.present;
  if (gm.has_per_expert_scale) {
    gm.per_expert_scale_f32 = univ_map_vec_to_f32(eng, shards, dev, md.per_expert_scale, md.num_experts);
  }
  gm.pre_ffn_norm_2 = map_nrm_fn(shards, slab, dev, md.pre_ffn_norm_2, hidden_size);
  gm.post_ffn_norm_1 = map_nrm_fn(shards, slab, dev, md.post_ffn_norm_1, hidden_size);
  gm.post_ffn_norm_2 = map_nrm_fn(shards, slab, dev, md.post_ffn_norm_2, hidden_size);
  gm.fused_gu = md.gate_up_exps.present;
  if (gm.fused_gu) {
    gm.gate_up_exps = map_lin_fn(eng, shards, slab, dev, md.gate_up_exps);
  } else {
    gm.gate_exps = map_lin_fn(eng, shards, slab, dev, md.gate_exps);
    gm.up_exps = map_lin_fn(eng, shards, slab, dev, md.up_exps);
  }
  gm.down_exps = map_lin_fn(eng, shards, slab, dev, md.down_exps);
}

void compile_univ_moe_psos(UnivEngineImpl& eng) {
  if (!eng.has_moe_layers) return;
  auto& ctx = OxilContext::instance();
  const bool bf16_hw = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16_hw ? 32u : 31u;
  const std::string tag = bf16_hw ? "_bf16" : "_swbf16";
  auto gp = [&](const std::string& k, const std::string& s, const char* fn) {
    return ctx.get_pipeline(k + tag, s.c_str(), fn, lv);
  };

  const std::string aff_src = build_univ_moe_affine_source(bf16_hw);
  eng.moe_psos.router_prep = gp("univ_g4_router_prep_v1", aff_src, "univ_gemma4_router_prep");
  eng.moe_psos.router_topk = gp("univ_g4_router_topk_v1", aff_src, "univ_gemma4_router_topk");
  eng.moe_psos.affine_w1 = gp("univ_moe_aff_w1_v1", aff_src, "univ_moe_affine_geglu_w1");
  eng.moe_psos.affine_down = gp("univ_moe_aff_down_v1", aff_src, "univ_moe_affine_down");
  eng.moe_psos.ffn_combine = gp("univ_g4_ffn_combine_v1", aff_src, "univ_gemma4_ffn_combine");

  auto ensure_ggml_pair = [&](const UnivGpuLinear& lin, bool is_w1) {
    if (!lin.present || !lin.is_ggml) return;
    const std::uint32_t ty = lin.ggml_type;
    auto& map = is_w1 ? eng.moe_psos.ggml_w1 : eng.moe_psos.ggml_down;
    if (map.find(ty) != map.end()) return;
    const std::string gsrc = build_univ_moe_ggml_source(static_cast<int>(ty));
    const std::string pfx = "univ_moe_ggml_t" + std::to_string(ty) + "_v1";
    eng.moe_psos.ggml_w1[ty] = ctx.get_pipeline(pfx + "_w1", gsrc.c_str(), "univ_moe_ggml_geglu_w1", lv);
    eng.moe_psos.ggml_down[ty] = ctx.get_pipeline(pfx + "_dn", gsrc.c_str(), "univ_moe_ggml_down", lv);
  };
  for (const auto& ly : eng.layers) {
    if (!ly.moe.enabled) continue;
    if (ly.moe.fused_gu) {
      ensure_ggml_pair(ly.moe.gate_up_exps, true);
    } else {
      if (ly.moe.gate_exps.is_ggml && ly.moe.up_exps.is_ggml &&
          ly.moe.gate_exps.ggml_type != ly.moe.up_exps.ggml_type) {
        // Compile runtime-dispatched (-1) shader when gate_exps and up_exps differ in GGML type.
        const std::uint32_t mixed_key = 0xFFFFFFFFu;
        if (eng.moe_psos.ggml_w1.find(mixed_key) == eng.moe_psos.ggml_w1.end()) {
          const std::string gsrc = build_univ_moe_ggml_source(-1);
          eng.moe_psos.ggml_w1[mixed_key] =
              ctx.get_pipeline("univ_moe_ggml_mixed_v1_w1", gsrc.c_str(), "univ_moe_ggml_geglu_w1", lv);
        }
      } else {
        ensure_ggml_pair(ly.moe.gate_exps, true);
        ensure_ggml_pair(ly.moe.up_exps, true);
      }
    }
    ensure_ggml_pair(ly.moe.down_exps, false);
  }
}

void encode_univ_gemma4_moe_branch(
    OxilCommandStream& stream,
    OxilArena& arena,
    const UnivEngineImpl& eng,
    const UnivGpuLayer& ly,
    const BufRef& attn_out,
    const BufRef& mlp_out_inout,
    std::uint32_t m) {
  const auto& moe = ly.moe;
  if (!moe.enabled || m == 0u) return;

  const std::uint64_t H = eng.hidden_size;
  const std::uint64_t E = moe.num_experts;
  const std::uint64_t K = moe.top_k;
  const std::uint64_t I_m = moe.moe_inter;
  const std::uint64_t mark = arena.scratch_offset();

  const BufRef r_in = arena.alloc_scratch(std::uint64_t(m) * H * 2ULL);
  const BufRef r_logits = arena.alloc_scratch(std::uint64_t(m) * E * 2ULL);
  const BufRef topk_ids = arena.alloc_scratch(std::uint64_t(m) * K * 4ULL);
  const BufRef topk_w = arena.alloc_scratch(std::uint64_t(m) * K * 4ULL);
  const BufRef moe_x = arena.alloc_scratch(std::uint64_t(m) * H * 2ULL);
  const BufRef moe_act = arena.alloc_scratch(std::uint64_t(m) * K * I_m * 2ULL);
  const BufRef moe_out = arena.alloc_scratch(std::uint64_t(m) * H * 2ULL);

  // 1. Router prep: `r_in = rms_norm_weightless(attn_out, eps) * (1/sqrt(H)) * router_scale`
  {
    UnivRouterPrepParamsHost rp{
        m, eng.hidden_size, eng.rms_norm_eps,
        1.0f / std::sqrt(static_cast<float>(eng.hidden_size)),
        moe.router_scale.is_f16 ? 1u : 0u, moe.router_scale.present ? 1u : 0u, 0u, 0u};
    stream.set_pipeline(eng.moe_psos.router_prep);
    stream.set_buffer(attn_out, 0);
    stream.set_buffer(moe.router_scale.present ? moe.router_scale.buf : attn_out, 1);
    stream.set_buffer(r_in, 2);
    stream.set_bytes(&rp, sizeof(rp), 3);
    stream.dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
  }

  // 2. Router linear projection `r_logits = router_proj(r_in)` -> [m, E]
  encode_univ_linear(stream, arena, r_in, moe.router_proj, r_logits, m, nullptr, nullptr);
  stream.barrier();

  // 3. Top-K softmax + `per_expert_scale` (FP32) AND `moe_x = pre_ffn_norm_2(attn_out)` concurrently!
  {
    UnivRouterTopkParamsHost tp{
        m, moe.num_experts, moe.top_k, moe.has_per_expert_scale ? 1u : 0u};
    stream.set_pipeline(eng.moe_psos.router_topk);
    stream.set_buffer(r_logits, 0);
    stream.set_buffer(moe.has_per_expert_scale ? moe.per_expert_scale_f32 : topk_w, 1);
    stream.set_buffer(topk_ids, 2);
    stream.set_buffer(topk_w, 3);
    stream.set_bytes(&tp, sizeof(tp), 4);
    stream.dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(32, 1, 1));

    UnivMoeRmsParamsHost nr{
        m, eng.hidden_size, eng.rms_norm_eps, 0u, 0u,
        moe.pre_ffn_norm_2.is_f16 ? 1u : 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    stream.set_pipeline(eng.psos.rmsnorm);
    stream.set_buffer(attn_out, 0);
    stream.set_buffer(moe.pre_ffn_norm_2.buf, 1);
    stream.set_buffer(attn_out, 2);
    stream.set_buffer(moe_x, 3);
    stream.set_buffer(moe_x, 4);
    stream.set_buffer(moe_x, 5);
    stream.set_bytes(&nr, sizeof(nr), 6);
    stream.dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
  }

  // 4. Expert Gate+Up GeGLU -> `moe_act [m, top_k, moe_inter]`
  const UnivGpuLinear& g_lin = moe.fused_gu ? moe.gate_up_exps : moe.gate_exps;
  const UnivGpuLinear& u_lin = moe.fused_gu ? moe.gate_up_exps : moe.up_exps;
  if (g_lin.is_ggml) {
    const std::uint32_t key =
        (!moe.fused_gu && u_lin.is_ggml && u_lin.ggml_type != g_lin.ggml_type)
            ? 0xFFFFFFFFu : g_lin.ggml_type;
    auto it = eng.moe_psos.ggml_w1.find(key);
    if (it == eng.moe_psos.ggml_w1.end() || !it->second) {
      throw std::runtime_error("oxil-metal univ moe: missing GGML w1 PSO");
    }
    UnivMoeGgmlW1ParamsHost wp{
        m, moe.top_k, moe.moe_inter, eng.hidden_size,
        g_lin.ggml_type, u_lin.ggml_type, moe.fused_gu ? 1u : 0u, 0u};
    stream.set_pipeline(it->second);
    stream.set_buffer(moe_x, 0);
    stream.set_buffer(topk_ids, 1);
    stream.set_buffer(g_lin.w, 2);
    stream.set_buffer(u_lin.w, 3);
    stream.set_buffer(moe_act, 4);
    stream.set_bytes(&wp, sizeof(wp), 5);
    stream.dispatch(MTLSizeMake((moe.moe_inter + 3u) / 4u, moe.top_k, m), MTLSizeMake(128, 1, 1));
  } else {
    UnivMoeAffineW1ParamsHost wp{
        m, moe.top_k, moe.moe_inter, eng.hidden_size,
        g_lin.bits, g_lin.gs, g_lin.is_f16 ? 1u : 0u,
        u_lin.bits, u_lin.gs, u_lin.is_f16 ? 1u : 0u,
        moe.fused_gu ? 1u : 0u, 0u};
    stream.set_pipeline(eng.moe_psos.affine_w1);
    stream.set_buffer(moe_x, 0);
    stream.set_buffer(topk_ids, 1);
    stream.set_buffer(g_lin.w, 2);
    stream.set_buffer(g_lin.bits > 0u ? g_lin.s : g_lin.w, 3);
    stream.set_buffer(g_lin.bits > 0u ? g_lin.b : g_lin.w, 4);
    stream.set_buffer(u_lin.w, 5);
    stream.set_buffer(u_lin.bits > 0u ? u_lin.s : u_lin.w, 6);
    stream.set_buffer(u_lin.bits > 0u ? u_lin.b : u_lin.w, 7);
    stream.set_buffer(moe_act, 8);
    stream.set_bytes(&wp, sizeof(wp), 9);
    stream.dispatch(MTLSizeMake((moe.moe_inter + 3u) / 4u, moe.top_k, m), MTLSizeMake(128, 1, 1));
  }
  stream.barrier();

  // 5. Expert Down projection weighted sum -> `moe_out [m, H]`
  if (moe.down_exps.is_ggml) {
    auto it = eng.moe_psos.ggml_down.find(moe.down_exps.ggml_type);
    if (it == eng.moe_psos.ggml_down.end() || !it->second) {
      throw std::runtime_error("oxil-metal univ moe: missing GGML down PSO");
    }
    UnivMoeGgmlDownParamsHost dp{
        m, moe.top_k, moe.moe_inter, eng.hidden_size, moe.down_exps.ggml_type, 0u, 0u, 0u};
    stream.set_pipeline(it->second);
    stream.set_buffer(moe_act, 0);
    stream.set_buffer(topk_ids, 1);
    stream.set_buffer(topk_w, 2);
    stream.set_buffer(moe.down_exps.w, 3);
    stream.set_buffer(moe_out, 4);
    stream.set_bytes(&dp, sizeof(dp), 5);
    stream.dispatch(MTLSizeMake((eng.hidden_size + 3u) / 4u, 1, m), MTLSizeMake(128, 1, 1));
  } else {
    UnivMoeAffineDownParamsHost dp{
        m, moe.top_k, moe.moe_inter, eng.hidden_size,
        moe.down_exps.bits, moe.down_exps.gs, moe.down_exps.is_f16 ? 1u : 0u, 0u};
    stream.set_pipeline(eng.moe_psos.affine_down);
    stream.set_buffer(moe_act, 0);
    stream.set_buffer(topk_ids, 1);
    stream.set_buffer(topk_w, 2);
    stream.set_buffer(moe.down_exps.w, 3);
    stream.set_buffer(moe.down_exps.bits > 0u ? moe.down_exps.s : moe.down_exps.w, 4);
    stream.set_buffer(moe.down_exps.bits > 0u ? moe.down_exps.b : moe.down_exps.w, 5);
    stream.set_buffer(moe_out, 6);
    stream.set_bytes(&dp, sizeof(dp), 7);
    stream.dispatch(MTLSizeMake((eng.hidden_size + 3u) / 4u, 1, m), MTLSizeMake(128, 1, 1));
  }
  stream.barrier();

  // 6. Fused `mlp_out_inout = post_ffn_norm_1(mlp_out) + post_ffn_norm_2(moe_out)`
  {
    UnivGemma4CombineParamsHost cp{
        m, eng.hidden_size, eng.rms_norm_eps,
        moe.post_ffn_norm_1.is_f16 ? 1u : 0u, moe.post_ffn_norm_2.is_f16 ? 1u : 0u, 0u, 0u, 0u};
    stream.set_pipeline(eng.moe_psos.ffn_combine);
    stream.set_buffer(mlp_out_inout, 0);
    stream.set_buffer(moe.post_ffn_norm_1.buf, 1);
    stream.set_buffer(moe_out, 2);
    stream.set_buffer(moe.post_ffn_norm_2.buf, 3);
    stream.set_buffer(mlp_out_inout, 4);
    stream.set_bytes(&cp, sizeof(cp), 5);
    stream.dispatch(MTLSizeMake(1, m, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();
  }

  arena.rewind_scratch(mark);
}

}  // namespace oxil::metal
