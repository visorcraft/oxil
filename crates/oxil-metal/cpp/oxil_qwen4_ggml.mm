#import "oxil_qwen4_ggml.hpp"
#import "oxil_ggml.hpp"
#import "oxil_qwen4.hpp"
#import "oxil_qwen4_prefill.hpp"
#import "shaders/qwen4_ggml.hpp"
#include "oxil-metal/src/ffi.rs.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kQ4MaxGgmlTypeId = 160u;

struct GgufShardMapping {
  int fd = -1;
  void* ptr = MAP_FAILED;
  std::size_t map_len = 0;
  id<MTLBuffer> buf = nil;
};

struct GgufShardRegistry {
  std::mutex mu;
  std::uint64_t next_id = 1ULL;
  std::unordered_map<std::uint64_t, GgufShardMapping> entries;
};

GgufShardRegistry& gguf_shard_reg() {
  static auto* r = new GgufShardRegistry();
  return *r;
}

struct Q4GgmlRoutePsos {
  id<MTLComputePipelineState> route = nil;
  id<MTLComputePipelineState> sh_swiglu = nil;
};

const Q4GgmlRoutePsos& get_q4_ggml_route_psos() {
  static std::once_flag once;
  static Q4GgmlRoutePsos psos{};
  std::call_once(once, []() {
    auto& ctx = OxilContext::instance();
    const std::string src = build_qwen4_ggml_route_source();
    psos.route = ctx.get_pipeline("q4_ggml_moe_route_v1", src.c_str(), "oxil_q4_ggml_moe_route", 31u);
    psos.sh_swiglu = ctx.get_pipeline("q4_ggml_moe_sh_swiglu_v1", src.c_str(), "oxil_q4_ggml_moe_sh_swiglu", 31u);
  });
  return psos;
}

struct Q4GgmlTypePsos {
  id<MTLComputePipelineState> embed = nil;
  id<MTLComputePipelineState> embed_buf = nil;
  id<MTLComputePipelineState> moe_w1_fused = nil;
  id<MTLComputePipelineState> moe_w1_gate = nil;
  id<MTLComputePipelineState> moe_w1_up = nil;
  id<MTLComputePipelineState> moe_down = nil;
};

struct Q4GgmlTypePsoCache {
  std::mutex mu;
  std::atomic<bool> ready[kQ4MaxGgmlTypeId]{};
  Q4GgmlTypePsos entries[kQ4MaxGgmlTypeId]{};
};

Q4GgmlTypePsoCache& q4_ggml_type_cache() {
  static auto* c = new Q4GgmlTypePsoCache();
  return *c;
}

const Q4GgmlTypePsos& get_q4_ggml_type_psos(std::uint32_t gt) {
  if (gt >= kQ4MaxGgmlTypeId || oxil_ggml_row_bytes_cpu(gt, 256u) == 0u) {
    throw std::runtime_error("oxil-metal q4_ggml: unsupported ggml_type=" + std::to_string(gt));
  }
  auto& cache = q4_ggml_type_cache();
  if (cache.ready[gt].load(std::memory_order_acquire)) return cache.entries[gt];
  std::lock_guard<std::mutex> lk(cache.mu);
  if (cache.ready[gt].load(std::memory_order_relaxed)) return cache.entries[gt];
  auto& ctx = OxilContext::instance();
  const std::string src = build_qwen4_ggml_type_source(static_cast<int>(gt));
  const std::string sfx = "_v1_t" + std::to_string(gt);
  auto& e = cache.entries[gt];
  e.embed = ctx.get_pipeline("q4_ggml_embed" + sfx, src.c_str(), "oxil_q4_ggml_embed", 31u);
  e.embed_buf = ctx.get_pipeline("q4_ggml_embed_buf" + sfx, src.c_str(), "oxil_q4_ggml_embed_buf", 31u);
  e.moe_w1_fused = ctx.get_pipeline("q4_ggml_moe_w1_fused" + sfx, src.c_str(), "oxil_q4_ggml_moe_w1_fused", 31u);
  e.moe_w1_gate = ctx.get_pipeline("q4_ggml_moe_w1_gate" + sfx, src.c_str(), "oxil_q4_ggml_moe_w1_gate_only", 31u);
  e.moe_w1_up = ctx.get_pipeline("q4_ggml_moe_w1_up" + sfx, src.c_str(), "oxil_q4_ggml_moe_w1_up_swiglu", 31u);
  e.moe_down = ctx.get_pipeline("q4_ggml_moe_down" + sfx, src.c_str(), "oxil_q4_ggml_moe_down_combine", 31u);
  cache.ready[gt].store(true, std::memory_order_release);
  return e;
}

struct Q4GgmlLinParamsHost {
  std::uint32_t T, N, K, ggml_type, apply_relu2, out_f32;
  float clamp_scale, inv_clamp_scale;
};

struct Q4GgmlEmbedParamsHost {
  std::uint32_t tok_ids[32];
  std::uint32_t L, H, HC, ggml_type;
};

struct Q4GgmlEmbedBufParamsHost {
  std::uint32_t M, H, HC, ggml_type;
};

struct Q4GgmlRouteParamsHost {
  std::uint32_t M, NE, TOPK, norm_topk_prob, has_packed_sg, sh_ni, pad0, pad1;
};

struct Q4GgmlMoeW1ParamsHost {
  std::uint32_t M, top_k, NI, H, ggml_type, fused_gu, pad0, pad1;
};

struct Q4GgmlMoeDownParamsHost {
  std::uint32_t M, top_k, NI, H, ggml_type, has_shared, pad0, pad1;
};

struct Q4GgmlCopySliceParamsHost {
  std::uint32_t L, part_n, total_n, col_off;
};

void encode_q4_ggml_moe_impl(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const BufRef& x_in,
    const BufRef& rlogits_buf,
    const BufRef& sh_in_buf,
    const BufRef& topk_ids_buf,
    const BufRef& topk_w_buf,
    const BufRef& sh_gate_buf,
    const BufRef& act_buf,
    const BufRef& sh_gu_buf,
    const BufRef& sh_act_buf,
    const BufRef& sh_out_buf,
    const BufRef& mlp_out_buf,
    std::uint32_t M) {
  const auto& m = ly.moe;
  const std::uint32_t H = plan.hidden_size;
  const std::uint32_t NI = m.intermediate_size;
  const std::uint32_t sh_ni = m.sh_gate_up.out_features / 2u;
  const bool f16 = plan.act_is_f16;
  if (f16) {
    throw std::invalid_argument("oxil-metal q4_ggml: GGUF Qwen4 requires BF16 activations");
  }

  // 1. Router + shared-expert gate + shared-expert gate_up (can overlap on GPU).
  encode_q4_ggml_linear(stream, arena, m.router, x_in, rlogits_buf, M, false, false);
  if (!m.has_packed_sg) {
    encode_q4_ggml_linear(stream, arena, m.sh_gate, x_in, sh_in_buf, M, false, false);
  }
  const bool has_shared = (sh_ni > 0u && m.sh_gate_up.w_buf != 0ULL && m.sh_down.w_buf != 0ULL);
  if (has_shared) {
    if (m.sh_gate_up.s_buf != 0ULL) {
      // Separate `ffn_gate_shexp` + `ffn_up_shexp` packed via `w_buf` / `s_buf`!
      DFlashLinearDesc g_desc = m.sh_gate_up;
      g_desc.out_features = sh_ni;
      g_desc.s_buf = 0ULL;
      DFlashLinearDesc u_desc = m.sh_gate_up;
      u_desc.out_features = sh_ni;
      u_desc.w_buf = m.sh_gate_up.s_buf;
      u_desc.w_off = m.sh_gate_up.s_off;
      u_desc.s_buf = 0ULL;
      u_desc.code_id = (m.sh_gate_up.row_words != 0u) ? m.sh_gate_up.row_words : m.sh_gate_up.code_id;
      rust::Vec<DFlashLinearDesc> sh_parts;
      sh_parts.push_back(g_desc);
      sh_parts.push_back(u_desc);
      encode_q4_ggml_linear_parts_prefill(stream, arena, sh_parts, x_in, sh_gu_buf, M, false, false);
    } else {
      encode_q4_ggml_linear(stream, arena, m.sh_gate_up, x_in, sh_gu_buf, M, false, false);
    }
  }
  stream.barrier();

  // 2. Softmax Top-K + shared expert SwiGLU.
  const auto& rp = get_q4_ggml_route_psos();
  Q4GgmlRouteParamsHost rpar{
      M, m.num_experts, m.top_k, m.norm_topk_prob ? 1u : 0u,
      m.has_packed_sg ? 1u : 0u, sh_ni, 0u, 0u};
  stream.set_pipeline(rp.route);
  stream.set_buffer(rlogits_buf, 0u);
  stream.set_buffer(sh_in_buf, 1u);
  stream.set_buffer(topk_ids_buf, 2u);
  stream.set_buffer(topk_w_buf, 3u);
  stream.set_buffer(sh_gate_buf, 4u);
  stream.set_bytes(&rpar, sizeof(rpar), 5u);
  stream.dispatch(MTLSizeMake(1u, M, 1u), MTLSizeMake(256u, 1u, 1u));
  if (has_shared) {
    stream.set_pipeline(rp.sh_swiglu);
    stream.set_buffer(sh_gu_buf, 0u);
    stream.set_buffer(sh_act_buf, 1u);
    stream.set_bytes(&rpar, sizeof(rpar), 2u);
    stream.dispatch(MTLSizeMake((sh_ni + 255u) / 256u, M, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  stream.barrier();

  // 3. Routed W1 (SwiGLU) + shared Down (overlap!).
  const std::uint32_t g_type = m.rt_gate_up.code_id;
  const bool fused_gu = (m.rt_gate_up.s_buf == 0ULL);
  const std::uint32_t u_type = fused_gu ? g_type : m.rt_gate_up.row_words;
  const BufRef g_w{m.rt_gate_up.w_buf, m.rt_gate_up.w_off, 0ULL};
  const BufRef u_w = fused_gu ? g_w : BufRef{m.rt_gate_up.s_buf, m.rt_gate_up.s_off, 0ULL};
  const MTLSize w1_grid = MTLSizeMake((NI + 3u) / 4u, m.top_k, M);
  const MTLSize tg128 = MTLSizeMake(128u, 1u, 1u);

  if (fused_gu || g_type == u_type) {
    const auto& tp = get_q4_ggml_type_psos(g_type);
    Q4GgmlMoeW1ParamsHost w1p{M, m.top_k, NI, H, g_type, fused_gu ? 1u : 0u, 0u, 0u};
    stream.set_pipeline(tp.moe_w1_fused);
    stream.set_buffer(x_in, 0u);
    stream.set_buffer(topk_ids_buf, 1u);
    stream.set_buffer(g_w, 2u);
    stream.set_buffer(u_w, 3u);
    stream.set_buffer(act_buf, 4u);
    stream.set_bytes(&w1p, sizeof(w1p), 5u);
    stream.dispatch(w1_grid, tg128);
  } else {
    const auto& tp_g = get_q4_ggml_type_psos(g_type);
    Q4GgmlMoeW1ParamsHost gp{M, m.top_k, NI, H, g_type, 0u, 0u, 0u};
    stream.set_pipeline(tp_g.moe_w1_gate);
    stream.set_buffer(x_in, 0u);
    stream.set_buffer(topk_ids_buf, 1u);
    stream.set_buffer(g_w, 2u);
    stream.set_buffer(act_buf, 3u);
    stream.set_bytes(&gp, sizeof(gp), 4u);
    stream.dispatch(w1_grid, tg128);
    stream.barrier();

    const auto& tp_u = get_q4_ggml_type_psos(u_type);
    Q4GgmlMoeW1ParamsHost up{M, m.top_k, NI, H, u_type, 0u, 0u, 0u};
    stream.set_pipeline(tp_u.moe_w1_up);
    stream.set_buffer(x_in, 0u);
    stream.set_buffer(topk_ids_buf, 1u);
    stream.set_buffer(u_w, 2u);
    stream.set_buffer(act_buf, 3u);
    stream.set_bytes(&up, sizeof(up), 4u);
    stream.dispatch(w1_grid, tg128);
  }
  if (has_shared) {
    encode_q4_ggml_linear(stream, arena, m.sh_down, sh_act_buf, sh_out_buf, M, false, false);
  }
  stream.barrier();

  // 4. Fused routed Down + weighted combine + sigmoid-gated shared expert -> `mlp_out_buf`.
  const std::uint32_t d_type = m.rt_down.code_id;
  const auto& tp_d = get_q4_ggml_type_psos(d_type);
  Q4GgmlMoeDownParamsHost dp{M, m.top_k, NI, H, d_type, has_shared ? 1u : 0u, 0u, 0u};
  stream.set_pipeline(tp_d.moe_down);
  stream.set_buffer(act_buf, 0u);
  stream.set_buffer(topk_ids_buf, 1u);
  stream.set_buffer(topk_w_buf, 2u);
  stream.set_buffer(BufRef{m.rt_down.w_buf, m.rt_down.w_off, 0ULL}, 3u);
  stream.set_buffer(has_shared ? sh_out_buf : act_buf, 4u);
  stream.set_buffer(sh_gate_buf, 5u);
  stream.set_buffer(mlp_out_buf, 6u);
  stream.set_bytes(&dp, sizeof(dp), 7u);
  stream.dispatch(MTLSizeMake((H + 3u) / 4u, 1u, M), tg128);
  stream.barrier();
}

}  // namespace

std::uint64_t oxil_metal_gguf_shard_open(rust::Str path) {
  @autoreleasepool {
    const std::string p(path.data(), path.size());
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) {
      throw std::runtime_error("oxil-metal gguf_shard_open: failed to open " + p);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      throw std::runtime_error("oxil-metal gguf_shard_open: empty or invalid file " + p);
    }
    const std::size_t pg = static_cast<std::size_t>(::getpagesize());
    const std::size_t raw_len = static_cast<std::size_t>(st.st_size);
    const std::size_t aligned_len = (raw_len + pg - 1u) & ~(pg - 1u);
    void* ptr = ::mmap(nullptr, aligned_len, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
      ::close(fd);
      throw std::runtime_error("oxil-metal gguf_shard_open: mmap failed for " + p);
    }
    id<MTLDevice> dev = OxilContext::instance().device();
    id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                               length:aligned_len
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
    if (!buf) {
      ::munmap(ptr, aligned_len);
      ::close(fd);
      throw std::runtime_error("oxil-metal gguf_shard_open: newBufferWithBytesNoCopy failed for " + p);
    }
    auto& reg = gguf_shard_reg();
    std::lock_guard<std::mutex> lk(reg.mu);
    const std::uint64_t id = reg.next_id++;
    reg.entries.emplace(id, GgufShardMapping{fd, ptr, aligned_len, buf});
    return id;
  }
}

std::uint64_t oxil_metal_gguf_shard_buf(std::uint64_t handle) {
  auto& reg = gguf_shard_reg();
  std::lock_guard<std::mutex> lk(reg.mu);
  auto it = reg.entries.find(handle);
  if (it == reg.entries.end() || !it->second.buf) {
    throw std::runtime_error("oxil-metal gguf_shard_buf: unknown shard handle");
  }
  return reinterpret_cast<std::uintptr_t>((__bridge void*)it->second.buf);
}

void oxil_metal_gguf_shard_close(std::uint64_t handle) {
  @autoreleasepool {
    GgufShardMapping m{};
    {
      auto& reg = gguf_shard_reg();
      std::lock_guard<std::mutex> lk(reg.mu);
      auto it = reg.entries.find(handle);
      if (it == reg.entries.end()) return;
      m = std::move(it->second);
      reg.entries.erase(it);
    }
    m.buf = nil;
    if (m.ptr != MAP_FAILED && m.map_len > 0u) ::munmap(m.ptr, m.map_len);
    if (m.fd >= 0) ::close(m.fd);
  }
}

void encode_q4_ggml_linear(
    OxilCommandStream& stream,
    OxilArena& /*arena*/,
    const DFlashLinearDesc& lin,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    bool x_is_f16,
    bool y_is_f16) {
  if (x_is_f16 || y_is_f16) {
    throw std::invalid_argument("oxil-metal q4_ggml_linear: requires BF16 activations");
  }
  const std::uint32_t gt = lin.code_id;
  const std::uint32_t n = lin.out_features;
  const std::uint32_t k = lin.in_features;
  const BufRef w{lin.w_buf, lin.w_off, 0ULL};
  const auto& tp = m5_ggml_type_psos(gt);
  if (m >= 8u && (k % 64u) == 0u && tp.gemm_mma != nil) {
    const Q4GgmlLinParamsHost gp{m, n, k, gt, 0u, 0u, 0.0f, 0.0f};
    stream.set_pipeline(tp.gemm_mma);
    stream.set_buffer(x, 0u);
    stream.set_buffer(w, 1u);
    stream.set_buffer(y, 2u);
    stream.set_bytes(&gp, sizeof(gp), 3u);
    stream.dispatch(MTLSizeMake((n + 63u) / 64u, (m + 31u) / 32u, 1u), MTLSizeMake(128u, 1u, 1u));
    return;
  }
  if (m == 1u) {
    const Q4GgmlLinParamsHost gp{1u, n, k, gt, 0u, 0u, 0.0f, 0.0f};
    if (n >= 256u) {
      stream.set_pipeline(tp.gemv);
      stream.set_buffer(x, 0u);
      stream.set_buffer(w, 1u);
      stream.set_buffer(y, 2u);
      stream.set_bytes(&gp, sizeof(gp), 3u);
      const std::uint32_t rpt = (gt == 144u) ? 16u : ((gt == 12u) ? 64u : 32u);
      stream.dispatch(MTLSizeMake((n + rpt - 1u) / rpt, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    } else {
      stream.set_pipeline(tp.gemv_r1);
      stream.set_buffer(x, 0u);
      stream.set_buffer(w, 1u);
      stream.set_buffer(y, 2u);
      stream.set_bytes(&gp, sizeof(gp), 3u);
      stream.dispatch(MTLSizeMake((n + 3u) / 4u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    }
    return;
  }
  const Q4GgmlLinParamsHost gp{m, n, k, gt, 0u, 0u, 0.0f, 0.0f};
  stream.set_pipeline(tp.gemv_t4);
  stream.set_buffer(x, 0u);
  stream.set_buffer(w, 1u);
  stream.set_buffer(y, 2u);
  stream.set_bytes(&gp, sizeof(gp), 3u);
  stream.dispatch(MTLSizeMake((n + 31u) / 32u, (m + 3u) / 4u, 1u), MTLSizeMake(256u, 1u, 1u));
}

void encode_q4_ggml_linear_parts_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const rust::Vec<DFlashLinearDesc>& parts,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    bool x_is_f16,
    bool y_is_f16) {
  if (parts.empty()) return;
  if (parts.size() == 1u) {
    encode_q4_ggml_linear(stream, arena, parts[0], x, y, m, x_is_f16, y_is_f16);
    return;
  }
  if (m == 1u) {
    std::uint64_t col_b = 0ULL;
    for (const auto& p : parts) {
      const std::uint64_t pb = static_cast<std::uint64_t>(p.out_features) * 2ULL;
      encode_q4_ggml_linear(stream, arena, p, x, BufRef{y.mtl_buf, y.offset + col_b, pb}, 1u, x_is_f16, y_is_f16);
      col_b += pb;
    }
    return;
  }
  std::uint32_t total_n = 0u;
  for (const auto& p : parts) total_n += p.out_features;
  id<MTLComputePipelineState> cpso = get_q4_hc_pso("oxil_q4_copy_col_slice", y_is_f16);
  std::uint32_t col_off = 0u;
  const std::size_t mark = arena.scratch_offset();
  for (const auto& p : parts) {
    const std::uint64_t pb = static_cast<std::uint64_t>(m) * std::uint64_t(p.out_features) * 2ULL;
    const BufRef tmp = arena.alloc_scratch(pb);
    encode_q4_ggml_linear(stream, arena, p, x, tmp, m, x_is_f16, y_is_f16);
    stream.barrier();
    Q4GgmlCopySliceParamsHost cp{m, p.out_features, total_n, col_off};
    stream.set_pipeline(cpso);
    stream.set_buffer(tmp, 0u);
    stream.set_buffer(y, 1u);
    stream.set_bytes(&cp, sizeof(cp), 2u);
    stream.dispatch(MTLSizeMake((p.out_features + 255u) / 256u, m, 1u), MTLSizeMake(256u, 1u, 1u));
    stream.barrier();
    arena.rewind_scratch(mark);
    col_off += p.out_features;
  }
}

void encode_q4_ggml_embed(
    OxilCommandStream& stream,
    const DFlashLinearDesc& emb,
    const std::uint32_t* tok_ids,
    std::uint32_t L,
    std::uint32_t H,
    std::uint32_t HC,
    const BufRef& hyper_out,
    bool act_is_f16) {
  if (act_is_f16) throw std::invalid_argument("oxil-metal q4_ggml_embed: requires BF16 activations");
  const std::uint32_t gt = emb.code_id;
  const auto& tp = get_q4_ggml_type_psos(gt);
  Q4GgmlEmbedParamsHost ep{};
  for (std::uint32_t i = 0u; i < L; ++i) ep.tok_ids[i] = tok_ids[i];
  ep.L = L; ep.H = H; ep.HC = HC; ep.ggml_type = gt;
  stream.set_pipeline(tp.embed);
  stream.set_buffer(BufRef{emb.w_buf, emb.w_off, 0ULL}, 0u);
  stream.set_buffer(hyper_out, 1u);
  stream.set_bytes(&ep, sizeof(ep), 2u);
  stream.dispatch(MTLSizeMake(1u, L, 1u), MTLSizeMake(256u, 1u, 1u));
  stream.barrier();
}

void encode_q4_ggml_embed_buf(
    OxilCommandStream& stream,
    const DFlashLinearDesc& emb,
    const BufRef& tok_ids_buf,
    std::uint32_t M,
    std::uint32_t H,
    std::uint32_t HC,
    const BufRef& hyper_out,
    bool act_is_f16) {
  if (act_is_f16) throw std::invalid_argument("oxil-metal q4_ggml_embed_buf: requires BF16 activations");
  const std::uint32_t gt = emb.code_id;
  const auto& tp = get_q4_ggml_type_psos(gt);
  Q4GgmlEmbedBufParamsHost ep{M, H, HC, gt};
  stream.set_pipeline(tp.embed_buf);
  stream.set_buffer(BufRef{emb.w_buf, emb.w_off, 0ULL}, 0u);
  stream.set_buffer(tok_ids_buf, 1u);
  stream.set_buffer(hyper_out, 2u);
  stream.set_bytes(&ep, sizeof(ep), 3u);
  stream.dispatch(MTLSizeMake(1u, M, 1u), MTLSizeMake(256u, 1u, 1u));
  stream.barrier();
}

void encode_q4_ggml_moe_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L) {
  const std::uint64_t sh_out_b = static_cast<std::uint64_t>(L) * std::uint64_t(plan.hidden_size) * 2ULL;
  const BufRef sh_out_buf{sc.moe_slots.mtl_buf, sc.moe_slots.offset, sh_out_b};
  const BufRef sh_gate_buf{sc.moe_meta_s.mtl_buf, sc.moe_meta_s.offset, static_cast<std::uint64_t>(L) * 4ULL};
  encode_q4_ggml_moe_impl(
      stream, arena, plan, ly,
      sc.mixed_in, sc.moe_rlogits, sc.moe_sh_in,
      sc.moe_slot_info, sc.moe_slot_w, sh_gate_buf,
      sc.moe_act, sc.fitq_moe_sh_gu, sc.fitq_moe_sh_act, sh_out_buf, sc.mlp_out, L);
}

void encode_q4_ggml_moe_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4PrefillScratch& psc,
    std::uint32_t M) {
  const std::size_t mark = arena.scratch_offset();
  const BufRef sh_gate_f32 = arena.alloc_scratch(static_cast<std::uint64_t>(M) * 4ULL);
  encode_q4_ggml_moe_impl(
      stream, arena, plan, ly,
      psc.mixed_in, psc.moe_rlogits, psc.moe_sh_in,
      psc.moe_topk_ids, psc.moe_topk_w, sh_gate_f32,
      psc.moe_act, psc.moe_sh_gu, psc.moe_sh_act, psc.moe_sh_out, psc.mlp_out, M);
  arena.rewind_scratch(mark);
}

void oxil_metal_gguf_eval_linear_bf16(
    std::uint64_t w_buf,
    std::uint64_t w_off,
    std::uint32_t ggml_type,
    std::uint32_t m,
    std::uint32_t n,
    std::uint32_t k,
    rust::Slice<const std::uint16_t> x_bf16,
    rust::Slice<std::uint16_t> out_bf16) {
  if (m == 0u || n == 0u || k == 0u) return;
  if (x_bf16.size() < std::size_t(m) * k || out_bf16.size() < std::size_t(m) * n) {
    throw std::invalid_argument("oxil_metal_gguf_eval_linear_bf16: slice too small");
  }
  @autoreleasepool {
    id<MTLDevice> dev = OxilContext::instance().device();
    const std::size_t xb = std::size_t(m) * k * 2u;
    const std::size_t yb = std::size_t(m) * n * 2u;
    id<MTLBuffer> bx = [dev newBufferWithBytes:x_bf16.data()
                                        length:std::max<std::size_t>(xb, 256u)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:std::max<std::size_t>(yb, 256u)
                                        options:MTLResourceStorageModeShared];
    if (!bx || !by) throw std::runtime_error("oxil_metal_gguf_eval_linear_bf16: buffer alloc failed");
    OxilCommandStream s(/*prefer_metal4=*/false);
    OxilArena arena(dev, 4096ULL, 4096ULL);
    DFlashLinearDesc lin{};
    lin.kind = 6u;
    lin.w_buf = w_buf;
    lin.w_off = w_off;
    lin.out_features = n;
    lin.in_features = k;
    lin.code_id = ggml_type;
    s.begin();
    encode_q4_ggml_linear(s, arena, lin, OxilArena::wrap(bx, 0u, xb), OxilArena::wrap(by, 0u, yb), m, false, false);
    s.commit_and_wait();
    std::memcpy(out_bf16.data(), by.contents, yb);
  }
}

}  // namespace oxil::metal
