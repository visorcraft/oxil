#include "bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kInklingHeader = R"(
using namespace metal;
)";

const std::string kShortConvSrc = R"(
  const int L = x_shape[1];
  const int C = x_shape[2];
  const int P = K - 1;
  const uint c = thread_position_in_grid.x;
  const uint y = thread_position_in_grid.y;
  const uint b = thread_position_in_grid.z;
  if (int(c) >= C || int(b) >= x_shape[0] || int(y) >= L + P) return;
  if (int(y) < P) {
    const int row = L + int(y);
    const float v = row < P
        ? state[(size_t(b) * P + row) * C + c]
        : float(x[(size_t(b) * L + (row - P)) * C + c]);
    nstate[(size_t(b) * P + y) * C + c] = v;
    return;
  }
  const int t = int(y) - P;
  float acc = 0.0f;
  for (int j = 0; j < K; ++j) {
    const int row = t + j;
    const float xv = row < P
        ? state[(size_t(b) * P + row) * C + c]
        : float(x[(size_t(b) * L + (row - P)) * C + c]);
    const float wv = float(w[size_t(c) * K + j]);
    acc += wv * xv;
  }
  const float conv = float(W(acc));
  const float own = float(x[(size_t(b) * L + t) * C + c]);
  const float o = (conv + own) * scale;
  float v = float(T(o));
  if (HAS_RES) {
    v = float(residual[(size_t(b) * L + t) * C + c]) + v;
  }
  out[(size_t(b) * L + t) * C + c] = O(v);
)";

const std::string kDynamicConvSrc = R"(
  const int L = x_shape[1];
  const int C = x_shape[2];
  const int P = K - 1;
  const uint c = thread_position_in_grid.x;
  const uint y = thread_position_in_grid.y;
  const uint b = thread_position_in_grid.z;
  if (int(c) >= C || int(b) >= x_shape[0] || int(y) >= L + P) return;
  if (int(y) < P) {
    const int row = L + int(y);
    const float v = row < P
        ? state[(size_t(b) * P + row) * C + c]
        : float(x[(size_t(b) * L + (row - P)) * C + c]);
    nstate[(size_t(b) * P + y) * C + c] = v;
    return;
  }
  const int t = int(y) - P;
  const int head_dim = C / H;
  const int head = int(c) / head_dim;
  float acc = 0.0f;
  for (int lag = 0; lag < K; ++lag) {
    const int row = t + (K - 1 - lag);
    const float xv = row < P
        ? state[(size_t(b) * P + row) * C + c]
        : float(x[(size_t(b) * L + (row - P)) * C + c]);
    const float static_tap = float(static_w[size_t(lag) * C + c]);
    const float dyn_tap =
        float(dyn[((size_t(b) * L + t) * H + head) * K + lag]);
    acc += xv * (static_tap + dyn_tap);
  }
  const float xf = float(x[(size_t(b) * L + t) * C + c]);
  const float o = (acc + xf) * scale;
  out[(size_t(b) * L + t) * C + c] = O(float(T(o)));
)";

const std::string kL2ClipSrc = R"(
  const int rows = int(x_shape[0]) * int(x_shape[1]) * int(x_shape[2]);
  const uint row = threadgroup_position_in_grid.x;
  if (int(row) >= rows) return;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  float xv = 0.0f;
  if (int(tid) < D) {
    xv = float(x[size_t(row) * D + tid]);
    if (HAS_SCALE) {
      xv *= float(scale[(row % H) * D + tid]);
    }
  }
  float sum = simd_sum(xv * xv);
  threadgroup float red[TG / 32];
  if (lane == 0) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < TG / 32; ++i) total += red[i];
  const float norm = metal::sqrt(total);
  const float ratio = metal::min(threshold / (norm + 1e-6f), 1.0f);
  if (int(tid) < D) {
    out[size_t(row) * D + tid] = T(xv * ratio);
  }
)";

const std::string kSoftcappedSwiGLUSrc = R"(
  const int total = int(gate_shape[0]) * int(gate_shape[1]) * int(gate_shape[2]) * int(gate_shape[3]);
  const uint idx = thread_position_in_grid.x;
  if (int(idx) >= total) return;
  const float g = float(gate[idx]);
  const float u = float(up[idx]);
  const float gc = gcap;
  const float uc = ucap;
  const float gate_capped = metal::precise::tanh(g / gc) * gc;
  const float sig = 1.0f / (1.0f + metal::exp(-g));
  const float up_capped = metal::precise::tanh(u / uc) * uc;
  const float outv = (gate_capped * sig) * up_capped;
  out[idx] = T(outv);
)";

const std::string kAttnResMixSrc = R"(
  constexpr uint TG = 128;
  constexpr uint NSG = TG / 32;
  constexpr int MAX_NB = 8;
  constexpr int MAX_Q = 4;
  const int N = blocks_shape[0];
  const int L = partial_shape[0];
  const int H = partial_shape[1];
  const int Q = query_shape[0];
  const int NB = N + 1;
  const uint row = threadgroup_position_in_grid.x;
  if (int(row) >= L) return;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const float scale = 1.0f / metal::sqrt(float(H));
  float acc[MAX_NB * MAX_Q];
  for (int i = 0; i < MAX_NB * MAX_Q; ++i) acc[i] = 0.0f;
  for (int d = int(tid); d < H; d += int(TG)) {
    float vals[MAX_NB];
    for (int n = 0; n < N; ++n) {
      vals[n] = float(blocks[(size_t(n) * L + row) * H + d]);
    }
    vals[N] = float(partial[row * H + d]);
    for (int q = 0; q < Q; ++q) {
      const float qv = float(query[q * H + d]);
      for (int n = 0; n < NB; ++n) {
        acc[n * Q + q] += vals[n] * qv;
      }
    }
  }
  threadgroup float red[MAX_NB * MAX_Q][NSG];
  for (int i = 0; i < MAX_NB * MAX_Q; ++i) {
    const float v = simd_sum(acc[i]);
    if (lane == 0) red[i][sg] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float weights[MAX_NB * MAX_Q];
  if (tid == 0) {
    for (int q = 0; q < Q; ++q) {
      float m = -INFINITY;
      for (int n = 0; n < NB; ++n) {
        float t = 0.0f;
        for (uint s = 0; s < NSG; ++s) t += red[n * Q + q][s];
        m = metal::max(m, t * scale);
      }
      float z = 0.0f;
      for (int n = 0; n < NB; ++n) {
        float t = 0.0f;
        for (uint s = 0; s < NSG; ++s) t += red[n * Q + q][s];
        const float e = metal::exp(t * scale - m);
        weights[n * Q + q] = e;
        z += e;
      }
      for (int n = 0; n < NB; ++n) weights[n * Q + q] /= z;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int d = int(tid); d < H; d += int(TG)) {
    float vals[MAX_NB];
    for (int n = 0; n < N; ++n) {
      vals[n] = float(blocks[(size_t(n) * L + row) * H + d]);
    }
    vals[N] = float(partial[row * H + d]);
    for (int q = 0; q < Q; ++q) {
      float o = 0.0f;
      for (int n = 0; n < NB; ++n) o += weights[n * Q + q] * vals[n];
      out[(size_t(row) * Q + q) * H + d] = o;
    }
  }
)";

const std::string kBandedMaskSrc = R"(
  const int B = rel_shape[0];
  const int LQ = rel_shape[1];
  const int H = rel_shape[2];
  const int S = kshape_shape[2];
  const uint j = thread_position_in_grid.x;
  const uint i = thread_position_in_grid.y;
  const uint bh = thread_position_in_grid.z;
  if (int(i) >= LQ || int(j) >= S || int(bh) >= B * H) return;
  const int b = int(bh) / H;
  const int h = int(bh) % H;
  const int dist = (int(i) + (S - LQ)) - int(j);
  T val;
  if (dist < 0) {
    val = T(-1e30f);
  } else if (SLIDING > 0 && dist >= SLIDING) {
    val = T(-1e30f);
  } else if (dist < REL_EXTENT) {
    float acc = 0.0f;
    const size_t rbase = ((size_t(b) * LQ + i) * H + h) * D_REL;
    for (int d = 0; d < D_REL; ++d) {
      acc += float(rel[rbase + d]) * float(proj[size_t(d) * REL_EXTENT + dist]);
    }
    val = T(acc);
  } else {
    val = T(0);
  }
  out[((size_t(b) * H + h) * LQ + i) * S + j] = val;
)";

const std::string kMixInputsSrc = R"(
  constexpr uint TG = 256;
  constexpr uint NSG = TG / 32;
  const int rows = int(x_shape[0]) * int(x_shape[1]);
  const int H = int(x_shape[2]);
  const uint row = threadgroup_position_in_grid.x;
  if (int(row) >= rows) return;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  float sx = 0.0f;
  float sm = 0.0f;
  for (int d = int(tid); d < H; d += int(TG)) {
    const float xv = float(x[size_t(row) * H + d]);
    const float mv = float(message[size_t(row) * H + d]);
    sx += xv * xv;
    sm += mv * mv;
  }
  const float rsx = simd_sum(sx);
  const float rsm = simd_sum(sm);
  threadgroup float redx[NSG];
  threadgroup float redm[NSG];
  if (lane == 0) {
    redx[sg] = rsx;
    redm[sg] = rsm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tx = 0.0f;
  float tm = 0.0f;
  for (uint i = 0; i < NSG; ++i) {
    tx += redx[i];
    tm += redm[i];
  }
  const float invx = metal::rsqrt(tx / float(H) + eps);
  const float invm = metal::rsqrt(tm / float(H) + eps);
  for (int d = int(tid); d < H; d += int(TG)) {
    const float xv = float(x[size_t(row) * H + d]) * invx;
    const float mv = float(message[size_t(row) * H + d]) * invm;
    out[size_t(row) * 2 * H + d] = O(xv);
    out[size_t(row) * 2 * H + H + d] = O(mv);
  }
)";

const std::string kMixBlendSrc = R"(
  constexpr uint TG = 256;
  constexpr uint NSG = TG / 32;
  const int rows = int(gates_shape[0]) * int(gates_shape[1]);
  const int H = HD;
  const uint row = threadgroup_position_in_grid.x;
  if (int(row) >= rows) return;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  threadgroup float tmp[HD];
  float sy = 0.0f;
  for (int d = int(tid); d < H; d += int(TG)) {
    const float gain = metal::precise::tanh(float(gates[size_t(row) * 2 * H + d]));
    const float forget = metal::precise::tanh(float(gates[size_t(row) * 2 * H + H + d]));
    const float y = (1.0f - forget) * float(x[size_t(row) * H + d]) +
                    gain * float(message[size_t(row) * H + d]);
    const float yt = float(T(y));
    tmp[d] = yt;
    sy += yt * yt;
  }
  const float rsy = simd_sum(sy);
  threadgroup float red[NSG];
  if (lane == 0) red[sg] = rsy;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < NSG; ++i) total += red[i];
  const float inv = metal::rsqrt(total / float(HD) + eps);
  for (int d = int(tid); d < H; d += int(TG)) {
    out[size_t(row) * H + d] = O(tmp[d] * inv * float(norm_weight[d]));
  }
)";

int round_up(int a, int m) {
  return ((a + m - 1) / m) * m;
}

}  // namespace

std::unique_ptr<MlxArrayPair> op_inkling_short_conv(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& state,
    const MlxArray& residual,
    bool has_residual,
    float scale,
    const MlxArray& out_dtype_ref) {
  if (x.inner.ndim() != 3 || w.inner.ndim() != 3 || state.inner.ndim() != 3) {
    throw std::invalid_argument("op_inkling_short_conv expects 3D x/w/state");
  }
  const int b = x.inner.shape(0);
  const int l = x.inner.shape(1);
  const int c = x.inner.shape(2);
  const int k = w.inner.shape(1);
  if (c <= 0 || l <= 0 || k <= 0 || w.inner.shape(0) != c) {
    throw std::invalid_argument("op_inkling_short_conv invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_short_conv",
      {"x", "w", "state", "residual", "scale"},
      {"out", "nstate"},
      kShortConvSrc,
      kInklingHeader,
      false);
  mx::Dtype t = x.inner.dtype();
  mx::Dtype wdt = w.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  mx::Dtype rdt = residual.inner.dtype();
  mx::array scale_arr(scale, mx::float32);
  auto outs = kernel(
      {mx::contiguous(x.inner),
       mx::contiguous(w.inner),
       mx::contiguous(state.inner),
       mx::contiguous(residual.inner),
       scale_arr},
      {mx::Shape{b, l, c}, mx::Shape{b, k - 1, c}},
      {odt, mx::float32},
      {c, l + k - 1, b},
      {std::min(c, 256), 1, 1},
      {{"T", t},
       {"W", wdt},
       {"O", odt},
       {"R", rdt},
       {"K", k},
       {"HAS_RES", has_residual}},
      std::nullopt,
      false,
      {});
  auto out = std::make_unique<MlxArrayPair>();
  out->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  return out;
}

std::unique_ptr<MlxArrayPair> op_inkling_dynamic_conv(
    const MlxArray& x,
    const MlxArray& dynamic,
    const MlxArray& static_w,
    const MlxArray& state,
    std::int32_t heads,
    float scale,
    const MlxArray& out_dtype_ref) {
  if (x.inner.ndim() != 3 || dynamic.inner.ndim() != 3 || static_w.inner.ndim() != 2 ||
      state.inner.ndim() != 3) {
    throw std::invalid_argument("op_inkling_dynamic_conv expects [B,L,C], [B,L,H*K], [K,C], [B,K-1,C]");
  }
  const int b = x.inner.shape(0);
  const int l = x.inner.shape(1);
  const int c = x.inner.shape(2);
  const int k = static_w.inner.shape(0);
  if (c <= 0 || l <= 0 || k <= 0 || heads <= 0 || c % heads != 0 ||
      static_w.inner.shape(1) != c || dynamic.inner.shape(2) != heads * k) {
    throw std::invalid_argument("op_inkling_dynamic_conv invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_dynamic_conv",
      {"x", "dyn", "static_w", "state", "scale"},
      {"out", "nstate"},
      kDynamicConvSrc,
      kInklingHeader,
      false);
  mx::Dtype t = x.inner.dtype();
  mx::Dtype wdt = static_w.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  mx::array scale_arr(scale, mx::float32);
  auto outs = kernel(
      {mx::contiguous(x.inner),
       mx::contiguous(dynamic.inner),
       mx::contiguous(static_w.inner),
       mx::contiguous(state.inner),
       scale_arr},
      {mx::Shape{b, l, c}, mx::Shape{b, k - 1, c}},
      {odt, mx::float32},
      {c, l + k - 1, b},
      {std::min(c, 256), 1, 1},
      {{"T", t}, {"W", wdt}, {"O", odt}, {"K", k}, {"H", heads}},
      std::nullopt,
      false,
      {});
  auto out = std::make_unique<MlxArrayPair>();
  out->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  return out;
}

std::unique_ptr<MlxArray> op_inkling_l2_clip(
    const MlxArray& x,
    const MlxArray& scale,
    bool has_scale,
    float threshold,
    std::int32_t heads) {
  if (x.inner.ndim() != 4) {
    throw std::invalid_argument("op_inkling_l2_clip expects 4D x");
  }
  const int d = x.inner.shape(3);
  if (d <= 0 || d > 128 || heads <= 0) {
    throw std::invalid_argument("op_inkling_l2_clip expects D <= 128 and heads > 0");
  }
  const int rows = x.inner.shape(0) * x.inner.shape(1) * x.inner.shape(2);
  const int tg = d <= 32 ? 32 : 128;
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_l2_clip",
      {"x", "scale", "threshold"},
      {"out"},
      kL2ClipSrc);
  mx::Dtype t = x.inner.dtype();
  mx::Dtype sdt = scale.inner.dtype();
  mx::array th(threshold, mx::float32);
  auto outs = kernel(
      {mx::contiguous(x.inner), mx::contiguous(scale.inner), th},
      {x.inner.shape()},
      {t},
      {rows * tg, 1, 1},
      {tg, 1, 1},
      {{"T", t},
       {"S", sdt},
       {"D", d},
       {"H", heads},
       {"HAS_SCALE", has_scale},
       {"TG", tg}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_inkling_softcapped_swiglu(
    const MlxArray& gate,
    const MlxArray& up,
    float gate_cap,
    float up_cap) {
  if (gate.inner.ndim() != 4 || up.inner.shape() != gate.inner.shape()) {
    throw std::invalid_argument("op_inkling_softcapped_swiglu expects matching 4D gate/up");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_softcapped_swiglu",
      {"gate", "up", "gcap", "ucap"},
      {"out"},
      kSoftcappedSwiGLUSrc);
  const int total = gate.inner.shape(0) * gate.inner.shape(1) * gate.inner.shape(2) *
                    gate.inner.shape(3);
  mx::Dtype t = gate.inner.dtype();
  mx::array gc(gate_cap, mx::float32);
  mx::array uc(up_cap, mx::float32);
  const int grid = round_up(total, 256);
  auto outs = kernel(
      {mx::contiguous(gate.inner), mx::contiguous(up.inner), gc, uc},
      {gate.inner.shape()},
      {t},
      {grid, 1, 1},
      {256, 1, 1},
      {{"T", t}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_inkling_attn_res_mix(
    const MlxArray& blocks,
    const MlxArray& partial,
    const MlxArray& query) {
  if (blocks.inner.ndim() != 3 || partial.inner.ndim() != 2 || query.inner.ndim() != 2) {
    throw std::invalid_argument("op_inkling_attn_res_mix expects [N,L,H], [L,H], [Q,H]");
  }
  const int n = blocks.inner.shape(0);
  const int l = partial.inner.shape(0);
  const int h = partial.inner.shape(1);
  const int q = query.inner.shape(0);
  if (n + 1 > 8 || q > 4 || h <= 0 || l <= 0 || blocks.inner.shape(1) != l ||
      blocks.inner.shape(2) != h || query.inner.shape(1) != h) {
    throw std::invalid_argument("op_inkling_attn_res_mix invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_attn_res_mix",
      {"blocks", "partial", "query"},
      {"out"},
      kAttnResMixSrc);
  auto outs = kernel(
      {mx::contiguous(blocks.inner), mx::contiguous(partial.inner), mx::contiguous(query.inner)},
      {mx::Shape{1, l, q, h}},
      {mx::float32},
      {l * 128, 1, 1},
      {128, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_inkling_banded_mask(
    const MlxArray& rel,
    const MlxArray& proj,
    const MlxArray& shape_ref,
    std::int32_t sliding,
    std::int32_t rel_extent) {
  if (rel.inner.ndim() != 4 || proj.inner.ndim() != 2 || shape_ref.inner.ndim() != 4) {
    throw std::invalid_argument("op_inkling_banded_mask expects rel [B,L,H,D], proj [D,R]");
  }
  const int b = rel.inner.shape(0);
  const int lq = rel.inner.shape(1);
  const int h = rel.inner.shape(2);
  const int d = rel.inner.shape(3);
  const int s = shape_ref.inner.shape(2);
  if (proj.inner.shape(0) != d || proj.inner.shape(1) != rel_extent) {
    throw std::invalid_argument("op_inkling_banded_mask proj shape mismatch");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_banded_mask",
      {"rel", "proj", "kshape"},
      {"out"},
      kBandedMaskSrc,
      "",
      false);
  mx::Dtype t = rel.inner.dtype();
  auto outs = kernel(
      {mx::contiguous(rel.inner), mx::contiguous(proj.inner), shape_ref.inner},
      {mx::Shape{b, h, lq, s}},
      {t},
      {round_up(s, 8), round_up(lq, 8), b * h},
      {8, 8, 1},
      {{"T", t}, {"D_REL", d}, {"REL_EXTENT", rel_extent}, {"SLIDING", sliding}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_sdpa_additive_sinks(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray& mask,
    const MlxArray& sinks) {
  return std::make_unique<MlxArray>(mx::fast::scaled_dot_product_attention(
      q.inner,
      k.inner,
      v.inner,
      scale,
      -1,
      "",
      mask.inner,
      sinks.inner));
}

std::unique_ptr<MlxArray> op_inkling_mix_inputs(
    const MlxArray& x,
    const MlxArray& message,
    const MlxArray& out_dtype_ref,
    float eps) {
  if (x.inner.ndim() != 3 || message.inner.ndim() != 3 || x.inner.shape() != message.inner.shape()) {
    throw std::invalid_argument("op_inkling_mix_inputs expects matching 3D x/message");
  }
  const int b = x.inner.shape(0);
  const int l = x.inner.shape(1);
  const int h = x.inner.shape(2);
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_mix_inputs",
      {"x", "message", "eps"},
      {"out"},
      kMixInputsSrc,
      kInklingHeader,
      false);
  mx::Dtype t = x.inner.dtype();
  mx::Dtype mdt = message.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  mx::array eps_arr(eps, mx::float32);
  auto outs = kernel(
      {mx::contiguous(x.inner), mx::contiguous(message.inner), eps_arr},
      {mx::Shape{b, l, 2 * h}},
      {odt},
      {(b * l) * 256, 1, 1},
      {256, 1, 1},
      {{"T", t}, {"M", mdt}, {"O", odt}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_inkling_mix_blend(
    const MlxArray& gates,
    const MlxArray& x,
    const MlxArray& message,
    const MlxArray& norm_weight,
    float eps,
    const MlxArray& out_dtype_ref) {
  if (gates.inner.ndim() != 3 || x.inner.ndim() != 3 || message.inner.ndim() != 3 ||
      norm_weight.inner.ndim() != 1) {
    throw std::invalid_argument("op_inkling_mix_blend expects [B,L,2H], [B,L,H], [H]");
  }
  const int b = x.inner.shape(0);
  const int l = x.inner.shape(1);
  const int h = x.inner.shape(2);
  if (gates.inner.shape(0) != b || gates.inner.shape(1) != l || gates.inner.shape(2) != 2 * h ||
      message.inner.shape() != x.inner.shape() || norm_weight.inner.shape(0) != h) {
    throw std::invalid_argument("op_inkling_mix_blend shape mismatch");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_mix_blend",
      {"gates", "x", "message", "norm_weight", "eps"},
      {"out"},
      kMixBlendSrc,
      kInklingHeader,
      false);
  mx::Dtype gdt = gates.inner.dtype();
  mx::Dtype t = x.inner.dtype();
  mx::Dtype mdt = message.inner.dtype();
  mx::Dtype wdt = norm_weight.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  mx::array eps_arr(eps, mx::float32);
  auto outs = kernel(
      {mx::contiguous(gates.inner),
       mx::contiguous(x.inner),
       mx::contiguous(message.inner),
       mx::contiguous(norm_weight.inner),
       eps_arr},
      {x.inner.shape()},
      {odt},
      {(b * l) * 256, 1, 1},
      {256, 1, 1},
      {{"G", gdt}, {"T", t}, {"M", mdt}, {"W", wdt}, {"O", odt}, {"HD", h}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

}  // namespace oxil::bridge
