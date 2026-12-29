#include "bridge.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <map>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kLoopDownSrc = R"(
  const int r = threadgroup_position_in_grid.x;
  const int row = threadgroup_position_in_grid.y;
  const int tid = thread_position_in_threadgroup.x;
  const int lane = thread_index_in_simdgroup;
  const int sg = tid / 32;
  constexpr int STEPS = (H + 127) / 128;
  float xv[STEPS];
  float mv[STEPS];
  float ax = 0.0f;
  float am = 0.0f;
  for (int s = 0; s < STEPS; ++s) {
    const int d = tid + s * 128;
    if (d < H) {
      const float xw = float(x[row * H + d]);
      const float mw = float(message[row * H + d]);
      xv[s] = xw;
      mv[s] = mw;
      ax = metal::fma(xw, xw, ax);
      am = metal::fma(mw, mw, am);
    } else {
      xv[s] = 0.0f;
      mv[s] = 0.0f;
    }
  }
  const float sx = simd_sum(ax);
  const float sm = simd_sum(am);
  threadgroup float redx[4];
  threadgroup float redm[4];
  if (lane == 0) {
    redx[sg] = sx;
    redm[sg] = sm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float invx = metal::rsqrt((redx[0] + redx[1] + redx[2] + redx[3]) / float(H) + eps);
  const float invm = metal::rsqrt((redm[0] + redm[1] + redm[2] + redm[3]) / float(H) + eps);
  float acc = 0.0f;
  const int base = r * 2 * H;
  for (int s = 0; s < STEPS; ++s) {
    const int d = tid + s * 128;
    if (d < H) {
      const float xb = float(bfloat16_t(xv[s] * invx));
      const float mb = float(bfloat16_t(mv[s] * invm));
      acc = metal::fma(xb, float(down[base + d]), acc);
      acc = metal::fma(mb, float(down[base + H + d]), acc);
    }
  }
  const float sa = simd_sum(acc);
  threadgroup float reda[4];
  if (lane == 0) reda[sg] = sa;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    const float total = reda[0] + reda[1] + reda[2] + reda[3];
    out[row * R + r] = float(bfloat16_t(total));
  }
)";

const std::string kLoopGatesBlendSrc = R"(
  const int row = threadgroup_position_in_grid.x;
  const int tid = thread_position_in_threadgroup.x;
  const int lane = thread_index_in_simdgroup;
  const int sg = tid / 32;
  threadgroup float tmp[H];
  float sy = 0.0f;
  for (int d = tid; d < H; d += 256) {
    float ag = 0.0f;
    float af = 0.0f;
    const int lrow = row * R;
    for (int r = 0; r < R; ++r) {
      const float lv = float(low[lrow + r]);
      ag = metal::fma(lv, float(fg[d * R + r]), ag);
      af = metal::fma(lv, float(fg[(H + d) * R + r]), af);
    }
    const float gain = metal::precise::tanh(ag);
    const float forget = metal::precise::tanh(af);
    const float y = (1.0f - forget) * float(x[row * H + d]) +
                    gain * float(message[row * H + d]);
    const float yt = float(T(y));
    tmp[d] = yt;
    sy = metal::fma(yt, yt, sy);
  }
  const float rsy = simd_sum(sy);
  threadgroup float red[8];
  if (lane == 0) red[sg] = rsy;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (int i = 0; i < 8; ++i) total += red[i];
  const float inv = metal::rsqrt(total / float(H) + eps);
  for (int d = tid; d < H; d += 256) {
    out[row * H + d] = O(tmp[d] * inv * float(norm_weight[d]));
  }
)";

const std::string kOutputGateSrc = R"(
  const int total = int(gate_shape[0]) * int(gate_shape[1]) * int(gate_shape[2]);
  const int idx = int(thread_position_in_grid.x);
  if (idx >= total) return;
  const int H = int(out_shape[1]);
  const int LQ = int(out_shape[2]);
  const int D = int(out_shape[3]);
  const int dq = H * D;
  const int b = idx / (LQ * dq);
  const int rem = idx % (LQ * dq);
  const int l = rem / dq;
  const int d = rem % dq;
  const int h = d / D;
  const int dh = d % D;
  const int out_idx = ((b * H + h) * LQ + l) * D + dh;
  const float g = float(gate[idx]);
  const float y = float(out[out_idx]) / (1.0f + metal::exp(-g));
  outg[idx] = O(y);
)";

const std::string kRouterSrc = R"(
  const int row = threadgroup_position_in_grid.x;
  const int lane = thread_index_in_simdgroup;
  constexpr int PER = E / 32;
  float sc[PER];
  float key[PER];
  for (int j = 0; j < PER; ++j) {
    const int e = lane + 32 * j;
    const float s = 1.0f / (1.0f + metal::exp(-float(logits[row * E + e])));
    sc[j] = s;
    key[j] = s + float(bias[e]);
  }
  float picked[K];
  uint chosen[K];
  float total = 0.0f;
  for (int k = 0; k < K; ++k) {
    float best = -INFINITY;
    int bj = 0;
    for (int j = 0; j < PER; ++j) {
      if (key[j] > best) {
        best = key[j];
        bj = j;
      }
    }
    const float top = simd_max(best);
    const uint mine = (best == top) ? uint(lane + 32 * bj) : 0xFFFFFFFFu;
    const uint win = simd_min(mine);
    float s = (lane == int(win % 32)) ? sc[win / 32] : 0.0f;
    s = simd_sum(s);
    if (lane == int(win % 32)) key[win / 32] = -INFINITY;
    picked[k] = s;
    chosen[k] = win;
    total += s;
  }
  if (lane == 0) {
    const float norm = route_scale / (total + 1e-20f);
    for (int k = 0; k < K; ++k) {
      inds[row * K + k] = chosen[k];
      weights[row * K + k] = picked[k] * norm;
    }
  }
)";

const std::string kMoeSwigluSrc = R"(
  const int total = int(gate_up_shape[0]) * int(gate_up_shape[1]) * int(gate_up_shape[2]) * int(gate_up_shape[3]) / 2;
  const int idx = int(thread_position_in_grid.x);
  if (idx >= total) return;
  const int row = idx / INTER;
  const int j = idx % INTER;
  const float scale = HAS_GS
      ? float(global_scale[indices[row]]) * (1.0f / 2688.0f)
      : 1.0f;
  const int base = row * 2 * INTER + 2 * j;
  const float g = float(gate_up[base]) * scale;
  const float u = float(gate_up[base + 1]) * scale;
  const float gate_capped = metal::precise::tanh(g / gate_cap) * gate_cap;
  const float sig = 1.0f / (1.0f + metal::exp(-g));
  const float up_capped = metal::precise::tanh(u / up_cap) * up_cap;
  out[idx] = O((gate_capped * sig) * up_capped);
)";

const std::string kMoeShortConvSrc = R"(
  constexpr int P = K - 1;
  const int c = thread_position_in_grid.x;
  const int y = thread_position_in_grid.y;
  const int C = int(z_shape[3]);
  if (c >= C) return;
  float xb = 0.0f;
  if (y >= P - 1) {
    float acc = 0.0f;
    for (int e = 0; e < KE; ++e) {
      float sc = float(weights[e]);
      if (HAS_GS) sc *= float(down_gs[indices[e]]) * (1.0f / 2688.0f);
      acc += float(z[e * C + c]) * sc;
    }
    xb = float(T(acc));
  }
  if (y < P) {
    float v;
    if (y == P - 1) {
      v = xb;
    } else {
      v = float(state[(y + 1) * C + c]);
    }
    nstate[y * C + c] = v;
    return;
  }
  // Output token (decode L=1).
  float acc = 0.0f;
  for (int j = 0; j < K; ++j) {
    float tap;
    if (j < P) {
      tap = float(state[j * C + c]);
    } else {
      tap = xb;
    }
    acc = metal::fma(float(w[c * K + j]), tap, acc);
  }
  const float conv = float(W(acc));
  const float res = conv + xb;
  const float o = res * scale;
  float v = float(T(o));
  v = float(residual[c]) + v;
  out[c] = O(v);
)";

const std::string kMixDown3Src = R"(
  const int r = threadgroup_position_in_grid.x;
  const int row = threadgroup_position_in_grid.y;
  const int part = threadgroup_position_in_grid.z;
  const int tid = thread_position_in_threadgroup.x;
  const int lane = thread_index_in_simdgroup;
  const int sg = tid / 32;
  const int H = HD;
  const int R = RD;
  const int rows = int(mixed_shape[0]) * int(mixed_shape[1]);
  constexpr int STEPS = (HD + 127) / 128;
  const int x_part = (QX > 1) ? part : 0;
  const int xbase = (row * QX + x_part) * H;
  const int mbase = (row * 4 + part) * H;
  float xv[STEPS];
  float mv[STEPS];
  float ax = 0.0f;
  float am = 0.0f;
  for (int s = 0; s < STEPS; ++s) {
    const int d = tid + s * 128;
    if (d < H) {
      const float xw = float(mixed[xbase + d]);
      const float mw = float(messages[mbase + d]);
      xv[s] = xw;
      mv[s] = mw;
      ax = metal::fma(xw, xw, ax);
      am = metal::fma(mw, mw, am);
    } else {
      xv[s] = 0.0f;
      mv[s] = 0.0f;
    }
  }
  const float sx = simd_sum(ax);
  const float sm = simd_sum(am);
  threadgroup float redx[4];
  threadgroup float redm[4];
  if (lane == 0) {
    redx[sg] = sx;
    redm[sg] = sm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float invx = metal::rsqrt((redx[0] + redx[1] + redx[2] + redx[3]) / float(H) + eps);
  const float invm = metal::rsqrt((redm[0] + redm[1] + redm[2] + redm[3]) / float(H) + eps);
  float acc = 0.0f;
  const int base = (part * R + r) * 2 * H;
  for (int s = 0; s < STEPS; ++s) {
    const int d = tid + s * 128;
    if (d < H) {
      const float xb = float(bfloat16_t(xv[s] * invx));
      const float mb = float(bfloat16_t(mv[s] * invm));
      acc = metal::fma(xb, float(down[base + d]), acc);
      acc = metal::fma(mb, float(down[base + H + d]), acc);
    }
  }
  const float sa = simd_sum(acc);
  threadgroup float reda[4];
  if (lane == 0) reda[sg] = sa;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    const float total = reda[0] + reda[1] + reda[2] + reda[3];
    out[(part * rows + row) * R + r] = float(bfloat16_t(total));
  }
)";

}  // namespace

std::unique_ptr<MlxArray> op_inkling_loop_down(
    const MlxArray& x,
    const MlxArray& message,
    const MlxArray& down,
    float eps) {
  if (x.inner.ndim() != 3 || message.inner.ndim() != 3 || down.inner.ndim() != 2 ||
      x.inner.shape() != message.inner.shape()) {
    throw std::invalid_argument("op_inkling_loop_down expects x/message [B,L,H] and down [R,2H]");
  }
  const int b = x.inner.shape(0);
  const int l = x.inner.shape(1);
  const int h = x.inner.shape(2);
  const int r = down.inner.shape(0);
  if (down.inner.shape(1) != 2 * h || r <= 0 || h <= 0) {
    throw std::invalid_argument("op_inkling_loop_down invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_loop_down",
      {"x", "message", "down", "eps"},
      {"out"},
      kLoopDownSrc);
  mx::Dtype t = x.inner.dtype();
  mx::Dtype mdt = message.inner.dtype();
  mx::Dtype ddt = down.inner.dtype();
  mx::array eps_arr(eps, mx::float32);
  auto outs = kernel(
      {mx::contiguous(x.inner),
       mx::contiguous(message.inner),
       mx::contiguous(down.inner),
       eps_arr},
      {mx::Shape{b, l, r}},
      {mx::float32},
      {r * 128, b * l, 1},
      {128, 1, 1},
      {{"T", t}, {"M", mdt}, {"D", ddt}, {"H", h}, {"R", r}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_inkling_loop_gates_blend(
    const MlxArray& low,
    const MlxArray& x,
    const MlxArray& message,
    const MlxArray& fg,
    const MlxArray& norm_weight,
    float eps,
    const MlxArray& out_dtype_ref) {
  if (low.inner.ndim() != 3 || x.inner.ndim() != 3 || message.inner.ndim() != 3 ||
      fg.inner.ndim() != 2 || norm_weight.inner.ndim() != 1 ||
      x.inner.shape() != message.inner.shape()) {
    throw std::invalid_argument("op_inkling_loop_gates_blend invalid ranks");
  }
  const int b = x.inner.shape(0);
  const int l = x.inner.shape(1);
  const int h = x.inner.shape(2);
  const int r = low.inner.shape(2);
  if (low.inner.shape(0) != b || low.inner.shape(1) != l || fg.inner.shape(0) != 2 * h ||
      fg.inner.shape(1) != r || norm_weight.inner.shape(0) != h) {
    throw std::invalid_argument("op_inkling_loop_gates_blend invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_loop_gates_blend",
      {"low", "x", "message", "fg", "norm_weight", "eps"},
      {"out"},
      kLoopGatesBlendSrc);
  mx::Dtype gdt = low.inner.dtype();
  mx::Dtype t = x.inner.dtype();
  mx::Dtype mdt = message.inner.dtype();
  mx::Dtype fdt = fg.inner.dtype();
  mx::Dtype wdt = norm_weight.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  mx::array eps_arr(eps, mx::float32);
  auto outs = kernel(
      {mx::contiguous(low.inner),
       mx::contiguous(x.inner),
       mx::contiguous(message.inner),
       mx::contiguous(fg.inner),
       mx::contiguous(norm_weight.inner),
       eps_arr},
      {x.inner.shape()},
      {odt},
      {(b * l) * 256, 1, 1},
      {256, 1, 1},
      {{"G", gdt},
       {"T", t},
       {"M", mdt},
       {"F", fdt},
       {"W", wdt},
       {"O", odt},
       {"H", h},
       {"R", r}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_inkling_output_gate(
    const MlxArray& out,
    const MlxArray& gate,
    const MlxArray& out_dtype_ref) {
  if (out.inner.ndim() != 4 || gate.inner.ndim() != 3) {
    throw std::invalid_argument("op_inkling_output_gate expects out [B,H,L,D] and gate [B,L,H*D]");
  }
  const int b = out.inner.shape(0);
  const int h = out.inner.shape(1);
  const int l = out.inner.shape(2);
  const int d = out.inner.shape(3);
  if (gate.inner.shape(0) != b || gate.inner.shape(1) != l || gate.inner.shape(2) != h * d) {
    throw std::invalid_argument("op_inkling_output_gate shape mismatch");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_output_gate",
      {"out", "gate"},
      {"outg"},
      kOutputGateSrc);
  mx::Dtype t = out.inner.dtype();
  mx::Dtype gdt = gate.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  const int total = b * l * h * d;
  const int grid = ((total + 255) / 256) * 256;
  auto outs = kernel(
      {mx::contiguous(out.inner), mx::contiguous(gate.inner)},
      {gate.inner.shape()},
      {odt},
      {grid, 1, 1},
      {256, 1, 1},
      {{"T", t}, {"G", gdt}, {"O", odt}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArrayPair> op_inkling_route_topk(
    const MlxArray& logits,
    const MlxArray& bias,
    float route_scale,
    std::int32_t top_k) {
  if (logits.inner.ndim() != 2 || bias.inner.ndim() != 1) {
    throw std::invalid_argument("op_inkling_route_topk expects logits [N,E] and bias [E]");
  }
  const int rows = logits.inner.shape(0);
  const int experts = logits.inner.shape(1);
  const int k = static_cast<int>(top_k);
  if (bias.inner.shape(0) != experts || experts <= 0 || experts % 32 != 0 || k <= 0 ||
      k > experts) {
    throw std::invalid_argument("op_inkling_route_topk invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_route_topk",
      {"logits", "bias", "route_scale"},
      {"inds", "weights"},
      kRouterSrc);
  mx::array scale_arr(route_scale, mx::float32);
  auto outs = kernel(
      {mx::contiguous(logits.inner), mx::contiguous(bias.inner), scale_arr},
      {mx::Shape{rows, k}, mx::Shape{rows, k}},
      {mx::uint32, mx::float32},
      {rows * 32, 1, 1},
      {32, 1, 1},
      {{"E", experts}, {"K", k}},
      std::nullopt,
      false,
      {});
  auto out = std::make_unique<MlxArrayPair>();
  out->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  return out;
}

std::unique_ptr<MlxArray> op_inkling_moe_swiglu(
    const MlxArray& gate_up,
    const MlxArray& indices,
    const MlxArray& global_scale,
    float gate_cap,
    float up_cap,
    std::int32_t inter) {
  if (gate_up.inner.ndim() != 4) {
    throw std::invalid_argument("op_inkling_moe_swiglu expects 4D gate_up");
  }
  const int inter_i = static_cast<int>(inter);
  const int rows = gate_up.inner.shape(0) * gate_up.inner.shape(1) * gate_up.inner.shape(2);
  if (gate_up.inner.shape(3) != 2 * inter_i || inter_i <= 0) {
    throw std::invalid_argument("op_inkling_moe_swiglu invalid geometry");
  }
  const bool has_gs = global_scale.inner.ndim() == 1 && global_scale.inner.size() > 0;
  mx::Shape out_shape = gate_up.inner.shape();
  out_shape.back() = inter_i;
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_moe_swiglu",
      {"gate_up", "indices", "global_scale", "gate_cap", "up_cap"},
      {"out"},
      kMoeSwigluSrc);
  mx::Dtype gdt = gate_up.inner.dtype();
  mx::Dtype idt = indices.inner.dtype();
  mx::Dtype sdt = has_gs ? global_scale.inner.dtype() : gdt;
  mx::array gcap(gate_cap, mx::float32);
  mx::array ucap(up_cap, mx::float32);
  const int total = rows * inter_i;
  const int grid = ((total + 255) / 256) * 256;
  const mx::array& gs_ref = has_gs ? global_scale.inner : gate_up.inner;
  auto outs = kernel(
      {mx::contiguous(gate_up.inner),
       mx::contiguous(indices.inner),
       mx::contiguous(gs_ref),
       gcap,
       ucap},
      {out_shape},
      {gdt},
      {grid, 1, 1},
      {256, 1, 1},
      {{"G", gdt}, {"I", idt}, {"S", sdt}, {"O", gdt}, {"INTER", inter_i}, {"HAS_GS", has_gs}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArrayPair> op_inkling_moe_short_conv(
    const MlxArray& z,
    const MlxArray& weights,
    const MlxArray& indices,
    const MlxArray& down_global_scale,
    const MlxArray& w,
    const MlxArray& state,
    const MlxArray& residual,
    float scale,
    const MlxArray& out_dtype_ref) {
  if (z.inner.ndim() != 4 || weights.inner.ndim() != 2 || indices.inner.ndim() != 2 ||
      w.inner.ndim() != 3 || state.inner.ndim() != 3 || residual.inner.ndim() != 3) {
    throw std::invalid_argument("op_inkling_moe_short_conv invalid ranks");
  }
  const int ke = weights.inner.shape(1);
  const int c = z.inner.shape(3);
  const int kconv = w.inner.shape(1);
  if (z.inner.shape(0) != 1 || z.inner.shape(1) != ke || z.inner.shape(2) != 1 ||
      w.inner.shape(0) != c || state.inner.shape(0) != 1 || state.inner.shape(2) != c ||
      residual.inner.shape(0) != 1 || residual.inner.shape(1) != 1 || residual.inner.shape(2) != c) {
    throw std::invalid_argument("op_inkling_moe_short_conv invalid geometry");
  }
  const bool has_gs = down_global_scale.inner.ndim() == 1 && down_global_scale.inner.size() > 0;
  mx::Shape x_shape{1, 1, c};
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_moe_short_conv",
      {"z", "weights", "indices", "down_gs", "w", "state", "residual", "scale"},
      {"out", "nstate"},
      kMoeShortConvSrc);
  mx::Dtype xdt = z.inner.dtype();
  mx::Dtype wdt = w.inner.dtype();
  mx::Dtype sdt = state.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  mx::Dtype gdt = has_gs ? down_global_scale.inner.dtype() : xdt;
  mx::array scale_arr(scale, mx::float32);
  const mx::array& gs_ref = has_gs ? down_global_scale.inner : z.inner;
  auto outs = kernel(
      {mx::contiguous(z.inner),
       mx::contiguous(weights.inner),
       mx::contiguous(indices.inner),
       mx::contiguous(gs_ref),
       mx::contiguous(w.inner),
       mx::contiguous(state.inner),
       mx::contiguous(residual.inner),
       scale_arr},
      {mx::Shape{1, 1, c}, mx::Shape{1, kconv - 1, c}},
      {odt, mx::float32},
      {c, kconv, 1},
      {std::min(c, 256), 1, 1},
      {{"X", xdt},
       {"T", xdt},
       {"W", wdt},
       {"S", sdt},
       {"O", odt},
       {"G", gdt},
       {"K", kconv},
       {"KE", ke},
       {"HAS_GS", has_gs}},
      std::nullopt,
      false,
      {});
  auto out = std::make_unique<MlxArrayPair>();
  out->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  return out;
}

std::unique_ptr<MlxArray> op_inkling_mix_down3(
    const MlxArray& mixed,
    const MlxArray& messages,
    const MlxArray& down,
    float eps,
    std::int32_t qx) {
  if (mixed.inner.ndim() != 4 || messages.inner.ndim() != 4 || down.inner.ndim() != 3) {
    throw std::invalid_argument("op_inkling_mix_down3 invalid ranks");
  }
  const int b = mixed.inner.shape(0);
  const int l = mixed.inner.shape(1);
  const int q = mixed.inner.shape(2);
  const int h = mixed.inner.shape(3);
  const int r = down.inner.shape(1);
  if (b != 1 || q != static_cast<int>(qx) || messages.inner.shape(0) != b ||
      messages.inner.shape(1) != l || messages.inner.shape(2) != 4 ||
      messages.inner.shape(3) != h || down.inner.shape(0) != 3 ||
      down.inner.shape(2) != 2 * h) {
    throw std::invalid_argument("op_inkling_mix_down3 invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_mix_down3",
      {"mixed", "messages", "down", "eps"},
      {"out"},
      kMixDown3Src);
  mx::Dtype mdt = mixed.inner.dtype();
  mx::Dtype msgdt = messages.inner.dtype();
  mx::Dtype ddt = down.inner.dtype();
  mx::array eps_arr(eps, mx::float32);
  auto outs = kernel(
      {mx::contiguous(mixed.inner),
       mx::contiguous(messages.inner),
       mx::contiguous(down.inner),
       eps_arr},
      {mx::Shape{3, b, l, r}},
      {mx::float32},
      {r * 128, l, 3},
      {128, 1, 1},
      {{"M", mdt},
       {"MD", msgdt},
       {"D", ddt},
       {"HD", h},
       {"RD", r},
       {"QX", q}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}


}  // namespace oxil::bridge
