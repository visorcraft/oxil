#include "bridge.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const std::string kDecodeMaskSrc = R"(
  const int H = int(rel_shape[2]);
  const int D = int(rel_shape[3]);
  const int S = int(total_keys);
  const int RE = REL_EXTENT;
  const int total = H * S;
  const int idx = int(thread_position_in_grid.x);
  if (idx >= total) return;
  const int h = idx / S;
  const int j = idx % S;
  const int dist = S - 1 - j;
  float val = 0.0f;
  if (dist >= 0 && dist < RE) {
    for (int d = 0; d < D; ++d) {
      val += float(rel[h * D + d]) * float(proj[d * RE + dist]);
    }
  }
  out[h * S + j] = O(val);
)";

const std::string kQkvPostSrc = R"(
  constexpr int TG = 128;
  const int vec = threadgroup_position_in_grid.x;
  const int row = threadgroup_position_in_grid.y;
  const int tid = thread_position_in_threadgroup.x;
  const int lane = thread_index_in_simdgroup;
  const int sg = tid / 32;
  threadgroup float red[4];
  if (vec < NH) {
    const int h = vec;
    const int base = (row * NH + h) * D;
    float v = 0.0f;
    if (tid < D) {
      v = float(q[base + tid]) * float(q_scale[h * D + tid]);
    }
    const float s = simd_sum(v * v);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = red[0] + red[1] + red[2] + red[3];
    const float ratio = metal::min(qk_clip / (metal::sqrt(total) + 1e-6f), 1.0f);
    if (tid < D) qo[base + tid] = O(v * ratio);
  } else if (vec < NH + NKV) {
    const int h = vec - NH;
    const int base = (row * NKV + h) * D;
    float v = 0.0f;
    if (tid < D) v = float(k[base + tid]);
    const float s = simd_sum(v * v);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = red[0] + red[1] + red[2] + red[3];
    const float ratio = metal::min(qk_clip / (metal::sqrt(total) + 1e-6f), 1.0f);
    if (tid < D) ko[base + tid] = O(v * ratio);
  } else if (vec < NH + 2 * NKV) {
    const int h = vec - NH - NKV;
    const int base = (row * NKV + h) * D;
    float v = 0.0f;
    if (tid < D) v = float(v_in[base + tid]);
    const float s = simd_sum(v * v);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = red[0] + red[1] + red[2] + red[3];
    const float inv = metal::rsqrt(total / float(D) + eps);
    if (tid < D) vo[base + tid] = O(v * inv);
  } else {
    const int h = vec - NH - 2 * NKV;
    const int base = (row * NH + h) * DR;
    float v = 0.0f;
    if (tid < DR) {
      v = float(r[base + tid]) * float(r_scale[h * DR + tid]);
    }
    const float s = simd_sum(v * v);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = red[0] + red[1] + red[2] + red[3];
    const float ratio = metal::min(r_clip / (metal::sqrt(total) + 1e-6f), 1.0f);
    if (tid < DR) ro[base + tid] = O(v * ratio);
  }
)";

const std::string kCacheAppendSrc = R"(
  const int S_NEW = int(params[0]);
  const int COPY_OLD = int(params[1]);
  const int OLD_DROP = int(params[2]);
  const int NEW_DROP = int(params[3]);
  const int B = int(ok_shape[0]);
  const int H = int(ok_shape[1]);
  const int S_OLD = int(ok_shape[2]);
  const int D = int(ok_shape[3]);
  const int L = int(nk_shape[2]);
  const int vecs_per_row = D / 8;
  const int total = B * H * S_NEW * vecs_per_row;
  const int idx = int(thread_position_in_grid.x);
  if (idx >= total) return;
  const int b = idx / (H * S_NEW * vecs_per_row);
  const int rem = idx % (H * S_NEW * vecs_per_row);
  const int h = rem / (S_NEW * vecs_per_row);
  const int rem2 = rem % (S_NEW * vecs_per_row);
  const int s = rem2 / vecs_per_row;
  const int dv = rem2 % vecs_per_row;
  if (s < COPY_OLD) {
    const int old_row = OLD_DROP + s;
    const int in_vec = (((b * H + h) * S_OLD + old_row) * vecs_per_row) + dv;
    const device uint4* okp = (const device uint4*)ok;
    const device uint4* ovp = (const device uint4*)ov;
    ((device uint4*)outk)[idx] = okp[in_vec];
    ((device uint4*)outv)[idx] = ovp[in_vec];
  } else {
    const int new_row = NEW_DROP + (s - COPY_OLD);
    const int in_vec = (((b * H + h) * L + new_row) * vecs_per_row) + dv;
    const device uint4* nkp = (const device uint4*)nk;
    const device uint4* nvp = (const device uint4*)nv;
    ((device uint4*)outk)[idx] = nkp[in_vec];
    ((device uint4*)outv)[idx] = nvp[in_vec];
  }
)";

const std::string kMixGatesNSrc = R"(
  constexpr int COLS_PER_SG = 4;
  constexpr int R_WORDS = RD / 2;
  constexpr int R_STEPS = (RD / 2 + 31) / 32;
  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = tid / 32;
  const uint lane = thread_index_in_simdgroup;
  const int tile = threadgroup_position_in_grid.x;
  const int part = threadgroup_position_in_grid.y;
  const int row = threadgroup_position_in_grid.z;
  const int rows = int(low_shape[1]) * int(low_shape[2]);
  const int H = HD;
  const int h0 = (tile * 4 + int(sg)) * COLS_PER_SG;
  const device uint* gfp = (const device uint*)fg;
  const size_t fgpart = (size_t)part * 2 * H * R_WORDS;
  const device float* lowp = low + ((size_t)part * rows + row) * RD;
  for (int c = 0; c < COLS_PER_SG; ++c) {
    const int h = h0 + c;
    if (h >= H) break;
    const size_t gbase = fgpart + (size_t)h * R_WORDS;
    const size_t fbase = gbase + (size_t)H * R_WORDS;
    float gacc = 0.0f;
    float facc = 0.0f;
    for (int rs = 0; rs < R_STEPS; ++rs) {
      const int r_idx = rs * 32 + int(lane);
      if (r_idx >= R_WORDS) break;
      const float l0 = lowp[2 * r_idx];
      const float l1 = lowp[2 * r_idx + 1];
      const uint gw = gfp[gbase + r_idx];
      const uint fw = gfp[fbase + r_idx];
      gacc = metal::fma(l0, as_type<float>(gw << 16), gacc);
      gacc = metal::fma(l1, as_type<float>(gw & 0xFFFF0000u), gacc);
      facc = metal::fma(l0, as_type<float>(fw << 16), facc);
      facc = metal::fma(l1, as_type<float>(fw & 0xFFFF0000u), facc);
    }
    gacc = simd_sum(gacc);
    facc = simd_sum(facc);
    if (lane == 0) {
      const size_t base = ((size_t)part * rows + row) * 2 * H;
      gates[base + h] = gacc;
      gates[base + H + h] = facc;
    }
  }
)";

const std::string kMixOutNSrc = R"(
  const int row = threadgroup_position_in_grid.x;
  const int part = threadgroup_position_in_grid.y;
  const int tid = thread_position_in_threadgroup.x;
  const int lane = thread_index_in_simdgroup;
  const int sg = tid / 32;
  const int H = HD;
  const int rows = int(gates_shape[1]) * int(gates_shape[2]);
  const int x_part = (QX > 1) ? part : 0;
  const int xbase = (row * QX + x_part) * H;
  const int mbase = (row * 4 + M0 + part) * H;
  const int gbase = (part * rows + row) * 2 * H;
  const int nbase = part * H;
  const int obase = (part * rows + row) * H;
  threadgroup float tmp[HD];
  float sy = 0.0f;
  for (int d = tid; d < H; d += 256) {
    const float gain = metal::precise::tanh(float(gates[gbase + d]));
    const float forget = metal::precise::tanh(float(gates[gbase + H + d]));
    const float y = (1.0f - forget) * float(mixed[xbase + d]) +
                    gain * float(messages[mbase + d]);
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
    out[obase + d] = O(tmp[d] * inv * float(norms[nbase + d]));
  }
)";

}  // namespace

namespace {

std::string build_attn_res_src(int nb, int q, bool norm) {
  const int ns = nb + 1;
  std::string src;
  src += "constexpr int NS = " + std::to_string(ns) + ";\n";
  src += "constexpr int Q = " + std::to_string(q) + ";\n";
  src += R"(
  const int row = threadgroup_position_in_grid.x;
  const int tid = thread_position_in_threadgroup.x;
  const int lane = thread_index_in_simdgroup;
  const int sg = tid / 32;
  const int H = HD;
  const int base = row * H;
  threadgroup float ps[HD];
  threadgroup float local_sums[32];
  threadgroup float inv_mean[1];
  float pv[4];
  float ax = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const int h = tid * 4 + i;
    if (tid < TGR && h < H) {
      const float v = float(partial[base + h]);
      pv[i] = v;
      ps[h] = v;
      ax = metal::fma(v, v, ax);
    } else {
      pv[i] = 0.0f;
    }
  }
  {
    const float s = simd_sum(ax);
    if (sg == 0) local_sums[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) local_sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      const float t = simd_sum(local_sums[lane]);
      if (lane == 0) inv_mean[0] = metal::precise::rsqrt(t / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv = inv_mean[0];
  for (int i = 0; i < 4; ++i) {
    const int h = tid * 4 + i;
    if (tid < TGR && h < H) ps[h] = pv[i] * inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc[NS * Q];
  for (int i = 0; i < NS * Q; ++i) acc[i] = 0.0f;
  if (tid < 256) {
    for (int h = tid; h < H; h += 256) {
)";
  for (int i = 0; i < nb; ++i) {
    src += "      const float s" + std::to_string(i) + " = float(b" + std::to_string(i) + "[base + h]);\n";
  }
  src += "      const float s" + std::to_string(nb) + " = ps[h];\n";
  src += "      for (int qi = 0; qi < Q; ++qi) {\n        const float qv = float(query[qi * H + h]);\n";
  for (int i = 0; i < ns; ++i) {
    src += "        acc[" + std::to_string(i) + " * Q + qi] += s" + std::to_string(i) + " * qv;\n";
  }
  src += R"(
      }
    }
  }
  threadgroup float red2[NS * Q][8];
  for (int i = 0; i < NS * Q; ++i) {
    const float v = simd_sum(acc[i]);
    if (lane == 0 && sg < 8) red2[i][sg] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float wsh[NS * Q];
  if (tid == 0) {
    const float scale = 1.0f / metal::sqrt(float(H));
    for (int qi = 0; qi < Q; ++qi) {
      float m = -INFINITY;
      for (int n = 0; n < NS; ++n) {
        float t = 0.0f;
        for (int j = 0; j < 8; ++j) t += red2[n * Q + qi][j];
        wsh[n * Q + qi] = t * scale;
        m = metal::max(m, wsh[n * Q + qi]);
      }
      float z = 0.0f;
      for (int n = 0; n < NS; ++n) {
        wsh[n * Q + qi] = metal::exp(wsh[n * Q + qi] - m);
        z += wsh[n * Q + qi];
      }
      for (int n = 0; n < NS; ++n) wsh[n * Q + qi] /= z;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
)";
  if (norm) {
    src += R"(
  threadgroup float tmp[HD];
  float sy = 0.0f;
  for (int i = 0; i < 4; ++i) {
    const int h = tid * 4 + i;
    if (tid < TGR && h < H) {
)";
    for (int i = 0; i < nb; ++i) {
      src += "      const float s" + std::to_string(i) + " = float(b" + std::to_string(i) + "[base + h]);\n";
    }
    src += "      const float s" + std::to_string(nb) + " = ps[h];\n";
    src += "      float y = 0.0f;\n";
    for (int i = 0; i < ns; ++i) {
      src += "      y += wsh[" + std::to_string(i) + "] * s" + std::to_string(i) + ";\n";
    }
    src += R"(
      tmp[h] = y;
      sy = metal::fma(y, y, sy);
    }
  }
  {
    const float s = simd_sum(sy);
    if (sg == 0) local_sums[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) local_sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      const float t = simd_sum(local_sums[lane]);
      if (lane == 0) inv_mean[0] = metal::precise::rsqrt(t / float(H) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float inv2 = inv_mean[0];
  for (int i = 0; i < 4; ++i) {
    const int h = tid * 4 + i;
    if (tid < TGR && h < H) {
      out[row * H + h] = O(tmp[h] * inv2 * float(norm_w[h]));
    }
  }
)";
  } else {
    src += R"(
  for (int h = tid; h < H; h += THREADS) {
)";
    for (int i = 0; i < nb; ++i) {
      src += "    const float s" + std::to_string(i) + " = float(b" + std::to_string(i) + "[base + h]);\n";
    }
    src += "    const float s" + std::to_string(nb) + " = ps[h];\n";
    for (int qi = 0; qi < q; ++qi) {
      src += "    { float o = 0.0f;\n";
      for (int i = 0; i < ns; ++i) {
        src += "      o += wsh[" + std::to_string(i) + " * Q + " + std::to_string(qi) + "] * s" + std::to_string(i) + ";\n";
      }
      src += "      out[(row * Q + " + std::to_string(qi) + ") * H + h] = o; }\n";
    }
    src += "  }\n";
  }
  return src;
}

}  // namespace


std::unique_ptr<MlxArray> quad_take_first(MlxArrayQuad& quad) {
  return std::move(quad.first);
}
std::unique_ptr<MlxArray> quad_take_second(MlxArrayQuad& quad) {
  return std::move(quad.second);
}
std::unique_ptr<MlxArray> quad_take_third(MlxArrayQuad& quad) {
  return std::move(quad.third);
}
std::unique_ptr<MlxArray> quad_take_fourth(MlxArrayQuad& quad) {
  return std::move(quad.fourth);
}

std::unique_ptr<MlxArray> op_inkling_decode_mask(
    const MlxArray& rel,
    const MlxArray& proj,
    std::int32_t total_keys,
    std::int32_t rel_extent,
    const MlxArray& out_dtype_ref) {
  if (rel.inner.ndim() != 4 || proj.inner.ndim() != 2) {
    throw std::invalid_argument("op_inkling_decode_mask expects rel [B,L,H,D] and proj [D,R]");
  }
  const int h = rel.inner.shape(2);
  const int d = rel.inner.shape(3);
  const int r = static_cast<int>(rel_extent);
  const int s = static_cast<int>(total_keys);
  if (proj.inner.shape(0) != d || proj.inner.shape(1) != r || h <= 0 || d <= 0 || r <= 0 ||
      s <= 0) {
    throw std::invalid_argument("op_inkling_decode_mask invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_decode_mask",
      {"rel", "proj", "total_keys"},
      {"out"},
      kDecodeMaskSrc);
  mx::Dtype rdt = rel.inner.dtype();
  mx::Dtype pdt = proj.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  mx::array s_arr(s, mx::int32);
  const int total = h * s;
  const int grid = ((total + 255) / 256) * 256;
  auto outs = kernel(
      {mx::contiguous(rel.inner), mx::contiguous(proj.inner), s_arr},
      {mx::Shape{1, h, 1, s}},
      {odt},
      {grid, 1, 1},
      {256, 1, 1},
      {{"R", rdt}, {"P", pdt}, {"O", odt}, {"REL_EXTENT", r}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArrayQuad> op_inkling_qkv_post(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& r,
    const MlxArray& q_scale,
    const MlxArray& r_scale,
    float qk_clip,
    float r_clip,
    float eps,
    std::int32_t n_heads,
    std::int32_t n_kv,
    std::int32_t head_dim,
    std::int32_t d_rel,
    const MlxArray& out_dtype_ref) {
  if (q.inner.ndim() != 4 || k.inner.ndim() != 4 || v.inner.ndim() != 4 || r.inner.ndim() != 4) {
    throw std::invalid_argument("op_inkling_qkv_post expects 4D q/k/v/r");
  }
  const int b = q.inner.shape(0);
  const int l = q.inner.shape(1);
  const int nh = static_cast<int>(n_heads);
  const int nkv = static_cast<int>(n_kv);
  const int d = static_cast<int>(head_dim);
  const int dr = static_cast<int>(d_rel);
  if (q.inner.shape(2) != nh || q.inner.shape(3) != d || k.inner.shape(2) != nkv ||
      k.inner.shape(3) != d || v.inner.shape(2) != nkv || v.inner.shape(3) != d ||
      r.inner.shape(2) != nh || r.inner.shape(3) != dr || q_scale.inner.shape(0) != nh ||
      q_scale.inner.shape(1) != d || r_scale.inner.shape(0) != nh || r_scale.inner.shape(1) != dr) {
    throw std::invalid_argument("op_inkling_qkv_post invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_qkv_post",
      {"q", "k", "v_in", "r", "q_scale", "r_scale", "qk_clip", "r_clip", "eps"},
      {"qo", "ko", "vo", "ro"},
      kQkvPostSrc);
  mx::Dtype qdt = q.inner.dtype();
  mx::Dtype kdt = k.inner.dtype();
  mx::Dtype vdt = v.inner.dtype();
  mx::Dtype rdt = r.inner.dtype();
  mx::Dtype qsdt = q_scale.inner.dtype();
  mx::Dtype rsdt = r_scale.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  mx::array qk_arr(qk_clip, mx::float32);
  mx::array rc_arr(r_clip, mx::float32);
  mx::array eps_arr(eps, mx::float32);
  const int vecs = 2 * nh + 2 * nkv;
  auto outs = kernel(
      {mx::contiguous(q.inner),
       mx::contiguous(k.inner),
       mx::contiguous(v.inner),
       mx::contiguous(r.inner),
       mx::contiguous(q_scale.inner),
       mx::contiguous(r_scale.inner),
       qk_arr,
       rc_arr,
       eps_arr},
      {q.inner.shape(), k.inner.shape(), v.inner.shape(), r.inner.shape()},
      {odt, odt, odt, odt},
      {vecs * 128, b * l, 1},
      {128, 1, 1},
      {{"TQ", qdt},
       {"TK", kdt},
       {"TV", vdt},
       {"TR", rdt},
       {"QS", qsdt},
       {"RS", rsdt},
       {"O", odt},
       {"NH", nh},
       {"NKV", nkv},
       {"D", d},
       {"DR", dr}},
      std::nullopt,
      false,
      {});
  auto out = std::make_unique<MlxArrayQuad>();
  out->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  out->third = std::make_unique<MlxArray>(std::move(outs.at(2)));
  out->fourth = std::make_unique<MlxArray>(std::move(outs.at(3)));
  return out;
}

std::unique_ptr<MlxArray> op_inkling_attn_res(
    const MlxArray& b0,
    const MlxArray& b1,
    const MlxArray& b2,
    const MlxArray& b3,
    const MlxArray& b4,
    const MlxArray& b5,
    const MlxArray& b6,
    const MlxArray& partial,
    const MlxArray& query,
    const MlxArray& norm_weight,
    bool has_norm,
    float eps,
    std::int32_t nb,
    std::int32_t q,
    const MlxArray& out_dtype_ref) {
  if (partial.inner.ndim() != 3 || query.inner.ndim() != 2) {
    throw std::invalid_argument("op_inkling_attn_res expects partial [B,L,H] and query [Q,H]");
  }
  const int b = partial.inner.shape(0);
  const int l = partial.inner.shape(1);
  const int h = partial.inner.shape(2);
  const int nbi = static_cast<int>(nb);
  const int qi = static_cast<int>(q);
  if (nbi < 1 || nbi > 7 || qi < 1 || qi > 4 || h <= 0 || h > 3072 ||
      query.inner.shape(0) != qi || query.inner.shape(1) != h ||
      (has_norm && (qi != 1 || norm_weight.inner.ndim() != 1 || norm_weight.inner.shape(0) != h))) {
    throw std::invalid_argument("op_inkling_attn_res invalid geometry");
  }
  static std::mutex kernels_mu;
  static std::map<int, mx::fast::CustomKernelFunction> kernels;
  const int key = nbi * 64 + qi * 2 + (has_norm ? 1 : 0);
  std::lock_guard<std::mutex> lock(kernels_mu);
  auto it = kernels.find(key);
  if (it == kernels.end()) {
    const std::string src = build_attn_res_src(nbi, qi, has_norm);
    const std::string name = "oxil_inkling_attn_res_" + std::to_string(nbi) + "_" +
                             std::to_string(qi) + "_" + (has_norm ? "n" : "r");
    std::vector<std::string> inputs = {"b0", "b1", "b2", "b3", "b4", "b5", "b6",
                                       "partial", "query", "eps"};
    if (has_norm) inputs.push_back("norm_w");
    it = kernels.emplace(key,
        mx::fast::metal_kernel(name, inputs, {"out"}, src)).first;
  }
  const mx::array* bs[7] = {&b0.inner, &b1.inner, &b2.inner, &b3.inner,
                            &b4.inner, &b5.inner, &b6.inner};
  for (int i = 0; i < nbi; ++i) {
    if (bs[i]->ndim() != 3 || bs[i]->shape(0) != b || bs[i]->shape(1) != l ||
        bs[i]->shape(2) != h) {
      throw std::invalid_argument("op_inkling_attn_res block shape mismatch");
    }
  }
  mx::array eps_arr(eps, mx::float32);
  std::vector<mx::array> args = {mx::contiguous(b0.inner), mx::contiguous(b1.inner),
      mx::contiguous(b2.inner), mx::contiguous(b3.inner), mx::contiguous(b4.inner),
      mx::contiguous(b5.inner), mx::contiguous(b6.inner), mx::contiguous(partial.inner),
      mx::contiguous(query.inner), eps_arr};
  if (has_norm) args.push_back(mx::contiguous(norm_weight.inner));
  const mx::Shape out_shape = has_norm ? mx::Shape{b, l, h} : mx::Shape{b, l, qi, h};
  const mx::Dtype odt = has_norm ? out_dtype_ref.inner.dtype() : mx::float32;
  const int tgr = (((h + 3) / 4 + 31) / 32) * 32;
  const int threads = std::max(tgr, 256);
  auto outs = it->second(
      args,
      {out_shape},
      {odt},
      {(b * l) * threads, 1, 1},
      {threads, 1, 1},
      {{"HD", h}, {"O", odt}, {"TGR", tgr}, {"THREADS", threads}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArrayPair> op_inkling_cache_append(
    const MlxArray& old_k,
    const MlxArray& new_k,
    const MlxArray& old_v,
    const MlxArray& new_v,
    std::int32_t max_keep) {
  if (old_k.inner.ndim() != 4 || new_k.inner.ndim() != 4 || old_v.inner.ndim() != 4 ||
      new_v.inner.ndim() != 4) {
    throw std::invalid_argument("op_inkling_cache_append expects 4D K/V caches");
  }
  const int b = old_k.inner.shape(0);
  const int h = old_k.inner.shape(1);
  const int s_old = old_k.inner.shape(2);
  const int d = old_k.inner.shape(3);
  const int l = new_k.inner.shape(2);
  if (new_k.inner.shape(0) != b || new_k.inner.shape(1) != h || new_k.inner.shape(3) != d ||
      old_v.inner.shape() != old_k.inner.shape() || new_v.inner.shape() != new_k.inner.shape()) {
    throw std::invalid_argument("op_inkling_cache_append shape mismatch");
  }
  const int total = s_old + l;
  const int s_new = (max_keep > 0 && total > max_keep) ? max_keep : total;
  const int drop = total - s_new;
  const int old_drop = std::min(s_old, drop);
  const int new_drop = drop - old_drop;
  const int copy_old = s_old - old_drop;
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_cache_append",
      {"ok", "nk", "ov", "nv", "params"},
      {"outk", "outv"},
      kCacheAppendSrc);
  mx::Dtype t = old_k.inner.dtype();
  if (t != mx::bfloat16 || d % 8 != 0) {
    throw std::invalid_argument("op_inkling_cache_append requires BF16 and D % 8 == 0");
  }
  std::int32_t pvals[4] = {s_new, copy_old, old_drop, new_drop};
  mx::array params(pvals, mx::Shape{4}, mx::int32);
  const int vecs = b * h * s_new * (d / 8);
  const int grid = ((vecs + 255) / 256) * 256;
  auto outs = kernel(
      {mx::contiguous(old_k.inner),
       mx::contiguous(new_k.inner),
       mx::contiguous(old_v.inner),
       mx::contiguous(new_v.inner),
       params},
      {mx::Shape{b, h, s_new, d}, mx::Shape{b, h, s_new, d}},
      {t, t},
      {grid, 1, 1},
      {256, 1, 1},
      {},
      std::nullopt,
      false,
      {});
  auto out = std::make_unique<MlxArrayPair>();
  out->first = std::make_unique<MlxArray>(std::move(outs.at(0)));
  out->second = std::make_unique<MlxArray>(std::move(outs.at(1)));
  return out;
}

std::unique_ptr<MlxArray> op_inkling_mix_gates_n(
    const MlxArray& low,
    const MlxArray& fg) {
  if (low.inner.ndim() != 4 || fg.inner.ndim() != 3) {
    throw std::invalid_argument("op_inkling_mix_gates_n expects low [n,1,L,R] and fg [n,2H,R]");
  }
  const int n = low.inner.shape(0);
  const int b = low.inner.shape(1);
  const int l = low.inner.shape(2);
  const int r = low.inner.shape(3);
  const int h = fg.inner.shape(1) / 2;
  if (b != 1 || fg.inner.shape(0) != n || fg.inner.shape(1) != 2 * h || fg.inner.shape(2) != r ||
      h % 16 != 0 || r % 64 != 0) {
    throw std::invalid_argument("op_inkling_mix_gates_n invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_mix_gates_n",
      {"low", "fg"},
      {"gates"},
      kMixGatesNSrc);
  mx::Dtype ldt = low.inner.dtype();
  mx::Dtype fdt = fg.inner.dtype();
  const int rows = l;
  const int tiles = h / 16;
  auto outs = kernel(
      {mx::contiguous(low.inner), mx::contiguous(fg.inner)},
      {mx::Shape{n, 1, l, 2 * h}},
      {mx::float32},
      {tiles * 128, n, rows},
      {128, 1, 1},
      {{"L", ldt}, {"F", fdt}, {"HD", h}, {"RD", r}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

std::unique_ptr<MlxArray> op_inkling_mix_out_n(
    const MlxArray& gates,
    const MlxArray& mixed,
    const MlxArray& messages,
    const MlxArray& norms,
    float eps,
    const MlxArray& out_dtype_ref,
    std::int32_t qx,
    std::int32_t m0) {
  if (gates.inner.ndim() != 4 || mixed.inner.ndim() != 4 || messages.inner.ndim() != 4 ||
      norms.inner.ndim() != 2) {
    throw std::invalid_argument("op_inkling_mix_out_n invalid ranks");
  }
  const int n = gates.inner.shape(0);
  const int b = gates.inner.shape(1);
  const int l = gates.inner.shape(2);
  const int h = gates.inner.shape(3) / 2;
  const int q = mixed.inner.shape(2);
  if (b != 1 || gates.inner.shape(3) != 2 * h || mixed.inner.shape(0) != 1 ||
      mixed.inner.shape(1) != l || mixed.inner.shape(3) != h || q != static_cast<int>(qx) ||
      messages.inner.shape(0) != 1 || messages.inner.shape(1) != l ||
      messages.inner.shape(2) != 4 || messages.inner.shape(3) != h ||
      norms.inner.shape(0) != n || norms.inner.shape(1) != h || m0 < 0 ||
      static_cast<int>(m0) + n > 4) {
    throw std::invalid_argument("op_inkling_mix_out_n invalid geometry");
  }
  static const auto kernel = mx::fast::metal_kernel(
      "oxil_inkling_mix_out_n",
      {"gates", "mixed", "messages", "norms", "eps"},
      {"out"},
      kMixOutNSrc);
  mx::Dtype gdt = gates.inner.dtype();
  mx::Dtype mdt = mixed.inner.dtype();
  mx::Dtype msgdt = messages.inner.dtype();
  mx::Dtype ndt = norms.inner.dtype();
  mx::Dtype odt = out_dtype_ref.inner.dtype();
  mx::array eps_arr(eps, mx::float32);
  auto outs = kernel(
      {mx::contiguous(gates.inner),
       mx::contiguous(mixed.inner),
       mx::contiguous(messages.inner),
       mx::contiguous(norms.inner),
       eps_arr},
      {mx::Shape{n, 1, l, h}},
      {odt},
      {l * 256, n, 1},
      {256, 1, 1},
      {{"G", gdt},
       {"M", mdt},
       {"MD", msgdt},
       {"ND", ndt},
       {"O", odt},
       {"T", mdt},
       {"HD", h},
       {"QX", q},
       {"M0", static_cast<int>(m0)}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

}  // namespace oxil::bridge
