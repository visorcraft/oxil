#include "bridge.hpp"

#include <limits>
#include <utility>
#include <vector>

namespace oxil::bridge {

namespace mx = mlx::core;

std::unique_ptr<MlxArray> op_rms_norm_none(const MlxArray& input, float eps) {
  return std::make_unique<MlxArray>(mx::fast::rms_norm(input.inner, std::nullopt, eps));
}

std::unique_ptr<MlxArray> op_tanh(const MlxArray& arr) {
  return std::make_unique<MlxArray>(mx::tanh(arr.inner));
}

std::unique_ptr<MlxArray> op_log(const MlxArray& arr) {
  return std::make_unique<MlxArray>(mx::log(arr.inner));
}

std::unique_ptr<MlxArray> op_sqrt(const MlxArray& arr) {
  return std::make_unique<MlxArray>(mx::sqrt(arr.inner));
}

std::unique_ptr<MlxArray> op_maximum(const MlxArray& a, const MlxArray& b) {
  return std::make_unique<MlxArray>(mx::maximum(a.inner, b.inner));
}

std::unique_ptr<MlxArray> op_minimum(const MlxArray& a, const MlxArray& b) {
  return std::make_unique<MlxArray>(mx::minimum(a.inner, b.inner));
}

std::unique_ptr<MlxArray> op_where(
    const MlxArray& cond,
    const MlxArray& a,
    const MlxArray& b) {
  return std::make_unique<MlxArray>(mx::where(cond.inner, a.inner, b.inner));
}

std::unique_ptr<MlxArray> op_arange_i32(std::int32_t start, std::int32_t stop, std::int32_t step) {
  return std::make_unique<MlxArray>(mx::arange(start, stop, step));
}

std::unique_ptr<MlxArray> op_topk_indices_first(const MlxArray& arr, std::int32_t k) {
  mx::array part = mx::argpartition(arr.inner, k - 1, -1);
  mx::Shape start(part.ndim(), 0);
  mx::Shape stop = part.shape();
  stop.back() = k;
  return std::make_unique<MlxArray>(mx::astype(mx::slice(part, start, stop), mx::uint32));
}

std::unique_ptr<MlxArray> op_banded_mask(
    const MlxArray& rel,
    const MlxArray& proj,
    std::int32_t q_offset,
    std::int32_t total_keys,
    std::int32_t sliding,
    std::int32_t rel_extent) {
  const mx::array& r = rel.inner;
  const int b = r.shape(0);
  const int length = r.shape(1);
  const int heads = r.shape(2);
  const int s = total_keys;
  const int extent = rel_extent;
  mx::array rl = mx::matmul(r, proj.inner);  // [B, L, H, R]
  rl = mx::transpose(rl, {0, 2, 1, 3});      // [B, H, L, R]
  mx::array qp = mx::add(mx::arange(0, length, mx::int32), mx::array(q_offset, mx::int32));
  mx::array kp = mx::arange(0, s, mx::int32);
  mx::array dist = mx::subtract(mx::expand_dims(qp, 1), mx::expand_dims(kp, 0));  // [L, S]
  mx::array clipped = mx::clip(dist, mx::array(0, mx::int32), mx::array(extent - 1, mx::int32));
  mx::array gidx = mx::broadcast_to(mx::reshape(clipped, {1, 1, length, s}), {b, heads, length, s});
  mx::array pb = mx::take_along_axis(rl, gidx, -1);
  mx::array dist_b = mx::broadcast_to(mx::reshape(dist, {1, 1, length, s}), {b, heads, length, s});
  mx::array zero_val = mx::zeros(pb.shape(), pb.dtype());
  pb = mx::where(mx::greater_equal(dist_b, mx::array(extent, mx::int32)), zero_val, pb);
  mx::array masked = mx::less(dist_b, mx::array(0, mx::int32));
  if (sliding > 0) {
    masked = mx::logical_or(masked, mx::greater_equal(dist_b, mx::array(sliding, mx::int32)));
  }
  mx::array neg = mx::full({}, -std::numeric_limits<float>::infinity(), r.dtype());
  mx::array out = mx::where(masked, neg, pb);
  return std::make_unique<MlxArray>(std::move(out));
}

std::unique_ptr<MlxArray> op_flip(const MlxArray& arr, std::int32_t axis) {
  return std::make_unique<MlxArray>(mx::flip(arr.inner, static_cast<int>(axis)));
}

std::unique_ptr<MlxArray> op_sdpa_additive_mask(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray& mask) {
  return std::make_unique<MlxArray>(mx::fast::scaled_dot_product_attention(
      q.inner, k.inner, v.inner, scale, -1, "", mask.inner));
}

}  // namespace oxil::bridge
