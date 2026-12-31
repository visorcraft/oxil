#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>
#include <string>
#include <unordered_map>

#include "mlx/mlx.h"
#include "rust/cxx.h"

namespace oxil::metal {
struct InklingAttnDesc;
}

namespace oxil::bridge {

struct MlxArray {
  mlx::core::array inner;
  explicit MlxArray(mlx::core::array arr) : inner(std::move(arr)) {}
};

struct MlxArrayPair {
  std::unique_ptr<MlxArray> first;
  std::unique_ptr<MlxArray> second;
};

struct MlxArrayQuad {
  std::unique_ptr<MlxArray> first;
  std::unique_ptr<MlxArray> second;
  std::unique_ptr<MlxArray> third;
  std::unique_ptr<MlxArray> fourth;
};

struct SafetensorsMap {
  std::unordered_map<std::string, mlx::core::array> tensors;
};

struct MlxEvalList {
  std::vector<mlx::core::array> items;
};

struct MlxArrayList {
  std::vector<mlx::core::array> items;
};

struct MlxCompiled {
  std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)> fn;
};

struct InklingDecodeLayer {
  bool is_sliding = false;
  bool is_boundary = false;
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int d_rel = 0;
  int window = 0;
  int rel_extent = 0;
  std::optional<mlx::core::array> q_scale;
  std::optional<mlx::core::array> r_scale;
  std::optional<mlx::core::array> rel_proj;
  bool has_loop_query = false;
  std::optional<mlx::core::array> loop_query;
};

struct InklingDecodeVisit {
  int layer_idx = 0;
  bool has_messages = false;
  MlxCompiled pre;
  MlxCompiled post;
};

struct InklingDecodeRunner {
  int hidden = 0;
  int core_start = 0;
  int core_end = 0;
  float eps = 0.0f;
  float qk_clip = 0.0f;
  float r_clip = 0.0f;
  int log_floor = 0;
  float log_alpha = 0.0f;
  bool direct_attn = false;
  std::vector<InklingDecodeLayer> layers;
  std::vector<InklingDecodeVisit> visits;
  std::optional<mlx::core::array> final_query;
  std::optional<mlx::core::array> final_norm;
};

// Runtime & memory
rust::String mlx_version();
rust::String mlx_compiled_version();
bool gpu_is_available();
std::uint64_t active_memory_bytes();
std::uint64_t cache_memory_bytes();
std::uint64_t peak_memory_bytes();
void reset_peak_memory();
std::uint64_t recommended_working_set_bytes();
void clear_gpu_cache();
void eval_array(const MlxArray& arr);
void synchronize_default_stream();

// Safetensors zero-copy loader
std::unique_ptr<SafetensorsMap> load_safetensors_file(rust::Str path);
rust::Vec<rust::String> safetensors_keys(const SafetensorsMap& map);
bool safetensors_contains(const SafetensorsMap& map, rust::Str key);
std::unique_ptr<MlxArray> safetensors_take(SafetensorsMap& map, rust::Str key);

// Pair extraction
std::unique_ptr<MlxArray> pair_take_first(MlxArrayPair& pair);
std::unique_ptr<MlxArray> pair_take_second(MlxArrayPair& pair);
std::unique_ptr<MlxArray> quad_take_first(MlxArrayQuad& quad);
std::unique_ptr<MlxArray> quad_take_second(MlxArrayQuad& quad);
std::unique_ptr<MlxArray> quad_take_third(MlxArrayQuad& quad);
std::unique_ptr<MlxArray> quad_take_fourth(MlxArrayQuad& quad);

// Constructors, host transfer, metadata
std::unique_ptr<MlxArray> array_from_f32(
    rust::Slice<const float> data,
    rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> array_from_i32(
    rust::Slice<const std::int32_t> data,
    rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> array_from_i64(
    rust::Slice<const std::int64_t> data,
    rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> array_zeros_like_dtype(
    rust::Slice<const std::int32_t> shape,
    const MlxArray& dtype_ref);
std::unique_ptr<MlxArray> array_zeros_f32(rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> array_zeros_dtype(
    rust::Slice<const std::int32_t> shape,
    std::int32_t dtype_code);
std::unique_ptr<MlxArray> array_clone(const MlxArray& arr);
rust::Vec<float> array_to_f32(const MlxArray& arr);
rust::Vec<std::int64_t> array_to_i64(const MlxArray& arr);
rust::Vec<std::int32_t> array_shape(const MlxArray& arr);
std::uint64_t array_nbytes(const MlxArray& arr);

// Shape, cast, indexing
std::unique_ptr<MlxArray> op_reshape(const MlxArray& arr, rust::Slice<const std::int32_t> shape);
std::unique_ptr<MlxArray> op_transpose(const MlxArray& arr, rust::Slice<const std::int32_t> axes);
std::unique_ptr<MlxArray> op_slice(
    const MlxArray& arr,
    rust::Slice<const std::int32_t> start,
    rust::Slice<const std::int32_t> stop);
std::unique_ptr<MlxArray> op_concat2(const MlxArray& a, const MlxArray& b, std::int32_t axis);
std::unique_ptr<MlxArray> op_tile(const MlxArray& arr, rust::Slice<const std::int32_t> reps);
std::unique_ptr<MlxArray> op_expand_dims(const MlxArray& arr, std::int32_t axis);
std::unique_ptr<MlxArray> op_squeeze(const MlxArray& arr, std::int32_t axis);
std::unique_ptr<MlxArray> op_take_axis(
    const MlxArray& arr,
    const MlxArray& indices,
    std::int32_t axis);
std::unique_ptr<MlxArray> op_take_along_axis(
    const MlxArray& arr,
    const MlxArray& indices,
    std::int32_t axis);
std::unique_ptr<MlxArray> op_cast_f32(const MlxArray& arr);
std::unique_ptr<MlxArray> op_cast_like(const MlxArray& arr, const MlxArray& target);
std::unique_ptr<MlxArray> op_scatter_add_rows(
    const MlxArray& base,
    const MlxArray& row_indices,
    const MlxArray& values);

// Elementwise & reductions
std::unique_ptr<MlxArray> op_add(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_sub(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_mul(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_div(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_scale(const MlxArray& arr, float scalar);
std::unique_ptr<MlxArray> op_sigmoid(const MlxArray& arr);
std::unique_ptr<MlxArray> op_silu(const MlxArray& arr);
std::unique_ptr<MlxArray> op_sign_sqrt_clamped(const MlxArray& arr, float eps);
std::unique_ptr<MlxArray> op_sum_axis(const MlxArray& arr, std::int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> op_mean_axis(const MlxArray& arr, std::int32_t axis, bool keepdims);
std::unique_ptr<MlxArray> op_softmax(const MlxArray& arr, std::int32_t axis, bool precise);
std::unique_ptr<MlxArray> op_topk_indices(const MlxArray& arr, std::int32_t k);
std::unique_ptr<MlxArray> op_topk_indices_first(const MlxArray& arr, std::int32_t k);
std::unique_ptr<MlxArray> op_rms_norm_none(const MlxArray& input, float eps);
std::unique_ptr<MlxArray> op_tanh(const MlxArray& arr);
std::unique_ptr<MlxArray> op_log(const MlxArray& arr);
std::unique_ptr<MlxArray> op_sqrt(const MlxArray& arr);
std::unique_ptr<MlxArray> op_maximum(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> op_minimum(const MlxArray& a, const MlxArray& b);
std::unique_ptr<MlxArray> op_flip(const MlxArray& arr, std::int32_t axis);
std::unique_ptr<MlxArray> op_where(
    const MlxArray& cond,
    const MlxArray& a,
    const MlxArray& b);
std::unique_ptr<MlxArray> op_arange_i32(
    std::int32_t start,
    std::int32_t stop,
    std::int32_t step);
std::unique_ptr<MlxArray> op_banded_mask(
    const MlxArray& rel,
    const MlxArray& proj,
    std::int32_t q_offset,
    std::int32_t total_keys,
    std::int32_t sliding,
    std::int32_t rel_extent);
std::unique_ptr<MlxArray> op_sdpa_additive_mask(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray& mask);
std::unique_ptr<MlxArray> op_sdpa_additive_sinks(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray& mask,
    const MlxArray& sinks);
std::unique_ptr<MlxArrayPair> op_inkling_short_conv(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& state,
    const MlxArray& residual,
    bool has_residual,
    float scale,
    const MlxArray& out_dtype_ref);
std::unique_ptr<MlxArrayPair> op_inkling_dynamic_conv(
    const MlxArray& x,
    const MlxArray& dynamic,
    const MlxArray& static_w,
    const MlxArray& state,
    std::int32_t heads,
    float scale,
    const MlxArray& out_dtype_ref);
std::unique_ptr<MlxArray> op_inkling_l2_clip(
    const MlxArray& x,
    const MlxArray& scale,
    bool has_scale,
    float threshold,
    std::int32_t heads);
std::unique_ptr<MlxArray> op_inkling_softcapped_swiglu(
    const MlxArray& gate,
    const MlxArray& up,
    float gate_cap,
    float up_cap);
std::unique_ptr<MlxArray> op_inkling_attn_res_mix(
    const MlxArray& blocks,
    const MlxArray& partial,
    const MlxArray& query);
std::unique_ptr<MlxArray> op_inkling_mix_gates_n(
    const MlxArray& low,
    const MlxArray& fg);
std::unique_ptr<MlxArray> op_inkling_mix_out_n(
    const MlxArray& gates,
    const MlxArray& mixed,
    const MlxArray& messages,
    const MlxArray& norms,
    float eps,
    const MlxArray& out_dtype_ref,
    std::int32_t qx,
    std::int32_t m0);
std::unique_ptr<MlxArrayPair> op_inkling_cache_append(
    const MlxArray& old_k,
    const MlxArray& new_k,
    const MlxArray& old_v,
    const MlxArray& new_v,
    std::int32_t max_keep);
std::unique_ptr<MlxArray> op_inkling_mix_down3(
    const MlxArray& mixed,
    const MlxArray& messages,
    const MlxArray& down,
    float eps,
    std::int32_t qx);


std::unique_ptr<MlxArray> op_inkling_expert_gate_up_swiglu(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& rhs,
    const MlxArray& gscale,
    bool has_gs,
    std::int32_t lhs_div,
    std::int32_t bits,
    float gate_cap,
    float up_cap);
std::unique_ptr<MlxArray> op_inkling_expert_gather(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& rhs,
    std::int32_t lhs_div,
    std::int32_t bits);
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
    const MlxArray& out_dtype_ref);
std::unique_ptr<MlxArray> op_inkling_decode_mask(
    const MlxArray& rel,
    const MlxArray& proj,
    std::int32_t total_keys,
    std::int32_t rel_extent,
    const MlxArray& out_dtype_ref);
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
    const MlxArray& out_dtype_ref);
std::unique_ptr<MlxArrayPair> op_inkling_route_topk(
    const MlxArray& logits,
    const MlxArray& bias,
    float route_scale,
    std::int32_t top_k);
std::unique_ptr<MlxArray> op_inkling_moe_swiglu(
    const MlxArray& gate_up,
    const MlxArray& indices,
    const MlxArray& global_scale,
    float gate_cap,
    float up_cap,
    std::int32_t inter);
std::unique_ptr<MlxArrayPair> op_inkling_moe_short_conv(
    const MlxArray& z,
    const MlxArray& weights,
    const MlxArray& indices,
    const MlxArray& down_global_scale,
    const MlxArray& w,
    const MlxArray& state,
    const MlxArray& residual,
    float scale,
    const MlxArray& out_dtype_ref);
std::unique_ptr<MlxArray> op_inkling_output_gate(
    const MlxArray& out,
    const MlxArray& gate,
    const MlxArray& out_dtype_ref);
std::unique_ptr<MlxArray> op_inkling_loop_down(
    const MlxArray& x,
    const MlxArray& message,
    const MlxArray& down,
    float eps);
std::unique_ptr<MlxArray> op_inkling_loop_gates_blend(
    const MlxArray& low,
    const MlxArray& x,
    const MlxArray& message,
    const MlxArray& fg,
    const MlxArray& norm_weight,
    float eps,
    const MlxArray& out_dtype_ref);
std::unique_ptr<MlxArray> op_inkling_mix_inputs(
    const MlxArray& x,
    const MlxArray& message,
    const MlxArray& out_dtype_ref,
    float eps);
std::unique_ptr<MlxArray> op_inkling_mix_blend(
    const MlxArray& gates,
    const MlxArray& x,
    const MlxArray& message,
    const MlxArray& norm_weight,
    float eps,
    const MlxArray& out_dtype_ref);
std::unique_ptr<MlxArray> op_inkling_banded_mask(
    const MlxArray& rel,
    const MlxArray& proj,
    const MlxArray& shape_ref,
    std::int32_t sliding,
    std::int32_t rel_extent);
std::int32_t op_argmax_last_token(const MlxArray& logits);

// Linear, quantized, MoE, Attention, GDN, Conv, RoPE
std::unique_ptr<MlxArray> op_matmul(const MlxArray& lhs, const MlxArray& rhs);
std::unique_ptr<MlxArray> op_linear_dense(const MlxArray& x, const MlxArray& weight);
std::unique_ptr<MlxArray> op_quantized_matmul(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode);
std::unique_ptr<MlxArray> op_quantized_embedding(
    const MlxArray& indices,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode);
std::unique_ptr<MlxArray> op_gather_qmm(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    bool has_biases,
    const MlxArray& rhs_indices,
    std::int32_t group_size,
    std::int32_t bits,
    rust::Str mode,
    bool sorted_indices);
std::unique_ptr<MlxArray> op_gather_mm(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& rhs_indices,
    bool sorted_indices);
std::unique_ptr<MlxArray> op_rms_norm(const MlxArray& input, const MlxArray& weight, float eps);
std::unique_ptr<MlxArray> op_zero_centered_rms_norm(
    const MlxArray& input,
    const MlxArray& weight,
    std::int32_t group_size,
    float eps);
std::unique_ptr<MlxArray> op_rms_norm_gated(
    const MlxArray& input,
    const MlxArray& weight,
    const MlxArray& gate,
    float eps,
    bool use_sigmoid);
std::unique_ptr<MlxArray> op_conv1d(
    const MlxArray& input,
    const MlxArray& weight,
    std::int32_t stride,
    std::int32_t padding,
    std::int32_t dilation,
    std::int32_t groups);
std::unique_ptr<MlxArray> op_rope(
    const MlxArray& input,
    std::int32_t dims,
    float base,
    std::int32_t offset);
std::unique_ptr<MlxArray> op_sdpa(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    bool causal);
std::unique_ptr<MlxArray> op_sdpa_masked(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    float scale,
    const MlxArray& bool_mask);
std::unique_ptr<MlxArrayPair> op_gdn_normalize_qk(const MlxArray& q, const MlxArray& k);
std::unique_ptr<MlxArrayPair> op_gdn_compute_g_beta(
    const MlxArray& a_log,
    const MlxArray& a,
    const MlxArray& b,
    const MlxArray& dt_bias);
std::unique_ptr<MlxArrayPair> op_gated_delta_update(
    const MlxArray& q,
    const MlxArray& k,
    const MlxArray& v,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& initial_state,
    bool has_state);

// QSA sparse indexer, MoE sorting, HYPIC-Qwen4 decay-sparse affine GDN & quality metrics
std::unique_ptr<MlxArray> op_qsa_pool_keys(
    const MlxArray& raw_keys,
    const MlxArray& k_layernorm,
    std::int32_t start_block,
    std::int32_t compress_ratio,
    std::int32_t rope_dims,
    float rope_theta,
    float eps);
std::unique_ptr<MlxArray> op_qsa_build_mask(
    const MlxArray& query,
    const MlxArray& pooled_keys,
    std::int32_t past_len,
    std::int32_t key_len,
    std::int32_t compress_ratio,
    std::int32_t block_topk);
std::unique_ptr<MlxArrayPair> op_moe_sort_tokens(const MlxArray& x, const MlxArray& indices);
std::unique_ptr<MlxArray> op_moe_unsort_output(
    const MlxArray& sorted_y,
    const MlxArray& original_indices,
    std::int32_t batch,
    std::int32_t seq_len);
rust::Vec<float> op_gdn_chunk_gamma(const MlxArray& g);
std::unique_ptr<MlxArray> op_gdn_gamma_tensor(const MlxArray& g);
std::unique_ptr<MlxArray> op_cast_bf16(const MlxArray& x);
std::unique_ptr<MlxArrayList> mlx_list_new();
void mlx_list_push(MlxArrayList& list, const MlxArray& arr);
bool mlx_array_is_donatable(const MlxArray& arr);
std::size_t mlx_list_len(const MlxArrayList& list);
std::unique_ptr<MlxArray> mlx_list_clone(const MlxArrayList& list, std::size_t idx);
std::unique_ptr<MlxArray> mlx_list_take(MlxArrayList& list, std::size_t idx);
std::unique_ptr<InklingDecodeRunner> inkling_runner_new(
    std::int32_t hidden,
    std::int32_t core_start,
    std::int32_t core_end,
    float eps);
void inkling_runner_set_config(
    InklingDecodeRunner& runner,
    float qk_clip,
    float r_clip,
    std::int32_t log_floor,
    float log_alpha,
    bool direct_attn);
void inkling_runner_set_layer(
    InklingDecodeRunner& runner,
    std::int32_t layer_idx,
    bool is_sliding,
    bool is_boundary,
    std::int32_t n_heads,
    std::int32_t n_kv,
    std::int32_t head_dim,
    std::int32_t d_rel,
    std::int32_t window,
    std::int32_t rel_extent,
    const MlxArray& q_scale,
    const MlxArray& r_scale,
    const MlxArray& rel_proj,
    bool has_loop_query,
    const MlxArray& loop_query);
void inkling_runner_add_visit(
    InklingDecodeRunner& runner,
    std::int32_t layer_idx,
    bool has_messages,
    const MlxCompiled& pre,
    const MlxCompiled& post);
void inkling_runner_set_final(
    InklingDecodeRunner& runner,
    const MlxArray& query,
    const MlxArray& norm);

bool inkling_lmhead_q4_supported();
std::unique_ptr<MlxArray> op_inkling_lmhead_q4_direct(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& biases,
    std::int32_t n_valid);
std::vector<mlx::core::array> inkling_direct_attn_primitive(
    const oxil::metal::InklingAttnDesc& desc,
    std::uint32_t slot,
    const std::vector<mlx::core::array>& inputs);
std::unique_ptr<MlxArrayList> inkling_runner_call(
    InklingDecodeRunner& runner,
    const MlxArrayList& inputs,
    std::int32_t pos,
    rust::Slice<const std::uint8_t> reusable_cache,
    rust::Slice<const std::uint32_t> ring_starts);
std::unique_ptr<MlxCompiled> mlx_compile(
    rust::Fn<std::unique_ptr<MlxArrayList>(std::size_t, const MlxArrayList&)> f,
    std::size_t ctx);
std::unique_ptr<MlxArrayList> mlx_compiled_call(
    const MlxCompiled& compiled,
    const MlxArrayList& inputs);
std::unique_ptr<MlxEvalList> eval_list_new();
void eval_list_push(MlxEvalList& list, const MlxArray& arr);
void eval_list_run(MlxEvalList& list);
std::unique_ptr<MlxArrayPair> op_gdn_extract_affine_active(
    const MlxArray& k,
    const MlxArray& g,
    const MlxArray& beta,
    const MlxArray& s_start,
    const MlxArray& s_end,
    rust::Slice<const std::int32_t> active_v_heads,
    bool store_bf16);
std::unique_ptr<MlxArrayPair> op_gdn_extract_full_from_body(
    const MlxArray& k_seam,
    const MlxArray& g_seam,
    const MlxArray& beta_seam,
    const MlxArray& m_body,
    const MlxArray& s_start,
    const MlxArray& s_end,
    rust::Slice<const std::int32_t> active_body_heads,
    rust::Slice<const std::int32_t> active_full_heads,
    bool store_bf16);
std::unique_ptr<MlxArray> op_gdn_compose_affine_active(
    const MlxArray& s_in,
    const MlxArray& m_active,
    const MlxArray& u_all,
    rust::Slice<const std::int32_t> active_v_heads);
float op_rel_l2_diff(const MlxArray& approx, const MlxArray& reference);
std::unique_ptr<MlxArray> op_rel_l2_diff_tensor(const MlxArray& approx, const MlxArray& reference);
double op_kl_divergence_last_token(const MlxArray& approx_logits, const MlxArray& ref_logits);
rust::Vec<std::uint64_t> op_logits_tail_pruned(
    const MlxArray& logits, float cutoff_delta, std::int32_t top_k);
rust::Vec<std::uint64_t> op_logits_tail_pruned_per_row(
    const MlxArray& logits,
    rust::Slice<const float> cutoffs,
    rust::Slice<const std::int32_t> top_ks);

}  // namespace oxil::bridge
