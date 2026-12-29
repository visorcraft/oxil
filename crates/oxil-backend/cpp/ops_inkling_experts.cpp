#include "bridge.hpp"

#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace oxil::bridge {

namespace mx = mlx::core;

namespace {

const char* kExpertHeaderTemplate = R"(
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int FAST = __FAST__;
constant constexpr int GS = BITS == 4 ? 16 : 32;
constant constexpr int VALUES_PER_THREAD = (32 / BITS) * (FAST ? 2 : 1);
constant constexpr int BYTES_PER_THREAD = VALUES_PER_THREAD * BITS / 8;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int BN = 8;
constant constexpr int TG_TABLE = 1;

inline float fp4_value(uint8_t bits) {
  half converted = as_type<half>(ushort((bits & 7) << 9));
  converted *= 16384.0;
  return static_cast<float>(bits & 8 ? -converted : converted);
}

inline float fp8_value(uint8_t bits) {
  uint16_t v = bits & 127;
  uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
  uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
  half converted = as_type<half>(u);
  return static_cast<float>(converted * 256.0);
}

inline float scale_value(uint8_t bits) {
  if (BITS == 4) {
    return fp8_value(bits);
  }
  return as_type<float>(
      bits == 0 ? 0x400000u : (bits == 0xFF ? 0x7FC00000u : uint(bits) << 23));
}

template <typename T, bool IS_BF16>
inline void load_x_values(const device T* xp, thread float* x_thread) {
  if (IS_BF16) {
    const device uint32_t* x32 = reinterpret_cast<const device uint32_t*>(xp);
    constexpr int WORDS = VALUES_PER_THREAD / 2;
    #pragma clang loop unroll(full)
    for (int i = 0; i < WORDS; ++i) {
      const uint32_t word = x32[i];
      x_thread[2 * i] = as_type<float>(word << 16);
      x_thread[2 * i + 1] = as_type<float>(word & 0xFFFF0000u);
    }
  } else {
    #pragma clang loop unroll(full)
    for (int i = 0; i < VALUES_PER_THREAD; ++i) {
      x_thread[i] = float(xp[i]);
    }
  }
}

inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    int n,
    threadgroup const float2* lut) {
  float accum = 0;
  if (BITS == 8) {
    const device uint32_t* w32 = reinterpret_cast<const device uint32_t*>(w);
    const int words = n / 4;
    for (int i = 0; i < words; i++) {
      const uint32_t word = w32[i];
      accum +=
          (x_thread[4 * i] * lut[word & 0xFFu].x +
           x_thread[4 * i + 1] * lut[(word >> 8) & 0xFFu].x +
           x_thread[4 * i + 2] * lut[(word >> 16) & 0xFFu].x +
           x_thread[4 * i + 3] * lut[(word >> 24) & 0xFFu].x);
    }
    for (int i = words * 4; i < n; i++) {
      accum += x_thread[i] * lut[w[i]].x;
    }
    return scale * accum;
  }
  const device uint32_t* w32 = reinterpret_cast<const device uint32_t*>(w);
  const int words = n / 8;
  for (int i = 0; i < words; i++) {
    const uint32_t word = w32[i];
    const float2 v0 = lut[word & 0xFFu];
    const float2 v1 = lut[(word >> 8) & 0xFFu];
    const float2 v2 = lut[(word >> 16) & 0xFFu];
    const float2 v3 = lut[(word >> 24) & 0xFFu];
    accum +=
        (x_thread[8 * i] * v0.x + x_thread[8 * i + 1] * v0.y +
         x_thread[8 * i + 2] * v1.x + x_thread[8 * i + 3] * v1.y +
         x_thread[8 * i + 4] * v2.x + x_thread[8 * i + 5] * v2.y +
         x_thread[8 * i + 6] * v3.x + x_thread[8 * i + 7] * v3.y);
  }
  for (int i = words * 8; i < n; i++) {
    const uint8_t byte = w[i / 2];
    const uint8_t nib = (i % 2 == 0) ? (byte & 15) : (byte >> 4);
    accum += x_thread[i] * lut[nib].x;
  }
  return scale * accum;
}
)";

const char* kExpertSource = R"(
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;

    threadgroup float2 lut[256];
    for (uint b = simd_gid * SIMD_SIZE + simd_lid; b < 256; b += 2 * SIMD_SIZE) {
      lut[b] = BITS == 4
          ? float2(fp4_value(uint8_t(b & 15)), fp4_value(uint8_t(b >> 4)))
          : float2(fp8_value(uint8_t(b)), 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int pair = int(threadgroup_position_in_grid.z);
    const int tile = int(threadgroup_position_in_grid.y);
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE * BITS / 8;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = tile * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * BYTES_PER_THREAD;
    const device uint8_t* sc = (const device uint8_t*)scales +
        expert * (size_t(N_SIZE) * in_vec_size_g) + out_row * in_vec_size_g +
        int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xp = x + (pair / LHS_DIV) * K_SIZE +
        int(simd_lid) * VALUES_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};

    int k = 0;
    for (; k < (FAST ? K_SIZE : K_SIZE - BLOCK_SIZE); k += BLOCK_SIZE) {
      load_x_values<T, IS_BF16>(xp, x_thread);
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = scale_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, VALUES_PER_THREAD, lut);
      }
      ws += BLOCK_SIZE * BITS / 8;
      sc += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    const int remaining = FAST ? 0 : clamp(
        int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD),
        0,
        VALUES_PER_THREAD);
    if (remaining > 0) {
      for (int i = 0; i < remaining; i++) {
        x_thread[i] = float(xp[i]);
      }
      for (int i = remaining; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = 0;
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = scale_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, remaining, lut);
      }
    }

    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      float v = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[pair * N_SIZE + out_row + row] = static_cast<T>(v);
      }
    }
)";

const char* kExpertGateUpSwigluSource = R"(
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;

    threadgroup float2 lut[256];
    for (uint b = simd_gid * SIMD_SIZE + simd_lid; b < 256; b += 2 * SIMD_SIZE) {
      lut[b] = BITS == 4
          ? float2(fp4_value(uint8_t(b & 15)), fp4_value(uint8_t(b >> 4)))
          : float2(fp8_value(uint8_t(b)), 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int pair = int(threadgroup_position_in_grid.z);
    const int tile = int(threadgroup_position_in_grid.y);
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE * BITS / 8;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = tile * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + out_row * in_vec_size_w +
        int(simd_lid) * BYTES_PER_THREAD;
    const device uint8_t* sc = (const device uint8_t*)scales +
        expert * (size_t(N_SIZE) * in_vec_size_g) + out_row * in_vec_size_g +
        int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xp = x + (pair / LHS_DIV) * K_SIZE +
        int(simd_lid) * VALUES_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};

    int k = 0;
    for (; k < (FAST ? K_SIZE : K_SIZE - BLOCK_SIZE); k += BLOCK_SIZE) {
      load_x_values<T, IS_BF16>(xp, x_thread);
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = scale_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, VALUES_PER_THREAD, lut);
      }
      ws += BLOCK_SIZE * BITS / 8;
      sc += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    const int remaining = FAST ? 0 : clamp(
        int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD),
        0,
        VALUES_PER_THREAD);
    if (remaining > 0) {
      for (int i = 0; i < remaining; i++) {
        x_thread[i] = float(xp[i]);
      }
      for (int i = remaining; i < VALUES_PER_THREAD; i++) {
        x_thread[i] = 0;
      }
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = scale_value(sc[row * in_vec_size_g]);
        result[row] += qdot_n(wl, x_thread, s, remaining, lut);
      }
    }

    float vals[RESULTS_PER_SIMDGROUP];
    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      vals[row] = simd_sum(result[row]);
    }
    if (simd_lid == 0) {
      const float tensor_scale = HAS_GS
          ? float(gscale[expert]) * (1.0f / 2688.0f)
          : 1.0f;
      const int inter = N_SIZE / 2;
      for (int p = 0; p < 2; ++p) {
        const float g = float(T(vals[2 * p])) * tensor_scale;
        const float u = float(T(vals[2 * p + 1])) * tensor_scale;
        const float gate_capped = metal::precise::tanh(g / gate_cap) * gate_cap;
        const float sig = 1.0f / (1.0f + metal::exp(-g));
        const float up_capped = metal::precise::tanh(u / up_cap) * up_cap;
        const int act_col = out_row / 2 + p;
        y[pair * inter + act_col] = static_cast<T>((gate_capped * sig) * up_capped);
      }
    }
)";


std::string replace_token(std::string s, const std::string& token, const std::string& value) {
  const std::size_t pos = s.find(token);
  if (pos != std::string::npos) {
    s.replace(pos, token.size(), value);
  }
  return s;
}

}  // namespace

std::unique_ptr<MlxArray> op_inkling_expert_gather(
    const MlxArray& x,
    const MlxArray& w,
    const MlxArray& scales,
    const MlxArray& rhs,
    std::int32_t lhs_div,
    std::int32_t bits) {
  if (x.inner.ndim() != 2 || w.inner.ndim() != 3 || scales.inner.ndim() != 3 ||
      rhs.inner.ndim() != 1) {
    throw std::invalid_argument("op_inkling_expert_gather invalid ranks");
  }
  const int k = x.inner.shape(1);
  const int n = w.inner.shape(1);
  const int pairs = rhs.inner.shape(0);
  const int b = static_cast<int>(bits);
  if ((b != 4 && b != 8) || k <= 0 || n <= 0 || pairs <= 0 || n % 8 != 0 ||
      lhs_div <= 0 || x.inner.shape(0) * lhs_div < pairs) {
    throw std::invalid_argument("op_inkling_expert_gather invalid geometry");
  }
  const int gs = b == 4 ? 16 : 32;
  if (k % gs != 0 || scales.inner.shape(2) != k / gs ||
      scales.inner.shape(1) != n || w.inner.shape(1) != n ||
      w.inner.shape(2) * 4 != k * b / 8) {
    throw std::invalid_argument("op_inkling_expert_gather quant shape mismatch");
  }
  const int fast = (k % ((b == 4 ? 512 : 256)) == 0) ? 1 : 0;
  static std::mutex kernels_mu;
  static std::map<int, mx::fast::CustomKernelFunction> kernels;
  const int key = b * 2 + fast;
  std::lock_guard<std::mutex> lock(kernels_mu);
  auto it = kernels.find(key);
  if (it == kernels.end()) {
    std::string header = kExpertHeaderTemplate;
    header = replace_token(header, "__BITS__", std::to_string(b));
    header = replace_token(header, "__FAST__", std::to_string(fast));
    const std::string name = "oxil_inkling_expert_gather_b" + std::to_string(b) + "_f" +
                             std::to_string(fast);
    it = kernels.emplace(key,
        mx::fast::metal_kernel(
            name,
            {"x", "w", "scales", "rhs"},
            {"y"},
            kExpertSource,
            header)).first;
  }
  mx::Dtype t = x.inner.dtype();
  const bool is_bf16 = t == mx::bfloat16;
  auto outs = it->second(
      {mx::contiguous(x.inner),
       mx::contiguous(w.inner),
       mx::contiguous(scales.inner),
       mx::contiguous(rhs.inner)},
      {mx::Shape{pairs, n}},
      {t},
      {32, 2 * (n / 8), pairs},
      {32, 2, 1},
      {{"T", t},
       {"IS_BF16", is_bf16},
       {"K_SIZE", k},
       {"N_SIZE", n},
       {"LHS_DIV", static_cast<int>(lhs_div)}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}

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
    float up_cap) {
  if (x.inner.ndim() != 2 || w.inner.ndim() != 3 || scales.inner.ndim() != 3 ||
      rhs.inner.ndim() != 1 || (has_gs && gscale.inner.ndim() != 1)) {
    throw std::invalid_argument("op_inkling_expert_gate_up_swiglu invalid ranks");
  }
  const int k = x.inner.shape(1);
  const int n = w.inner.shape(1);
  const int pairs = rhs.inner.shape(0);
  const int b = static_cast<int>(bits);
  if ((b != 4 && b != 8) || k <= 0 || n <= 0 || n % 8 != 0 || pairs <= 0 || lhs_div <= 0 ||
      x.inner.shape(0) * lhs_div < pairs || (has_gs && gscale.inner.shape(0) <= 0)) {
    throw std::invalid_argument("op_inkling_expert_gate_up_swiglu invalid geometry");
  }
  const int gs = b == 4 ? 16 : 32;
  if (k % gs != 0 || scales.inner.shape(2) != k / gs ||
      scales.inner.shape(1) != n || w.inner.shape(2) * 4 != k * b / 8) {
    throw std::invalid_argument("op_inkling_expert_gate_up_swiglu quant shape mismatch");
  }
  const int fast = (k % ((b == 4 ? 512 : 256)) == 0) ? 1 : 0;
  static std::mutex kernels_mu;
  static std::map<int, mx::fast::CustomKernelFunction> kernels;
  const int key = b * 2 + fast;
  std::lock_guard<std::mutex> lock(kernels_mu);
  auto it = kernels.find(key);
  if (it == kernels.end()) {
    std::string header = kExpertHeaderTemplate;
    header = replace_token(header, "__BITS__", std::to_string(b));
    header = replace_token(header, "__FAST__", std::to_string(fast));
    const std::string name = "oxil_inkling_expert_gu_swiglu_b" + std::to_string(b) + "_f" +
                             std::to_string(fast);
    it = kernels.emplace(key,
        mx::fast::metal_kernel(
            name,
            {"x", "w", "scales", "rhs", "gscale", "gate_cap", "up_cap"},
            {"y"},
            kExpertGateUpSwigluSource,
            header)).first;
  }
  mx::Dtype t = x.inner.dtype();
  const bool is_bf16 = t == mx::bfloat16;
  mx::array gcap(gate_cap, mx::float32);
  mx::array ucap(up_cap, mx::float32);
  const mx::array& gs_ref = has_gs ? gscale.inner : scales.inner;
  auto outs = it->second(
      {mx::contiguous(x.inner),
       mx::contiguous(w.inner),
       mx::contiguous(scales.inner),
       mx::contiguous(rhs.inner),
       mx::contiguous(gs_ref),
       gcap,
       ucap},
      {mx::Shape{pairs, n / 2}},
      {t},
      {32, 2 * (n / 8), pairs},
      {32, 2, 1},
      {{"T", t},
       {"IS_BF16", is_bf16},
       {"K_SIZE", k},
       {"N_SIZE", n},
       {"LHS_DIV", static_cast<int>(lhs_div)},
       {"HAS_GS", has_gs}},
      std::nullopt,
      false,
      {});
  return std::make_unique<MlxArray>(std::move(outs.at(0)));
}


}  // namespace oxil::bridge
