#pragma once
// Out-of-line definition of `OxilCommandStream::M4FeedbackState`, shared by
// `oxil_encoder.mm` and `oxil_fail_fast.mm`.
#include "oxil_encoder.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

#if OXIL_HAS_METAL4_SDK && defined(__OBJC__)
namespace oxil::metal {

struct OxilCommandStream::M4FeedbackState {
  std::mutex mu;
  std::string err_msg;
  std::atomic<std::uint64_t> cb_gen{0}, fail_gen{0}, gpu_ms_gen{0};
  std::atomic<double> gpu_ms{0.0};
};

}  // namespace oxil::metal
#endif
