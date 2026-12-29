#import "oxil_encoder.hpp"
#import "oxil_context.hpp"

#include <cstring>
#include <stdexcept>

namespace oxil::metal {

constexpr std::uint64_t kUniformRingBytes = 1024ULL * 1024ULL;

void OxilCommandStream::begin_external(const OxilExternalEncoder& ext) {
  if (cb_open_ || committed_pending_) abort();
  use_m4_ = false;
  external_ = true;
  ext_ = ext;
  bound_pso_ = nil;
}

void OxilCommandStream::end_external() {
  external_ = false;
  bound_pso_ = nil;
}

void OxilCommandStream::set_bytes(const void* data, std::size_t length, std::uint32_t index) {
  if (external_) {
    if (ext_.set_bytes) ext_.set_bytes(ext_.ctx, data, length, index);
    return;
  }
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      const std::uint64_t aligned = (static_cast<std::uint64_t>(length) + 15ULL) & ~15ULL;
      if (uniform_cursor_ + aligned > kUniformRingBytes) {
        throw std::runtime_error("oxil-metal: Metal 4 UniformRingBuffer overflow");
      }
      id<MTLBuffer> ub = uniform_ring_[ring_slot_];
      std::memcpy(static_cast<std::uint8_t*>(ub.contents) + uniform_cursor_, data, length);
      [arg_table_ setAddress:(ub.gpuAddress + uniform_cursor_) atIndex:index];
      uniform_cursor_ += aligned;
      return;
    }
#endif
  }
  [enc_m3_ setBytes:data length:length atIndex:index];
}

void OxilCommandStream::dispatch(MTLSize grid_tgs, MTLSize tg_threads) {
  if (external_) {
    if (ext_.dispatch) {
      ext_.dispatch(ext_.ctx, static_cast<std::uint32_t>(grid_tgs.width),
                    static_cast<std::uint32_t>(grid_tgs.height),
                    static_cast<std::uint32_t>(grid_tgs.depth),
                    static_cast<std::uint32_t>(tg_threads.width),
                    static_cast<std::uint32_t>(tg_threads.height),
                    static_cast<std::uint32_t>(tg_threads.depth));
    }
    return;
  }
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      [enc_m4_ dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_threads];
      return;
    }
#endif
  }
  [enc_m3_ dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_threads];
}

void OxilCommandStream::barrier() {
  if (external_) {
    if (ext_.barrier) ext_.barrier(ext_.ctx);
    return;
  }
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      [enc_m4_ barrierAfterEncoderStages:MTLStageDispatch
                     beforeEncoderStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
      return;
    }
#endif
  }
  [enc_m3_ memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

}  // namespace oxil::metal
