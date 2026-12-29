#pragma once

#include <cstddef>
#include <cstdint>

namespace oxil::metal {

// Callback bridge letting OxilCommandStream encode its dispatches into an externally owned
// Metal compute encoder (e.g. MLX's active CommandEncoder) with zero extra command buffers.
struct OxilExternalEncoder {
  void* ctx = nullptr;
  void (*set_pipeline)(void* ctx, void* pso) = nullptr;
  void (*set_buffer)(
      void* ctx, std::uint64_t mtl_buf, std::uint64_t offset, std::uint32_t index) = nullptr;
  void (*set_bytes)(
      void* ctx, const void* data, std::size_t length, std::uint32_t index) = nullptr;
  void (*dispatch)(
      void* ctx, std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
      std::uint32_t tx, std::uint32_t ty, std::uint32_t tz) = nullptr;
  void (*barrier)(void* ctx) = nullptr;
};

}  // namespace oxil::metal
