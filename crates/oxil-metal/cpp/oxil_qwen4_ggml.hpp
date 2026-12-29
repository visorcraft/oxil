#pragma once

#include "rust/cxx.h"

#include <cstdint>

#ifdef __OBJC__
#import "oxil_arena.hpp"
#import "oxil_encoder.hpp"
#endif

namespace oxil::metal {

struct DFlashLinearDesc;
struct Qwen4LayerDesc;
struct Qwen4PlanDesc;
struct Qwen4ScratchRefs;
struct Qwen4PrefillScratch;

// Opens a read-only zero-copy `mmap` + `newBufferWithBytesNoCopy` Metal buffer over a `.gguf` shard.
std::uint64_t oxil_metal_gguf_shard_open(rust::Str path);

// Returns the raw bridged `MTLBuffer` pointer (`u64`) for a handle returned by `oxil_metal_gguf_shard_open`.
std::uint64_t oxil_metal_gguf_shard_buf(std::uint64_t handle);

// Releases the zero-copy `MTLBuffer`, unmaps the shard, and closes the file descriptor.
void oxil_metal_gguf_shard_close(std::uint64_t handle);

// Standalone GPU GGML linear matmul `Y[M, N] = X[M, K] @ W[N, K]^T` on a zero-copy shard buffer
// (used by `MtpDraftModel` and `OXIL_NO_DIRECT_QWEN4=1` oracle fallback; 0 extra weight RAM).
void oxil_metal_gguf_eval_linear_bf16(
    std::uint64_t w_buf,
    std::uint64_t w_off,
    std::uint32_t ggml_type,
    std::uint32_t m,
    std::uint32_t n,
    std::uint32_t k,
    rust::Slice<const std::uint16_t> x_bf16,
    rust::Slice<std::uint16_t> out_bf16);

#ifdef __OBJC__

void encode_q4_ggml_linear(
    OxilCommandStream& stream,
    OxilArena& arena,
    const DFlashLinearDesc& lin,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    bool x_is_f16,
    bool y_is_f16);

void encode_q4_ggml_linear_parts_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const rust::Vec<DFlashLinearDesc>& parts,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    bool x_is_f16,
    bool y_is_f16);

void encode_q4_ggml_embed(
    OxilCommandStream& stream,
    const DFlashLinearDesc& emb,
    const std::uint32_t* tok_ids,
    std::uint32_t L,
    std::uint32_t H,
    std::uint32_t HC,
    const BufRef& hyper_out,
    bool act_is_f16);

void encode_q4_ggml_embed_buf(
    OxilCommandStream& stream,
    const DFlashLinearDesc& emb,
    const BufRef& tok_ids_buf,
    std::uint32_t M,
    std::uint32_t H,
    std::uint32_t HC,
    const BufRef& hyper_out,
    bool act_is_f16);

void encode_q4_ggml_moe_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L);

void encode_q4_ggml_moe_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4PrefillScratch& psc,
    std::uint32_t M);

#endif

}  // namespace oxil::metal
