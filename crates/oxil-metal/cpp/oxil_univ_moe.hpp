#pragma once

#include "oxil_encoder.hpp"

#include <cstdint>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

class OxilArena;

struct UnivBufDesc;
struct UnivLinearDesc;
struct UnivMoeDesc;
struct UnivGpuLinear;
struct UnivGpuNorm;
struct UnivGpuMoe;
struct UnivGpuLayer;
struct UnivShardMap;
struct UnivEngineImpl;
struct UnivAlignedSlabAlloc;

#ifdef __OBJC__

// Reads a single scalar tensor (`[1]`, F32 / BF16 / F16) from an mmap shard (`1.0f` if absent).
float univ_read_scalar_f32(
    const std::vector<UnivShardMap>& shards, const UnivBufDesc& d, float fallback = 1.0f);

// Converts a 1D vector (`[elems]`, F32 / BF16 / F16) into a pinned FP32 GPU buffer (e.g. `per_expert_scale`).
BufRef univ_map_vec_to_f32(
    UnivEngineImpl& eng, const std::vector<UnivShardMap>& shards, id<MTLDevice> dev,
    const UnivBufDesc& d, std::uint32_t elems);

// Compiles Gemma 4 MoE Metal PSOs lazily when any layer enables MoE.
void compile_univ_moe_psos(UnivEngineImpl& eng);

// Populates `gl.moe` from `ld.moe` using caller-supplied `map_lin` / `map_nrm` callbacks.
void univ_map_layer_moe(
    UnivEngineImpl& eng,
    std::vector<UnivShardMap>& shards,
    UnivAlignedSlabAlloc& slab,
    id<MTLDevice> dev,
    const UnivMoeDesc& md,
    std::uint32_t hidden_size,
    UnivGpuMoe& gm,
    UnivGpuLinear (*map_lin_fn)(UnivEngineImpl&, std::vector<UnivShardMap>&, UnivAlignedSlabAlloc&, id<MTLDevice>, const UnivLinearDesc&),
    UnivGpuNorm (*map_nrm_fn)(std::vector<UnivShardMap>&, UnivAlignedSlabAlloc&, id<MTLDevice>, const UnivBufDesc&, std::uint32_t));

// Encodes Gemma 4's parallel MoE branch (`router(attn_out)` + `pre_ffn_norm_2(attn_out)` +
// SwitchGeGLU + `post_ffn_norm_1(mlp_out) + post_ffn_norm_2(moe_out)` -> `mlp_out` in-place!).
void encode_univ_gemma4_moe_branch(
    OxilCommandStream& stream,
    OxilArena& arena,
    const UnivEngineImpl& eng,
    const UnivGpuLayer& ly,
    const BufRef& attn_out,
    const BufRef& mlp_out_inout,
    std::uint32_t m);

#endif

}  // namespace oxil::metal
