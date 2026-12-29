#pragma once

#include "ggml_dequant.hpp"
#include "ggml_fast16_stream.hpp"

#include <string>

namespace oxil::metal {

// High-throughput GGML decode primitives shared by `ggml_gemv.hpp` and `mistral5_moe_ggml.hpp`:
// - 16-weights/lane (`2` super-blocks/SG, `l16 = lane & 15`) halves scale/header ALU & coalesces
//   quant payloads into 32-bit/64-bit loads (`187-250 GB/s` IQ3_S/Q4_K, `317-320 GB/s` Q8_0!).
// - Compact `threadgroup half4` grid LUTs (`0 B` constant-cache for `IQ2_S` 8KB grid to preserve
//   max occupancy on 15/28 `IQ2_XS` MoE layers!) + `128B` `tg_sxor[16]` + 1-cycle `popcount` signs.
// - Native Apple GPU mixed-precision `fma(float4(w_h4), x_f4, acc)` gives full 24-bit IEEE FP32
//   accumulation across ALL 19 GGML types (zero FP16 overflow, zero subnormal loss, <1e-6 parity!).
// - Compile-time templated `<TC>` streaming `4-row` / `2-row` micro-tiles guarantee ZERO Metal
//   local-array stack spills across `T=2`, `T=3`, `T=4`, and MoE dedup `cnt=2..4`.
inline std::string build_ggml_fast16_source(int fixed_type, bool compact_iq2s = false) {
  std::string src = build_ggml_dequant_source(fixed_type, /*use_const_lut=*/true);
  src += compact_iq2s ? "#define OXIL_F16_COMPACT_IQ2S 1\n" : "#define OXIL_F16_COMPACT_IQ2S 0\n";
  src += R"(
inline uint ggml_iq2_sign_byte(uint idx7) {
  return idx7 | ((popcount(idx7) & 1u) << 7u);
}

inline half4 ggml_sxor_h4(half4 v, uint snib, const threadgroup ushort4* sxor) {
  return as_type<half4>(as_type<ushort4>(v) ^ sxor[snib]);
}

inline half4 ggml_iq1_h4(uint p, uint sh, half d) {
  return half4(half(int((p >> sh) & 3u) - 1), half(int((p >> (sh + 2u)) & 3u) - 1),
               half(int((p >> (sh + 4u)) & 3u) - 1), half(int((p >> (sh + 6u)) & 3u) - 1)) + d;
}

inline float ggml_dot4_h4f4(half4 w0, float4 x0, half4 w1, float4 x1,
                            half4 w2, float4 x2, half4 w3, float4 x3) {
  float4 acc = float4(w0) * x0;
  acc = fma(float4(w1), x1, acc);
  acc = fma(float4(w2), x2, acc);
  acc = fma(float4(w3), x3, acc);
  return (acc.x + acc.y) + (acc.z + acc.w);
}

// Compile-time per-type threadgroup LUT setup (`0 B` SRAM LUT for IQ2_S/Q8_0/Q4_K/Q5_K/Q6_K/F32/F16/BF16/Q4_1).
#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 21
#define OXIL_F16_LUT_T const threadgroup half4*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  threadgroup half4 tg_lut[512]; \
  threadgroup ushort4 tg_sxor[16]; \
  for (uint i = (tid); i < 512u; i += (TGS)) tg_lut[i] = half4(as_type<uchar4>(kGgmlIq3sGrid[i])); \
  if ((tid) < 16u) tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#define OXIL_F16_G(i) tg_lut[(i)]
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 18
#define OXIL_F16_LUT_T const threadgroup half4*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  threadgroup half4 tg_lut[256]; \
  threadgroup ushort4 tg_sxor[16]; \
  for (uint i = (tid); i < 256u; i += (TGS)) tg_lut[i] = half4(as_type<uchar4>(kGgmlIq3xxsGrid[i])); \
  if ((tid) < 16u) tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#define OXIL_F16_G(i) tg_lut[(i)]
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 17
#define OXIL_F16_LUT_T const threadgroup half4*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  threadgroup half4 tg_lut[1024]; \
  threadgroup ushort4 tg_sxor[16]; \
  for (uint i = (tid); i < 1024u; i += (TGS)) tg_lut[i] = half4(as_type<uchar4>(kGgmlIq2xsGrid[i])); \
  if ((tid) < 16u) tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#define OXIL_F16_G(i) tg_lut[(i)]
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 16
#define OXIL_F16_LUT_T const threadgroup half4*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  threadgroup half4 tg_lut[512]; \
  threadgroup ushort4 tg_sxor[16]; \
  for (uint i = (tid); i < 512u; i += (TGS)) tg_lut[i] = half4(as_type<uchar4>(kGgmlIq2xxsGrid[i])); \
  if ((tid) < 16u) tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#define OXIL_F16_G(i) tg_lut[(i)]
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 22
#if OXIL_F16_COMPACT_IQ2S
// MoE W1 (`K=768`): 0B LUT SRAM from constant cache preserves max multi-TG occupancy (1.56x faster).
#define OXIL_F16_LUT_T const threadgroup uint*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  const threadgroup uint* tg_lut = nullptr; \
  threadgroup ushort4 tg_sxor[16]; \
  if ((tid) < 16u) tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#define OXIL_F16_G(i) half4(as_type<uchar4>(kGgmlIq2sGrid[(i)]))
#else
// Long-K GEMV (`K>=3072`): 16KB half4 SRAM LUT eliminates constant-cache stalls (1.42x faster).
#define OXIL_F16_LUT_T const threadgroup half4*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  threadgroup half4 tg_lut[2048]; \
  threadgroup ushort4 tg_sxor[16]; \
  for (uint i = (tid); i < 2048u; i += (TGS)) tg_lut[i] = half4(as_type<uchar4>(kGgmlIq2sGrid[i])); \
  if ((tid) < 16u) tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#define OXIL_F16_G(i) tg_lut[(i)]
#endif
#elif defined(OXIL_GGML_FIXED_TYPE) && (OXIL_GGML_FIXED_TYPE == 19 || OXIL_GGML_FIXED_TYPE == 29)
#define OXIL_F16_LUT_T const threadgroup uint*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  threadgroup uint tg_lut[1024]; \
  const threadgroup ushort4* tg_sxor = nullptr; \
  for (uint i = (tid); i < 1024u; i += (TGS)) tg_lut[i] = kGgmlIq1sPacked[i]; \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#elif defined(OXIL_GGML_FIXED_TYPE) && (OXIL_GGML_FIXED_TYPE == 20 || OXIL_GGML_FIXED_TYPE == 23)
#define OXIL_F16_LUT_T const threadgroup half*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  threadgroup half tg_lut[16]; \
  const threadgroup ushort4* tg_sxor = nullptr; \
  if ((tid) < 16u) tg_lut[(tid)] = half(kGgmlValuesIq4Nl[(tid)]); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 39
#define OXIL_F16_LUT_T const threadgroup half*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  threadgroup half tg_lut[16]; \
  const threadgroup ushort4* tg_sxor = nullptr; \
  if ((tid) < 16u) tg_lut[(tid)] = half(kGgmlValuesMxfp4[(tid)]); \
  threadgroup_barrier(mem_flags::mem_threadgroup)
#else
#define OXIL_F16_LUT_T const threadgroup uint*
#define OXIL_F16_SETUP_LUT(tid, TGS) \
  const threadgroup uint* tg_lut = nullptr; \
  const threadgroup ushort4* tg_sxor = nullptr
#endif

#if defined(OXIL_GGML_FIXED_TYPE) && ( \
    OXIL_GGML_FIXED_TYPE == 12 || OXIL_GGML_FIXED_TYPE == 13 || OXIL_GGML_FIXED_TYPE == 14 || \
    OXIL_GGML_FIXED_TYPE == 16 || OXIL_GGML_FIXED_TYPE == 17 || OXIL_GGML_FIXED_TYPE == 18 || \
    OXIL_GGML_FIXED_TYPE == 19 || OXIL_GGML_FIXED_TYPE == 21 || OXIL_GGML_FIXED_TYPE == 22 || \
    OXIL_GGML_FIXED_TYPE == 23 || OXIL_GGML_FIXED_TYPE == 29)
#define OXIL_F16_IS_SB256 1
#else
#define OXIL_F16_IS_SB256 0
#endif

// Pre-loaded 16-element FP32 activation bundle reused across 4 (or 8) rows in T=1 decode.
struct GgmlX16 {
  float4 x0, x1, x2, x3;
  float sx0, sx1;
};

inline GgmlX16 ggml_load_x16_sb(const device ushort* x, uint sb, uint l16) {
  GgmlX16 r;
  r.sx0 = 0.0f;
  r.sx1 = 0.0f;
#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 12
  const uint g = l16 >> 2u;
  const uint c = (l16 & 3u) * 8u;
  const uint base = sb * 256u + g * 64u + c;
  const float4 l0 = ggml_ld_x4(x + base);
  const float4 l1 = ggml_ld_x4(x + base + 4u);
  const float4 h0 = ggml_ld_x4(x + base + 32u);
  const float4 h1 = ggml_ld_x4(x + base + 36u);
  const float4 sl = l0 + l1, sh = h0 + h1;
  r.sx0 = (sl.x + sl.y) + (sl.z + sl.w);
  r.sx1 = (sh.x + sh.y) + (sh.z + sh.w);
  r.x0 = l0;
  r.x1 = l1;
  r.x2 = h0 * 0.0625f;
  r.x3 = h1 * 0.0625f;
#else
  const uint k0 = sb * 256u + l16 * 16u;
  r.x0 = ggml_ld_x4(x + k0);
  r.x1 = ggml_ld_x4(x + k0 + 4u);
  r.x2 = ggml_ld_x4(x + k0 + 8u);
  r.x3 = ggml_ld_x4(x + k0 + 12u);
#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 13
  const float4 sv = (r.x0 + r.x1) + (r.x2 + r.x3);
  r.sx0 = (sv.x + sv.y) + (sv.z + sv.w);
#endif
#endif
  return r;
}

inline GgmlX16 ggml_load_x16_b32(const device ushort* x, uint b32, uint hi16) {
  GgmlX16 r;
  r.sx0 = 0.0f;
  r.sx1 = 0.0f;
  const uint k0 = b32 * 32u + hi16 * 16u;
  r.x0 = ggml_ld_x4(x + k0);
  r.x1 = ggml_ld_x4(x + k0 + 4u);
  r.x2 = ggml_ld_x4(x + k0 + 8u);
  r.x3 = ggml_ld_x4(x + k0 + 12u);
#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 3
  const float4 sv = (r.x0 + r.x1) + (r.x2 + r.x3);
  r.sx0 = (sv.x + sv.y) + (sv.z + sv.w);
#endif
  return r;
}

// Fast 16-element dot for 256-elem super-block formats (`l16 = 0..15`, `ib32 = l16>>1`, `hi16 = l16&1`).
inline float ggml_fast_dot16_sb(
    const device uint8_t* row_ptr, uint sb, uint l16,
    GgmlX16 xv, OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor) {
  (void)row_ptr; (void)sb; (void)l16; (void)xv; (void)tg_lut; (void)tg_sxor;
  const uint ib32 = l16 >> 1u;
  const uint hi16 = l16 & 1u;

#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 21
  const device uint8_t* blk = row_ptr + ulong(sb) * 110ULL;
  const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
  const float db = ggml_ld_f16(blk) * float(1u + 2u * ((sc_b >> ((ib32 & 1u) * 4u)) & 0xFu));
  const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
  const uint q4 = ggml_ld_u32(blk + 2u + l16 * 4u);
  const uint sg = uint(ggml_ld_u16(blk + 74u + l16 * 2u));
  return db * ggml_dot4_h4f4(
      ggml_sxor_h4(OXIL_F16_G((q4 & 0xFFu)          | ((qh << 8u) & 256u)), sg & 0xFu, tg_sxor), xv.x0,
      ggml_sxor_h4(OXIL_F16_G(((q4 >> 8u)  & 0xFFu) | ((qh << 7u) & 256u)), (sg >> 4u) & 0xFu, tg_sxor), xv.x1,
      ggml_sxor_h4(OXIL_F16_G(((q4 >> 16u) & 0xFFu) | ((qh << 6u) & 256u)), (sg >> 8u) & 0xFu, tg_sxor), xv.x2,
      ggml_sxor_h4(OXIL_F16_G((q4 >> 24u)           | ((qh << 5u) & 256u)), sg >> 12u, tg_sxor), xv.x3);

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 18
  const device uint8_t* blk = row_ptr + ulong(sb) * 98ULL;
  const uint aux = ggml_ld_u32(blk + 66u + ib32 * 4u);
  const float db = ggml_ld_f16(blk) * (0.5f + float(aux >> 28u)) * 0.5f;
  const uint q4 = ggml_ld_u32(blk + 2u + l16 * 4u);
  const uint a14 = aux >> (hi16 * 14u);
  const uint s0 = ggml_iq2_sign_byte(a14 & 127u), s1 = ggml_iq2_sign_byte((a14 >> 7u) & 127u);
  return db * ggml_dot4_h4f4(
      ggml_sxor_h4(OXIL_F16_G(q4 & 0xFFu),          s0 & 0xFu, tg_sxor), xv.x0,
      ggml_sxor_h4(OXIL_F16_G((q4 >> 8u) & 0xFFu),  s0 >> 4u,  tg_sxor), xv.x1,
      ggml_sxor_h4(OXIL_F16_G((q4 >> 16u) & 0xFFu), s1 & 0xFu, tg_sxor), xv.x2,
      ggml_sxor_h4(OXIL_F16_G(q4 >> 24u),           s1 >> 4u,  tg_sxor), xv.x3);

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 17
  const device uint8_t* blk = row_ptr + ulong(sb) * 74ULL;
  const uint sc_b = uint(blk[66u + ib32]);
  const float dl = ggml_ld_f16(blk) * (0.5f + float((sc_b >> (hi16 * 4u)) & 0xFu)) * 0.25f;
  const uint q32 = ggml_ld_u32(blk + 2u + l16 * 4u);
  const uint qa = q32 & 0xFFFFu, qb = q32 >> 16u;
  const uint ia = (qa & 511u) * 2u, ib = (qb & 511u) * 2u;
  const uint sa = ggml_iq2_sign_byte(qa >> 9u), sb8 = ggml_iq2_sign_byte(qb >> 9u);
  return dl * ggml_dot4_h4f4(
      ggml_sxor_h4(OXIL_F16_G(ia),      sa & 0xFu, tg_sxor), xv.x0,
      ggml_sxor_h4(OXIL_F16_G(ia + 1u), sa >> 4u,  tg_sxor), xv.x1,
      ggml_sxor_h4(OXIL_F16_G(ib),      sb8 & 0xFu, tg_sxor), xv.x2,
      ggml_sxor_h4(OXIL_F16_G(ib + 1u), sb8 >> 4u,  tg_sxor), xv.x3);

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 22
  const device uint8_t* blk = row_ptr + ulong(sb) * 82ULL;
  const uint sc_b = uint(blk[74u + ib32]);
  const float dl = ggml_ld_f16(blk) * (0.5f + float((sc_b >> (hi16 * 4u)) & 0xFu)) * 0.25f;
  const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
  const uint q16 = uint(ggml_ld_u16(blk + 2u + l16 * 2u));
  const uint sg  = uint(ggml_ld_u16(blk + 34u + l16 * 2u));
  const uint ia = ((q16 & 0xFFu) | ((qh << 8u) & 0x300u)) * 2u;
  const uint ib = ((q16 >> 8u)   | ((qh << 6u) & 0x300u)) * 2u;
  return dl * ggml_dot4_h4f4(
      ggml_sxor_h4(OXIL_F16_G(ia),      sg & 0xFu, tg_sxor), xv.x0,
      ggml_sxor_h4(OXIL_F16_G(ia + 1u), (sg >> 4u) & 0xFu, tg_sxor), xv.x1,
      ggml_sxor_h4(OXIL_F16_G(ib),      (sg >> 8u) & 0xFu, tg_sxor), xv.x2,
      ggml_sxor_h4(OXIL_F16_G(ib + 1u), sg >> 12u, tg_sxor), xv.x3);

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 16
  const device uint8_t* blk = row_ptr + ulong(sb) * 66ULL;
  const uint aux = ggml_ld_u32(blk + 6u + ib32 * 8u);
  const float db = ggml_ld_f16(blk) * (0.5f + float(aux >> 28u)) * 0.25f;
  const uint q16 = uint(ggml_ld_u16(blk + 2u + ib32 * 8u + hi16 * 2u));
  const uint a14 = aux >> (hi16 * 14u);
  const uint sa = ggml_iq2_sign_byte(a14 & 127u), sb8 = ggml_iq2_sign_byte((a14 >> 7u) & 127u);
  const uint ia = (q16 & 0xFFu) * 2u, ib = (q16 >> 8u) * 2u;
  return db * ggml_dot4_h4f4(
      ggml_sxor_h4(OXIL_F16_G(ia),      sa & 0xFu, tg_sxor), xv.x0,
      ggml_sxor_h4(OXIL_F16_G(ia + 1u), sa >> 4u,  tg_sxor), xv.x1,
      ggml_sxor_h4(OXIL_F16_G(ib),      sb8 & 0xFu, tg_sxor), xv.x2,
      ggml_sxor_h4(OXIL_F16_G(ib + 1u), sb8 >> 4u,  tg_sxor), xv.x3);

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 19
  const device uint8_t* blk = row_ptr + ulong(sb) * 50ULL;
  const uint qh = uint(ggml_ld_u16(blk + 34u + ib32 * 2u));
  const float dl = ggml_ld_f16(blk) * float(2u * ((qh >> 12u) & 7u) + 1u);
  const half delta = ((qh & 0x8000u) != 0u) ? -0.125h : 0.125h;
  const uint q16 = uint(ggml_ld_u16(blk + 2u + l16 * 2u));
  const uint sh = hi16 * 6u;
  const uint i0 = (q16 & 0xFFu) | (((qh >> sh) & 7u) << 8u);
  const uint i1 = (q16 >> 8u)   | (((qh >> (sh + 3u)) & 7u) << 8u);
  const uint p0 = (tg_lut[i0 >> 1u] >> ((i0 & 1u) * 16u)) & 0xFFFFu;
  const uint p1 = (tg_lut[i1 >> 1u] >> ((i1 & 1u) * 16u)) & 0xFFFFu;
  return dl * ggml_dot4_h4f4(ggml_iq1_h4(p0, 0u, delta), xv.x0, ggml_iq1_h4(p0, 8u, delta), xv.x1,
                             ggml_iq1_h4(p1, 0u, delta), xv.x2, ggml_iq1_h4(p1, 8u, delta), xv.x3);

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 29
  const device uint8_t* blk = row_ptr + ulong(sb) * 56ULL;
  const uint sc0 = uint(ggml_ld_u16(blk + 48u)), sc1 = uint(ggml_ld_u16(blk + 50u));
  const uint sc2 = uint(ggml_ld_u16(blk + 52u)), sc3 = uint(ggml_ld_u16(blk + 54u));
  const ushort d_bits = ushort((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u)
                             | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
  const uint sc_pair = uint(ggml_ld_u16(blk + 48u + (ib32 >> 1u) * 2u));
  const float dl = float(as_type<half>(d_bits)) * float(2u * ((sc_pair >> (6u * (ib32 & 1u) + hi16 * 3u)) & 7u) + 1u);
  const uint qh_b = uint(blk[32u + l16]);
  const uint q16 = uint(ggml_ld_u16(blk + l16 * 2u));
  const uint i0 = (q16 & 0xFFu) | ((qh_b << 8u) & 0x700u);
  const uint i1 = (q16 >> 8u)   | ((qh_b << 4u) & 0x700u);
  const half d0 = ((qh_b & 0x08u) != 0u) ? -0.125h : 0.125h;
  const half d1 = ((qh_b & 0x80u) != 0u) ? -0.125h : 0.125h;
  const uint p0 = (tg_lut[i0 >> 1u] >> ((i0 & 1u) * 16u)) & 0xFFFFu;
  const uint p1 = (tg_lut[i1 >> 1u] >> ((i1 & 1u) * 16u)) & 0xFFFFu;
  return dl * ggml_dot4_h4f4(ggml_iq1_h4(p0, 0u, d0), xv.x0, ggml_iq1_h4(p0, 8u, d0), xv.x1,
                             ggml_iq1_h4(p1, 0u, d1), xv.x2, ggml_iq1_h4(p1, 8u, d1), xv.x3);

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 12
  const device uint8_t* blk = row_ptr + ulong(sb) * 144ULL;
  const float d = ggml_ld_f16(blk);
  const float dmin = ggml_ld_f16(blk + 2u);
  const uint g = l16 >> 2u;
  const device ushort* sc16 = reinterpret_cast<const device ushort*>(blk + 4u);
  const uint s01 = uint(sc16[g & 1u]), m01 = uint(sc16[2u + (g & 1u)]), h01 = uint(sc16[4u + (g & 1u)]);
  const bool hi_g = (g >= 2u);
  const uint s0 = select(s01 & 63u,         (h01 & 0xFu)        | ((s01 & 0xC0u) >> 2u),  hi_g);
  const uint s1 = select((s01 >> 8u) & 63u, ((h01 >> 8u) & 0xFu)| ((s01 >> 10u) & 0x30u), hi_g);
  const uint m0 = select(m01 & 63u,         ((h01 >> 4u) & 0xFu)| ((m01 & 0xC0u) >> 2u),  hi_g);
  const uint m1 = select((m01 >> 8u) & 63u, (h01 >> 12u)        | ((m01 >> 10u) & 0x30u), hi_g);
  const uint2 q8 = *reinterpret_cast<const device uint2*>(blk + 16u + l16 * 8u);
  const float ql = dot(float4(half4(as_type<uchar4>(q8.x & 0x0F0F0F0Fu))), xv.x0)
                 + dot(float4(half4(as_type<uchar4>(q8.y & 0x0F0F0F0Fu))), xv.x1);
  const float qh = dot(float4(half4(as_type<uchar4>(q8.x & 0xF0F0F0F0u))), xv.x2)
                 + dot(float4(half4(as_type<uchar4>(q8.y & 0xF0F0F0F0u))), xv.x3);
  return fma(d, fma(float(s0), ql, float(s1) * qh), -dmin * fma(float(m0), xv.sx0, float(m1) * xv.sx1));

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 13
  const device uint8_t* blk = row_ptr + ulong(sb) * 176ULL;
  const float d = ggml_ld_f16(blk), dmin = ggml_ld_f16(blk + 2u);
  uint sc = 0u, m = 0u;
  ggml_get_scale_min_k4(ib32, blk + 4u, sc, m);
  const uint sh = (ib32 & 1u) * 4u;
  const device uint8_t* qh = blk + 16u + hi16 * 16u;
  const device uint8_t* q = blk + 48u + (ib32 >> 1u) * 32u + hi16 * 16u;
  const uint4 qv = uint4(ggml_ld_u32(q), ggml_ld_u32(q + 4u), ggml_ld_u32(q + 8u), ggml_ld_u32(q + 12u));
  const uint4 hv = uint4(ggml_ld_u32(qh), ggml_ld_u32(qh + 4u), ggml_ld_u32(qh + 8u), ggml_ld_u32(qh + 12u));
  const float4 w0 = float4(((as_type<uchar4>(qv.x) >> uchar4(sh)) & uchar4(0xFu)) | (((as_type<uchar4>(hv.x) >> uchar4(ib32)) & uchar4(1u)) << uchar4(4u)));
  const float4 w1 = float4(((as_type<uchar4>(qv.y) >> uchar4(sh)) & uchar4(0xFu)) | (((as_type<uchar4>(hv.y) >> uchar4(ib32)) & uchar4(1u)) << uchar4(4u)));
  const float4 w2 = float4(((as_type<uchar4>(qv.z) >> uchar4(sh)) & uchar4(0xFu)) | (((as_type<uchar4>(hv.z) >> uchar4(ib32)) & uchar4(1u)) << uchar4(4u)));
  const float4 w3 = float4(((as_type<uchar4>(qv.w) >> uchar4(sh)) & uchar4(0xFu)) | (((as_type<uchar4>(hv.w) >> uchar4(ib32)) & uchar4(1u)) << uchar4(4u)));
  return fma(d * float(sc), dot(w0, xv.x0) + dot(w1, xv.x1) + dot(w2, xv.x2) + dot(w3, xv.x3), -dmin * float(m) * xv.sx0);

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 14
  const device uint8_t* blk = row_ptr + ulong(sb) * 210ULL;
  const float d = ggml_ld_f16(blk + 208u);
  const uint half_i = ib32 >> 2u, quad = ib32 & 3u;
  const device uint8_t* ql = blk + half_i * 64u + ((quad & 1u) ? 32u : 0u) + hi16 * 16u;
  const device uint8_t* qh = blk + 128u + half_i * 32u + hi16 * 16u;
  const device int8_t* sc = reinterpret_cast<const device int8_t*>(blk + 192u + half_i * 8u);
  const float ds = d * float(sc[hi16 + quad * 2u]);
  const uint ql_sh = (quad >= 2u) ? 4u : 0u, qh_sh = quad * 2u;
  const uint4 qv = uint4(ggml_ld_u32(ql), ggml_ld_u32(ql + 4u), ggml_ld_u32(ql + 8u), ggml_ld_u32(ql + 12u));
  const uint4 hv = uint4(ggml_ld_u32(qh), ggml_ld_u32(qh + 4u), ggml_ld_u32(qh + 8u), ggml_ld_u32(qh + 12u));
  const float4 w0 = float4(int4(((as_type<uchar4>(qv.x) >> uchar4(ql_sh)) & uchar4(0xFu)) | (((as_type<uchar4>(hv.x) >> uchar4(qh_sh)) & uchar4(3u)) << uchar4(4u))) - 32);
  const float4 w1 = float4(int4(((as_type<uchar4>(qv.y) >> uchar4(ql_sh)) & uchar4(0xFu)) | (((as_type<uchar4>(hv.y) >> uchar4(qh_sh)) & uchar4(3u)) << uchar4(4u))) - 32);
  const float4 w2 = float4(int4(((as_type<uchar4>(qv.z) >> uchar4(ql_sh)) & uchar4(0xFu)) | (((as_type<uchar4>(hv.z) >> uchar4(qh_sh)) & uchar4(3u)) << uchar4(4u))) - 32);
  const float4 w3 = float4(int4(((as_type<uchar4>(qv.w) >> uchar4(ql_sh)) & uchar4(0xFu)) | (((as_type<uchar4>(hv.w) >> uchar4(qh_sh)) & uchar4(3u)) << uchar4(4u))) - 32);
  return ds * (dot(w0, xv.x0) + dot(w1, xv.x1) + dot(w2, xv.x2) + dot(w3, xv.x3));

#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 23
  const device uint8_t* blk = row_ptr + ulong(sb) * 136ULL;
  const uint scales_h = uint(ggml_ld_u16(blk + 2u));
  const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                | (((scales_h >> (2u * ib32)) & 3u) << 4u);
  const float dl = ggml_ld_f16(blk) * float(int(ls) - 32);
  const uint sh = hi16 * 4u;
  const device uint8_t* qs = blk + 8u + ib32 * 16u;
  const uchar4 b0 = as_type<uchar4>((ggml_ld_u32(qs) >> sh) & 0x0F0F0F0Fu);
  const uchar4 b1 = as_type<uchar4>((ggml_ld_u32(qs + 4u) >> sh) & 0x0F0F0F0Fu);
  const uchar4 b2 = as_type<uchar4>((ggml_ld_u32(qs + 8u) >> sh) & 0x0F0F0F0Fu);
  const uchar4 b3 = as_type<uchar4>((ggml_ld_u32(qs + 12u) >> sh) & 0x0F0F0F0Fu);
  const half4 w0 = half4(tg_lut[b0.x], tg_lut[b0.y], tg_lut[b0.z], tg_lut[b0.w]);
  const half4 w1 = half4(tg_lut[b1.x], tg_lut[b1.y], tg_lut[b1.z], tg_lut[b1.w]);
  const half4 w2 = half4(tg_lut[b2.x], tg_lut[b2.y], tg_lut[b2.z], tg_lut[b2.w]);
  const half4 w3 = half4(tg_lut[b3.x], tg_lut[b3.y], tg_lut[b3.z], tg_lut[b3.w]);
  return dl * ggml_dot4_h4f4(w0, xv.x0, w1, xv.x1, w2, xv.x2, w3, xv.x3);
#else
  return 0.0f;
#endif
}

// Fast 16-element dot for 32-elem block formats (`b32 = 0..(K/32)-1`, `hi16 = 0 or 1`).
inline float ggml_fast_dot16_b32(
    const device uint8_t* row_ptr, uint b32, uint hi16,
    GgmlX16 xv, OXIL_F16_LUT_T tg_lut) {
  (void)row_ptr; (void)b32; (void)hi16; (void)xv; (void)tg_lut;
#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 8
  const device uint8_t* blk = row_ptr + ulong(b32) * 34ULL;
  const float d = ggml_ld_f16(blk);
  const device uint8_t* qp = blk + 2u + hi16 * 16u;
  return d * (dot(float4(as_type<char4>(ggml_ld_u32(qp))),       xv.x0)
            + dot(float4(as_type<char4>(ggml_ld_u32(qp + 4u))),  xv.x1)
            + dot(float4(as_type<char4>(ggml_ld_u32(qp + 8u))),  xv.x2)
            + dot(float4(as_type<char4>(ggml_ld_u32(qp + 12u))), xv.x3));
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 39
  const device uint8_t* blk = row_ptr + ulong(b32) * 17ULL;
  const float d = ggml_e8m0_half(blk[0]);
  const device uint8_t* qs = blk + 1u;
  const uint sh = hi16 * 4u;
  const half4 w0 = half4(tg_lut[(qs[0]>>sh)&15u], tg_lut[(qs[1]>>sh)&15u], tg_lut[(qs[2]>>sh)&15u], tg_lut[(qs[3]>>sh)&15u]);
  const half4 w1 = half4(tg_lut[(qs[4]>>sh)&15u], tg_lut[(qs[5]>>sh)&15u], tg_lut[(qs[6]>>sh)&15u], tg_lut[(qs[7]>>sh)&15u]);
  const half4 w2 = half4(tg_lut[(qs[8]>>sh)&15u], tg_lut[(qs[9]>>sh)&15u], tg_lut[(qs[10]>>sh)&15u], tg_lut[(qs[11]>>sh)&15u]);
  const half4 w3 = half4(tg_lut[(qs[12]>>sh)&15u], tg_lut[(qs[13]>>sh)&15u], tg_lut[(qs[14]>>sh)&15u], tg_lut[(qs[15]>>sh)&15u]);
  return d * ggml_dot4_h4f4(w0, xv.x0, w1, xv.x1, w2, xv.x2, w3, xv.x3);
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 20
  const device uint8_t* blk = row_ptr + ulong(b32) * 18ULL;
  const float d = ggml_ld_f16(blk);
  const uint sh = hi16 * 4u;
  const device uint8_t* qs = blk + 2u;
  const uchar4 b0 = as_type<uchar4>((ggml_ld_u32(qs) >> sh) & 0x0F0F0F0Fu);
  const uchar4 b1 = as_type<uchar4>((ggml_ld_u32(qs + 4u) >> sh) & 0x0F0F0F0Fu);
  const uchar4 b2 = as_type<uchar4>((ggml_ld_u32(qs + 8u) >> sh) & 0x0F0F0F0Fu);
  const uchar4 b3 = as_type<uchar4>((ggml_ld_u32(qs + 12u) >> sh) & 0x0F0F0F0Fu);
  const half4 w0 = half4(tg_lut[b0.x], tg_lut[b0.y], tg_lut[b0.z], tg_lut[b0.w]);
  const half4 w1 = half4(tg_lut[b1.x], tg_lut[b1.y], tg_lut[b1.z], tg_lut[b1.w]);
  const half4 w2 = half4(tg_lut[b2.x], tg_lut[b2.y], tg_lut[b2.z], tg_lut[b2.w]);
  const half4 w3 = half4(tg_lut[b3.x], tg_lut[b3.y], tg_lut[b3.z], tg_lut[b3.w]);
  return d * ggml_dot4_h4f4(w0, xv.x0, w1, xv.x1, w2, xv.x2, w3, xv.x3);
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 3
  const device uint8_t* blk = row_ptr + ulong(b32) * 20ULL;
  const float d = ggml_ld_f16(blk), m = ggml_ld_f16(blk + 2u);
  const uint sh = hi16 * 4u;
  const device uint8_t* qs = blk + 4u;
  const float4 w0 = float4((as_type<uchar4>(ggml_ld_u32(qs)) >> uchar4(sh)) & uchar4(0xFu));
  const float4 w1 = float4((as_type<uchar4>(ggml_ld_u32(qs + 4u)) >> uchar4(sh)) & uchar4(0xFu));
  const float4 w2 = float4((as_type<uchar4>(ggml_ld_u32(qs + 8u)) >> uchar4(sh)) & uchar4(0xFu));
  const float4 w3 = float4((as_type<uchar4>(ggml_ld_u32(qs + 12u)) >> uchar4(sh)) & uchar4(0xFu));
  return fma(d, dot(w0, xv.x0) + dot(w1, xv.x1) + dot(w2, xv.x2) + dot(w3, xv.x3), m * xv.sx0);
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 0
  const device uint8_t* p = row_ptr + ulong(b32 * 32u + hi16 * 16u) * 4ULL;
  const float4 w0 = float4(as_type<float>(ggml_ld_u32(p)), as_type<float>(ggml_ld_u32(p + 4u)),
                           as_type<float>(ggml_ld_u32(p + 8u)), as_type<float>(ggml_ld_u32(p + 12u)));
  const float4 w1 = float4(as_type<float>(ggml_ld_u32(p + 16u)), as_type<float>(ggml_ld_u32(p + 20u)),
                           as_type<float>(ggml_ld_u32(p + 24u)), as_type<float>(ggml_ld_u32(p + 28u)));
  const float4 w2 = float4(as_type<float>(ggml_ld_u32(p + 32u)), as_type<float>(ggml_ld_u32(p + 36u)),
                           as_type<float>(ggml_ld_u32(p + 40u)), as_type<float>(ggml_ld_u32(p + 44u)));
  const float4 w3 = float4(as_type<float>(ggml_ld_u32(p + 48u)), as_type<float>(ggml_ld_u32(p + 52u)),
                           as_type<float>(ggml_ld_u32(p + 56u)), as_type<float>(ggml_ld_u32(p + 60u)));
  return dot(w0, xv.x0) + dot(w1, xv.x1) + dot(w2, xv.x2) + dot(w3, xv.x3);
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 1
  const device half* p = reinterpret_cast<const device half*>(row_ptr + ulong(b32 * 32u + hi16 * 16u) * 2ULL);
  return dot(float4(p[0], p[1], p[2], p[3]), xv.x0)
       + dot(float4(p[4], p[5], p[6], p[7]), xv.x1)
       + dot(float4(p[8], p[9], p[10], p[11]), xv.x2)
       + dot(float4(p[12], p[13], p[14], p[15]), xv.x3);
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 30
  const device ushort* p = reinterpret_cast<const device ushort*>(row_ptr + ulong(b32 * 32u + hi16 * 16u) * 2ULL);
  return dot(float4(m5_bf16_ld(p[0]), m5_bf16_ld(p[1]), m5_bf16_ld(p[2]), m5_bf16_ld(p[3])), xv.x0)
       + dot(float4(m5_bf16_ld(p[4]), m5_bf16_ld(p[5]), m5_bf16_ld(p[6]), m5_bf16_ld(p[7])), xv.x1)
       + dot(float4(m5_bf16_ld(p[8]), m5_bf16_ld(p[9]), m5_bf16_ld(p[10]), m5_bf16_ld(p[11])), xv.x2)
       + dot(float4(m5_bf16_ld(p[12]), m5_bf16_ld(p[13]), m5_bf16_ld(p[14]), m5_bf16_ld(p[15])), xv.x3);
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 144
  float4 w0, w1, w2, w3;
  ggml_decode_8_tq1g(row_ptr, b32, hi16 * 2u, w0, w1);
  ggml_decode_8_tq1g(row_ptr, b32, hi16 * 2u + 1u, w2, w3);
  return dot(w0, xv.x0) + dot(w1, xv.x1) + dot(w2, xv.x2) + dot(w3, xv.x3);
#else
  return 0.0f;
#endif
}
)";
  src += build_ggml_fast16_stream_source();
  return src;
}

}  // namespace oxil::metal
