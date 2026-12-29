#pragma once

#include <string>

namespace oxil::metal {

// Streaming `T = 2..4` micro-tile helpers included by `ggml_fast16.hpp`:
// - Compact 16-weight headers (`GgmlW16Hdr`) + FP32/FP16/BF16 direct chunk loads (`ggml_hdr_w4_f`).
// - `InReg4x4_f32` compile-time `<TC>` / `<NR, CNT>` zero-spill vector FMA (`ggml_stream_4rows`,
//   `ggml_stream_nrows_ptrs`).
// - Pre-transposed `XT_h16` (`[K, 4]` half4 -> L1-resident!) `T == 4` micro-tile (`ggml_stream_4rows_xt`).
inline std::string build_ggml_fast16_stream_source() {
  return R"(
struct GgmlW16Hdr {
  float sc, sc1, m0, m1;
  uint q0, q1, sg, qh;
};

inline GgmlW16Hdr ggml_load_w16_hdr(const device uint8_t* row_ptr, uint idx_blk, uint sub) {
  GgmlW16Hdr h;
  h.sc = 1.0f; h.sc1 = 0.0f; h.m0 = 0.0f; h.m1 = 0.0f;
  h.q0 = 0u; h.q1 = 0u; h.sg = 0u; h.qh = 0u;
#if OXIL_F16_IS_SB256
  const uint sb = idx_blk, l16 = sub, ib32 = l16 >> 1u, hi16 = l16 & 1u;
  (void)ib32; (void)hi16;
#if OXIL_GGML_FIXED_TYPE == 21
  const device uint8_t* blk = row_ptr + ulong(sb) * 110ULL;
  const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
  h.sc = ggml_ld_f16(blk) * float(1u + 2u * ((sc_b >> ((ib32 & 1u) * 4u)) & 0xFu));
  h.qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
  h.q0 = ggml_ld_u32(blk + 2u + l16 * 4u);
  h.sg = uint(ggml_ld_u16(blk + 74u + l16 * 2u));
#elif OXIL_GGML_FIXED_TYPE == 18
  const device uint8_t* blk = row_ptr + ulong(sb) * 98ULL;
  const uint aux = ggml_ld_u32(blk + 66u + ib32 * 4u);
  h.sc = ggml_ld_f16(blk) * (0.5f + float(aux >> 28u)) * 0.5f;
  h.q0 = ggml_ld_u32(blk + 2u + l16 * 4u);
  const uint a14 = aux >> (hi16 * 14u);
  h.sg = ggml_iq2_sign_byte(a14 & 127u) | (ggml_iq2_sign_byte((a14 >> 7u) & 127u) << 8u);
#elif OXIL_GGML_FIXED_TYPE == 17
  const device uint8_t* blk = row_ptr + ulong(sb) * 74ULL;
  const uint sc_b = uint(blk[66u + ib32]);
  h.sc = ggml_ld_f16(blk) * (0.5f + float((sc_b >> (hi16 * 4u)) & 0xFu)) * 0.25f;
  const uint q32 = ggml_ld_u32(blk + 2u + l16 * 4u);
  const uint qa = q32 & 0xFFFFu, qb = q32 >> 16u;
  h.q0 = (qa & 511u) | ((qb & 511u) << 16u);
  h.sg = ggml_iq2_sign_byte(qa >> 9u) | (ggml_iq2_sign_byte(qb >> 9u) << 8u);
#elif OXIL_GGML_FIXED_TYPE == 22
  const device uint8_t* blk = row_ptr + ulong(sb) * 82ULL;
  const uint sc_b = uint(blk[74u + ib32]);
  h.sc = ggml_ld_f16(blk) * (0.5f + float((sc_b >> (hi16 * 4u)) & 0xFu)) * 0.25f;
  const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
  const uint q16 = uint(ggml_ld_u16(blk + 2u + l16 * 2u));
  h.q0 = ((q16 & 0xFFu) | ((qh << 8u) & 0x300u)) | (((q16 >> 8u) | ((qh << 6u) & 0x300u)) << 16u);
  h.sg = uint(ggml_ld_u16(blk + 34u + l16 * 2u));
#elif OXIL_GGML_FIXED_TYPE == 16
  const device uint8_t* blk = row_ptr + ulong(sb) * 66ULL;
  const uint aux = ggml_ld_u32(blk + 6u + ib32 * 8u);
  h.sc = ggml_ld_f16(blk) * (0.5f + float(aux >> 28u)) * 0.25f;
  const uint q16 = uint(ggml_ld_u16(blk + 2u + ib32 * 8u + hi16 * 2u));
  const uint a14 = aux >> (hi16 * 14u);
  h.q0 = (q16 & 0xFFu) | ((q16 >> 8u) << 16u);
  h.sg = ggml_iq2_sign_byte(a14 & 127u) | (ggml_iq2_sign_byte((a14 >> 7u) & 127u) << 8u);
#elif OXIL_GGML_FIXED_TYPE == 12
  const device uint8_t* blk = row_ptr + ulong(sb) * 144ULL;
  const float d = ggml_ld_f16(blk), dmin = ggml_ld_f16(blk + 2u);
  const uint g = l16 >> 2u;
  const device ushort* sc16 = reinterpret_cast<const device ushort*>(blk + 4u);
  const uint s01 = uint(sc16[g & 1u]), m01 = uint(sc16[2u + (g & 1u)]), h01 = uint(sc16[4u + (g & 1u)]);
  const bool hi_g = (g >= 2u);
  h.sc  = d * float(select(s01 & 63u,         (h01 & 0xFu)        | ((s01 & 0xC0u) >> 2u),  hi_g));
  h.sc1 = d * float(select((s01 >> 8u) & 63u, ((h01 >> 8u) & 0xFu)| ((s01 >> 10u) & 0x30u), hi_g));
  h.m0  = dmin * float(select(m01 & 63u,         ((h01 >> 4u) & 0xFu)| ((m01 & 0xC0u) >> 2u),  hi_g));
  h.m1  = dmin * float(select((m01 >> 8u) & 63u, (h01 >> 12u)        | ((m01 >> 10u) & 0x30u), hi_g));
  const uint2 q8 = *reinterpret_cast<const device uint2*>(blk + 16u + l16 * 8u);
  h.q0 = q8.x; h.q1 = q8.y;
#elif OXIL_GGML_FIXED_TYPE == 19
  const device uint8_t* blk = row_ptr + ulong(sb) * 50ULL;
  const uint qh = uint(ggml_ld_u16(blk + 34u + ib32 * 2u));
  h.sc = ggml_ld_f16(blk) * float(2u * ((qh >> 12u) & 7u) + 1u);
  const uint q16 = uint(ggml_ld_u16(blk + 2u + l16 * 2u));
  const uint sh = hi16 * 6u;
  h.q0 = (q16 & 0xFFu) | (((qh >> sh) & 7u) << 8u);
  h.q1 = (q16 >> 8u)   | (((qh >> (sh + 3u)) & 7u) << 8u);
  h.qh = ((qh & 0x8000u) != 0u) ? 3u : 0u;
#elif OXIL_GGML_FIXED_TYPE == 29
  const device uint8_t* blk = row_ptr + ulong(sb) * 56ULL;
  const uint sc0 = uint(ggml_ld_u16(blk + 48u)), sc1 = uint(ggml_ld_u16(blk + 50u));
  const uint sc2 = uint(ggml_ld_u16(blk + 52u)), sc3 = uint(ggml_ld_u16(blk + 54u));
  const ushort d_bits = ushort((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u)
                             | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
  const uint sc_pair = uint(ggml_ld_u16(blk + 48u + (ib32 >> 1u) * 2u));
  h.sc = float(as_type<half>(d_bits)) * float(2u * ((sc_pair >> (6u * (ib32 & 1u) + hi16 * 3u)) & 7u) + 1u);
  const uint qh_b = uint(blk[32u + l16]);
  const uint q16 = uint(ggml_ld_u16(blk + l16 * 2u));
  h.q0 = (q16 & 0xFFu) | ((qh_b << 8u) & 0x700u);
  h.q1 = (q16 >> 8u)   | ((qh_b << 4u) & 0x700u);
  h.qh = (((qh_b & 0x08u) != 0u) ? 1u : 0u) | (((qh_b & 0x80u) != 0u) ? 2u : 0u);
#elif OXIL_GGML_FIXED_TYPE == 23
  const device uint8_t* blk = row_ptr + ulong(sb) * 136ULL;
  const uint scales_h = uint(ggml_ld_u16(blk + 2u));
  const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                | (((scales_h >> (2u * ib32)) & 3u) << 4u);
  h.sc = ggml_ld_f16(blk) * float(int(ls) - 32);
  const uint sh = hi16 * 4u;
  const device uint8_t* qs = blk + 8u + ib32 * 16u;
  h.q0 = (ggml_ld_u32(qs) >> sh) & 0x0F0F0F0Fu;
  h.q1 = (ggml_ld_u32(qs + 4u) >> sh) & 0x0F0F0F0Fu;
  h.sg = (ggml_ld_u32(qs + 8u) >> sh) & 0x0F0F0F0Fu;
  h.qh = (ggml_ld_u32(qs + 12u) >> sh) & 0x0F0F0F0Fu;
#endif
#else
  const uint b32 = idx_blk, hi16 = sub;
  (void)b32; (void)hi16;
#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 8
  const device uint8_t* blk = row_ptr + ulong(b32) * 34ULL;
  h.sc = ggml_ld_f16(blk);
  const device uint8_t* qp = blk + 2u + hi16 * 16u;
  h.q0 = ggml_ld_u32(qp);      h.q1 = ggml_ld_u32(qp + 4u);
  h.sg = ggml_ld_u32(qp + 8u); h.qh = ggml_ld_u32(qp + 12u);
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 20
  const device uint8_t* blk = row_ptr + ulong(b32) * 18ULL;
  h.sc = ggml_ld_f16(blk);
  const device uint8_t* qs = blk + 2u;
  const uint sh = hi16 * 4u;
  h.q0 = (ggml_ld_u32(qs) >> sh) & 0x0F0F0F0Fu;
  h.q1 = (ggml_ld_u32(qs + 4u) >> sh) & 0x0F0F0F0Fu;
  h.sg = (ggml_ld_u32(qs + 8u) >> sh) & 0x0F0F0F0Fu;
  h.qh = (ggml_ld_u32(qs + 12u) >> sh) & 0x0F0F0F0Fu;
#elif defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 39
  const device uint8_t* blk = row_ptr + ulong(b32) * 17ULL;
  h.sc = ggml_e8m0_half(blk[0]);
  const device uint8_t* qs = blk + 1u;
  const uint sh = hi16 * 4u;
  h.q0 = uint((qs[0]>>sh)&15u) | (uint((qs[1]>>sh)&15u)<<8u) | (uint((qs[2]>>sh)&15u)<<16u) | (uint((qs[3]>>sh)&15u)<<24u);
  h.q1 = uint((qs[4]>>sh)&15u) | (uint((qs[5]>>sh)&15u)<<8u) | (uint((qs[6]>>sh)&15u)<<16u) | (uint((qs[7]>>sh)&15u)<<24u);
  h.sg = uint((qs[8]>>sh)&15u) | (uint((qs[9]>>sh)&15u)<<8u) | (uint((qs[10]>>sh)&15u)<<16u) | (uint((qs[11]>>sh)&15u)<<24u);
  h.qh = uint((qs[12]>>sh)&15u)| (uint((qs[13]>>sh)&15u)<<8u)| (uint((qs[14]>>sh)&15u)<<16u)| (uint((qs[15]>>sh)&15u)<<24u);
#endif
#endif
  return h;
}

#if defined(OXIL_GGML_FIXED_TYPE) && ( \
    OXIL_GGML_FIXED_TYPE == 0  || OXIL_GGML_FIXED_TYPE == 1  || OXIL_GGML_FIXED_TYPE == 8  || \
    OXIL_GGML_FIXED_TYPE == 12 || OXIL_GGML_FIXED_TYPE == 16 || OXIL_GGML_FIXED_TYPE == 17 || \
    OXIL_GGML_FIXED_TYPE == 18 || OXIL_GGML_FIXED_TYPE == 19 || OXIL_GGML_FIXED_TYPE == 20 || \
    OXIL_GGML_FIXED_TYPE == 21 || OXIL_GGML_FIXED_TYPE == 22 || OXIL_GGML_FIXED_TYPE == 23 || \
    OXIL_GGML_FIXED_TYPE == 29 || OXIL_GGML_FIXED_TYPE == 30 || OXIL_GGML_FIXED_TYPE == 39)
#define OXIL_F16_HAS_STREAM_T4 1
#else
#define OXIL_F16_HAS_STREAM_T4 0
#endif

#if OXIL_F16_HAS_STREAM_T4
inline half4 ggml_hdr_w4_h(GgmlW16Hdr h, uint c, OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor) {
  (void)tg_lut; (void)tg_sxor;
#if OXIL_GGML_FIXED_TYPE == 21
  const uint idx = ((h.q0 >> (c * 8u)) & 0xFFu) | ((h.qh << (8u - c)) & 256u);
  return ggml_sxor_h4(OXIL_F16_G(idx), (h.sg >> (c * 4u)) & 0xFu, tg_sxor);
#elif OXIL_GGML_FIXED_TYPE == 18
  return ggml_sxor_h4(OXIL_F16_G((h.q0 >> (c * 8u)) & 0xFFu), (h.sg >> (c * 4u)) & 0xFu, tg_sxor);
#elif OXIL_GGML_FIXED_TYPE == 17 || OXIL_GGML_FIXED_TYPE == 22 || OXIL_GGML_FIXED_TYPE == 16
  const uint idx = ((c < 2u) ? (h.q0 & 0xFFFFu) : (h.q0 >> 16u)) * 2u + (c & 1u);
  return ggml_sxor_h4(OXIL_F16_G(idx), (h.sg >> (c * 4u)) & 0xFu, tg_sxor);
#elif OXIL_GGML_FIXED_TYPE == 19 || OXIL_GGML_FIXED_TYPE == 29
  const uint i = (c < 2u) ? h.q0 : h.q1;
  const uint p = (tg_lut[i >> 1u] >> ((i & 1u) * 16u)) & 0xFFFFu;
  return ggml_iq1_h4(p, (c & 1u) * 8u, (((h.qh >> (c >> 1u)) & 1u) != 0u) ? -0.125h : 0.125h);
#elif OXIL_GGML_FIXED_TYPE == 12
  if (c == 0u) return half4(as_type<uchar4>(h.q0 & 0x0F0F0F0Fu));
  if (c == 1u) return half4(as_type<uchar4>(h.q1 & 0x0F0F0F0Fu));
  if (c == 2u) return half4(as_type<uchar4>(h.q0 & 0xF0F0F0F0u));
  return half4(as_type<uchar4>(h.q1 & 0xF0F0F0F0u));
#elif OXIL_GGML_FIXED_TYPE == 20 || OXIL_GGML_FIXED_TYPE == 23 || OXIL_GGML_FIXED_TYPE == 39
  const uchar4 b = as_type<uchar4>((c == 0u) ? h.q0 : ((c == 1u) ? h.q1 : ((c == 2u) ? h.sg : h.qh)));
  return half4(tg_lut[b.x], tg_lut[b.y], tg_lut[b.z], tg_lut[b.w]);
#elif OXIL_GGML_FIXED_TYPE == 8
  return half4(as_type<char4>((c == 0u) ? h.q0 : ((c == 1u) ? h.q1 : ((c == 2u) ? h.sg : h.qh))));
#else
  return half4(0.0h);
#endif
}

inline float4 ggml_hdr_w4_f(
    const device uint8_t* w, uint idx_blk, uint sub, GgmlW16Hdr h, uint c,
    OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor) {
  (void)w; (void)idx_blk; (void)sub; (void)h; (void)c; (void)tg_lut; (void)tg_sxor;
#if OXIL_GGML_FIXED_TYPE == 0
  const device uint8_t* p = w + ulong(idx_blk * 32u + sub * 16u + c * 4u) * 4ULL;
  return float4(as_type<float>(ggml_ld_u32(p)), as_type<float>(ggml_ld_u32(p + 4u)),
                as_type<float>(ggml_ld_u32(p + 8u)), as_type<float>(ggml_ld_u32(p + 12u)));
#elif OXIL_GGML_FIXED_TYPE == 1
  const device half* p = reinterpret_cast<const device half*>(w + ulong(idx_blk * 32u + sub * 16u + c * 4u) * 2ULL);
  return float4(p[0], p[1], p[2], p[3]);
#elif OXIL_GGML_FIXED_TYPE == 30
  const device ushort* p = reinterpret_cast<const device ushort*>(w + ulong(idx_blk * 32u + sub * 16u + c * 4u) * 2ULL);
  return float4(m5_bf16_ld(p[0]), m5_bf16_ld(p[1]), m5_bf16_ld(p[2]), m5_bf16_ld(p[3]));
#else
  return float4(ggml_hdr_w4_h(h, c, tg_lut, tg_sxor));
#endif
}

inline float4 ggml_fma4_w4(float4 wf, float4 x0, float4 x1, float4 x2, float4 x3, float4 acc) {
  acc = fma(float4(wf.x), x0, acc); acc = fma(float4(wf.y), x1, acc);
  acc = fma(float4(wf.z), x2, acc); acc = fma(float4(wf.w), x3, acc);
  return acc;
}

template <uint TC>
inline void ggml_stream_4rows(
    const device uint8_t* w0, const device uint8_t* w1,
    const device uint8_t* w2, const device uint8_t* w3,
    uint idx_blk, uint sub, const device ushort* x, ulong ks,
    OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor,
    thread float4 (&a)[4]) {
  const GgmlW16Hdr h0 = ggml_load_w16_hdr(w0, idx_blk, sub);
  const GgmlW16Hdr h1 = ggml_load_w16_hdr(w1, idx_blk, sub);
  const GgmlW16Hdr h2 = ggml_load_w16_hdr(w2, idx_blk, sub);
  const GgmlW16Hdr h3 = ggml_load_w16_hdr(w3, idx_blk, sub);
#if OXIL_GGML_FIXED_TYPE == 12
  const device ushort* p = x + ulong(idx_blk * 256u + (sub >> 2u) * 64u + (sub & 3u) * 8u);
  const GgmlW16Hdr hs[4] = {h0, h1, h2, h3};
  float4 ql[4] = {0.0f, 0.0f, 0.0f, 0.0f}, qh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float4 sx0 = 0.0f, sx1 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const uint off = (c < 2u) ? (c * 4u) : (32u + (c - 2u) * 4u);
    const float4 t0 = ggml_ld_x4(p + off);
    const float4 t1 = (TC > 1u) ? ggml_ld_x4(p + ks + off) : float4(0.0f);
    const float4 t2 = (TC > 2u) ? ggml_ld_x4(p + 2ULL * ks + off) : float4(0.0f);
    const float4 t3 = (TC > 3u) ? ggml_ld_x4(p + 3ULL * ks + off) : float4(0.0f);
    const float4 v0 = float4(t0.x, t1.x, t2.x, t3.x), v1 = float4(t0.y, t1.y, t2.y, t3.y);
    const float4 v2 = float4(t0.z, t1.z, t2.z, t3.z), v3 = float4(t0.w, t1.w, t2.w, t3.w);
    if (c < 2u) sx0 += (v0 + v1) + (v2 + v3); else sx1 += (v0 + v1) + (v2 + v3);
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const float4 wf = float4(ggml_hdr_w4_h(hs[r], c, tg_lut, tg_sxor));
      if (c < 2u) ql[r] = ggml_fma4_w4(wf, v0, v1, v2, v3, ql[r]);
      else        qh[r] = ggml_fma4_w4(wf, v0, v1, v2, v3, qh[r]);
    }
  }
#pragma unroll
  for (uint r = 0u; r < 4u; ++r)
    a[r] += hs[r].sc * ql[r] + (hs[r].sc1 * 0.0625f) * qh[r] - hs[r].m0 * sx0 - hs[r].m1 * sx1;
#else
#if OXIL_F16_IS_SB256
  const device ushort* p = x + ulong(idx_blk * 256u + sub * 16u);
#else
  const device ushort* p = x + ulong(idx_blk * 32u + sub * 16u);
#endif
  float4 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const device ushort* pc = p + c * 4u;
    const float4 t0 = ggml_ld_x4(pc);
    const float4 t1 = (TC > 1u) ? ggml_ld_x4(pc + ks) : float4(0.0f);
    const float4 t2 = (TC > 2u) ? ggml_ld_x4(pc + 2ULL * ks) : float4(0.0f);
    const float4 t3 = (TC > 3u) ? ggml_ld_x4(pc + 3ULL * ks) : float4(0.0f);
    const float4 v0 = float4(t0.x, t1.x, t2.x, t3.x), v1 = float4(t0.y, t1.y, t2.y, t3.y);
    const float4 v2 = float4(t0.z, t1.z, t2.z, t3.z), v3 = float4(t0.w, t1.w, t2.w, t3.w);
    s0 = ggml_fma4_w4(ggml_hdr_w4_f(w0, idx_blk, sub, h0, c, tg_lut, tg_sxor), v0, v1, v2, v3, s0);
    s1 = ggml_fma4_w4(ggml_hdr_w4_f(w1, idx_blk, sub, h1, c, tg_lut, tg_sxor), v0, v1, v2, v3, s1);
    s2 = ggml_fma4_w4(ggml_hdr_w4_f(w2, idx_blk, sub, h2, c, tg_lut, tg_sxor), v0, v1, v2, v3, s2);
    s3 = ggml_fma4_w4(ggml_hdr_w4_f(w3, idx_blk, sub, h3, c, tg_lut, tg_sxor), v0, v1, v2, v3, s3);
  }
  a[0] = fma(float4(h0.sc), s0, a[0]); a[1] = fma(float4(h1.sc), s1, a[1]);
  a[2] = fma(float4(h2.sc), s2, a[2]); a[3] = fma(float4(h3.sc), s3, a[3]);
#endif
}

inline void ggml_stream_4rows_xt(
    const device uint8_t* w0, const device uint8_t* w1,
    const device uint8_t* w2, const device uint8_t* w3,
    uint idx_blk, uint sub, const device half4* xt,
    OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor,
    thread float4 (&a)[4]) {
  const GgmlW16Hdr h0 = ggml_load_w16_hdr(w0, idx_blk, sub);
  const GgmlW16Hdr h1 = ggml_load_w16_hdr(w1, idx_blk, sub);
  const GgmlW16Hdr h2 = ggml_load_w16_hdr(w2, idx_blk, sub);
  const GgmlW16Hdr h3 = ggml_load_w16_hdr(w3, idx_blk, sub);
#if OXIL_GGML_FIXED_TYPE == 12
  const uint base = idx_blk * 256u + (sub >> 2u) * 64u + (sub & 3u) * 8u;
  const GgmlW16Hdr hs[4] = {h0, h1, h2, h3};
  float4 ql[4] = {0.0f, 0.0f, 0.0f, 0.0f}, qh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float4 sx0 = 0.0f, sx1 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const uint kc = base + ((c < 2u) ? (c * 4u) : (32u + (c - 2u) * 4u));
    const float4 v0 = float4(xt[kc]), v1 = float4(xt[kc + 1u]);
    const float4 v2 = float4(xt[kc + 2u]), v3 = float4(xt[kc + 3u]);
    if (c < 2u) sx0 += (v0 + v1) + (v2 + v3); else sx1 += (v0 + v1) + (v2 + v3);
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const float4 wf = float4(ggml_hdr_w4_h(hs[r], c, tg_lut, tg_sxor));
      if (c < 2u) ql[r] = ggml_fma4_w4(wf, v0, v1, v2, v3, ql[r]);
      else        qh[r] = ggml_fma4_w4(wf, v0, v1, v2, v3, qh[r]);
    }
  }
#pragma unroll
  for (uint r = 0u; r < 4u; ++r)
    a[r] += hs[r].sc * ql[r] + (hs[r].sc1 * 0.0625f) * qh[r] - hs[r].m0 * sx0 - hs[r].m1 * sx1;
#else
#if OXIL_F16_IS_SB256
  const uint k_base = idx_blk * 256u + sub * 16u;
#else
  const uint k_base = idx_blk * 32u + sub * 16u;
#endif
  float4 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const uint kc = k_base + c * 4u;
    const float4 v0 = float4(xt[kc]), v1 = float4(xt[kc + 1u]);
    const float4 v2 = float4(xt[kc + 2u]), v3 = float4(xt[kc + 3u]);
    s0 = ggml_fma4_w4(ggml_hdr_w4_f(w0, idx_blk, sub, h0, c, tg_lut, tg_sxor), v0, v1, v2, v3, s0);
    s1 = ggml_fma4_w4(ggml_hdr_w4_f(w1, idx_blk, sub, h1, c, tg_lut, tg_sxor), v0, v1, v2, v3, s1);
    s2 = ggml_fma4_w4(ggml_hdr_w4_f(w2, idx_blk, sub, h2, c, tg_lut, tg_sxor), v0, v1, v2, v3, s2);
    s3 = ggml_fma4_w4(ggml_hdr_w4_f(w3, idx_blk, sub, h3, c, tg_lut, tg_sxor), v0, v1, v2, v3, s3);
  }
  a[0] = fma(float4(h0.sc), s0, a[0]); a[1] = fma(float4(h1.sc), s1, a[1]);
  a[2] = fma(float4(h2.sc), s2, a[2]); a[3] = fma(float4(h3.sc), s3, a[3]);
#endif
}

template <uint NR, uint CNT>
inline void ggml_stream_nrows_ptrs(
    const device uint8_t* w_base, ulong row_b, uint idx_blk, uint sub,
    const device ushort* x0, const device ushort* x1,
    const device ushort* x2, const device ushort* x3,
    OXIL_F16_LUT_T tg_lut, const threadgroup ushort4* tg_sxor,
    thread float4 (&a)[NR]) {
  (void)x2; (void)x3;
  GgmlW16Hdr hs[NR];
#pragma unroll
  for (uint r = 0u; r < NR; ++r) hs[r] = ggml_load_w16_hdr(w_base + ulong(r) * row_b, idx_blk, sub);
#if OXIL_GGML_FIXED_TYPE == 12
  const uint base = idx_blk * 256u + (sub >> 2u) * 64u + (sub & 3u) * 8u;
  float4 ql[NR], qh[NR];
#pragma unroll
  for (uint r = 0u; r < NR; ++r) { ql[r] = 0.0f; qh[r] = 0.0f; }
  float4 sx0 = 0.0f, sx1 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const uint off = base + ((c < 2u) ? (c * 4u) : (32u + (c - 2u) * 4u));
    const float4 t0 = ggml_ld_x4(x0 + off);
    const float4 t1 = (CNT > 1u) ? ggml_ld_x4(x1 + off) : float4(0.0f);
    const float4 t2 = (CNT > 2u) ? ggml_ld_x4(x2 + off) : float4(0.0f);
    const float4 t3 = (CNT > 3u) ? ggml_ld_x4(x3 + off) : float4(0.0f);
    const float4 v0 = float4(t0.x, t1.x, t2.x, t3.x), v1 = float4(t0.y, t1.y, t2.y, t3.y);
    const float4 v2 = float4(t0.z, t1.z, t2.z, t3.z), v3 = float4(t0.w, t1.w, t2.w, t3.w);
    if (c < 2u) sx0 += (v0 + v1) + (v2 + v3); else sx1 += (v0 + v1) + (v2 + v3);
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      const float4 wf = float4(ggml_hdr_w4_h(hs[r], c, tg_lut, tg_sxor));
      if (c < 2u) ql[r] = ggml_fma4_w4(wf, v0, v1, v2, v3, ql[r]);
      else        qh[r] = ggml_fma4_w4(wf, v0, v1, v2, v3, qh[r]);
    }
  }
#pragma unroll
  for (uint r = 0u; r < NR; ++r)
    a[r] += hs[r].sc * ql[r] + (hs[r].sc1 * 0.0625f) * qh[r] - hs[r].m0 * sx0 - hs[r].m1 * sx1;
#else
#if OXIL_F16_IS_SB256
  const uint base = idx_blk * 256u + sub * 16u;
#else
  const uint base = idx_blk * 32u + sub * 16u;
#endif
  float4 s[NR];
#pragma unroll
  for (uint r = 0u; r < NR; ++r) s[r] = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const uint off = base + c * 4u;
    const float4 t0 = ggml_ld_x4(x0 + off);
    const float4 t1 = (CNT > 1u) ? ggml_ld_x4(x1 + off) : float4(0.0f);
    const float4 t2 = (CNT > 2u) ? ggml_ld_x4(x2 + off) : float4(0.0f);
    const float4 t3 = (CNT > 3u) ? ggml_ld_x4(x3 + off) : float4(0.0f);
    const float4 v0 = float4(t0.x, t1.x, t2.x, t3.x), v1 = float4(t0.y, t1.y, t2.y, t3.y);
    const float4 v2 = float4(t0.z, t1.z, t2.z, t3.z), v3 = float4(t0.w, t1.w, t2.w, t3.w);
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      const float4 wf = ggml_hdr_w4_f(w_base + ulong(r) * row_b, idx_blk, sub, hs[r], c, tg_lut, tg_sxor);
      s[r] = ggml_fma4_w4(wf, v0, v1, v2, v3, s[r]);
    }
  }
#pragma unroll
  for (uint r = 0u; r < NR; ++r) a[r] = fma(float4(hs[r].sc), s[r], a[r]);
#endif
}
#endif  // OXIL_F16_HAS_STREAM_T4
)";
}

}  // namespace oxil::metal
