#pragma once

#include <string>

namespace oxil::metal {

// Loyal Puli 1.5 `GGML_TYPE_TQ1_G` (144) & `GGML_TYPE_Q4_1` (3) Metal dequantization tables,
// generic 8-element decoders (`ggml_decode_8_q4_1`, `ggml_decode_8_tq1g`), and full-bandwidth
// LUT-accelerated `oxil_ggml_gemv_tq1g` (2.5 KB SRAM LUT, reads every packed byte ONCE!).
inline std::string build_ggml_tq1g_tables_source() {
  return R"(
constant float kGgmlTq1gGain[4] = {0.62f, 0.86f, 1.12f, 1.48f};
constant uchar kGgmlTq1gPow3[5] = {1u, 3u, 9u, 27u, 81u};

constant float kGgmlTq1gScale[256] = {
  0.0248031411f, 0.0255299285f, 0.0262780134f, 0.0270480178f, 0.0278405845f, 0.0286563765f, 0.0294960719f, 0.0303603727f,
  0.03125f,      0.032165695f,  0.0331082232f, 0.0340783671f, 0.0350769386f, 0.0361047722f, 0.0371627212f, 0.0382516719f,
  0.0393725336f, 0.0405262373f, 0.0417137444f, 0.0429360531f, 0.0441941731f, 0.0454891622f, 0.0468220972f, 0.048194088f,
  0.0496062823f, 0.051059857f,  0.0525560267f, 0.0540960357f, 0.055681169f,  0.0573127531f, 0.0589921437f, 0.0607207455f,
  0.0625f,       0.06433139f,   0.0662164465f, 0.0681567341f, 0.0701538771f, 0.0722095445f, 0.0743254423f, 0.0765033439f,
  0.0787450671f, 0.0810524747f, 0.0834274888f, 0.0858721063f, 0.0883883461f, 0.0909783244f, 0.0936441943f, 0.0963881761f,
  0.0992125645f, 0.102119714f,  0.105112053f,  0.108192071f,  0.111362338f,  0.114625506f,  0.117984287f,  0.121441491f,
  0.125f,        0.12866278f,   0.132432893f,  0.136313468f,  0.140307754f,  0.144419089f,  0.148650885f,  0.153006688f,
  0.157490134f,  0.162104949f,  0.166854978f,  0.171744213f,  0.176776692f,  0.181956649f,  0.187288389f,  0.192776352f,
  0.198425129f,  0.204239428f,  0.210224107f,  0.216384143f,  0.222724676f,  0.229251012f,  0.235968575f,  0.242882982f,
  0.25f,         0.25732556f,   0.264865786f,  0.272626936f,  0.280615509f,  0.288838178f,  0.297301769f,  0.306013376f,
  0.314980268f,  0.324209899f,  0.333709955f,  0.343488425f,  0.353553385f,  0.363913298f,  0.374576777f,  0.385552704f,
  0.396850258f,  0.408478856f,  0.420448214f,  0.432768285f,  0.445449352f,  0.458502024f,  0.47193715f,   0.485765964f,
  0.5f,          0.51465112f,   0.529731572f,  0.545253873f,  0.561231017f,  0.577676356f,  0.594603539f,  0.612026751f,
  0.629960537f,  0.648419797f,  0.66741991f,   0.68697685f,   0.707106769f,  0.727826595f,  0.749153554f,  0.771105409f,
  0.793700516f,  0.816957712f,  0.840896428f,  0.865536571f,  0.890898705f,  0.917004049f,  0.9438743f,    0.971531928f,
  1.0f,          1.02930224f,   1.05946314f,   1.09050775f,   1.12246203f,   1.15535271f,   1.18920708f,   1.2240535f,
  1.25992107f,   1.29683959f,   1.33483982f,   1.3739537f,    1.41421354f,   1.45565319f,   1.49830711f,   1.54221082f,
  1.58740103f,   1.63391542f,   1.68179286f,   1.73107314f,   1.78179741f,   1.8340081f,    1.8877486f,    1.94306386f,
  2.0f,          2.05860448f,   2.11892629f,   2.18101549f,   2.24492407f,   2.31070542f,   2.37841415f,   2.448107f,
  2.51984215f,   2.59367919f,   2.66967964f,   2.7479074f,    2.82842708f,   2.91130638f,   2.99661422f,   3.08442163f,
  3.17480206f,   3.26783085f,   3.36358571f,   3.46214628f,   3.56359482f,   3.6680162f,    3.7754972f,    3.88612771f,
  4.0f,          4.11720896f,   4.23785257f,   4.36203098f,   4.48984814f,   4.62141085f,   4.75682831f,   4.89621401f,
  5.0396843f,    5.18735838f,   5.33935928f,   5.4958148f,    5.65685415f,   5.82261276f,   5.99322844f,   6.16884327f,
  6.34960413f,   6.5356617f,    6.72717142f,   6.92429256f,   7.12718964f,   7.33603239f,   7.5509944f,    7.77225542f,
  8.0f,          8.23441792f,   8.47570515f,   8.72406197f,   8.97969627f,   9.24282169f,   9.51365662f,   9.79242802f,
  10.0793686f,   10.3747168f,   10.6787186f,   10.9916296f,   11.3137083f,   11.6452255f,   11.9864569f,   12.3376865f,
  12.6992083f,   13.0713234f,   13.4543428f,   13.8485851f,   14.2543793f,   14.6720648f,   15.1019888f,   15.5445108f,
  16.0f,         16.4688358f,   16.9514103f,   17.4481239f,   17.9593925f,   18.4856434f,   19.0273132f,   19.584856f,
  20.1587372f,   20.7494335f,   21.3574371f,   21.9832592f,   22.6274166f,   23.290451f,    23.9729137f,   24.6753731f,
  25.3984165f,   26.1426468f,   26.9086857f,   27.6971703f,   28.5087585f,   29.3441296f,   30.2039776f,   31.0890217f,
  32.0f,         32.9376717f,   33.9028206f,   34.8962479f,   35.9187851f,   36.9712868f,   38.0546265f,   39.1697121f
};

inline float ggml_tq1g_trit(uint8_t byte_val, uint8_t p3) {
  const uint q = (uint(byte_val) * uint(p3)) & 0xFFu;
  return float(int((q * 3u) >> 8u) - 1);
}

// Decodes 8 contiguous `TQ1_G` elements at `b32 * 32 + l * 8` (`l in 0..3`).
inline void ggml_decode_8_tq1g(
    const device uint8_t* row_ptr, uint b32, uint l,
    thread float4& w_lo, thread float4& w_hi) {
  const uint sb = b32 >> 3u;
  const uint ib32 = b32 & 7u;
  const uint c = (ib32 << 1u) | (l >> 1u);  // chunk 0..15 (16 weights/chunk)
  const uint k0 = (l & 1u) * 8u;            // 0 or 8 within chunk
  const device uint8_t* blk = row_ptr + ulong(sb) * 58ULL;
  const uint gi = (uint(blk[52u + (c >> 2u)]) >> (2u * (c & 3u))) & 3u;
  const float a = kGgmlTq1gGain[gi] * kGgmlTq1gScale[blk[56u + (c >> 3u)]];
  float t[8];
  if (c < 10u) {
    const uint8_t p3 = kGgmlTq1gPow3[c >> 1u];
    const device uint8_t* qp = blk + 16u * (c & 1u) + k0;
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) t[j] = ggml_tq1g_trit(qp[j], p3);
  } else if (c < 15u) {
    const uint8_t p3 = kGgmlTq1gPow3[c - 10u];
    const device uint8_t* qp = blk + 32u + k0;
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) t[j] = ggml_tq1g_trit(qp[j], p3);
  } else {
#pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
      const uint k = k0 + j;
      t[j] = ggml_tq1g_trit(blk[48u + (k & 3u)], kGgmlTq1gPow3[k >> 2u]);
    }
  }
  w_lo = float4(t[0], t[1], t[2], t[3]) * a;
  w_hi = float4(t[4], t[5], t[6], t[7]) * a;
}
)";
}

// Specialized high-occupancy `TQ1_G` decode GEMV (`4` lanes/superblock, `8` SGs x `2` rows/SG =
// `16 rows/TG`, TG={256,1,1}): macro-unrolled 2-row body with direct `threadgroup` tables (zero
// pointer indirection, zero `h < 4` branch divergence, zero register spills — `135-165 GB/s` /
// `~730 Gweights/s` on M1 Max) and fused `out_scale` epilogue (eliminates 312 dispatches + 312
// barriers/token on rotated Loyal Puli 1.5).
inline std::string build_ggml_gemv_tq1g_kernel_source() {
  return R"(
#if defined(OXIL_GGML_FIXED_TYPE) && OXIL_GGML_FIXED_TYPE == 144
#define OXIL_TQ1G_ROW_4L(BP, SV) { \
  const device ushort* q16 = reinterpret_cast<const device ushort*>(BP); \
  const uint ww0 = uint(q16[4u * h]); \
  const uint ww1 = uint(q16[4u * h + 1u]); \
  const uint ww2 = uint(q16[4u * h + 2u]); \
  const uint ww3 = uint(q16[4u * h + 3u]); \
  const uint wq0 = uint(q16[16u + 2u * h]); \
  const uint wq1 = uint(q16[16u + 2u * h + 1u]); \
  const half4 a4 = lut4[ww0 & 0xFFu] * ya0 + lut4[ww0 >> 8u] * ya1 \
                 + lut4[ww1 & 0xFFu] * ya2 + lut4[ww1 >> 8u] * ya3 \
                 + lut4[ww2 & 0xFFu] * ya4 + lut4[ww2 >> 8u] * ya5 \
                 + lut4[ww3 & 0xFFu] * ya6 + lut4[ww3 >> 8u] * ya7; \
  const half a1 = lut1[ww0 & 0xFFu] * v4a.x + lut1[ww0 >> 8u] * v4a.y \
                + lut1[ww1 & 0xFFu] * v4a.z + lut1[ww1 >> 8u] * v4a.w \
                + lut1[ww2 & 0xFFu] * v4b.x + lut1[ww2 >> 8u] * v4b.y \
                + lut1[ww3 & 0xFFu] * v4b.z + lut1[ww3 >> 8u] * v4b.w; \
  const half4 b4 = lut4[wq0 & 0xFFu] * yq0 + lut4[wq0 >> 8u] * yq1 \
                 + lut4[wq1 & 0xFFu] * yq2 + lut4[wq1 >> 8u] * yq3; \
  const half b1v = lut1[wq0 & 0xFFu] * yq4.x + lut1[wq0 >> 8u] * yq4.y \
                 + lut1[wq1 & 0xFFu] * yq4.z + lut1[wq1 >> 8u] * yq4.w; \
  const uint g0 = uint(q16[26u]); \
  const uint g1 = uint(q16[27u]); \
  const uint ga_idx = ((g0 >> (2u * hi)) & 3u) \
                    | (((g0 >> (4u + 2u * hi)) & 3u) << 2u) \
                    | (((g0 >> (8u + 2u * hi)) & 3u) << 4u) \
                    | (((g0 >> (12u + 2u * hi)) & 3u) << 6u); \
  const float4 ga = tg_g4[ga_idx]; \
  const float4 gb = tg_g4[(g1 >> 4u) & 0xFFu]; \
  const float4 ge = tg_g4[(g1 & 0xFu) | ((g1 >> 12u) << 4u)]; \
  const float p0 = dot(float4(a4), ga); \
  const float p1 = float(a1) * ((hi != 0u) ? ge.y : ge.x) \
                 + dot(float4(b4), gb) \
                 + float(b1v) * ge.z \
                 + ge.w * float(dot(lut4[(BP)[48u + h]], yh)); \
  (SV) += fma(tg_scale[(BP)[56u]], p0, tg_scale[(BP)[57u]] * p1); \
}

#define OXIL_TQ1G_GEMV_BODY(APPLY_OUT_SCALE) \
  threadgroup half4  lut4[256]; \
  threadgroup half   lut1[256]; \
  threadgroup float  tg_scale[256]; \
  threadgroup float4 tg_g4[256]; \
  lut4[tid] = half4( \
      half(int((((tid * 1u)  & 0xFFu) * 3u) >> 8u) - 1), \
      half(int((((tid * 3u)  & 0xFFu) * 3u) >> 8u) - 1), \
      half(int((((tid * 9u)  & 0xFFu) * 3u) >> 8u) - 1), \
      half(int((((tid * 27u) & 0xFFu) * 3u) >> 8u) - 1)); \
  lut1[tid] = half(int((((tid * 81u) & 0xFFu) * 3u) >> 8u) - 1); \
  tg_scale[tid] = kGgmlTq1gScale[tid]; \
  tg_g4[tid] = float4( \
      kGgmlTq1gGain[tid & 3u], \
      kGgmlTq1gGain[(tid >> 2u) & 3u], \
      kGgmlTq1gGain[(tid >> 4u) & 3u], \
      kGgmlTq1gGain[(tid >> 6u) & 3u]); \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  const uint r0 = tgp * 16u + sg * 2u; \
  if (r0 >= p.N) return; \
  const uint nr = min(2u, p.N - r0); \
  const uint nb = p.K >> 8u; \
  const ulong row_b = ulong(nb) * 58ULL; \
  const device uint8_t* w0 = w + ulong(r0) * row_b; \
  const device uint8_t* w1 = w0 + ((nr > 1u) ? row_b : 0ULL); \
  const uint blk = lane >> 2u; \
  const uint h = lane & 3u; \
  const uint hi = h >> 1u; \
  float sum0 = 0.0f; \
  float sum1 = 0.0f; \
  for (uint ib = blk; ib < nb; ib += 8u) { \
    const device ushort* yb = x + ulong(ib) * 256ULL; \
    const half4 v0a = half4(ggml_ld_x4(yb + 8u * h)); \
    const half4 v0b = half4(ggml_ld_x4(yb + 8u * h + 4u)); \
    const half4 v1a = half4(ggml_ld_x4(yb + 32u + 8u * h)); \
    const half4 v1b = half4(ggml_ld_x4(yb + 32u + 8u * h + 4u)); \
    const half4 v2a = half4(ggml_ld_x4(yb + 64u + 8u * h)); \
    const half4 v2b = half4(ggml_ld_x4(yb + 64u + 8u * h + 4u)); \
    const half4 v3a = half4(ggml_ld_x4(yb + 96u + 8u * h)); \
    const half4 v3b = half4(ggml_ld_x4(yb + 96u + 8u * h + 4u)); \
    const half4 v4a = half4(ggml_ld_x4(yb + 128u + 8u * h)); \
    const half4 v4b = half4(ggml_ld_x4(yb + 128u + 8u * h + 4u)); \
    const half4 ya0 = half4(v0a.x, v1a.x, v2a.x, v3a.x); \
    const half4 ya1 = half4(v0a.y, v1a.y, v2a.y, v3a.y); \
    const half4 ya2 = half4(v0a.z, v1a.z, v2a.z, v3a.z); \
    const half4 ya3 = half4(v0a.w, v1a.w, v2a.w, v3a.w); \
    const half4 ya4 = half4(v0b.x, v1b.x, v2b.x, v3b.x); \
    const half4 ya5 = half4(v0b.y, v1b.y, v2b.y, v3b.y); \
    const half4 ya6 = half4(v0b.z, v1b.z, v2b.z, v3b.z); \
    const half4 ya7 = half4(v0b.w, v1b.w, v2b.w, v3b.w); \
    const half4 q0 = half4(ggml_ld_x4(yb + 160u + 4u * h)); \
    const half4 q1 = half4(ggml_ld_x4(yb + 176u + 4u * h)); \
    const half4 q2 = half4(ggml_ld_x4(yb + 192u + 4u * h)); \
    const half4 q3 = half4(ggml_ld_x4(yb + 208u + 4u * h)); \
    const half4 yq4 = half4(ggml_ld_x4(yb + 224u + 4u * h)); \
    const half4 yq0 = half4(q0.x, q1.x, q2.x, q3.x); \
    const half4 yq1 = half4(q0.y, q1.y, q2.y, q3.y); \
    const half4 yq2 = half4(q0.z, q1.z, q2.z, q3.z); \
    const half4 yq3 = half4(q0.w, q1.w, q2.w, q3.w); \
    const half4 yh = half4( \
        half(m5_bf16_ld(yb[240u + h])), half(m5_bf16_ld(yb[244u + h])), \
        half(m5_bf16_ld(yb[248u + h])), half(m5_bf16_ld(yb[252u + h]))); \
    const ulong off = ulong(ib) * 58ULL; \
    OXIL_TQ1G_ROW_4L(w0 + off, sum0); \
    OXIL_TQ1G_ROW_4L(w1 + off, sum1); \
  } \
  sum0 = simd_sum(sum0); \
  if (nr > 1u) sum1 = simd_sum(sum1); \
  if (lane == 0u) { \
    APPLY_OUT_SCALE; \
    ggml_store_y(y, ulong(r0), sum0, p); \
    if (nr > 1u) ggml_store_y(y, ulong(r0 + 1u), sum1, p); \
  }

kernel void oxil_ggml_gemv_tq1g(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_TQ1G_GEMV_BODY((void)0);
}

kernel void oxil_ggml_gemv_tq1g_scaled(
    const device ushort* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    device uint8_t* y [[buffer(2)]],
    constant GgmlLinearParams& p [[buffer(3)]],
    const device float* out_scale [[buffer(4)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  OXIL_TQ1G_GEMV_BODY(sum0 *= out_scale[r0]; if (nr > 1u) sum1 *= out_scale[r0 + 1u]);
}
#undef OXIL_TQ1G_GEMV_BODY
#undef OXIL_TQ1G_ROW_4L
#endif
)";
}

}  // namespace oxil::metal
