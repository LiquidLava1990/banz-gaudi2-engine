// The arithmetic of one steered row (core steering, BANZ_CORE_STEER), shared by the steer kernel
// (tpc_kernels/banz_steer_project_bf16.c) and every kernel that steers inside its own pass, so both give the same bytes.
// CPU form: engine/include/banz/core/steer/steer_ref.hpp. No special function tables.
#ifndef BANZ_STEER_ROW_H
#define BANZ_STEER_ROW_H

#define ST_FLAG_OP_ADD        1
#define ST_FLAG_PRESERVE_NORM 2
#define ST_FLAG_USE_PROBE     4
#define ST_FLAG_RAMP_GATE     8

#define ST_SWAP_GRP                                                                            \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline unsigned int st_f32_bits(float f) {
  union {
    float f;
    unsigned int u;
  } v;
  v.f = f;
  return v.u;
}

static inline int st_is_finite_f32(float f) {
  return ((st_f32_bits(f) & 0x7F800000u) != 0x7F800000u) ? 1 : 0;
}

// Pure-VPU 3-iter Newton-Raphson FMA rsqrt for strictly positive finite x (0 SFU LUTs, full 24-bit).
static inline float64 st_v_rsqrt_nr3(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return y;
}

static inline float64 st_san(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 st_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, ST_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

// The factor that gives h + delta * v the norm of h, from the row's sums; 1 when the row is not steered (eff_s 0).
static inline float64 st_norm_scale(const float64 eff_s, const float64 delta, const float64 dot_v,
                                    const float64 norm2_h, const float64 norm2_v) {
  const float64 norm2_new = v_f32_max_b(
      v_f32_mac_b(delta, v_f32_mac_b(delta, norm2_v, 2.0f * dot_v, 0), norm2_h, 0),
      (float64)1e-12f);
  const float64 sqrt_h    = norm2_h * st_v_rsqrt_nr3(norm2_h);
  const float64 rsqrt_new = st_v_rsqrt_nr3(norm2_new);
  const float64 raw_sc    = sqrt_h * rsqrt_new;
  const float64 scale     = v_f32_sel_grt_f32_b(norm2_h, (float64)1e-12f, raw_sc, (float64)1.0f);
  return v_f32_sel_eq_f32_b(eff_s, (float64)0.0f, (float64)1.0f, scale);
}

// bf16_rhne((h + delta * v) * scale) of 128 values; h itself when the row is not steered.
static inline bfloat128 st_apply_tile(const bfloat128 hb, const bfloat128 vb, const float64 eff_s, const float64 delta,
                                      const float64 v_scale) {
  const float64  zf = (float64)0.0f;
  const float128 hf = convert_bfloat128_to_float128(hb, SW_LINEAR);
  const float128 vf = convert_bfloat128_to_float128(vb, SW_LINEAR);
  const float64  o0 = v_f32_sel_eq_f32_b(eff_s, zf, hf.v1, v_f32_mac_b(vf.v1, delta, hf.v1, 0) * v_scale);
  const float64  o1 = v_f32_sel_eq_f32_b(eff_s, zf, hf.v2, v_f32_mac_b(vf.v2, delta, hf.v2, 0) * v_scale);
  return convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE);
}

#endif  // BANZ_STEER_ROW_H
