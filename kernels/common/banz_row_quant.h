// SPDX-License-Identifier: Apache-2.0
// The arithmetic of rows of BF16 to FP8 E4M3 with one FP32 scale a row, plain or after SwiGLU, 256 columns at a time, in
// the bytes of banz_swiglu_f8quant_bf16.c (modes 0 and 2, no clamp, steepness 1, no bias). No SFU LUT, no .rodata.
// Used by banz_row_quant_cut_bf16.c, banz_row_quant_plain_bf16.c and banz_scaled_swiglu_f8quant_f32.c.
#pragma once
#include "tpc_math_safe.h"

#define RQ_MAX 240.0f
#define RQ_INV_MAX (1.0f / 240.0f)
#define RQ_FLOOR 1e-12f

typedef struct {
  float64 v0, v1, v2, v3;
} rq_vals;  // 256 columns: even and odd lanes of the first 128, then of the second

static inline float64 rq_finite(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

// Columns col to col + 255 of a row; the second half is zero when `one_half` says that the width ends before it.
static inline rq_vals rq_load(tensor t, int5 at, int one_half) {
  const float128 a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, t));
  at[0] += 128;
  float128 b = {0};
  if (!one_half) b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, t));
  const rq_vals r = {rq_finite(a.v1), rq_finite(a.v2), rq_finite(b.v1), rq_finite(b.v2)};
  return r;
}

// g x sigmoid(g) x u of finite values. u + 0: banz_swiglu_f8quant_bf16.c adds a bias, which turns a zero with a minus into a
// plain one.
static inline rq_vals rq_glu(rq_vals g, const rq_vals u) {
  float64 s0, s1, s2, s3;
  TPC_SIGMOID_F32_QUAD(g.v0, g.v1, g.v2, g.v3, s0, s1, s2, s3);
  g.v0 = rq_finite((g.v0 * s0) * (u.v0 + 0.0f));
  g.v1 = rq_finite((g.v1 * s1) * (u.v1 + 0.0f));
  g.v2 = rq_finite((g.v2 * s2) * (u.v2 + 0.0f));
  g.v3 = rq_finite((g.v3 * s3) * (u.v3 + 0.0f));
  return g;
}

// The largest lane of x, in every lane.
static inline float64 rq_max_lanes(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, 0));
  #pragma clang loop unroll(full)
  for (unsigned int s = 4u; s > 0u; s >>= 1u) {
    x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)((128u + (g ^ s)) * 0x01010101u), 0, 0));
  }
  return x;
}

static inline bfloat128 rq_scaled(float64 a, float64 b, float64 inv) {
  const float64 x = v_f32_min_b(v_f32_max_b(a * inv, -RQ_MAX), RQ_MAX);
  const float64 y = v_f32_min_b(v_f32_max_b(b * inv, -RQ_MAX), RQ_MAX);
  return convert_float128_to_bfloat128((float128){x, y}, SW_RHNE);
}
