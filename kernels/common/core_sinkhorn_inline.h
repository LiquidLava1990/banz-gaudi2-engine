// SPDX-License-Identifier: Apache-2.0
#ifndef BANZ_CORE_SINKHORN_INLINE_H
#define BANZ_CORE_SINKHORN_INLINE_H

#include "tpc_math_safe.h"

// Each lane owns one independent 4 x 4 matrix. A nonpositive or unordered
// denominator contributes zero. Both Newton operations must be fused.
static inline float64 core_sink_inverse(float64 denom) {
  const float64 one = 1.0f;
  const float64 safe = v_f32_sel_grt_f32_b(denom, 0.0f, denom, one);
  float64 estimate = (float64)v_i32_sub_b((int64)0x7ef127ea, (int64)safe);
  #pragma clang loop unroll(disable)
  for (int step = 0; step < 3; ++step) {
    const float64 residual = v_f32_mac_b(-safe, estimate, one, 0);
    estimate = v_f32_mac_b(estimate, residual, estimate, 0);
  }
  return v_f32_sel_grt_f32_b(denom, 0.0f, estimate, (float64)0.0f);
}

// The first row pass with a positive floor uses an unshifted denominator.
// All subsequent passes add epsilon only to the denominator.
static inline void core_sink_pass(float64 *matrix, int columns, float epsilon,
                                  int first, float floor_value, int separate) {
  const int stride = columns ? 4 : 1;
  #pragma clang loop unroll(disable)
  for (int line = 0; line < 4; ++line) {
    const int i = columns ? line : line * 4;
    const float64 a = matrix[i], b = matrix[i + stride];
    const float64 c = matrix[i + 2 * stride], d = matrix[i + 3 * stride];
    const float64 total = (a + b) + (c + d);
    const float64 scale = core_sink_inverse(first ? total : total + epsilon);
    if (first && separate) {
      matrix[i]              = v_f32_add_b(floor_value, a * scale);
      matrix[i + stride]     = v_f32_add_b(floor_value, b * scale);
      matrix[i + 2 * stride] = v_f32_add_b(floor_value, c * scale);
      matrix[i + 3 * stride] = v_f32_add_b(floor_value, d * scale);
    } else if (first) {
      matrix[i]              = a * scale + floor_value;
      matrix[i + stride]     = b * scale + floor_value;
      matrix[i + 2 * stride] = c * scale + floor_value;
      matrix[i + 3 * stride] = d * scale + floor_value;
    } else {
      matrix[i]              = a * scale;
      matrix[i + stride]     = b * scale;
      matrix[i + 2 * stride] = c * scale;
      matrix[i + 3 * stride] = d * scale;
    }
  }
}

static inline float64 core_sink_max4(float64 a, float64 b, float64 c, float64 d) {
  return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

static inline void core_sink_balance(float64 *matrix, float pre_eps,
                                     float sink_eps, int iterations, int separate) {
  float64 peak[4];
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 4; ++i) {
    const int k = 4 * i;
    peak[i] = core_sink_max4(matrix[k], matrix[k+1], matrix[k+2], matrix[k+3]);
  }
  const int positive = pre_eps > 0.0f;
  const float64 common = core_sink_max4(peak[0], peak[1], peak[2], peak[3]);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 4; ++i) {
    const int k = 4 * i;
    const float64 shift = positive ? peak[i] : common;
    float64 a, b, c, d;
    TPC_EXP_NEG_F32_QUAD(matrix[k] - shift, matrix[k+1] - shift,
                         matrix[k+2] - shift, matrix[k+3] - shift, a, b, c, d);
    matrix[k] = a;
    matrix[k+1] = b;
    matrix[k+2] = c;
    matrix[k+3] = d;
  }
  if (positive) core_sink_pass(matrix, 0, sink_eps, 1, pre_eps, separate);
  #pragma clang loop unroll(disable)
  for (int n = 0; n < iterations; ++n) {
    if (!positive || n != 0) core_sink_pass(matrix, 0, sink_eps, 0, 0.0f, 0);
    core_sink_pass(matrix, 1, sink_eps, 0, 0.0f, 0);
  }
}

static inline void core_sink_store(tensor dst, int token, int field,
                                   int active, float64 value) {
  const int5 at = {token, field, 0, 0, 0};
  if (active == 64) v_f32_st_tnsr(at, dst, value, 0);
  else v_f32_st_tnsr_partial(at, dst, value, (char)(active - 1), 0, 0);
}

// Consume 24 projection vectors in place. The last 16 become the matrix.
// The tensor entry rounds scale and bias separately. The fused entry
// retains the compiler's native contraction policy for the same expression.
static inline void core_sinkhorn_tile(float64 *mix, float64 mean_square,
                                      float pre_scale, float post_scale, float matrix_scale,
                                      const float __attribute__((address_space(1))) *bias, int token, int active,
                                      tensor pre_out, tensor post_out, tensor comb_out,
                                      float rms_eps, float pre_eps, float sink_eps,
                                      float post_mult, int iterations, int separate) {
  const float64 inv = tpc_rsqrt_f32_safe(mean_square + rms_eps);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 24; ++k) {
    const float scale = k < 4 ? pre_scale : (k < 8 ? post_scale : matrix_scale);
    const float64 normalized = mix[k] * inv;
    if (separate) mix[k] = v_f32_add_b(bias[k], v_f32_mul_b(scale, normalized));
    else mix[k] = normalized * scale + bias[k];
  }
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 8; k += 4) {
    float64 a, b, c, d;
    TPC_SIGMOID_F32_QUAD(mix[k], mix[k+1], mix[k+2], mix[k+3], a, b, c, d);
    if (k == 0) {
      core_sink_store(pre_out, token, 0, active, a + pre_eps);
      core_sink_store(pre_out, token, 1, active, b + pre_eps);
      core_sink_store(pre_out, token, 2, active, c + pre_eps);
      core_sink_store(pre_out, token, 3, active, d + pre_eps);
    } else {
      core_sink_store(post_out, token, 0, active, post_mult * a);
      core_sink_store(post_out, token, 1, active, post_mult * b);
      core_sink_store(post_out, token, 2, active, post_mult * c);
      core_sink_store(post_out, token, 3, active, post_mult * d);
    }
  }
  core_sink_balance(mix + 8, pre_eps, sink_eps, iterations, separate);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 16; ++k)
    core_sink_store(comb_out, token, k, active, mix[k+8]);
}

static inline float64 core_sink_load(tensor src, int token, int field, int active) {
  const int5 at = {token, field, 0, 0, 0};
  if (active == 64) return v_f32_ld_tnsr_b(at, src, SW_L0CS);
  return v_f32_ld_tnsr_partial_b(at, src, (char)(active - 1), 0, 0);
}

// Optional tensor entry for a single owner of [0,rows). Supply 24 VLM vectors.
static inline void core_sinkhorn_all(tensor mixes, tensor ms, tensor scale, tensor base,
                                     tensor pre, tensor post, tensor comb, int rows,
                                     float rms_eps, float pre_eps, float sink_eps,
                                     float post_mult, int iterations, float64 *work) {
  if (rows <= 0 || (int)get_dim_size(mixes, 0) < rows || (int)get_dim_size(ms, 0) < rows ||
      (int)get_dim_size(mixes, 1) < 24 || (int)get_dim_size(scale, 0) < 3 ||
      (int)get_dim_size(base, 0) < 24) return;
  const float s0 = s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, scale));
  const float s1 = s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, scale));
  const float s2 = s_f32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, scale));
  static float bias[24];
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 24; ++k)
    bias[k] = s_f32_ld_g(gen_addr((int5){k, 0, 0, 0, 0}, base));
  #pragma clang loop unroll(disable)
  for (int t = 0; t < rows;) {
    const int active = s_i32_min(rows - t, 64);
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 24; ++k) work[k] = core_sink_load(mixes, t, k, active);
    core_sinkhorn_tile(work, core_sink_load(ms, t, 0, active), s0, s1, s2, bias,
                       t, active, pre, post, comb, rms_eps, pre_eps, sink_eps,
                       post_mult, iterations, 1);
    t += active;
  }
}
#endif
