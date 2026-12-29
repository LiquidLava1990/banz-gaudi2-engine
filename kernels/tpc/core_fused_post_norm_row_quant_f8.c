// SPDX-License-Identifier: Apache-2.0
// One row per index. Keep one BF16 row on the core, reusing its tiles for x,
// the updated stream, then the exact input of the plain quant. No HBM scratch.
#include "../common/banz_row_quant.h"

// Use the same reduction tree and compensated sum as banz_norm_add_norm_bf16.
static inline float64 lane_sum(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, (uchar256)((128u + (g ^ 4u)) * 0x01010101u), 0, 0);
  x = x + v_f32_shuffle_b(x, (uchar256)((128u + (g ^ 2u)) * 0x01010101u), 0, 0);
  return x + v_f32_shuffle_b(x, (uchar256)((128u + (g ^ 1u)) * 0x01010101u), 0, 0);
}
#define v_f32_reduce_add(x) lane_sum(x)
#include "../src/norm_math.h"
#undef v_f32_reduce_add

#define MAX_TILES 60
__local__ bfloat128 kept[MAX_TILES];

// Each norm rounds before the gain only for zero offset, and always after it.
static inline bfloat128 scaled(bfloat128 value, float64 inv, tensor weight, int col, float offset) {
  const float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight));
  const float128 gain = v_f32_add_x2_b(w, offset, offset, 0);
  float128 f = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(value), inv, inv, 0);
  if (offset == 0.0f) f = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(f, SW_RHNE));
  return convert_float128_to_bfloat128(v_f32_mul_x2_b(f, gain.v1, gain.v2, 0), SW_RHNE);
}

void main(tensor x, tensor residual, tensor post_gamma, tensor gamma, tensor residual_out, tensor codes, tensor scales,
          float post_eps, float post_offset, float eps, float offset) {
  const int width = (int)get_dim_size(x, 0);
  if (width <= 0 || width > MAX_TILES * 128 || (width & 127) != 0 ||
      (int)get_dim_size(residual, 0) != width || (int)get_dim_size(residual_out, 0) != width ||
      (int)get_dim_size(codes, 0) != width || (int)get_dim_size(post_gamma, 0) != width || (int)get_dim_size(gamma, 0) != width) return;
  const int5 begin = get_index_space_offset(), size = get_index_space_size();
  const int rows = s_i32_min(begin[0] + size[0], (int)get_dim_size(x, 1));
  if ((int)get_dim_size(residual, 1) < rows || (int)get_dim_size(residual_out, 1) < rows ||
      (int)get_dim_size(codes, 1) < rows || (int)get_dim_size(scales, 0) < rows) return;
  const float64 inv_width = tpc_rcp_nonneg_f32((float64)(float)width);
  const int tiles = width >> 7;
  #pragma clang loop unroll(disable)
  for (int row = begin[0]; row < rows; ++row) {
    float128 sum = {0.0f, 0.0f};
    #pragma clang loop unroll(disable)
    for (int t = 0; t < tiles; ++t) {
      const bfloat128 v = v_bf16_ld_tnsr_b((int5){t << 7, row, 0, 0, 0}, x);
      sum = v_bf16_mac_acc32_b(v, v, sum);
      kept[t] = v;
    }
    const float64 post_inv = tpc_rsqrt_f32_safe(norm_sum_squares(sum) * inv_width + post_eps);
    sum = (float128){0.0f, 0.0f};
    #pragma clang loop unroll(disable)
    for (int t = 0; t < tiles; ++t) {
      const int5 at = (int5){t << 7, row, 0, 0, 0};
      const float128 y = v_convert_bf16_to_f32_all_b(scaled(kept[t], post_inv, post_gamma, t << 7, post_offset));
      const float128 old = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, residual));
      const bfloat128 now = convert_float128_to_bfloat128(v_f32_add_x2_b(y, old.v1, old.v2, 0), SW_RHNE);
      sum = v_bf16_mac_acc32_b(now, now, sum);
      kept[t] = now;
      v_bf16_st_tnsr(at, residual_out, now);
    }
    const float64 inv = tpc_rsqrt_f32_safe(norm_sum_squares(sum) * inv_width + eps);
    float64 peak = 0.0f;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < tiles; ++t) {
      const bfloat128 norm = scaled(kept[t], inv, gamma, t << 7, offset);
      kept[t] = norm;
      const float128 f = v_convert_bf16_to_f32_all_b(norm);
      peak = v_f32_max_b(peak, v_f32_max_b(v_f32_abs_b(rq_finite(f.v1)), v_f32_abs_b(rq_finite(f.v2))));
    }
    const float64 scale = v_f32_max_b(rq_max_lanes(peak) * RQ_INV_MAX, RQ_FLOOR);
    const float64 qinv = tpc_rcp_nonneg_f32(scale);
    v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, scales, scale, 0, 0, 0);
    #pragma clang loop unroll(disable)
    for (int t = 0; t < tiles; ++t) {
      const float128 f = v_convert_bf16_to_f32_all_b(kept[t]);
      const bfloat256 q = {rq_scaled(rq_finite(f.v1), rq_finite(f.v2), qinv), (bfloat128)0};
      v_u8_st_tnsr_partial((int5){t << 7, row, 0, 0, 0}, codes,
                           (uchar256)convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP), (char)127, 0, 0);
    }
  }
}
