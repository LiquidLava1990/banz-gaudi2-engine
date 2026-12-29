// SPDX-License-Identifier: Apache-2.0
// Index dimension 0 owns complete rows. Keys are contiguous in tensor dim 0.
// causal_limit is the exclusive tile-local prefix shared by the launch.
// Scores are prescaled. Nonfinite scores are masked. State starts at (-inf, 0).
#include "../common/tpc_math_safe.h"
#include "../common/banz_row_quant.h"

#define WEIGH_NEG_INF ((float64)(uint64)0xff800000u)

static inline float64 weigh_bcast0(float64 v) {
  float64 g = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  g = v_f32_mov_group_b(g, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, g);
  return v_f32_shuffle_b(g, (uchar256)((uint64)(0x80u * 0x01010101u)), 0, 0);
}

static inline float64 weigh_sum(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  x += v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x += v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x += v_f32_mov_group_b(x, 0xFFFFFFFFu, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, 0);
  #pragma clang loop unroll(full)
  for (unsigned int s = 4u; s > 0u; s >>= 1u) {
    x += v_f32_shuffle_b(x, (uchar256)((128u + (g ^ s)) * 0x01010101u), 0, 0);
  }
  return x;
}

// rq_load maps -inf to zero, which would introduce a false maximum.
// A descriptor-padded BF16 load splits keys into even and odd lanes.
static inline float128 weigh_load(tensor scores, int5 at, int remaining) {
  float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, scores));
  x.v1 = v_f32_sel_less_u32_b((uint64)x.v1 & 0x7fffffffu, 0x7f800000u, x.v1, WEIGH_NEG_INF);
  x.v2 = v_f32_sel_less_u32_b((uint64)x.v2 & 0x7fffffffu, 0x7f800000u, x.v2, WEIGH_NEG_INF);
  if (remaining < 128) {
    const uint64 even = read_lane_id_4b_b() * 2u;
    x.v1 = v_f32_sel_less_u32_b(even, (unsigned int)remaining, x.v1, WEIGH_NEG_INF);
    x.v2 = v_f32_sel_less_u32_b(even + 1u, (unsigned int)remaining, x.v2, WEIGH_NEG_INF);
  }
  return x;
}

void main(tensor scores, tensor m_prev, tensor l_prev, tensor probs_f8,
          tensor scale_out, tensor m_out, tensor l_out, tensor alpha_out, int causal_limit) {
  const int5 begin = get_index_space_offset(), size = get_index_space_size();
  const int width = get_dim_size(probs_f8, 0);
  const int limit = s_i32_min(causal_limit, s_i32_min(width, get_dim_size(scores, 0)));
  int rows = s_i32_min(begin[0] + size[0], s_i32_min(get_dim_size(scores, 1), get_dim_size(probs_f8, 1)));
  rows = s_i32_min(rows, s_i32_min(get_dim_size(m_prev, 0), get_dim_size(l_prev, 0)));
  rows = s_i32_min(rows, s_i32_min(get_dim_size(m_out, 0), get_dim_size(l_out, 0)));
  rows = s_i32_min(rows, s_i32_min(get_dim_size(alpha_out, 0), get_dim_size(scale_out, 0)));

  #pragma clang loop unroll(disable)
  for (int row = begin[0]; row < rows; ++row) {
    const int5 state = (int5){row, 0, 0, 0, 0};
    float64 peak = WEIGH_NEG_INF;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < limit; k += 128) {
      const float128 x = weigh_load(scores, (int5){k, row, 0, 0, 0}, limit - k);
      peak = v_f32_max_b(peak, v_f32_max_b(x.v1, x.v2));
    }
    const float64 old_m = weigh_bcast0(v_f32_ld_tnsr_partial_b(state, m_prev, 0, 0, 0));
    const float64 m = v_f32_max_b(old_m, rq_max_lanes(peak));
    // Shift by zero only in the empty state, so exp(-inf) is exactly zero.
    const float64 shift = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 0.0f, m);
    const float64 alpha = tpc_exp_f32_safe(old_m - shift);
    v_f32_st_tnsr_partial(state, m_out, m, 0, 0, 0);
    v_f32_st_tnsr_partial(state, alpha_out, alpha, 0, 0, 0);

    // Fuse the numerator sum and packing. Fold normalization into scale_out.
    float64 sum = 0.0f;
    int k = 0;
    #pragma clang loop unroll(disable)
    for (; k < limit; k += 128) {
      const int5 at = (int5){k, row, 0, 0, 0};
      const float128 x = weigh_load(scores, at, limit - k);
      float64 e0, e1;
      TPC_EXP_NEG_F32_PAIR(x.v1 - shift, x.v2 - shift, e0, e1);
      sum += e0 + e1;
      const bfloat128 q = rq_scaled(e0, e1, (float64)RQ_MAX);
      const bfloat256 packed = {q, (bfloat128)0};
      const uchar256 bytes = (uchar256)convert_bfloat256_to_minifloat256(packed, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
      v_u8_st_tnsr_partial(at, probs_f8, bytes, (char)(s_i32_min(width - k, 128) - 1), 0, 0);
    }
    // Fully masked blocks need no score traffic or exponentials.
    #pragma clang loop unroll(disable)
    for (; k < width; k += 128) {
      v_u8_st_tnsr_partial((int5){k, row, 0, 0, 0}, probs_f8, (uchar256)0,
                           (char)(s_i32_min(width - k, 128) - 1), 0, 0);
    }
    // Only lane zero is stored, so l_prev needs no broadcast.
    const float64 old_l = v_f32_ld_tnsr_partial_b(state, l_prev, 0, 0, 0);
    const float64 l = v_f32_mac_b(alpha, old_l, weigh_sum(sum), 0);
    const float64 scale = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 1.0f,
                                             RQ_INV_MAX * tpc_rcp_nonneg_f32(l));
    v_f32_st_tnsr_partial(state, l_out, l, 0, 0, 0);
    v_f32_st_tnsr_partial(state, scale_out, scale, 0, 0, 0);
  }
}
