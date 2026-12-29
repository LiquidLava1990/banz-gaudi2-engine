// SPDX-License-Identifier: Apache-2.0
// Rows of BF16 to FP8 E4M3 with one FP32 scale a row, a row a core: byte for byte banz_swiglu_f8quant_bf16.c in mode 2
// without a clamp, which works on one vector at a time; this one takes 256 columns a turn, twice over the row.
//   t0 rows BF16 [width, rows]   t1 codes FP8 [width, rows]   t2 scales FP32 [rows]
// Index space {rows}. The width is whole 128s. No SFU LUT, no .rodata.

#include "../common/banz_row_quant.h"

static inline float64 rp_top(const rq_vals y) {
  return v_f32_max_b(v_f32_max_b(v_f32_abs_b(y.v0), v_f32_abs_b(y.v1)), v_f32_max_b(v_f32_abs_b(y.v2), v_f32_abs_b(y.v3)));
}

// The largest |value| of a row, in every lane. The last 128 columns of an odd width go apart, so no turn tests for them.
static inline float64 rp_peak(tensor in, int row, int width) {
  float64 m = 0.0f;
  int col = 0;
  #pragma clang loop unroll_count(2)
  for (; col + 128 < width; col += 256) {
    m = v_f32_max_b(m, rp_top(rq_load(in, (int5){col, row, 0, 0, 0}, 0)));
  }
#ifndef RP_FAULT_TAIL  // planted fault of the test: the last 128 columns of an odd width do not count
  if (col < width) m = v_f32_max_b(m, rp_top(rq_load(in, (int5){col, row, 0, 0, 0}, 1)));
#endif
  return rq_max_lanes(m);
}

static inline uchar256 rp_coded(tensor in, int col, int row, float64 inv, int one_half) {
  const rq_vals y = rq_load(in, (int5){col, row, 0, 0, 0}, one_half);
  const bfloat256 q = {rq_scaled(y.v0, y.v1, inv), rq_scaled(y.v2, y.v3, inv)};
  return (uchar256)convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

void main(tensor t_in, tensor t_codes, tensor t_scales) {
  const int5 begin = get_index_space_offset(), size = get_index_space_size();
  const int width = get_dim_size(t_codes, 0);
  const int rows = s_i32_min(begin[0] + size[0], get_dim_size(t_codes, 1));
  #pragma clang loop unroll(disable)
  for (int row = begin[0]; row < rows; ++row) {
    const float64 scale = v_f32_max_b(rp_peak(t_in, row, width) * RQ_INV_MAX, RQ_FLOOR), inv = tpc_rcp_nonneg_f32(scale);
    v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, t_scales, scale, 0, 0, 0);
    int col = 0;
    #pragma clang loop unroll_count(2)
    for (; col + 128 < width; col += 256) v_u8_st_tnsr((int5){col, row, 0, 0, 0}, t_codes, rp_coded(t_in, col, row, inv, 0), 0);
    if (col < width) v_u8_st_tnsr_partial((int5){col, row, 0, 0, 0}, t_codes, rp_coded(t_in, col, row, inv, 1), (char)127, 0, 0);
  }
}
