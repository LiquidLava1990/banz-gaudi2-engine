// SPDX-License-Identifier: Apache-2.0
// Rows of BF16 to FP8 E4M3 with one FP32 scale a row, plain or after SwiGLU, cut into chunks of columns so that every core
// works on one row: two launches in place of one of banz_swiglu_f8quant_bf16.c (modes 0 and 2 without a clamp, steepness 1,
// no bias), every byte of codes and scales the same. That kernel gives a whole row to one core and runs one vector's
// sigmoid at a time.
//   pass 0, peaks: the largest |value| of every chunk
//   pass 1, codes: the row's scale from its chunks' peaks, then the chunk's codes; chunk 0 also stores the scale
// Index space {chunks, rows}, a member a chunk of a row.
//   t0 rows BF16 [width, rows], for SwiGLU [2 x width, rows]: gate, then up
//   t1 peaks FP32 [chunks, rows]      t2 codes FP8 [width, rows]      t3 scales FP32 [rows]
// SRF 0 form (0 SwiGLU, 2 plain), 1 pass, 2 columns a chunk (whole 256s). The width is whole 128s and at most 64 chunks.
// No SFU LUT, no .rodata.

#include "../common/banz_row_quant.h"

static inline rq_vals rq_row(tensor t, int col, int row, int width, int form) {
  const int one_half = col + 128 >= width;
  const int5 at = {col, row, 0, 0, 0};
  rq_vals g = rq_load(t, at, one_half);
  if (form == 0) {
    const int5 up = {col + width, row, 0, 0, 0};
    const rq_vals u = rq_load(t, up, one_half);
    g = rq_glu(g, u);
  }
  return g;
}

static inline void rq_peak(tensor in, tensor peaks, int chunk, int row, int first, int end, int width, int form) {
  float64 m0 = 0.0f, m1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int col = first; col < end; col += 256) {
    const rq_vals y = rq_row(in, col, row, width, form);
    m0 = v_f32_max_b(m0, v_f32_max_b(v_f32_abs_b(y.v0), v_f32_abs_b(y.v1)));
    m1 = v_f32_max_b(m1, v_f32_max_b(v_f32_abs_b(y.v2), v_f32_abs_b(y.v3)));
  }
  v_f32_st_tnsr_partial((int5){chunk, row, 0, 0, 0}, peaks, rq_max_lanes(v_f32_max_b(m0, m1)), 0, 0, 0);
}

// The row's scale from the peaks of all its chunks.
static inline float64 rq_scale(tensor peaks, int row) {
  const int chunks = get_dim_size(peaks, 0);
  const float64 x = v_f32_ld_tnsr_partial_b((int5){0, row, 0, 0, 0}, peaks, (char)(chunks - 1), 0, 0);
  const float64 top = v_f32_sel_less_u32_b(read_lane_id_4b_b(), (unsigned int)chunks, x, (float64)0.0f);
#ifdef RQ_FAULT_PEAK  // planted fault of the test: a chunk scales by its first peak alone
  const float64 all = v_f32_mov_dual_group_all_b(top, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const float64 peak = v_f32_shuffle_b(all, (uchar256)(unsigned char)0x80, 0, 0);
#else
  const float64 peak = rq_finite(rq_max_lanes(top));
#endif
  return v_f32_max_b(peak * RQ_INV_MAX, RQ_FLOOR);
}

static inline void rq_codes(tensor in, tensor peaks, tensor out, tensor scales, int chunk, int row, int first, int end,
                            int width, int form) {
  const float64 scale = rq_scale(peaks, row), inv = tpc_rcp_nonneg_f32(scale);
  if (chunk == 0) v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, scales, scale, 0, 0, 0);
  #pragma clang loop unroll(disable)
  for (int col = first; col < end; col += 256) {
    const rq_vals y = rq_row(in, col, row, width, form);
    const bfloat256 q = {rq_scaled(y.v0, y.v1, inv), rq_scaled(y.v2, y.v3, inv)};
    const uchar256 c = (uchar256)convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    const int5 to = {col, row, 0, 0, 0};
    if (col + 128 < width) v_u8_st_tnsr(to, out, c, 0);
    else v_u8_st_tnsr_partial(to, out, c, (char)127, 0, 0);
  }
}

void main(tensor t_in, tensor t_peaks, tensor t_codes, tensor t_scales, int form, int pass, int chunk_cols) {
  const int5 begin = get_index_space_offset(), size = get_index_space_size();
  const int width = get_dim_size(t_codes, 0);
  const int rows = s_i32_min(begin[1] + size[1], get_dim_size(t_codes, 1));
  const int chunks = s_i32_min(begin[0] + size[0], get_dim_size(t_peaks, 0));
  #pragma clang loop unroll(disable)
  for (int row = begin[1]; row < rows; ++row) {
    #pragma clang loop unroll(disable)
    for (int c = begin[0]; c < chunks; ++c) {
      const int first = c * chunk_cols, end = s_i32_min(first + chunk_cols, width);
      if (pass == 0) rq_peak(t_in, t_peaks, c, row, first, end, width, form);
      else rq_codes(t_in, t_peaks, t_codes, t_scales, c, row, first, end, width, form);
    }
  }
}
