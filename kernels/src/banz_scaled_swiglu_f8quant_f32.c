// SPDX-License-Identifier: Apache-2.0
// What follows a gate and up matrix with FP32 results in one launch: the product's scales, SwiGLU and the FP8 codes with
// one FP32 scale a row. Byte for byte banz_block_scale_bf16.c (BF16 results), then banz_row_quant_cut_bf16.c (form 0, both
// passes): the scaled values are rounded to BF16 on the way, and the products wait in vector memory for the row's peak, so
// no sigmoid runs twice. A row is one core's work: the cut form keeps few rows, this one the steps that fill the cores.
//   t0 in FP32 [2 x width, rows]: gate, then up     t1 weight scales FP32 [2 x width / 128]   t2 row scales FP32 [rows]
//   t3 codes FP8 [width, rows]                      t4 scales FP32 [rows]
// Index space {rows}. The width is whole 128s and at most SQ_WIDTH. No SFU LUT, no .rodata.

#include "../common/banz_row_quant.h"

#define SQ_WIDTH 19968  // FP32 values in 78 KiB of the 80

#ifdef SQ_FAULT_SCALE  // planted fault of the test: up takes the weight scales of gate
#define SQ_SCALE_OF(B, T) ((B) % ((int)get_dim_size((T), 0) >> 1))
#else
#define SQ_SCALE_OF(B, T) (B)
#endif

static __local__ float64 sq_kept[SQ_WIDTH / 64];

// The weight scales of two blocks of gate and of up; read a turn before their use, a turn never waits for them.
typedef struct {
  float g0, g1, u0, u1;
} sq_scales;

static inline float sq_scale(tensor weight_scales, int block) {
  return s_f32_ld_g(gen_addr((int5){SQ_SCALE_OF(block, weight_scales), 0, 0, 0, 0}, weight_scales));
}

static inline sq_scales sq_scales_at(tensor weight_scales, int block, int blocks) {
  const int next = s_i32_min(block + 1, blocks - 1);
  const sq_scales s = {sq_scale(weight_scales, block), sq_scale(weight_scales, next),
                       sq_scale(weight_scales, block + blocks), sq_scale(weight_scales, next + blocks)};
  return s;
}

// Block `block` of 128 outputs under its scales, as the BF16 values the matrix's next reader gets.
static inline float128 sq_block(tensor in, int block, int row, float scale) {
  const float64 s = (float64)scale;
  const int5 lo = {block << 7, row, 0, 0, 0}, hi = {(block << 7) + 64, row, 0, 0, 0};
  const float128 y = {v_f32_ld_tnsr_b(lo, in) * s, v_f32_ld_tnsr_b(hi, in) * s};
  return v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE));
}

// Blocks `block` and `block` + 1; the second is zero when `one_half` says that the width ends before it.
static inline rq_vals sq_load(tensor in, int block, int row, float scale0, float scale1, int one_half) {
  const float128 a = sq_block(in, block, row, scale0);
  float128 b = {0};
  if (!one_half) b = sq_block(in, block + 1, row, scale1);
  const rq_vals r = {rq_finite(a.v1), rq_finite(a.v2), rq_finite(b.v1), rq_finite(b.v2)};
  return r;
}

// The products of blocks b and b + 1 into sq_kept, the largest |value| into m. `one_half` is a constant at each call: with a
// test inside, the compiler moves half of the sigmoids behind it and they no longer run side by side.
static inline float64 sq_pair(tensor in, int b, int row, int blocks, const sq_scales s, float row_scale, int one_half, float64 m) {
  const rq_vals u = sq_load(in, b + blocks, row, s.u0 * row_scale, s.u1 * row_scale, one_half);
  const rq_vals y = rq_glu(sq_load(in, b, row, s.g0 * row_scale, s.g1 * row_scale, one_half), u);
  sq_kept[2 * b] = y.v0;
  sq_kept[2 * b + 1] = y.v1;
  sq_kept[2 * b + 2] = y.v2;
  sq_kept[2 * b + 3] = y.v3;
  return v_f32_max_b(m, v_f32_max_b(v_f32_max_b(v_f32_abs_b(y.v0), v_f32_abs_b(y.v1)),
                                    v_f32_max_b(v_f32_abs_b(y.v2), v_f32_abs_b(y.v3))));
}

// The products of a row; returns the largest |value| in every lane.
static inline float64 sq_products(tensor in, tensor weight_scales, int row, float row_scale, int blocks) {
  float64 m = 0.0f;
  int b = 0;
  sq_scales next = sq_scales_at(weight_scales, 0, blocks);
  #pragma clang loop unroll(disable)
  for (; b + 1 < blocks; b += 2) {
    const sq_scales s = next;
    next = sq_scales_at(weight_scales, s_i32_min(b + 2, blocks - 1), blocks);
    m = sq_pair(in, b, row, blocks, s, row_scale, 0, m);
  }
  if (b < blocks) m = sq_pair(in, b, row, blocks, next, row_scale, 1, m);
  return rq_max_lanes(m);
}

static inline uchar256 sq_coded(int b, float64 inv) {
  const bfloat256 q = {rq_scaled(sq_kept[2 * b], sq_kept[2 * b + 1], inv), rq_scaled(sq_kept[2 * b + 2], sq_kept[2 * b + 3], inv)};
  return (uchar256)convert_bfloat256_to_minifloat256(q, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

static inline void sq_codes(tensor codes, int row, int blocks, float64 inv) {
  int5 to = {0, row, 0, 0, 0};
  int b = 0;
  #pragma clang loop unroll(disable)
  for (; b + 1 < blocks; b += 2) {
    v_u8_st_tnsr(to, codes, sq_coded(b, inv), 0);
    to[0] += 256;
  }
  if (b < blocks) v_u8_st_tnsr_partial(to, codes, sq_coded(b, inv), (char)127, 0, 0);
}

void main(tensor t_in, tensor t_weight_scales, tensor t_row_scales, tensor t_codes, tensor t_scales) {
  const int5 begin = get_index_space_offset(), size = get_index_space_size();
  const int blocks = (int)get_dim_size(t_codes, 0) >> 7;
  const int rows = s_i32_min(begin[0] + size[0], get_dim_size(t_codes, 1));
  #pragma clang loop unroll(disable)
  for (int row = begin[0]; row < rows; ++row) {
    const float row_scale = s_f32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, t_row_scales));
    const float64 peak = sq_products(t_in, t_weight_scales, row, row_scale, blocks);
    const float64 scale = v_f32_max_b(peak * RQ_INV_MAX, RQ_FLOOR);
    v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, t_scales, scale, 0, 0, 0);
    sq_codes(t_codes, row, blocks, tpc_rcp_nonneg_f32(scale));
  }
}
