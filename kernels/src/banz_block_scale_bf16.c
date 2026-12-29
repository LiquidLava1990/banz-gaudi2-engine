// SPDX-License-Identifier: Apache-2.0
// The scales of an FP8 matrix product put back into its FP32 result, for weights with one scale a 128 outputs and
// inputs with one scale a row: out[n, m] = in[n, m] x (weight scale[n / 128] x row scale[m]), in FP32.
//   t0 in FP32 [outputs, rows]   t1 weight scales FP32 [outputs / 128]   t2 row scales FP32 [rows]
//   t3 out BF16 (nearest, ties to even) or FP32 [outputs, rows]
// SRF 0: 1 for FP32 results, 0 for BF16. index = {block of 128 outputs, row}.
#include "../common/tpc_math_safe.h"

#ifdef BS_FAULT_BLOCK  // planted fault of the test: a scale covers 256 outputs
#define BS_BLOCK(B) ((B) >> 1)
#else
#define BS_BLOCK(B) (B)
#endif

void main(tensor in, tensor weight_scales, tensor row_scales, tensor out, int fp32_out) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int blocks = s_i32_min(end[0], get_dim_size(weight_scales, 0)), rows = s_i32_min(end[1], get_dim_size(row_scales, 0));
  #pragma clang loop unroll(disable)
  for (int b = begin[0]; b < blocks; ++b) {
    const float ws = s_f32_ld_g(gen_addr((int5){BS_BLOCK(b), 0, 0, 0, 0}, weight_scales));
    int5 lo = {b << 7, begin[1], 0, 0, 0}, hi = {(b << 7) + 64, begin[1], 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int m = begin[1]; m < rows; ++m) {
      const float64 s = (float64)(ws * s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, row_scales)));
      const float128 y = {v_f32_ld_tnsr_b(lo, in) * s, v_f32_ld_tnsr_b(hi, in) * s};
      if (fp32_out) {
        v_f32_st_tnsr(lo, out, y.v1);
        v_f32_st_tnsr(hi, out, y.v2);
      } else {
        v_bf16_st_tnsr(lo, out, convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE));
      }
      lo[1] += 1;
      hi[1] += 1;
    }
  }
}
