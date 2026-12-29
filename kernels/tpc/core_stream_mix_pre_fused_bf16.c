// SPDX-License-Identifier: Apache-2.0
// Four input streams, 24 projections and a block-scaled BF16 output.
// Target metadata_lut_byte=0x00. All constants are immediates or lane-derived.
#include "../common/tpc_math_safe.h"
#include "../common/core_sinkhorn_inline.h"

#define MIX_ROWS 6
#define MIX_BLOCKS 64
#define MIX_SWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// The reduction retires every projection before the row cache is live.
typedef union {
  struct {
    float64 dot[24 * MIX_ROWS];
    float64 power[MIX_ROWS], lo[MIX_ROWS], hi[MIX_ROWS];
  } projection;
  bfloat128 row[MIX_BLOCKS];
} mix_workspace;

#ifdef __TPC__
static __local__ mix_workspace workspace;
static __local__ float64 fields[24];
#else
static mix_workspace workspace;
static float64 fields[24];
#endif
static float bias_values[24];

static inline uchar256 mix_mask(unsigned int bit) {
  const uint64 lanes = read_lane_id_4b_b();
  const uint64 index = ((lanes & 7u) ^ bit) | ((lanes & 8u) << 2u) | 128u;
  return (uchar256)(index * 0x01010101u);
}

// Keep the reduction tree fixed, including which operand is added first.
static inline float64 mix_sum(float64 x) {
  x += v_f32_mov_dual_group_all_b(x, 0xffffffffu, 1, 0, 3, 2, MkWrA(3,3,3,3), 0);
  x += v_f32_mov_dual_group_all_b(x, 0xffffffffu, 2, 3, 0, 1, MkWrA(3,3,3,3), 0);
  x += v_f32_mov_group_b(x, 0xffffffffu, MIX_SWAP, 0);
  x += v_f32_shuffle_b(x, mix_mask(4u), 0, 0);
  x += v_f32_shuffle_b(x, mix_mask(2u), 0, 0);
  return x + v_f32_shuffle_b(x, mix_mask(1u), 0, 0);
}

static inline float64 mix_quotient(float64 value, float64 divisor) {
  const float64 inv = tpc_rcp_nonneg_f32(divisor);
  const float64 guess = value * inv;
  const float64 error = v_f32_mac_b(-guess, divisor, value, 0);
  const float64 corrected = v_f32_mac_b(error, inv, guess, 0);
  // The validated width is positive, finite and below 2^31.
  return v_f32_sel_grt_u32_b((uint64)guess & 0x7fffffffu, 0x7f7fffffu, guess, corrected);
}

static inline float64 mix_project(tensor x, tensor fn, int start, int rows, int dim) {
  #pragma clang loop unroll(disable)
  for (int j = 0; j < 24 * rows; ++j) workspace.projection.dot[j] = 0.0f;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < rows; ++i) workspace.projection.power[i] = 0.0f;

  // Reuse both halves of each projection weight across the active tokens.
  #pragma clang loop unroll(disable)
  for (int stream = 0; stream < 4; ++stream) {
    #pragma clang loop unroll(disable)
    for (int col = 0; col < dim; col += 128) {
      #pragma clang loop unroll(disable)
      for (int i = 0; i < rows; ++i) {
        const int5 at = {col, stream, start + i, 0, 0};
        const float128 pair = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(at, x, SW_L0CS), SW_LINEAR);
        workspace.projection.lo[i] = pair.v1;
        workspace.projection.hi[i] = pair.v2;
        const float64 sq = v_f32_mac_b(pair.v1, pair.v1, workspace.projection.power[i], 0);
        workspace.projection.power[i] = v_f32_mac_b(pair.v2, pair.v2, sq, 0);
      }
      const int offset = stream * dim + col;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 24; ++j) {
        const float64 low = v_f32_ld_tnsr_b((int5){offset, j, 0, 0, 0}, fn, SW_L0CS);
        const float64 high = v_f32_ld_tnsr_b((int5){offset + 64, j, 0, 0, 0}, fn, SW_L0CS);
        #pragma clang loop unroll(disable)
        for (int i = 0; i < rows; ++i) {
          const int p = j * rows + i;
          const float64 part = v_f32_mac_b(workspace.projection.lo[i], low, workspace.projection.dot[p], 0);
          workspace.projection.dot[p] = v_f32_mac_b(workspace.projection.hi[i], high, part, 0);
        }
      }
    }
  }
  const int64 lane = (int64)read_lane_id_4b_b();
  #pragma clang loop unroll(disable)
  for (int j = 0; j < 24; ++j) {
    float64 packed = 0.0f;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < rows; ++i) {
      const float64 sum = mix_sum(workspace.projection.dot[j * rows + i]);
      packed = v_f32_sel_eq_i32_b(lane, i, sum, packed);
    }
    fields[j] = packed;
  }
  float64 power = 0.0f;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < rows; ++i)
    power = v_f32_sel_eq_i32_b(lane, i, mix_sum(workspace.projection.power[i]), power);
  return mix_quotient(power, (float64)(float)(4 * dim));
}

// Select the adjacent representable result only if the residual crosses
// the midpoint. At a binade boundary the two half-steps differ.
static inline float64 mix_refine(float64 q, float64 denominator, float64 residual) {
  const float64 next = (float64)((uint64)q + 1u);
  const float64 prev = (float64)((uint64)q - 1u);
  const float64 upper = denominator * ((next - q) * 0.5f);
  const float64 lower = denominator * ((q - prev) * 0.5f);
  const float64 choice = v_f32_sel_grt_f32_b(residual, upper, next, q);
  return v_f32_sel_less_f32_b(residual, -lower, prev, choice);
}

static inline float64 mix_rstd(float64 sum, int dim, float epsilon) {
  const float64 width = (float64)(float)dim;
  const float64 q = mix_quotient(sum, width);
  const float64 mean = mix_refine(q, width, v_f32_mac_b(-q, width, sum, 0));
  const float64 variance = v_f32_add_b(v_f32_sel_eq_u32_b((uint64)sum, 0x7f800000u, sum, mean), epsilon);
  const float64 seed = tpc_rsqrt_f32_safe(variance);
  const float64 initial = variance * seed;
  const float64 square_error = v_f32_mac_b(-initial, initial, variance, 0);
  const float64 root = v_f32_mac_b(square_error, 0.5f * seed, initial, 0);
  const float64 above = (float64)((uint64)root + 1u);
  const float64 below = (float64)((uint64)root - 1u);
  const float64 pick = v_f32_sel_grt_f32_b(v_f32_mac_b(-root, above, variance, 0), 0.0f, above, root);
  const float64 d = v_f32_sel_leq_f32_b(v_f32_mac_b(-root, below, variance, 0), 0.0f, below, pick);
  const float64 inv = tpc_rcp_nonneg_f32(d);
  const float64 r = v_f32_mac_b(v_f32_mac_b(-d, inv, 1.0f, 0), inv, inv, 0);
  const float64 result = mix_refine(r, d, v_f32_mac_b(-d, r, 1.0f, 0));
  return v_f32_sel_eq_u32_b((uint64)variance, 0x7f800000u, 0.0f, result);
}

static inline float64 mix_grid(float64 x, float64 inv, float64 scale) {
  const float64 clipped = v_f32_min_b(v_f32_max_b(x * inv, -448.0f), 448.0f);
  const uint64 magnitude = (uint64)clipped & 0x7fffffffu;
  const uint64 exponent = magnitude >> 23u;
  const uint64 bin = v_u32_sel_grt_u32_b(exponent, 121u, exponent, 121u);
  // Adding and removing this bias rounds to three fraction bits, with
  // a minimum step of 2^-9 in the subnormal range. Restore signed zero.
  const float64 bias = (float64)(((bin + 20u) << 23u) | 0x00400000u);
  const float64 rounded = ((float64)magnitude + bias) - bias;
  return (float64)((uint64)rounded | ((uint64)clipped & 0x80000000u)) * scale;
}

static inline bfloat128 mix_quantize(bfloat128 normalized) {
  const float128 v = convert_bfloat128_to_float128(normalized, 0);
  float64 peak = v_f32_max_b(v_f32_abs_b(v.v1), v_f32_abs_b(v.v2));
  peak = v_f32_max_b(peak, v_f32_mov_group_b(peak, 0xffffffffu, MIX_SWAP, 0));
  peak = v_f32_max_b(peak, v_f32_shuffle_b(peak, mix_mask(4u), 0, 0));
  peak = v_f32_max_b(peak, v_f32_shuffle_b(peak, mix_mask(2u), 0, 0));
  peak = v_f32_max_b(peak, v_f32_shuffle_b(peak, mix_mask(1u), 0, 0));
  const uint64 bits = (uint64)(v_f32_max_b(peak, 1e-4f) * (1.0f / 448.0f));
  const uint64 exponent = ((bits >> 23u) & 255u) + v_u32_sel_grt_u32_b(bits & 0x7fffffu, 0u, 1u, 0u);
  const float64 scale = (float64)(exponent << 23u);
  const float64 inv = (float64)((254u - exponent) << 23u);
  float128 q;
  q.v1 = mix_grid(v.v1, inv, scale);
  q.v2 = mix_grid(v.v2, inv, scale);
  return convert_float128_to_bfloat128(q, SW_RHNE);
}

static inline bfloat128 mix_collapse(tensor x, int col, int row, float c0, float c1, float c2, float c3) { const float coeff[4] = {c0, c1, c2, c3};
  float128 y;
  y.v1 = 0.0f;
  y.v2 = 0.0f;
  #pragma clang loop unroll(full)
  for (int s = 0; s < 4; ++s) {
    const int5 at = {col, s, row, 0, 0};
    const float128 part = convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(at, x, SW_L0CS), 0);
    y.v1 = y.v1 + coeff[s] * part.v1;
    y.v2 = y.v2 + coeff[s] * part.v2;
  }
  return convert_float128_to_bfloat128(y, SW_RHNE);
}

static inline void mix_write_row(tensor x, tensor pre_in, tensor weight, tensor out,
                                 tensor out_q, int row, int dim, float norm_eps, int flags) {
  float coeff[4];
  #pragma clang loop unroll(full)
  for (int s = 0; s < 4; ++s)
    coeff[s] = s_f32_ld_g(gen_addr((int5){row, s, 0, 0, 0}, pre_in));
  const int cache = dim <= 128 * MIX_BLOCKS;
  float128 even, odd;
  even.v1 = 0.0f;
  even.v2 = 0.0f;
  odd = even;
  #pragma clang loop unroll(disable)
  for (int col = 0; col < dim; col += 128) {
    const bfloat128 y = mix_collapse(x, col, row, coeff[0], coeff[1], coeff[2], coeff[3]);
    if (cache) workspace.row[col >> 7] = y;
    if (col & 128) odd = v_bf16_mac_acc32_b(y, y, odd);
    else even = v_bf16_mac_acc32_b(y, y, even);
  }
  const float64 power = mix_sum((even.v1 + even.v2) + (odd.v1 + odd.v2));
  const float64 inv = mix_rstd(power, dim, norm_eps);
  #pragma clang loop unroll(disable)
  for (int col = 0; col < dim; col += 128) {
    const bfloat128 block = cache ? workspace.row[col >> 7] : mix_collapse(x, col, row, coeff[0], coeff[1], coeff[2], coeff[3]);
    const float128 y = convert_bfloat128_to_float128(block, 0);
    const bfloat128 wb = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
    const float128 w = convert_bfloat128_to_float128(wb, 0);
    float128 n;
    n.v1 = w.v1 * (y.v1 * inv);
    n.v2 = w.v2 * (y.v2 * inv);
    const bfloat128 result = convert_float128_to_bfloat128(n, SW_RHNE);
    const int5 at = {col, row, 0, 0, 0};
    if (flags & 2) v_bf16_st_tnsr(at, out, result);
    if (flags & 4) v_bf16_st_tnsr(at, out_q, mix_quantize(result));
  }
}

void main(tensor x, tensor fn, tensor scale, tensor base, tensor pre_in, tensor weight,
          tensor pre_out, tensor post_out, tensor comb_out, tensor out, tensor out_q,
          float rms_eps, float pre_eps, float sink_eps, float post_mult,
          int sinkhorn_iters, float norm_eps, int flags) {
  const int dim = get_dim_size(x, 0);
  const int tokens = get_dim_size(x, 2);
  if (dim <= 0 || dim > 0x1fffffff || (dim & 127) || tokens <= 0 ||
      get_dim_size(x, 1) != 4 || (int)get_dim_size(fn, 0) != 4 * dim ||
      get_dim_size(fn, 1) != 24 || (int)get_dim_size(scale, 0) < 3 ||
      (int)get_dim_size(base, 0) < 24 || !(flags & 1) || !(flags & 6)) return;
  const int5 origin = get_index_space_offset();
  const int5 extent = get_index_space_size();
  const int first = origin[0];
  if (first < 0 || first >= tokens || extent[0] <= 0) return;
  const int end = first + s_i32_min(tokens - first, extent[0]);
  const float pre_scale = s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, scale));
  const float post_scale = s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, scale));
  const float matrix_scale = s_f32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, scale));
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 24; ++k)
    bias_values[k] = s_f32_ld_g(gen_addr((int5){k, 0, 0, 0, 0}, base));
  #pragma clang loop unroll(disable)
  for (int t = first; t < end;) {
    const int rows = s_i32_min(end - t, MIX_ROWS);
    const float64 ms = mix_project(x, fn, t, rows, dim);
    core_sinkhorn_tile(fields, ms, pre_scale, post_scale, matrix_scale, bias_values,
                       t, rows, pre_out, post_out, comb_out, rms_eps, pre_eps,
                       sink_eps, post_mult, sinkhorn_iters, 0);
    #pragma clang loop unroll(disable)
    for (int i = 0; i < rows; ++i)
      mix_write_row(x, pre_in, weight, out, out_q, t + i, dim, norm_eps, flags);
    t += rows;
  }
}
