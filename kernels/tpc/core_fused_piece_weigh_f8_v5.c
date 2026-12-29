// SPDX-License-Identifier: Apache-2.0
// One index owns one entire row-head. Scores are prescaled natural logits.
// The FP8 payload and its final FP32 row scale together encode probabilities.
#include "../common/tpc_math_safe.h"
#define W5_INV_MAX (1.0f / 240.0f)

#define W5_BF_INF_NEG ((bfloat128)(ushort128)0xff80u)
#define W5_CAUSAL 1
#define W5_RAGGED 2

// Ordered comparison maps NaNs and +Inf to -Inf and leaves -Inf alone.
static inline bfloat128 w5_clean(bfloat128 x) {
  return v_bf16_sel_less_bf16_b(x, (bfloat128)(ushort128)0x7f80u, x, W5_BF_INF_NEG);
}

// Handle both edges in one vector, including a window shorter than 128.
static inline bfloat128 w5_edge(tensor scores, int row, int k, int lo, int hi) {
  const int skip = s_i32_max(lo - k, 0);
  const int n = s_i32_min(hi - k, 128) - skip;
  if (n <= 0) return W5_BF_INF_NEG;
  const bfloat128 x = w5_clean(v_bf16_ld_tnsr_b((int5){k, row, 0, 0, 0}, scores));
  const ushort128 lane = read_lane_id_2b_b() - (unsigned short)skip;
  return v_bf16_sel_less_u16_b(lane, (unsigned short)n, x, W5_BF_INF_NEG);
}

static inline float64 w5_max_lanes(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, 0));
  #pragma clang loop unroll(full)
  for (unsigned int s = 4u; s > 0u; s >>= 1u)
    x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)((128u + (g ^ s)) * 0x01010101u), 0, 0));
  return x;
}

// Max commutes with widening finite BF16. Widen only the final vector.
static inline float64 w5_peak(tensor scores, int row, int lo, int hi) {
  int k = lo & ~127;
  bfloat128 a = W5_BF_INF_NEG, b = a, c = a, d = a;
  if (k < lo) {
    a = w5_edge(scores, row, k, lo, hi);
    k += 128;
  }
  int5 at = {k, row, 0, 0, 0};
  // Eight raw vectors in flight across the back edge. Only load the
  // following block when all 1024 of its keys are live.
  const int full = hi - 1023;
  if (k < full) {
    bfloat128 x0 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    bfloat128 x1 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    bfloat128 x2 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    bfloat128 x3 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    bfloat128 x4 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    bfloat128 x5 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    bfloat128 x6 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    bfloat128 x7 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    k += 1024;
    #pragma clang loop unroll(disable)
    for (; k < full; k += 1024) {
      const bfloat128 y0 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
      const bfloat128 y1 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
      const bfloat128 y2 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
      const bfloat128 y3 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
      const bfloat128 y4 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
      const bfloat128 y5 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
      const bfloat128 y6 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
      const bfloat128 y7 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
      a = v_bf16_max_b(a, w5_clean(x0));
      b = v_bf16_max_b(b, w5_clean(x1));
      c = v_bf16_max_b(c, w5_clean(x2));
      d = v_bf16_max_b(d, w5_clean(x3));
      a = v_bf16_max_b(a, w5_clean(x4));
      b = v_bf16_max_b(b, w5_clean(x5));
      c = v_bf16_max_b(c, w5_clean(x6));
      d = v_bf16_max_b(d, w5_clean(x7));
      x0 = y0; x1 = y1; x2 = y2; x3 = y3;
      x4 = y4; x5 = y5; x6 = y6; x7 = y7;
    }
    a = v_bf16_max_b(a, w5_clean(x0));
    b = v_bf16_max_b(b, w5_clean(x1));
    c = v_bf16_max_b(c, w5_clean(x2));
    d = v_bf16_max_b(d, w5_clean(x3));
    a = v_bf16_max_b(a, w5_clean(x4));
    b = v_bf16_max_b(b, w5_clean(x5));
    c = v_bf16_max_b(c, w5_clean(x6));
    d = v_bf16_max_b(d, w5_clean(x7));
  }
  a = v_bf16_max_b(v_bf16_max_b(a, b), v_bf16_max_b(c, d));
  #pragma clang loop unroll(disable)
  for (; k < hi; k += 128) a = v_bf16_max_b(a, w5_edge(scores, row, k, lo, hi));
  const float128 x = v_convert_bf16_to_f32_all_b(a);
  return w5_max_lanes(v_f32_max_b(x.v1, x.v2));
}

static inline float64 w5_bcast0(float64 v) {
  float64 g = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  g = v_f32_mov_group_b(g, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, g);
  return v_f32_shuffle_b(g, (uchar256)((uint64)(0x80u * 0x01010101u)), 0, 0);
}

static inline float64 w5_sum(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  x += v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x += v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x += v_f32_mov_group_b(x, 0xFFFFFFFFu, SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, 0);
  #pragma clang loop unroll(full)
  for (unsigned int s = 4u; s > 0u; s >>= 1u)
    x += v_f32_shuffle_b(x, (uchar256)((128u + (g ^ s)) * 0x01010101u), 0, 0);
  return x;
}

static inline uchar256 w5_pack(bfloat128 a, bfloat128 b) {
  const bfloat256 pair = {a, b};
  return (uchar256)convert_bfloat256_to_minifloat256(pair, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

// Apply the unsigned cutoff before range reduction. Invalid distances
// become 88.75, whose rounded base-two exponent is -128.
static inline float64 w5_distance(float64 d) {
  return v_f32_sel_less_u32_b((uint64)d, 0x42aeac4fu, d, 88.75f);
}

static inline float128 w5_pair(float64 v) {
  return (float128){v, v};
}

// Bias by an even 128 extra units so ties round as in v4. After shifting,
// the low nine bits of z encode 2^(n+1) for n in [-126,0], or +0 for
// the sentinel. Halving the cubic coefficients compensates exactly.
static inline float128 w5_exp240(bfloat128 x, float128 peak) {
  const float128 raw = v_bf16_madd_acc32_b(x, (bfloat128)1.0f, peak, SW_NEG);
  const float128 d = {w5_distance(raw.v1), w5_distance(raw.v2)};
  const float64 slope = -TPC_LOG2E_F32;
  const float128 z = v_f32_madd_x2_vvsv_b(d, slope, 12583040.0f, slope);
  const float128 n = v_f32_add_x2_b(z, -12583040.0f, -12583040.0f);
  const float128 r = v_f32_madd_x2_b(n, 0.69314718056f, d, 0.69314718056f);
  const float64 c3 = -19.8802108215f;
  float128 p = v_f32_madd_x2_vvsv_b(r, c3, 60.59559171f, c3);
  p = v_f32_madd_x2_vvsv_b(r, p.v1, -120.01970229f, p.v2);
  p = v_f32_madd_x2_vvsv_b(r, p.v1, 119.991368825f, p.v2);
  const float64 a = (float64)v_i32_shl_b((int64)z.v1, 23);
  const float64 b = (float64)v_i32_shl_b((int64)z.v2, 23);
  return v_f32_mul_x2_b(p, a, b);
}

static inline bfloat128 w5_quant(float64 a, float64 b) {
  return convert_float128_to_bfloat128((float128){a, b}, SW_RHNE);
}

// Handle the leading edge and the remaining groups shorter than 512 keys.
// Partial stores encode count minus one and use a zero byte offset.
static inline float64 w5_emit_edge(tensor scores, tensor probs, int row, int k, int width,
                                  int lo, int hi, float64 shift) {
  const int5 at = {k, row, 0, 0, 0};
  const char last = (char)(s_i32_min(width - k, 128) - 1);
  if (k >= hi || k + 128 <= lo) {
    v_u8_st_tnsr_partial(at, probs, (uchar256)0, last, 0, 0);
    return (float64)0.0f;
  }
  const float128 e = w5_exp240(w5_edge(scores, row, k, lo, hi), w5_pair(shift + 0.0f));
  const bfloat128 q = w5_quant(e.v1, e.v2);
  v_u8_st_tnsr_partial(at, probs, w5_pack(q, (bfloat128)0), last, 0, 0);
  return e.v1 + e.v2;
}

// Lane zero writes the low byte of each 16-bit slot. Reuse the input as
// income since the store drops every high byte, preserving key order.
static inline void w5_store(int5 at, tensor probs, float64 x, float64 y) {
  const bfloat128 bf = w5_quant(x, y);
  const minifloat256 q = v_convert_bf16_to_f8_b(bf, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)bf);
  v_u8_st_tnsr(at, probs, (uchar256)q, SW_PACK | SW_PCK_16_TO_8);
}

static inline float128 w5_add(float128 x, float128 y) {
  return v_f32_add_x2_b(x, y.v1, y.v2);
}

// Only one paired accumulator crosses the loop boundary. Fold the even
// and odd lanes together once after the drain, not once per vector.
static inline float128 w5_tile(int5 dst, tensor probs, float128 peak, float128 acc,
                               bfloat128 a, bfloat128 b, bfloat128 c, bfloat128 d) {
  const float128 p0 = w5_exp240(a, peak);
  const float128 p1 = w5_exp240(b, peak);
  const float128 p2 = w5_exp240(c, peak);
  const float128 p3 = w5_exp240(d, peak);
  const float128 ab = w5_add(p0, p1);
  const float128 cd = w5_add(p2, p3);
  w5_store(dst, probs, p0.v1, p0.v2); dst[0] += 128;
  w5_store(dst, probs, p1.v1, p1.v2); dst[0] += 128;
  w5_store(dst, probs, p2.v1, p2.v2); dst[0] += 128;
  w5_store(dst, probs, p3.v1, p3.v2);
  return w5_add(acc, w5_add(ab, cd));
}

// Full rows only. During emission of row r, also reduce r+1, which
// belongs to this same box. Split the two streams across separate indices.
static inline bfloat128 w5_peak4(tensor scores, int5 at, bfloat128 prev) {
  const bfloat128 a = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
  const bfloat128 b = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
  const bfloat128 c = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
  const bfloat128 d = v_bf16_ld_tnsr_b(at, scores, SW_L0CS);
  const bfloat128 ab = v_bf16_max_b(w5_clean(a), w5_clean(b));
  const bfloat128 cd = v_bf16_max_b(w5_clean(c), w5_clean(d));
  return v_bf16_max_b(prev, v_bf16_max_b(ab, cd));
}

// Return this row's sum and the following row's score maximum. No prior
// state is applied to the latter until its own row iteration.
static inline float128 w5_emit_and_peak(tensor scores, tensor probs, int row,
                                        int width, float64 shift) {
  int5 src = {0, row, 0, 0, 0};
  int5 dst = src;
  int5 next = {0, row + 1, 0, 0, 0};
  const float128 peak = w5_pair(shift + 0.0f);
  float128 acc = w5_pair(0.0f);
  bfloat128 mx = W5_BF_INF_NEG;
  bfloat128 a = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
  bfloat128 b = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
  bfloat128 c = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
  bfloat128 d = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
  #pragma clang loop unroll(disable)
  for (int k = 512; k < width; k += 512) {
    const bfloat128 an = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    const bfloat128 bn = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    const bfloat128 cn = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    const bfloat128 dn = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    mx = w5_peak4(scores, next, mx);
    next[0] += 512;
    acc = w5_tile(dst, probs, peak, acc, a, b, c, d);
    dst[0] += 512;
    a = an; b = bn; c = cn; d = dn;
  }
  mx = w5_peak4(scores, next, mx);
  acc = w5_tile(dst, probs, peak, acc, a, b, c, d);
  const float128 wide = v_convert_bf16_to_f32_all_b(mx);
  return (float128){w5_sum(acc.v1 + acc.v2) * W5_INV_MAX,
                    w5_max_lanes(v_f32_max_b(wide.v1, wide.v2))};
}

static inline float64 w5_emit(tensor scores, tensor probs, int row, int width,
                             int lo, int hi, float64 shift) {
  int k = 0;
  float64 sum0 = 0.0f, sum1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (; k + 256 <= lo; k += 256)
    v_u8_st_tnsr((int5){k, row, 0, 0, 0}, probs, (uchar256)0);
  const int first = s_i32_min((lo + 255) & ~255, width);
  #pragma clang loop unroll(disable)
  for (; k < first; k += 128)
    sum0 += w5_emit_edge(scores, probs, row, k, width, lo, hi, shift);

  // Four current chains plus four next loads. The last tile drains
  // outside the loop so no speculative read can cross hi.
  const int end = hi - 511;
  if (k < end) {
    int5 src = {k, row, 0, 0, 0};
    int5 dst = src;
    const float128 peak = w5_pair(shift + 0.0f);
    float128 acc = {sum0, (float64)0.0f};
    bfloat128 a = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    bfloat128 b = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    bfloat128 c = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    bfloat128 d = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    k += 512;
    #pragma clang loop unroll(disable)
    for (; k < end; k += 512) {
      const bfloat128 an = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
      const bfloat128 bn = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
      const bfloat128 cn = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
      const bfloat128 dn = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
      acc = w5_tile(dst, probs, peak, acc, a, b, c, d);
      dst[0] += 512;
      a = an; b = bn; c = cn; d = dn;
    }
    acc = w5_tile(dst, probs, peak, acc, a, b, c, d);
    sum0 = acc.v1 + acc.v2;
  }
  const int tail = s_i32_min((hi + 255) & ~255, width);
  #pragma clang loop unroll(disable)
  for (; k < tail; k += 128)
    sum1 += w5_emit_edge(scores, probs, row, k, width, lo, hi, shift);
  #pragma clang loop unroll(disable)
  for (; k + 256 <= width; k += 256)
    v_u8_st_tnsr((int5){k, row, 0, 0, 0}, probs, (uchar256)0);
  #pragma clang loop unroll(disable)
  for (; k < width; k += 128)
    v_u8_st_tnsr_partial((int5){k, row, 0, 0, 0}, probs, (uchar256)0,
                         (char)(s_i32_min(width - k, 128) - 1), 0, 0);
  // The polynomial includes 240. Undo it once, before adding prior state.
  return w5_sum(sum0 + sum1) * W5_INV_MAX;
}

void main(tensor scores, tensor m_prev, tensor l_prev, tensor probs_f8,
          tensor scale_out, tensor m_out, tensor l_out, tensor alpha_out, tensor row_limit,
          int prefix, int rows_per_head, int query0, int window, int flags) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int width = get_dim_size(probs_f8, 0);
  const int cap = s_i32_min(prefix, s_i32_min(width, get_dim_size(scores, 0)));
  const int rows = s_i32_min(end[0], get_dim_size(scores, 1));
  const int stream = flags == 0 && window <= 0 && cap == width &&
                     width >= 512 && (width & 511) == 0;
  float64 next_peak = 0.0f;
  #pragma clang loop unroll(disable)
  for (int row = begin[0]; row < rows; ++row) {
    const int5 state = {row, 0, 0, 0, 0};
    int lo = 0, hi = cap;
    if ((flags & W5_CAUSAL) || window > 0) {
      const int next = query0 + (row % rows_per_head) + 1;
      hi = s_i32_min(hi, next);
      if (window > 0) lo = s_i32_max(0, next - window);
    }
    if (flags & W5_RAGGED)
      hi = s_i32_min(hi, s_i32_ld_g((__global int *)gen_addr(state, row_limit)));
    if (hi <= lo) {
      lo = 0;
      hi = 0;
    }
    const float64 old_m = w5_bcast0(v_f32_ld_tnsr_partial_b(state, m_prev, 0, 0, 0));
    const float64 row_peak = stream && row > begin[0] ? next_peak : w5_peak(scores, row, lo, hi);
    const float64 m = v_f32_max_b(old_m, row_peak);
    const float64 shift = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 0.0f, m);
    const float64 alpha = tpc_exp_f32_safe(old_m - shift);
    v_f32_st_tnsr_partial(state, m_out, m, 0, 0, 0);
    v_f32_st_tnsr_partial(state, alpha_out, alpha, 0, 0, 0);
    float64 sum;
    if (stream && row + 1 < rows) {
      const float128 result = w5_emit_and_peak(scores, probs_f8, row, width, shift);
      sum = result.v1;
      next_peak = result.v2;
    } else {
      sum = w5_emit(scores, probs_f8, row, width, lo, hi, shift);
    }
    const float64 old_l = v_f32_ld_tnsr_partial_b(state, l_prev, 0, 0, 0);
    const float64 l = v_f32_mac_b(alpha, old_l, sum, 0);
    const float64 scale = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 1.0f,
                                             W5_INV_MAX * tpc_rcp_nonneg_f32(l));
    v_f32_st_tnsr_partial(state, l_out, l, 0, 0, 0);
    v_f32_st_tnsr_partial(state, scale_out, scale, 0, 0, 0);
  }
}
