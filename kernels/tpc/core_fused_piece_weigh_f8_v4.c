// SPDX-License-Identifier: Apache-2.0
// One index owns one entire row-head. Scores are prescaled natural logits.
// The FP8 payload and its final FP32 row scale together encode probabilities.
#include "../common/tpc_math_safe.h"
#include "../common/banz_row_quant.h"

#define W4_BF_INF_NEG ((bfloat128)(ushort128)0xff80u)
#define W4_CAUSAL 1
#define W4_RAGGED 2

// Ordered comparison maps NaNs and +Inf to -Inf and leaves -Inf alone.
static inline bfloat128 w4_clean(bfloat128 x) {
  return v_bf16_sel_less_bf16_b(x, (bfloat128)(ushort128)0x7f80u, x, W4_BF_INF_NEG);
}

// Handle both edges in one vector, including a window shorter than 128.
static inline bfloat128 w4_edge(tensor scores, int row, int k, int lo, int hi) {
  const int skip = s_i32_max(lo - k, 0);
  const int n = s_i32_min(hi - k, 128) - skip;
  if (n <= 0) return W4_BF_INF_NEG;
  const bfloat128 x = w4_clean(v_bf16_ld_tnsr_b((int5){k, row, 0, 0, 0}, scores));
  const ushort128 lane = read_lane_id_2b_b() - (unsigned short)skip;
  return v_bf16_sel_less_u16_b(lane, (unsigned short)n, x, W4_BF_INF_NEG);
}

// Max commutes with widening finite BF16. Widen only the final vector.
static inline float64 w4_peak(tensor scores, int row, int lo, int hi) {
  int k = lo & ~127;
  bfloat128 a = W4_BF_INF_NEG, b = a, c = a, d = a;
  if (k < lo) {
    a = w4_edge(scores, row, k, lo, hi);
    k += 128;
  }
  int5 at = {k, row, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (; k < hi - 1023; k += 1024) {
    const bfloat128 x0 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    const bfloat128 x1 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    const bfloat128 x2 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    const bfloat128 x3 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    const bfloat128 x4 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    const bfloat128 x5 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    const bfloat128 x6 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    const bfloat128 x7 = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
    a = v_bf16_max_b(a, w4_clean(x0));
    b = v_bf16_max_b(b, w4_clean(x1));
    c = v_bf16_max_b(c, w4_clean(x2));
    d = v_bf16_max_b(d, w4_clean(x3));
    a = v_bf16_max_b(a, w4_clean(x4));
    b = v_bf16_max_b(b, w4_clean(x5));
    c = v_bf16_max_b(c, w4_clean(x6));
    d = v_bf16_max_b(d, w4_clean(x7));
  }
  a = v_bf16_max_b(v_bf16_max_b(a, b), v_bf16_max_b(c, d));
  #pragma clang loop unroll(disable)
  for (; k < hi; k += 128) a = v_bf16_max_b(a, w4_edge(scores, row, k, lo, hi));
  const float128 x = v_convert_bf16_to_f32_all_b(a);
  return rq_max_lanes(v_f32_max_b(x.v1, x.v2));
}

static inline float64 w4_bcast0(float64 v) {
  float64 g = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  g = v_f32_mov_group_b(g, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, g);
  return v_f32_shuffle_b(g, (uchar256)((uint64)(0x80u * 0x01010101u)), 0, 0);
}

static inline float64 w4_sum(float64 x) {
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

static inline uchar256 w4_pack(bfloat128 a, bfloat128 b) {
  const bfloat256 pair = {a, b};
  return (uchar256)convert_bfloat256_to_minifloat256(pair, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

// Nonnegative distance from the row maximum. A single unsigned comparison
// rejects both infinities, NaNs and d >= 87.33654022f (bits 0x42aeac4f).
// For live d, z has unit spacing. Its low bits are round(-d / ln(2)).
static inline float64 w4_scale(float64 p, float64 z, float64 d) {
  const float64 e = (float64)v_i32_add_b((int64)p, v_i32_shl_b((int64)z, 23));
  return v_f32_sel_less_u32_b((uint64)d, 0x42aeac4fu, e, 0.0f);
}

static inline float128 w4_pair(float64 v) {
  return (float128){v, v};
}

// Both halves of the BF16 load stay paired through range reduction and
// the relative minimax cubic for 240 * exp(-r), |r| <= ln(2)/2.
static inline float128 w4_exp240(bfloat128 x, float128 peak) {
  const float128 d = v_bf16_madd_acc32_b(x, (bfloat128)1.0f, peak, SW_NEG);
  const float128 z = v_f32_madd_x2_b(d, -TPC_LOG2E_F32, w4_pair(12582912.0f), -TPC_LOG2E_F32);
  const float128 n = v_f32_add_x2_b(z, -12582912.0f, -12582912.0f);
  const float128 r = v_f32_madd_x2_b(n, 0.69314718056f, d, 0.69314718056f);
  float128 p = v_f32_madd_x2_b(r, -39.760421643f, w4_pair(121.19118342f), -39.760421643f);
  p = v_f32_madd_x2_b(r, p.v1, w4_pair(-240.03940458f), p.v2);
  p = v_f32_madd_x2_b(r, p.v1, w4_pair(239.98273765f), p.v2);
  return (float128){w4_scale(p.v1, z.v1, d.v1), w4_scale(p.v2, z.v2, d.v2)};
}

static inline bfloat128 w4_quant(float64 a, float64 b) {
  return convert_float128_to_bfloat128((float128){a, b}, SW_RHNE);
}

// Handle the leading edge and the remaining groups shorter than 512 keys.
// Partial stores encode count minus one and use a zero byte offset.
static inline float64 w4_emit_edge(tensor scores, tensor probs, int row, int k, int width,
                                  int lo, int hi, float64 shift) {
  const int5 at = {k, row, 0, 0, 0};
  const char last = (char)(s_i32_min(width - k, 128) - 1);
  if (k >= hi || k + 128 <= lo) {
    v_u8_st_tnsr_partial(at, probs, (uchar256)0, last, 0, 0);
    return (float64)0.0f;
  }
  const float128 e = w4_exp240(w4_edge(scores, row, k, lo, hi), w4_pair(shift + 0.0f));
  const bfloat128 q = w4_quant(e.v1, e.v2);
  v_u8_st_tnsr_partial(at, probs, w4_pack(q, (bfloat128)0), last, 0, 0);
  return e.v1 + e.v2;
}

// Lane zero writes the low byte of each 16-bit slot. Reuse the input as
// income since the store drops every high byte, preserving key order.
static inline void w4_store(int5 at, tensor probs, float64 x, float64 y) {
  const bfloat128 bf = w4_quant(x, y);
  const minifloat256 q = v_convert_bf16_to_f8_b(bf, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)bf);
  v_u8_st_tnsr(at, probs, (uchar256)q, SW_PACK | SW_PCK_16_TO_8);
}

static inline float64 w4_emit(tensor scores, tensor probs, int row, int width,
                             int lo, int hi, float64 shift) {
  int k = 0;
  float64 sum0 = 0.0f, sum1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (; k + 256 <= lo; k += 256)
    v_u8_st_tnsr((int5){k, row, 0, 0, 0}, probs, (uchar256)0);
  const int first = s_i32_min((lo + 255) & ~255, width);
  #pragma clang loop unroll(disable)
  for (; k < first; k += 128)
    sum0 += w4_emit_edge(scores, probs, row, k, width, lo, hi, shift);

  // Four BF16 loads feed four paired FP32 chains and four packed stores.
  const int end = hi - 511;
  if (k < end) {
    int5 src = {k, row, 0, 0, 0};
    int5 dst = src;
    // Normalize -0 to +0 before the unsigned distance test, as on edges.
    const float128 peak = {shift + 0.0f, shift + 0.0f};
    #pragma clang loop unroll(disable)
    for (; k < end; k += 512) {
      const bfloat128 a = v_bf16_ld_tnsr_b(src, scores); src[0] += 128;
      const bfloat128 b = v_bf16_ld_tnsr_b(src, scores); src[0] += 128;
      const bfloat128 c = v_bf16_ld_tnsr_b(src, scores); src[0] += 128;
      const bfloat128 d = v_bf16_ld_tnsr_b(src, scores); src[0] += 128;
      const float128 p0 = w4_exp240(a, peak);
      const float128 p1 = w4_exp240(b, peak);
      const float128 p2 = w4_exp240(c, peak);
      const float128 p3 = w4_exp240(d, peak);
      sum0 += (p0.v1 + p0.v2) + (p2.v1 + p2.v2);
      sum1 += (p1.v1 + p1.v2) + (p3.v1 + p3.v2);
      w4_store(dst, probs, p0.v1, p0.v2); dst[0] += 128;
      w4_store(dst, probs, p1.v1, p1.v2); dst[0] += 128;
      w4_store(dst, probs, p2.v1, p2.v2); dst[0] += 128;
      w4_store(dst, probs, p3.v1, p3.v2); dst[0] += 128;
    }
  }
  const int tail = s_i32_min((hi + 255) & ~255, width);
  #pragma clang loop unroll(disable)
  for (; k < tail; k += 128)
    sum1 += w4_emit_edge(scores, probs, row, k, width, lo, hi, shift);
  #pragma clang loop unroll(disable)
  for (; k + 256 <= width; k += 256)
    v_u8_st_tnsr((int5){k, row, 0, 0, 0}, probs, (uchar256)0);
  #pragma clang loop unroll(disable)
  for (; k < width; k += 128)
    v_u8_st_tnsr_partial((int5){k, row, 0, 0, 0}, probs, (uchar256)0,
                         (char)(s_i32_min(width - k, 128) - 1), 0, 0);
  // The polynomial includes 240. Undo it once, before adding prior state.
  return w4_sum(sum0 + sum1) * RQ_INV_MAX;
}

void main(tensor scores, tensor m_prev, tensor l_prev, tensor probs_f8,
          tensor scale_out, tensor m_out, tensor l_out, tensor alpha_out, tensor row_limit,
          int prefix, int rows_per_head, int query0, int window, int flags) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int width = get_dim_size(probs_f8, 0);
  const int cap = s_i32_min(prefix, s_i32_min(width, get_dim_size(scores, 0)));
  const int rows = s_i32_min(end[0], get_dim_size(scores, 1));
  #pragma clang loop unroll(disable)
  for (int row = begin[0]; row < rows; ++row) {
    const int5 state = {row, 0, 0, 0, 0};
    int lo = 0, hi = cap;
    if ((flags & W4_CAUSAL) || window > 0) {
      const int next = query0 + (row % rows_per_head) + 1;
      hi = s_i32_min(hi, next);
      if (window > 0) lo = s_i32_max(0, next - window);
    }
    if (flags & W4_RAGGED)
      hi = s_i32_min(hi, s_i32_ld_g((__global int *)gen_addr(state, row_limit)));
    if (hi <= lo) {
      lo = 0;
      hi = 0;
    }
    const float64 old_m = w4_bcast0(v_f32_ld_tnsr_partial_b(state, m_prev, 0, 0, 0));
    const float64 m = v_f32_max_b(old_m, w4_peak(scores, row, lo, hi));
    const float64 shift = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 0.0f, m);
    const float64 alpha = tpc_exp_f32_safe(old_m - shift);
    v_f32_st_tnsr_partial(state, m_out, m, 0, 0, 0);
    v_f32_st_tnsr_partial(state, alpha_out, alpha, 0, 0, 0);
    const float64 sum = w4_emit(scores, probs_f8, row, width, lo, hi, shift);
    const float64 old_l = v_f32_ld_tnsr_partial_b(state, l_prev, 0, 0, 0);
    const float64 l = v_f32_mac_b(alpha, old_l, sum, 0);
    const float64 scale = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 1.0f,
                                             RQ_INV_MAX * tpc_rcp_nonneg_f32(l));
    v_f32_st_tnsr_partial(state, l_out, l, 0, 0, 0);
    v_f32_st_tnsr_partial(state, scale_out, scale, 0, 0, 0);
  }
}
