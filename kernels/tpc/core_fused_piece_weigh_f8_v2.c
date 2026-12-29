// SPDX-License-Identifier: Apache-2.0
// One index owns one entire row-head. Scores are prescaled natural logits.
// The FP8 payload and its final FP32 row scale together encode probabilities.
#include "../common/tpc_math_safe.h"
#include "../common/banz_row_quant.h"

#define W2_NEG_INF ((float64)(uint64)0xff800000u)
#define W2_BF_INF_NEG ((bfloat128)(ushort128)0xff80u)
#define W2_CAUSAL 1
#define W2_RAGGED 2

static inline bfloat128 w2_clean(bfloat128 x) {
  const ushort128 mag = (ushort128)x & (unsigned short)0x7fffu;
  return v_bf16_sel_less_u16_b(mag, (unsigned short)0x7f80u, x, W2_BF_INF_NEG);
}

// Handle both edges in one vector, including a window shorter than 128.
static inline bfloat128 w2_edge(tensor scores, int row, int k, int lo, int hi) {
  const int skip = s_i32_max(lo - k, 0);
  const int n = s_i32_min(hi - k, 128) - skip;
  if (n <= 0) return W2_BF_INF_NEG;
  const bfloat128 x = w2_clean(v_bf16_ld_tnsr_b((int5){k, row, 0, 0, 0}, scores));
  const ushort128 lane = read_lane_id_2b_b() - (unsigned short)skip;
  return v_bf16_sel_less_u16_b(lane, (unsigned short)n, x, W2_BF_INF_NEG);
}

// Max commutes with widening finite BF16. Widen only the final vector.
static inline float64 w2_peak(tensor scores, int row, int lo, int hi) {
  int k = lo & ~127;
  bfloat128 a = W2_BF_INF_NEG, b = a, c = a, d = a;
  if (k < lo) {
    a = w2_edge(scores, row, k, lo, hi);
    k += 128;
  }
  int5 at = {k, row, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (; k + 1024 <= hi; k += 1024) {
    const bfloat128 x0 = v_bf16_ld_tnsr_b(at, scores); at[0] += 128;
    const bfloat128 x1 = v_bf16_ld_tnsr_b(at, scores); at[0] += 128;
    const bfloat128 x2 = v_bf16_ld_tnsr_b(at, scores); at[0] += 128;
    const bfloat128 x3 = v_bf16_ld_tnsr_b(at, scores); at[0] += 128;
    const bfloat128 x4 = v_bf16_ld_tnsr_b(at, scores); at[0] += 128;
    const bfloat128 x5 = v_bf16_ld_tnsr_b(at, scores); at[0] += 128;
    const bfloat128 x6 = v_bf16_ld_tnsr_b(at, scores); at[0] += 128;
    const bfloat128 x7 = v_bf16_ld_tnsr_b(at, scores); at[0] += 128;
    a = v_bf16_max_b(a, w2_clean(x0));
    b = v_bf16_max_b(b, w2_clean(x1));
    c = v_bf16_max_b(c, w2_clean(x2));
    d = v_bf16_max_b(d, w2_clean(x3));
    a = v_bf16_max_b(a, w2_clean(x4));
    b = v_bf16_max_b(b, w2_clean(x5));
    c = v_bf16_max_b(c, w2_clean(x6));
    d = v_bf16_max_b(d, w2_clean(x7));
  }
  a = v_bf16_max_b(v_bf16_max_b(a, b), v_bf16_max_b(c, d));
  #pragma clang loop unroll(disable)
  for (; k < hi; k += 128) a = v_bf16_max_b(a, w2_edge(scores, row, k, lo, hi));
  const float128 x = v_convert_bf16_to_f32_all_b(a);
  return rq_max_lanes(v_f32_max_b(x.v1, x.v2));
}

static inline float64 w2_bcast0(float64 v) {
  float64 g = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  g = v_f32_mov_group_b(g, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, g);
  return v_f32_shuffle_b(g, (uchar256)((uint64)(0x80u * 0x01010101u)), 0, 0);
}

static inline float64 w2_sum(float64 x) {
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

static inline uchar256 w2_pack(bfloat128 a, bfloat128 b) {
  const bfloat256 pair = {a, b};
  return (uchar256)convert_bfloat256_to_minifloat256(pair, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

// Only the two boundary groups need partial stores. Size encodes count minus one.
static inline float64 w2_emit_edge(tensor scores, tensor probs, int row, int k, int width,
                                  int lo, int hi, float64 shift) {
  const int5 at = {k, row, 0, 0, 0};
  const char last = (char)(s_i32_min(width - k, 128) - 1);
  if (k >= hi || k + 128 <= lo) {
    v_u8_st_tnsr_partial(at, probs, (uchar256)0, last, 0, 0);
    return (float64)0.0f;
  }
  const float128 x = v_convert_bf16_to_f32_all_b(w2_edge(scores, row, k, lo, hi));
  float64 e0, e1;
  TPC_EXP_NEG_F32_PAIR(x.v1 - shift, x.v2 - shift, e0, e1);
  const bfloat128 q = rq_scaled(e0, e1, (float64)RQ_MAX);
  v_u8_st_tnsr_partial(at, probs, w2_pack(q, (bfloat128)0), last, 0, 0);
  return e0 + e1;
}

static inline float64 w2_emit(tensor scores, tensor probs, int row, int width,
                             int lo, int hi, float64 shift) {
  int k = 0;
  float64 sum0 = 0.0f, sum1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (; k + 256 <= lo; k += 256)
    v_u8_st_tnsr((int5){k, row, 0, 0, 0}, probs, (uchar256)0);
  const int first = s_i32_min((lo + 255) & ~255, width);
  #pragma clang loop unroll(disable)
  for (; k < first; k += 128)
    sum0 += w2_emit_edge(scores, probs, row, k, width, lo, hi, shift);

  // Keep the next two loads independent of the current quad's exp and pack.
  const int end = hi & ~255;
  if (k < end) {
    int5 src = {k, row, 0, 0, 0};
    int5 dst = src;
    bfloat128 a = v_bf16_ld_tnsr_b(src, scores); src[0] += 128;
    bfloat128 b = v_bf16_ld_tnsr_b(src, scores); src[0] += 128;
    #pragma clang loop unroll(disable)
    for (; k < end; k += 256) {
      const float128 x = v_convert_bf16_to_f32_all_b(w2_clean(a));
      const float128 y = v_convert_bf16_to_f32_all_b(w2_clean(b));
      const int more = k + 256 < end;
      a = v_bf16_ld_tnsr_b(src, scores, 0, (bfloat128)0, more); src[0] += 128;
      b = v_bf16_ld_tnsr_b(src, scores, 0, (bfloat128)0, more); src[0] += 128;
      float64 e0, e1, e2, e3;
      TPC_EXP_NEG_F32_QUAD(x.v1 - shift, x.v2 - shift, y.v1 - shift, y.v2 - shift,
                           e0, e1, e2, e3);
      sum0 += e0 + e1;
      sum1 += e2 + e3;
      const bfloat128 q0 = rq_scaled(e0, e1, (float64)RQ_MAX);
      const bfloat128 q1 = rq_scaled(e2, e3, (float64)RQ_MAX);
      v_u8_st_tnsr(dst, probs, w2_pack(q0, q1));
      dst[0] += 256;
    }
  }
  const int tail = s_i32_min((hi + 255) & ~255, width);
  #pragma clang loop unroll(disable)
  for (; k < tail; k += 128)
    sum1 += w2_emit_edge(scores, probs, row, k, width, lo, hi, shift);
  #pragma clang loop unroll(disable)
  for (; k + 256 <= width; k += 256)
    v_u8_st_tnsr((int5){k, row, 0, 0, 0}, probs, (uchar256)0);
  #pragma clang loop unroll(disable)
  for (; k < width; k += 128)
    v_u8_st_tnsr_partial((int5){k, row, 0, 0, 0}, probs, (uchar256)0,
                         (char)(s_i32_min(width - k, 128) - 1), 0, 0);
  return w2_sum(sum0 + sum1);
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
    if ((flags & W2_CAUSAL) || window > 0) {
      const int next = query0 + (row % rows_per_head) + 1;
      hi = s_i32_min(hi, next);
      if (window > 0) lo = s_i32_max(0, next - window);
    }
    if (flags & W2_RAGGED)
      hi = s_i32_min(hi, s_i32_ld_g((__global int *)gen_addr(state, row_limit)));
    if (hi <= lo) {
      lo = 0;
      hi = 0;
    }
    const float64 old_m = w2_bcast0(v_f32_ld_tnsr_partial_b(state, m_prev, 0, 0, 0));
    const float64 m = v_f32_max_b(old_m, w2_peak(scores, row, lo, hi));
    const float64 shift = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 0.0f, m);
    const float64 alpha = tpc_exp_f32_safe(old_m - shift);
    v_f32_st_tnsr_partial(state, m_out, m, 0, 0, 0);
    v_f32_st_tnsr_partial(state, alpha_out, alpha, 0, 0, 0);
    const float64 sum = w2_emit(scores, probs_f8, row, width, lo, hi, shift);
    const float64 old_l = v_f32_ld_tnsr_partial_b(state, l_prev, 0, 0, 0);
    const float64 l = v_f32_mac_b(alpha, old_l, sum, 0);
    const float64 scale = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 1.0f,
                                             RQ_INV_MAX * tpc_rcp_nonneg_f32(l));
    v_f32_st_tnsr_partial(state, l_out, l, 0, 0, 0);
    v_f32_st_tnsr_partial(state, scale_out, scale, 0, 0, 0);
  }
}
