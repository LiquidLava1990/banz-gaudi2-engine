// SPDX-License-Identifier: Apache-2.0
// One index owns one entire row-head. Scores are prescaled natural logits.
// The FP8 payload and its final FP32 row scale together encode probabilities.
// Row-state math from kernels/common/tpc_math_safe.h. Keep the same FP32
// evaluation order for alpha and scale in this standalone translation unit.
#define TPC_LOG2E_F32  1.4426950408889634f
#define TPC_LN2_HI_F32 6.9314575195e-01f
#define TPC_LN2_LO_F32 1.4286067653e-06f

static inline float64 tpc_exp_f32_safe(float64 x) {
  uint64 xabs = (uint64)x & 0x7fffffffu;
  float64 xc = v_f32_min_b(v_f32_max_b(x, -87.33654022f), 88.37626266f);
  int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  float64 r2 = r * r, r4 = r2 * r2;
  float64 q0 = v_f32_mac_b(r2, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f, 0);
  float64 q1 = v_f32_mac_b(r2, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f, 0);
  float64 mant = v_f32_mac_b(r4, q0, q1, 0);
  float64 res = (float64)v_i32_add_b((int64)mant, v_i32_shl_b(ni, 23));
  res = v_f32_sel_less_f32_b(x, -87.33654022f, 0.0f, res);
  res = v_f32_sel_grt_f32_b(x, 88.72283911f, (float64)(uint64)0x7f800000u, res);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, res);
}

static inline float64 tpc_rcp_nonneg_f32(float64 x) {
  uint64 xbits = (uint64)x;
  uint64 xabs = xbits & 0x7fffffffu;
  float64 x_fin = v_f32_sel_grt_u32_b(xbits, 0x7f7fffffu, 1.0f, x);
  float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x_fin, 1.0f);
  uint64 sbits = (uint64)safe;
  float64 scaled = v_f32_sel_grt_u32_b(sbits, 0x7dffffffu, safe * 0.0625f, safe);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)scaled);
  y = v_f32_mac_b(y, 1.0f - scaled * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - scaled * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - scaled * y, y, 0);
  y = v_f32_sel_grt_u32_b(sbits, 0x7dffffffu, y * 0.0625f, y);
  y = v_f32_sel_eq_u32_b(xbits, 0x7f800000u, 0.0f, y);
  y = v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, y);
}

#define W6_INV_MAX (1.0f / 240.0f)

#define W6_BF_INF_NEG ((bfloat128)(ushort128)0xff80u)
#define W6_CAUSAL 1
#define W6_RAGGED 2

// Ordered comparison maps NaNs and +Inf to -Inf and leaves -Inf alone.
static inline bfloat128 w6_clean(bfloat128 x) {
  return v_bf16_sel_less_bf16_b(x, (bfloat128)(ushort128)0x7f80u, x, W6_BF_INF_NEG);
}

// Handle both edges in one vector, including a window shorter than 128.
static inline bfloat128 w6_edge(tensor scores, int row, int k, int lo, int hi) {
  const int skip = s_i32_max(lo - k, 0);
  const int n = s_i32_min(hi - k, 128) - skip;
  if (n <= 0) return W6_BF_INF_NEG;
  const bfloat128 x = w6_clean(v_bf16_ld_tnsr_b((int5){k, row, 0, 0, 0}, scores));
  const ushort128 lane = read_lane_id_2b_b() - (unsigned short)skip;
  return v_bf16_sel_less_u16_b(lane, (unsigned short)n, x, W6_BF_INF_NEG);
}

static inline float64 w6_max_lanes(float64 x) {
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
static inline float64 w6_peak(tensor scores, int row, int lo, int hi) {
  int k = lo & ~127;
  bfloat128 a = W6_BF_INF_NEG, b = a, c = a, d = a;
  if (k < lo) {
    a = w6_edge(scores, row, k, lo, hi);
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
      a = v_bf16_max_b(a, w6_clean(x0));
      b = v_bf16_max_b(b, w6_clean(x1));
      c = v_bf16_max_b(c, w6_clean(x2));
      d = v_bf16_max_b(d, w6_clean(x3));
      a = v_bf16_max_b(a, w6_clean(x4));
      b = v_bf16_max_b(b, w6_clean(x5));
      c = v_bf16_max_b(c, w6_clean(x6));
      d = v_bf16_max_b(d, w6_clean(x7));
      x0 = y0; x1 = y1; x2 = y2; x3 = y3;
      x4 = y4; x5 = y5; x6 = y6; x7 = y7;
    }
    a = v_bf16_max_b(a, w6_clean(x0));
    b = v_bf16_max_b(b, w6_clean(x1));
    c = v_bf16_max_b(c, w6_clean(x2));
    d = v_bf16_max_b(d, w6_clean(x3));
    a = v_bf16_max_b(a, w6_clean(x4));
    b = v_bf16_max_b(b, w6_clean(x5));
    c = v_bf16_max_b(c, w6_clean(x6));
    d = v_bf16_max_b(d, w6_clean(x7));
  }
  a = v_bf16_max_b(v_bf16_max_b(a, b), v_bf16_max_b(c, d));
  #pragma clang loop unroll(disable)
  for (; k < hi; k += 128) a = v_bf16_max_b(a, w6_edge(scores, row, k, lo, hi));
  const float128 x = v_convert_bf16_to_f32_all_b(a);
  return w6_max_lanes(v_f32_max_b(x.v1, x.v2));
}

static inline float64 w6_bcast0(float64 v) {
  float64 g = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  g = v_f32_mov_group_b(g, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                         SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, g);
  return v_f32_shuffle_b(g, (uchar256)((uint64)(0x80u * 0x01010101u)), 0, 0);
}

static inline float64 w6_sum(float64 x) {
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

static inline uchar256 w6_pack(bfloat128 a, bfloat128 b) {
  const bfloat256 pair = {a, b};
  return (uchar256)convert_bfloat256_to_minifloat256(pair, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

// Apply the unsigned cutoff before range reduction. Invalid distances
// become 88.75, whose rounded base-two exponent is -128.
static inline float64 w6_distance(float64 d) {
  return v_f32_sel_less_u32_b((uint64)d, 0x42aeac4fu, d, 88.75f);
}

static inline float128 w6_pair(float64 v) {
  return (float128){v, v};
}

// A stage carries two paired residuals and their biased exponents. Leave
// the shifts for the next stage, where they can fill Horner latency slots.
static inline float128 w6_distances(bfloat128 x, float128 peak) {
  const float128 raw = v_bf16_madd_acc32_b(x, (bfloat128)1.0f, peak, SW_NEG);
  return (float128){w6_distance(raw.v1), w6_distance(raw.v2)};
}

static inline float128 w6_exponent(float128 d) {
  const float64 slope = -TPC_LOG2E_F32;
  return v_f32_madd_x2_vvsv_b(d, slope, 12583040.0f, slope);
}

static inline float128 w6_residual(float128 d, float128 z) {
  const float128 n = v_f32_add_x2_b(z, -12583040.0f, -12583040.0f);
  return v_f32_madd_x2_b(n, 0.69314718056f, d, 0.69314718056f);
}

// The even bias preserves nearest-even ties. The shifted low bits encode
// 2^(n+1), including zero for n = -128. The cubic includes a factor of 120.
static inline float128 w6_finish(float128 r, float128 z) {
  const float64 c3 = -19.8802108215f;
  float128 p = v_f32_madd_x2_vvsv_b(r, c3, 60.59559171f, c3);
  p = v_f32_madd_x2_vvsv_b(r, p.v1, -120.01970229f, p.v2);
  p = v_f32_madd_x2_vvsv_b(r, p.v1, 119.991368825f, p.v2);
  const float64 a = (float64)v_i32_shl_b((int64)z.v1, 23);
  const float64 b = (float64)v_i32_shl_b((int64)z.v2, 23);
  return v_f32_mul_x2_b(p, a, b);
}

static inline float128 w6_exp240(bfloat128 x, float128 peak) {
  const float128 d = w6_distances(x, peak);
  const float128 z = w6_exponent(d);
  return w6_finish(w6_residual(d, z), z);
}

static inline bfloat128 w6_quant(float64 a, float64 b) {
  return convert_float128_to_bfloat128((float128){a, b}, SW_RHNE);
}

// Handle the leading edge and the remaining groups shorter than 512 keys.
// Partial stores encode count minus one and use a zero byte offset.
static inline float64 w6_emit_edge(tensor scores, tensor probs, int row, int k, int width,
                                  int lo, int hi, float64 shift) {
  const int5 at = {k, row, 0, 0, 0};
  const char last = (char)(s_i32_min(width - k, 128) - 1);
  if (k >= hi || k + 128 <= lo) {
    v_u8_st_tnsr_partial(at, probs, (uchar256)0, last, 0, 0);
    return (float64)0.0f;
  }
  const float128 e = w6_exp240(w6_edge(scores, row, k, lo, hi), w6_pair(shift + 0.0f));
  const bfloat128 q = w6_quant(e.v1, e.v2);
  v_u8_st_tnsr_partial(at, probs, w6_pack(q, (bfloat128)0), last, 0, 0);
  return e.v1 + e.v2;
}

// Lane zero writes the low byte of each 16-bit slot. Reuse the input as
// income since the store drops every high byte, preserving key order.
static inline void w6_store(int5 at, tensor probs, float64 x, float64 y) {
  const bfloat128 bf = w6_quant(x, y);
  const minifloat256 q = v_convert_bf16_to_f8_b(bf, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)bf);
  v_u8_st_tnsr(at, probs, (uchar256)q, SW_PACK | SW_PCK_16_TO_8);
}

static inline float128 w6_add(float128 x, float128 y) {
  return v_f32_add_x2_b(x, y.v1, y.v2);
}

// The two reads share the outgoing store position in the first dimension.
// The caller only enables them when the following row belongs to this box.
static inline bfloat128 w6_peak2(tensor scores, int5 at, bfloat128 prev) {
  const bfloat128 a = v_bf16_ld_tnsr_b(at, scores, SW_L0CS); at[0] += 128;
  const bfloat128 b = v_bf16_ld_tnsr_b(at, scores, SW_L0CS);
  return v_bf16_max_b(prev, v_bf16_max_b(w6_clean(a), w6_clean(b)));
}

static inline void w6_store2(int5 dst, tensor probs, float128 a, float128 b) {
  w6_store(dst, probs, a.v1, a.v2); dst[0] += 128;
  w6_store(dst, probs, b.v1, b.v2);
}

// Process a multiple of 256 keys, at least 512. Both call sites supply a
// literal for lookahead. Return the folded lane sums and optional next peak.
static inline float128 w6_bulk(tensor scores, tensor probs, int row, int start,
                               int count, float64 shift, float64 initial, int lookahead) {
  int5 src = {start, row, 0, 0, 0};
  int5 dst = src;
  int5 next = {start, row + 1, 0, 0, 0};
  const float128 peak = w6_pair(shift + 0.0f);
  float128 acc = {initial, (float64)0.0f};
  bfloat128 mx = W6_BF_INF_NEG;

  // Prime the write stage with pair 0 and the cubic stage with pair 1.
  const bfloat128 a = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
  const bfloat128 b = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
  const bfloat128 c = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
  const bfloat128 d = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
  float128 e0 = w6_exp240(a, peak);
  float128 e1 = w6_exp240(b, peak);
  const float128 dc = w6_distances(c, peak), dd = w6_distances(d, peak);
  float128 z0 = w6_exponent(dc), z1 = w6_exponent(dd);
  float128 r0 = w6_residual(dc, z0), r1 = w6_residual(dd, z1);

  // Three independent ages of work. A dependency from the new loads to
  // the stores now spans two back edges instead of one loop body.
  #pragma clang loop unroll(disable)
  for (int k = 512; k < count; k += 256) {
    const bfloat128 x = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    const bfloat128 y = v_bf16_ld_tnsr_b(src, scores, SW_L0CS); src[0] += 128;
    if (lookahead) {
      mx = w6_peak2(scores, next, mx);
      next[0] += 256;
    }
    const float128 dx = w6_distances(x, peak), dy = w6_distances(y, peak);
    const float128 p = w6_finish(r0, z0), q = w6_finish(r1, z1);
    acc = w6_add(acc, w6_add(e0, e1));
    w6_store2(dst, probs, e0, e1);
    dst[0] += 256;
    z0 = w6_exponent(dx);
    z1 = w6_exponent(dy);
    r0 = w6_residual(dx, z0);
    r1 = w6_residual(dy, z1);
    e0 = p;
    e1 = q;
  }

  // Drain even for count == 512. No speculative reads beyond count.
  if (lookahead) {
    mx = w6_peak2(scores, next, mx);
    next[0] += 256;
    mx = w6_peak2(scores, next, mx);
  }
  const float128 p = w6_finish(r0, z0), q = w6_finish(r1, z1);
  w6_store2(dst, probs, e0, e1);
  dst[0] += 256;
  w6_store2(dst, probs, p, q);
  acc = w6_add(acc, w6_add(e0, e1));
  acc = w6_add(acc, w6_add(p, q));
  float64 following = 0.0f;
  if (lookahead) {
    const float128 wide = v_convert_bf16_to_f32_all_b(mx);
    following = w6_max_lanes(v_f32_max_b(wide.v1, wide.v2));
  }
  return (float128){acc.v1 + acc.v2, following};
}

static inline float64 w6_emit(tensor scores, tensor probs, int row, int width,
                             int lo, int hi, float64 shift) {
  int k = 0;
  float64 sum0 = 0.0f, sum1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (; k + 256 <= lo; k += 256)
    v_u8_st_tnsr((int5){k, row, 0, 0, 0}, probs, (uchar256)0);
  const int first = s_i32_min((lo + 255) & ~255, width);
  #pragma clang loop unroll(disable)
  for (; k < first; k += 128)
    sum0 += w6_emit_edge(scores, probs, row, k, width, lo, hi, shift);

  const int count = (hi - k) & ~255;
  if (count >= 512) {
    const float128 result = w6_bulk(scores, probs, row, k, count, shift, sum0, 0);
    sum0 = result.v1;
    k += count;
  }
  const int tail = s_i32_min((hi + 255) & ~255, width);
  #pragma clang loop unroll(disable)
  for (; k < tail; k += 128)
    sum1 += w6_emit_edge(scores, probs, row, k, width, lo, hi, shift);
  #pragma clang loop unroll(disable)
  for (; k + 256 <= width; k += 256)
    v_u8_st_tnsr((int5){k, row, 0, 0, 0}, probs, (uchar256)0);
  #pragma clang loop unroll(disable)
  for (; k < width; k += 128)
    v_u8_st_tnsr_partial((int5){k, row, 0, 0, 0}, probs, (uchar256)0,
                         (char)(s_i32_min(width - k, 128) - 1), 0, 0);
  // The polynomial includes 240. Undo it once, before adding prior state.
  return w6_sum(sum0 + sum1) * W6_INV_MAX;
}

void main(tensor scores, tensor m_prev, tensor l_prev, tensor probs_f8,
          tensor scale_out, tensor m_out, tensor l_out, tensor alpha_out, tensor row_limit,
          int prefix, int rows_per_head, int query0, int window, int flags) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int width = get_dim_size(probs_f8, 0);
  const int cap = s_i32_min(prefix, s_i32_min(width, get_dim_size(scores, 0)));
  const int rows = s_i32_min(end[0], get_dim_size(scores, 1));
  const int stream = flags == 0 && window <= 0 && cap == width &&
                     width >= 512 && (width & 255) == 0;
  float64 next_peak = 0.0f;
  #pragma clang loop unroll(disable)
  for (int row = begin[0]; row < rows; ++row) {
    const int5 state = {row, 0, 0, 0, 0};
    int lo = 0, hi = cap;
    if ((flags & W6_CAUSAL) || window > 0) {
      const int next = query0 + (row % rows_per_head) + 1;
      hi = s_i32_min(hi, next);
      if (window > 0) lo = s_i32_max(0, next - window);
    }
    if (flags & W6_RAGGED)
      hi = s_i32_min(hi, s_i32_ld_g((__global int *)gen_addr(state, row_limit)));
    if (hi <= lo) {
      lo = 0;
      hi = 0;
    }
    const float64 old_m = w6_bcast0(v_f32_ld_tnsr_partial_b(state, m_prev, 0, 0, 0));
    const float64 row_peak = stream && row > begin[0] ? next_peak : w6_peak(scores, row, lo, hi);
    const float64 m = v_f32_max_b(old_m, row_peak);
    const float64 shift = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 0.0f, m);
    const float64 alpha = tpc_exp_f32_safe(old_m - shift);
    v_f32_st_tnsr_partial(state, m_out, m, 0, 0, 0);
    v_f32_st_tnsr_partial(state, alpha_out, alpha, 0, 0, 0);
    float64 sum;
    if (stream && row + 1 < rows) {
      const float128 result = w6_bulk(scores, probs_f8, row, 0, width, shift, 0.0f, 1);
      sum = w6_sum(result.v1) * W6_INV_MAX;
      next_peak = result.v2;
    } else {
      sum = w6_emit(scores, probs_f8, row, width, lo, hi, shift);
    }
    const float64 old_l = v_f32_ld_tnsr_partial_b(state, l_prev, 0, 0, 0);
    const float64 l = v_f32_mac_b(alpha, old_l, sum, 0);
    const float64 scale = v_f32_sel_eq_u32_b((uint64)m, 0xff800000u, 1.0f,
                                             W6_INV_MAX * tpc_rcp_nonneg_f32(l));
    v_f32_st_tnsr_partial(state, l_out, l, 0, 0, 0);
    v_f32_st_tnsr_partial(state, scale_out, scale, 0, 0, 0);
  }
}
