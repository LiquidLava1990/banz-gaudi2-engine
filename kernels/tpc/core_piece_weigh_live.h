// SPDX-License-Identifier: Apache-2.0
// Derived from banz_piece_attn_bf16.c and core_fused_piece_weigh_f8_v5.c.
// One quad owns all run/step lanes. Only mode 1 performs lookahead.
// LIVE_PACK_F8 changes the PV contract. Never substitute the two images.
#ifndef CORE_PIECE_WEIGH_LIVE_H
#define CORE_PIECE_WEIGH_LIVE_H
#include "../common/banz_lane_reduce4.h"
#include "../common/tpc_math_safe.h"

#define PA_FIRST 1
#define PA_LAST 2
#define PA_LOW (-1.0e30f)
#define PA_LEAST (-1.0e5f)  // r of a row that has seen no key: below every score
#define PA_OCTAVE 8388608.0f  // 2^23: one octave in the bits of an FP32
#define PA_ONE 0x3F800000u
#define PA_POS(R) s_i32_ld_g((__global int *)gen_addr((int5){1, (R), 0, 0, 0}, meta))

typedef struct {
  int flags, row0, window, first_block, quads_row, kv_heads, covered;
  float scale;
} pa_launch;

// The keys of the tile a row reads: n of them from lo on.
typedef struct {
  int row, lo, n;
} pa_span;

static inline int pa_first_key(int last, int window) { return (window > 0) ? s_i32_max(0, last - window + 1) : 0; }

static inline int pa_row(int quad, int quads, const pa_launch l) {
  const int in_head = quad % (quads / l.kv_heads);
  return in_head / l.quads_row;
}

static inline pa_span pa_find(tensor meta, int quad, int quads, int keys, const pa_launch l) {
  pa_span s;
  s.row = pa_row(quad, quads, l);
  const int last = PA_POS(l.row0 + s.row);
  const int base = ((pa_first_key(PA_POS(0), l.window) >> 7) + l.first_block) << 7;
#ifdef PA_FAULT_EDGE  // planted fault of the test: the newest key is lost
  const int hi = s_i32_min(last - 1 - base, keys - 1);
#else
  const int hi = s_i32_min(last - base, keys - 1);
#endif
  s.lo = s_i32_max(pa_first_key(last, l.window) - base, 0);
  s.n = s_i32_max(hi - s.lo + 1, 0);
  return s;
}

// 2^x from I = x x 2^23 + the bits of 1.0: the bits of I hold the whole octaves and, as a mantissa, the rest u = 1 + part.
// The cubic is 2^(u - 1) within 1.03e-4 and stays inside [1, 2) for every u, so its mantissa takes I's exponent.
#define PA_EXP(E, I)                                                                         \
  do {                                                                                       \
    const float64 _b = (float64)(I);                                                         \
    const float64 _u = v_f32_form_fp_num_b((float64)(uint64)PA_ONE, _b, _b, 0);               \
    float64 _p = v_f32_mac_b(_u, 0.07818526029586792f, (float64)-0.0081326300278306f, 0);     \
    _p = v_f32_mac_b(_p, _u, (float64)0.47709205746650696f, 0);                              \
    _p = v_f32_mac_b(_p, _u, (float64)0.4528583288192749f, 0);                               \
    (E) = v_f32_form_fp_num_b(_b, _p, _p, 0);                                                \
  } while (0)

// X where the row reads the key, else ELSE; AT: the lanes' keys counted from the row's first one.
#define PA_KEEP(X, AT, ELSE) v_f32_sel_less_u32_b((AT), (unsigned int)s.n, (X), (float64)(ELSE))

typedef struct {
  uchar256 m4, m2, m1;
} pa_shuffles;

static inline pa_shuffles pa_shuffles_make(void) {
  const uint64 lane = read_lane_id_4b_b(), g8 = lane & 7u, group = (lane & 8u) << 2u;
  pa_shuffles s;
  s.m4 = (uchar256)((0x80u | group | (g8 ^ 4u)) * 0x01010101u);
  s.m2 = (uchar256)((0x80u | group | (g8 ^ 2u)) * 0x01010101u);
  s.m1 = (uchar256)((0x80u | group | (g8 ^ 1u)) * 0x01010101u);
  return s;
}

// 2^d, d at most 0; exactly 1 for 0, 2^-126 from there on down.
static inline float64 pa_power(float64 d) {
#ifdef PA_FAULT_JOIN  // planted fault of the test: what a row has so far keeps its old weight
  d = (float64)0.0f * d;
#endif
  const int64 bits = v_convert_f32_to_i32_b(v_f32_max_b((d + 127.0f) * PA_OCTAVE, PA_OCTAVE), SW_RHNE);
  float64 e;
  PA_EXP(e, bits);
  return v_f32_sel_eq_f32_b(d, (float64)0.0f, (float64)1.0f, e);
}

// Round the span out to pairs of score vectors. Empty windows can start
// beyond the tile. Canonicalize them before forming any tensor address.
static inline int live_begin(pa_span s) { return s.n ? s.lo & ~127 : 0; }
static inline int live_end(pa_span s) { return s.n ? (s.lo + s.n + 127) & ~127 : 0; }

static inline float128 live_load(tensor scores, int head, int k) {
  const float64 a = v_f32_ld_tnsr_b((int5){k, head, 0, 0, 0}, scores, SW_L0CS);
  const float64 b = v_f32_ld_tnsr_b((int5){k + 64, head, 0, 0, 0}, scores, SW_L0CS);
  return (float128){a, b};
}

// Physical score lanes hold even keys then odd keys. At most two blocks
// need selects. Use unsigned subtraction to reject keys left of the span.
static inline float128 live_mask(float128 x, int k, pa_span s, float fill) {
  const uint64 even = (read_lane_id_4b_b() << 1u) + (unsigned int)(k - s.lo);
  return (float128){PA_KEEP(x.v1, even, fill), PA_KEEP(x.v2, even + 1u, fill)};
}

static inline float64 live_peak(tensor scores, int head, pa_span s) {
  const int end = live_end(s);
  float64 m = PA_LOW;
  #pragma clang loop unroll(disable)
  for (int k = live_begin(s); k < end; k += 128) {
    float128 x = live_load(scores, head, k);
    if (k < s.lo || k + 128 > s.lo + s.n) x = live_mask(x, k, s, PA_LOW);
    m = v_f32_max_b(v_f32_max_b(m, x.v1), x.v2);
  }
  return m;
}

// Same FP32 log2 bias, clamp and cubic as PA_BITS/PA_EXP. Pair each
// even/odd multiply-add using the v5 X2 instructions. No BF16 logits.
static inline float128 live_exp(float128 x, float64 slope, float64 bias) {
  const float128 z = v_f32_madd_x2_b(x, slope, (float128){bias, bias}, slope);
  const float64 a = (float64)v_convert_f32_to_i32_b(v_f32_max_b(z.v1, PA_OCTAVE), SW_RHNE);
  const float64 b = (float64)v_convert_f32_to_i32_b(v_f32_max_b(z.v2, PA_OCTAVE), SW_RHNE);
  const float64 one = (float64)(uint64)PA_ONE;
  const float128 u = {v_f32_form_fp_num_b(one, a, a, 0), v_f32_form_fp_num_b(one, b, b, 0)};
  const float64 c3 = 0.07818526029586792f;
  float128 p = v_f32_madd_x2_vvsv_b(u, c3, -0.0081326300278306f, c3);
  p = v_f32_madd_x2_vvsv_b(p, u.v1, 0.47709205746650696f, u.v2);
  p = v_f32_madd_x2_vvsv_b(p, u.v1, 0.4528583288192749f, u.v2);
  return (float128){v_f32_form_fp_num_b(a, p.v1, p.v1, 0), v_f32_form_fp_num_b(b, p.v2, p.v2, 0)};
}

static inline void live_zero(tensor weights, int head, int k) {
#if LIVE_PACK_F8
  v_u8_st_tnsr((int5){k, head, 0, 0, 0}, weights, (uchar256)0, SW_PACK | SW_PCK_16_TO_8);
#else
  v_bf16_st_tnsr((int5){k, head, 0, 0, 0}, weights, (bfloat128)0);
#endif
}

static inline float128 live_store(tensor weights, int head, int k, float128 e, float128 acc) {
  const int5 dst = {k, head, 0, 0, 0};
#if LIVE_PACK_F8
  // Constant gain stays in PV and the running numerator until last join.
  const float128 scaled = v_f32_mul_x2_b(e, 240.0f, 240.0f);
  const bfloat128 bf = v_convert_f32_to_bf16_all_b(scaled, SW_RHNE);
  const minifloat256 q = v_convert_bf16_to_f8_b(bf, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)bf);
  v_u8_st_tnsr(dst, weights, (uchar256)q, SW_PACK | SW_PCK_16_TO_8);
  return v_f32_add_x2_b(acc, e.v1, e.v2);
#else
  // This conversion interleaves even and odd lanes back into V order.
  const bfloat128 w = v_convert_f32_to_bf16_all_b(e, SW_RHNE);
  v_bf16_st_tnsr(dst, weights, w);
  return v_bf16_mac_acc32_b(w, (bfloat128)(bf16)1.0f, acc);
#endif
}

// As in v5, consume the current row while reducing the next one. Here the
// next work item is four heads away. Nothing crosses an index-space box.
static inline float128 live_emit(tensor scores, tensor weights, int head, int keys, pa_span s,
                                 float64 slope, float64 bias, int stream) {
  const int first = live_begin(s), end = live_end(s);
  float128 acc = {(float64)0.0f, (float64)0.0f};
  float64 peak = PA_LOW;
  #pragma clang loop unroll(disable)
  for (int k = 0; k < first; k += 128) live_zero(weights, head, k);
  int k = first;
  if (k < s.lo && k < end) {
    const float128 e = live_exp(live_load(scores, head, k), slope, bias);
    acc = live_store(weights, head, k, live_mask(e, k, s, 0.0f), acc);
    k += 128;
  }
  // Two independent X2 chains. Load all four vectors before range
  // reduction, but preserve the order of the rounded BF16 accumulation.
  const int full = s.n ? s.lo + s.n : 0;
  #pragma clang loop unroll(disable)
  for (; k + 256 <= full; k += 256) {
    const float128 x = live_load(scores, head, k);
    const float128 y = live_load(scores, head, k + 128);
    if (stream) {
      const float128 u = live_load(scores, head + 4, k);
      const float128 v = live_load(scores, head + 4, k + 128);
      peak = v_f32_max_b(v_f32_max_b(peak, u.v1), u.v2);
      peak = v_f32_max_b(v_f32_max_b(peak, v.v1), v.v2);
    }
    const float128 a = live_exp(x, slope, bias);
    const float128 b = live_exp(y, slope, bias);
    acc = live_store(weights, head, k, a, acc);
    acc = live_store(weights, head, k + 128, b, acc);
  }
  // At most one whole pair and one right edge. Full tiles are multiples
  // of 256, so a streaming iteration never needs an edge or a tail.
  #pragma clang loop unroll(disable)
  for (; k < end; k += 128) {
    float128 e = live_exp(live_load(scores, head, k), slope, bias);
    if (k + 128 > full) e = live_mask(e, k, s, 0.0f);
    acc = live_store(weights, head, k, e, acc);
  }
  #pragma clang loop unroll(disable)
  for (; k < keys; k += 128) live_zero(weights, head, k);
  return (float128){acc.v1 + acc.v2, peak};
}

static inline float64 live_weigh(tensor scores, tensor weights, tensor run, tensor step, int quad,
                                 int keys, pa_span s, pa_launch l, pa_shuffles sh,
                                 int have_peak, float64 peak, int stream) {
  const int at = quad * 4;
  if (!have_peak) {
    const float256 maxima = {live_peak(scores, at, s), live_peak(scores, at + 1, s),
                             live_peak(scores, at + 2, s), live_peak(scores, at + 3, s)};
    peak = blr4_reduce4(maxima, sh.m4, sh.m2, sh.m1, 1);
  }
  const float64 high = peak * l.scale;
  const int5 at_r = {0, 0, quad, 0, 0}, at_z = {0, 1, quad, 0, 0};
  float64 r = v_f32_max_b(high, PA_LEAST), old = r, z = 0.0f;
  if (!(l.flags & PA_FIRST)) {
    old = v_f32_ld_tnsr_b(at_r, run);
    z = v_f32_ld_tnsr_b(at_z, run);
    r = v_f32_max_b(r, old);
  }
  const float64 less = pa_power(old - r), bias = (127.0f - r) * PA_OCTAVE, octaves = l.scale * PA_OCTAVE;
  const float64 r0 = BLR4_BCAST_DG(bias, 0), r1 = BLR4_BCAST_DG(bias, 1), r2 = BLR4_BCAST_DG(bias, 2), r3 = BLR4_BCAST_DG(bias, 3);
  const float128 a = live_emit(scores, weights, at, keys, s, octaves, r0, stream);
  const float128 b = live_emit(scores, weights, at + 1, keys, s, octaves, r1, stream);
  const float128 c = live_emit(scores, weights, at + 2, keys, s, octaves, r2, stream);
  const float128 d = live_emit(scores, weights, at + 3, keys, s, octaves, r3, stream);
  const float256 sum = {a.v1, b.v1, c.v1, d.v1};
  z = v_f32_mac_b(z, less, blr4_reduce4(sum, sh.m4, sh.m2, sh.m1, 0), 0);
  v_f32_st_tnsr(at_r, run, r);
  v_f32_st_tnsr(at_z, run, z);
  v_f32_st_tnsr((int5){0, quad, 0, 0, 0}, step, less);
  if (!stream) return (float64)0.0f;
  return blr4_reduce4((float256){a.v2, b.v2, c.v2, d.v2}, sh.m4, sh.m2, sh.m1, 1);
}

// The tiles hold every key of the row, counted from the piece's first row.
static inline int pa_covered(tensor meta, int row, const pa_launch l) {
  return (PA_POS(row) >> 7) - (pa_first_key(PA_POS(0), l.window) >> 7) < l.covered;
}

static inline void pa_join(tensor values, tensor sums, tensor run, tensor step, tensor meta, tensor out, int quad, const pa_launch l) {
  const int quads = get_dim_size(step, 1), row = pa_row(quad, quads, l), first = l.flags & PA_FIRST, last = l.flags & PA_LAST;
  const int head = (quad / (quads / l.kv_heads) * l.quads_row + quad % l.quads_row) * 4;
  const float64 less = v_f32_ld_tnsr_b((int5){0, quad, 0, 0, 0}, step);
  float64 part = 0.0f;
  if (last) {
    part = tpc_rcp_nonneg_f32(v_f32_ld_tnsr_b((int5){0, 1, quad, 0, 0}, run));
#if LIVE_PACK_F8
    part = part * (1.0f / 240.0f);
#endif
    if (!pa_covered(meta, l.row0 + row, l)) part = (float64)(uint64)0x7FC00000u;
  }
  float64 fs[4] = {BLR4_BCAST_DG(less, 0), BLR4_BCAST_DG(less, 1), BLR4_BCAST_DG(less, 2), BLR4_BCAST_DG(less, 3)};
  float64 ps[4] = {BLR4_BCAST_DG(part, 0), BLR4_BCAST_DG(part, 1), BLR4_BCAST_DG(part, 2), BLR4_BCAST_DG(part, 3)};
  #pragma clang loop unroll(full)
  for (int h = 0; h < 4; ++h) {
    const int5 lo_at = {0, quad * 4 + h, 0, 0, 0}, hi_at = {64, quad * 4 + h, 0, 0, 0};
    float64 lo = v_f32_ld_tnsr_b(lo_at, values), hi = v_f32_ld_tnsr_b(hi_at, values);
    if (!first) {
      lo = v_f32_mac_b(v_f32_ld_tnsr_b(lo_at, sums), fs[h], lo, 0);
      hi = v_f32_mac_b(v_f32_ld_tnsr_b(hi_at, sums), fs[h], hi, 0);
    }
    if (last) {
      const bfloat128 y = convert_float128_to_bfloat128((float128){lo * ps[h], hi * ps[h]}, SW_LINEAR | SW_RHNE);
      v_bf16_st_tnsr((int5){0, head + h, row, 0, 0}, out, y);
    } else {
      v_f32_st_tnsr(lo_at, sums, lo);
      v_f32_st_tnsr(hi_at, sums, hi);
    }
  }
}

static inline void pa_queries(tensor q, tensor to, int quad, const pa_launch l) {
  const int quads = get_dim_size(to, 1) / 4, row = pa_row(quad, quads, l);
  const int head = (quad / (quads / l.kv_heads) * l.quads_row + quad % l.quads_row) * 4;
  #pragma clang loop unroll(full)
  for (int h = 0; h < 4; ++h) {
    v_bf16_st_tnsr((int5){0, quad * 4 + h, 0, 0, 0}, to, v_bf16_ld_tnsr_b((int5){0, head + h, row, 0, 0}, q));
  }
}

static inline void live_piece(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, pa_launch l, int mode) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int quads = s_i32_min(end[0], get_dim_size((mode == 0) ? t5 : t0, 1) / 4);
  if (begin[0] >= quads) return;
  if (mode == 1) {
    const int keys = get_dim_size(t0, 0), total = get_dim_size(t3, 1);
    const pa_shuffles sh = pa_shuffles_make();
    pa_span s = pa_find(t4, begin[0], total, keys, l);
    int have_peak = 0;
    float64 peak = 0.0f;
    #pragma clang loop unroll(disable)
    for (int i = begin[0]; i < quads; ++i) {
      pa_span next = s;
      if (i + 1 < quads) next = pa_find(t4, i + 1, total, keys, l);
      const int stream = i + 1 < quads && s.n == keys && next.n == keys;
      peak = live_weigh(t0, t1, t2, t3, i, keys, s, l, sh, have_peak, peak, stream);
      have_peak = stream;
      s = next;
    }
    return;
  }
  #pragma clang loop unroll(disable)
  for (int i = begin[0]; i < quads; ++i) {
    if (mode == 0) pa_queries(t0, t5, i, l);
    else pa_join(t0, t1, t2, t3, t4, t5, i, l);
  }
}

#endif
