// SPDX-License-Identifier: Apache-2.0
// The vector side of attention for a piece of a prompt on the matrix engine: many rows of one chat (positions rising) read
// one copy of their keys. The value tiles come from the gather of banz_grouped_mme_tile_bf16.c, the key tiles from its build
// banz_grouped_mme_pairs_fp4_bf16: of each 128 scores the first 64 are those of the even keys. Plan, launch order
// and buffers: engine/include/banz/core/attention/piece_mme_attn.hpp. The heads of a block of rows on one key head are the
// rows of one matrix product; four of them ("a quad", always of one query row) are the unit of work here.
//
// A row's weights are 2^(score x scale - r) with r the highest score so far: the strongest key weighs exactly 1, so where
// one key rules nothing rounds. When a later tile raises r, what the row has so far, weights' sum and values, shrinks in FP32.
//
// Mode 0, queries: t0 q BF16 [128, heads, rows]   t5 the block's queries BF16 [128, 4 x quads]
// Mode 1, weigh:   t0 scores FP32 [tile keys, 4 x quads]   t1 weights BF16, the same shape
//                  t2 run FP32 [64, 2, quads]: r, sum of the weights; dual group h: head h of the quad
//                  t3 step FP32 [64, quads]: 2^(old r - new r)
// Mode 2, join:    t0 values FP32 [128, 4 x quads]   t1 sums FP32, the same shape   t2, t3 as in mode 1, t2 read
//                  with flag 2 only (another tensor may stand there else)
//                  t5 out BF16 [128, heads, rows], written by a row's last tile
// Tile keys: a multiple of 256.
// t4 meta INT32 [4, rows of the piece], meta[1]: position. q and out begin at the block's first row.
// Index = quad: key head by key head, row by row.
// SRF 0 mode, 1 flags (1: the rows' first tile, 2: their last), 2 the block's first row, 3 window (0: every key), 4 the
// tile's first block, 5 quads a row and key head, 6 key heads, 7 blocks the tiles hold, 8 scale x log2(e) (FP32).
// A row whose keys pass the tiles gets NaN, never a plausible answer.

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

// Scores of a vector as I of PA_EXP; far below r they stay at 2^-126.
#define PA_BITS(S, R) v_convert_f32_to_i32_b(v_f32_max_b(v_f32_mac_b((S), octaves, (R), 0), PA_OCTAVE), SW_RHNE)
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

#define PA_MAX(M, S) (M) = v_f32_max_b((M), (S))
// The next vector of four heads, their places one vector on.
#define PA_NEXT4(S0, S1, S2, S3)                                  \
  const float64 S0 = v_f32_ld_tnsr_b(c0, scores); c0[0] += 64;     \
  const float64 S1 = v_f32_ld_tnsr_b(c1, scores); c1[0] += 64;     \
  const float64 S2 = v_f32_ld_tnsr_b(c2, scores); c2[0] += 64;     \
  const float64 S3 = v_f32_ld_tnsr_b(c3, scores); c3[0] += 64

// The highest score of each head of the quad in its dual group.
static inline float64 pa_highest(tensor scores, int quad, int keys, int part, const pa_span s, const pa_shuffles sh) {
  int5 c0 = {0, quad * 4, 0, 0, 0}, c1 = {0, quad * 4 + 1, 0, 0, 0}, c2 = {0, quad * 4 + 2, 0, 0, 0}, c3 = {0, quad * 4 + 3, 0, 0, 0};
  uint64 key = (read_lane_id_4b_b() << 1u) - (unsigned int)s.lo;  // of the even keys
  float64 m0 = PA_LOW, m1 = PA_LOW, m2 = PA_LOW, m3 = PA_LOW;
  if (!part) {
    #pragma clang loop unroll(disable)
    for (int k = 0; k < keys; k += 256) {
      PA_NEXT4(a0, a1, a2, a3);
      PA_NEXT4(b0, b1, b2, b3);
      PA_NEXT4(d0, d1, d2, d3);
      PA_NEXT4(e0, e1, e2, e3);
      PA_MAX(m0, a0); PA_MAX(m1, a1); PA_MAX(m2, a2); PA_MAX(m3, a3);
      PA_MAX(m0, b0); PA_MAX(m1, b1); PA_MAX(m2, b2); PA_MAX(m3, b3);
      PA_MAX(m0, d0); PA_MAX(m1, d1); PA_MAX(m2, d2); PA_MAX(m3, d3);
      PA_MAX(m0, e0); PA_MAX(m1, e1); PA_MAX(m2, e2); PA_MAX(m3, e3);
    }
  } else {
    #pragma clang loop unroll(disable)
    for (int k = 0; k < keys; k += 128) {
      PA_NEXT4(a0, a1, a2, a3);
      PA_NEXT4(b0, b1, b2, b3);
      const uint64 odd = key + 1u;
      PA_MAX(m0, PA_KEEP(a0, key, PA_LOW)); PA_MAX(m1, PA_KEEP(a1, key, PA_LOW));
      PA_MAX(m2, PA_KEEP(a2, key, PA_LOW)); PA_MAX(m3, PA_KEEP(a3, key, PA_LOW));
      PA_MAX(m0, PA_KEEP(b0, odd, PA_LOW)); PA_MAX(m1, PA_KEEP(b1, odd, PA_LOW));
      PA_MAX(m2, PA_KEEP(b2, odd, PA_LOW)); PA_MAX(m3, PA_KEEP(b3, odd, PA_LOW));
      key = key + 128u;
    }
  }
  return blr4_reduce4((float256){m0, m1, m2, m3}, sh.m4, sh.m2, sh.m1, 1);
}

// The next vector of the head at place C as I of PA_EXP.
#define PA_NEXT_BITS(I, C, R) (I) = PA_BITS(v_f32_ld_tnsr_b((C), scores), (R)); (C)[0] += 64

// Two heads side by side, 128 keys of each a turn; the scores of the next turn load while this one's go through the cubic
// (the compiler does not overlap turns by itself). r0, r1: (127 - r) octaves of the heads. A key the row does not read
// (`part`) weighs exactly 0. The sums add the weights as they are stored, so their rounding cancels where one key rules.
static inline float128 pa_weigh_two(tensor scores, tensor weights, int at, int keys, float64 octaves, float64 r0, float64 r1,
                                    const int part, const pa_span s) {
  const bfloat128 one = (bf16)1.0f;
  float128 za = {(float64)0.0f, (float64)0.0f}, zb = za;
  uint64 key = (read_lane_id_4b_b() << 1u) - (unsigned int)s.lo;  // of the even keys
  int5 ca = {0, at, 0, 0, 0}, cb = {0, at + 1, 0, 0, 0}, wa_at = ca, wb_at = cb;
  int64 a0, a1, b0, b1;
  PA_NEXT_BITS(a0, ca, r0); PA_NEXT_BITS(a1, ca, r0); PA_NEXT_BITS(b0, cb, r1); PA_NEXT_BITS(b1, cb, r1);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < keys; k += 128) {
    float128 e, f;
    PA_EXP(e.v1, a0);
    PA_EXP(e.v2, a1);
    PA_EXP(f.v1, b0);
    PA_EXP(f.v2, b1);
    PA_NEXT_BITS(a0, ca, r0); PA_NEXT_BITS(a1, ca, r0); PA_NEXT_BITS(b0, cb, r1); PA_NEXT_BITS(b1, cb, r1);
    if (part) {
      const uint64 odd = key + 1u;
      e.v1 = PA_KEEP(e.v1, key, 0.0f);
      f.v1 = PA_KEEP(f.v1, key, 0.0f);
      e.v2 = PA_KEEP(e.v2, odd, 0.0f);
      f.v2 = PA_KEEP(f.v2, odd, 0.0f);
      key = key + 128u;
    }
    const bfloat128 wa = v_convert_f32_to_bf16_all_b(e, SW_RHNE), wb = v_convert_f32_to_bf16_all_b(f, SW_RHNE);  // even, odd lanes
    v_bf16_st_tnsr(wa_at, weights, wa); wa_at[0] += 128;
    v_bf16_st_tnsr(wb_at, weights, wb); wb_at[0] += 128;
    za = v_bf16_mac_acc32_b(wa, one, za);
    zb = v_bf16_mac_acc32_b(wb, one, zb);
  }
  return (float128){za.v1 + za.v2, zb.v1 + zb.v2};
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

static inline void pa_weigh(tensor scores, tensor weights, tensor run, tensor step, tensor meta, int quad, const pa_launch l,
                            const pa_shuffles sh) {
  const int keys = get_dim_size(scores, 0), quads = get_dim_size(step, 1), at = quad * 4;
  const pa_span s = pa_find(meta, quad, quads, keys, l);
  const int part = s.n < keys;
  const int5 at_r = {0, 0, quad, 0, 0}, at_z = {0, 1, quad, 0, 0};
  const float64 high = pa_highest(scores, quad, keys, part, s, sh) * l.scale;
  float64 r = v_f32_max_b(high, PA_LEAST), old = r, z = 0.0f;
  if (!(l.flags & PA_FIRST)) {
    old = v_f32_ld_tnsr_b(at_r, run);
    z = v_f32_ld_tnsr_b(at_z, run);
    r = v_f32_max_b(r, old);
  }
  const float64 less = pa_power(old - r), bias = (127.0f - r) * PA_OCTAVE, octaves = l.scale * PA_OCTAVE;
  const float64 r0 = BLR4_BCAST_DG(bias, 0), r1 = BLR4_BCAST_DG(bias, 1), r2 = BLR4_BCAST_DG(bias, 2), r3 = BLR4_BCAST_DG(bias, 3);
  float128 a, b;
  if (part) {
    a = pa_weigh_two(scores, weights, at, keys, octaves, r0, r1, 1, s);
    b = pa_weigh_two(scores, weights, at + 2, keys, octaves, r2, r3, 1, s);
  } else {
    a = pa_weigh_two(scores, weights, at, keys, octaves, r0, r1, 0, s);
    b = pa_weigh_two(scores, weights, at + 2, keys, octaves, r2, r3, 0, s);
  }
  const float256 sum = {a.v1, a.v2, b.v1, b.v2};
  z = v_f32_mac_b(z, less, blr4_reduce4(sum, sh.m4, sh.m2, sh.m1, 0), 0);
  v_f32_st_tnsr(at_r, run, r);
  v_f32_st_tnsr(at_z, run, z);
  v_f32_st_tnsr((int5){0, quad, 0, 0, 0}, step, less);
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

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, int mode, int flags, int row0, int window,
          int first_block, int quads_row, int kv_heads, int covered, float scale) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const pa_launch l = {flags, row0, window, first_block, quads_row, kv_heads, covered, scale};
  const int quads = s_i32_min(end[0], get_dim_size((mode == 0) ? t5 : t0, 1) / 4);
  if (mode == 1) {
    const pa_shuffles sh = pa_shuffles_make();
    #pragma clang loop unroll(disable)
    for (int i = begin[0]; i < quads; ++i) pa_weigh(t0, t1, t2, t3, t4, i, l, sh);
    return;
  }
  #pragma clang loop unroll(disable)
  for (int i = begin[0]; i < quads; ++i) {
    if (mode == 0) pa_queries(t0, t5, i, l);
    else pa_join(t0, t1, t2, t3, t4, t5, i, l);
  }
}
