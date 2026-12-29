// SPDX-License-Identifier: Apache-2.0
// Mode 2 of banz_grouped_mme_tile_bf16.c, for GM_LINES: joins the items of a wave to their units' running sums, 16 query
// heads at a time. A core of the card waits 0.12 to 0.47 us for every number it reads by itself, so a line of 16 heads
// takes its statistics in one vector, and only units with items in the wave are visited.
//   index = {line of 16 heads of the unit, unit, counted from SRF 2}; the heads of one row on a key head fill whole lines
//   t0 values, t2 units, t4 meta, t5 sums, t8 out: as in mode 1, but t2 [3] holds the unit's own flags (1 its first wave,
//   2 its last), SRF 1 is not read
//   t1 stats FP32 [4 x heads an item, items], t6 running stats FP32 [4 x heads an item, units]: {log2 maximum, sum, any, any} a head
// The sums are mode 1's with one common maximum a wave in place of one an item.
#ifndef BANZ_GROUPED_MERGE_LINES_H
#define BANZ_GROUPED_MERGE_LINES_H

#define GM_LINE 16
#define GM_ITEMS 12      // of a wave: kGroupedMmeItems
#define GM_NONE (-1.0f)  // the factor of an item none of whose keys the row reads: its values may be anything

static __local__ float64 gm_tops[GM_ITEMS];
static __local__ float64 gm_factors[GM_ITEMS];

// Number K (0 maximum, 1 sum) of each head in all four of its lanes. A code fills its lane; a shuffle takes its group from one
// lane for the whole vector, so the two groups come from one shuffle each.
static inline float64 gm_spread(float64 x, unsigned int k) {
  const uint64 lane = read_lane_id_4b_b(), at = ((lane & 4u) | (0x80u + k)) * 0x01010101u;
  const float64 low = v_f32_shuffle_b(x, (uchar256)at, 0, x), high = v_f32_shuffle_b(x, (uchar256)(at | 0x20202020u), 0, x);
  return v_f32_sel_eq_u32_b(lane & 8u, 0u, low, high);
}

// Head J (its shuffle code) of dual group D in all lanes.
#define GM_HEAD(X, D, J) \
  v_f32_shuffle_b(v_f32_mov_dual_group_all_b((X), GM_ALL, D, D, D, D, MkWrA(3, 3, 3, 3), (X)), (J), 0, (X))

// What a head's sum is times: 0 without keys, else down to the common maximum.
static inline float64 gm_factor(float64 m, float64 top) {
#ifdef GM_FAULT_MERGE  // planted fault of the test: an item is not put on the common maximum
  (void)m; (void)top;
  return (float64)1.0f;
#else
  return tpc_exp_f32_safe((m - top) * GM_LN2);
#endif
}

// Four heads, those of dual group D of the line's vectors.
#define GM_FOUR(D)                                                                                       \
  do {                                                                                                   \
    _Pragma("clang loop unroll(disable)") for (int j = 0; j < 4; ++j, ++h) {                             \
      const uchar256 code = (uchar256)(unsigned char)(0x80 | ((j & 1) << 2) | ((j & 2) << 4));           \
      float64 lo = 0.0f, hi = 0.0f;                                                                      \
      if (!fresh) {                                                                                      \
        const float64 f = GM_HEAD(old, D, code);                                                         \
        lo = v_f32_ld_tnsr_b((int5){0, h, unit, 0, 0}, sums) * f;                                        \
        hi = v_f32_ld_tnsr_b((int5){64, h, unit, 0, 0}, sums) * f;                                       \
      }                                                                                                  \
      _Pragma("clang loop unroll(disable)") for (int i = 0; i < n; ++i) {                                \
        const float64 f = GM_HEAD(gm_factors[i], D, code);                                               \
        const bool64 reads = v_f32_cmp_neq_b(f, (float64)GM_NONE);                                       \
        lo = v_f32_mac_vb(v_f32_ld_tnsr_b((int5){0, h, first + i, 0, 0}, values), f, lo, 0, reads, 0);   \
        hi = v_f32_mac_vb(v_f32_ld_tnsr_b((int5){64, h, first + i, 0, 0}, values), f, hi, 0, reads, 0);  \
      }                                                                                                  \
      if (final) {                                                                                       \
        gm_store_line(out, kvh * heads + h - nth * heads, row, lo, hi, GM_HEAD(inverse, D, code), covered); \
      } else {                                                                                           \
        v_f32_st_tnsr((int5){0, h, unit, 0, 0}, sums, lo);                                               \
        v_f32_st_tnsr((int5){64, h, unit, 0, 0}, sums, hi);                                              \
      }                                                                                                  \
    }                                                                                                    \
  } while (0)

static inline void gm_store_line(tensor out, int h, int row, float64 lo, float64 hi, float64 inverse, int covered) {
  bfloat128 y = (bfloat128)(ushort128)(unsigned short)0x7FC0;
  if (covered) y = convert_float128_to_bfloat128((float128){lo * inverse, hi * inverse}, SW_LINEAR | SW_RHNE);
  v_bf16_st_tnsr((int5){0, h, row, 0, 0}, out, y);
}

typedef struct {
  float64 old, top, sum;  // the factor of the running sums, the new maximum and sum
} gm_joined;

// Joins the statistics of one line; the factors of the n items stay in gm_factors.
static inline gm_joined gm_line_factors(tensor stats, tensor run, int line, int unit, int first, int n, int fresh) {
  float64 was = GM_LOW, had = 0.0f, t = GM_LOW;
  if (!fresh) {
    const float64 x = v_f32_ld_tnsr_b((int5){64 * line, unit, 0, 0, 0}, run);
    was = gm_spread(x, 0u);
    had = gm_spread(x, 1u);
    t = v_f32_sel_grt_f32_b(had, 0.0f, was, t);
  }
  #pragma clang loop unroll(disable)
  for (int i = 0; i < n; ++i) {
    const float64 x = v_f32_ld_tnsr_b((int5){64 * line, first + i, 0, 0, 0}, stats), m = gm_spread(x, 0u), li = gm_spread(x, 1u);
    gm_tops[i] = m;
    gm_factors[i] = li;
    t = v_f32_max_b(t, v_f32_sel_eq_f32_b(li, 0.0f, t, m));
  }
  const float64 old = v_f32_sel_grt_f32_b(had, 0.0f, gm_factor(was, t), 0.0f);
  float64 all = had * old;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < n; ++i) {
    const float64 li = gm_factors[i], f = gm_factor(gm_tops[i], t);
    all = v_f32_sel_eq_f32_b(li, 0.0f, all, v_f32_mac_b(li, f, all, 0));
    gm_factors[i] = v_f32_sel_eq_f32_b(li, 0.0f, (float64)GM_NONE, f);
  }
  const gm_joined joined = {old, t, all};
  return joined;
}

static inline void gm_unit_lines(tensor values, tensor stats, tensor units, tensor meta, tensor sums, tensor run, tensor out,
                                 int begin, int end, int unit, const gm_launch l) {
  const int first = GM_INT(units, 0, unit), n = GM_INT(units, 1, unit), flags = GM_INT(units, 3, unit);
  const int fresh = flags & GM_FIRST, final = flags & GM_LAST;
  const int group = unit / l.kv_heads, kvh = unit - group * l.kv_heads, heads = (int)get_dim_size(values, 1) / l.share;
  #pragma clang loop unroll(disable)
  for (int line = begin; line < end; ++line) {
    const gm_joined s = gm_line_factors(stats, run, line, unit, first, n, fresh);
    const float64 old = s.old;
    float64 inverse = 0.0f;
    int h = GM_LINE * line, covered = 0;
    const int nth = h / heads, row = group * l.share + nth;
    if (final) {
      covered = gm_covered(units, meta, unit, row, group * l.share, l);
      inverse = tpc_rcp_nonneg_f32(s.sum);
    } else {
      v_f32_st_tnsr((int5){64 * line, unit, 0, 0, 0}, run, v_f32_sel_eq_u32_b(read_lane_id_4b_b() & 3u, 0u, s.top, s.sum));
    }
    GM_FOUR(0);
    GM_FOUR(1);
    GM_FOUR(2);
    GM_FOUR(3);
  }
}

#endif
