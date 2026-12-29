#ifndef BANZ_PAIR_WALK_WIDE_H
#define BANZ_PAIR_WALK_WIDE_H
// The pair walk's box scan with 128 words across the lanes (core drafts/full_walk.hpp wide_card_rows). One table load
// holds one rank index of 128 words; the word before's row comes as one scalar a rank index. The 64 partials of the
// host walk's dot are the leaves of an add tree (partials 16, 32, 8, 4, 2, 1 apart); the table's rows follow that tree,
// so 8 partials are open at a time and every sum is the host's bit for bit. Included by banz_pair_walk_part_f32.c
// under PW_WIDE, after pw_best.

// The word before's row, each rank index broadcast over the lanes, in the order of the table's rows (64 KB of the 80 KB
// vector memory). Broadcast vector loads: a scalar load from global memory blocks the core for about 0.2 us.
static __local__ float64 pw_wide_u[PW_RANK];
// The sums of the 8 leaf groups of one block, words 0 to 63 and 64 to 127.
static __local__ float64 pw_wide_lo[8], pw_wide_hi[8];

// The first rank index of leaf group `g` (core wide_card_k): 0, 4, 2, 6, 1, 5, 3, 7.
static inline int pw_wide_base(int g) { return (0x73516240 >> (4 * g)) & 7; }

#define PW_U(leaf, off) \
  pw_wide_u[row + (leaf)] = v_f32_ld_g(gen_addr((int5){2 + base + 64 * q + (off), win, c, 0, 0}, prev));
static inline void pw_wide_open(tensor prev, int win, int c) {
  for (int g = 0; g < 8; ++g) {
    const int base = pw_wide_base(g);
#pragma clang loop unroll(disable)
    for (int q = 0; q < 4; ++q) {
      const int row = 32 * g + 8 * q;
      PW_U(0, 0) PW_U(1, 16) PW_U(2, 32) PW_U(3, 48) PW_U(4, 8) PW_U(5, 24) PW_U(6, 40) PW_U(7, 56)
    }
  }
}

// Term `q` (0 to 3) of leaf `leaf` of the group whose table rows start at `row0`.
#if defined(PW_NEG_CONTROL) && PW_NEG_CONTROL == 1  // planted fault 1: the 4 terms of a partial in reverse order
#define PW_TERM(q) (3 - (q))
#else
#define PW_TERM(q) (q)
#endif
#define PW_LEAF(q, leaf)                                                                            \
  {                                                                                                 \
    const int r = row0 + 8 * PW_TERM(q) + (leaf);                                                   \
    const float128 t = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, r, blk, 0, 0}, succ)); \
    const float64 x = pw_wide_u[r];                                                                 \
    lo##leaf = v_f32_mac_b(x, t.v1, lo##leaf, 0);                                                   \
    hi##leaf = v_f32_mac_b(x, t.v2, hi##leaf, 0);                                                   \
  }
#define PW_TERMS(q)                                                                             \
  PW_LEAF(q, 0) PW_LEAF(q, 1) PW_LEAF(q, 2) PW_LEAF(q, 3) PW_LEAF(q, 4) PW_LEAF(q, 5) PW_LEAF(q, 6) \
  PW_LEAF(q, 7)

// The sum of the 8 partials of leaf group `g` for the 128 words of block `blk`, to pw_wide_lo and pw_wide_hi.
static inline void pw_wide_group(tensor succ, int blk, int g) {
  const int row0 = 32 * g;
  float64 lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f, lo4 = 0.0f, lo5 = 0.0f, lo6 = 0.0f, lo7 = 0.0f;
  float64 hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f, hi4 = 0.0f, hi5 = 0.0f, hi6 = 0.0f, hi7 = 0.0f;
  PW_TERMS(0) PW_TERMS(1) PW_TERMS(2) PW_TERMS(3)
  pw_wide_lo[g] = ((lo0 + lo1) + (lo2 + lo3)) + ((lo4 + lo5) + (lo6 + lo7));
  pw_wide_hi[g] = ((hi0 + hi1) + (hi2 + hi3)) + ((hi4 + hi5) + (hi6 + hi7));
}

static inline float64 pw_wide_sum(__local__ float64* p) {
  return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// The 128 dots of block `blk`.
static inline float128 pw_wide_dots(tensor succ, int blk) {
#pragma clang loop unroll(disable)
  for (int g = 0; g < 8; ++g) pw_wide_group(succ, blk, g);
  float128 r;
  r.v1 = pw_wide_sum(pw_wide_lo);
  r.v2 = pw_wide_sum(pw_wide_hi);
  return r;
}

// Best after 64 more words from word b (lane l is word b + l), their pair terms in `pair`.
static inline pw_best pw_wide_take(pw_best a, tensor logits, float64 pair, float64 lane, int row, int b, int last,
                                   float id0) {
  const float64 minus_inf = (float64)(uint64)0xFF800000u;
  const float64 local = lane + (float)b;
  const float64 raw = v_f32_ld_tnsr_b((int5){b, row, 0, 0, 0}, logits) + pair;
  const float64 fin = v_f32_sel_eq_f32_b(raw - raw, 0.0f, raw, minus_inf);  // NaN and infinities are not words
  const float64 x = v_f32_sel_less_f32_b(local, (float)last, fin, minus_inf);
  a.id = v_f32_sel_grt_f32_b(x, a.best, local + id0, a.id);
  a.best = v_f32_sel_grt_f32_b(x, a.best, x, a.best);
  return a;
}

// Best (score, id) of words first .. last - 1 of row `row`, per lane; first is a multiple of 128.
static inline pw_best pw_scan(tensor logits, tensor succ, tensor succ_scale, int use_u, int row, int first, int last,
                              float id0) {
  const float64 lane = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE);
  pw_best a;
  a.best = (float64)(uint64)0xFF800000u;
  a.id = PW_NONE;
  for (int b = first; b < last; b += 128) {
    float128 p;
    p.v1 = p.v2 = (float64)0.0f;
    if (use_u) {
      p = pw_wide_dots(succ, b >> 7);
      p.v1 = p.v1 * v_f32_ld_tnsr_b((int5){b, 0, 0, 0, 0}, succ_scale);
      p.v2 = p.v2 * v_f32_ld_tnsr_b((int5){b + 64, 0, 0, 0, 0}, succ_scale);
    }
    a = pw_wide_take(a, logits, p.v1, lane, row, b, last, id0);
    a = pw_wide_take(a, logits, p.v2, lane, row, b + 64, last, id0);
  }
  return a;
}

#endif
