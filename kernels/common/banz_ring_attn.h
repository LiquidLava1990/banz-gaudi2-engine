// SPDX-License-Identifier: Apache-2.0
// Attention of one query row over blocks of 128 keys of 128 channels, four query heads at a time, for any model with
// grouped heads of 128 and separate K and V. The including kernel owns the tensors and the index space.
//
// Keys are turned in tiles of 32 rows inside each dual group, so a dot product is a plain MAC against a splat query
// with no horizontal sum per key. Softmax runs in one pass: when a block raises the running maximum, the sums so far
// are scaled down. Weights are rounded to BF16 and the normaliser sums the rounded weights.
//
// A kernel whose rows are not BF16 defines, before the include, RA_LOAD (one row as BF16) and RA_ROW_SCALES with
// RA_SCALE_EVEN, RA_SCALE_ODD (score factors of the block's even and odd positions), RA_WEIGH (value scales into the
// weights) and RA_WEIGHT_SUM (their sum without the value scales).
//
// A kernel whose rows are packed several to a line defines RA_EXPAND(T, KVH, PB, FIRST) instead: it puts rows FIRST to
// FIRST + 31 of a block into g_tile as BF16, and the loads below take them from there.
#ifndef BANZ_RING_ATTN_H
#define BANZ_RING_ATTN_H

#include "tpc_math_safe.h"

#ifdef RA_EXPAND
#define RA_ROW(AT, T, I) g_tile[I]
#else
#ifndef RA_LOAD
#define RA_LOAD(AT, T) v_bf16_ld_tnsr_b((AT), (T))
#endif
#define RA_EXPAND(T, KVH, PB, FIRST)
#define RA_ROW(AT, T, I) RA_LOAD(AT, T)
#endif
#ifndef RA_ROW_SCALES
#define RA_SCALE_EVEN scale
#define RA_SCALE_ODD scale
#endif

#define RA_Q 4
#define RA_TILE 32
#define RA_GRP_N 16
#define RA_BLK 128
#define RA_ALL 0xFFFFFFFFu
#define RA_LOW (-1.0e30f)

static __local__ uchar256 g_hi[4];              // turn stages: lanes with the stage bit take the partner row's lower lane
static __local__ uchar256 g_lo[4];              // and the other way round
static __local__ uchar256 g_splat[RA_GRP_N];    // lane j of a 16-lane group to every lane of it
static __local__ bfloat128 g_tile[RA_TILE];     // keys of one tile after the first two turn stages
static __local__ bfloat128 g_qs[RA_Q * RA_TILE];// splat queries in the same channel order
// Dot products of one block, a query's four tiles; its first entry then holds the block's shifted scores.
static __local__ float128 g_part[RA_Q * 4];
static __local__ bfloat128 g_p[RA_Q];           // weights of one block, natural position order
static __local__ float64 g_out[2 * RA_Q];       // weighted value sums, even and odd channels
static __local__ float64 g_z[RA_Q];             // weight sums per lane
static __local__ float64 g_max;                 // running maxima, one query per dual group

#define RA_DGS (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define RA_TO_G0 (SW_GROUP0_EN | RA_DGS)
#define RA_TO_G1 (SW_GROUP1_EN | RA_DGS)

static inline bfloat128 ra_shuffle(bfloat128 x, uchar256 code, bfloat128 income) {
  return (bfloat128)v_u8_shuffle_b((uchar256)x, code, 0, (uchar256)income);
}

// Shuffles move bytes inside a 32-byte group only: code = 0x80 (valid) | own group bit 5 | source byte. A group reads one
// source group, so lanes that keep their value carry the group bit too.
static inline void ra_patterns(void) {
  const uchar256 b = read_lane_id_1b_b();
  const uchar256 keep = b & (unsigned char)32;
  const uchar256 own = (b & (unsigned char)63) | (unsigned char)0x80;
  for (int i = 0; i < 4; ++i) {
    const unsigned char s = (unsigned char)(16 >> i);
    const uchar256 up = b & s;
    g_hi[i] = v_u8_sel_eq_u8_b(up, (unsigned char)0, keep, own - s);
    g_lo[i] = v_u8_sel_eq_u8_b(up, (unsigned char)0, own + s, keep);
  }
  uchar256 code = (b & (unsigned char)33) | (unsigned char)0x80;
  #pragma clang loop unroll(disable)
  for (int j = 0; j < RA_GRP_N; ++j) {
    g_splat[j] = code;
    code = code + (unsigned char)2;
  }
}

// Rows A and B of a turn stage: A keeps its lower lanes and takes B's lower lanes, B the upper ones.
#define RA_FLY(A, B, HI, LO)                                                                   \
  do {                                                                                         \
    const bfloat128 _a = (A);                                                                  \
    (A) = ra_shuffle((B), (HI), _a);                                                           \
    (B) = ra_shuffle(_a, (LO), (B));                                                           \
  } while (0)

// Loads 32 keys and runs the 16 and 8 lane stages of the 32 x 32 turn, four rows at a time.
static inline void ra_load_tile(tensor k, int5 at) {
  (void)k;  // unread where RA_EXPAND has filled the tile
  const int5 one = {0, 1, 0, 0, 0}, eight = {0, 8, 0, 0, 0};
  const uchar256 hi = g_hi[0], lo = g_lo[0];
  int5 a0 = at, a1 = at + eight;
  int5 a2 = a1 + eight;
  int5 a3 = a2 + eight;
  #pragma clang loop unroll_count(2)
  for (int r = 0; r < 8; ++r) {
    const bfloat128 k0 = RA_ROW(a0, k, r), k1 = RA_ROW(a1, k, r + 8);
    const bfloat128 k2 = RA_ROW(a2, k, r + 16), k3 = RA_ROW(a3, k, r + 24);
    a0 = a0 + one;
    a1 = a1 + one;
    a2 = a2 + one;
    a3 = a3 + one;
    bfloat128 x0 = v_bf16_mov_group_b(k2, RA_ALL, RA_TO_G1, k0);
    bfloat128 x1 = v_bf16_mov_group_b(k3, RA_ALL, RA_TO_G1, k1);
    bfloat128 x2 = v_bf16_mov_group_b(k0, RA_ALL, RA_TO_G0, k2);
    bfloat128 x3 = v_bf16_mov_group_b(k1, RA_ALL, RA_TO_G0, k3);
    RA_FLY(x0, x1, hi, lo);
    RA_FLY(x2, x3, hi, lo);
    g_tile[r] = x0;
    g_tile[r + 8] = x1;
    g_tile[r + 16] = x2;
    g_tile[r + 24] = x3;
  }
}

#define RA_DOT(R, X)                                                                           \
  do {                                                                                         \
    a0 = v_bf16_mac_acc32_b((X), qs[(R)], a0);                                                 \
    a1 = v_bf16_mac_acc32_b((X), qs[RA_TILE + (R)], a1);                                       \
    a2 = v_bf16_mac_acc32_b((X), qs[2 * RA_TILE + (R)], a2);                                   \
    a3 = v_bf16_mac_acc32_b((X), qs[3 * RA_TILE + (R)], a3);                                   \
  } while (0)

// Last three turn stages, eight rows in registers, then their dot products with the four splat queries.
static inline void ra_tile_dots(int c) {
  const uchar256 h4 = g_hi[1], l4 = g_lo[1], h2 = g_hi[2], l2 = g_lo[2], h1 = g_hi[3], l1 = g_lo[3];
  float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
  #pragma clang loop unroll(disable)
  for (int r = 0; r < RA_TILE; r += 8) {
    const __local__ bfloat128 *t = g_tile + r;
    const __local__ bfloat128 *qs = g_qs + r;
    bfloat128 x0 = t[0], x1 = t[1], x2 = t[2], x3 = t[3], x4 = t[4], x5 = t[5], x6 = t[6], x7 = t[7];
    RA_FLY(x0, x4, h4, l4);
    RA_FLY(x1, x5, h4, l4);
    RA_FLY(x2, x6, h4, l4);
    RA_FLY(x3, x7, h4, l4);
    RA_FLY(x0, x2, h2, l2);
    RA_FLY(x1, x3, h2, l2);
    RA_FLY(x4, x6, h2, l2);
    RA_FLY(x5, x7, h2, l2);
    RA_FLY(x0, x1, h1, l1);
    RA_FLY(x2, x3, h1, l1);
    RA_FLY(x4, x5, h1, l1);
    RA_FLY(x6, x7, h1, l1);
    RA_DOT(0, x0);
    RA_DOT(1, x1);
    RA_DOT(2, x2);
    RA_DOT(3, x3);
    RA_DOT(4, x4);
    RA_DOT(5, x5);
    RA_DOT(6, x6);
    RA_DOT(7, x7);
  }
  g_part[c] = a0;
  g_part[4 + c] = a1;
  g_part[8 + c] = a2;
  g_part[12 + c] = a3;
}

static inline void ra_dots(tensor k, int kvh, int pb) {
  #pragma clang loop unroll(disable)
  for (int c = 0; c < 4; ++c) {
    const int5 at = {0, c * RA_TILE, kvh, pb, 0};
    RA_EXPAND(k, kvh, pb, c * RA_TILE);
    ra_load_tile(k, at);
    ra_tile_dots(c);
  }
}

// Shuffle code that keeps every 32-bit lane in place; xor with 4, 2 or 1 swaps lanes inside the group.
static inline uchar256 ra_word_code(void) {
  const uint64 l = read_lane_id_4b_b();
  return (uchar256)(((l & 7u) | ((l & 8u) << 2u) | 0x80u) * 0x01010101u);
}

static inline float64 ra_add(float64 a, float64 b) { return a + b; }
static inline float64 ra_max(float64 a, float64 b) { return v_f32_max_b(a, b); }

// Folds the four dual groups of T0..T3 with FN; dual group i of the result belongs to Ti.
#define RA_JOIN(OUT, T0, T1, T2, T3, FN)                                                       \
  do {                                                                                         \
    const float64 _t0 = (T0), _t1 = (T1), _t2 = (T2), _t3 = (T3);                              \
    const float64 _x = FN(v_f32_mov_dual_group_all_b(_t1, RA_ALL, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), _t0), \
                          v_f32_mov_dual_group_all_b(_t0, RA_ALL, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), _t1)); \
    const float64 _y = FN(v_f32_mov_dual_group_all_b(_t3, RA_ALL, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), _t2), \
                          v_f32_mov_dual_group_all_b(_t2, RA_ALL, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), _t3)); \
    (OUT) = FN(v_f32_mov_dual_group_all_b(_y, RA_ALL, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), _x),      \
               v_f32_mov_dual_group_all_b(_x, RA_ALL, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), _y));     \
  } while (0)

// Folds the 16 lanes of every dual group of X with FN; each lane ends with its dual group's result.
#define RA_FOLD16(X, FN)                                                                       \
  do {                                                                                         \
    const uchar256 _l = ra_word_code();                                                        \
    (X) = FN((X), v_f32_mov_group_b((X), RA_ALL, SW_GROUP0_EN | SW_GROUP1_EN | RA_DGS, 0));    \
    (X) = FN((X), v_f32_shuffle_b((X), _l ^ (unsigned char)4, 0, 0));                          \
    (X) = FN((X), v_f32_shuffle_b((X), _l ^ (unsigned char)2, 0, 0));                          \
    (X) = FN((X), v_f32_shuffle_b((X), _l ^ (unsigned char)1, 0, 0));                          \
  } while (0)

#define RA_OF_QUERY(X, Q) v_f32_mov_dual_group_all_b((X), RA_ALL, (Q), (Q), (Q), (Q), MkWrA(3, 3, 3, 3), 0)

// Masked scores of query Q: even positions in E, odd ones in O.
#define RA_SCORE(Q, E, O)                                                                      \
  float64 E, O;                                                                                \
  do {                                                                                         \
    const float128 _p0 = g_part[4 * (Q)], _p1 = g_part[4 * (Q) + 1];                           \
    const float128 _p2 = g_part[4 * (Q) + 2], _p3 = g_part[4 * (Q) + 3];                       \
    RA_JOIN(E, _p0.v1, _p1.v1, _p2.v1, _p3.v1, ra_add);                                        \
    RA_JOIN(O, _p0.v2, _p1.v2, _p2.v2, _p3.v2, ra_add);                                        \
    E = v_f32_sel_leq_u32_b(even, span, E * RA_SCALE_EVEN, RA_LOW);                            \
    O = v_f32_sel_leq_u32_b(odd, span, O * RA_SCALE_ODD, RA_LOW);                              \
  } while (0)

// Shifts the scores of query Q by its new maximum and scales its earlier sums down to it.
#define RA_SHIFT(Q, E, O)                                                                      \
  do {                                                                                         \
    const float64 _m = RA_OF_QUERY(m, Q), _f = RA_OF_QUERY(f, Q);                              \
    g_part[4 * (Q)] = (float128){(E) - _m, (O) - _m};                                          \
    g_z[Q] = g_z[Q] * _f;                                                                      \
    g_out[2 * (Q)] = g_out[2 * (Q)] * _f;                                                      \
    g_out[2 * (Q) + 1] = g_out[2 * (Q) + 1] * _f;                                              \
  } while (0)

// Scores of the block, masked to positions [lo, lo + span], and the new running maxima; older sums are scaled down.
static inline void ra_scores(float scale, int lo, unsigned int span) {
  (void)scale;  // unused with row scales
  const uint64 even = (read_lane_id_4b_b() << 1u) - (unsigned int)lo;
  const uint64 odd = even + 1u;
  RA_SCORE(0, e0, o0);
  RA_SCORE(1, e1, o1);
  RA_SCORE(2, e2, o2);
  RA_SCORE(3, e3, o3);
  float64 m;
  RA_JOIN(m, v_f32_max_b(e0, o0), v_f32_max_b(e1, o1), v_f32_max_b(e2, o2), v_f32_max_b(e3, o3), ra_max);
  RA_FOLD16(m, ra_max);
  m = v_f32_max_b(m, g_max);
  const float64 f = tpc_exp_f32_safe(g_max - m);
  g_max = m;
  RA_SHIFT(0, e0, o0);
  RA_SHIFT(1, e1, o1);
  RA_SHIFT(2, e2, o2);
  RA_SHIFT(3, e3, o3);
}

#ifndef RA_ROW_SCALES
#define RA_WEIGH(W0, W1, W2, W3)
#define RA_WEIGHT_SUM(R) ((R).v1 + (R).v2)
#endif

static inline void ra_weights(void) {
  #pragma clang loop unroll(disable)
  for (int q = 0; q < RA_Q; q += 2) {
    float64 w0, w1, w2, w3;
    const float128 s0 = g_part[4 * q], s1 = g_part[4 * q + 4];
    TPC_EXP_NEG_F32_QUAD(s0.v1, s0.v2, s1.v1, s1.v2, w0, w1, w2, w3);
    RA_WEIGH(w0, w1, w2, w3);
    const bfloat128 p0 = convert_float128_to_bfloat128((float128){w0, w1}, SW_RHNE);
    const bfloat128 p1 = convert_float128_to_bfloat128((float128){w2, w3}, SW_RHNE);
    const float128 r0 = v_convert_bf16_to_f32_all_b(p0), r1 = v_convert_bf16_to_f32_all_b(p1);
    g_p[q] = p0;
    g_p[q + 1] = p1;
    g_z[q] = g_z[q] + RA_WEIGHT_SUM(r0);
    g_z[q + 1] = g_z[q + 1] + RA_WEIGHT_SUM(r1);
  }
}

// Weights of tile C, half G (0: group 0, 1: group 1), copied to every 16-lane group.
#define RA_HALF_P(Q, C, G)                                                                     \
  ra_both_groups(v_bf16_mov_dual_group_all_b(g_p[Q], RA_ALL, (C), (C), (C), (C), MkWrA(3, 3, 3, 3), 0), (G))

static inline bfloat128 ra_both_groups(bfloat128 x, const int upper) {
  return upper ? v_bf16_mov_group_b(x, RA_ALL, RA_TO_G0, x) : v_bf16_mov_group_b(x, RA_ALL, RA_TO_G1, x);
}

#define RA_VALUES_HALF(C, G)                                                                   \
  do {                                                                                         \
    const bfloat128 _p0 = RA_HALF_P(0, C, G), _p1 = RA_HALF_P(1, C, G);                        \
    const bfloat128 _p2 = RA_HALF_P(2, C, G), _p3 = RA_HALF_P(3, C, G);                        \
    _Pragma("clang loop unroll_count(2)")                                                      \
    for (int j = 0; j < RA_GRP_N; ++j) {                                                       \
      const bfloat128 _v = RA_ROW(at, v, (G) * RA_GRP_N + j);                                  \
      const uchar256 _s = g_splat[j];                                                          \
      at = at + step;                                                                          \
      o0 = v_bf16_mac_acc32_b(_v, ra_shuffle(_p0, _s, 0), o0);                                 \
      o1 = v_bf16_mac_acc32_b(_v, ra_shuffle(_p1, _s, 0), o1);                                 \
      o2 = v_bf16_mac_acc32_b(_v, ra_shuffle(_p2, _s, 0), o2);                                 \
      o3 = v_bf16_mac_acc32_b(_v, ra_shuffle(_p3, _s, 0), o3);                                 \
    }                                                                                          \
  } while (0)

static inline void ra_values(tensor v, int kvh, int pb) {
  const int5 step = {0, 1, 0, 0, 0};
  int5 at = {0, 0, kvh, pb, 0};
  float128 o0 = {g_out[0], g_out[1]}, o1 = {g_out[2], g_out[3]};
  float128 o2 = {g_out[4], g_out[5]}, o3 = {g_out[6], g_out[7]};
  RA_EXPAND(v, kvh, pb, 0 * RA_TILE);
  RA_VALUES_HALF(0, 0);
  RA_VALUES_HALF(0, 1);
  RA_EXPAND(v, kvh, pb, 1 * RA_TILE);
  RA_VALUES_HALF(1, 0);
  RA_VALUES_HALF(1, 1);
  RA_EXPAND(v, kvh, pb, 2 * RA_TILE);
  RA_VALUES_HALF(2, 0);
  RA_VALUES_HALF(2, 1);
  RA_EXPAND(v, kvh, pb, 3 * RA_TILE);
  RA_VALUES_HALF(3, 0);
  RA_VALUES_HALF(3, 1);
  g_out[0] = o0.v1; g_out[1] = o0.v2; g_out[2] = o1.v1; g_out[3] = o1.v2;
  g_out[4] = o2.v1; g_out[5] = o2.v2; g_out[6] = o3.v1; g_out[7] = o3.v2;
}

static inline void ra_begin(tensor q, int h, int row) {
  g_max = RA_LOW;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < RA_Q; ++i) {
    const bfloat128 x = v_bf16_ld_tnsr_b((int5){0, h + i, row, 0, 0}, q);
    const bfloat128 x0 = ra_both_groups(x, 0), x1 = ra_both_groups(x, 1);
    #pragma clang loop unroll_count(4)
    for (int d = 0; d < RA_GRP_N; ++d) {
      g_qs[i * RA_TILE + d] = ra_shuffle(x0, g_splat[d], 0);
      g_qs[i * RA_TILE + RA_GRP_N + d] = ra_shuffle(x1, g_splat[d], 0);
    }
    g_out[2 * i] = 0.0f;
    g_out[2 * i + 1] = 0.0f;
    g_z[i] = 0.0f;
  }
}

static inline void ra_finish(tensor out, int h, int row) {
  float64 z;
  RA_JOIN(z, g_z[0], g_z[1], g_z[2], g_z[3], ra_add);
  RA_FOLD16(z, ra_add);
  const float64 r = tpc_rcp_nonneg_f32(z);
  const float64 rq[RA_Q] = {RA_OF_QUERY(r, 0), RA_OF_QUERY(r, 1), RA_OF_QUERY(r, 2), RA_OF_QUERY(r, 3)};
  #pragma clang loop unroll(full)
  for (int i = 0; i < RA_Q; ++i) {
    const float128 y = {g_out[2 * i] * rq[i], g_out[2 * i + 1] * rq[i]};
    v_bf16_st_tnsr((int5){0, h + i, row, 0, 0}, out, convert_float128_to_bfloat128(y, SW_RHNE));
  }
}

#endif  // BANZ_RING_ATTN_H
