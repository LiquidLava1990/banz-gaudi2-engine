// Key scoring of one 128 slot tile of one row, dots as an FP32 lane tree over the 128 key dims (any model with a key
// index; the contract is in the kernels that include this). Shared by the decode score kernel and by
// banz_key_score_exact_bf16.c, which falls back to it. The including file defines IDX_KEY_DIM and IDX_KEY_ROWS first
// (and IDX_FP4 with its page reader for 4 bit key pages).
#ifndef BANZ_KEY_SCORE_TILE_H
#define BANZ_KEY_SCORE_TILE_H

#include "banz_lanes.h"

static __local__ float64 g_q1[32];
static __local__ float64 g_q2[32];
static __local__ float64 g_w[32];
static __local__ float64 g_oct[16 * 8];
static __local__ int g_blk[16];
static __local__ int g_row[16];
static __local__ int g_nv;

static inline float64 idx_f32_bits(unsigned int b) {
  const uint64 v = b;
  return (float64)v;
}

#define IDX_SWAP5(x) v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)
#define IDX_SWAP4(x) v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)
#define IDX_SWAP3(x) v_f32_mov_group_b(x, 0xFFFFFFFFu, LANE_SWAP_GRP, 0)
#define IDX_SWAP2(x) v_f32_shuffle_b(x, lane_xor_mask(4u), 0, 0)
#define IDX_SWAP1(x) v_f32_shuffle_b(x, lane_xor_mask(2u), 0, 0)
#define IDX_SWAP0(x) v_f32_shuffle_b(x, lane_xor_mask(1u), 0, 0)

// Lanes whose lane bit `bit` is clear end with a's sums over lane pairs (l, l ^ bit), the other lanes with b's.
#define IDX_COMB(name, bit, SWAP)                                                    \
  static inline float64 name(float64 a, float64 b) {                                 \
    const uint64 m = read_lane_id_4b_b() & (bit);                                    \
    return v_f32_sel_eq_u32_b(m, 0u, a, b) + SWAP(v_f32_sel_eq_u32_b(m, 0u, b, a));  \
  }
IDX_COMB(idx_comb5, 32u, IDX_SWAP5)
IDX_COMB(idx_comb4, 16u, IDX_SWAP4)
IDX_COMB(idx_comb3, 8u, IDX_SWAP3)
IDX_COMB(idx_comb2, 4u, IDX_SWAP2)
IDX_COMB(idx_comb1, 2u, IDX_SWAP1)
IDX_COMB(idx_comb0, 1u, IDX_SWAP0)

// Eight leaves of one oct (pairs a, a + 4, then a, a + 2, then a, a + 1): lane bits 5..3 of the result name the leaf.
static inline float64 idx_fold_hi(float64 p0, float64 p1, float64 p2, float64 p3, float64 p4, float64 p5,
                                  float64 p6, float64 p7) {
  const float64 a0 = idx_comb5(p0, p4), a1 = idx_comb5(p1, p5), a2 = idx_comb5(p2, p6), a3 = idx_comb5(p3, p7);
  return idx_comb3(idx_comb4(a0, a2), idx_comb4(a1, a3));
}

// Eight oct results (same pairing on lane bits 2..0): every lane ends with one full dot, lane 8 * leaf + oct.
static inline float64 idx_fold_lo(float64 p0, float64 p1, float64 p2, float64 p3, float64 p4, float64 p5,
                                  float64 p6, float64 p7) {
  const float64 a0 = idx_comb2(p0, p4), a1 = idx_comb2(p1, p5), a2 = idx_comb2(p2, p6), a3 = idx_comb2(p3, p7);
  return idx_comb0(idx_comb1(a0, a2), idx_comb1(a1, a3));
}

static inline float128 idx_bf16_round(float128 x) {
  return v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(x, SW_RHNE), 0);
}

static inline float64 idx_dot_part(float64 q1, float64 q2, float128 k) {
  return v_f32_mac_b(q2, k.v2, q1 * k.v1, 0);
}

// The key of leaf a of oct (hb, off): slot 16 a + 2 o + T lies in 8 slot group 2 a + hb at offset off.
#ifdef IDX_FP4
// Over FP4 pages idx_stage_leaves unpacks the oct's eight keys into VLM at one site and the leaves read them there.
static void idx_stage_leaves(int hb, int off, tensor keys) {
  const int rows = kvq_key_rows(keys);
#pragma clang loop unroll(disable)
  for (int a = 0; a < 8; ++a) {
    const int g = 2 * a + hb;
    const int safe_off = 8 * g + off < g_nv ? off : 0;
    const float128 k = v_convert_bf16_to_f32_all_b(kvq_ld_key(keys, g_row[g] + safe_off, g_blk[g], rows, g_ktab[0]), 0);
    g_lk[2 * a] = k.v1;
    g_lk[2 * a + 1] = k.v2;
  }
}
static inline float128 idx_leaf(int a, int hb, int off, tensor keys) {
  (void)hb;
  (void)off;
  (void)keys;
  return (float128){g_lk[2 * a], g_lk[2 * a + 1]};
}
#else
static inline float128 idx_leaf(int a, int hb, int off, tensor keys) {
  const int g = 2 * a + hb;
  const int safe_off = 8 * g + off < g_nv ? off : 0;
  const int5 c = {0, g_row[g] + safe_off, 0, g_blk[g], 0};
#ifdef __TPC__
  return v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, keys, 0, SW_L0CS), 0);
#else
  return v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, keys), 0);
#endif
}
#endif

// First compressed row of group g of tile t (-1: no candidate block).
static inline int idx_group_row(int t, int g, int row, int use_cand, tensor cand) {
  if (!use_cand) return 128 * t + 8 * g;
  const int5 c = {16 * t + g, row, 0, 0, 0};
  const int cb = s_i32_ld_g(gen_addr(c, cand));
  return cb < 0 ? -1 : 8 * cb;
}

// Pool block and first row of each 8 slot group of tile t (SLM); returns the tile's valid slot count (a prefix).
static int idx_tile_groups(int t, int row, int C, int use_cand, tensor bt, tensor cand, int bsz) {
  int nv = 0, last = -1, blk = 0;
  const int mb = (int)get_dim_size(bt, 0);
  for (int g = 0; g < 16; ++g) {
    const int ci = idx_group_row(t, g, row, use_cand, cand);
    const int ok = ci >= 0 && ci < C && ci / bsz < mb;
    const int lb = ok ? ci / bsz : last;
    if (lb != last) {
      const int5 c = {lb, row, 0, 0, 0};
      blk = s_i32_ld_g(gen_addr(c, bt));
    }
    last = lb;
    g_blk[g] = blk;
    g_row[g] = ok ? ci % bsz : 0;
    nv += ok ? (C - ci < 8 ? C - ci : 8) : 0;
  }
  return nv;
}

// Oct u (tree T = u / 8, oct o = u % 8) of heads h0 .. h0 + hn - 1 into g_oct[8 u + i].
static void idx_oct_phase(int h0, int hn, tensor keys) {
#pragma clang loop unroll(disable)
  for (int T = 0; T < 2; ++T) {
#pragma clang loop unroll(disable)
    for (int o = 0; o < 8; ++o) {
      const int u = 8 * T + o;
      const int so = 2 * o + T, hb = so >> 3, off = so & 7;
#ifdef IDX_FP4
      idx_stage_leaves(hb, off, keys);
#endif
      const float128 k0 = idx_leaf(0, hb, off, keys), k1 = idx_leaf(1, hb, off, keys);
      const float128 k2 = idx_leaf(2, hb, off, keys), k3 = idx_leaf(3, hb, off, keys);
      const float128 k4 = idx_leaf(4, hb, off, keys), k5 = idx_leaf(5, hb, off, keys);
      const float128 k6 = idx_leaf(6, hb, off, keys), k7 = idx_leaf(7, hb, off, keys);
      #pragma clang loop unroll(disable)
      for (int i = 0; i < hn; ++i) {
        const float64 q1 = g_q1[h0 + i], q2 = g_q2[h0 + i];
        g_oct[8 * u + i] = idx_fold_hi(idx_dot_part(q1, q2, k0), idx_dot_part(q1, q2, k1), idx_dot_part(q1, q2, k2),
                                       idx_dot_part(q1, q2, k3), idx_dot_part(q1, q2, k4), idx_dot_part(q1, q2, k5),
                                       idx_dot_part(q1, q2, k6), idx_dot_part(q1, q2, k7));
      }
    }
  }
}

// One tree's dots of head slot i: lane l holds slot 2 l + T.
static inline float64 idx_tree(int T, int i) {
  const int b = 64 * T + i;
  return idx_fold_lo(g_oct[b], g_oct[b + 8], g_oct[b + 16], g_oct[b + 24], g_oct[b + 32], g_oct[b + 40],
                     g_oct[b + 48], g_oct[b + 56]);
}

// Adds heads h0 .. h0 + hn - 1 in order: bf16 dot, relu, times the bf16 weight, bf16, FP32 sum.
static float128 idx_cross_phase(float128 acc, int h0, int hn) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < hn; ++i) {
    float128 d;
    d.v1 = idx_tree(0, i);
    d.v2 = idx_tree(1, i);
    d = idx_bf16_round(d);
    d.v1 = v_f32_max_b(d.v1, 0.0f) * g_w[h0 + i];
    d.v2 = v_f32_max_b(d.v2, 0.0f) * g_w[h0 + i];
    d = idx_bf16_round(d);
    acc.v1 = acc.v1 + d.v1;
    acc.v2 = acc.v2 + d.v2;
  }
  return acc;
}

// Row r's query heads (VLM) at slot base_h..base_h+H-1 and bf16(w[h] * w_scale) broadcast to every lane.
static void idx_stage_row_at(int row, int base_h, int H, float w_scale, tensor q, tensor w) {
  for (int h = 0; h < H; ++h) {
    const int5 c = {0, h, row, 0, 0};
    const float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, q), 0);
    g_q1[base_h + h] = x.v1;
    g_q2[base_h + h] = x.v2;
  }
  const int5 cw = {0, row, 0, 0, 0};
  const float128 wv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cw, w), 0);
  const uint64 lid = read_lane_id_4b_b();
  for (int h = 0; h < H; ++h) {
    float128 s;
    s.v1 = lane_all_add(v_f32_sel_eq_u32_b(lid, (unsigned int)(h >> 1), (h & 1) ? wv.v2 : wv.v1, 0.0f)) * w_scale;
    s.v2 = s.v1;
    g_w[base_h + h] = idx_bf16_round(s).v1;
  }
}

static void idx_stage_row(int row, int H, float w_scale, tensor q, tensor w) {
  idx_stage_row_at(row, 0, H, w_scale, q, w);
}

static void idx_score_tile_at(int t, int row, int base_h, int C, int H, int use_cand, tensor bt, tensor cand,
                              tensor keys, tensor scores) {
  const int nv = idx_tile_groups(t, row, C, use_cand, bt, cand, IDX_KEY_ROWS(keys));
  g_nv = nv;
  float128 acc;
  acc.v1 = 0.0f;
  acc.v2 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int h0 = 0; nv > 0 && h0 < H; h0 += 8) {
    const int hn = H - h0 < 8 ? H - h0 : 8;
    idx_oct_phase(base_h + h0, hn, keys);
    acc = idx_cross_phase(acc, base_h + h0, hn);
  }
  const int64 s = (int64)(read_lane_id_4b_b() << 1u);
  acc.v1 = v_f32_sel_less_i32_b(s, nv, acc.v1, idx_f32_bits(0xFF800000u));
  acc.v2 = v_f32_sel_less_i32_b(s + 1, nv, acc.v2, idx_f32_bits(0xFF800000u));
  const int5 c = {128 * t, row, 0, 0, 0};
  v_bf16_st_tnsr(c, scores, convert_float128_to_bfloat128(acc, SW_RHNE));
}

static void idx_score_tile(int t, int row, int C, int H, int use_cand, tensor bt, tensor cand, tensor keys,
                           tensor scores) {
  idx_score_tile_at(t, row, 0, C, H, use_cand, bt, cand, keys, scores);
}

static int idx_launch_ok(tensor q, tensor w, tensor keys, tensor cand, tensor scores, int ratio, int use_cand) {
  const int H = (int)get_dim_size(q, 1), B = IDX_KEY_ROWS(keys);
  if ((int)get_dim_size(q, 0) != 128 || H < 1 || H > 32 || (int)get_dim_size(w, 0) < H) return 0;
  if ((int)get_dim_size(keys, 0) != IDX_KEY_DIM || B < 8 || B % 8 != 0) return 0;
  if ((int)get_dim_size(scores, 0) % 128 != 0 || ratio < 1 || (use_cand != 0 && use_cand != 1)) return 0;
  return !use_cand || (int)get_dim_size(cand, 0) % 16 == 0;
}

#endif  // BANZ_KEY_SCORE_TILE_H
