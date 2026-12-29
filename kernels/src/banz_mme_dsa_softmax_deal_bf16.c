// SPDX-License-Identifier: Apache-2.0
// Bitmask softmax, 4 heads a pass, rows dealt over the cores: the row code of banz_mme_dsa_softmax_quad_bf16.c with its
// own main. Same S, mask, P and ml tensors, same scalars and, for scores without NaN, the same output bytes.
//
// Why: a block union hands out key ids in insertion order, so in a tile the early query rows pick almost nothing and
// the late rows nearly every 128 key step. Boxes of consecutive rows give a few cores all the work while the rest wait.
// Here member i of `members` takes the groups of 8 rows i, i + members, i + 2 members, ... And a step is skipped by its
// own 128 keys, not by the 256 key block around it.
//
// Launch: grid {members}, one index a member; flags bits 8..15 hold `members` (1 to 255), every other bit 0. The
// host deals only when q_per_kv and the row count are multiples of 8 (core/attention/softmax_deal.hpp). BF16 only, and
// the key limit t_kv must cover the whole tile without CAUSAL or q_offset, as the prompt chain has it: anything else is
// refused (nothing is written).
#define DSA_SM_QUAD 1
#define DSA_SM_NO_MAIN 1
#define DSA_SM_PARTIAL_MODE 2  // DSA_PICKED
#include "banz_mme_dsa_softmax_bf16.c"

#define DSA_DEAL_SHIFT 8
#define DSA_DEAL_ROWS  8

typedef struct {
  unsigned int any;
  int n, prev;
} dsa_deal_state;

// Appends the 128 key step that ends at `end` to the runs, by the OR and the AND of its 4 mask words.
DSA_INL dsa_deal_state dsa_deal_step(dsa_deal_state s, unsigned int bor, unsigned int band, int end) {
  const int kind = (bor == 0u) ? 0 : ((band == 0xFFFFFFFFu) ? 2 : 1);
  s.any |= bor;
  s.n += (kind != s.prev);
  s.prev = kind;
  g_run_kind[s.n - 1] = kind;
  g_run_end[s.n - 1] = end;
  return s;
}

// Lane masks and runs of query token q_tok over the whole tile, each 128 key step by its own bits. Two steps a pass and
// no branch on their bits: the loads and their uses overlap, which is what this loop costs. A tile of an odd number of
// steps reads one step past it (the row has 256 key blocks) and leaves it out. Returns the number of runs, 0 when the
// token picks no key of this tile.
DSA_INL int dsa_deal_runs(tensor t1, int w_base, int q_tok, int tile_len) {
  const uint64 lo = g_is_lo32_v, bit = g_bit_m_v;
  dsa_deal_state s = {0u, 0, -1};
  int5 i0 = {w_base, q_tok, 0, 0, 0}, i1 = {w_base + 1, q_tok, 0, 0, 0};
  int5 i2 = {w_base + 2, q_tok, 0, 0, 0}, i3 = {w_base + 3, q_tok, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int c = 0; c < tile_len; c += 256) {
    const unsigned int a0 = s_u32_ld_g(gen_addr(i0, t1)), a1 = s_u32_ld_g(gen_addr(i1, t1));
    const unsigned int a2 = s_u32_ld_g(gen_addr(i2, t1)), a3 = s_u32_ld_g(gen_addr(i3, t1));
    i0[0] += 4; i1[0] += 4; i2[0] += 4; i3[0] += 4;
    const unsigned int b0 = s_u32_ld_g(gen_addr(i0, t1)), b1 = s_u32_ld_g(gen_addr(i1, t1));
    const unsigned int b2 = s_u32_ld_g(gen_addr(i2, t1)), b3 = s_u32_ld_g(gen_addr(i3, t1));
    i0[0] += 4; i1[0] += 4; i2[0] += 4; i3[0] += 4;
    const int v = c >> 6;
    g_keep[v]     = dsa_expand(a0, a1, lo, bit);
    g_keep[v + 1] = dsa_expand(a2, a3, lo, bit);
    g_keep[v + 2] = dsa_expand(b0, b1, lo, bit);
    g_keep[v + 3] = dsa_expand(b2, b3, lo, bit);
    s = dsa_deal_step(s, (a0 | a1) | (a2 | a3), (a0 & a1) & (a2 & a3), c + 128);
    if (c + 128 < tile_len) s = dsa_deal_step(s, (b0 | b1) | (b2 | b3), (b0 & b1) & (b2 & b3), c + 256);
  }
  return (s.any != 0u) ? s.n : 0;
}

#ifdef DSA_SM_DEAL_VMASK  // banz_mme_dsa_softmax_deal_vmask_bf16.c
#define DSA_DEAL_VMASK_KEYS 1024
#define DSA_DEAL_GROUP_KEYS 512  // keys whose 16 words lie in one dual group of the mask vector

// Shuffle index of 64 key vector i of a dual group: lanes 0..31 take its word 2i, lanes 32..63 its word 2i + 1.
static __local__ uchar256 g_deal_word[DSA_DEAL_GROUP_KEYS / 64];

DSA_INL void dsa_deal_word_lanes(void) {
  const uint64 hi = v_u32_shr_b(g_lid_v, (int64)5);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < DSA_DEAL_GROUP_KEYS / 64; ++i) {
    const uint64 w = hi + (unsigned int)(2 * i);
    g_deal_word[i] = (uchar256)((0x80u | ((w & 8u) << 2u) | (w & 7u)) * 0x01010101u);
  }
}

// All mask words of a query token in one vector; a token past the last one reads the last one.
DSA_INL uint64 dsa_deal_words(tensor t1, int q_tok, int t_q) {
  return v_u32_ld_tnsr_b((int5){0, s_i32_min(q_tok, t_q - 1), 0, 0, 0}, t1);
}

// Lane masks of the 512 keys from vector v on; w16 holds their 16 words in every dual group.
DSA_INL void dsa_deal_expand512(uint64 w16, int v) {
  const uint64 bit = g_bit_m_v;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < DSA_DEAL_GROUP_KEYS / 64; i += 4) {
    const uint64 a = v_u32_shuffle_b(w16, g_deal_word[i], 0, 0), b = v_u32_shuffle_b(w16, g_deal_word[i + 1], 0, 0);
    const uint64 c = v_u32_shuffle_b(w16, g_deal_word[i + 2], 0, 0), d = v_u32_shuffle_b(w16, g_deal_word[i + 3], 0, 0);
    g_keep[v + i]     = v_u32_sel_eq_u32_b(a & bit, 0u, 0u, 0xFFFFFFFFu);
    g_keep[v + i + 1] = v_u32_sel_eq_u32_b(b & bit, 0u, 0u, 0xFFFFFFFFu);
    g_keep[v + i + 2] = v_u32_sel_eq_u32_b(c & bit, 0u, 0u, 0xFFFFFFFFu);
    g_keep[v + i + 3] = v_u32_sel_eq_u32_b(d & bit, 0u, 0u, 0xFFFFFFFFu);
  }
}

// dsa_deal_runs from a mask vector and the row's step kinds.
DSA_INL int dsa_deal_runs_vec(uint64 words, unsigned int kinds, int tile_len) {
  if (kinds == 0u) return 0;
  dsa_deal_expand512((uint64)BLR4_BCAST_DG((float64)words, 0), 0);
  if (tile_len > DSA_DEAL_GROUP_KEYS) dsa_deal_expand512((uint64)BLR4_BCAST_DG((float64)words, 1), 8);
  int n = 0, prev = -1;
  #pragma clang loop unroll(disable)
  for (int end = 128; end <= tile_len; end += 128) {
    const int kind = (int)(kinds & 3u);
    kinds >>= 2;
    n += (kind != prev);
    prev = kind;
    g_run_kind[n - 1] = kind;
    g_run_end[n - 1] = end;
  }
  return n;
}
#endif

// Mask words of query token q_tok into the scalar cache, ahead of their use.
DSA_INL void dsa_deal_prefetch(tensor t1, int w_base, int q_tok, int t_q) {
  if (q_tok < 0 || q_tok >= t_q) return;
  prefetch(gen_addr((int5){w_base, q_tok, 0, 0, 0}, t1), 0);
}

// The 8 rows from r of a token without a picked key: P zero, ml {-1e30, 0, 1, 0}.
DSA_INL void dsa_deal_empty(tensor t2, tensor t3, int r, int tile_len) {
  const uint64 lid = g_lid_v;
  float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)PF_NEG_INF_F32, (float64)0.0f);
  ml = v_f32_sel_eq_u32_b(lid, 2u, (float64)1.0f, ml);
  #pragma clang loop unroll(disable)
  for (int i = r; i < r + DSA_DEAL_ROWS; i += 2) {
    dsa_pair_zero(t2, i, i + 1, 0, tile_len);
    v_f32_st_tnsr_partial((int5){0, i, 0, 0, 0}, t3, ml, 3, 0, 0);
    v_f32_st_tnsr_partial((int5){0, i + 1, 0, 0, 0}, t3, ml, 3, 0, 0);
  }
}

// Stats of 4 rows from r on: the maxima times the scale (two vectors a pair) and the sums of the exp.
DSA_INL void dsa_deal_stats(tensor t3, int r, dsa_f64x2 m01, dsa_f64x2 m23, float64 lq) {
  dsa_store_ml(t3, r, m01.a, BLR4_BCAST_DG(lq, 0));
  dsa_store_ml(t3, r + 1, m01.b, BLR4_BCAST_DG(lq, 1));
  dsa_store_ml(t3, r + 2, m23.a, BLR4_BCAST_DG(lq, 2));
  dsa_store_ml(t3, r + 3, m23.b, BLR4_BCAST_DG(lq, 3));
}

// The maxima of rows r and r + 1 (per lane, both halves) joined and scaled as dsa_quad_bf16 does.
DSA_INL dsa_f64x2 dsa_deal_pair_max(float64 a0, float64 a1, float64 b0, float64 b1, float sc) {
  const dsa_f64x2 m = dsa_red_x2(v_f32_max_b(a0, a1), v_f32_max_b(b0, b1), 0);
  dsa_f64x2 res = {v_f32_max_b(m.a * sc, PF_NEG_INF_F32), v_f32_max_b(m.b * sc, PF_NEG_INF_F32)};
  return res;
}

static __local__ float64 g_deal_max[DSA_DEAL_ROWS];
static __local__ float64 g_deal_sum[DSA_DEAL_ROWS];

// The 8 rows from r of one token with a picked key: dsa_quad_bf16's steps, both halves of the group side by side so
// that the reductions and the stores of one wait on those of the other.
DSA_INL void dsa_deal_group(tensor t0, tensor t2, tensor t3, int r, int nruns, int tile_len, float sc) {
  const float64 zf = 0.0f;
  const dsa_max8 x = dsa_quad_max(t0, r, r + 2, nruns), y = dsa_quad_max(t0, r + 4, r + 6, nruns);
  const dsa_f64x2 m0 = dsa_deal_pair_max(x.a0, x.a1, x.b0, x.b1, sc);
  const dsa_f64x2 m1 = dsa_deal_pair_max(x.c0, x.c1, x.d0, x.d1, sc);
  const dsa_f64x2 m2 = dsa_deal_pair_max(y.a0, y.a1, y.b0, y.b1, sc);
  const dsa_f64x2 m3 = dsa_deal_pair_max(y.c0, y.c1, y.d0, y.d1, sc);
  g_deal_max[0] = m0.a; g_deal_max[1] = m0.b; g_deal_max[2] = m1.a; g_deal_max[3] = m1.b;
  g_deal_max[4] = m2.a; g_deal_max[5] = m2.b; g_deal_max[6] = m3.a; g_deal_max[7] = m3.b;
  #pragma clang loop unroll(disable)
  for (int p = 0; p < DSA_DEAL_ROWS; p += 2) {
    const dsa_f64x2 s = dsa_pair_weights(t0, t2, r + p, r + p + 1, nruns, tile_len, sc, zf - g_deal_max[p],
                                         zf - g_deal_max[p + 1]);
    g_deal_sum[p] = s.a; g_deal_sum[p + 1] = s.b;
  }
  const dsa_f64x2 s0 = {g_deal_sum[0], g_deal_sum[1]}, s1 = {g_deal_sum[2], g_deal_sum[3]};
  const dsa_f64x2 s2 = {g_deal_sum[4], g_deal_sum[5]}, s3 = {g_deal_sum[6], g_deal_sum[7]};
  const float64 l0 = dsa_quad_sum(s0, s1), l1 = dsa_quad_sum(s2, s3);
  dsa_deal_stats(t3, r, m0, m1, l0);
  dsa_deal_stats(t3, r + 4, m2, m3, l1);
}

DSA_INL void dsa_deal_lanes(void) {
  const uint64 lid     = read_lane_id_4b_b();
  const uint64 g8      = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  g_lid_v     = lid;
  g_is_lo32_v = v_u32_sel_less_u32_b(lid, 32u, 1u, 0u);
  g_bit_m_v   = v_u32_shl_b((uint64)1u, (int64)(lid & 31u));
  g_shuf_v[0] = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  g_shuf_v[1] = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  g_shuf_v[2] = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
}

// 1 when a tensor side `have` is under what the launch reads or writes.
DSA_INL int dsa_short(int have, int need) { return have < need; }

void main(tensor t0, tensor t1, tensor t2, tensor t3,
#ifdef DSA_SM_DEAL_VMASK
          tensor t4,  // step kinds, one word a query row
#endif
          int tile_len, int k_start, int q_start, int t_q, int t_kv, int q_offset, int q_per_kv, int flags,
          float scale_log2e) {
  const int members  = (flags >> DSA_DEAL_SHIFT) & 0xFF;
  const int num_rows = DSA_DIM(t0, 1);
  int bad = (tile_len <= 0) | ((tile_len & 127) != 0) | (tile_len > 64 * DSA_SM_MAX_VECS);
  bad |= (k_start < 0) | ((k_start & 63) != 0) | (q_start < 0) | (t_q <= 0) | (t_kv <= 0);
  bad |= (q_per_kv <= 0) | ((q_per_kv & (DSA_DEAL_ROWS - 1)) != 0) | ((num_rows & (DSA_DEAL_ROWS - 1)) != 0);
  bad |= (members == 0) | ((flags & ~(0xFF << DSA_DEAL_SHIFT)) != 0) | (q_offset != 0);
  if (bad) return;
  if (k_start > (0x7FFFFFFF - 256 - tile_len) || t_kv < k_start + tile_len) return;
  bad = (int)(num_rows <= 0) | dsa_short(DSA_DIM(t0, 0), tile_len) | dsa_short(DSA_DIM(t2, 0), tile_len);
  bad |= dsa_short(DSA_DIM(t2, 1), num_rows) | dsa_short(DSA_DIM(t3, 0), 4) | dsa_short(DSA_DIM(t3, 1), num_rows);
  bad |= dsa_short(DSA_DIM(t1, 1), t_q) | dsa_short(DSA_DIM(t1, 0), (k_start + ((tile_len + 255) & ~255)) >> 5);
#ifdef DSA_SM_DEAL_VMASK
  bad |= (k_start != 0) | (tile_len > DSA_DEAL_VMASK_KEYS) | dsa_short(DSA_DIM(t4, 0), t_q);
#endif
  if (bad) return;

  dsa_deal_lanes();
  const int me = get_index_space_offset()[0];
#ifdef DSA_SM_DEAL_FAULT
  const int groups = (num_rows >> 3) - 1;  // control: the last group is left out, must differ
#else
  const int groups = num_rows >> 3;
#endif
  const int per_tok = q_per_kv >> 3;
  // Token (tok) and group within it (sub) of group g, stepped by `members` without a division a group.
  int step_tok = 0, step_sub = members, tok = 0, sub = me;
  #pragma clang loop unroll(disable)
  while (step_sub >= per_tok) { step_sub -= per_tok; ++step_tok; }
  #pragma clang loop unroll(disable)
  while (sub >= per_tok) { sub -= per_tok; ++tok; }

  int last_tok = -1, runs = 0;
#ifdef DSA_SM_DEAL_VMASK
  dsa_deal_word_lanes();
  #pragma clang loop unroll(disable)
  for (int i = q_start; i < t_q; i += 32) prefetch(gen_addr((int5){i, 0, 0, 0, 0}, t4), 0);
  uint64 ahead = dsa_deal_words(t1, q_start + tok, t_q);
#endif
  #pragma clang loop unroll(disable)
  for (int g = me; g < groups; g += members) {
    const int r = g * DSA_DEAL_ROWS;
#ifdef DSA_SM_DEAL_VMASK
    const uint64 words = ahead;
    ahead = dsa_deal_words(t1, q_start + tok + step_tok + (sub + step_sub >= per_tok), t_q);
    if (tok != last_tok) {
      last_tok = tok;
      runs = 0;
      if (tok < t_q - q_start) {
        runs = dsa_deal_runs_vec(words, s_u32_ld_g(gen_addr((int5){q_start + tok, 0, 0, 0, 0}, t4)), tile_len);
      }
    }
#else
    dsa_deal_prefetch(t1, k_start >> 5, q_start + tok + step_tok + 1, t_q);
    if (g == me) dsa_deal_prefetch(t1, k_start >> 5, q_start + tok, t_q);
    if (tok != last_tok) {
      last_tok = tok;
      runs = (tok < t_q - q_start) ? dsa_deal_runs(t1, k_start >> 5, q_start + tok, tile_len) : 0;
    }
#endif
    if (runs == 0) {
      dsa_deal_empty(t2, t3, r, tile_len);
    } else {
      dsa_deal_group(t0, t2, t3, r, runs, tile_len, scale_log2e);
    }
    tok += step_tok;
    sub += step_sub;
    if (sub >= per_tok) { sub -= per_tok; ++tok; }
  }
}
