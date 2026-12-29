// Indexer pick: one row's top-k of its reduced scores into its list in slot order, split over P parts of the row
// (index space {P, R}, part p takes the 1024 slot batches [p B / P, (p + 1) B / P)), in phases that a launch boundary
// joins: phases 0 to 7 are the eight 4-way radix steps of the select kernel, idx_select (each part counts its slots,
// the next phase sums the parts' counts), phase 8 the threshold, the slot words and the parts' counts, phase 9 the
// emit of the emit kernel, idx_emit, from each part's own offset. Same pivots, same compares, same slot order, so the list
// is byte for byte the one select plus emit write (exact by construction: counts are integers, no value is added).
// One launch a phase (the launch boundary orders the state a phase writes before the next one reads it).
// Modes, reach, order, NaN and -inf rules, candidates and the list: as idx_select and idx_emit (their headers).
// Tensors: scores BF16 [S, R], positions I32 [R], cand I32 [MC, R], state F32 [64, 36, P, R] (the parts' counts,
//   vectors with every lane equal: 4 j .. 4 j + 3 radix step j; as I32: 32 above T, 33 taken without the budget, 34
//   equal candidates, 35 the NaN items counted as picks), bits I32 [W, R], summ I32 [W, R] (W >= 64 ceil(S / 1024): the
//   slot words of each batch, and its word flags at 64 b, + 16, + 32, + 48), list I32 [L, R].
// SRFs: mode, ratio, use_cand, topk, mc, entry0, voff, phase.
// Refused launches write nothing (S not a multiple of 128, small bits, summ or state, phase outside 0..9, mode
//   or use_cand not 0 or 1, ratio or topk below 1, entry0 outside 0..L); padding rows (position -1) are untouched.
#include "banz_lanes.h"

#define PICK_W_ABOVE 32
#define PICK_W_TAKE 33
#define PICK_W_EQ 34
#define PICK_W_NAN 35

static inline float64 sel_f32_bits(unsigned int b) {
  const uint64 v = b;
  return (float64)v;
}

// Order key (as an FP32 integer) back to its BF16 value, keys clamped to -inf .. +inf.
static inline float64 sel_key_value(float64 k) {
  const int64 ki = v_convert_f32_to_i32_b(v_f32_min_b(v_f32_max_b(k, -32641.0f), 32640.0f), SW_RHNE);
  return (float64)((ki ^ ((ki >> 31) & 0x7FFF)) << 16);
}

// Mode 1: lanes 4 j .. 4 j + 3 hold block j's 8 slots; block j's value goes to lane 4 j, -inf elsewhere.
static float128 sel_block_items(float128 x, int c, int pinned) {
  const float64 ninf = sel_f32_bits(0xFF800000u);
  float64 nan = v_f32_sel_eq_f32_b(x.v1, x.v1, 0.0f, 1.0f) + v_f32_sel_eq_f32_b(x.v2, x.v2, 0.0f, 1.0f);
  float64 mx = v_f32_max_b(v_f32_sel_eq_f32_b(x.v1, x.v1, x.v1, ninf), v_f32_sel_eq_f32_b(x.v2, x.v2, x.v2, ninf));
  nan = nan + v_f32_shuffle_b(nan, lane_xor_mask(1u), 0, 0);
  nan = nan + v_f32_shuffle_b(nan, lane_xor_mask(2u), 0, 0);
  mx = v_f32_max_b(mx, v_f32_shuffle_b(mx, lane_xor_mask(1u), 0, 0));
  mx = v_f32_max_b(mx, v_f32_shuffle_b(mx, lane_xor_mask(2u), 0, 0));
  const uint64 lid = read_lane_id_4b_b();
  float64 v = v_f32_sel_grt_f32_b(nan, 0.0f, sel_f32_bits(0x7FC00000u), mx);
  v = v_f32_sel_eq_u32_b((lid >> 2u) + (unsigned int)(16 * c), (unsigned int)pinned, sel_f32_bits(0x7F800000u), v);
  x.v1 = v_f32_sel_eq_u32_b(lid & 3u, 0u, v, ninf);
  x.v2 = ninf;
  return x;
}

// Chunk c (slots 128 c ..) as items: v1 the even slots, v2 the odd ones, slots from n on -inf (mode 0).
static float128 pick_items(int row, int c, int n, int mode, int pinned, tensor scores) {
  const int5 at = {128 * c, row, 0, 0, 0};
  float128 x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, scores), 0);
  const int64 s = (int64)(read_lane_id_4b_b() << 1u) + 128 * c;
  x.v1 = v_f32_sel_less_i32_b(s, n, x.v1, sel_f32_bits(0xFF800000u));
  x.v2 = v_f32_sel_less_i32_b(s + 1, n, x.v2, sel_f32_bits(0xFF800000u));
  return mode ? sel_block_items(x, c, pinned) : x;
}

static inline float64 sel_ge(float128 x, float64 v) {
  return v_f32_sel_geq_f32_b(x.v1, v, 1.0f, 0.0f) + v_f32_sel_geq_f32_b(x.v2, v, 1.0f, 0.0f);
}

static inline float64 sel_nan(float128 x) {
  return v_f32_sel_eq_f32_b(x.v1, x.v1, 0.0f, 1.0f) + v_f32_sel_eq_f32_b(x.v2, x.v2, 0.0f, 1.0f);
}

static inline float64 sel_grp8_add(float64 x) {
  x = x + v_f32_shuffle_b(x, lane_xor_mask(4u), 0, 0);
  x = x + v_f32_shuffle_b(x, lane_xor_mask(2u), 0, 0);
  return x + v_f32_shuffle_b(x, lane_xor_mask(1u), 0, 0);
}

// Chunk words in every lane of each 8 lane group g: bits of slots 16 g + i (above T low, equal to T high).
static int64 sel_chunk_word(float128 x, float64 T, float128 f, float64 qe) {
  const uint64 lid = read_lane_id_4b_b();
  const float64 b0 = (float64)((((lid & 7u) << 1u) + 127u) << 23u), b1 = b0 + b0;
  float64 g = v_f32_sel_grt_f32_b(x.v1, T, b0, 0.0f) + v_f32_sel_grt_f32_b(x.v2, T, b1, 0.0f);
  float64 e = v_f32_sel_eq_f32_b(x.v1, T, b0, 0.0f) + v_f32_sel_eq_f32_b(x.v2, T, b1, 0.0f);
  const float64 nn = v_f32_sel_eq_f32_b(x.v1, x.v1, 0.0f, b0) + v_f32_sel_eq_f32_b(x.v2, x.v2, 0.0f, b1);
  g = sel_grp8_add(g + nn * f.v1);
  e = sel_grp8_add(e * qe + nn * f.v2);
  return v_convert_f32_to_i32_b(g, SW_RHNE) | (v_convert_f32_to_i32_b(e, SW_RHNE) << 16);
}

// One batch's word flags: lane 16 dg holds bit L % 16 for each nonzero word L of dual group dg.
static int64 pick_flags(int64 acc) {
  const uint64 lid = read_lane_id_4b_b();
  const float64 bit = (float64)(((lid & 15u) + 127u) << 23u);
  return v_convert_f32_to_i32_b(lane_dg_add(v_f32_sel_eq_u32_b((uint64)acc, 0u, 0.0f, bit)), SW_RHNE);
}

// One row of the launch: its reach, k, pinned block and part p's chunks [c0, c1).
typedef struct {
  int row, p, P, n, K, C, mode, ratio, use_cand, pinned, c0, c1;
} PickRow;

static inline void st_vec(tensor state, int w, PickRow r, float64 v) {
  const int5 at = {0, w, r.p, r.row, 0};
  v_f32_st_tnsr(at, state, v);
}

static inline float64 ld_vec(tensor state, int w, int q, int row) {
  const int5 at = {0, w, q, row, 0};
  return v_f32_ld_tnsr_b(at, state);
}

// Words 32 to 35 hold integers (I32 bits in the F32 tensor), read by the scalar unit.
static inline void st_count(tensor state, int w, PickRow r, float64 v) {
  const int5 at = {0, w, r.p, r.row, 0};
  v_i32_st_tnsr(at, state, v_convert_f32_to_i32_b(v, SW_RHNE));
}

static inline int ld_word(tensor state, int w, int q, int row) {
  const int5 at = {0, w, q, row, 0};
  return s_i32_ld_g(gen_addr(at, state));
}

// Phase k < 8: part p's counts at the 3 pivots above lo (and its NaN items).
static void pick_count(PickRow r, int k, float64 lo, float step, tensor scores, tensor state) {
  const float64 p1 = lo + step, p2 = p1 + step, p3 = p2 + step;
  const float64 v1 = sel_key_value(p1), v2 = sel_key_value(p2), v3 = sel_key_value(p3);
  float64 c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, cn = 0.0f;
  for (int c = r.c0; c < r.c1; ++c) {
    const float128 x = pick_items(r.row, c, r.n, r.mode, r.pinned, scores);
    c1 = c1 + sel_ge(x, v1);
    c2 = c2 + sel_ge(x, v2);
    c3 = c3 + sel_ge(x, v3);
    cn = cn + sel_nan(x);
  }
  st_vec(state, 4 * k, r, lane_all_add(c1));
  st_vec(state, 4 * k + 1, r, lane_all_add(c2));
  st_vec(state, 4 * k + 2, r, lane_all_add(c3));
  st_vec(state, 4 * k + 3, r, lane_all_add(cn));
}

// lo after `steps` radix steps over the parts' summed counts ({lo, NaN items}); idx_select's sel_radix_step order.
static float128 pick_chain(PickRow r, int steps, tensor state) {
  float128 st;
  st.v1 = -32768.0f;
  st.v2 = 0.0f;
  float step = 16384.0f;
  const float64 kk = (float)r.K;
  for (int j = 0; j < steps; ++j, step *= 0.25f) {
    float64 c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, cn = 0.0f;
    for (int q = 0; q < r.P; ++q) {
      c1 = c1 + ld_vec(state, 4 * j, q, r.row);
      c2 = c2 + ld_vec(state, 4 * j + 1, q, r.row);
      c3 = c3 + ld_vec(state, 4 * j + 2, q, r.row);
      cn = cn + ld_vec(state, 4 * j + 3, q, r.row);
    }
    const float64 kp = kk - cn, p1 = st.v1 + step, p2 = p1 + step, p3 = p2 + step;
    st.v2 = cn;
    float64 lo = v_f32_sel_geq_f32_b(c1, kp, p1, st.v1);
    lo = v_f32_sel_geq_f32_b(c2, kp, p2, lo);
    st.v1 = v_f32_sel_geq_f32_b(c3, kp, p3, lo);
  }
  return st;
}

// Phase 8: T, the slot words and flags of part p's batches, and its counts (above, taken without budget, equal).
static void pick_words(PickRow r, tensor scores, tensor state, tensor bits, tensor summ) {
  const float128 st = pick_chain(r, 8, state);
  const float64 kk = (float)r.K, nanT = v_f32_sel_geq_f32_b(st.v2, kk, 1.0f, 0.0f);
  const float64 T = v_f32_sel_grt_f32_b(nanT, 0.0f, sel_f32_bits(0x7FC00000u), sel_key_value(st.v1));
  float128 f;
  f.v1 = (1.0f - nanT) * (float)(1 - r.mode);
  f.v2 = nanT * (float)(1 - r.mode);
  const float64 qe = 1.0f - (float)r.mode * v_f32_sel_eq_f32_b(T, sel_f32_bits(0xFF800000u), 1.0f, 0.0f);
  float64 cg = 0.0f, ce = 0.0f, cn = 0.0f;
  int64 acc = 0;
  for (int c = r.c0; c < r.c1; ++c) {
    const float128 x = pick_items(r.row, c, r.n, r.mode, r.pinned, scores);
    cg = cg + v_f32_sel_grt_f32_b(x.v1, T, 1.0f, 0.0f) + v_f32_sel_grt_f32_b(x.v2, T, 1.0f, 0.0f);
    ce = ce + v_f32_sel_eq_f32_b(x.v1, T, 1.0f, 0.0f) + v_f32_sel_eq_f32_b(x.v2, T, 1.0f, 0.0f);
    cn = cn + sel_nan(x);
    acc = v_i32_sel_eq_i32_b((int64)(read_lane_id_4b_b() & 7u), c & 7, sel_chunk_word(x, T, f, qe), acc);
    if ((c & 7) != 7 && c != r.c1 - 1) continue;
    const int5 wb = {64 * (c >> 3), r.row, 0, 0, 0};
    v_i32_st_tnsr(wb, bits, acc);
    v_i32_st_tnsr(wb, summ, pick_flags(acc));
    acc = 0;
  }
  cg = lane_all_add(cg);
  cn = lane_all_add(cn);
  st_count(state, PICK_W_ABOVE, r, cg);
  st_count(state, PICK_W_TAKE, r, cg + cn * f.v1);
  st_count(state, PICK_W_EQ, r, lane_all_add(ce) * qe + cn * f.v2);
  st_count(state, PICK_W_NAN, r, st.v2 * (1.0f - nanT));
}

// ---- phase 9: the emit of idx_emit from part p's own entry offset and equal budget.
static __local__ int   g_st[5];  // [0] next entry, [1] equal slots left, [2] vector base or -1, [3] lanes held, [4] end
static __local__ int64 g_vbuf;   // 64 entries, stored as one vector when they fill a 64 aligned span of the part

static inline int pick_ld(tensor t, int a, int row) {
  const int5 c = {a, row, 0, 0, 0};
  return s_i32_ld_g(gen_addr(c, t));
}

static inline void pick_st1(tensor list, int e, int row, int val) {
  const int5 c = {e, row, 0, 0, 0};
  s_i32_st_g(gen_addr(c, list), val);
}

static void pick_push(int val, int row, tensor list) {
  const int e = g_st[0];
  if (e >= g_st[4]) return;
  if (g_st[3] == 0) g_st[2] = ((e & 63) == 0 && e + 64 <= g_st[4]) ? e : -1;
  g_st[0] = e + 1;
  if (g_st[2] < 0) {
    pick_st1(list, e, row, val);
    return;
  }
  g_vbuf = v_i32_sel_eq_u32_b(read_lane_id_4b_b(), (unsigned int)g_st[3], (int64)val, g_vbuf);
  g_st[3] += 1;
  if (g_st[3] < 64) return;
  const int5 c = {g_st[2], row, 0, 0, 0};
  v_i32_st_tnsr(c, list, g_vbuf);
  g_st[3] = 0;
}

// One 16 slot word: its above bits plus equal bits while the budget lasts, in slot order (idx_emit's emit_word).
static void pick_word(int word, int slot0, PickRow r, int voff, tensor cand, tensor list) {
  int take = word & 0xFFFF, eq = (word >> 16) & 0xFFFF;
  while (eq != 0 && g_st[1] > 0) {
    take |= eq & -eq;
    eq &= eq - 1;
    g_st[1] -= 1;
  }
  if (take == 0 || g_st[0] >= g_st[4]) return;
  int cb0 = -1, cb1 = -1;
  if (!r.mode && r.use_cand) {
    if (take & 0xFF) cb0 = pick_ld(cand, slot0 >> 3, r.row);
    if (take & 0xFF00) cb1 = pick_ld(cand, (slot0 >> 3) + 1, r.row);
  }
  while (take != 0 && g_st[0] < g_st[4]) {
    const int i = (int)s_u32_find_first((unsigned int)take, SW_FIND_ONE | SW_LSB);
    take &= take - 1;
    const int s = slot0 + i;
    int p = s;
    if (r.use_cand) p = ((i < 8) ? cb0 : cb1) < 0 ? -1 : 8 * ((i < 8) ? cb0 : cb1) + (s & 7);
    pick_push(r.mode ? (s >> 3) : ((p >= 0 && p < r.C) ? (p + voff) : -1), r.row, list);
  }
}

// Batch b (slots 1024 b ..): chunk c ascending, then group g; word 8 g + c, when flagged.
static void pick_batch(int b, PickRow r, int voff, tensor bits, tensor summ, tensor cand, tensor list) {
  const int f0 = pick_ld(summ, 64 * b, r.row), f1 = pick_ld(summ, 64 * b + 16, r.row);
  const int f2 = pick_ld(summ, 64 * b + 32, r.row), f3 = pick_ld(summ, 64 * b + 48, r.row);
  if ((f0 | f1 | f2 | f3) == 0) return;
  for (int c = 0; c < 8; ++c) {
    if ((((f0 | f1 | f2 | f3) >> c) & 0x0101) == 0) continue;
    for (int g = 0; g < 8; ++g) {
      const int w = 8 * g + c, f = w < 16 ? f0 : w < 32 ? f1 : w < 48 ? f2 : f3;
      if ((f >> (w & 15)) & 1) pick_word(pick_ld(bits, 64 * b + w, r.row), 1024 * b + 128 * c + 16 * g, r, voff, cand, list);
    }
  }
}

// -1 into [e, L) of the row: single entries up to a 64 aligned entry, then vectors, then single entries.
static void pick_tail(int e, int L, int row, tensor list) {
  const int64 neg1 = -1;
  for (; (e & 63) != 0 && e < L; ++e) pick_st1(list, e, row, -1);
  for (; e + 64 <= L; e += 64) {
    const int5 c = {e, row, 0, 0, 0};
    v_i32_st_tnsr(c, list, neg1);
  }
  for (; e < L; ++e) pick_st1(list, e, row, -1);
}

// Phase 9 of part p: entries before it, its budget, its entries; the last part writes the -1 tail.
static void pick_emit(PickRow r, int entry0, int voff, tensor cand, tensor state, tensor bits, tensor summ,
                      tensor list) {
  const int L = (int)get_dim_size(list, 0);
  const int fits = r.mode || !r.use_cand || (int)get_dim_size(cand, 0) >= (r.n + 7) / 8;
  int e = entry0;
  if (r.K > 0 && fits) {
    int m = r.K - ld_word(state, PICK_W_NAN, 0, r.row), before = 0;
    for (int q = 0; q < r.P; ++q) m -= ld_word(state, PICK_W_ABOVE, q, r.row);
    for (int q = 0; q <= r.P - 1; ++q) {
      const int eq = ld_word(state, PICK_W_EQ, q, r.row), left = m - before > 0 ? m - before : 0;
#ifdef PICK_NEG_CONTROL  // planted wrong build for the simulator check's control: one equal slot short
      const int t = (left < eq ? left : eq) > 0 ? (left < eq ? left : eq) - 1 : 0;
#else
      const int t = left < eq ? left : eq;
#endif
      const int n = ld_word(state, PICK_W_TAKE, q, r.row) + t;
      if (q == r.p) {
        g_st[0] = e < L ? e : L;
        g_st[1] = t;
        g_st[3] = 0;
        g_st[4] = e + n < L ? e + n : L;
        for (int b = r.c0 / 8; b * 8 < r.c1; ++b) pick_batch(b, r, voff, bits, summ, cand, list);
      }
      before += eq;
      e += n;
    }
  }
  if (r.p == r.P - 1) pick_tail(e < L ? e : L, L, r.row, list);
}

static PickRow pick_row(int p, int row, int P, int S, int mode, int ratio, int use_cand, int topk, int mc,
                        tensor positions) {
  PickRow r;
  const int5 cp = {row, 0, 0, 0, 0};
  const int pos = s_i32_ld_g(gen_addr(cp, positions));
  r.row = row;
  r.p = p;
  r.P = P;
  r.mode = mode;
  r.ratio = ratio;
  r.use_cand = use_cand;
  r.C = pos < 0 ? -1 : (pos + 1) / ratio;
  const int nb = (r.C + 7) / 8, cap = nb < mc ? nb : mc, want = mode ? nb : r.C;
  r.n = mode || !use_cand ? r.C : 8 * cap;
  r.K = want < topk ? want : topk;
  if (r.n > S) r.n = r.K = 0;
  r.pinned = nb - 1;
  const int nch = (r.n + 127) / 128, B = (nch + 7) / 8;
  r.c0 = 8 * (p * B / P);
  r.c1 = 8 * ((p + 1) * B / P) < nch ? 8 * ((p + 1) * B / P) : nch;
  return r;
}

static int pick_launch_ok(tensor scores, tensor state, tensor bits, tensor summ, tensor list, int mode, int ratio,
                          int use_cand, int topk, int entry0, int phase) {
  const int S = (int)get_dim_size(scores, 0), W = 64 * ((S + 1023) / 1024);
  if (S % 128 != 0 || (int)get_dim_size(bits, 0) < W || (int)get_dim_size(summ, 0) < W) return 0;
  if ((int)get_dim_size(state, 0) < 64 || (int)get_dim_size(state, 1) < 36 || phase < 0 || phase > 9) return 0;
  if (entry0 < 0 || entry0 > (int)get_dim_size(list, 0)) return 0;
  return (mode == 0 || mode == 1) && (use_cand == 0 || use_cand == 1) && ratio >= 1 && topk >= 1;
}

void main(tensor scores, tensor positions, tensor cand, tensor state, tensor bits, tensor summ, tensor list, int mode,
          int ratio, int use_cand, int topk, int mc, int entry0, int voff, int phase) {
  if (!pick_launch_ok(scores, state, bits, summ, list, mode, ratio, use_cand, topk, entry0, phase)) return;
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  const int S = (int)get_dim_size(scores, 0), P = (int)get_dim_size(state, 2);
  for (int row = off[1]; row < off[1] + size[1]; ++row) {
    for (int p = off[0]; p < off[0] + size[0] && p < P; ++p) {
      const PickRow r = pick_row(p, row, P, S, mode, ratio, use_cand, topk, mc, positions);
      if (r.C < 0) continue;
      if (phase < 8 && r.K > 0) {
        const float128 st = pick_chain(r, phase, state);
        float step = 16384.0f;
        for (int j = 0; j < phase; ++j) step *= 0.25f;
        pick_count(r, phase, st.v1, step, scores, state);
      } else if (phase == 8 && r.K > 0) {
        pick_words(r, scores, state, bits, summ);
      } else if (phase == 9) {
        pick_emit(r, entry0, voff, cand, state, bits, summ, list);
      }
    }
  }
}
