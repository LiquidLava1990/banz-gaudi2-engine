// Banz F1 Engine: one position of the drafter pair walk over the whole vocabulary, one card's part (core
// drafts/full_walk.hpp part_best, split over boxes).
//
// Per chat c: the word before is the winner of the last exchange `prev` (best score, ties to the lower id; slots
// without a word have id -1). Each box p scores the words of its span as unary + pred[prev] . succ[w] (the dot in the
// host walk's order, banz_pair_walk.h; no pair term when no word won at step 0) and writes its best (score, id), ties
// to the lower id; words whose score is not finite are skipped. At a step above 0 with no winner the walk has stopped:
// the box writes no word.
//
// Tensors (dim 0 fastest):
//   0 logits   F32  [P, R]          this card's unary logits, row c * rows_per_chat + step (word part_first + w at w)
//   1 succ     BF16 [256, P]        this card's succ rows, card order (banz_pair_walk.h)
//   2 prev     F32  [258, W, C]     the last exchange: slot w = {score, id, pred row of the id}
//   3 part_out F32  [2, PT, C]      box p's {score, id}; id -1 for no word
// SRFs: step, rows_per_chat, part_first, parts (P boxes over the words)
// Index space: {parts, C}.
// PW_FP8 (banz_pair_walk_part_fp8.c): succ is FP8_143 codes in the FP8 card order read as INT32 [64, P]
// (banz_pair_walk.h) and a tensor succ_scale F32 [P] follows it (one scale a word); the pair term is scale x dot, as
// core full_walk's Fp8Pairs form.
// PW_WIDE (banz_pair_walk_part_wide.c, with PW_FP8): succ is BF16 [128, 256, blocks], 128 words across the lanes and
// the rank rows in the order of core wide_card_rows; the sums are the same bit for bit.
#include "banz_pair_walk.h"

#ifdef PW_WIDE
#define PW_WORDS 128  // words a table load
#define PW_BEFORE     // the row of the word before sits in vector memory
#else
#define PW_WORDS 64
#define PW_BEFORE u,
#endif

#ifdef PW_FP8
#define PW_TABLE_ARGS tensor succ, tensor succ_scale
#define PW_TABLE_PASS succ, succ_scale
#define PW_LOAD(b) pw_load_row_fp8(succ, (b))
#else
#define PW_TABLE_ARGS tensor succ
#define PW_TABLE_PASS succ
#define PW_LOAD(b) pw_load_row(succ, (b))
#endif

typedef struct {
  float64 best, id;
} pw_best;

static inline int pw_min_i(int a, int b) { return a < b ? a : b; }

// The winning slot of chat c in prev, -1 when none holds a word.
static inline int pw_winner(tensor prev, int c) {
  const int world = get_dim_size(prev, 1);
  int win = -1;
  float ws = 0.0f, wid = 0.0f;
  for (int w = 0; w < world; ++w) {
    const float s = s_f32_ld_g(gen_addr((int5){0, w, c, 0, 0}, prev));
    const float id = s_f32_ld_g(gen_addr((int5){1, w, c, 0, 0}, prev));
    if (id < 0.0f || !pw_finite(s)) continue;
    if (win < 0 || s > ws || (s == ws && id < wid)) {
      win = w;
      ws = s;
      wid = id;
    }
  }
  return win;
}

#ifndef PW_WIDE
// The 64 pair terms of words b .. b + 63 (only those below `last`) in lane order.
static inline float64 pw_block(PW_TABLE_ARGS, pw_row u, int b, int last, float64 lane) {
  float64 res = 0.0f;
  for (int wl = 0; wl < 64 && b + wl < last; ++wl) {
    const float64 d = pw_dot(u, PW_LOAD(b + wl));
    res = v_f32_sel_eq_f32_b(lane, (float)wl, d, res);
  }
#ifdef PW_FP8
  res = res * v_f32_ld_tnsr_b((int5){b, 0, 0, 0, 0}, succ_scale);  // lane wl: dot x scale of word b + wl
#endif
  return res;
}

// Best (score, id) of words first .. last - 1 of row `row`, per lane.
static inline pw_best pw_scan(tensor logits, PW_TABLE_ARGS, pw_row u, int use_u, int row, int first, int last,
                              float id0) {
  const float64 minus_inf = (float64)(uint64)0xFF800000u;
  const float64 lane = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE);
  pw_best a;
  a.best = minus_inf;
  a.id = PW_NONE;
  for (int b = first; b < last; b += 64) {
    const float64 local = lane + (float)b;
    const float64 pair = use_u ? pw_block(PW_TABLE_PASS, u, b, last, lane) : (float64)0.0f;
    const float64 raw = v_f32_ld_tnsr_b((int5){b, row, 0, 0, 0}, logits) + pair;
    const float64 fin = v_f32_sel_eq_f32_b(raw - raw, 0.0f, raw, minus_inf);  // NaN and infinities are not words
    const float64 x = v_f32_sel_less_f32_b(local, (float)last, fin, minus_inf);
    const float64 id = local + id0;
    a.id = v_f32_sel_grt_f32_b(x, a.best, id, a.id);
    a.best = v_f32_sel_grt_f32_b(x, a.best, x, a.best);
  }
  return a;
}

static inline pw_row pw_prev_row(tensor prev, int win, int c) {
  pw_row u;
  u.q0 = u.q1 = u.q2 = u.q3 = (float64)0.0f;
  if (win < 0) return u;
  u.q0 = v_f32_ld_tnsr_b((int5){2, win, c, 0, 0}, prev);
  u.q1 = v_f32_ld_tnsr_b((int5){66, win, c, 0, 0}, prev);
  u.q2 = v_f32_ld_tnsr_b((int5){130, win, c, 0, 0}, prev);
  u.q3 = v_f32_ld_tnsr_b((int5){194, win, c, 0, 0}, prev);
  return u;
}

#else
#include "banz_pair_walk_wide.h"
#endif

static inline void pw_store(tensor out, int p, int c, float64 best, float64 id) {
  const float64 m = pw_all_max(best);
#if defined(PW_NEG_CONTROL) && PW_NEG_CONTROL == 2  // planted fault 2 (banz_pair_walk.h): ties to the higher id
  const float64 hi = pw_all_max(v_f32_sel_eq_f32_b(best, m, id, -1.0f));
  const float64 wid = v_f32_sel_less_f32_b(hi, 0.0f, PW_NONE, hi);
#else
  const float64 wid = pw_all_min(v_f32_sel_eq_f32_b(best, m, id, PW_NONE));
#endif
  const float64 none = (float64)-1.0f;
  v_f32_st_tnsr_partial((int5){0, p, c, 0, 0}, out, m, 0, 0, 0);
  v_f32_st_tnsr_partial((int5){1, p, c, 0, 0}, out, v_f32_sel_eq_f32_b(wid, PW_NONE, none, wid), 0, 0, 0);
}

// The main parameter list names each tensor (the layout generator reads no macro there); PW_FP8 adds succ_scale.
#ifdef PW_FP8
void main(tensor logits, tensor succ, tensor succ_scale, tensor prev, tensor part_out, int step, int rows_per_chat,
          int part_first, int parts) {
#else
void main(tensor logits, tensor succ, tensor prev, tensor part_out, int step, int rows_per_chat, int part_first,
          int parts) {
#endif
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int words = get_dim_size(logits, 0);
  const int rows = get_dim_size(logits, 1);
  const int chats = pw_min_i(get_dim_size(prev, 2), get_dim_size(part_out, 2));
  const int slots = get_dim_size(part_out, 1);
  const int p_count = parts < 1 ? 1 : parts;
  const int span = (((words + p_count - 1) / p_count) + PW_WORDS - 1) / PW_WORDS * PW_WORDS;
  for (int c = begin[1]; c < end[1] && c < chats; ++c) {
    const int win = pw_winner(prev, c);
    const int row = c * rows_per_chat + step;
    const int stopped = (step > 0 && win < 0) || row >= rows;
#ifdef PW_WIDE
    if (win >= 0) pw_wide_open(prev, win, c);
#else
    const pw_row u = pw_prev_row(prev, win, c);
#endif
    for (int p = begin[0]; p < end[0] && p < p_count && p < slots; ++p) {
      const int first = p * span;
      const int last = stopped ? first : pw_min_i(first + span, words);
      const pw_best a = pw_scan(logits, PW_TABLE_PASS, PW_BEFORE win >= 0, row, first, last, (float)part_first);
      pw_store(part_out, p, c, a.best, a.id);
    }
  }
}
