// Banz F1 Engine: the exchange slots of one position of the drafter pair walk over the whole vocabulary (core
// drafts/full_walk.hpp part_best's slot).
//
// Per chat c: the best of the card's box results (best score, ties to the lower id) goes to slot `card` of `xout` as
// {score, id, pred row of the id}; a card without a word writes {-inf, -1, zeros}. Every other slot of the chat is
// written as zeros, so an all-reduce sum of xout over the cards is an all-gather bit for bit (x + 0 = x).
//
// Tensors (dim 0 fastest):
//   0 part_out F32  [2, PT, C]      the boxes' {score, id}; id -1 for no word
//   1 pred     BF16 [256, P]        this card's pred rows, card order (banz_pair_walk.h)
//   2 xout     F32  [258, W, C]     the exchange buffer of this position
// SRFs: card, part_first, parts
// Index space: {C}.
// PW_FP8 (banz_pair_walk_slot_fp8.c): pred is FP8_143 codes in the FP8 card order read as INT32 [64, P]
// (banz_pair_walk.h) and a tensor pred_scale F32 [P] follows it; the slot row is each code as FP32 times the word's
// scale, as core full_walk's Fp8Pairs form.
#include "banz_pair_walk.h"

#ifdef PW_FP8
static inline pw_row ps_pred_row(tensor pred, tensor pred_scale, int col) {
  const float s = s_f32_ld_g(gen_addr((int5){col, 0, 0, 0, 0}, pred_scale));
  pw_row r = pw_load_row_fp8(pred, col);
  r.q0 = r.q0 * s;
  r.q1 = r.q1 * s;
  r.q2 = r.q2 * s;
  r.q3 = r.q3 * s;
  return r;
}
#define PS_PRED_ROW(col) ps_pred_row(pred, pred_scale, (col))
#else
#define PS_PRED_ROW(col) pw_load_row(pred, (col))
#endif

static inline void ps_put2(tensor x, int w, int c, float a, float b) {
  v_f32_st_tnsr_partial((int5){0, w, c, 0, 0}, x, (float64)a, 0, 0, 0);
  v_f32_st_tnsr_partial((int5){1, w, c, 0, 0}, x, (float64)b, 0, 0, 0);
}

static inline void ps_put_row(tensor x, int w, int c, pw_row r) {
  v_f32_st_tnsr((int5){2, w, c, 0, 0}, x, r.q0, 0);
  v_f32_st_tnsr((int5){66, w, c, 0, 0}, x, r.q1, 0);
  v_f32_st_tnsr((int5){130, w, c, 0, 0}, x, r.q2, 0);
  v_f32_st_tnsr((int5){194, w, c, 0, 0}, x, r.q3, 0);
}

// The main parameter list names each tensor (the layout generator reads no macro there); PW_FP8 adds pred_scale.
#ifdef PW_FP8
void main(tensor part_out, tensor pred, tensor pred_scale, tensor xout, int card, int part_first, int parts) {
#else
void main(tensor part_out, tensor pred, tensor xout, int card, int part_first, int parts) {
#endif
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int world = get_dim_size(xout, 1);
  const int chats = (int)(get_dim_size(xout, 2) < get_dim_size(part_out, 2) ? get_dim_size(xout, 2) : get_dim_size(part_out, 2));
  const int out_parts = (int)get_dim_size(part_out, 1);
  const int p_count = parts < out_parts ? parts : out_parts;
  const union { unsigned int u; float f; } ninf = {0xFF800000u};
  const float minus_inf = ninf.f;
  pw_row zero;
  zero.q0 = zero.q1 = zero.q2 = zero.q3 = (float64)0.0f;
  for (int c = begin[0]; c < end[0] && c < chats; ++c) {
    float best = minus_inf, id = -1.0f;
    for (int p = 0; p < p_count; ++p) {
      const float s = s_f32_ld_g(gen_addr((int5){0, p, c, 0, 0}, part_out));
      const float i = s_f32_ld_g(gen_addr((int5){1, p, c, 0, 0}, part_out));
      if (i < 0.0f || !pw_finite(s)) continue;
      if (id < 0.0f || s > best || (s == best && i < id)) {
        best = s;
        id = i;
      }
    }
    for (int w = 0; w < world; ++w) {
      if (w != card) {
        ps_put2(xout, w, c, 0.0f, 0.0f);
        ps_put_row(xout, w, c, zero);
      } else if (id < 0.0f) {
        ps_put2(xout, w, c, minus_inf, -1.0f);
        ps_put_row(xout, w, c, zero);
      } else {
        ps_put2(xout, w, c, best, id);
        ps_put_row(xout, w, c, PS_PRED_ROW((int)id - part_first));
      }
    }
  }
}
