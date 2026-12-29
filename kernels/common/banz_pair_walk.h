#ifndef BANZ_PAIR_WALK_H
#define BANZ_PAIR_WALK_H
// Pieces of the drafter pair walk over the whole vocabulary (core drafts/full_walk.hpp), for kernels of any model.
// A pair row of rank 256 sits in card memory as BF16 in the card order (FP8_143: pw_load_row_fp8): per word, element 2j is k = j and element
// 2j + 1 is k = 64 + j in the first 128, the same with 128 added in the second 128 (core full_walk card order). Two
// 128 element loads then convert (even elements to v1, odd to v2) straight into four FP32 vectors, vector q holding
// k = 64q .. 64q + 63 in lane order.
// The dot sums as the host walk does: lane j chains its 4 terms k = j, j + 64, j + 128, j + 192 by FMA, then
// lane_all_add folds dual groups (0 with 1, 2 with 3), the two, then 8, 4, 2, 1 lanes apart: the host's
// (p + p16) + (p32 + p48) and the 16 lane fold, so the sums are equal bit for bit.

#include "banz_lanes.h"

#define PW_RANK 256
#define PW_NONE 3.0e7f  // the id of a lane without a word: above every word id, exact in FP32

typedef struct {
  float64 q0, q1, q2, q3;
} pw_row;

// One BF16 pair row of word column `col` of `t` ([256, words], card order) as four FP32 vectors.
static inline pw_row pw_load_row(tensor t, int col) {
  const float128 lo = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, col, 0, 0, 0}, t));
  const float128 hi = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){128, col, 0, 0, 0}, t));
  const pw_row r = {lo.v1, lo.v2, hi.v1, hi.v2};
  return r;
}

// The FP8 form (PW_FP8, core full_walk Fp8Pairs): a row is 256 FP8_143 codes read as one INT32 [64] load; byte b of
// lane l holds k = 64b + l (the FP8 card order), so byte b of every lane is vector q = b. A code decodes with integer
// and exact FP32 steps, no convert instruction: exponent e and mantissa m go to the FP32 bits of 2^(e - 7)(1 + m/8)
// (exponent field e + 120); e = 0 (below 2^-6) is the subnormal m x 2^-9 = (that - 2^-7) x 2; the sign bit is set
// last, so 0x80 is -0 as fp8_143_value says. Every step is exact and no FP32 value is subnormal. Exponent 15 codes
// are never written (the encoder clips to 0x77). The word's FP32 scale is applied by the caller.
// Planted faults of the simulator check (sim_check.sh, never in a stage build): PW_NEG_CONTROL 1 the 4 terms of a lane
// in reverse order (pw_dot), 2 ties to the higher id (part kernel pw_store), 3 the FP8 subnormal without its x 2.
#if defined(PW_NEG_CONTROL) && PW_NEG_CONTROL == 3
#define PW_SUBNORMAL_SCALE 1.0f
#else
#define PW_SUBNORMAL_SCALE 2.0f
#endif
static inline float64 pw_fp8_f32(uint64 c) {
  const float64 f = (float64)(((c & 0x7Fu) << 20) + (120u << 23));
  const float64 mag = v_f32_sel_less_f32_b(f, 0.015625f, (f - 0.0078125f) * PW_SUBNORMAL_SCALE, f);
  return (float64)((uint64)mag | ((c & 0x80u) << 24));
}

static inline pw_row pw_load_row_fp8(tensor t, int col) {
  const uint64 x = (uint64)v_i32_ld_tnsr_b((int5){0, col, 0, 0, 0}, t);
  const pw_row r = {pw_fp8_f32(x & 0xFFu), pw_fp8_f32((x >> 8) & 0xFFu), pw_fp8_f32((x >> 16) & 0xFFu),
                    pw_fp8_f32(x >> 24)};
  return r;
}

// u . s in the host walk's order; the sum lands in every lane.
static inline float64 pw_dot(pw_row u, pw_row s) {
#if defined(PW_NEG_CONTROL) && PW_NEG_CONTROL == 1  // planted fault 1: the 4 terms of a lane in reverse order
  float64 p = v_f32_mac_b(u.q3, s.q3, (float64)0.0f, 0);
  p = v_f32_mac_b(u.q2, s.q2, p, 0);
  p = v_f32_mac_b(u.q1, s.q1, p, 0);
  p = v_f32_mac_b(u.q0, s.q0, p, 0);
#else
  float64 p = v_f32_mac_b(u.q0, s.q0, (float64)0.0f, 0);
  p = v_f32_mac_b(u.q1, s.q1, p, 0);
  p = v_f32_mac_b(u.q2, s.q2, p, 0);
  p = v_f32_mac_b(u.q3, s.q3, p, 0);
#endif
  return lane_all_add(p);
}

// Largest and smallest over all 64 lanes, in every lane.
static inline float64 pw_all_max(float64 x) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, LANE_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, lane_xor_mask(4u), 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, lane_xor_mask(2u), 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, lane_xor_mask(1u), 0, 0));
}

static inline float64 pw_all_min(float64 x) {
  x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, LANE_SWAP_GRP, 0));
  x = v_f32_min_b(x, v_f32_shuffle_b(x, lane_xor_mask(4u), 0, 0));
  x = v_f32_min_b(x, v_f32_shuffle_b(x, lane_xor_mask(2u), 0, 0));
  return v_f32_min_b(x, v_f32_shuffle_b(x, lane_xor_mask(1u), 0, 0));
}

// A finite score: |x| below infinity (NaN and both infinities are not).
static inline int pw_finite(float x) { return x - x == 0.0f; }

#endif
