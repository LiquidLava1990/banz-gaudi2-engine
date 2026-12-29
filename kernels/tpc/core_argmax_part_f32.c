// SPDX-License-Identifier: Apache-2.0
// FP32 argmax partials of one vocabulary shard. NaNs never win, their location is diagnostic only.
//
// Each member scans one contiguous part of its row's shard and writes, at slot (part_offset + p):
//   maxima  the largest non-NaN logit of the part, -inf when it has none,
//   indices the global id (vocab_offset + local) of that logit's first occurrence. Both infinities qualify and signed
//           zeros tie. An empty or all-NaN part has no winner and writes INT32_MAX,
//   nan_idx the first NaN id of the part or INT32_MAX.
// core_argmax_finish_i32 merges the slots of a row: the lowest id of the largest value, 0 when no slot has a winner.
// Deploy the two together. With several ranks each writes its P parts at part_offset = rank * P of one [1, PT, R]
// buffer, and one finish with parts = PT after the exchange gives the global greedy token.
//
// Tensors (dim 0 fastest):
//   0 logits  F32 [V, R]       this rank's shard (ids vocab_offset .. vocab_offset + V - 1)
//   1 maxima  F32 [1, PT, R]   PT >= part_offset + P. Slots outside [0, PT) of any of the three are never written
//   2 indices I32 [1, PT, R]
//   3 nan_idx I32 [1, PT, R]
// SRFs: parts (P), part_offset, vocab_offset
// Index space: {P, R}. Ids ride in FP32 lanes, exact below 2^24.
#include "../common/banz_lanes.h"

#define AP_NONE 3.0e7f  // the id of a lane without a candidate: above every vocabulary id, exact in FP32

// Butterfly reduction over all 64 lanes. The result lands in every lane.
#define AP_ALL_REDUCE(name, OP)                                                                \
  static inline float64 name(float64 x) {                                                      \
    x = OP(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));   \
    x = OP(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));   \
    x = OP(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, LANE_SWAP_GRP, 0));                            \
    x = OP(x, v_f32_shuffle_b(x, lane_xor_mask(4u), 0, 0));                                    \
    x = OP(x, v_f32_shuffle_b(x, lane_xor_mask(2u), 0, 0));                                    \
    return OP(x, v_f32_shuffle_b(x, lane_xor_mask(1u), 0, 0));                                 \
  }
AP_ALL_REDUCE(ap_all_max, v_f32_max_b)
AP_ALL_REDUCE(ap_all_min, v_f32_min_b)

typedef struct {
  float64 best, best_id, nan_id;
} ap_lanes;

// Per lane: the largest non-NaN logit with its first id, and the first NaN id. A NaN leaves the lane unseeded, so a
// later -inf still names its own id. Lanes at or past `last` hold no entry of this part and change nothing.
static inline ap_lanes ap_scan(tensor logits, int row, int first, int last, float id0) {
  const float64 minus_inf = (float64)(uint64)0xFF800000u;
  const float64 lane = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE);
  ap_lanes a = {minus_inf, AP_NONE, AP_NONE};
  for (int col = first; col < last; col += 64) {
    const int5 at = {col, row, 0, 0, 0};
    const float64 local = lane + (float)col;
    const float64 raw = v_f32_sel_less_f32_b(local, (float)last, v_f32_ld_tnsr_b(at, logits), 0.0f);
    const float64 valid_id = v_f32_sel_less_f32_b(local, (float)last, local + id0, AP_NONE);
    const float64 id = v_f32_sel_eq_f32_b(raw, raw, valid_id, AP_NONE);
    const float64 x = v_f32_sel_less_f32_b(local, (float)last, v_f32_sel_eq_f32_b(raw, raw, raw, minus_inf),
                                           minus_inf);
    const float64 larger = v_f32_sel_grt_f32_b(x, a.best, id, a.best_id);
    a.best_id = v_f32_sel_eq_f32_b(a.best_id, AP_NONE, id, larger);
    a.best = v_f32_max_b(a.best, x);
    a.nan_id = v_f32_min_b(a.nan_id, v_f32_sel_eq_f32_b(raw, raw, AP_NONE, valid_id));
  }
  return a;
}

// A lane id as an INT32 result: AP_NONE becomes INT32_MAX, which the finish kernel skips.
static inline int64 ap_index(float64 id) {
  const int64 i = v_convert_f32_to_i32_b(id, SW_RHNE);
  return (int64)v_u32_sel_geq_i32_b(i, 30000000, (uint64)0x7FFFFFFFu, (uint64)i);
}

static inline int ap_min(int a, int b) { return a < b ? a : b; }

void main(tensor logits, tensor maxima, tensor indices, tensor nan_idx, int parts, int part_offset,
          int vocab_offset) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int vocab = get_dim_size(logits, 0);
  const int slots = ap_min(get_dim_size(maxima, 1), ap_min(get_dim_size(indices, 1), get_dim_size(nan_idx, 1)));
  const int out_rows = ap_min(get_dim_size(maxima, 2), ap_min(get_dim_size(indices, 2), get_dim_size(nan_idx, 2)));
  const int rows = ap_min(get_dim_size(logits, 1), out_rows);
  const int p_count = parts < 1 ? 1 : parts;
  const int span = (((vocab + p_count - 1) / p_count) + 63) / 64 * 64;
  for (int row = begin[1]; row < end[1] && row < rows; ++row) {
    for (int p = begin[0]; p < end[0] && p < p_count; ++p) {
      const int slot = part_offset + p;
      if (slot < 0 || slot >= slots) continue;
      const int first = p * span;
      const int last = first + span < vocab ? first + span : vocab;
      const ap_lanes a = ap_scan(logits, row, first, last, (float)vocab_offset);
      const float64 m = ap_all_max(a.best);
      const float64 id = ap_all_min(v_f32_sel_eq_f32_b(a.best, m, a.best_id, AP_NONE));
      const int5 at = {0, slot, row, 0, 0};
      v_f32_st_tnsr_partial(at, maxima, m, 0, 0, 0);
      v_i32_st_tnsr_partial(at, indices, ap_index(id), 0, 0, 0);
      v_i32_st_tnsr_partial(at, nan_idx, ap_index(ap_all_min(a.nan_id)), 0, 0, 0);
    }
  }
}
