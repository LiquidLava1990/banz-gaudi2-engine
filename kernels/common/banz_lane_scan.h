#ifndef BANZ_LANE_SCAN_H
#define BANZ_LANE_SCAN_H
// Integer sums and running sums over the lanes of an I32 vector, for kernels that count what they keep (any model): over
// all 64 lanes, over the 8 lanes of a group, and lane by lane over the 8 groups. Pure VPU.
#include "banz_lanes.h"

#define LANE_ALL 0xFFFFFFFFu
#define LANE_DGS (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// Shuffle index: each lane reads lane `from` (0 to 7) of its own group where `on`.
static inline uchar256 lane_pick_where(int64 from, int64 on) {
  const int64 group = ((int64)read_lane_id_4b_b() & 8) << 2;
  return (uchar256)(v_i32_sel_neq_i32_b(on, 0, group | from | 0x80, group) * 0x01010101);
}

static inline uchar256 lane_pick(int64 from) { return lane_pick_where(from, 1); }

// Lane by lane over the 8 groups: the sum, in every group.
static inline int64 lane_groups_sum(int64 x) {
  x = x + v_i32_mov_dual_group_all_b(x, LANE_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_i32_mov_dual_group_all_b(x, LANE_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  return x + v_i32_mov_group_b(x, LANE_ALL, LANE_SWAP_GRP, 0);
}

// Sum of the 64 lanes, in every lane.
static inline int64 lane_sum(int64 x) {
  x = lane_groups_sum(x);
  x = x + v_i32_shuffle_b(x, lane_xor_mask(4u), 0, 0);
  x = x + v_i32_shuffle_b(x, lane_xor_mask(2u), 0, 0);
  return x + v_i32_shuffle_b(x, lane_xor_mask(1u), 0, 0);
}

// Inside each group: the sum of the lanes up to and with each lane.
static inline int64 lane_group_scan(int64 s) {
  const int64 in = (int64)read_lane_id_4b_b() & 7;
  s = s + v_i32_shuffle_b(s, lane_pick_where(in - 1, v_i32_sel_geq_i32_b(in, 1, 1, 0)), 0, 0);
  s = s + v_i32_shuffle_b(s, lane_pick_where(in - 2, v_i32_sel_geq_i32_b(in, 2, 1, 0)), 0, 0);
  return s + v_i32_shuffle_b(s, lane_pick_where(in - 4, v_i32_sel_geq_i32_b(in, 4, 1, 0)), 0, 0);
}

// Lane by lane over the groups: s and the sum of the groups before each group.
static inline int64 lane_groups_onto(int64 s, int64 x) {
  s = s + v_i32_mov_group_b(x, LANE_ALL, SW_GROUP1_EN | LANE_DGS, 0);
  int64 dual = x + v_i32_mov_group_b(x, LANE_ALL, LANE_SWAP_GRP, 0);
  dual = v_i32_mov_dual_group_all_b(dual, LANE_ALL, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), 0);
  dual = dual + v_i32_mov_dual_group_all_b(dual, LANE_ALL, 0, 0, 1, 2, MkWrA(0, 3, 3, 3), 0);
  dual = dual + v_i32_mov_dual_group_all_b(dual, LANE_ALL, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), 0);
  return s + dual;
}

// Sum of the lanes before each lane.
static inline int64 lane_before(int64 x) {
  const int64 s = lane_group_scan(x);
  return lane_groups_onto(s, v_i32_shuffle_b(s, lane_pick(7), 0, 0)) - x;
}

#endif
