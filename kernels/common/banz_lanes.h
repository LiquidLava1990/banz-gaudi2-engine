#ifndef BANZ_LANES_H
#define BANZ_LANES_H
// Lane helpers for kernels of any model: butterfly sums over each 16-lane dual group or over all 64 lanes; the result
// lands in every lane. Same join order as the older model-named lane header, so a kernel that moves here keeps its
// bytes. Pure VPU: no SFU LUT, no .rodata.

#include "tpc_math_safe.h"

#define LANE_SWAP_GRP                                                                    \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

// Shuffle mask: every lane reads the lane whose index differs in `bit` inside its 8-lane group.
static inline uchar256 lane_xor_mask(unsigned int bit) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 sel = 0x80u | ((lid & 8u) << 2u) | ((lid & 7u) ^ bit);
  return (uchar256)(sel * 0x01010101u);
}

// Sum inside each dual group: the two groups, then lanes 4, 2 and 1 apart.
static inline float64 lane_dg_add(float64 x) {
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, LANE_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, lane_xor_mask(4u), 0, 0);
  x = x + v_f32_shuffle_b(x, lane_xor_mask(2u), 0, 0);
  return x + v_f32_shuffle_b(x, lane_xor_mask(1u), 0, 0);
}

// Sum over all 64 lanes: dual groups (0 with 1) and (2 with 3), then the two results, then lane_dg_add.
static inline float64 lane_all_add(float64 x) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  return lane_dg_add(x);
}

#endif
