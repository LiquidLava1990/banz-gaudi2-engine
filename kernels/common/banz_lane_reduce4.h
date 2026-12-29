// SPDX-License-Identifier: Apache-2.0
// Maximum or sum over the 64 lanes of 4 FP32 vectors in one pass: dual group i of the result holds that of vector i
// in every lane. Shared by the common gather attention (banz_attn_gather_block.h) and the bitmask softmax
// (banz_mme_dsa_softmax_bf16.c, 4 heads a pass).
//
// Order of the joins for vector i: dual groups (0 with 2) and (1 with 3), then the two results, then the two groups of
// a dual group, then lanes 4, 2 and 1 apart inside a group. A caller that needs the order "(0 with 1) and (2 with 3)
// first" swaps dual groups 1 and 2 of each input with blr4_swap_dg12.
//
// m4, m2, m1: shuffle indices that exchange lanes 4, 2 and 1 apart inside each group.
#ifndef BANZ_LANE_REDUCE4_H
#define BANZ_LANE_REDUCE4_H

#define BLR4_SWAP_GRP                                                                          \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline float64 blr4_join(const float64 a, const float64 b, const int want_max) {
  return want_max ? v_f32_max_b(a, b) : a + b;
}

static inline float64 blr4_reduce4(const float256 s, const uchar256 m4, const uchar256 m2, const uchar256 m1,
                                   const int want_max) {
  const float64 p01 = blr4_join(v_f32_mov_dual_group_all_b(s.v2, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s.v1),
                                v_f32_mov_dual_group_all_b(s.v1, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s.v2),
                                want_max);
  const float64 p23 = blr4_join(v_f32_mov_dual_group_all_b(s.v4, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s.v3),
                                v_f32_mov_dual_group_all_b(s.v3, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s.v4),
                                want_max);
  float64 u = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  u         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u);
  float64 w = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  w         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w);
  float64 x = blr4_join(u, w, want_max);
  x = blr4_join(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, BLR4_SWAP_GRP, 0), want_max);
  x = blr4_join(x, v_f32_shuffle_b(x, m4, 0, 0), want_max);
  x = blr4_join(x, v_f32_shuffle_b(x, m2, 0, 0), want_max);
  return blr4_join(x, v_f32_shuffle_b(x, m1, 0, 0), want_max);
}

// Dual groups 1 and 2 of x exchanged.
static inline float64 blr4_swap_dg12(const float64 x) {
  return v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 0, 2, 1, 3, MkWrA(3, 3, 3, 3), 0);
}

// Dual group DG (a constant) of X in every dual group.
#define BLR4_BCAST_DG(X, DG) \
  v_f32_mov_dual_group_all_b((X), 0xFFFFFFFFu, (DG), (DG), (DG), (DG), MkWrA(3, 3, 3, 3), 0)

#endif  // BANZ_LANE_REDUCE4_H
