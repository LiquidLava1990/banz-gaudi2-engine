// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: tail pruning of the expert router's picks, in place, behind the router's launch.
//
// The router leaves K picks a row in rank order with weights that add up to route_scale. Per row, with
//   total = w[0] + .. + w[K - 1]          (the row's routed scale, whatever route_scale is)
//   keep  = the smallest n >= min_topk with w[0] + .. + w[n - 1] >= cumprob * total, K when there is none
// the picks from `keep` on are dropped (id -1, weight 0) and the others are scaled by total / (w[0] + .. + w[keep - 1]),
// so the row keeps its routed scale. Every reader of the picks skips a negative id.
// A row is left as it is, byte for byte, when nothing is dropped, when a weight is NaN, infinite or negative, or when the
// weights add up to 0: a bad value reaches the same readers as without this launch.
//
// Tensors (dim 0 fastest):
//   0 topk_ids I32 [K, N]  in, out: router picks, K <= 16
//   1 topk_w   F32 [K, N]  in, out: router weights
// SRFs: cumprob (F32, in (0, 1)), min_topk (I32, from 1). Anything else, or tensors that do not match, writes nothing.
// Index space {N}: one member per row. Weights are read by scalar loads and rows written by vector stores of K lanes, so
// rows that share a cache line can lie on different cores.
#include "banz_dsv4_lanes.h"

#define PR_MAX_K 16
#define PR_MAX_F32 3.4028234663852886e38f

typedef struct {
  float total, kept;  // sum of all weights of the row and of the picks that stay
  int keep;           // picks that stay
} pr_cut;

static inline float pr_weight(tensor topk_w, int k, int row) {
  const int5 at = {k, row, 0, 0, 0};
  return s_f32_ld_g(gen_addr(at, topk_w));
}

// The sum of the row's weights, 0 when one of them is NaN, infinite or negative.
static inline float pr_total(tensor topk_w, int row, int top_k) {
  float total = 0.0f;
  int good = 1;
  for (int k = 0; k < top_k; ++k) {
    const float w = pr_weight(topk_w, k, row);
    if (!(w >= 0.0f)) good = 0;
    total = total + w;
  }
  return good && total <= PR_MAX_F32 ? total : 0.0f;
}

static inline pr_cut pr_cut_row(tensor topk_w, int row, int top_k, float cumprob, int min_topk) {
  pr_cut c;
  c.total = pr_total(topk_w, row, top_k);
  c.kept = 0.0f;
  c.keep = top_k;
  if (!(c.total > 0.0f)) return c;
  const float need = cumprob * c.total;
  for (int k = 0; k < top_k && c.keep == top_k; ++k) {
    c.kept = c.kept + pr_weight(topk_w, k, row);
    if (k + 1 >= min_topk && c.kept >= need) c.keep = k + 1;
  }
  return c;
}

static inline void pr_drop_tail(tensor topk_ids, tensor topk_w, int row, int top_k, pr_cut c) {
  const int5 at = {0, row, 0, 0, 0};
  const int64 lane = (int64)read_lane_id_4b_b();
  const float64 up = dsv4_div(c.total, c.kept);
  const int64 ids = v_i32_sel_less_i32_b(lane, c.keep, v_i32_ld_tnsr_b(at, topk_ids), -1);
  const float64 w = v_f32_sel_less_i32_b(lane, c.keep, v_f32_ld_tnsr_b(at, topk_w) * up, 0.0f);
  v_i32_st_tnsr_partial(at, topk_ids, ids, (char)(top_k - 1), 0, 0);
  v_f32_st_tnsr_partial(at, topk_w, w, (char)(top_k - 1), 0, 0);
}

void main(tensor topk_ids, tensor topk_w, float cumprob, int min_topk) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int top_k = (int)get_dim_size(topk_ids, 0);
  const int rows = (int)get_dim_size(topk_ids, 1);
  if (top_k < 2 || top_k > PR_MAX_K || (int)get_dim_size(topk_w, 0) != top_k || (int)get_dim_size(topk_w, 1) != rows) return;
  if (!(cumprob > 0.0f && cumprob < 1.0f) || min_topk < 1) return;
  for (int row = begin[0]; row < end[0] && row < rows; ++row) {
    const pr_cut c = pr_cut_row(topk_w, row, top_k, cumprob, min_topk);
    if (c.keep < top_k) pr_drop_tail(topk_ids, topk_w, row, top_k, c);
  }
}
