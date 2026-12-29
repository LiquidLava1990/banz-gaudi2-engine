// Banz F1 Engine: second pass of the hc_norm kernel (normed row, block grid, FP8 row) on the BF16 block grid.
//
// Included by the hc_norm kernel when HCN_BLOCK_GRID is set. The first pass (collapse, sum of squares,
// 1 / rms) is the kernel's own; it leaves the row in g_hcn_y and the weight in g_hcn_w. Same bytes as hcn_write and
// hcn_write_f8 for rows without an infinity or a NaN.
#ifndef BANZ_HC_NORM_GRID_H
#define BANZ_HC_NORM_GRID_H
#include "banz_block_grid.h"

#define HCN_FORM_OUT 1  // normed BF16 row to `out`
#define HCN_FORM_Q16 2  // its block grid in BF16 to `out_q`
#define HCN_FORM_F8 4   // its block grid as FP8 codes and an FP32 row scale to `out_q`

#define HCN_TRIP 4  // chunks a trip

typedef struct {
  bgrid_vec4 x;  // four normed chunks
  bfloat128 s;   // their folded block scales
} hcn_trip;

// Chunks n and up to the trip's end read as 0; only stores look at the row's length.
static inline void hcn_pad_row(const int n) {
  #pragma clang loop unroll(disable)
  for (int ci = n; (ci & (HCN_TRIP - 1)) != 0; ++ci) {
    g_hcn_y[ci] = (bfloat128)(bf16)0.0f;
    g_hcn_w[ci] = (bfloat128)(bf16)0.0f;
  }
}

static inline bfloat128 hcn_normed(const int ci, const float64 rstd) {
  const float128 y = convert_bfloat128_to_float128(g_hcn_y[ci], 0);
  const float128 w = convert_bfloat128_to_float128(g_hcn_w[ci], 0);
  float128 n;
  n.v1 = w.v1 * (y.v1 * rstd);
  n.v2 = w.v2 * (y.v2 * rstd);
  return convert_float128_to_bfloat128(n, SW_RHNE);
}

static inline bgrid_vec4 hcn_normed4(const int ci, const float64 rstd) {
  return (bgrid_vec4){hcn_normed(ci, rstd), hcn_normed(ci + 1, rstd), hcn_normed(ci + 2, rstd),
                      hcn_normed(ci + 3, rstd)};
}

static inline void hcn_store4(tensor t, const int row, const int ci, const int n, const bgrid_vec4 v) {
  int5 at = {ci << 7, row, 0, 0, 0};
  v_bf16_st_tnsr(at, t, v.a, 0, ci < n);
  at[0] += 128;
  v_bf16_st_tnsr(at, t, v.b, 0, ci + 1 < n);
  at[0] += 128;
  v_bf16_st_tnsr(at, t, v.c, 0, ci + 2 < n);
  at[0] += 128;
  v_bf16_st_tnsr(at, t, v.d, 0, ci + 3 < n);
}

static inline hcn_trip hcn_read4(const int ci, const float64 rstd, const bgrid_luts l) {
  hcn_trip k;
  k.x = hcn_normed4(ci, rstd);
  k.s = bgrid_scales(k.x, l);
  return k;
}

static inline bfloat128 hcn_write4(tensor out, tensor out_q, const int row, const int ci, const int n, const int n_out,
                                   const int form, const hcn_trip k, const bfloat128 top, const bgrid_luts l) {
  hcn_store4(out, row, ci, n_out, k.x);
  if (form == HCN_FORM_OUT) return top;
  const bgrid_vec4 q = bgrid_round4(k.x, k.s, form == HCN_FORM_Q16, l);
  if (form == HCN_FORM_Q16) {
    hcn_store4(out_q, row, ci, n, bgrid_sign4(q, k.x));
    return top;
  }
  const bgrid_vec4 f = bgrid_finite4(q, k.x);
  g_hcn_y[ci] = f.a;
  g_hcn_y[ci + 1] = f.b;
  g_hcn_y[ci + 2] = f.c;
  g_hcn_y[ci + 3] = f.d;
  return bgrid_absmax4(top, f);
}

// One normed row of n chunks; k: its first trip. n_out: the chunks that also go to `out` as BF16 (n or 0). form (a
// constant): HCN_FORM_OUT nothing else, HCN_FORM_Q16 the block grid to `out_q`, HCN_FORM_F8 the block grid to g_hcn_y.
// A trip writes its chunks while it norms and folds the next four; the last trip reads chunk 0 again for nothing, which
// costs less text than a second copy of the body. Returns the largest magnitude of the FP8 form's row.
static inline bfloat128 hcn_grid_row(tensor out, tensor out_q, const int row, const int n, const int n_out,
                                     const int form, const float64 rstd, hcn_trip k, const bgrid_luts l) {
  bfloat128 top = (bfloat128)(bf16)0.0f;
  #pragma clang loop unroll(disable)
  for (int ci = 0; ci < n; ci += HCN_TRIP) {
    const hcn_trip next = hcn_read4(ci + HCN_TRIP < n ? ci + HCN_TRIP : 0, rstd, l);
    top = hcn_write4(out, out_q, row, ci, n, n_out, form, k, top, l);
    k = next;
  }
  return top;
}

static inline void hcn_grid_emit(tensor out_q, const int row, const int n, const bgrid_factor f) {
  int5 at = {0, row, 0, 0, 0};
  int ci = 0;
  #pragma clang loop unroll(disable)
  for (; ci + 4 <= n; ci += 4) {
    const minifloat256 c0 = bgrid_codes(g_hcn_y[ci], g_hcn_y[ci + 1], f);
    const minifloat256 c1 = bgrid_codes(g_hcn_y[ci + 2], g_hcn_y[ci + 3], f);
    v_f8_st_tnsr(at, out_q, c0, 0);
    at[0] += 256;
    v_f8_st_tnsr(at, out_q, c1, 0);
    at[0] += 256;
  }
#ifdef HCN_GRID_FAULT_TAIL
  return;  // planted fault: the chunks after the last whole trip are never written
#endif
  #pragma clang loop unroll(disable)
  for (; ci < n; ci += 2) {
    const minifloat256 c = bgrid_codes(g_hcn_y[ci], g_hcn_y[ci + 1], f);
    v_f8_st_tnsr_partial((int5){ci << 7, row, 0, 0, 0}, out_q, c, (char)(ci + 1 < n ? 255 : 127), 0, 0);
  }
}

static inline float64 hcn_grid_max(const bfloat128 top, const bgrid_luts l) {
  bfloat128 x = bgrid_fold(bgrid_fold(bgrid_fold(bgrid_fold(top, l.x1), l.x2), l.x4), l.x8);
  x = v_bf16_max_b(x, v_bf16_mov_group_b(x, 0xFFFFFFFFu, BGRID_SWAP_GRP, x));
  x = v_bf16_max_b(x, v_bf16_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), x));
  x = v_bf16_max_b(x, v_bf16_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), x));
  return v_convert_bf16_to_f32_all_b(x).v1;
}

// The FP8 plane and the row scale of the grid row left in g_hcn_y. `t` must be a kernel argument.
static inline void hcn_grid_f8(tensor t, const int row, const int n, const float64 row_max, const int rs_col,
                               const int rs_row) {
  const float64 sc = v_f32_max_b(row_max, 1.0e-30f) * (1.0f / 240.0f);
  const bgrid_factor f = bgrid_emit_factor(row_max, tpc_rcp_nonneg_f32(sc));
  v_f8_st_tnsr_partial((int5){rs_col, rs_row, 1, 0, 0}, t, (minifloat256)sc, 3, 0, 0);
  hcn_grid_emit(t, row, n, f);
}

// One row of any launch whose row fits the cache (D is always whole chunks). Flag bits as in the kernel's head:
// 1 `out`, 2 BF16 `out_q`, 3 FP8 `out_q` (wins over bit 2), 5 FP8 `out_f8`.
static inline void hcn_grid_write(tensor out, tensor out_q, tensor out_f8, const int row, const int dim,
                                  const int flags, const float64 rstd, const int rs_col, const int rs_row,
                                  const bgrid_luts l) {
  const int n = dim >> 7, any_f8 = flags & (8 | 32), q16 = (flags & 4) && !(flags & 8);
  int n_out = (flags & 2) ? n : 0;
  hcn_pad_row(n);
  const hcn_trip k = hcn_read4(0, rstd, l);
  if (q16) {
    hcn_grid_row(out, out_q, row, n, n_out, HCN_FORM_Q16, rstd, k, l);
    n_out = 0;
  }
  if (any_f8) {
    const float64 row_max = hcn_grid_max(hcn_grid_row(out, out_q, row, n, n_out, HCN_FORM_F8, rstd, k, l), l);
    if (flags & 32) {
      hcn_grid_f8(out_f8, row, n, row_max, rs_col, rs_row);
    } else {
      hcn_grid_f8(out_q, row, n, row_max, rs_col, rs_row);
    }
  } else if (!q16) {
    hcn_grid_row(out, out_q, row, n, n_out, HCN_FORM_OUT, rstd, k, l);
  }
}

#endif  // BANZ_HC_NORM_GRID_H
