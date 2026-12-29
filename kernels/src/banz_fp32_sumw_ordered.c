// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: exact rank order FP32 sum over W = 2 to 8 ranks (one kernel for every card count).
//
// Computes strict left to right FP32 IEEE-754 RNE summation:
//   out[i] = (...((r0[i] + r1[i]) + r2[i]) + ...) + r[W-1][i]
// so the result does not depend on which rank's data arrived first. At W = 4 it is byte for byte
// banz_fp32_sum4_ordered.c (the same three v_f32_add_b in the same order).
//
// Properties:
//   - Race-free in place `out == r[local_rank]`: every rank vector of a 64 element tile is loaded before the tile's
//     store (the adds use only loaded values; the store is last).
//   - Sequential `v_f32_add_b`, so no tree reassociation.
//   - Unused tensors r[W..7] are never queried or loaded (they may point at a dummy one element tensor).
//   - Pure VPU: no SFU LUTs, no static VLM, no `.rodata`.
//   - Streaming `SW_L0CS` on aligned 64 wide full loads only, none on stores; explicit 0 element offset on the
//     `*_partial` tail loads and stores for any n.
//
// Tensors (1-D F32, dim 0 fastest):
//   0..7 r0..r7  F32 [n] (r[W..7] unread)
//   8    out     F32 [n]
// SRF:
//   0 n  int >= 1 (element count)
//   1 w  int in [2, 8] (ranks summed, in rank order)
// Index space:
//   {ceil(n / 64)}: each member processes 64 FP32 elements (1 float64 vector).
//
// Bad arguments (n < 1, w outside 2..8, a tensor shorter than n) make the kernel return without a store; the host
// refuses them first and names them (engine/src/core/exchange_chain.cpp check_fp32 and fp32_sum_params).

#define SW_DIM0(T) ((int)get_dim_size((T), 0))

// Planted control for the simulator check only: adds the ranks as two halves, ((r0 + r1) + (r2 + r3)), never built
// for a card.
#ifdef SUMW_NEG_CONTROL
#define SW_JOIN(s, v1, v2, v3) v_f32_add_b(v_f32_add_b((s), (v1)), v_f32_add_b((v2), (v3)))
#else
#define SW_JOIN(s, v1, v2, v3) v_f32_add_b(v_f32_add_b(v_f32_add_b((s), (v1)), (v2)), (v3))
#endif

typedef struct {
  tensor r0, r1, r2, r3, r4, r5, r6, r7;
} SwRanks;

// One full 64 element tile: ranks 0..w-1 loaded and added in rank order.
static inline float64 sw_full(SwRanks t, int5 at, int w) {
  const float64 v0 = v_f32_ld_tnsr_b(at, t.r0, SW_L0CS);
  const float64 v1 = v_f32_ld_tnsr_b(at, t.r1, SW_L0CS);
  if (w == 2) return v_f32_add_b(v0, v1);
  const float64 v2 = v_f32_ld_tnsr_b(at, t.r2, SW_L0CS);
  if (w == 3) return v_f32_add_b(v_f32_add_b(v0, v1), v2);
  const float64 v3 = v_f32_ld_tnsr_b(at, t.r3, SW_L0CS);
  float64 s = SW_JOIN(v0, v1, v2, v3);
  if (w > 4) s = v_f32_add_b(s, v_f32_ld_tnsr_b(at, t.r4, SW_L0CS));
  if (w > 5) s = v_f32_add_b(s, v_f32_ld_tnsr_b(at, t.r5, SW_L0CS));
  if (w > 6) s = v_f32_add_b(s, v_f32_ld_tnsr_b(at, t.r6, SW_L0CS));
  if (w > 7) s = v_f32_add_b(s, v_f32_ld_tnsr_b(at, t.r7, SW_L0CS));
  return s;
}

static inline float64 sw_tail(SwRanks t, int5 at, int w, char last) {
  const float64 v0 = v_f32_ld_tnsr_partial_b(at, t.r0, last, 0);
  const float64 v1 = v_f32_ld_tnsr_partial_b(at, t.r1, last, 0);
  if (w == 2) return v_f32_add_b(v0, v1);
  const float64 v2 = v_f32_ld_tnsr_partial_b(at, t.r2, last, 0);
  if (w == 3) return v_f32_add_b(v_f32_add_b(v0, v1), v2);
  const float64 v3 = v_f32_ld_tnsr_partial_b(at, t.r3, last, 0);
  float64 s = SW_JOIN(v0, v1, v2, v3);
  if (w > 4) s = v_f32_add_b(s, v_f32_ld_tnsr_partial_b(at, t.r4, last, 0));
  if (w > 5) s = v_f32_add_b(s, v_f32_ld_tnsr_partial_b(at, t.r5, last, 0));
  if (w > 6) s = v_f32_add_b(s, v_f32_ld_tnsr_partial_b(at, t.r6, last, 0));
  if (w > 7) s = v_f32_add_b(s, v_f32_ld_tnsr_partial_b(at, t.r7, last, 0));
  return s;
}

// Every active tensor holds n elements; unused ones are not queried.
static inline int sw_bounds_ok(SwRanks t, tensor out, int n, int w) {
  int ok = SW_DIM0(t.r0) >= n && SW_DIM0(t.r1) >= n && SW_DIM0(out) >= n;
  if (w > 2) ok = ok && SW_DIM0(t.r2) >= n;
  if (w > 3) ok = ok && SW_DIM0(t.r3) >= n;
  if (w > 4) ok = ok && SW_DIM0(t.r4) >= n;
  if (w > 5) ok = ok && SW_DIM0(t.r5) >= n;
  if (w > 6) ok = ok && SW_DIM0(t.r6) >= n;
  if (w > 7) ok = ok && SW_DIM0(t.r7) >= n;
  return ok;
}

void main(tensor r0, tensor r1, tensor r2, tensor r3, tensor r4, tensor r5, tensor r6, tensor r7, tensor out, int n,
          int w) {
  const SwRanks t = {r0, r1, r2, r3, r4, r5, r6, r7};
  if (n <= 0 || w < 2 || w > 8 || !sw_bounds_ok(t, out, n, w)) return;
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int total_tiles = (int)(((unsigned int)n + 63u) >> 6u);
  const int full_tiles = n >> 6;
  const int t_end = s_i32_min(end[0], total_tiles);
  const int fast_end = s_i32_min(t_end, full_tiles);
  int tile = s_i32_max(begin[0], 0);
  #pragma clang loop unroll(disable)
  for (; tile < fast_end; ++tile) {
    const int5 at = {tile << 6, 0, 0, 0, 0};
    v_f32_st_tnsr(at, out, sw_full(t, at, w), 0);
  }
  if (tile < t_end) {
    const int col = tile << 6;
    const int valid = s_i32_min(64, n - col);
    if (valid > 0) {
      const int5 at = {col, 0, 0, 0, 0};
      v_f32_st_tnsr_partial(at, out, sw_tail(t, at, w, (char)(valid - 1)), (char)(valid - 1), 0);
    }
  }
}
