// Fused CompactMoE mid (mode 6 of `banz_moe_mme_ops_bf16.c`) row body with its loads issued ahead.
//
// The live row body walks 9 chunks of 256 columns at width 2304 and loads each vector a few bundles before the
// math that reads it: about 4 exposed global-memory rounds a chunk, 36 a row (in-order stall model on the
// tpc-clang listing). On the card a 3-row TPC box takes about 34 us per layer (trace, rank 0) against 22,230
// simulator bundles (13.5 us at 1.65 GHz).
//
// tpc-clang 1.24.2 places every tensor load about 4 bundles before its first use whatever the source order, and a
// value carried across a plain loop turn needs a register copy that it places right after the load (the copy then
// waits for memory). moe_mid_ahead_row therefore keeps two 128-column half buffers and refills each with
// predicated loads whose income is a finished output of the math that last read the buffer: the refill cannot
// move above that math, reuses its registers (no copy, no spill) and flies during the other half's math and the
// loop turn. About 9 exposed rounds a row. moe_mid_inline_row is the card proof's control: the same half math and
// bundle count, each trip loading its own halves (about 27 rounds a row).
//
// Every element sees the same operations in the same order as the live body; the Q32 pass takes the running
// abs-max over even and odd vectors and then merges them, the same value because max is exact and the sanitized
// values hold no NaN. Loads past the row's last half are predicated off, so the bytes read equal the live body's.
// Proof: TPC simulator A/B, every output byte (midsim/test_cm_mid, 12 cases, exact, hash1 and hash2).
//
// Needs, defined before the include: g_vlm_buf, moe_sanitize_bf16 (banz_moe_mme_ops_bf16.c),
// TPC_SIGMOID_F32_QUAD (tpc_math_safe.h), dsv4_q32_chunk (banz_dsv4_lanes.h).
#ifndef BANZ_MOE_MID_AHEAD_H
#define BANZ_MOE_MID_AHEAD_H

// One 128-column half: gate values (column col), up values (column width + col) and their column scales.
typedef struct {
  bfloat128 g, u;
  float64 cg0, cg1, cu0, cu1;
} MidHalf;

// Finished outputs of one half: the BF16 result (also stored to VLM) and its two FP32 products.
typedef struct {
  bfloat128 q;
  float64 p0, p1;
} MidHalfOut;

// Loads half `h` when `on`. Each load takes a finished output of the previous half's math as its income (the
// value kept when the load is predicated off, past the row's last half, never read). That makes the load wait,
// in the compiler's schedule only, for that math to end; the hardware does not wait on an income.
static inline MidHalf moe_mid_load_half(tensor gu, tensor cs, int m, int e, int width, int h, bool on,
                                        MidHalfOut after) {
  const int col = h << 7;
  MidHalf r;
  r.g   = v_bf16_ld_tnsr_b((int5){col, m, 0, 0, 0}, gu, SW_L0CS, after.q, on, 0);
  r.cg0 = v_f32_ld_tnsr_b((int5){col, e, 0, 0, 0}, cs, 0, after.p0, on, 0);
  r.cg1 = v_f32_ld_tnsr_b((int5){col + 64, e, 0, 0, 0}, cs, 0, after.p1, on, 0);
  r.u   = v_bf16_ld_tnsr_b((int5){width + col, m, 0, 0, 0}, gu, SW_L0CS, after.q, on, 0);
  r.cu0 = v_f32_ld_tnsr_b((int5){width + col, e, 0, 0, 0}, cs, 0, after.p0, on, 0);
  r.cu1 = v_f32_ld_tnsr_b((int5){width + col + 64, e, 0, 0, 0}, cs, 0, after.p1, on, 0);
  return r;
}

// (x * column scale) * row scale for 128 BF16 values, rounded to BF16 (RHNE) and widened back to FP32.
static inline float128 moe_mid_rescale(bfloat128 raw, float64 c_lo, float64 c_hi, float xs) {
  const float128 l   = convert_bfloat128_to_float128(raw, SW_LINEAR);
  const bfloat128 rs = convert_float128_to_bfloat128(
      (float128){v_f32_mul_b(l.v1 * c_lo, xs), v_f32_mul_b(l.v2 * c_hi, xs)}, SW_LINEAR | SW_RHNE);
  return convert_bfloat128_to_float128(rs, 0);
}

// One half into g_vlm_buf[h]: gate rescaled, clamped to limit, SiLU; up rescaled, clamped to +-limit; then
// silu * up * route_w rounded to BF16 (RHNE). The SiLU quad gets the two gate vectors twice; the copies'
// outputs are unused and dropped. `clamp` is a constant after inlining (no branch).
static inline MidHalfOut moe_mid_half_math(const MidHalf in, int h, float xs, float w, float limit,
                                           float neg_lim, int clamp) {
  float128 g = moe_mid_rescale(in.g, in.cg0, in.cg1, xs);
  float128 u = moe_mid_rescale(in.u, in.cu0, in.cu1, xs);
  if (clamp) {
    g.v1 = v_f32_min_b(g.v1, limit);
    g.v2 = v_f32_min_b(g.v2, limit);
    u.v1 = v_f32_min_b(v_f32_max_b(u.v1, neg_lim), limit);
    u.v2 = v_f32_min_b(v_f32_max_b(u.v2, neg_lim), limit);
  }
  float64 s0, s1, unused0, unused1;
  TPC_SIGMOID_F32_QUAD(g.v1, g.v2, g.v1, g.v2, s0, s1, unused0, unused1);
  (void)unused0;
  (void)unused1;
  MidHalfOut out;
  out.p0       = v_f32_mul_b((g.v1 * s0) * u.v1, w);
  out.p1       = v_f32_mul_b((g.v2 * s1) * u.v2, w);
  out.q        = convert_float128_to_bfloat128((float128){out.p0, out.p1}, SW_RHNE);
  g_vlm_buf[h] = out.q;
  return out;
}

// UE8M0 Q32 fake-quant of one VLM vector in place (sanitized), returning |q|.
static inline bfloat128 moe_mid_q32_vec(int vi) {
  const float128 h  = convert_bfloat128_to_float128(g_vlm_buf[vi], 0);
  const bfloat128 q = moe_sanitize_bf16(convert_float128_to_bfloat128(dsv4_q32_chunk(h), SW_RHNE));
  g_vlm_buf[vi] = q;
  return v_bf16_abs_b(q);
}

// Q32 pass over `chunks128` (even) VLM vectors, two independent vectors a trip; returns the row's abs-max.
static inline bfloat128 moe_mid_q32_pass(int chunks128) {
  bfloat128 vmax_even = (bfloat128)(bf16)0.0f;
  bfloat128 vmax_odd  = (bfloat128)(bf16)0.0f;
  #pragma clang loop unroll(disable)
  for (int vi = 0; vi < chunks128; vi += 2) {
    vmax_even = v_bf16_max_b(vmax_even, moe_mid_q32_vec(vi));
    vmax_odd  = v_bf16_max_b(vmax_odd, moe_mid_q32_vec(vi + 1));
  }
  return v_bf16_max_b(vmax_even, vmax_odd);
}

// One fused-mid row, two half buffers a and b. Trip h does half h from a, refills a with half h + 2, does half
// h + 1 from b, refills b with half h + 3. A refill is ordered after the math that last read its buffer (load
// income), so it reuses the buffer's registers without a copy and stays in flight during the other buffer's
// math and the loop turn (tpc-clang never moves a load across the loop turn, web GW_TPC_SCHED_TRIP_HEAD).
// Loads past the row's last half are predicated off: the same bytes as the live body. Then the Q32 pass.
// Returns the abs-max for moe_f8_emit_vlm_row.
static inline bfloat128 moe_mid_ahead_row(tensor gu, tensor cs, int m, int e, float xs, float w, int width,
                                          float limit, float neg_lim, int clamp) {
  const int halves        = (width >> 8) << 1;
  const MidHalfOut zero   = {(bfloat128)(bf16)0.0f, (float64)0.0f, (float64)0.0f};
  MidHalf a = moe_mid_load_half(gu, cs, m, e, width, 0, halves > 0, zero);
  MidHalf b = moe_mid_load_half(gu, cs, m, e, width, 1, halves > 0, zero);
  #pragma clang loop unroll(disable)
  for (int h = 0; h < halves; h += 2) {
    const MidHalfOut oa = moe_mid_half_math(a, h, xs, w, limit, neg_lim, clamp);
    a = moe_mid_load_half(gu, cs, m, e, width, s_i32_min(h + 2, halves - 2), h + 2 < halves, oa);
    const MidHalfOut ob = moe_mid_half_math(b, h + 1, xs, w, limit, neg_lim, clamp);
    b = moe_mid_load_half(gu, cs, m, e, width, s_i32_min(h + 3, halves - 1), h + 3 < halves, ob);
  }
  return moe_mid_q32_pass(halves);
}

// Control body for the card proof: the same loads, half math and Q32 pass as moe_mid_ahead_row, but each trip
// loads its own two halves, so the compiler places every load a few bundles before its use (about four
// exposed memory rounds a trip, like the live body, with the ahead body's bundle count).
static inline bfloat128 moe_mid_inline_row(tensor gu, tensor cs, int m, int e, float xs, float w, int width,
                                           float limit, float neg_lim, int clamp) {
  const int halves      = (width >> 8) << 1;
  const MidHalfOut zero = {(bfloat128)(bf16)0.0f, (float64)0.0f, (float64)0.0f};
  #pragma clang loop unroll(disable)
  for (int h = 0; h < halves; h += 2) {
    const MidHalf a = moe_mid_load_half(gu, cs, m, e, width, h, 1, zero);
    const MidHalf b = moe_mid_load_half(gu, cs, m, e, width, h + 1, 1, zero);
    moe_mid_half_math(a, h, xs, w, limit, neg_lim, clamp);
    moe_mid_half_math(b, h + 1, xs, w, limit, neg_lim, clamp);
  }
  return moe_mid_q32_pass(halves);
}

// The row body the build selects: BANZ_MOE_MID_AHEAD 1 = loads one trip ahead, 2 = the control.
#if BANZ_MOE_MID_AHEAD == 2
#define moe_mid_row moe_mid_inline_row
#else
#define moe_mid_row moe_mid_ahead_row
#endif

#endif  // BANZ_MOE_MID_AHEAD_H
