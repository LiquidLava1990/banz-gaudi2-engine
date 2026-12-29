// Prompt attention running merge (mode 3), four rows at a time, D = 256: the core form
// (compiled by the core merge build banz_mme_prefill_flash_sink_r4_bf16). Four rows wait together on one reduction instead of each row on its own scalar
// reads and scalar exponential; same operations in the same order per row as the general row path, so the same bytes.
// Rows a group of four does not cover run one at a time (r1_row), in the same numbers.
// The includer defines PF_NEG_INF_F32, PF_EXP2_MIN_F32 and PF_E2_C1 to PF_E2_C5 (the deg 5 exp2 polynomial),
// R4_SEXP2_NEG(x) (scalar 2^x for x <= 0, 1 from 0 up, 0 below 2^-125, NaN kept) and pf_srcp(x) (scalar 1 / x, 0 for
// x <= 0 and infinity), and passes the mode 3 tensors as numbered in main(): 0 tile output, 1 tile top and weight,
// 2 running output, 3 running top and weight, 4 BF16 output, 5 top and weight of finished rows.
#ifndef BANZ_MERGE_ROWS4_H
#define BANZ_MERGE_ROWS4_H

#if !defined(PF_NEG_INF_F32) || !defined(PF_EXP2_MIN_F32) || !defined(PF_E2_C1) || !defined(PF_E2_C5) || \
    !defined(R4_SEXP2_NEG)
#error "banz_merge_rows4.h: define PF_NEG_INF_F32, PF_EXP2_MIN_F32, PF_E2_C1..PF_E2_C5 and R4_SEXP2_NEG first"
#endif

#ifndef R4_EACH
#define R4_EACH(M) M(0) M(1) M(2) M(3)
#endif

// Merge of a key tile into the running output, rows r to r + 3. Each row's numbers sit in their own dual group, so one
// vector holds all four rows and no scalar read is needed: those wait 20 to 27 cycles on the card.
// Without `on` the numbers are zero and memory is not read.
#define R4_ROW(i, t, last, on) (uint64)v_f32_ld_tnsr_partial_b((int5){0, r + i, 0, 0, 0}, t, last, i * 16, 0, (float64)0.0f, on)
#define R4_PACKED(t, last, on) (float64)((R4_ROW(0, t, last, on) | R4_ROW(1, t, last, on)) | (R4_ROW(2, t, last, on) | R4_ROW(3, t, last, on)))
// Element k of each dual group in all its lanes.
#define R4_SPLAT(x, k) v_f32_shuffle_b(x, (uchar256)(unsigned char)(0x80 + k), 0, x)
#define R4_PICK(x, i) v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, i, i, i, i, MkWrA(3, 3, 3, 3), x)

// Per row: factors of the old and the new output, R4_OFF when that output takes no part, and what an output without
// either becomes: zero, the NaN of a row that has one, or R4_SAME for a row that stays as it is.
#define R4_OFF (-1.0f / 0.0f)
#define R4_SAME 1.0f
typedef struct { float64 old, new, other; } R4Plan;

// 2^g for g <= 0 as pf_sexp2_neg() rounds it. Multiply and add are two rounded steps there, so no fused form here.
static inline float64 r4_exp2(float64 g) {
  const int64 n = v_convert_f32_to_i32_b(g, SW_RHNE);
  const float64 f = g - v_convert_i32_to_f32_b(n, SW_RHNE);
  float64 q = f * PF_E2_C5;
  q = q + PF_E2_C4; q = q * f;
  q = q + PF_E2_C3; q = q * f;
  q = q + PF_E2_C2; q = q * f;
  q = q + PF_E2_C1; q = q * f;
  q = q + 1.0f;
  q = (float64)v_i32_add_b((int64)q, v_i32_shl_b(n, 23));
  q = v_f32_sel_less_f32_b(g, PF_EXP2_MIN_F32, (float64)0.0f, q);
  return v_f32_sel_geq_f32_b(g, 0.0f, (float64)1.0f, q);
}

// 1 / x as pf_srcp() rounds it: 0 for x <= 0 and for infinity.
static inline float64 r4_inverse(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  #pragma clang loop unroll(disable)
  for (int step = 0; step < 3; ++step) { float64 z = x * y; z = 1.0f - z; z = y * z; y = y + z; }
  y = v_f32_sel_grt_f32_b(x, 0.0f, y, (float64)0.0f);
  return v_f32_sel_eq_f32_b(x, (float64)(1.0f / 0.0f), (float64)0.0f, y);
}

// first: no old output yet. last: divide by the weight, the output is final; otherwise the merged top score and weight
// are kept for the next tile.
static inline R4Plan r4_plan(int r, int first, int last, uint64 lid) {
  const float64 none = (float64)R4_OFF, low = (float64)PF_NEG_INF_F32, zero = (float64)0.0f, one = (float64)1.0f;
  const float64 tile = R4_PACKED(1, 2, 1), was = R4_PACKED(3, 1, !first);
  const float64 mt = R4_SPLAT(tile, 0), lt = R4_SPLAT(tile, 1), ps = R4_SPLAT(tile, 2), mo = v_f32_sel_eq_i32_b((int64)first, 0, R4_SPLAT(was, 0), low), lo = R4_SPLAT(was, 1);
  float64 nan = v_f32_sel_neq_f32_b(mt, mt, one, zero);
#define R4_NAN(x) nan = v_f32_sel_neq_f32_b(x, x, one, nan);
  R4_NAN(lt) R4_NAN(ps) R4_NAN(mo) R4_NAN(lo)
  float64 sum = mo + lo; sum = sum + mt; sum = sum + lt; sum = sum + ps;
  // Both sides have weight: the lower top score is scaled down to the higher one.
  const float64 e = r4_exp2(v_f32_sel_grt_f32_b(mt, mo, mo - mt, mt - mo));
  float64 fo = v_f32_sel_grt_f32_b(mt, mo, e, one), fn = v_f32_sel_grt_f32_b(mt, mo, one, e);
  float64 top = v_f32_sel_grt_f32_b(mt, mo, mt, mo), weight = lo * fo; { const float64 w = lt * fn; weight = weight + w; }
  // Only one side has weight, or none.
#define R4_ALONE(x, only_new, only_old, neither) x = v_f32_sel_grt_f32_b(lt, 0.0f, v_f32_sel_grt_f32_b(lo, 0.0f, x, only_new), v_f32_sel_grt_f32_b(lo, 0.0f, only_old, neither));
  R4_ALONE(top, mt, mo, low)
  R4_ALONE(weight, lt, lo, zero)
  R4_ALONE(fo, none, one, none)
  R4_ALONE(fn, one, none, none)
  float64 other = zero, scaled_old = fo, scaled_new = fn * ps;
  if (last) {
    const float64 y = r4_inverse(weight);
    scaled_old = scaled_old * y; scaled_new = scaled_new * y;
  } else {  // a first tile has no old row to keep
    const float64 stay = v_f32_sel_eq_i32_b((int64)first, 0, (float64)R4_SAME, zero);
    other = v_f32_sel_grt_f32_b(lt, 0.0f, zero, stay);
    scaled_old = v_f32_sel_grt_f32_b(lt, 0.0f, scaled_old, none);
    top = v_f32_sel_grt_f32_b(lt, 0.0f, top, mo); weight = v_f32_sel_grt_f32_b(lt, 0.0f, weight, lo);
  }
#define R4_IF_NAN(x, y) v_f32_sel_eq_f32_b(nan, one, y, x)
  const R4Plan plan = {R4_IF_NAN(v_f32_sel_eq_f32_b(fo, none, none, scaled_old), none),
                       R4_IF_NAN(v_f32_sel_eq_f32_b(fn, none, none, scaled_new), none), R4_IF_NAN(other, sum)};
  if (!last) {
    const float64 kept = v_f32_sel_eq_u32_b(lid & 15u, 0u, R4_IF_NAN(top, sum), R4_IF_NAN(weight, sum));
#define R4_STAT(i) v_f32_st_tnsr_partial((int5){0, r + i, 0, 0, 0}, 3, kept, 1, i * 16, 0);
    R4_EACH(R4_STAT)
  }
  return plan;
}

// One vector of a merged output row. first: the old output is not read, and use_old is off. keep: rows marked R4_SAME
// stay as they are.
static inline float64 r4_vector(int5 at, float64 fo, float64 fn, float64 other, bool64 use_old, bool64 use_new, int first, int keep) {
  const float64 was = v_f32_ld_tnsr_b(at, 2, 0, other, !first);
  const float64 rest = keep ? v_f32_sel_eq_f32_b(other, (float64)R4_SAME, was, other) : other;
  return v_f32_mac_vb(fn, v_f32_ld_tnsr_b(at, 0), v_f32_mul_vb(was, fo, 0, rest, use_old, 0), 0, use_new, 0);
}

#define R4_FACTORS(i) const float64 fo##i = R4_PICK(p.old, i), fn##i = R4_PICK(p.new, i), ot##i = R4_PICK(p.other, i); \
  const bool64 uo##i = v_f32_cmp_neq_b(fo##i, (float64)R4_OFF), un##i = v_f32_cmp_neq_b(fn##i, (float64)R4_OFF);
#define R4_AT(c, i) ((int5){c, r + i, 0, 0, 0})
#define R4_OUT(c, i, keep) r4_vector(R4_AT(c, i), fo##i, fn##i, ot##i, uo##i, un##i, first, keep)

// The four output rows, kept for the next tile.
static inline void r4_add(int r, int first, R4Plan p) {
  R4_EACH(R4_FACTORS)
#define R4_ACC(i) v_f32_st_tnsr(R4_AT(c, i), 2, R4_OUT(c, i, 1));
  #pragma clang loop unroll(disable)
  for (int c = 0; c < 256; c += 64) { R4_EACH(R4_ACC) }
}

// The four output rows, final and packed to BF16: qpk heads per token.
static inline void r4_finish(int r, int first, R4Plan p, int token, int head, int head0, int qpk) {
  R4_EACH(R4_FACTORS)
  int5 to = {0, head0 + head, token, 0, 0};
#define R4_HALF(c, i) convert_float128_to_bfloat128((float128){R4_OUT(c, i, 0), R4_OUT(c + 64, i, 0)}, SW_LINEAR | SW_RHNE)
#define R4_LAST(i) to[0] = 0; v_bf16_st_tnsr(to, 4, R4_HALF(0, i)); to[0] = 128; v_bf16_st_tnsr(to, 4, R4_HALF(128, i)); \
  if (++head == qpk) { head = 0; ++token; } to[1] = head0 + head; to[2] = token;
  R4_EACH(R4_LAST)
}

// What one launch box of the merge needs: rows of qpk heads a token, the block's first token, its key head, the
// prompt end, reset (first tile), finalize (last tile), head major output and ml written with the output.
typedef struct { int qpk, q_start, kv_h, eff_tq, rst_acc, fin_bf, head_maj, wr_ml; } R4Box;

// One row's inputs: running top and weight (none on the first tile), the tile's top, weight and its new output scale;
// nan when any is NaN. Then the merged top (mn), weight (ln) and the factors of the old (ao) and new (an) output.
typedef struct { float mo, lo, mt, lt, ps, mn, ln, ao, an; int nan_row; } R1Row;

static inline R1Row r1_load(int r, int rst_acc) {
  R1Row w;
  w.mo = rst_acc ? PF_NEG_INF_F32 : s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, 3));
  w.lo = rst_acc ? 0.0f           : s_f32_ld_g(gen_addr((int5){1, r, 0, 0, 0}, 3));
  w.mt = s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, 1));
  w.lt = s_f32_ld_g(gen_addr((int5){1, r, 0, 0, 0}, 1));
  w.ps = s_f32_ld_g(gen_addr((int5){2, r, 0, 0, 0}, 1));
  w.nan_row = ((int)(w.mo != w.mo) + (int)(w.lo != w.lo) + (int)(w.mt != w.mt) +
               (int)(w.lt != w.lt) + (int)(w.ps != w.ps)) != 0 ? 1 : 0;
  return w;
}

static inline R1Row r1_factors(R1Row w) {
  w.mn = PF_NEG_INF_F32; w.ln = 0.0f; w.ao = 0.0f; w.an = 0.0f;
  if (w.nan_row) {
    w.mn = w.mo + w.lo + w.mt + w.lt + w.ps;
    w.ln = w.mn;
  } else if (w.lo > 0.0f && w.lt > 0.0f) {
    const int gt = (w.mt > w.mo) ? 1 : 0;
    w.mn = gt ? w.mt : w.mo;
    const float e = (w.mt == w.mo) ? 1.0f : R4_SEXP2_NEG(gt ? (w.mo - w.mt) : (w.mt - w.mo));
    w.ao = gt ? e : 1.0f;
    w.an = gt ? 1.0f : e;
    w.ln = w.lo * w.ao + w.lt * w.an;
  } else if (w.lo > 0.0f) {
    w.mn = w.mo; w.ln = w.lo; w.ao = 1.0f;
  } else if (w.lt > 0.0f) {
    w.mn = w.mt; w.ln = w.lt; w.an = 1.0f;
  }
  return w;
}

// One tile of 256 columns a row: the loops below run once, kept as the live build compiles them.
#define R1_TILES 1

// A row with both outputs on a middle tile: four straight vectors, then its top and weight.
static inline void r1_steady(int r, R1Row w, uint64 lid) {
  const float van_s = w.an * w.ps;
  int5 cl = {0, r, 0, 0, 0}, cs = {0, r, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < R1_TILES; ++ti) {
    const float64 a0 = v_f32_ld_tnsr_b(cl, 2); const float64 b0 = v_f32_ld_tnsr_b(cl, 0); cl[0] += 64;
    const float64 a1 = v_f32_ld_tnsr_b(cl, 2); const float64 b1 = v_f32_ld_tnsr_b(cl, 0); cl[0] += 64;
    const float64 a2 = v_f32_ld_tnsr_b(cl, 2); const float64 b2 = v_f32_ld_tnsr_b(cl, 0); cl[0] += 64;
    const float64 a3 = v_f32_ld_tnsr_b(cl, 2); const float64 b3 = v_f32_ld_tnsr_b(cl, 0); cl[0] += 64;
    v_f32_st_tnsr(cs, 2, v_f32_mac_b(b0, van_s, a0 * w.ao, 0)); cs[0] += 64;
    v_f32_st_tnsr(cs, 2, v_f32_mac_b(b1, van_s, a1 * w.ao, 0)); cs[0] += 64;
    v_f32_st_tnsr(cs, 2, v_f32_mac_b(b2, van_s, a2 * w.ao, 0)); cs[0] += 64;
    v_f32_st_tnsr(cs, 2, v_f32_mac_b(b3, van_s, a3 * w.ao, 0)); cs[0] += 64;
  }
  v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, 3, v_f32_sel_eq_u32_b(lid, 0u, (float64)w.mn, (float64)w.ln), 1, 0, 0);
}

// One 128 column half of a row: old times vao plus new times van (a NaN row writes its NaN); stored when the row
// stays running, else returned packed to BF16.
static inline bfloat128 r1_half(int r, int cc, R4Box b, R1Row w, float64 vao, float64 van) {
  const float64 zf = (float64)0.0f;
  float64 v0 = zf, v1 = zf;
  #pragma clang loop unroll(disable)
  for (int q = 0; q < 2; ++q) {
    const int cq = cc + (q << 6);
    float64 vq = w.nan_row ? (float64)w.mn : zf;
    if (!w.nan_row && w.lo > 0.0f) {
      vq = v_f32_ld_tnsr_b((int5){cq, r, 0, 0, 0}, 2) * vao;
    }
    if (!w.nan_row && w.lt > 0.0f) {
      vq = v_f32_mac_b(van, v_f32_ld_tnsr_b((int5){cq, r, 0, 0, 0}, 0), vq, 0);
    }
    if (!b.fin_bf) {
      v_f32_st_tnsr((int5){cq, r, 0, 0, 0}, 2, vq);
    } else if (q == 0) {
      v0 = vq;
    } else {
      v1 = vq;
    }
  }
  return convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE);
}

// Every other row: the output by the factors, packed to BF16 at its token and head when finished.
static inline void r1_general(int r, int q_tok, int h, R4Box b, R1Row w, uint64 lid) {
  const bfloat128 zb = (bfloat128)(bf16)0.0f;
  const float inv_ls = b.fin_bf ? pf_srcp(w.ln) : 1.0f;
  const float64 vao  = (float64)(w.ao * inv_ls);
  const float64 van  = (float64)(w.an * w.ps * inv_ls);
  const int c1 = b.head_maj ? q_tok : h;
  const int c2 = b.head_maj ? h : q_tok;
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < R1_TILES; ++ti) {
    const int col = ti << 8;
    bfloat128 b0 = zb, b1 = zb;
    #pragma clang loop unroll(disable)
    for (int p = 0; p < 2; ++p) {
      const bfloat128 bc = r1_half(r, col + (p << 7), b, w, vao, van);
      if (b.fin_bf) { if (p == 0) b0 = bc; else b1 = bc; }
    }
    if (b.fin_bf) {
      v_bf16_st_tnsr((int5){col,       c1, c2, 0, 0}, 4, b0);
      v_bf16_st_tnsr((int5){col + 128, c1, c2, 0, 0}, 4, b1);
    }
  }
  if (!b.fin_bf) {
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, 3, v_f32_sel_eq_u32_b(lid, 0u, (float64)w.mn, (float64)w.ln), 1, 0, 0);
  } else if (b.wr_ml) {
    const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)(w.mn * 0.6931471805599453f), (float64)w.ln);
    v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, 5, ml, 1, 0, 0);
  }
}

// One row: q_tok and h are its token and head (finished rows only). A middle row with no new keys stays as it is.
static inline void r1_row(int r, int q_tok, int h, R4Box b, uint64 lid) {
  R1Row w = r1_load(r, b.rst_acc);
  if (!w.nan_row && w.lt <= 0.0f && !b.rst_acc && !b.fin_bf) return;
  w = r1_factors(w);
  if (!w.nan_row && !b.fin_bf && w.lo > 0.0f && w.lt > 0.0f) {
    r1_steady(r, w, lid);
    return;
  }
  r1_general(r, q_tok, h, b, w, lid);
}

// The merge rows [r, r_en) of one launch box: four at a time where four fit (finished rows token major, without ml
// and inside [0, eff_tq)), else one. ql and qr: token and head of row r inside the query block.
static inline void r4_merge_rows(int r, int r_en, int ql, int qr, R4Box b, uint64 lid) {
  #pragma clang loop unroll(disable)
  for (; r < r_en; ++r) {
    int ql_4 = ql, qr_4 = qr, ql_last = ql;
    #pragma clang loop unroll(disable)
    for (int k = b.fin_bf ? 0 : 4; k < 4; ++k) {  // heads and tokens matter only for finished rows
      ql_last = ql_4;
      if (++qr_4 == b.qpk) { qr_4 = 0; ++ql_4; }
    }
    const int fours = r + 4 <= r_en && (!b.fin_bf || (!b.head_maj && !b.wr_ml && b.q_start + ql >= 0 &&
                                                       b.q_start + ql_last < b.eff_tq));
    if (fours) {
      const R4Plan plan = r4_plan(r, b.rst_acc, b.fin_bf, lid);
      if (b.fin_bf) r4_finish(r, b.rst_acc, plan, b.q_start + ql, qr, b.kv_h * b.qpk, b.qpk);
      else r4_add(r, b.rst_acc, plan);
      r += 3;
      ql = ql_4;
      qr = qr_4;
      continue;
    }
    int q_tok = 0, h = 0;
    if (b.fin_bf) {
      q_tok = b.q_start + ql;
      h     = b.kv_h * b.qpk + qr;
    }
    if (++qr == b.qpk) { qr = 0; ++ql; }
    if (b.fin_bf && (q_tok < 0 || q_tok >= b.eff_tq)) continue;
    r1_row(r, q_tok, h, b, lid);
  }
}

#endif
