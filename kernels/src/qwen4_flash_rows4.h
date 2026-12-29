// Qwen4 prompt attention: softmax (mode 2), four rows at a time. A row alone ends with a reduction that waits on itself
// about 12 times; here four rows wait together. Same operations in the same order per row, so the same bytes.
// Included by qwen4_flash_v3_h8_deg2.c when QWEN4_FLASH_ROWS4 is defined. Tensor numbers are the ones of main().
#ifndef QWEN4_FLASH_ROWS4_H
#define QWEN4_FLASH_ROWS4_H

#define R4_EACH(M) M(0) M(1) M(2) M(3)

typedef struct { uchar256 m4, m2, m1; } R4Swaps;

// Kept in local memory: held in registers, the compiler moves each row's reduction next to its use and the rows wait one by one.
__local__ float64 g_r4_neg[4], g_r4_sum[4];

// Highest score of each row over [0, keys), scaled, in every lane.
#define R4_LOAD_MAX(i) { const float64 s = v_f32_ld_tnsr_b(at##i, 0); at##i[0] += 64; top##i = v_f32_max_b(top##i, s); }
#define R4_START(i) int5 at##i = {0, r + i, 0, 0, 0}; float64 top##i = (float64)PF_MASK_SENT;
#define R4_NEG_MAX(i) \
  g_r4_neg[i] = (float64)0.0f - pf_red(v_f32_max_b(top##i * row_sc, (float64)PF_NEG_INF_F32), 0, sw.m4, sw.m2, sw.m1);

// One row of 2^(score - max): four sums by position, packed BF16 out. Returns the sums added in the live order.
static inline float64 r4_exp_row(int r, int keys, float row_sc, float64 neg_m) {
  float64 sm0 = (float64)0.0f, sm1 = (float64)0.0f, sm2 = (float64)0.0f, sm3 = (float64)0.0f;
  int5 ci = {0, r, 0, 0, 0}, co = {0, r, 0, 0, 0};
#define R4_LD(i) s##i = v_f32_ld_tnsr_b(ci, 0); ci[0] += 64;
#define R4_DECL(i) float64 s##i;
#define R4_ARG(i) const float64 d##i = v_f32_max_b(v_f32_mac_b(s##i, row_sc, neg_m, 0), -124.0f);
#define R4_INT(i) const int64 n##i = v_convert_f32_to_i32_b(d##i, SW_RHNE);
#define R4_FRC(i) const float64 f##i = d##i - v_convert_i32_to_f32_b(n##i, SW_RHNE);
#define R4_P1(i) float64 p##i = v_f32_mac_b(f##i, PF_E2_C2, (float64)PF_E2_C1, 0);
#define R4_P0(i) p##i = v_f32_mac_b(p##i, f##i, (float64)1.0f, 0);
#define R4_EXP(i) const float64 e##i = (float64)v_i32_add_b((int64)p##i, v_i32_shl_b(n##i, 23));
#define R4_SUM(i) sm##i = sm##i + e##i;
  R4_EACH(R4_DECL)
  R4_EACH(R4_LD)
  #pragma clang loop unroll(disable)
  for (int c = 0; c < keys; c += 256) {
    R4_EACH(R4_ARG)
    ci[0] = s_i32_min(ci[0], keys - 256);
    R4_EACH(R4_LD)
    R4_EACH(R4_INT) R4_EACH(R4_FRC) R4_EACH(R4_P1) R4_EACH(R4_P0) R4_EACH(R4_EXP) R4_EACH(R4_SUM)
    v_bf16_st_tnsr(co, 3, convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE)); co[0] += 128;
    v_bf16_st_tnsr(co, 3, convert_float128_to_bfloat128((float128){e2, e3}, SW_LINEAR | SW_RHNE)); co[0] += 128;
  }
  return (sm0 + sm1) + (sm2 + sm3);
}

// Softmax of rows r to r + 3 with every key visible. keys is a multiple of 256.
static inline void r4_softmax(int r, int keys, float row_sc, uint64 lid, R4Swaps sw) {
  R4_EACH(R4_START)
  #pragma clang loop unroll(disable)
  for (int c = 0; c < keys; c += 64) { R4_EACH(R4_LOAD_MAX) }
  R4_EACH(R4_NEG_MAX)
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 4; ++i) g_r4_sum[i] = r4_exp_row(r + i, keys, row_sc, g_r4_neg[i]);
#define R4_TOTAL(i) const float64 total##i = pf_red(g_r4_sum[i], 1, sw.m4, sw.m2, sw.m1);
#define R4_STATS(i) { float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)0.0f - g_r4_neg[i], (float64)1.0f); \
    ml = v_f32_sel_eq_u32_b(lid, 1u, total##i, ml); v_f32_st_tnsr_partial((int5){0, r + i, 0, 0, 0}, 4, ml, 3, 0, 0); }
  R4_EACH(R4_TOTAL) R4_EACH(R4_STATS)
}

#endif
