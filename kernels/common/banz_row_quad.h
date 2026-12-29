// SPDX-License-Identifier: Apache-2.0
#ifndef BANZ_ROW_QUAD_H
#define BANZ_ROW_QUAD_H
// Rows of 512 BF16 values from pages or a window ring into a tile, four rows or one row at a time: the shared pieces of
// the key gathers (BF16 pages and 4 bit pages).

#ifndef KVG_INL
#define KVG_INL static inline __attribute__((always_inline))
#endif

typedef struct {
  bfloat128 r00, r01, r02, r03;
  bfloat128 r10, r11, r12, r13;
  bfloat128 r20, r21, r22, r23;
  bfloat128 r30, r31, r32, r33;
} KvgQuad;

KVG_INL KvgQuad kvg_load4_static(
    tensor src, int sl0, int bk0, int sl1, int bk1, int sl2, int bk2, int sl3, int bk3) {
  KvgQuad q;
  int5 cr = {0, sl0, 0, bk0, 0};
  q.r00 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r01 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r02 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r03 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  cr[0] = 0; cr[1] = sl1; cr[3] = bk1;
  q.r10 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r11 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r12 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r13 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  cr[0] = 0; cr[1] = sl2; cr[3] = bk2;
  q.r20 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r21 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r22 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r23 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  cr[0] = 0; cr[1] = sl3; cr[3] = bk3;
  q.r30 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r31 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r32 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
  q.r33 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  return q;
}

// Forward-order SRAM store: stores row 0 (oldest issued HBM load) first so HBM latency
// overlaps cleanly with the next quad's 16 SW_L0CS loads (never uses SW_L0CS on stores).
KVG_INL void kvg_store4_fwd(tensor k_out, int row_base, KvgQuad q) {
  int5 co = {0, row_base, 0, 0, 0};
  v_bf16_st_tnsr(co, k_out, q.r00); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r01); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r02); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r03);
  co[0] = 0; co[1] += 1;
  v_bf16_st_tnsr(co, k_out, q.r10); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r11); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r12); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r13);
  co[0] = 0; co[1] += 1;
  v_bf16_st_tnsr(co, k_out, q.r20); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r21); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r22); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r23);
  co[0] = 0; co[1] += 1;
  v_bf16_st_tnsr(co, k_out, q.r30); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r31); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r32); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, q.r33);
}

KVG_INL void kvg_copy1(
    tensor k_cache, tensor win_cache, tensor k_out, int row, int pb, int sl, bfloat128 z) {
  bfloat128 v0 = z, v1 = z, v2 = z, v3 = z;
  if (sl >= 0) {
    const tensor src = (pb < 0) ? win_cache : k_cache;
    const int bk = (pb < 0) ? ~pb : pb;
    int5 cr = {0, sl, 0, bk, 0};
    v0 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
    v1 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
    v2 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS); cr[0] += 128;
    v3 = v_bf16_ld_tnsr_b(cr, src, SW_L0CS);
  }
  int5 co = {0, row, 0, 0, 0};
  v_bf16_st_tnsr(co, k_out, v0); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, v1); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, v2); co[0] += 128;
  v_bf16_st_tnsr(co, k_out, v3);
}

#endif
