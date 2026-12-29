// SPDX-License-Identifier: Apache-2.0
// Sliding window attention of the DFlash2 drafter over its block ring, four query heads of one row at a time.
// Same tensors, scalars and index space as mla_dsa_attn_decode_bf16 in mask mode 0, so a launch only swaps the ELF.
//
// The method is in kernels/common/banz_ring_attn.h.
//
// t0 q BF16 [128, heads, rows]            t1 k, t2 v BF16 [128, 128 positions, kv heads, blocks]
// t3 block table INT32 [cols, rows]       t4 meta INT32 [4, rows], meta[1] = query position     t5 mask (unused)
// t6 out BF16 [128, heads, rows]          t7 log sum (not written)
// SRF 0 scale, 2 window, 4 kv heads; 1 (mask mode), 3, 5 and 6 must be 0; 7 unused. Boxes hold whole groups of 4 heads.

#include "../common/banz_ring_attn.h"

// A launch this kernel does not cover writes NaN, never a plausible answer.
static inline void ra_refuse(tensor out, int5 begin, int5 end) {
  for (int row = begin[1]; row < end[1]; ++row) {
    for (int h = begin[0]; h < end[0]; ++h) v_bf16_st_tnsr((int5){0, h, row, 0, 0}, out, (bfloat128)(ushort128)(unsigned short)0x7FC0);
  }
}

void main(tensor q, tensor k, tensor v, tensor table, tensor meta, tensor mask, tensor out, tensor lse,
          float scale, int mask_mode, int window, int diff_block, int kv_heads, int unnormalized, int flags,
          float softcap) {
  (void)softcap;
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int blocks = get_dim_size(k, 3), cols = get_dim_size(table, 0), heads = get_dim_size(q, 1);
  if (get_dim_size(q, 0) != RA_BLK || get_dim_size(k, 0) != RA_BLK || get_dim_size(k, 1) != RA_BLK || mask_mode != 0 ||
      diff_block != 0 || unnormalized != 0 || flags != 0 || window <= 0 || kv_heads <= 0 ||
      ((begin[0] | end[0]) & (RA_Q - 1)) != 0 || (heads / kv_heads) < RA_Q) {
    ra_refuse(out, begin, end);
    return;
  }
  const int per_kv = heads / kv_heads;
  ra_patterns();
  for (int row = begin[1]; row < end[1]; ++row) {
    const int last = s_i32_ld_g((__global int *)gen_addr((int5){1, row, 0, 0, 0}, meta));
    const int first = s_i32_max(0, last - window + 1);
    for (int h = begin[0]; h < end[0]; h += RA_Q) {
      const int kvh = h / per_kv;
      ra_begin(q, h, row);
      for (int lb = first >> 7; lb <= (last >> 7) && lb < cols; ++lb) {
        const int pb = s_i32_ld_g((__global int *)gen_addr((int5){lb, row, 0, 0, 0}, table));
        if (pb < 0 || pb >= blocks) continue;
        const int lo = s_i32_max(first - (lb << 7), 0), hi = s_i32_min(last - (lb << 7), RA_BLK - 1);
        ra_dots(k, kvh, pb);
        ra_scores(scale, lo, (unsigned int)(hi - lo));
        ra_weights();
        ra_values(v, kvh, pb);
      }
      ra_finish(out, h, row);
    }
  }
}
