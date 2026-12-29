// SPDX-License-Identifier: Apache-2.0
// Writes rows of 128 key or value values into 4 bit pages (banz_kv_fp4.h, key rows; banz_ring_attn_fp4_bf16 and
// banz_grouped_mme_tile_fp4_bf16 read them): FP4 codes and a scale of 3 mantissa bits (KVQ_KEY_FINE) a 32 values.
//   t0 src BF16 [128, rows]   t1 at INT32 [2, rows]: row inside the page, page; either one out of range: not written
//   t2 dst UINT8 [256, 34, 1, pages]
// index = {row}. Rows of one launch must differ in where they go; two rows of one page may share a line (partial stores).
#ifndef KW_FAULT_SCALE  // planted fault of the test: scales that are powers of two
#define KVQ_KEY_FINE
#endif
#include "../common/banz_kv_fp4.h"

#define KW_ROWS 128
#define KW_AT(T, I, ROW) s_i32_ld_g((__global int *)gen_addr((int5){(I), (ROW), 0, 0, 0}, (T)))

void main(tensor src, tensor at, tensor dst) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int rows = s_i32_min(get_dim_size(src, 1), get_dim_size(at, 1)), pages = get_dim_size(dst, 3);
  if (get_dim_size(src, 0) != KW_ROWS || kvq_key_rows(dst) != KW_ROWS) return;
  const int last = s_i32_min(end[0], rows);
  #pragma clang loop unroll(disable)
  for (int r = begin[0]; r < last; ++r) {
    const int row = KW_AT(at, 0, r), page = KW_AT(at, 1, r);
    if (row < 0 || row >= KW_ROWS || page < 0 || page >= pages) continue;
    kvq_st_key(src, r, dst, row, page, KW_ROWS);
  }
}
