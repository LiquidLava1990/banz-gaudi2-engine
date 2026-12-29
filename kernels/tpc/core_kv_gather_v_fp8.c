// SPDX-License-Identifier: Apache-2.0
// Piece V only. Same 9 tensors, 7 scalars, grid and write set as the
// grouped side-1 gather. Each work item owns one whole 128-key block.
#define KVQ_KEY_FINE
#include "../common/core_kv_fp4.h"

#define VG_AT(t, x, y) s_i32_ld_g((__global int *)gen_addr((int5){(x), (y), 0, 0, 0}, (t)))

void main(tensor unused_k, tensor pages, tensor items, tensor table, tensor meta, tensor out,
          tensor unused_q, tensor unused_mask, tensor unused_aux, int mode, int side, int blocks,
          int window, int ring, int heads, int rows) {
  (void)unused_k;
  (void)unused_q;
  (void)unused_mask;
  (void)unused_aux;
  if (mode != 0 || side != 1 || blocks <= 0 || heads <= 0 || rows <= 0 || ring < 0 ||
      kvq_key_rows(pages) != 128 || get_dim_size(out, 0) != 128 ||
      (int)get_dim_size(out, 1) / 128 < heads * blocks || (int)get_dim_size(items, 1) < heads ||
      (int)get_dim_size(meta, 1) < rows || (int)get_dim_size(table, 1) < rows) return;

  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int stop = s_i32_min(end[0], heads * blocks);
  const int pos = VG_AT(meta, 1, 0), last = VG_AT(meta, 1, rows - 1);
  const int base = window > 0 ? s_i32_max(0, pos - window + 1) >> 7 : 0;
  const int count = (int)get_dim_size(pages, 3) / heads;
  const int ring_mask = ring - 1;
  const int mask_wrap = ring > 0 && (ring & ring_mask) == 0;
  const bfloat128 codes = kvq_table(KVQ_KEY_HALF);  // arithmetic in registers, no SFU
  #pragma clang loop unroll(disable)
  for (int i = begin[0]; i < stop; ++i) {
    // Two KV heads need just one boundary test even for 10, 12 or 14 blocks.
    const int item = heads == 2 ? (i >= blocks) : i / blocks;
    const int h = VG_AT(items, 0, item);
    const int logical = base + VG_AT(items, 1, item) + i - item * blocks;
    const int live = logical >= 0 && logical <= (last >> 7);
    int page = -1;
    if (live) {
      const int col = mask_wrap ? (logical & ring_mask) : (ring > 0 ? logical % ring : logical);
      if (col < (int)get_dim_size(table, 0)) page = VG_AT(table, col, rows - 1);
    }
    const int dst = i << 7;
    if (page < 0 || page >= count || h < 0 || h >= heads) {
      // Missing live pages poison PV. Padded blocks must not introduce 0 * NaN.
      const uchar256 fill = (uchar256)(unsigned char)(live ? 0x7f : 0);
      #pragma clang loop unroll(disable)
      for (int r = 0; r < 128; ++r)
        v_u8_st_tnsr((int5){0, dst + r, 0, 0, 0}, out, fill, SW_PACK | SW_PCK_16_TO_8);
      continue;
    }
    const int physical = page * heads + h;
    #pragma clang loop unroll(disable)
    for (int r = 0; r < 128; ++r) {
      // kvq_ld_key multiplies each E2M1 lane by BF16(0x3600 + 16*b)
      // for its 32-channel group. Keep natural V order, one byte per lane.
      const bfloat128 v = kvq_ld_key(pages, r, physical, 128, codes);
      const minifloat256 q = v_convert_bf16_to_f8_b(v, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)v);
      v_u8_st_tnsr((int5){0, dst + r, 0, 0, 0}, out, (uchar256)q, SW_PACK | SW_PCK_16_TO_8);
    }
  }
}
