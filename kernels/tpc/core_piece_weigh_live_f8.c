// SPDX-License-Identifier: Apache-2.0
// Requires FP8_143 P and unit-scale V with FP32 PV output. Not a BF16 drop-in.
#define LIVE_PACK_F8 1
#include "core_piece_weigh_live.h"

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, int mode, int flags, int row0, int window,
          int first_block, int quads_row, int kv_heads, int covered, float scale) {
  const pa_launch l = {flags, row0, window, first_block, quads_row, kv_heads, covered, scale};
  live_piece(t0, t1, t2, t3, t4, t5, l, mode);
}
