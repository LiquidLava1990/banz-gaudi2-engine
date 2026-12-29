// SPDX-License-Identifier: Apache-2.0
// The gather of banz_grouped_mme_tile_fp4_bf16 with the rows of each block of 128 as pairs: row 2 i of the page is row i of
// the tile's block, row 2 i + 1 is row 64 + i. Scores against such keys turn into weights in the page's own order when two
// vectors of 64 are packed lane by lane (banz_piece_attn_bf16.c), which spares the reordering of every vector.
#define GM_FP4
#define KVQ_KEY_FINE
#define GM_NEXT_ROW(TO, R) (TO)[1] += ((R) & 1) ? -63 : 64
#include "banz_grouped_mme_tile_bf16.c"
