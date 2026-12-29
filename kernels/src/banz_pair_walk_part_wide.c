// Banz F1 Engine: one position of the drafter pair walk over the whole vocabulary, one card's part, words across the
// lanes (core drafts/full_walk.hpp wide_card_rows). Tensors and SRFs as banz_pair_walk_part_fp8.c but 1 succ BF16
// [128, 256, blocks]; the box results are the same bit for bit.
#define PW_FP8 1
#define PW_WIDE 1
#include "banz_pair_walk_part_f32.c"
