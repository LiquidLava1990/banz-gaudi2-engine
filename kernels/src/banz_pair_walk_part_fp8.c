// Banz F1 Engine: one position of the drafter pair walk over the whole vocabulary, one card's part, FP8_143 succ
// rows with one FP32 scale a word (core drafts/full_walk.hpp Fp8Pairs). Tensors and SRFs as banz_pair_walk_part_f32.c
// with PW_FP8: 0 logits, 1 succ codes INT32 [64, P] (FP8 card order), 2 succ_scale F32 [P], 3 prev, 4 part_out.
#define PW_FP8 1
#include "banz_pair_walk_part_f32.c"
