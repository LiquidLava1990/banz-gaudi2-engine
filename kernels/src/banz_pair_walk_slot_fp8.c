// Banz F1 Engine: the exchange slots of one position of the drafter pair walk over the whole vocabulary, FP8_143 pred
// rows with one FP32 scale a word (core drafts/full_walk.hpp Fp8Pairs). Tensors and SRFs as banz_pair_walk_slot_f32.c
// with PW_FP8: 0 part_out, 1 pred codes INT32 [64, P] (FP8 card order), 2 pred_scale F32 [P], 3 xout.
#define PW_FP8 1
#include "banz_pair_walk_slot_f32.c"
