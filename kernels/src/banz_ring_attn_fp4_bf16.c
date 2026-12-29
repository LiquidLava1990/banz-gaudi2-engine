// SPDX-License-Identifier: Apache-2.0
// banz_ring_attn_f8_bf16 over 4 bit keys and values: FP4 codes with one 8 bit scale a 32 values, expanded a tile of 32
// rows at a time inside the core. Built from the same source, so the FP8 ELF does not change.
#define RS_FP4
#define KVQ_KEY_FINE
#include "banz_ring_attn_f8_bf16.c"
