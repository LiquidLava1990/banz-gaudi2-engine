// SPDX-License-Identifier: Apache-2.0
// banz_grouped_mme_tile_bf16 over 4 bit keys and values (the pages of banz_ring_kv_write_fp4), expanded into the tiles in
// SRAM. Built from the same source, so the FP8 ELF does not change.
#define GM_FP4
#define KVQ_KEY_FINE
#include "banz_grouped_mme_tile_bf16.c"
