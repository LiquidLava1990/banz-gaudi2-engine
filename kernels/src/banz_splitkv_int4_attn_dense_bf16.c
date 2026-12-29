// SPDX-License-Identifier: Apache-2.0
// Build of the paged Split-KV attention for whole chats of D=256, 4 query heads a box, one scale a row, swizzled nibbles:
// the 8 key path (skv_fast_m0_d256_4h_swz_g256) runs and the one key path takes only what is left over. The shared latent
// paths drop out to make room. Same tensors, scalars and grids; the sums are taken 8 keys at a time, so the answers differ
// in the last bit. Loaded in place of the plain build through the runner's option for this kernel's file.
#define SKV_DENSE8
#include "banz_splitkv_int4_attn_bf16.c"
