// SPDX-License-Identifier: Apache-2.0
#ifndef BANZ_DSV41_KV_FP4_H
#define BANZ_DSV41_KV_FP4_H
// DeepSeek V4.1 compressed KV as the model's own FP4 codes (BANZ_DSV41_KV_QUANT=1): the card side of the page layout in
// addons/dsv41/include/banz/dsv41_kv_quant.hpp. The graph has already rounded every latent row (blocks of 16, E4M3 scales) and
// index key (blocks of 32, E8M0 scales) to E2M1, so packing finds the codes again and unpacking gives the same BF16 bits.
// Pure VPU: no SFU LUT, no .rodata, no scalar global store.

#include "banz_dsv4_expand.h"
#include "core_kv_fp4.h"

#endif
