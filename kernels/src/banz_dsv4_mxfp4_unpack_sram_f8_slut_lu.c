// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CompactMoE unpack with the nibble split in the load unit (BANZ_DSV41_CM_SLUT_LU=1).
// The slut kernel with the live flags (SLUT_HALF, SLUT_CC_AHEAD), the vector code read (SLUT_CC_VEC) and
// SLUT_LU: hot launches write K permuted inside every 256 tile (lane 2j: k = j, lane 2j + 1: k = j + 128);
// other weight launches write FP8 NaN. Pairs only with the K-permuted activation kernels
// (banz_moe_mme_ops_kperm_bf16, banz_dsv41_cm_mid_*_kperm_bf16, banz_dsv4_bf16_to_f8_row_kperm).
#define SLUT_HALF 1
#define SLUT_CC_AHEAD 1
#define SLUT_CC_VEC 1
#define SLUT_LU 1
#include "banz_dsv4_mxfp4_unpack_sram_f8_slut.c"
