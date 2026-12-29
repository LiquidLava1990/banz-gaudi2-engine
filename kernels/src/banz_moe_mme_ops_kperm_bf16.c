// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CompactMoE gather and mid ELF (banz_moe_mme_ops_bf16.c) built with BANZ_MOE_KPERM.
// FP8 activation stores in the SLUT_LU K order (BANZ_DSV41_CM_SLUT_LU=1, default off): every FP8 row
// of modes 0 (flags 2), 3, 6 and 7 holds k = j in lane 2j and k = j + 128 in lane 2j + 1 of each 256 tile.
#define BANZ_MOE_KPERM 1
#include "banz_moe_mme_ops_bf16.c"
