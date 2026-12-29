// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CompactMoE fused mid body (inline, BANZ_DSV41_CM_MID_AHEAD=2) built with BANZ_MOE_KPERM.
// FP8 activation stores in the SLUT_LU K order (BANZ_DSV41_CM_SLUT_LU=1, default off): the mode 6
// FP8 rows hold k = j in lane 2j and k = j + 128 in lane 2j + 1 of each 256 tile.
#define BANZ_MOE_KPERM 1
#include "banz_dsv41_cm_mid_inline_bf16.c"
