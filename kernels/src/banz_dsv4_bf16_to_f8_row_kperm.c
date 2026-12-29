// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CompactMoE row quant ELF (banz_dsv4_bf16_to_f8_row.c) built with F8R_KPERM.
// FP8 activation stores in the SLUT_LU K order (BANZ_DSV41_CM_SLUT_LU=1, default off): full 256
// stores hold k = j in lane 2j and k = j + 128 in lane 2j + 1; a K tail stores FP8 NaN.
#define F8R_KPERM 1
#include "banz_dsv4_bf16_to_f8_row.c"
