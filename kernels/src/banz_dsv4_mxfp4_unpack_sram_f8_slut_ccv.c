// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CompactMoE scaled-LUT unpack with the column scale code read by one vector load
// (BANZ_DSV41_CM_UNPACK_CCV=1). The slut kernel with the live flags (SLUT_HALF, SLUT_CC_AHEAD) and the vector
// code read (SLUT_CC_VEC): same ABI and output bytes as the live slut ELF. Built with stage_round.sh's flags its
// .text is 54,496 B, sha256 609d01e1, the unpack of ds3e's kernel folder (tpc_no_rowk_ccv).
#define SLUT_HALF 1
#define SLUT_CC_AHEAD 1
#define SLUT_CC_VEC 1
#include "banz_dsv4_mxfp4_unpack_sram_f8_slut.c"
