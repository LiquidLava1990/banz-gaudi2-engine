// SPDX-License-Identifier: Apache-2.0
// banz_grouped_mme_tile_fp4_bf16 with the merge that takes 16 heads at a time (mode 2, banz_grouped_merge_lines.h). Built
// from the same source, so the other two ELFs do not change.
#define GM_LINES
#include "banz_grouped_mme_tile_fp4_bf16.c"
