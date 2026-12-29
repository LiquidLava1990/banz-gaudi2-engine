// SPDX-License-Identifier: Apache-2.0
// The dealt bitmask softmax (banz_mme_dsa_softmax_deal_bf16.c) with its mask read as vectors: one vector load a query
// row, a row ahead of its use, instead of 32 scalar reads. The scalar reads hold the core on the card, which the
// simulator does not show. Same output bytes.
//
// Launch: as the dealt one plus tensor t4, I32 {query rows}: the step kinds of each row's mask, one word a row
// (core/attention/softmax_step_kinds.hpp), because a vector lane cannot reach a scalar register. k_start must be 0 and
// the tile at most 1,024 keys, as the prompt chain has it: anything else is refused (nothing is written).
#define DSA_SM_DEAL_VMASK 1
#include "banz_mme_dsa_softmax_deal_bf16.c"
