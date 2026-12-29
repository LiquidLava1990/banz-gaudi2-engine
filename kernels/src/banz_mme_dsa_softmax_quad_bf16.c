// SPDX-License-Identifier: Apache-2.0
// Bitmask softmax, 4 heads a pass: banz_mme_dsa_softmax_bf16.c built with DSA_SM_QUAD 1. Same ABI, same output bytes,
// faster on every block kind (see DSA_SM_QUAD there). Common to every caller of the live file (DeepSeek's MME
// attention, the shared prefill flash dispatch used by GLM and Qwen4); the host loads it in place of the live file only
// when its switch is on (off by default).
#define DSA_SM_QUAD 1
#include "banz_mme_dsa_softmax_bf16.c"
