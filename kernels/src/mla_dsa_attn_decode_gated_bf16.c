// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: mla_dsa_attn_decode_bf16 with the attention output gate in the same launch. One more tensor after
// out_lse: gate, BF16 [d_v, H_q, rows], and the normalized output is stored times sigmoid(gate). The bytes are those of
// the base kernel followed by sigmoid_mul_bf16: the output is rounded to BF16 before the gate. It has no split
// form and no scores cap: emit_unnormalized or the cap's flag fails loudly, as an unsupported head width does. Built from the same source; the base ELF does not
// change.
#define MLA_OUT_GATE
#include "mla_dsa_attn_decode_bf16.c"
