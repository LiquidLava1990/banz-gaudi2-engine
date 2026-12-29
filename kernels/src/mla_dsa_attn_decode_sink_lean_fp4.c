// Banz F1 Engine: the lean build (mla_dsa_attn_decode_sink_lean_bf16.c: list mode 3 with a window ring of W rows, 512 wide
// shared rows, one row a pass, the branch-free list walk) over 4 bit pages, as mla_dsa_attn_decode_sink_fp4 reads them.
// Its answers are the full 4 bit build's bytes; any other launch fails loudly.
#define MLA_KV_FP4
#include "mla_dsa_attn_decode_sink_lean_bf16.c"
