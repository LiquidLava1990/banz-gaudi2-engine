// Banz F1 Engine: mla_dsa_attn_decode_sink_bf16 for the DeepSeek V4.1 decode launch only (MLA_DSV4_LEAN): list mode 3
// with a window ring of W rows, D 512 shared KV, the normalized output and power-of-two page blocks, one row a pass and
// the branch-free list walk (mla_dsv4_walk_lean). Its answers are the full build's bytes; any other launch fails loudly
// (P1-19), and the engine's switch (banz/dsv41_sink_lean.hpp, BANZ_DSV41_SINK_LEAN) gives such launches the full build.
#define MLA_ATTN_SINK
#define MLA_DSV4_LEAN
#include "mla_dsa_attn_decode_bf16.c"
