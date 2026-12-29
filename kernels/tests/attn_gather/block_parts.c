// Test kernel: runs one part of the block form on slab rows 0 to 127 and stores the local vectors it leaves.
//   part 0: g_ab_k after both transpose steps   part 1: g_ab_q   part 2: unscaled logits of 8 heads
#define main reference_unused_main
#include "banz_qwen4_splitkv_int4_bf16.c"
#undef main
#include "banz_attn_gather_block.h"
void main(tensor q, tensor k_packed, tensor out, int part) {
  #pragma clang loop unroll(disable)
  for (int s = 0; s < AGB_KEYS; ++s) g_ab_row[s] = s;
  agb_make_picks();
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 16; ++i) g_q4_q[i] = v_bf16_ld_tnsr_b((int5){(i & 1) << 7, i >> 1, 0, 0, 0}, q, 0);
  agb_expand_q(8);
  agb_load_keys(k_packed, 0);
  agb_transpose_rest();
  if (part == 2) {
    agb_quad_logits(0, 4);
    agb_quad_logits(4, 4);
  }
  #pragma clang loop unroll(disable)
  for (int i = 0; i < ((part == 0) ? 64 : (part == 1) ? 128 : 16); ++i) {
    const float64 x = (part == 0) ? (float64)g_ab_k[i] : (part == 1) ? (float64)g_ab_q[i]
                      : ((i & 1) ? agb_sums(i >> 1).v2 : agb_sums(i >> 1).v1);
    v_f32_st_tnsr((int5){0, i, 0, 0, 0}, out, x, 0);
  }
}
