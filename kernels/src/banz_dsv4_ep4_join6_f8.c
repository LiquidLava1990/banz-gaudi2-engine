// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: one program for the DeepSeek V4.1 6-row expert loop (BANZ_DSV41_EP4_JOIN6=1).
// Three live kernels at one text address, picked by a mode word. The chain compiler clears a core's
// I-cache only when the program address changes (engine/src/hw_direct_scal.cpp, `tpc_last_isa`), so the
// unpack that comes back after the SwiGLU and after the shared expert mid stage finds its code warm.
//   mode 0  banz_dsv4_mxfp4_deq_ep4_slut_half_f8  tensors 0-4, SRFs slot_base, batch_B
//   mode 1  banz_dsv4_ep4_sram_swiglu_f8          tensors 0-7, SRFs limit (F32 bits), k_off, k_chunk, flags
//   mode 2  banz_dsv4_shared_mid_f8               tensors 0-4, SRFs limit (F32 bits), num_rows, inter, flags
// The mode word is SRF 0; the live kernel's own SRFs follow it in their own order. Each mode runs the live
// kernel's source (included after main with its main renamed), so its output bytes are the live kernel's.
// Any other mode returns at once. No SFU LUTs, so small_vlm stays 0 (VLM 4.5 + 12 KiB of 80).
// main comes first: the kernel layout scanner (engine/src/kernel_binders.cpp) takes the first `void main(`.

#define BANZ_JOIN6_MODE_DEQ    0
#define BANZ_JOIN6_MODE_SWIGLU 1
#define BANZ_JOIN6_MODE_MID    2

static inline __attribute__((always_inline)) void banz_join6_deq(tensor, tensor, tensor, tensor, tensor, int, int);
static inline __attribute__((always_inline)) void banz_join6_swiglu(tensor, tensor, tensor, tensor, tensor, tensor,
                                                                    tensor, tensor, float, int, int, int);
static inline __attribute__((always_inline)) void banz_join6_mid(tensor, tensor, tensor, tensor, tensor, float, int,
                                                                 int, int);

static inline float banz_join6_f32(const int bits) {
  union { int i; float f; } u;
  u.i = bits;
  return u.f;
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6, tensor t7,
          int mode, int s0, int s1, int s2, int s3) {
  if (mode == BANZ_JOIN6_MODE_DEQ) {
    banz_join6_deq(t0, t1, t2, t3, t4, s0, s1);
  } else if (mode == BANZ_JOIN6_MODE_SWIGLU) {
    banz_join6_swiglu(t0, t1, t2, t3, t4, t5, t6, t7, banz_join6_f32(s0), s1, s2, s3);
  } else if (mode == BANZ_JOIN6_MODE_MID) {
    banz_join6_mid(t0, t1, t2, t3, t4, banz_join6_f32(s0), s1, s2, s3);
  }
}

#define main banz_join6_deq
#include "banz_dsv4_mxfp4_deq_ep4_slut_half_f8.c"
#undef main

#define main banz_join6_swiglu
#include "banz_dsv4_ep4_sram_swiglu_f8.c"
#undef main

#define main banz_join6_mid
#include "banz_dsv4_shared_mid_f8.c"
#undef main
