// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: scaled-LUT SWZ-0x100 MXFP4 -> FP8_143 SRAM dequantizer for the DeepSeek V4.1 EP4
// ping-pong, full 256 B tile stores (BANZ_DSV41_DEQ_SLUT=1).
// Same ABI, tensors, split and output bytes as banz_dsv4_mxfp4_deq_ep4_fast_swz_f8 (proved byte for
// byte against it in the TPC simulator). Method: kernels/common/banz_dsv4_f8_unpack_slut.h.
#define SLUT_HALF 0
#include "banz_dsv4_deq_ep4_slut_impl.h"

void main(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode, tensor t_exp_meta,
          tensor t_out_sram, int slot_base, int batch_B) {
  slut_deq_main(t_w_packed, t_w_scales, t_w_ccode, t_exp_meta, t_out_sram, slot_base, batch_B);
}
