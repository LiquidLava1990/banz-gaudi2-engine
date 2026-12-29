// Key list emit, short entry path: the common header kernels/common/banz_key_list_emit.h with the arguments,
// launches and bytes of the live key list emit kernel; loaded in that kernel's place only through BANZ_TPC_VARIANTS
// (the value is in levers/register.json and tools/banz_forge.py); proven byte equal by kernels/tests/key_list_squeeze.
#include "banz_key_list_emit.h"

void main(tensor positions, tensor meta, tensor bits, tensor summ, tensor cand, tensor list, int mode, int ratio,
          int use_cand, int entry0, int voff) {
  key_list_emit_rows(positions, meta, bits, summ, cand, list, mode, ratio, use_cand, entry0, voff);
}
