// Core prompt attention merge (mode 3) with the four row D=256 path of kernels/common/banz_merge_rows4.h: the live
// merge build banz_mme_prefill_flash_sink_bf16 (its bytes on every D=512 launch, with and without the sink) plus four
// rows at a time on D=256 launches without the sink and the FP8 order. Own ELF name, so no release has to move the
// live merge kernel; a runner loads it beside a prompt attention kernel without a merge (core/attention/merge_r4.hpp).
#define PF_MERGE_ROWS4 1
#include "banz_mme_prefill_flash_sink_bf16.c"
