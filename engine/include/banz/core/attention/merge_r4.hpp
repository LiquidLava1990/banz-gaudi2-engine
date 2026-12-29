// SPDX-License-Identifier: Apache-2.0
// The core four row merge of prompt attention: kernels/src/banz_mme_prefill_flash_sink_r4_bf16.c (the core merge build
// with kernels/common/banz_merge_rows4.h) has the ABI of the flash kernels' mode 3 and the bytes of the row by row merge
// (kernels/tests/attn_merge_q4 r4, kernels/tests/attn_merge r4). A runner whose prompt attention kernel has no merge of
// its own loads it beside that kernel and hands its VA to the shared prompt dispatch
// (core/attention/prefill_flash_dispatch.hpp, PrefillFlashConfig::merge_kernel_va), which launches every merge on it.
#pragma once

namespace banz {

inline constexpr const char* kCoreMergeR4Kernel = "banz_mme_prefill_flash_sink_r4_bf16";
inline constexpr const char* kCoreMergeR4Elf    = "banz_mme_prefill_flash_sink_r4_bf16.o";

}  // namespace banz
