// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1 compressed KV in the model's own 4-bit codes (BANZ_DSV41_KV_QUANT=1). The graph already rounds every
// latent row and index key to FP4 E2M1 before it stores them (csa_kv_fp4, idx_k_fp4); the BF16 pools only repackage the
// result. These pages keep the codes and scales, and every reader gets the same BF16 bits: 890 bytes a token, not 3,200.
// kernels/common/banz_dsv41_kv_fp4.h is the card side.
// Layout of a page: banz/core/attention/kv_page_fp4.hpp.
#include "banz/core/switch_text.hpp"
#include "banz/core/attention/kv_page_fp4.hpp"

#include <cstdint>
#include <cstdlib>

namespace banz::dsv41 {

inline bool kv_quant_on() noexcept {
    static const bool on = ::banz::core::sw::starts_one("BANZ_DSV41_KV_QUANT");
    return on;
}

// One page of all four kv sources, 128 tokens of 890 B: what kv_page_layout lays out.
inline constexpr uint32_t kFp4PageBytes = 128u * 890u;

using core::attention::kKvqLine;
using core::attention::kKvqPageTokens;
using core::attention::kv_gather_reads;
using core::attention::kvq_key_block_bytes;
using core::attention::kvq_key_lines;
using core::attention::kvq_key_rows;
using core::attention::kvq_latent_block_bytes;
using core::attention::kvq_latent_lines;
using core::attention::kvq_latent_rows;
using core::attention::kvq_pair_block_bytes;
using core::attention::latent_block_rows;

} // namespace banz::dsv41
