// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pages of keys, values and latents in FP4 E2M1 codes, any model; kernels/common/core_kv_fp4.h is the card side.
//
// A page holds 128 tokens: for each kv source in layer order a latent block, then an index key block, in lines of 256
// bytes (R = 128 / ratio rows a block).
//   latent block   R lines of codes, then R / 8 of scales. Row r: line r, whose 16-bit lane i holds values i, 128 + i,
//                  256 + i and 384 + i from the low nibble up; 32 scale bytes from byte 32 (r % 8) of line R + r / 8,
//                  byte 8 c + g for values 128 c + 16 g to + 15.
//   key block      R / 4 lines of codes, then R / 64 of scales. Row r: 64 bytes from byte 64 (r % 4) of line r / 4,
//                  whose 16-bit lane k holds values k, 32 + k, 64 + k and 96 + k; 4 scale bytes from byte 4 (r % 64) of
//                  line R / 4 + r / 64, byte d for values 32 d to + 31.
//   code           E2M1, 0 to 7 = 0, 0.5, 1, 1.5, 2, 3, 4, 6, bit 3 the sign; a zero is code 0.
//   scale byte     latent b: the scale's BF16 bits are 0x3600 + 16 b (2^-9 to 448). Key b: the scale is 2^(b - 127), or the
//                  latent's form, 2^-19 to 7,680, for keys and values no graph rounded before (KVQ_KEY_FINE).
#include <cstdint>

namespace banz::core::attention {

inline constexpr uint32_t kKvqLine = 256u;
inline constexpr uint32_t kKvqPageTokens = 128u;

constexpr uint32_t kvq_latent_lines(uint32_t rows) noexcept { return rows + rows / 8u; }
constexpr uint32_t kvq_key_lines(uint32_t rows) noexcept { return rows / 4u + rows / 64u; }
constexpr uint32_t kvq_latent_block_bytes(uint32_t rows) noexcept {
    return kvq_latent_lines(rows) * kKvqLine;
}
constexpr uint32_t kvq_key_block_bytes(uint32_t rows) noexcept {
    return kvq_key_lines(rows) * kKvqLine;
}
constexpr uint32_t kvq_pair_block_bytes(uint32_t rows) noexcept {
    return kvq_latent_block_bytes(rows) + kvq_key_block_bytes(rows);
}

// Rows of a block of `lines` lines, at the model's ratios 1 and 2; 0 for any other count.
constexpr uint32_t kvq_latent_rows(uint32_t lines) noexcept {
    return lines == kvq_latent_lines(128u) ? 128u : (lines == kvq_latent_lines(64u) ? 64u : 0u);
}
constexpr uint32_t kvq_key_rows(uint32_t lines) noexcept {
    return lines == kvq_key_lines(128u) ? 128u : (lines == kvq_key_lines(64u) ? 64u : 0u);
}

// Rows of one latent block of a bound pool view of dims {dim0, dim1, ...}: dim 1, or an FP4 page's, whose dim 0 is a line.
constexpr uint32_t latent_block_rows(uint32_t dim0, uint32_t dim1) noexcept {
    return dim0 == kKvqLine ? kvq_latent_rows(dim1) : dim1;
}

// The key gather reads a pool view of dims {dim0, dim1, ...}: rows of head_dim values (every gather build), or 4-bit pages
// (the FP4 build only).
constexpr bool kv_gather_reads(uint32_t dim0, uint32_t dim1, uint32_t head_dim, bool fp4_build) noexcept {
    return dim0 == head_dim || (fp4_build && dim0 == kKvqLine && kvq_latent_rows(dim1) != 0u);
}

} // namespace banz::core::attention
