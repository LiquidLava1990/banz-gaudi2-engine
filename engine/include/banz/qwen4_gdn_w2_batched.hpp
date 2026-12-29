#pragma once

// [speed4 engine] Batched verify on the hoisted GDN kernel (BANZ_QWEN4_GDN_W2_BATCHED=1, default off).
//
// banz_qwen4_gdn_tile4_cow_w2 loops over the chats of a block and takes up to 8 rows per chat (its chunk): the
// same contract as banz_gdn_tile4_cow, which the plan picks today whenever the block has more than 8 rows in all.
// 8 chats x 4 rows ran tile4_cow at 297 us a layer, 8.9 of 28.7 ms (card 6 trace, 2026-12-22). With the flag on,
// such blocks use w2 when each chat's rows fit the chunk.

#include <cstdint>

namespace banz::qwen4 {

inline constexpr const char* kGdnW2BatchedEnv = "BANZ_QWEN4_GDN_W2_BATCHED";
inline constexpr uint32_t    kGdnW2ChunkRows  = 8u;  // GMEGA24_CHUNK in banz_qwen4_gdn_tile4_cow_w2.c

// True when one chat's rows fit the w2 chunk (the kernel skips a chat with more).
[[nodiscard]] constexpr bool gdn_w2_batched_fits(uint32_t rows_per_chat) noexcept {
    return rows_per_chat >= 1u && rows_per_chat <= kGdnW2ChunkRows;
}

}  // namespace banz::qwen4
