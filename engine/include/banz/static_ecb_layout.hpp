#pragma once
// Layout of one engine queue's static ECB, shared by the TPC and MME writers in hw_direct_scal.cpp:
// the LIST_SIZE word at byte 0, 8 B entries from byte 4, a one-word NOP at byte 252 when the entries go past
// the first chunk (they go on at byte 256), then a NOP over the rest of the last chunk and whole-chunk NOPs up to the
// planned size, which the LIST_SIZE word carries.
#include "banz/scal_packets.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ge::static_ecb {

inline constexpr size_t kFirstEntryOff  = 4u;
inline constexpr size_t kChunk0Entries  = 31u;                   // (256 B - LIST_SIZE word - closing NOP) / 8 B
inline constexpr size_t kContinueNopOff = kEcbChunkBytes - 4u;   // the closing NOP of chunk 0 when entries go on

inline void put32(uint8_t* p, uint32_t v) noexcept { std::memcpy(p, &v, sizeof(v)); }

// Where `n` entries end, counted from byte 0, before the NOP tail.
constexpr size_t entries_end(size_t n) noexcept {
    return n <= kChunk0Entries ? kFirstEntryOff + 8u * n : size_t{kEcbChunkBytes} + 8u * (n - kChunk0Entries);
}

// Closes chunk 0 with a one-word NOP and returns where the next entry goes: the start of chunk 1.
inline size_t open_chunk1(uint8_t* dst) noexcept {
    put32(dst + kContinueNopOff, kEcbNop);
    return kEcbChunkBytes;
}

// Pads from `pos` to `target_bytes` with NOPs and writes the LIST_SIZE word.
inline void finish_tail(uint8_t* dst, size_t pos, size_t target_bytes) noexcept {
    const size_t rem = pos & (kEcbChunkBytes - 1u);
    if (rem != 0u) {
        const size_t pad_bytes = kEcbChunkBytes - rem;
        const uint32_t nop = kEcbNop | (static_cast<uint32_t>((pad_bytes / 4u - 1u) & 0x007FFFFFu) << 9);
        put32(dst + pos, nop);
        if (pad_bytes > 4u) std::memset(dst + pos + 4u, 0, pad_bytes - 4u);
        pos += pad_bytes;
    }
    const uint32_t full_nop = kEcbNop | (((kEcbChunkBytes / 4u) - 1u) << 9);
    while (pos < target_bytes) {
        put32(dst + pos, full_nop);
        std::memset(dst + pos + 4u, 0, kEcbChunkBytes - 4u);
        pos += kEcbChunkBytes;
    }
    const uint32_t hdr = kEcbListSize | (1u << 5) | ((static_cast<uint32_t>(target_bytes) & 0x00FFFFFFu) << 8);
    put32(dst, hdr);
}

}  // namespace ge::static_ecb
