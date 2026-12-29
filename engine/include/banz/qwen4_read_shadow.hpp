#pragma once

// [speed4 engine] Read shadow lease (BANZ_QWEN4_READ_SHADOW=1, default off).
//
// The per-slot BF16 KV shadow that prefill FlashAttention reads instead of the INT4 rows fits only slot 0 at
// max_seq 524288 (10 GiB a slot, "slots=1/8" at boot). Slots 1 and up read the INT4 rows: 9.5 to 9.6 s for a 46K
// prompt against 8.5 s on slot 0 (card 6, 2026-12-22). Prompts are read one at a time, so one shadow sized for a
// prompt is lent to whichever slot past the per-slot shadows is reading. The lease covers one contiguous read: it
// starts at position 0, continues only while this slot's tokens are exactly the rows it mirrored, and ends with the
// read's last piece, on any refusal, or when another slot starts a read.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace banz::qwen4 {

inline constexpr const char* kReadShadowEnv       = "BANZ_QWEN4_READ_SHADOW";
inline constexpr const char* kReadShadowGibEnv    = "BANZ_QWEN4_READ_SHADOW_GIB";
inline constexpr uint32_t    kReadShadowDefaultGib = 4u;
inline constexpr uint64_t    kReadShadowTokenBytes = 20ULL * 1024ULL;  // 10 QSA layers x (K + V) x 1024 B a token
inline constexpr uint32_t    kNoReadShadowOwner    = 0xFFFFFFFFu;
inline constexpr uint64_t    kReadShadowHashBasis  = 0xcbf29ce484222325ULL;

// Bytes the arena may take: the requested GiB, never past free HBM minus the headroom.
constexpr uint64_t read_shadow_budget_bytes(uint32_t gib, uint64_t free_bytes, uint64_t headroom) noexcept {
    if (free_bytes <= headroom) return 0u;
    return std::min(uint64_t(gib) << 30, free_bytes - headroom);
}

// Tokens an arena of `budget_bytes` holds, at most max_seq.
constexpr uint32_t read_shadow_cap_tokens(uint64_t budget_bytes, uint32_t max_seq) noexcept {
    return static_cast<uint32_t>(std::min<uint64_t>(budget_bytes / kReadShadowTokenBytes, max_seq));
}

constexpr uint64_t read_shadow_hash(uint64_t h, const int32_t* toks, size_t n) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        h ^= static_cast<uint32_t>(toks[i]);
        h *= 0x100000001b3ULL;
    }
    return h;
}

struct ReadShadowPiece {
    bool     use          = false;
    uint32_t valid_before = 0u;  // shadow rows [0, valid_before) already mirror this slot's KV
};

class ReadShadowLease {
public:
    void configure(uint32_t cap_tokens) noexcept {
        cap_ = cap_tokens;
        drop();
    }
    uint32_t cap_tokens() const noexcept { return cap_; }
    uint32_t owner() const noexcept { return owner_; }
    uint32_t valid_rows() const noexcept { return valid_; }

    // Before `slot` reads rows [pos0, pos0 + n). `prefix` holds the slot's tokens; for pos0 > 0 they must be exactly
    // the rows this lease mirrored. A read from position 0 takes the lease from any other slot.
    ReadShadowPiece begin_piece(uint32_t slot, uint32_t pos0, uint32_t n, const int32_t* prefix,
                                size_t prefix_len) noexcept {
        if (cap_ == 0u || n == 0u || uint64_t(pos0) + n > cap_) return refuse(slot);
        if (pos0 == 0u) {
            drop();
            owner_ = slot;
            return {true, 0u};
        }
        if (owner_ != slot || valid_ != pos0 || prefix_len != pos0 || prefix == nullptr ||
            read_shadow_hash(kReadShadowHashBasis, prefix, prefix_len) != hash_) {
            return refuse(slot);
        }
        return {true, valid_};
    }

    // After the piece of a granted begin_piece: its rows now mirror `piece`. A last piece ends the lease.
    void end_piece(uint32_t slot, const int32_t* piece, uint32_t n, bool last) noexcept {
        if (owner_ != slot) return;
        if (last || piece == nullptr) {
            drop();
            return;
        }
        hash_ = read_shadow_hash(hash_, piece, n);
        valid_ += n;
    }

    void release(uint32_t slot) noexcept {
        if (owner_ == slot) drop();
    }

private:
    ReadShadowPiece refuse(uint32_t slot) noexcept {
        release(slot);
        return {};
    }
    void drop() noexcept {
        owner_ = kNoReadShadowOwner;
        valid_ = 0u;
        hash_  = kReadShadowHashBasis;
    }

    uint32_t cap_   = 0u;
    uint32_t owner_ = kNoReadShadowOwner;
    uint32_t valid_ = 0u;
    uint64_t hash_  = kReadShadowHashBasis;
};

}  // namespace banz::qwen4
