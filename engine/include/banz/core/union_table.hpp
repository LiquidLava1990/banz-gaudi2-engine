// SPDX-License-Identifier: Apache-2.0
#pragma once
// Core key to id table for a matrix attention's union of KV rows a query chunk reads (today the DeepSeek V4.1
// attention, engine/include/banz/core/attention/mme_attn.hpp; no model part in here).
// Ids are handed out in insertion order (0, 1, 2, ...), so the table size never changes which row gets which id.
//
// Bound: a chunk of `rows` query rows, each reading at most `list_width` entries, has at most rows x list_width
// distinct keys, whatever the context length or the number of chats in the chunk (DeepSeek V4.1's widest chunk:
// 128 x 640 = 81,920). size_for() takes that bound, keeps the table at most half full (power of two, at least 65,536
// slots), and put() refuses every key past it with kFull instead of handing out a wrong id. A probe looks at most
// capacity() slots, so it always ends; under the half-full rule it finds a free slot well before that.

#include <cstdint>
#include <vector>

namespace banz::core {

class UnionTable {
public:
    enum class Put : uint8_t { kFound, kAdded, kFull };

    static constexpr uint32_t kMinSlots = 65536u;
    static constexpr uint64_t kMaxKeys  = 1ull << 22;  // 4,194,304 keys, 128 MiB of slots: far past any chunk

    // Distinct keys a chunk can hold: one per entry of every row.
    static constexpr uint64_t bound(uint32_t rows, uint32_t list_width) noexcept {
        return uint64_t(rows) * uint64_t(list_width);
    }

    // Room for `max_keys` keys at most half full; false (table unchanged) when `max_keys` is 0 or past kMaxKeys.
    bool size_for(uint64_t max_keys) {
        if (max_keys == 0u || max_keys > kMaxKeys) return false;
        uint64_t slots = kMinSlots;
        while (slots < 2u * max_keys) slots <<= 1u;
        if (slots > keys_.size()) {
            keys_.assign(size_t(slots), 0u);
            vals_.assign(size_t(slots), 0u);
            epoch_.assign(size_t(slots), 0u);
            epoch_now_ = 1u;
        }
        limit_ = max_keys;
        count_ = 0u;
        return true;
    }

    // Empties the table for the next chunk (no clearing pass, an epoch per chunk).
    void reset() noexcept {
        count_ = 0u;
        if (++epoch_now_ == 0u) {
            epoch_.assign(epoch_.size(), 0u);
            epoch_now_ = 1u;
        }
    }

    // `key` found: its id in `out`. New and under the bound: stored with `new_val`. Past the bound, or with no free
    // slot after capacity() probes: kFull and `out` untouched.
    Put put(uint64_t key, uint32_t new_val, uint32_t& out) noexcept {
        const uint64_t mask = keys_.size() - 1u;
        uint64_t       idx  = hash(key) & mask;
        for (uint64_t probe = 0u; probe <= mask; ++probe) {
            if (epoch_[idx] != epoch_now_) {
                if (count_ >= limit_) return Put::kFull;
                epoch_[idx] = epoch_now_;
                keys_[idx]  = key;
                vals_[idx]  = new_val;
                out         = new_val;
                ++count_;
                return Put::kAdded;
            }
            if (keys_[idx] == key) {
                out = vals_[idx];
                return Put::kFound;
            }
            idx = (idx + 1u) & mask;
        }
        return Put::kFull;
    }

    uint64_t capacity() const noexcept { return keys_.size(); }
    uint64_t count() const noexcept { return count_; }
    uint64_t limit() const noexcept { return limit_; }

private:
    static uint64_t hash(uint64_t k) noexcept {  // splitmix64 finalizer
        k ^= k >> 30u;
        k *= 0xbf58476d1ce4e5b9ULL;
        k ^= k >> 27u;
        k *= 0x94d049bb133111ebULL;
        return k ^ (k >> 31u);
    }

    std::vector<uint64_t> keys_;
    std::vector<uint32_t> vals_;
    std::vector<uint32_t> epoch_;
    uint32_t              epoch_now_ = 1u;
    uint64_t              limit_     = 0u;
    uint64_t              count_     = 0u;
};

}  // namespace banz::core
