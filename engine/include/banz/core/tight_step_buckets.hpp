// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_TIGHT_STEP_BUCKETS=1 (off unless exactly 1): steps run at finer padded row counts, so fewer launch rows are
// copies nobody reads. 35 rows run as 36 in place of 48, 28 as 28 in place of 32, 11 as 12 in place of 16, 18 as 20 in
// place of 24. Every one of kPaddedRowBuckets stays a rung, so no step ever pads more than before. No model: plain rules
// over row counts, and a kept set with a cap for whoever plans a size on first use.
#pragma once

#include "banz/core/switch_text.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace banz::core::tight {

inline constexpr const char* kSwitch = "BANZ_CORE_TIGHT_STEP_BUCKETS";

inline bool on() {
    static const bool v = sw::is_one(kSwitch);
    return v;
}

// The fine rungs beside kPaddedRowBuckets: steps of 4 rows to 48, of 8 to 96, of 16 to 256, of 32 to 512.
inline constexpr bool fine_rung(uint32_t rows) noexcept {
    if (rows < 12u || rows > 512u) return false;
    return rows % (rows <= 48u ? 4u : rows <= 96u ? 8u : rows <= 256u ? 16u : 32u) == 0u;
}

// The smallest rung that holds `rows`: padded_row_bucket or a fine rung below it. 0 for 0, and `rows` past the largest.
inline uint32_t padded_rows(uint32_t rows) noexcept {
    const uint32_t bucket = padded_row_bucket(rows);
    for (uint32_t r = rows; r < bucket; ++r) {
        if (fine_rung(r)) return r;
    }
    return bucket;
}

// The fine rungs one session plans at most beside its own list, the smallest first: each is a plan with its tables and
// chains on the card, all made at boot.
inline constexpr size_t kMostExtra = 8u;

// `base` (rising) with up to `most` fine rungs below its largest size. `keep(today, rung)` false leaves `rung` out: the
// rows it would take stay in `today`, the size of `base` they run at without the switch.
template <class Keep>
inline std::vector<uint32_t> ladder(std::span<const uint32_t> base, size_t most, const Keep& keep) {
    std::vector<uint32_t> out(base.begin(), base.end());
    size_t                extra = 0u;
    for (uint32_t r = 12u; !base.empty() && r < base.back() && r <= 512u && extra < most; ++r) {
        const auto today = std::lower_bound(base.begin(), base.end(), r);
        if (!fine_rung(r) || *today == r || !keep(*today, r)) continue;
        out.push_back(r), ++extra;
    }
    std::sort(out.begin(), out.end());
    return out;
}

inline std::vector<uint32_t> ladder(std::span<const uint32_t> base, size_t most = kMostExtra) {
    return ladder(base, most, [](uint32_t, uint32_t) { return true; });
}

// The prompt rows one step takes beside `writers` rows of chats that write, of the `budget` it may take: cut so that the
// whole step fills one of `sizes` (rising; no padding), at most to half the budget, never to none. A step without writers keeps its
// budget, and a budget of 0 stays 0. Every writer is in the step whatever this gives, so a long prompt delays each of
// their words by one bounded step, and the prompt goes on in every one of them.
inline uint32_t beside_rows(uint32_t writers, uint32_t budget, std::span<const uint32_t> sizes) noexcept {
    if (writers == 0u || budget == 0u) return budget;
    const uint32_t least = budget - budget / 2u;
    uint32_t       full  = 0u;
    for (const uint32_t s : sizes) full = s <= uint64_t(writers) + budget ? s : full;
    return full >= writers + least ? full - writers : budget;
}

// The keys of a kept set, by last use: `past(cap)` names the ones to let go. Used where sizes are planned on first use.
template <class Key>
class LastUse {
public:
    void used(const Key& k) {
        const auto it = std::find(order_.begin(), order_.end(), k);
        if (it != order_.end()) order_.erase(it);
        order_.push_back(k);
    }
    void gone(const Key& k) { std::erase(order_, k); }
    size_t size() const noexcept { return order_.size(); }
    // The key used longest ago that `held` does not name; nullptr when every one is held.
    template <class Held>
    const Key* oldest(const Held& held) const {
        for (const Key& k : order_) {
            if (!held(k)) return &k;
        }
        return nullptr;
    }

private:
    std::vector<Key> order_;  // oldest first; a few dozen at most
};

}  // namespace banz::core::tight
