// SPDX-License-Identifier: Apache-2.0
#pragma once
// The second holder choice inside a recorded few row chain: the copy list as words a card's pack program reads
// (kernels/common/banz_holder_pick_tpc.h). Every card sees every pick of the layer, so each one reaches the choice of
// choose_holders with HolderLoad::kExperts (holder_plan.hpp) by itself: no message, no host wait, the chain recorded once.
//
// 64 words (256 bytes) a layer, the same on every card: at 0 the copies in list order, one word each (expert in bits 0 to
// 9, owner card 10 to 12, extra card 13 to 15, the copy's slot 16 to 23), -1 ends them; at 16 and 17 the work a card
// carries in every step besides its routed experts, counted in experts, a byte a card. A copy's slot n_local + k is its
// record's place behind the layer's own ones (guest_records.hpp), so the program names it to the later stages as any
// other expert. A layer without copies, or depth 0, is all -1 at 0: the program then runs as the plain one.
// No model names.

#include "banz/core/experts/holder_route.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace banz::core::experts {

inline constexpr uint32_t kHolderDeviceWords       = 64u;    // a layer: one aligned tensor of 256 bytes
inline constexpr uint32_t kHolderDeviceEntries     = 16u;    // copies a layer
inline constexpr uint32_t kHolderDeviceFixedAt     = 16u;    // the fixed work, two words
inline constexpr uint32_t kHolderDeviceMostExperts = 1024u;  // an id has 10 bits
inline constexpr uint32_t kHolderDeviceMostSlots   = 128u;   // local slots the program tells apart
inline constexpr uint32_t kHolderDeviceMostCopies  = 8u;     // of them, copies a card and layer
static_assert(kHolderMostPerLayer <= kHolderDeviceEntries && kHolderMostCards <= 8u);

// Whether the program can hold the list: 2, 4 or 8 cards, ids and slots in their bits.
inline bool holder_device_fits(const HolderTable& t) noexcept {
    const uint32_t cards = t.list.cards;
    return (cards == 2u || cards == 4u || cards == 8u) && t.list.experts <= kHolderDeviceMostExperts &&
           t.list.most_slots() <= kHolderDeviceMostCopies && t.n_local + t.list.most_slots() <= kHolderDeviceMostSlots;
}

inline uint32_t holder_device_entry(uint32_t expert, uint32_t owner, uint32_t extra, uint32_t slot) noexcept {
    return expert | (owner << 10u) | (extra << 13u) | (slot << 16u);
}

// Second copies in a recorded few row chain: every layer's words, back to back, and the records a card may hold behind a
// layer's own. No words: the chain runs without copies.
struct HolderDeviceCopies {
    uint64_t words_va = 0ULL;
    uint32_t rows     = 0u;

    bool     on() const noexcept { return words_va != 0ULL; }
    uint64_t layer_words_va(uint32_t layer) const noexcept {
        return words_va + uint64_t(layer) * kHolderDeviceWords * sizeof(uint32_t);
    }
};

// Every layer's words, the first `depth` copies of each; `fixed`: the fixed work of each card (at most 255 a card).
inline std::vector<uint32_t> holder_device_words(const HolderTable& t, uint32_t depth, const std::vector<uint32_t>& fixed) {
    const HolderList&     hl = t.list;
    std::vector<uint32_t> words(size_t(hl.layers) * kHolderDeviceWords, 0u);
    for (uint32_t l = 0u; l < hl.layers; ++l) {
        uint32_t* const w     = &words[size_t(l) * kHolderDeviceWords];
        const uint32_t  begin = hl.layer_begin[l];
        const uint32_t  n     = std::min({hl.layer_begin[l + 1u] - begin, depth, kHolderDeviceEntries});
        std::fill(w, w + kHolderDeviceEntries, ~0u);
        for (uint32_t i = 0u; i < n; ++i) {
            const HolderEntry& e = hl.entries[begin + i];
            w[i] = holder_device_entry(e.expert, e.expert % hl.cards, e.extra, t.extra_slot[begin + i]);
        }
        for (uint32_t c = 0u; c < hl.cards && c < fixed.size(); ++c) {
            w[kHolderDeviceFixedAt + c / 4u] |= (fixed[c] & 0xFFu) << (8u * (c % 4u));
        }
    }
    return words;
}

}  // namespace banz::core::experts
