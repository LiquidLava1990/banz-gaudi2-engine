// Signal slot plan of a chain (core, any model). A chain counts its sync object slots per engine kind (TPC, MME) and
// gives each block a window of them: the block's own ops wait and signal inside the window, a producer the block waits
// on (a list built on the card, for example) signals the top slot of it, and a chain that keeps slots of its own from
// some slot up (sums inside the chain, say) ends its blocks' windows there. The model names the numbers: where the
// window starts, the engine kind's slot count and the slot its own chain keeps from.
// Header only.
#pragma once

#include <cstdint>
#include <vector>

namespace banz::core::chain {

// Slots [first, end) of one engine kind a chain leaves a block; `limit` is the kind's slot count.
struct SignalWindow {
    uint32_t first = 0u;
    uint32_t end   = 0u;
    uint32_t limit = 0u;
};

// The same window ending below `end` (a chain that keeps slots of its own from `end` up passes it).
constexpr SignalWindow ending_at(SignalWindow window, uint32_t end) noexcept {
    window.end = end;
    return window;
}

// True when the window holds `reserved` producer slots at its top and at least one slot below them for the block.
constexpr bool window_holds(const SignalWindow& window, uint32_t reserved) noexcept {
    return window.end <= window.limit && window.end > window.first + reserved;
}

// The block's own slots, first up to end less the `reserved` top ones; none (the block refuses) when the window does
// not hold them.
inline std::vector<uint8_t> block_slots(const SignalWindow& window, uint32_t reserved) {
    std::vector<uint8_t> slots;
    if (!window_holds(window, reserved)) return slots;
    for (uint32_t s = window.first; s < window.end - reserved; ++s) slots.push_back(static_cast<uint8_t>(s));
    return slots;
}

// The slot the `index`-th reserved producer signals, from the top down (the first one signals end - 1); -1 when the
// window does not hold that many producers.
constexpr int32_t producer_slot(const SignalWindow& window, uint32_t index = 0u) noexcept {
    return window_holds(window, index + 1u) ? static_cast<int32_t>(window.end - 1u - index) : -1;
}

}  // namespace banz::core::chain
