// The shared expert in the route wait (BANZ_CORE_SHARED_IN_ROUTE_ROWS=N, default 0 = off).
//
// A layer's router runs on the card, then the host reads its picks, sorts the rows by expert and launches the routed
// experts; for that time the card has nothing to do. The shared expert reads the router's own input and no pick. Off, it
// runs behind the routed experts, on the last card's path to the layer's sum. In steps of up to N rows it is queued right
// behind the router instead, before the host waits: the sum then leaves as soon as the last card's routed experts are
// done. Same launches on the same bytes, other order.
//
// Its two outputs need places of their own, because the plan gives their usual places to routed buffers until the
// routed experts are done. So the reader of the shared output (the combine behind the sum) has to be told the new place, in
// every layer that moved and in no other: first_misread_layer checks that, and a step with a misread layer is refused.
// Only the main graph tells its readers; other graphs (drafts) are never moved. Prompt pieces hide the shared expert
// beside the sum and are never moved either (kSharedInRouteMaxRows).
#pragma once

#include "banz/core/ab_switch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace banz::core::experts {

inline constexpr const char* kSharedInRouteEnv     = "BANZ_CORE_SHARED_IN_ROUTE_ROWS";
inline constexpr uint32_t    kSharedInRouteMaxRows = 128u;

// false for a malformed text; a row count over the ceiling is the ceiling.
inline bool read_shared_in_route_rows(const std::string& text, uint32_t& out) {
    uint32_t v = 0u;
    if (!ab::parse_u32(text, v)) return false;
    return (out = std::min(v, kSharedInRouteMaxRows)), true;
}

// 0 (off) for an unset, empty or malformed text.
inline uint32_t parse_shared_in_route_rows(const char* text) {
    uint32_t v = 0u;
    return text != nullptr && read_shared_in_route_rows(text, v) ? v : 0u;
}

inline ab::Live<uint32_t> g_shared_in_route_turns{kSharedInRouteEnv, read_shared_in_route_rows};

inline uint32_t own_shared_in_route_rows() {
    static const uint32_t own = parse_shared_in_route_rows(std::getenv(kSharedInRouteEnv));
    return own;
}

// Read once a process, or this block's side when the two forms take turns (BANZ_CORE_AB).
inline uint32_t shared_in_route_rows() { return g_shared_in_route_turns.pick(own_shared_in_route_rows()); }

// The largest row count either side takes: what the two buffers are sized for, once, so no side makes them anew.
inline uint32_t shared_in_route_ceiling() {
    uint32_t most = 0u;
    (void)g_shared_in_route_turns.any(own_shared_in_route_rows(), [&most](uint32_t v) {
        most = std::max(most, v);
        return false;
    });
    return most;
}

inline constexpr bool takes_shared_in_route(uint32_t rows, uint32_t max_rows, bool main_graph) noexcept {
    return main_graph && rows != 0u && rows <= max_rows;
}

// The first of `layers` layers whose shared output is written to `moved_to` and not read there, or read there and not
// written; -1: none. `read_va(layer)` = the new place its reader was told, 0 for the usual one.
template <class ReadVa>
int32_t first_misread_layer(const std::vector<uint8_t>& moved, size_t layers, uint64_t moved_to, ReadVa&& read_va) {
    for (size_t l = 0u; l < layers; ++l) {
        const uint64_t written = l < moved.size() && moved[l] != 0u ? moved_to : 0u;
        if (read_va(static_cast<int32_t>(l)) != written) return static_cast<int32_t>(l);
    }
    return -1;
}

}  // namespace banz::core::experts
