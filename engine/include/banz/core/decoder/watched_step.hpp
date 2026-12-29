// SPDX-License-Identifier: Apache-2.0
// A step some caller watches on every rank (DecoderCrew::step_watched). The caller's maker builds each rank's watch
// from that rank's card writer, on the rank's own thread. Model free. Without a maker a step is the plain step: the
// same empty watch as before, no call and no allocation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace banz::core::decoder {

// Writes `bytes` host bytes at address `va` of one rank's card; false with `err` set.
using CardPut = std::function<bool(uint64_t va, const void* host, uint64_t bytes, std::string* err)>;
// Builds one rank's watch of a step from that rank's card writer.
template <class Watch>
using WatchMaker = std::function<Watch(const CardPut& put)>;

// The watch a rank steps with: the empty watch without a maker, else the maker's watch for this rank's writer.
template <class Watch>
Watch watch_for(const WatchMaker<Watch>* make, const CardPut& put) {
    if (make == nullptr) return Watch{};
    return (*make)(put);
}

// True when every rank has a card writer (`Rank::put`). Else false, naming the first rank without one. A watched step
// asks this before any rank launches, so a refusal leaves every rank's rings as they were.
template <class Rank>
bool every_rank_puts(std::span<const Rank> ranks, std::string* err) {
    for (size_t r = 0u; r < ranks.size(); ++r) {
        if (ranks[r].put) continue;
        if (err != nullptr) {
            *err = "decoder crew: rank " + std::to_string(r) +
                   " has no card writer (CrewRank::put); its rank opener sets one before a watched step can run";
        }
        return false;
    }
    return true;
}

}  // namespace banz::core::decoder
