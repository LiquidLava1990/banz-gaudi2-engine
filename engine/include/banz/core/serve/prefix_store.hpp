// SPDX-License-Identifier: Apache-2.0
// A model's own prefix store on the serve loop: saved chat states (in card or host memory) that a new chat starts
// from instead of reading its whole prompt. The model keeps the states, their keys and their memory; the loop asks it
// for a seat and a restore at admission, cuts the prompt's pieces at the marks it names (a state is only whole at the
// end of a piece) and has it save there and at the prompt's end, and forwards the server's evictions. A model whose
// state cannot be cut back (a recurrent state) needs this: the loop's own reuse (truncate room) stays off for it.
// The stepper hands it out (BatchStepper::prefix_store, nullptr: none, every step as before).
#pragma once

#include "banz/core/serve/request.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace banz::core::serve {

// What a save kept: the id the done frame carries, its bytes and whether a chat with drafts can start from it.
struct PrefixSaved {
    uint64_t checkpoint_id   = 0ULL;
    uint64_t bytes           = 0ULL;
    bool     spec_compatible = false;
};

struct PrefixStoreOps {
    // The seat a chat of key `ids` should take among the open ones (`open[s]` != 0), -1: the loop picks.
    std::function<int32_t(const Request& req, std::span<const int32_t> ids, std::span<const uint8_t> open)> seat;
    // Puts the longest saved prefix of `ids` (at most `limit` tokens) on `seat`; the tokens it holds now, 0: none
    // (the seat is then reset as for a fresh chat).
    std::function<uint32_t(uint32_t seat, const Request& req, std::span<const int32_t> ids, uint32_t limit)> restore;
    // Positions past `from` and below the prompt's end where a piece must end so its state is saved (ascending).
    std::function<std::vector<uint32_t>(const Request& req, std::span<const int32_t> ids, uint32_t from)> marks;
    // Saves `seat`'s state after the first `n` tokens of `ids`; false: nothing kept.
    std::function<bool(uint32_t seat, const Request& req, std::span<const int32_t> ids, uint32_t n, PrefixSaved& out)>
        save;
    // The server drops checkpoint `id`: the states it named are gone; how many.
    std::function<size_t(uint64_t id)> evict;
};

}  // namespace banz::core::serve
