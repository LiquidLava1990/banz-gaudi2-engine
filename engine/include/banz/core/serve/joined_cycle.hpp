// SPDX-License-Identifier: Apache-2.0
// The joined cycle: ONE card call that verifies a writer's anchor and the drafts after it, accepts on the card, keeps
// the accepted rows and drafts the next block, as a model's engine may offer it beside the two call form (a draft
// call, then a verify step the loop accepts and settles). The loop asks for it when exactly one chat writes, no prompt
// piece rides in the step, the chat takes the card's greedy token and its drafter planned a block for it. The card may
// decline (nothing moved): the loop then takes the two call form for that step. The card keeps a draft while it equals
// the card's greedy token of the row before; it may stop earlier (an end token, the chat's budget), and the kept tokens
// are then still the greedy tokens, so the chat's text is the same either way. An engine whose drafts ride behind its
// verify step offers the same call: the next block is its own business, the loop sees only what was kept.
#pragma once

#include "banz/core/serve/model_facts.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace banz::core::serve {

// A card that draws a chat's tokens itself (PieceCardOps::joined_draws) also takes one whose settings draw them.
struct JoinedAsk {
    uint32_t seat   = 0u;
    uint32_t pos    = 0u;  // the anchor's position
    int32_t  anchor = 0;   // the token fed at `pos` (the chat sent it already)
    uint32_t rows   = 0u;  // the block: the anchor and rows - 1 drafts
    uint32_t budget = 0u;  // tokens the chat may still send
    // A chat whose settings draw its tokens (null: the card's greedy token): its request, the tokens it sent and the
    // tokens it holds before the anchor. The card draws row i as step + i and keeps drafts while the draw equals them.
    const Request*           req  = nullptr;
    uint64_t                 step = 0u;
    std::span<const int32_t> held{};
};

struct JoinedOut {
    bool                 declined = true;  // the card ran nothing; the fields below are unset
    std::vector<int32_t> drafts;           // the drafts the card verified after the anchor (rows - 1)
    uint32_t             accepted = 0u;    // drafts kept: the card committed the anchor and drafts[0, accepted)
    int32_t              next     = -1;    // the card's greedy token after the kept rows (-1: no finite value)
    std::vector<Drawn>   picks;            // a chat that draws: the draw of every kept row (accepted + 1)
};

}  // namespace banz::core::serve
