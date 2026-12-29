// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_DSPINE2=1 (batch_loop.hpp includes this only then): which writers of a protocol v2 step the block draft
// sidecar verifies, how many chats one verify call takes, and the pick each kept row commits. Pure rules: no state, no
// switch read, no model named. The loop gathers the facts (BatchLoop::sidecar_writer) and acts on the answers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace banz::core::serve::sidecar_route {

inline constexpr uint32_t kBlock     = 8u;   // drafts of one sidecar block (gamma); with the anchor 9 rows
inline constexpr uint32_t kChats     = 8u;   // chats of one verify call unless set (the port's default capacity)
inline constexpr uint32_t kMostChats = 16u;  // chats of one verify call at most (the stage runner plans 1 to 16)

// The step as a whole: any of these keeps every writer on the target.
struct Step {
    bool prompt_pieces = false;  // prompt rows ride in the step (the sidecar verifies decode only steps)
    bool order_hook    = false;  // the read and write order hook plans the step and must see every writer write
    bool given_texts   = false;  // the given text tool rewrites the card's picks after the step
};

// One writer of the step, as the loop sees it.
struct Writer {
    uint32_t depth       = 0u;     // its planned depth: SpecDecoder::depth or the drafter's plan, guard and plan caps on
    bool     card_greedy = false;  // takes the card's greedy token (no draw on the host)
    bool     format      = false;  // an answer format, held or still thinking (a cut after publish is impossible)
    bool     masked      = false;  // a vocabulary mask
    bool     penalties   = false;  // presence, frequency or repetition penalty
    float    temperature = 0.0f;
    int32_t  anchor      = -1;     // the token it feeds this step
    bool     anchor_ok   = false;  // the anchor lies inside the vocab and is no end token
};

[[nodiscard]] constexpr bool step_closed(const Step& s) noexcept {
    return s.prompt_pieces || s.order_hook || s.given_texts;
}

// True when the writer's whole greedy block of 8 verifies on the sidecar; false keeps it on the target alone.
[[nodiscard]] constexpr bool takes(const Writer& w) noexcept {
    return w.depth == kBlock && w.card_greedy && !w.format && !w.masked && !w.penalties && !(w.temperature > 0.0f) &&
           w.anchor >= 0 && w.anchor_ok;
}

// Chats of one verify call: kChats for 0, else `want` up to kMostChats.
[[nodiscard]] constexpr uint32_t group_chats(uint32_t want) noexcept {
    return want == 0u ? kChats : std::min(want, kMostChats);
}

// The picks of a lane's kept rows 0 .. accepted: the kept drafts, then the correction or bonus (`emitted`, in the
// verify outcome's order). After a stop the end token is the last emitted one, and a row past it gets -1 (no finite
// pick: only that chat could end), never a stale token.
inline void picks(std::span<const int32_t> emitted, uint32_t accepted, std::vector<int32_t>& out) {
    out.assign(size_t(accepted) + 1u, -1);
    std::copy_n(emitted.begin(), std::min(emitted.size(), out.size()), out.begin());
}

}  // namespace banz::core::serve::sidecar_route
