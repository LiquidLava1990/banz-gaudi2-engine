// SPDX-License-Identifier: Apache-2.0
// The step sizes a row decoder meets first, so that their chains are built before a chat waits for them. A size builds its
// chains at its first step; a first prompt of 1,000 tokens meets three or four new ones. Nothing here launches.
// Model free: the shape of the server is a set of fields.
#pragma once

#include "banz/core/decoder/decoder_kv.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::decoder {

struct WarmShape {
    uint32_t slots = 0u, max_rows = 0u;
    uint32_t prompt_rows   = 0u;  // of prompt pieces beside writing chats
    uint32_t context       = 0u;
    uint32_t prompt_tokens = 0u;  // the longest prompt to be ready for; 0: none
    uint32_t checked_rows  = 0u;  // a chat brings with its drafts where they share a reader (shared_checks.hpp); 0: they do not
    uint32_t solo_rows     = 0u;  // of a prompt's step while nobody writes; 0: max_rows
};

struct WarmStep {
    std::vector<StepRow> rows;
    uint32_t             logit_rows = 0u;
};

// One chat's prompt in full steps and every size its last piece can have; then 1 to `slots` chats that write, alone and
// beside a prompt piece of `prompt_rows` and of all the rows left; last, 1 to `slots` chats that check `checked_rows` each. Steps of the same size and key bucket repeat: DecoderRank::prepare builds each once.
std::vector<WarmStep> warm_steps(const WarmShape& s);

// BANZ_CORE_DECODER_WARM=<prompt tokens>: the server builds the chains of warm_steps before it is ready. Off by default
// (0). False with a reason: not a number.
bool warm_tokens_from(const std::string& text, uint32_t& tokens, std::string* err);

}  // namespace banz::core::decoder
