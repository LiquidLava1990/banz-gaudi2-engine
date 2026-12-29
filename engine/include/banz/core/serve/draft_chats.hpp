// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_DRAFT_CHATS=<n>: no chat drafts in a step in which more than n chats write; at n and below the drafter plans
// as it does without the switch (its own rule, BANZ_CORE_DRAFT_ROWS or measured prices), so drafts come back when chats
// leave. For cards where drafts of many chats give a little more together and take it from the slowest chat. The core's
// accept (spec_decoder.hpp) reads it for every drafter. Counts 1 to 64; unset, empty or "0": off. No model here.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace banz::core::serve::draft_chats {

inline constexpr uint32_t kMostCount = 64u;

// The bound, 0 without one; a misspelt value is no bound and `err` says why.
inline uint32_t from_env(std::string& err) {
    err.clear();
    const char* v = std::getenv("BANZ_CORE_DRAFT_CHATS");
    if (v == nullptr || *v == '\0') return 0u;
    uint32_t n = 0u;
    for (const char c : std::string_view(v)) {
        if (c < '0' || c > '9' || (n = n * 10u + uint32_t(c - '0')) > kMostCount) {
            err = std::string("BANZ_CORE_DRAFT_CHATS=\"") + v + "\" is not a count of chats from 0 to 64";
            return 0u;
        }
    }
    return n;
}

// The tighter of two bounds, 0 being none.
inline uint32_t tighter(uint32_t a, uint32_t b) noexcept { return a == 0u || (b != 0u && b < a) ? b : a; }

}  // namespace banz::core::serve::draft_chats
