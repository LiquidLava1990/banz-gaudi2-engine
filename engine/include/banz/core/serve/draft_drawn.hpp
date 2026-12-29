// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_DRAFT_DRAWN=1: a drafter that plans its own depths gives drafts to chats that draw their words (temperature
// above 0) too, by the same rows or prices as a greedy chat's. A draft is the drafter's first pick; the core's check
// (core/drafts/spec_verify.hpp) keeps it by its chance under the chat's own settings and else draws from what is left of
// them, so the words keep exactly the shares of drawing without drafts, but the same seed writes another text than without.
// Not for a chat with a vocabulary mask or an answer format. Unset, empty or "0": off, drawn chats get no drafts.
// "turns", for a test that holds both in one start: off for the first chats, then the other way round each time chats
// write of which none wrote in the step before, one line each.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::serve::draft_drawn {

enum class Mode : uint8_t { kOff, kOn, kTurns };

// The switch; another word is off and `err` says why.
inline Mode from_env(std::string& err) {
    err.clear();
    const char*            v = std::getenv("BANZ_CORE_DRAFT_DRAWN");
    const std::string_view s = v == nullptr ? "" : v;
    if (s == "1") return Mode::kOn;
    if (s == "turns") return Mode::kTurns;
    if (!s.empty() && s != "0") err = "BANZ_CORE_DRAFT_DRAWN=\"" + std::string(s) + "\" is not 0, 1 or turns";
    return Mode::kOff;
}

// Whether drawn chats draft now. step() is told the chats that write, once a step.
class Side {
public:
    void set(Mode mode) noexcept { turns_ = mode == Mode::kTurns, on_ = mode == Mode::kOn; }
    bool on() const noexcept { return on_; }
    void step(const std::vector<uint64_t>& chats) {
        if (!turns_ || chats.empty()) return;  // a step of prompts alone is no turn
        const bool others = std::none_of(chats.begin(), chats.end(), [this](uint64_t c) { return std::find(last_.begin(), last_.end(), c) != last_.end(); });
        if (others) {
            on_ = count_ > 0u && !on_;
            std::fprintf(stderr, "[DRAFT_DRAWN] turn %u from chat %llu: %s\n", ++count_, static_cast<unsigned long long>(chats[0]), on_ ? "on" : "off");
        }
        last_ = chats;
    }

private:
    std::vector<uint64_t> last_;
    uint32_t              count_ = 0u;
    bool                  turns_ = false, on_ = false;
};

}  // namespace banz::core::serve::draft_drawn
