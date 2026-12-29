// SPDX-License-Identifier: Apache-2.0
// When a chat gets its drafter back. A step that feeds the drafter nothing for a chat (a plain step: its row has no
// taps) takes the chat's drafter, since the drafter no longer holds every row before the chat's next anchor. With the
// switch on, the chat gets it back the next time it writes alone and would draft: the card clears the drafter's rows
// from the loss on and moves it to the chat's position (the model's part). A step of several writers gives nothing back.
// A failed draft call is no loss here (the drafter is broken for that chat, not behind). A seat reset (the chat ended,
// the seat goes to a new chat) drops a loss still pending: a new chat starts with a fresh drafter.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace banz::core::serve {

class DraftRearm {
public:
    explicit DraftRearm(bool on = false) noexcept : on_(on) {}

    bool on() const noexcept { return on_; }

    // `seat`'s drafter was left behind; it holds the rows before `pos`. A loss still pending keeps its earlier row.
    void lost(uint32_t seat, uint32_t pos) {
        if (seat >= lost_.size()) lost_.resize(size_t(seat) + 1u, kNone);
        if (lost_[seat] == kNone) lost_[seat] = pos;
    }
    // The seat's chat ended or the seat was reset: no loss pending.
    void forget(uint32_t seat) noexcept {
        if (seat < lost_.size()) lost_[seat] = kNone;
    }
    // The seat may get its drafter back in a step of `writers` writers.
    bool due(uint32_t seat, size_t writers) const noexcept { return on_ && writers == 1u && pending(seat); }
    // Takes the seat's loss: the row its drafter holds up to; none when nothing is pending.
    std::optional<uint32_t> take(uint32_t seat) noexcept {
        if (!pending(seat)) return std::nullopt;
        const uint32_t pos = lost_[seat];
        lost_[seat]        = kNone;
        return pos;
    }
    // The card gave the drafter back (`back`) or could not.
    void note(bool back) noexcept { ++(back ? back_ : failed_); }
    uint64_t back() const noexcept { return back_; }
    uint64_t failed() const noexcept { return failed_; }

private:
    static constexpr uint32_t kNone = UINT32_MAX;

    bool pending(uint32_t seat) const noexcept { return seat < lost_.size() && lost_[seat] != kNone; }

    bool                  on_;
    std::vector<uint32_t> lost_;
    uint64_t              back_ = 0u, failed_ = 0u;
};

}  // namespace banz::core::serve
