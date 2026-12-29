// SPDX-License-Identifier: Apache-2.0
// The cards of banz_decoder_serve replaced by written replies (--stand-in FILE), for the rehearsal of a card session:
// request lines, scheduler, prompt pieces, stepper, softcap, end tokens and frames are the real program's; only the step
// is made up. It says nothing about a card, a speed or a model's answers.
//
// FILE: the core's form of written replies (banz/core/serve/stand_in.hpp).
#pragma once

#include "banz/core/decoder/block_drafter_rank.hpp"
#include "banz/core/decoder/card_room.hpp"
#include "banz/core/decoder/decoder_serve.hpp"
#include "banz/core/serve/stand_in.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace banz::decoder_card {

class StandIn {
public:
    bool load(const std::string& path, uint32_t vocab, std::string& err) {
        vocab_ = vocab;
        err    = replies_.load(path, vocab);
        return err.empty();
    }

    // DecoderStepper::Step: keeps each chat's tokens by position, then gives the first `logit_rows` rows the token
    // after their own position: a check of drafts has several rows of a chat.
    bool step(std::span<const core::decoder::StepRow> rows, uint32_t logit_rows,
              std::vector<std::vector<float>>& logits, std::string* err) {
        for (const auto& r : rows) {
            Ids& text = texts_[r.slot];
            text.resize(static_cast<size_t>(r.position));  // position 0 is a new chat
            text.push_back(r.token);
        }
        logits.assign(logit_rows, {});
        for (uint32_t i = 0u; i < logit_rows; ++i) {
            Ids           upto = texts_[rows[i].slot];
            upto.resize(static_cast<size_t>(rows[i].position) + 1u);
            const int32_t next = replies_.next_token(upto);
            if (next < 0 || static_cast<uint32_t>(next) >= vocab_) return *err = "stand-in: no reply for a chat", false;
            logits[i].assign(vocab_, 0.0f);
            logits[i][static_cast<size_t>(next)] = 20.0f;
        }
        return true;
    }

    // DecoderDrafts::Draft: the reply's next tokens after each seat's last one, every fifth position wrong.
    bool draft(std::span<const core::decoder::DraftSeat> seats, uint32_t depth, std::vector<std::vector<int32_t>>& out) {
        out.assign(seats.size(), {});
        for (size_t s = 0u; s < seats.size(); ++s) {
            Ids text = texts_[seats[s].slot];
            text.resize(static_cast<size_t>(seats[s].position));
            text.push_back(seats[s].token);
            for (uint32_t i = 0u; i < depth; ++i) {
                const int32_t next = std::max(0, replies_.next_token(text));
                out[s].push_back(text.size() % 5u == 0u ? (next + 1) % static_cast<int32_t>(vocab_) : next);
                text.push_back(next);
            }
        }
        return true;
    }

    // The room of a card that holds the pack and nothing else: a real one has a little less.
    uint64_t free_bytes() const noexcept { return room_.free_bytes(); }
    void     hold(uint64_t bytes) noexcept { room_.take(bytes); }

private:
    using Ids = core::serve::stand_in::Ids;

    core::serve::stand_in::Replies replies_;
    std::map<int32_t, Ids>         texts_;
    uint32_t                       vocab_ = 0u;
    core::decoder::CardRoom        room_;
};

}  // namespace banz::decoder_card
