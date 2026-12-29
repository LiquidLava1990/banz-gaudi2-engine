// SPDX-License-Identifier: Apache-2.0
// What the serve loop knows of a model's tokens, the same loop for every model: its end of reply tokens, how a
// chat's last token reaches the client, and its thinking rule (the flag a sent token carries and the state after it).
// The model gives these; the loop has no token ids of its own. A model may also give its draw rule (the sampler its
// own loop uses), so a chat that samples gets the same tokens on the core loop.
#pragma once

#include "banz/core/serve/request.hpp"
#include "banz/core/serve/think_guard.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace banz::core::serve {

// One drawn token, its probability and log probability; token -1: the row could not be drawn (not finite).
struct Drawn {
    int32_t token   = -1;
    double  prob    = 1.0;
    double  logprob = 0.0;
};

// One output row a chat's own settings draw, as a card sees it: a card that draws the row itself (its row sampler, its
// top candidates) puts the draw into `drawn`, the very token ModelFacts::draw gives for that row (-1: no finite value);
// a card that does not hands the row's logits and the loop draws. Penalties need the chat's tokens: such a row is the
// loop's.
struct RowAsk {
    const Request*       req  = nullptr;
    uint64_t             step = 0u;  // the tokens the chat sent before this row's token
    std::optional<Drawn> drawn{};
};

struct ModelFacts {
    std::vector<int32_t> end_tokens;
    // true: a chat's last token (the end token on a stop, the last written one at max tokens) goes as a token frame
    // of its own, with its prob, and the done frame after it carries no token; the done frame's thinking flag is the
    // state after that token. false: a stop's done frame carries no token, a length's carries the last token.
    bool token_frame_before_done = false;
    // The thinking state before the first sent token, from the prompt.
    std::function<bool(const std::vector<int32_t>& prompt)> thinking_at_start;
    // The thinking flag of sent token `tok`; `state` moves on to the state after it.
    std::function<bool(int32_t tok, bool& state)> think_step;
    // The model's draw of step `step` of `req` from one row of logits, `held` the tokens its chat holds (prompt and
    // sent), `logit_scale` the row's scale as the card handed it (BatchStepper::logit_scale; the sampler applies it,
    // one rounding). Empty: the loop's own draw. Set: every chat that samples, has penalties or a vocabulary mask
    // draws here from its full row (no draft verify for it).
    std::function<Drawn(const Request& req, const std::vector<float>& logits, std::span<const int32_t> held,
                        uint64_t step, float logit_scale)>
        draw;
    // The most rows a prompt piece of a chat with `prompt_tokens` holds (0: no bound of the model's own). Empty: the
    // scheduler's piece size alone.
    std::function<uint32_t(size_t prompt_tokens)> piece_rows;
    // Tokens that open a message the model did not write (a user, tool or later system turn); each appears in a
    // prompt only where its chat template opens one. Empty: the loop knows no turn start from the tokens.
    std::vector<int32_t> turn_open_tokens;
    // The token that closes the thinking (-1: none named); a chat with an answer format needs it.
    int32_t think_close = -1;
    // The tokens that open the model's thinking and those that close it (think_guard.hpp). Empty: no guard for it.
    think_guard::Marks think_marks;

    // The position of the last turn opening token in `prompt` (where its last message starts); 0 when none.
    uint32_t last_turn_start(const std::vector<int32_t>& prompt) const noexcept {
        if (turn_open_tokens.empty()) return 0u;
        for (size_t i = prompt.size(); i > 0u; --i) {
            const int32_t tok = prompt[i - 1u];
            if (std::find(turn_open_tokens.begin(), turn_open_tokens.end(), tok) != turn_open_tokens.end()) {
                return static_cast<uint32_t>(i - 1u);
            }
        }
        return 0u;
    }

    // The chat draws on the host (else the card's greedy token is its token).
    bool draws_on_host(const Request& req) const noexcept {
        const bool sampled = req.sampling.temperature > 1e-6f;
        if (!draw) return sampled;
        return sampled || req.sampling.has_penalties() || req.vocab_bitmask.present;
    }
    bool is_end(int32_t tok) const noexcept {
        return std::find(end_tokens.begin(), end_tokens.end(), tok) != end_tokens.end();
    }
    bool thinking_after(const std::vector<int32_t>& prompt) const {
        return thinking_at_start ? thinking_at_start(prompt) : false;
    }
    bool step_thinking(int32_t tok, bool& state) const {
        if (think_step) return think_step(tok, state);
        return state;
    }
};

// The rule of a model with one opening and one closing thinking token, read from the prompt's last token: a sent
// token carries the state before it (the opening token is not thinking, the closing one is).
inline ModelFacts facts_last_token_thinking(std::vector<int32_t> end_tokens, int32_t open, int32_t close) {
    ModelFacts f;
    f.end_tokens        = std::move(end_tokens);
    f.think_close       = close;
    f.think_marks       = {{open}, {close}};
    f.thinking_at_start = [open](const std::vector<int32_t>& p) { return !p.empty() && p.back() == open; };
    f.think_step        = [open, close](int32_t tok, bool& state) {
        const bool was = state;
        state          = tok == open || (state && tok != close);
        return was;
    };
    return f;
}

// `f` with the model's turn opening tokens (ModelFacts::turn_open_tokens).
inline ModelFacts with_turn_opens(ModelFacts f, std::vector<int32_t> opens) {
    f.turn_open_tokens = std::move(opens);
    return f;
}

}  // namespace banz::core::serve
