// SPDX-License-Identifier: Apache-2.0
// A way out of endless thinking, the same for every model's serve loop. Two rules, each its own switch, both off by
// default: a cap on a chat's thinking tokens (BANZ_CORE_THINK_CAP=<tokens>, or max_thinking_tokens of the request, which
// wins), and a loop exit (BANZ_CORE_THINK_LOOP=<times>:<least>): the thinking ends when its last tokens are the same
// passage of at least <least> tokens at least <times> in a row, looked at every kLoopEvery thinking tokens. Either one
// writes the model's own close of thinking (ModelFacts::think_close) in place of the model's picks; then the model goes
// on by itself. The tokens that open and close come from the start, as the end tokens do.
//
// With drafts: the guard writes only the pick after a check's last kept row (follows), so no kept row is ever taken back.
// room() bounds the chat's drafts so that a step ends at the count of thinking tokens a rule decides on, and leaves none
// while the close is written: a text is the same with and without drafts. A chat without a rule costs a test of `on()`.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::serve::think_guard {

inline constexpr uint32_t kLoopEvery   = 64u;   // thinking tokens from one look for a loop to the next
inline constexpr uint32_t kMostPassage = 512u;  // the longest passage looked for
inline constexpr uint32_t kMostTimes   = 64u;

struct Rule {
    uint32_t cap   = 0u;  // most thinking tokens of a chat; 0: no cap
    uint32_t times = 0u;  // times in a row a passage must stand; 0: no loop exit
    uint32_t least = 0u;  // tokens of the shortest passage

    bool on() const noexcept { return cap > 0u || times > 0u; }
};

// The model's tokens that open its thinking and those the guard writes to close it (the first alone ends the thinking).
struct Marks {
    std::vector<int32_t> open, close;
    bool                 known() const noexcept { return !open.empty() && !close.empty(); }
};

inline bool read_number(std::string_view s, uint32_t& out) noexcept {
    const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

// The rule of the two switches' values ("" and "0": off); none, with the reason in `err`, when one is misspelt.
inline std::optional<Rule> parse(std::string_view cap, std::string_view loop, std::string& err) {
    Rule r;
    if (!cap.empty() && !read_number(cap, r.cap)) {
        return err = "BANZ_CORE_THINK_CAP=" + std::string(cap) + " is no number of tokens", std::nullopt;
    }
    if (loop.empty() || loop == "0") return r;
    const size_t at   = loop.find(':');
    const bool   read = at != std::string_view::npos && read_number(loop.substr(0u, at), r.times) &&
                      read_number(loop.substr(at + 1u), r.least);
    if (!read || r.times < 3u || r.times > kMostTimes || r.least == 0u || r.least > kMostPassage) {
        return err = "BANZ_CORE_THINK_LOOP=" + std::string(loop) + " is not <times 3 to 64>:<least tokens 1 to 512>",
               std::nullopt;
    }
    return r;
}

// The rule of this start for a model with `marks`, one line when a switch is set. A misspelt value, or a model that
// names no thinking tokens, leaves the guard off and says so.
inline Rule from_env(const Marks& marks) {
    const auto text = [](const char* name) {
        const char* v = std::getenv(name);
        return std::string(v != nullptr ? v : "");
    };
    std::string err;
    const auto  rule = parse(text("BANZ_CORE_THINK_CAP"), text("BANZ_CORE_THINK_LOOP"), err);
    if (rule && !rule->on()) return {};
    if (rule && !marks.known()) err = "the model names no thinking tokens";
    if (!err.empty()) return std::fprintf(stderr, "[THINK-GUARD] off: %s\n", err.c_str()), Rule{};
    std::fprintf(stderr, "[THINK-GUARD] on: cap %u thinking tokens, loop %u times a passage of %u tokens or more (0: off)\n",
                 rule->cap, rule->times, rule->least);
    return *rule;
}

// The shortest passage of `least` tokens or more that stands `times` times in a row at the end of `said`; 0: none.
inline uint32_t passage_at_end(std::span<const int32_t> said, uint32_t times, uint32_t least) noexcept {
    if (times < 2u) return 0u;
    const size_t n = said.size(), most = std::min<size_t>(kMostPassage, n / times);
    for (size_t p = std::max(least, 1u); p <= most; ++p) {
        const size_t from = n - size_t(times) * p;
        size_t       i    = n - p;
        while (i > from && said[i - 1u] == said[i - 1u + p]) --i;
        if (i == from) return static_cast<uint32_t>(p);
    }
    return 0u;
}

// The guard of one chat: told of every pick in order, it hands back the token the chat sends.
class Chat {
public:
    Chat() = default;
    // `marks` outlives the chat (the loop's facts); the prompt tells whether the reply begins inside the thinking.
    Chat(Rule rule, uint32_t asked_cap, const Marks& marks, std::span<const int32_t> prompt) : rule_(rule) {
        if (asked_cap > 0u) rule_.cap = asked_cap;
        if (!rule_.on() || !marks.known()) return;
        marks_ = &marks;
        for (const int32_t tok : prompt) follow(tok);
        said_.clear();
        total_ = 0u;
    }

    bool on() const noexcept { return marks_ != nullptr; }

    // Most drafts of the chat's next step.
    uint32_t room() const noexcept {
        if (!on()) return UINT32_MAX;
        if (left_ > 0u) return 0u;
        uint32_t stop = UINT32_MAX;  // picks up to the next count a rule decides on; an answer after the thinking has none
        if (rule_.cap > total_ && (thinking_ || total_ == 0u)) stop = rule_.cap - total_;
        if (rule_.times > 0u && thinking_) stop = std::min(stop, kLoopEvery - uint32_t(said_.size() % kLoopEvery));
        return stop - 1u;
    }
    // `rows` kept rows of the step follow the one whose pick comes next: that pick stands.
    void follows(uint32_t rows) noexcept { more_ = rows > 0u; }

    // The model picked `tok` (`end`: an end token): the token the chat sends in its place, most often `tok` itself.
    int32_t pick(int32_t tok, bool end, uint64_t chat_id) {
        if (!on() || tok < 0) return tok;
        const std::vector<int32_t>& close = marks_->close;
        if (left_ == close.size() && (end || tok == close.front())) left_ = 0u;  // the model ends it by itself
        if (left_ > 0u && !more_) {
            if (left_ == close.size()) say(chat_id);
            tok = close[close.size() - left_];
            --left_;
            thinking_ = false;
            tail_.clear();
            return tok;
        }
        follow(tok);
        if (left_ == 0u) decide();
        return tok;
    }

private:
    void follow(int32_t tok) {
        if (thinking_) {
            thinking_ = tok != marks_->close.front();
            if (thinking_) said_.push_back(tok), ++total_;
            return;
        }
        const std::vector<int32_t>& open = marks_->open;
        tail_.push_back(tok);
        if (tail_.size() > open.size()) tail_.erase(tail_.begin());
        thinking_ = tail_ == open;
        if (thinking_) said_.clear(), tail_.clear();
    }
    void decide() {
        if (!thinking_) return;
        passage_          = 0u;
        const bool capped = rule_.cap > 0u && total_ >= rule_.cap;
        if (!capped && rule_.times > 0u && !said_.empty() && said_.size() % kLoopEvery == 0u) {
            passage_ = passage_at_end(said_, rule_.times, rule_.least);
        }
        if (capped || passage_ > 0u) left_ = marks_->close.size();
    }
    void say(uint64_t chat_id) const {
        const std::string why = passage_ > 0u ? "a passage of " + std::to_string(passage_) + " tokens stands " +
                                                    std::to_string(rule_.times) + " times in a row"
                                              : "the cap of " + std::to_string(rule_.cap);
        std::fprintf(stderr, "[THINK-GUARD] chat %llu: thinking closed after %u tokens, %s\n",
                     static_cast<unsigned long long>(chat_id), total_, why.c_str());
    }

    Rule                 rule_{};
    const Marks*         marks_    = nullptr;
    bool                 thinking_ = false;
    std::vector<int32_t> said_;         // the tokens of the thinking that is open
    std::vector<int32_t> tail_;         // outside it: the last tokens, up to those that open it
    uint32_t             total_   = 0u;  // thinking tokens of the chat
    uint32_t             passage_ = 0u;  // the loop's passage; 0: the cap
    size_t               left_    = 0u;  // tokens of the close still to write
    bool                 more_    = false;
};

}  // namespace banz::core::serve::think_guard
