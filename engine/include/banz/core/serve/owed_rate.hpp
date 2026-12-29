// SPDX-License-Identifier: Apache-2.0
// What a prompt that is read beside writing chats is owed, kept by the clock. Chats that check drafts there write faster, but
// their next questions then come sooner and take the prompt's rows, step sizes that change have their images built anew, and the
// end of a question may run at twice its rows. A price table saw none of that, so here the prompt's own progress is timed. Steps:
//
//   plain   as without this rule, kBlock in a row of every kEvery: they time what the prompt would get. Those that built an image
//           are no measure of the others, so the fastest kTimed of the last kLast count
//   mixed   one prompt's rows, kWide usual pieces, the shortest prompt first, and drafts for half the writers
//   behind  the same rows of the oldest prompt, and drafts for the writers whose turn it is: one step in kTurn
//
// Behind: the oldest prompt has fewer rows than plain steps would have read of it by now, over kMostWait. That is all they read
// in the time, less what the other prompts read; chats that wrote more than plain steps write also asked for more, so
// those rows count only by the plain steps' share of the tokens.
//
// Nobody is passed over: writers have their drafts in turns (DraftTurns), and a question goes before all others once plain
// steps, which read in turns, would have read it in kLate of the time it has waited (Turns::late).
//
// One prompt a step: the end of one filled up with another's rows would be a new image for each length, and twice the rows.
// The account starts anew with each oldest prompt. Off by default: BANZ_CORE_PROMPT_OWED=1, with BANZ_CORE_DRAFT_BESIDE=1.
// Header only, model free.
#pragma once

#include "banz/core/serve/batch_sched.hpp"
#include "banz/core/serve/draft_prices.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::serve::owed_rate {

inline constexpr double   kMostWait = 1.00;  // of the plain time; the first word is held to 1.2, the rest is for what a clock sees late
inline constexpr uint32_t kWide     = 2u;
inline constexpr size_t   kBlock = 2u, kLast = 8u, kTimed = 5u;  // writers have no drafts in a block: a long one is a pause
inline constexpr uint64_t kEvery = 64u;
inline constexpr uint32_t kTurn = 4u;  // behind, a writer has drafts every so many steps
inline constexpr double   kLate   = 0.75;  // of the time in which plain steps, reading in turns, would have read a question

inline bool asked() noexcept {
    const char* v = std::getenv("BANZ_CORE_PROMPT_OWED");
    return v != nullptr && std::string_view(v) == "1";
}

// The clock of the oldest prompt.
class Account {
public:
    // Before each step: what the last one, which began at `from` and took `ms`, all of it, did for prompts and writers.
    void took(const sched::PromptLoad& from, const sched::PromptLoad& now, double ms, bool plain) {
        if (from.oldest != id_) id_ = from.oldest, all_ = {}, got_ = 0.0;
        if (from.oldest == 0u) return;
        const Sum one{double(now.rows_read - from.rows_read), double(now.tokens - from.tokens), ms};
        if (plain && from.writers > 0u) sample(one);
        all_.add(one);
        if (now.oldest == from.oldest) got_ += double(now.oldest_read - from.oldest_read);
    }
    double plain_rate() const noexcept { return timed() ? plain_.rows / plain_.ms : 0.0; }  // rows per ms, of all prompts
    bool   timed() const noexcept { return plain_.ms > 0.0; }
    double rows() const noexcept { return got_; }
    double ms() const noexcept { return all_.ms; }
    // The rows plain steps would have read of the oldest prompt by now.
    double plain_rows() const noexcept {
        if (!timed()) return 0.0;
        const double steps = all_.ms / plain_.ms, tokens = plain_.tokens * steps;
        const double asked = all_.tokens > tokens ? tokens / all_.tokens : 1.0;
        return plain_.rows * steps - asked * (all_.rows - got_);
    }
    bool behind(uint64_t oldest) const noexcept { return oldest != id_ || !timed() || got_ * kMostWait < plain_rows(); }

private:
    struct Sum {
        double rows = 0.0, tokens = 0.0, ms = 0.0;
        void   add(const Sum& s) noexcept { rows += s.rows, tokens += s.tokens, ms += s.ms; }
    };
    void sample(const Sum& one) {
        last_[seen_++ % kLast] = one;
        const size_t     n = std::min<size_t>(seen_, kLast);
        std::vector<Sum> sorted(last_.begin(), last_.begin() + std::ptrdiff_t(n));
        std::sort(sorted.begin(), sorted.end(), [](const Sum& a, const Sum& b) { return a.ms < b.ms; });
        plain_ = {};
        for (size_t i = 0u; i < std::max<size_t>(1u, n * kTimed / kLast); ++i) plain_.add(sorted[i]);
    }

    uint64_t                id_ = 0u, seen_ = 0u;
    double                  got_ = 0.0;     // the oldest prompt's rows
    Sum                     all_, plain_;   // since it came; of the plain steps that count
    std::array<Sum, kLast> last_{};
};

// How the prompt that was the oldest until now was read, its last piece not counted.
struct Read {
    double   rows = 0.0, plain_rows = 0.0, ms = 0.0;
    uint64_t mixed = 0u, behind = 0u, plain = 0u;  // steps
};

// Beside prompt rows a step has no room for the drafts of many writers, and by price the best ones would always win it: the
// others got one row of each slow step, and stood still wherever a text has tokens that no reader sees. So they take turns: who
// had drafts the longest ago goes first, as many as fit, each with all the drafts it has room for. Few step sizes come of it.
class DraftTurns {
public:
    using Rows = std::function<uint32_t(std::span<const uint32_t>)>;  // what a step runs at, by the rows of each chat

    // The drafts of each chat, `deepest` at most, for `most` chats, in a step whose writers may run at `room` rows.
    std::vector<uint32_t> next(const std::vector<draft_prices::Chat>& chats, uint32_t most, uint32_t deepest, uint32_t room, const Rows& rows) {
        std::vector<size_t> order;
        for (size_t i = 0u; i < chats.size(); ++i) if (chats[i].room > 0u) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return last(chats[a]) < last(chats[b]); });
        std::vector<uint32_t> each(chats.size(), 1u), depths(chats.size(), 0u);
        if (order.size() > most) order.resize(most);
        for (const size_t i : order) {
            each[i] = deepest + 1u;
            if (rows(each) > room) break;
            depths[i] = std::min(deepest, chats[i].room);
        }
        ++step_;
        std::map<uint64_t, uint64_t> had;
        for (size_t i = 0u; i < chats.size(); ++i) had[chats[i].id] = depths[i] > 0u ? step_ : last(chats[i]);
        had_ = std::move(had);
        return depths;
    }

private:
    uint64_t last(const draft_prices::Chat& c) const { const auto it = had_.find(c.id); return it == had_.end() ? 0u : it->second; }
    std::map<uint64_t, uint64_t> had_;  // by chat: the step of its last drafts
    uint64_t                     step_ = 0u;
};

// The rule in a drafter that plans its own depths: asked before each step, it says which of the three that is.
class Turns {
public:
    using Now = std::function<double()>;  // ms

    void     set(bool on, Now now = {}) { on_ = on, now_ = now ? std::move(now) : Now(steady_ms); }
    bool     on() const noexcept { return on_; }
    bool     plain() const noexcept { return plain_; }
    // Prompt rows of the step now planned if drafts may go beside them, else 0. No other size is proven.
    uint32_t drafts_beside() const noexcept { return load_.oldest != 0u && !plain_ ? kWide * load_.piece : 0u; }
    // How many of `writers` have drafts in it: half, or behind as many as give each its turn. More would make every step longer,
    // also for those without.
    uint32_t drafters(uint32_t writers) const noexcept { return mixed_ ? (writers + 1u) / 2u : (writers + kTurn - 1u) / kTurn; }
    // Set by next() when another prompt is the oldest now, or none.
    const std::optional<Read>& finished() const noexcept { return finished_; }

    // Before a step is planned: the time since the last call belongs to the step planned then. None: a plain step.
    std::optional<sched::PromptTurn> next(const sched::PromptLoad& load) {
        const double now = now_(), ms = now - std::exchange(at_, now);
        account_.took(load_, load, ms, plain_);
        turns_pass(load, ms);
        finished_.reset();
        if (load.oldest != load_.oldest) finish();
        load_              = load;
        const bool reads   = load.oldest != 0u, behind = account_.behind(load.oldest);
        plain_             = reads && (!account_.timed() || ++steps_ % kEvery < kBlock);
        mixed_             = reads && !plain_ && !behind;
        if (reads) ++(plain_ ? read_.plain : mixed_ ? read_.mixed : read_.behind);
        if (!reads || plain_) return std::nullopt;
        return sched::PromptTurn{late(load), !mixed_, kWide * load.piece, true};
    }

private:
    // What each prompt would have by now of plain steps, which read all in turns.
    void turns_pass(const sched::PromptLoad& load, double ms) {
        std::map<uint64_t, double> due;
        const double               each = load_.reads.empty() ? 0.0 : account_.plain_rate() * ms / double(load_.reads.size());
        for (const auto& r : load.reads) {
            const auto it = due_.find(r.id);
            due[r.id]     = it == due_.end() ? 0.0 : it->second + each;
        }
        due_ = std::move(due);
    }
    // The prompt that is late the longest, the oldest aside: that one has its own account. 0: none.
    uint64_t late(const sched::PromptLoad& load) const {
        uint64_t id = 0u;
        double   most = kLate;
        for (const auto& r : load.reads) {
            const double part = r.id == load.oldest ? 0.0 : due_.at(r.id) / double(std::max(r.rows, 1u));
            if (part >= most) id = r.id, most = part;
        }
        return id;
    }
    void finish() {
        if (load_.oldest != 0u) read_.rows = account_.rows(), read_.plain_rows = account_.plain_rows(), read_.ms = account_.ms(), finished_ = read_;
        read_ = {};
    }
    static double steady_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    Account           account_;
    Now               now_ = steady_ms;
    sched::PromptLoad load_;  // when the last step was planned
    double            at_ = 0.0;
    bool              on_ = false, mixed_ = false, plain_ = false;
    uint64_t          steps_ = 0u;
    std::map<uint64_t, double> due_;  // by prompt: rows
    Read                read_;
    std::optional<Read> finished_;
};

}  // namespace banz::core::serve::owed_rate
