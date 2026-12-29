// SPDX-License-Identifier: Apache-2.0
// Common core: the drafts of each writing chat by measured price, in place of a table made by hand after a card session.
// It times steps and draft calls by the size they run at (a step of 9 rows may run as 12, a call for 3 chats as 4), counts
// which drafts each chat keeps by their place, and gives the next step the drafts with the most tokens a millisecond:
//
//   tokens  a chat's row, and each of its drafts by the chance that it and all before it are kept
//   price   the step at the size its rows run at, and one draft call at the size of the chats that get drafts
//
// So the drafts go to the chats that keep them (a text that repeats itself), and a chat that keeps none costs nothing.
// Start: a chat count takes plain steps until its plain size is timed, then the rows of BANZ_CORE_DRAFT_ROWS until their size
// is timed. Drafts must gain kGain over plain steps. A chat without drafts gets a few now and then, so that a text which
// begins to repeat is seen; those tries cost at most one part in kTryShare of the time.
// Beside prompt pieces (Ask::beside) a step also takes what the pieces take, measured by their rows: that time is paid with or
// without drafts, so drafts win sooner there. But a longer step also holds up the chats that read and those that keep no drafts:
// there the plan with the best geometric mean of all chats' speeds is taken, a reader's speed being its rows a step. Such steps
// time no size of the writers' own; what they lack is guessed.
// Off by default: BANZ_CORE_DRAFT_PRICE=1 (with BANZ_CORE_DRAFT_ROWS, whose deepest entry stays the deepest check).
// THE SIZE OF A STEP THEN DEPENDS ON MEASURED TIMES: a greedy text may part from another run's at near ties, as it does
// between two chat counts. Header only, model free.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <numeric>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::serve::draft_prices {

inline constexpr uint32_t kMostDrafts = 15u;    // draft_rows.hpp's 16 rows
inline constexpr double   kGain       = 1.05;   // drafts below this gain are not worth the risk of a loss
inline constexpr double   kTryShare   = 50.0;   // tries take at most 1 part in 50 of the time
inline constexpr uint32_t kTryDrafts  = 7u;
inline constexpr double   kChatFade   = 0.95;   // a chat's check counts half after 13 more
inline constexpr double   kPoolFade   = 0.99;
inline constexpr double   kPoolWeight = 1.0;    // checks the pool's chance counts for in a chat's own
inline constexpr double   kFirstGuess = 0.7;    // the chance to keep a draft before any check
inline constexpr double   kDeepWeight = 4.0;    // in groups: checks the place before counts for in the next one's chance

inline bool asked() {
    const char* v = std::getenv("BANZ_CORE_DRAFT_PRICE");
    return v != nullptr && std::string_view(v) == "1";
}

// The time of a launch by its size: the middle of the last kKept, without the first one, which builds the chains.
class Clock {
public:
    static constexpr size_t kKept = 9u;

    void add(uint32_t size, double ms) {
        Times& t = times_[size];
        if (t.seen++ == 0u) return;
        t.last[(t.seen - 2u) % kKept] = ms;
        const size_t             n = std::min<size_t>(t.seen - 1u, kKept);
        std::array<double, kKept> sorted = t.last;
        std::sort(sorted.begin(), sorted.begin() + std::ptrdiff_t(n));
        t.middle = sorted[(n - 1u) / 2u];
    }
    bool known(uint32_t size) const {
        const auto it = times_.find(size);
        return it != times_.end() && it->second.seen > 2u;
    }
    // The measured time. A size between two measured ones gets the smaller one's, the least it can take: it is tried where
    // that would win, and has its own time after three launches. Below the first one the first one's; past the last one the
    // line of the last two goes on (one size alone: in proportion). 0 when nothing is measured.
    double at(uint32_t size) const {
        const std::pair<const uint32_t, Times>*before = nullptr, *last = nullptr;
        for (const auto& entry : times_) {
            if (entry.second.seen <= 2u) continue;
            if (entry.first >= size) {
                if (entry.first == size || last == nullptr) return entry.second.middle;
                return last->second.middle;
            }
            before = std::exchange(last, &entry);
        }
        if (last == nullptr) return 0.0;
        if (before == nullptr) return last->second.middle * double(size) / double(last->first);
        return std::max(last->second.middle, line(*before, *last, size));
    }

private:
    struct Times {
        std::array<double, kKept> last{};
        uint64_t                  seen   = 0u;
        double                    middle = 0.0;
    };
    static double line(const std::pair<const uint32_t, Times>& a, const std::pair<const uint32_t, Times>& b, uint32_t size) {
        const double t = (double(size) - double(a.first)) / (double(b.first) - double(a.first));
        return a.second.middle + t * (b.second.middle - a.second.middle);
    }
    std::map<uint32_t, Times> times_;
};

// How often the draft at each place was kept when all before it were, older checks fading.
class KeepCurve {
public:
    void checked(uint32_t drafts, uint32_t kept, double fade) {
        for (uint32_t i = 0u; i < std::min({drafts, kept + 1u, kMostDrafts}); ++i) {
            tried_[i] = fade * tried_[i] + 1.0;
            kept_[i]  = fade * kept_[i] + (i < kept ? 1.0 : 0.0);
        }
    }
    // The chance of the draft at `place` once those before it are kept; `other` counts for `weight` checks.
    double chance(uint32_t place, double other, double weight) const {
        return (kept_[place] + weight * other) / (tried_[place] + weight);
    }

private:
    std::array<double, kMostDrafts> tried_{}, kept_{};
};

// The chance that a chat's draft at each place counts: it and all before it are kept.
using Reach = std::array<double, kMostDrafts>;

struct Chat {
    uint32_t slot = 0u;
    uint64_t id   = 0u;
    uint32_t room = 0u;  // the drafts it may check; 0: none (drawn, or at its end)
};
struct Ask {
    std::vector<Chat> chats;
    uint32_t          start = 1u;  // rows a chat until the sizes are timed
    uint32_t          beside = 0u;  // rows of prompt pieces in the step, their copies included; the writers get the rest
    uint32_t          readers = 0u;  // chats those pieces belong to
};
struct Limits {
    uint32_t                           deepest = kMostDrafts;  // drafts of a chat
    uint32_t                           rows    = 0u;           // of the largest step
    std::function<uint32_t(uint32_t)> run_rows{};             // the size a step of n rows runs at
    std::function<uint32_t(uint32_t)> run_seats{};            // the size a draft call for n chats runs at
    // Where a chat's rows read their keys together (decoder/shared_checks.hpp), a step's size follows from the rows of each
    // chat, not from their sum: the size chats with these rows run at. Unset: run_rows of the sum.
    std::function<uint32_t(std::span<const uint32_t>)> laid_rows{};
};

class Planner {
public:
    explicit Planner(Limits limits) : limits_(std::move(limits)) { limits_.deepest = std::min(limits_.deepest, kMostDrafts); }

    void step_took(uint32_t rows, double ms) { size_took(limits_.run_rows(rows), ms); }
    // The same of a step that ran at `size` rows, its copies included.
    void size_took(uint32_t size, double ms) { steps_.add(size, ms), since_try_ += ms; }
    // The time of a step whose writers alone would run at `size` rows, beside `beside` rows of prompt pieces.
    void beside_took(uint32_t size, uint32_t beside, double ms) {
        pieces_.add(beside, std::max(0.0, ms - steps_.at(size)));
        since_try_ += ms;
    }
    void draft_took(uint32_t seats, double ms) { calls_.add(limits_.run_seats(seats), ms); }
    void checked(uint32_t slot, uint32_t drafts, uint32_t kept) {
        chats_[slot].curve.checked(drafts, kept, kChatFade);
        pool_.checked(drafts, kept, kPoolFade);
    }
    // Tokens a check of `drafts` gives the chat on `slot`.
    double expected(uint32_t slot, uint32_t drafts) const {
        const Reach r = reach(slot);
        return std::accumulate(r.begin(), r.begin() + std::min(drafts, kMostDrafts), 1.0);
    }
    // The last plan was a try or a start, not the best by price.
    bool probing() const noexcept { return probing_; }

    // The drafts of each chat in the next step.
    std::vector<uint32_t> plan(const Ask& ask) {
        const auto            n = static_cast<uint32_t>(ask.chats.size());
        std::vector<uint32_t> none(n, 0u);
        probing_ = true;
        room_    = limits_.rows - std::min(ask.beside, limits_.rows);
        extra_   = ask.beside > 0u ? pieces_.at(ask.beside) : 0.0;
        if (n == 0u || n >= room_) return none;
        for (const Chat& c : ask.chats) {
            Kept& k = chats_[c.slot];
            if (k.id != c.id) k = Kept{c.id, KeepCurve{}, 0u};
        }
        const bool beside = ask.beside > 0u;
        if (beside ? steps_.at(limits_.run_rows(n)) <= 0.0 : !steps_.known(limits_.run_rows(n))) return none;
        std::vector<uint32_t> start = level(ask, ask.start - std::min(ask.start, 1u));
        if (beside ? calls_.at(1u) <= 0.0 : !timed(start)) return start;
        std::vector<uint32_t> best = by_price(ask);
        probing_                   = try_one(ask, best);
        for (uint32_t i = 0u; i < n; ++i) chats_[ask.chats[i].slot].idle = best[i] > 0u ? 0u : chats_[ask.chats[i].slot].idle + 1u;
        return best;
    }

private:
    struct Kept {
        uint64_t  id = 0u;
        KeepCurve curve{};
        uint32_t  idle = 0u;  // steps since its last draft
    };

    // Groups double in size, so the deep places are seldom tried: one early miss there would shut them for good. In groups a
    // place with few checks therefore follows the one before it.
    Reach reach_in_groups(uint32_t slot) const {
        const auto it = chats_.find(slot);
        Reach      out{};
        double     all = 1.0, pool = kFirstGuess, own = kFirstGuess;
        for (uint32_t i = 0u; i < kMostDrafts; ++i) {
            pool = pool_.chance(i, pool, i == 0u ? 1.0 : kDeepWeight);
            own  = it == chats_.end() ? pool : it->second.curve.chance(i, i == 0u ? pool : (pool + own) / 2.0, i == 0u ? kPoolWeight : kDeepWeight);
            out[i] = all *= own;
        }
        return out;
    }
    Reach reach(uint32_t slot) const {
        if (limits_.laid_rows) return reach_in_groups(slot);
        const auto it = chats_.find(slot);
        Reach      out{};
        double     all = 1.0;
        for (uint32_t i = 0u; i < kMostDrafts; ++i) {
            const double pool = pool_.chance(i, kFirstGuess, 1.0);
            all *= it == chats_.end() ? pool : it->second.curve.chance(i, pool, kPoolWeight);
            out[i] = all;
        }
        return out;
    }
    uint32_t cap(const Chat& c) const { return std::min(c.room, limits_.deepest); }

    // `drafts` for every chat, cut to its room and to the step.
    std::vector<uint32_t> level(const Ask& ask, uint32_t drafts) const {
        const auto     n    = static_cast<uint32_t>(ask.chats.size());
        const uint32_t each = std::min(drafts, room_ / n - 1u);
        std::vector<uint32_t> out;
        for (const Chat& c : ask.chats) out.push_back(std::min(each, cap(c)));
        return out;
    }
    static std::pair<uint32_t, uint32_t> rows_seats(const std::vector<uint32_t>& drafts) {
        auto rows = static_cast<uint32_t>(drafts.size()), seats = 0u;
        for (const uint32_t d : drafts) rows += d, seats += d > 0u ? 1u : 0u;
        return {rows, seats};
    }
    // The size a step with these drafts runs at.
    uint32_t size_of(const std::vector<uint32_t>& drafts) const {
        if (!limits_.laid_rows) return limits_.run_rows(rows_seats(drafts).first);
        std::vector<uint32_t> rows;
        for (const uint32_t d : drafts) rows.push_back(d + 1u);
        return limits_.laid_rows(rows);
    }
    bool timed(const std::vector<uint32_t>& drafts) const {
        const auto [rows, seats] = rows_seats(drafts);
        return steps_.known(size_of(drafts)) && (seats == 0u || calls_.known(limits_.run_seats(seats)));
    }
    double price(uint32_t rows, uint32_t seats) const { return sized(limits_.run_rows(rows), seats); }
    double price(const std::vector<uint32_t>& drafts) const { return sized(size_of(drafts), rows_seats(drafts).second); }
    double sized(uint32_t size, uint32_t seats) const {
        return extra_ + steps_.at(size) + (seats > 0u ? calls_.at(limits_.run_seats(seats)) : 0.0);
    }

    // How good a step is that gives `tokens` in `ms`: tokens a ms, or beside prompt pieces the geometric mean of the chats' speeds.
    static double rate_of(const Ask& ask, const std::vector<Reach>& reaches, const std::vector<uint32_t>& drafts, double tokens, double ms) {
        if (ask.beside == 0u) return tokens / ms;
        double logs = 0.0;
        for (size_t i = 0u; i < drafts.size(); ++i) logs += std::log(std::accumulate(reaches[i].begin(), reaches[i].begin() + drafts[i], 1.0));
        return std::exp(logs / double(drafts.size() + ask.readers)) / ms;
    }

    struct Best {
        double                rate = 0.0;
        std::vector<uint32_t> drafts;
    };
    // Gives rows one at a time to the likeliest next draft of the first `seats` chats of `order` and keeps the best rate
    // seen where a size is full.
    void fill(const Ask& ask, const std::vector<Reach>& reaches, const std::vector<uint32_t>& order, uint32_t seats, Best& best) const {
        std::vector<uint32_t> drafts(ask.chats.size(), 0u);
        double                tokens = double(drafts.size());
        for (auto rows = static_cast<uint32_t>(drafts.size()); rows < room_;) {
            uint32_t pick = UINT32_MAX;
            double   most = 0.0;
            for (uint32_t k = 0u; k < seats; ++k) {
                const uint32_t i = order[k];
                if (drafts[i] < cap(ask.chats[i]) && reaches[i][drafts[i]] > most) most = reaches[i][drafts[i]], pick = i;
            }
            const bool full = pick == UINT32_MAX || limits_.run_rows(rows + 1u) != limits_.run_rows(rows);
            const auto used = full ? rows_seats(drafts).second : 0u;
            const double rate = used > 0u ? rate_of(ask, reaches, drafts, tokens, price(rows, used)) : 0.0;
            if (rate > best.rate) best.rate = rate, best.drafts = drafts;
            if (pick == UINT32_MAX) return;
            tokens += most, ++drafts[pick], ++rows;
        }
    }
    // The same where chats share readers: a group is paid whole, so the first `seats` chats of `order` fill theirs.
    void fill_groups(const Ask& ask, const std::vector<Reach>& reaches, const std::vector<uint32_t>& order, uint32_t seats, Best& best) const {
        for (const uint32_t group : {2u, 4u, 8u, 16u}) {
            std::vector<uint32_t> drafts(ask.chats.size(), 0u);
            double                tokens = double(drafts.size());
            uint32_t              used   = 0u;
            for (uint32_t k = 0u; k < seats; ++k) {
                const uint32_t i = order[k];
                drafts[i]        = std::min(group - 1u, cap(ask.chats[i]));
                used += drafts[i] > 0u ? 1u : 0u;
                tokens = std::accumulate(reaches[i].begin(), reaches[i].begin() + drafts[i], tokens);
            }
            if (used == 0u || rows_seats(drafts).first > room_ || (ask.beside > 0u && size_of(drafts) > room_)) continue;
            const double rate = rate_of(ask, reaches, drafts, tokens, price(drafts));
            if (rate > best.rate) best = {rate, std::move(drafts)};
        }
    }
    std::vector<uint32_t> by_price(const Ask& ask) const {
        const auto            n = static_cast<uint32_t>(ask.chats.size());
        std::vector<Reach>    reaches;
        std::vector<double>   worth;
        std::vector<uint32_t> order(n);
        for (const Chat& c : ask.chats) {
            reaches.push_back(reach(c.slot));
            worth.push_back(std::accumulate(reaches.back().begin(), reaches.back().begin() + cap(c), 0.0));
        }
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return worth[a] > worth[b]; });
        const std::vector<uint32_t> none(n, 0u);
        Best best{kGain * rate_of(ask, reaches, none, double(n), price(n, 0u)), none};
        for (uint32_t seats = 1u; seats <= n; ++seats) {  // the last count of each call size
            if (seats == n || limits_.run_seats(seats + 1u) != limits_.run_seats(seats)) {
                limits_.laid_rows ? fill_groups(ask, reaches, order, seats, best) : fill(ask, reaches, order, seats, best);
            }
        }
        return best.drafts;
    }
    // A few drafts for the chat that had none for longest, when the tries' share of the time allows it.
    bool try_one(const Ask& ask, std::vector<uint32_t>& drafts) {
        uint32_t pick = UINT32_MAX, idle = 0u;
        for (uint32_t i = 0u; i < drafts.size(); ++i) {
            const uint32_t waits = chats_[ask.chats[i].slot].idle + 1u;
            if (drafts[i] == 0u && cap(ask.chats[i]) > 0u && waits > idle) pick = i, idle = waits;
        }
        if (pick == UINT32_MAX) return false;
        const auto     [rows, seats] = rows_seats(drafts);
        const uint32_t add           = std::min({kTryDrafts, cap(ask.chats[pick]), room_ - rows});
        std::vector<uint32_t> tried  = drafts;
        tried[pick]                  = add;
        const double   more          = price(tried) - price(drafts);
        if (add == 0u || since_try_ < kTryShare * more || (ask.beside > 0u && size_of(tried) > room_)) return false;
        drafts[pick] = add;
        since_try_   = 0.0;
        return true;
    }

    Limits                   limits_;
    Clock                    steps_, calls_, pieces_;  // pieces_: what prompt pieces add to a step, by their rows
    uint32_t                 room_  = 0u;   // rows of the writers in the step being planned
    double                   extra_ = 0.0;  // ms its prompt pieces add
    KeepCurve                pool_;
    std::map<uint32_t, Kept> chats_;  // by slot
    double                   since_try_ = 0.0;
    bool                     probing_   = false;
};

}  // namespace banz::core::serve::draft_prices
