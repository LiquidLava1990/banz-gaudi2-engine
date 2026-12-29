#pragma once
// Common core: does a batched draft check pay for the chats writing now, or should they take plain steps?
//
// A check of n chats costs about as much as `need` plain steps, so it pays when the chats keep at least `need` tokens
// each per check (their accepted drafts plus the check's own token). Both step times grow with the context, so the
// model's settings give `need` per chat count in a few steps by context length, from measured step times:
// "3:2.1,3@24576:2.2" reads 2.1 below 24,576 tokens and 2.2 from there on (the longest chat of the step decides). They
// also give the most chats at which a check may be spent on a try (";try=3"). Counts without an entry never batch
// through this rule. Each chat keeps its own last kWindow kept counts across joins and leaves; the decision is made per
// step from the mean of the means of the chats that have at least kWarmup checks.
//
//   pays (mean >= need + kMargin)            batch
//   waiting out a backoff                    plain
//   no chat has a mean yet                   batch to learn at counts up to the try count, else plain
//   does not pay, count up to the try count  one check to try again, then kBackoff plain steps
//   does not pay, count past the try count   plain, no check spent
//
// A text that never pays spends kWarmup + 1 checks, then one in each kBackoff + 1 steps, and none past the try count.
// Integers only (hundredths of a token), no clock: the same kept counts give the same decisions, so a greedy answer
// repeats.
//
// THIS CHANGES TEXTS, NOT ONLY SPEED. Whether a step of the chats in the table is checked in one batch now depends on
// the other chats' kept counts and on when they joined, and a batched check can part from the chat's solo text at a
// near tie (the FP8 head's top two within one BF16 step, about 0.12 logit; card 12-23: 1.2 percent of rows are exact
// ties). Live already does that for its batched checks from 4 chats on. So, as there: named plainly, off by default
// (the runner draft pay switch unset, no change), and live only after the 36 long tasks at the table's chat counts are as right
// as the live release on the same card.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace banz::core::draft_pay {

inline constexpr uint32_t kFewestChats = 3u;  // 1 and 2 chats keep their own rule
inline constexpr uint32_t kMostChats   = 8u;
inline constexpr uint32_t kSteps       = 4u;  // context steps a chat count may have
inline constexpr uint32_t kWindow      = 16u;
inline constexpr uint32_t kWarmup      = 4u;
inline constexpr uint32_t kBackoff     = 64u;
inline constexpr uint32_t kMargin      = 20u;      // hundredths
inline constexpr uint64_t kAllCounts   = 720720u;  // divisible by every window count 1 to 16

struct Step {
    uint32_t from = 0u;  // context tokens
    uint32_t need = 0u;  // hundredths
};

struct Table {
    std::array<std::array<Step, kSteps>, kMostChats + 1u> steps{};
    std::array<uint32_t, kMostChats + 1u>                 count{};
    uint32_t                                              most_try = 0u;

    [[nodiscard]] constexpr bool has(size_t chats) const noexcept { return chats <= kMostChats && count[chats] != 0u; }
    // The need of the last step that starts at or below `context`; 0 without an entry.
    [[nodiscard]] constexpr uint32_t need_at(size_t chats, uint32_t context) const noexcept {
        if (!has(chats)) return 0u;
        uint32_t need = steps[chats][0].need;
        for (uint32_t i = 1u; i < count[chats] && steps[chats][i].from <= context; ++i) need = steps[chats][i].need;
        return need;
    }
};

namespace detail {
constexpr bool parse_digits(std::string_view s, size_t most, uint32_t& out) {
    if (s.empty() || s.size() > most) return false;
    uint32_t v = 0u;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10u + uint32_t(c - '0');
    }
    out = v;
    return true;
}
// "2" or "2.2", 1 to 64 tokens, into hundredths.
constexpr bool parse_need(std::string_view s, uint32_t& out) {
    const bool tenth = s.size() == 3u && s[1] == '.';
    uint32_t whole = 0u, part = 0u;
    if (!parse_digits(tenth ? s.substr(0u, 1u) : s, 2u, whole)) return false;
    if (tenth && !parse_digits(s.substr(2u), 1u, part)) return false;
    out = whole * 100u + part * 10u;
    return out >= 100u && out <= 6400u;
}
// "<n>:<need>" (the first step of n, from 0) or "<n>@<from>:<need>" (a later step, from above the one before).
constexpr bool parse_entry(std::string_view item, Table& t) {
    const size_t colon = item.find(':');
    if (colon == std::string_view::npos || item.empty() || item[0] < char('0' + kFewestChats) || item[0] > char('0' + kMostChats)) return false;
    const uint32_t n = uint32_t(item[0] - '0');
    Step step{};
    if (colon == 1u) {
        if (t.count[n] != 0u) return false;
    } else {
        if (item[1] != '@' || t.count[n] == 0u || t.count[n] == kSteps) return false;
        if (!parse_digits(item.substr(2u, colon - 2u), 7u, step.from) || step.from <= t.steps[n][t.count[n] - 1u].from) return false;
    }
    if (!parse_need(item.substr(colon + 1u), step.need)) return false;
    t.steps[n][t.count[n]++] = step;
    return true;
}
constexpr bool parse_try(std::string_view tail, Table& t) {
    if (tail.size() != 5u || tail.substr(0u, 4u) != "try=" || tail[4] < '0' || tail[4] > char('0' + kMostChats)) return false;
    t.most_try = uint32_t(tail[4] - '0');
    return true;
}
}  // namespace detail

// "3:2.1,3@24576:2.2,4:2.9;try=3". Empty on anything malformed: chat counts 3 to 8, need 1 to 64 in tenths, up to
// kSteps steps a count with rising starts, try 0 to 8.
constexpr std::optional<Table> parse_table(std::string_view s) {
    Table t;
    const size_t semi = s.find(';');
    if (semi != std::string_view::npos) {
        if (!detail::parse_try(s.substr(semi + 1u), t)) return std::nullopt;
        s = s.substr(0u, semi);
    }
    if (s.empty()) return std::nullopt;
    while (true) {
        const size_t comma = s.find(',');
        if (!detail::parse_entry(s.substr(0u, comma), t)) return std::nullopt;
        if (comma == std::string_view::npos) return t;
        s.remove_prefix(comma + 1u);
    }
}

struct StepIn {
    uint32_t chats    = 0u;
    bool     has_mean = false;
    uint32_t mean     = 0u;  // hundredths, rounded down
    uint32_t backoff  = 0u;
    uint32_t context  = 0u;  // the longest chat of the step
};
struct StepOut {
    bool     batch   = false;
    uint32_t backoff = 0u;
    bool     tried   = false;  // a check to learn or to try again, not one that pays
};

// The rule, pure (the table at the top).
constexpr StepOut decide(const StepIn& in, const Table& t) noexcept {
    if (!t.has(in.chats)) return {false, 0u, false};
    const bool may_try = in.chats <= t.most_try;
    if (in.has_mean && in.mean >= t.need_at(in.chats, in.context) + kMargin) return {true, 0u, false};
    if (in.backoff > 0u) return {false, in.backoff - 1u, false};
    if (!in.has_mean) return {may_try, 0u, may_try};
    return {may_try, kBackoff, may_try};
}

struct Counts {
    uint64_t steps = 0u, batched = 0u, switches = 0u, kept_sum = 0u, checks = 0u, tried = 0u;
};

// Per chat kept counts around decide(). Chat ids are unique per request.
class Switch {
public:
    explicit Switch(const Table& t) : table_(t) {}

    [[nodiscard]] const Table& table() const noexcept { return table_; }

    // One decision for the chats writing now; `context` is the longest of them. Chats not among `ids` have ended: their
    // counts go.
    bool step(const std::vector<uint64_t>& ids, uint32_t context = 0u) {
        for (auto it = hist_.begin(); it != hist_.end();) {
            it = (std::find(ids.begin(), ids.end(), it->first) == ids.end()) ? hist_.erase(it) : std::next(it);
        }
        uint64_t scaled = 0u;  // sum of the chats' means times kAllCounts
        uint32_t n = 0u;
        for (const uint64_t id : ids) {
            const auto it = hist_.find(id);
            if (it == hist_.end() || it->second.count < kWarmup) continue;
            scaled += uint64_t(it->second.sum) * (kAllCounts / it->second.count);
            ++n;
        }
        const uint32_t mean = n ? uint32_t(scaled * 100u / (kAllCounts * n)) : 0u;
        const StepOut out = decide({uint32_t(ids.size()), n > 0u, mean, backoff_, context}, table_);
        Counts& c = at(ids.size());
        ++c.steps;
        c.switches += (steps_ > 0u && out.batch != batch_) ? 1u : 0u;
        c.tried += out.tried ? 1u : 0u;
        backoff_ = out.backoff;
        batch_   = out.batch;
        ++steps_;
        return out.batch;
    }
    // A batched check was taken for `ids`; `kept[i]` is what ids[i] kept.
    void checked(const std::vector<uint64_t>& ids, const std::vector<uint32_t>& kept) {
        Counts& c = at(ids.size());
        ++c.batched;
        for (size_t i = 0u; i < ids.size() && i < kept.size(); ++i) {
            hist_[ids[i]].push(kept[i]);
            c.kept_sum += kept[i];
            ++c.checks;
        }
    }
    [[nodiscard]] const Counts& counts(size_t chats) const noexcept { return counts_[std::min<size_t>(chats, kMostChats)]; }
    [[nodiscard]] uint32_t backoff() const noexcept { return backoff_; }

    // " c3=steps/batched/plain/kept/switches/tried" for each chat count that took a step; returns the length written.
    size_t format(char* out, size_t cap) const {
        if (cap == 0u) return 0u;
        out[0] = '\0';
        size_t used = 0u;
        for (uint32_t n = 0u; n <= kMostChats; ++n) {
            const Counts& c = counts_[n];
            if (c.steps == 0u) continue;
            const uint64_t kept = c.checks ? c.kept_sum * 100u / c.checks : 0u;
            const int w = std::snprintf(out + used, cap - used, " c%u=%llu/%llu/%llu/%llu.%02llu/%llu/%llu", n,
                                        static_cast<unsigned long long>(c.steps), static_cast<unsigned long long>(c.batched),
                                        static_cast<unsigned long long>(c.steps - std::min(c.steps, c.batched)),
                                        static_cast<unsigned long long>(kept / 100u), static_cast<unsigned long long>(kept % 100u),
                                        static_cast<unsigned long long>(c.switches), static_cast<unsigned long long>(c.tried));
            if (w < 0) break;
            used = std::min(cap - 1u, used + size_t(w));
        }
        return used;
    }

private:
    struct History {
        std::array<uint8_t, kWindow> kept{};
        uint32_t count = 0u, next = 0u, sum = 0u;
        void push(uint32_t k) {
            const uint8_t v = uint8_t(std::min<uint32_t>(k, 255u));
            if (count == kWindow) sum -= kept[next];
            else ++count;
            kept[next] = v;
            sum += v;
            next = (next + 1u) % kWindow;
        }
    };
    Counts& at(size_t chats) { return counts_[std::min<size_t>(chats, kMostChats)]; }

    Table                                 table_;
    std::unordered_map<uint64_t, History> hist_;
    std::array<Counts, kMostChats + 1u>   counts_{};
    uint64_t                              steps_   = 0u;
    uint32_t                              backoff_ = 0u;
    bool                                  batch_   = false;
};

}  // namespace banz::core::draft_pay
