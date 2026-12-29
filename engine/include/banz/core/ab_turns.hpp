// Two forms of a step compared INSIDE one start, taking turns (core, any model; BANZ_CORE_AB, off by default).
//
// The fault it closes: a card test that starts the server once per form compares two moments. The host's load moves
// between them by more than the forms differ (6 to 15 percent, also in work the switch never touches).
//
//   BANZ_CORE_AB="<switch>=<a>,<b>[;<switch>=<a>,<b>...]"   at most 4 switches, each declared in ab_switch.hpp form
//   BANZ_CORE_AB_STEPS=4    a block ends after so many decode steps ...
//   BANZ_CORE_AB_PIECES=3   ... or so many prompt pieces, whichever comes first (the two are counted and timed apart)
//   BANZ_CORE_AB_SKIP=1     so many first steps, and first pieces, after a change are left out of the times
//
// Order: the first switch runs a b b a; with more, each follows its own row of a 16 block table (side_of). In every
// row a and b come equally often, a straight drift cancels, no row equals another, and what two switches do together
// does not look like a third. So every step serves every switch.
//
// The caller tells of each step before it hands it to the cards (begin) and after (end); the sides move only inside
// begin, when no worker runs. One line a block:
//   [CORE_AB] block=5 arm=ab at=<ms since the first> steps=8 pieces=0 left=1 cells=s<rows>:<n>:<step ms>:<cycle ms>,p<rows>@<tag>...
// arm: one letter a switch in the order given. Times are medians. A cycle is begin to begin of two steps with nothing
// between; 0.000 when the block has none. tools/ab_read.py reads these lines.
#pragma once

#include "banz/core/ab_switch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace banz::core::ab {

inline constexpr const char* kEnv         = "BANZ_CORE_AB";
inline constexpr const char* kEnvSteps    = "BANZ_CORE_AB_STEPS";
inline constexpr const char* kEnvPieces   = "BANZ_CORE_AB_PIECES";
inline constexpr const char* kEnvSkip     = "BANZ_CORE_AB_SKIP";
inline constexpr size_t      kMaxSwitches = 4u;
inline constexpr uint64_t    kCycle       = 16u;

enum class Kind : uint8_t { kStep = 0u, kPiece = 1u };

// Which value switch `j` has in `block`: each row is the xor of two bits of the block number.
inline constexpr uint32_t side_of(size_t j, uint64_t block) noexcept {
    return static_cast<uint32_t>(((block >> j) ^ (block >> ((j + 1u) % kMaxSwitches))) & 1u);
}

struct Text {
    const char* turns  = nullptr;
    const char* steps  = nullptr;
    const char* pieces = nullptr;
    const char* skip   = nullptr;
};

inline Text text_from_env() {
    return Text{std::getenv("BANZ_CORE_AB"), std::getenv("BANZ_CORE_AB_STEPS"), std::getenv("BANZ_CORE_AB_PIECES"),
                std::getenv("BANZ_CORE_AB_SKIP")};
}

struct Spec {
    std::string name, a, b;
};

// "X=1,2;Y=0,1" in order; false with `err` when a part has another shape.
inline bool parse_specs(const std::string& text, std::vector<Spec>& out, std::string& err) {
    for (size_t at = 0u; at < text.size();) {
        const size_t      end  = std::min(text.find(';', at), text.size());
        const std::string part = text.substr(at, end - at);
        at                     = end + 1u;
        if (part.empty()) continue;
        const size_t eq = part.find('='), comma = part.find(',', eq == std::string::npos ? 0u : eq);
        if (eq == 0u || eq == std::string::npos || comma == std::string::npos || part.find(',', comma + 1u) != std::string::npos) {
            return (err = std::string(kEnv) + ": \"" + part + "\" is not <switch>=<a>,<b>", false);
        }
        out.push_back(Spec{part.substr(0u, eq), part.substr(eq + 1u, comma - eq - 1u), part.substr(comma + 1u)});
    }
    if (out.empty()) err = std::string(kEnv) + " names no switch";
    if (out.size() > kMaxSwitches) err = std::string(kEnv) + " names more than 4 switches";
    return !out.empty() && out.size() <= kMaxSwitches;
}

// A whole number in [low, 100000], `fallback` when unset; false with `err` for any other text.
inline bool read_count(const char* name, const char* text, uint32_t low, uint32_t fallback, uint32_t& out, std::string& err) {
    out = fallback;
    if (text == nullptr || *text == '\0') return true;
    if (parse_u32(text, out) && out >= low && out <= 100000u) return true;
    return (err = std::string(name) + "=" + text + " is not a whole number of at least " + std::to_string(low), false);
}

// The turns of one start. One thread calls it: the one that hands out the steps.
class Turns {
public:
    using Log = std::function<void(const std::string&)>;
    explicit Turns(Log log) : log_(std::move(log)) {}
    ~Turns() { close(); }
    Turns(const Turns&)            = delete;
    Turns& operator=(const Turns&) = delete;

    bool on() const noexcept { return !live_.empty(); }

    // Reads the text and makes the named switches live, before any worker starts. Unset or empty: off. False with
    // `err` (it names the switch): nothing is live.
    bool open(const Text& text, std::string& err) {
        if (text.turns == nullptr || *text.turns == '\0') return true;
        std::vector<Spec> specs;
        if (!parse_specs(text.turns, specs, err) || !read_count(kEnvSkip, text.skip, 0u, 1u, skip_, err) ||
            !read_count(kEnvSteps, text.steps, skip_ + 1u, std::max(4u, skip_ + 1u), full_[0], err) ||
            !read_count(kEnvPieces, text.pieces, skip_ + 1u, std::max(3u, skip_ + 1u), full_[1], err)) {
            return false;
        }
        for (const Spec& s : specs) {
            if (!take(s, err)) return (drop(), false);
        }
        log_(std::string("[INFO] ") + kEnv + ": " + text.turns + " take turns in this start, a block is " +
             std::to_string(full_[0]) + " steps or " + std::to_string(full_[1]) + " prompt pieces, the first " +
             std::to_string(skip_) + " after a change left out");
        changed_ = true;  // the first block's first steps are left out too
        return true;
    }

    // A step or a prompt piece of `rows` rows is about to go to the cards; no worker runs. True: a side moved.
    // `tag`: what else sets its time, when rows alone do not (a piece's place in its prompt); 0: nothing.
    bool begin(Kind kind, uint32_t rows, double now_ms, uint32_t tag = 0u) {
        if (!on()) return false;
        if (!started_) started_ = true, first_ms_ = block_ms_ = now_ms;
        close_cycle(kind, now_ms);
        const bool moved = (count_[0] >= full_[0] || count_[1] >= full_[1]) && next_block(now_ms);
        const uint32_t k = count_[size_t(kind)]++;
        now_             = Now{kind, rows, tag, now_ms, !changed_ || k >= skip_, false};
        left_ += now_.timed ? 0u : 1u;
        return moved;
    }

    // It came back; `ok` false: it failed, so it is counted and not timed.
    void end(bool ok, double now_ms) {
        if (!on()) return;
        now_.done = ok && now_.timed;
        if (now_.done) cell(now_).ms.push_back(now_ms - now_.at);
    }

    // The chats of the step that just came back kept `words` words after `checks` checks (one a chat): what a switch of
    // the drafter changes. A step that is not timed counts nothing.
    void kept(uint32_t checks, uint32_t words) {
        if (!on() || !now_.done || now_.kind != Kind::kStep) return;
        auto& k = kept_[now_.rows];
        k.first += checks, k.second += words;
    }

    // Prints the open block and puts every switch back on its own value.
    void close() {
        if (!on()) return;
        if (count_[0] + count_[1] > 0u) print_block();
        drop();
    }

private:
    struct Now {
        Kind     kind  = Kind::kStep;
        uint32_t rows  = 0u;
        uint32_t tag   = 0u;
        double   at    = 0.0;
        bool     timed = false;
        bool     done  = false;
    };
    struct Cell {
        std::vector<double> ms, cycle;
    };

    bool take(const Spec& s, std::string& err) {
        Entry*      e = find(s.name);
        std::string why;
        if (e == nullptr) {
            why = "is not declared as a switch that may change while running";
        } else if (e->live()) {
            why = "is named twice";
        } else if (e->open(s.a, s.b, why)) {
            live_.push_back(e);
            return true;
        }
        return (err = std::string(kEnv) + ": " + s.name + " " + why, false);
    }

    void drop() noexcept {
        for (Entry* e : live_) e->close();
        live_.clear();
    }

    Cell& cell(const Now& n) { return cells_[{n.kind, n.rows, n.tag}]; }

    // The step before this one is followed by a step: its cycle (drafting and host work included) ends here.
    void close_cycle(Kind kind, double now_ms) {
        if (now_.done && now_.kind == Kind::kStep && kind == Kind::kStep) cell(now_).cycle.push_back(now_ms - now_.at);
        now_.done = false;
    }

    bool next_block(double now_ms) {
        print_block();
        ++block_;
        changed_ = false;
        for (size_t j = 0u; j < live_.size(); ++j) {
            changed_ = changed_ || side_of(j, block_) != side_of(j, block_ - 1u);
            live_[j]->turn(side_of(j, block_));
        }
        cells_.clear();
        kept_.clear();
        count_[0] = count_[1] = left_ = 0u;
        block_ms_                     = now_ms;
        return changed_;
    }

    static double median(std::vector<double>& v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return (v[(v.size() - 1u) / 2u] + v[v.size() / 2u]) / 2.0;
    }

    void print_block() {
        std::string arm, cells;
        for (size_t j = 0u; j < live_.size(); ++j) arm += side_of(j, block_) != 0u ? 'b' : 'a';
        char buf[160];
        for (auto& [key, c] : cells_) {
            const auto [kind, rows, tag] = key;
            cells += (cells.empty() ? "" : ",") + std::string(kind == Kind::kStep ? "s" : "p") + std::to_string(rows);
            if (tag != 0u) cells += "@" + std::to_string(tag);
            std::snprintf(buf, sizeof buf, ":%zu:%.3f:%.3f", c.ms.size(), median(c.ms), median(c.cycle));
            cells += buf;
        }
        std::snprintf(buf, sizeof buf, " at=%.0f steps=%u pieces=%u left=%u cells=", block_ms_ - first_ms_, count_[0],
                      count_[1], left_);
        std::string words;
        for (const auto& [rows, k] : kept_) {
            words += (words.empty() ? " kept=" : ",") + std::to_string(rows) + ":" + std::to_string(k.first) + ":" +
                     std::to_string(k.second);
        }
        log_("[CORE_AB] block=" + std::to_string(block_) + " arm=" + arm + buf + cells + words);
    }

    Log                                       log_;
    std::vector<Entry*>                       live_;
    uint32_t                                  full_[2]  = {4u, 3u};  // steps, pieces of a block
    uint32_t                                  skip_     = 1u;
    uint32_t                                  count_[2] = {0u, 0u};
    uint32_t                                  left_     = 0u;
    uint64_t                                  block_    = 0u;
    bool                                      changed_  = false;
    bool                                      started_  = false;
    double                                    first_ms_ = 0.0, block_ms_ = 0.0;
    Now                                       now_;
    std::map<std::tuple<Kind, uint32_t, uint32_t>, Cell> cells_;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> kept_;  // rows: checks, words
};

}  // namespace banz::core::ab
