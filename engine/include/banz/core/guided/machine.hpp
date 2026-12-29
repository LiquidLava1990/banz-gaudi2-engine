// SPDX-License-Identifier: Apache-2.0
// Where an answer stands in its format (plan.hpp), byte by byte. `Walk` is the state: one or more `Thread`s, more than
// one only while a choice is still open. A byte no thread takes is refused; a state that took every byte so far can
// always be finished, so a chat never gets stuck. Text is strict JSON: UTF-8 checked, no lone surrogate escapes. Blanks
// stand only where a tidy writer puts them (Walk::blank): a model held back from what it wants to write picks them
// again and again.
#pragma once

#include "banz/core/guided/plan.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::guided {

inline constexpr uint32_t kMaxIndent = 16u;  // blanks after a new line between two parts
inline constexpr size_t   kMaxNested = 64u;
inline constexpr uint32_t kMaxDigits = 32u;  // of one part of a number
inline constexpr uint32_t kMaxExponent = 2u; // digits of an exponent: every reader's double holds the number
inline constexpr size_t   kMaxThreads = 64u; // open readings of one text; the first ones stay

// An object or array that is open: its node, the items so far, the named keys written.
struct Open {
    bool operator==(const Open&) const = default;

    uint32_t node  = 0u;
    uint32_t count = 0u;
    uint64_t seen  = 0u;
};

// UTF-8 inside a string: the bytes still owed to a character and the range the next one must lie in.
struct Utf8 {
    bool operator==(const Utf8&) const = default;

    uint8_t owed = 0u;
    uint8_t low  = 0x80u;
    uint8_t high = 0xBFu;

    bool take(uint8_t c) noexcept {
        if (owed > 0u) {
            if (c < low || c > high) return false;
            --owed;
            low  = 0x80u;
            high = 0xBFu;
            return true;
        }
        if (c < 0x80u) return true;
        if (c < 0xC2u || c > 0xF4u) return false;
        owed = c < 0xE0u ? 1u : c < 0xF0u ? 2u : 3u;
        low  = c == 0xE0u ? 0xA0u : c == 0xF0u ? 0x90u : 0x80u;
        high = c == 0xEDu ? 0x9Fu : c == 0xF4u ? 0x8Fu : 0xBFu;
        return true;
    }
};

enum class At : uint8_t {
    Value,      // a value of node `node` comes next
    FirstKey,   // after '{': a key or '}'
    NextKey,    // after ',' in an object: a key
    InKey,      // inside a key: named keys [low, high) still fit up to `pos`, `free` a key not named
    Colon,      // after a key: ':' then a value of `node`
    ObjectNext, // after a value in an object: ',' or '}'
    FirstItem,  // after '[': a value or ']'
    ArrayNext,  // after a value in an array: ',' or ']'
    InString,   // inside a string value, `count` characters so far
    Escape,     // after '\'
    Hex,        // inside \uXXXX, `pos` digits so far
    Number,     // inside a number, `part`
    Fixed,      // inside a fixed value: values [low, high) still fit up to `pos`
    Done,
};

enum class Part : uint8_t { Minus, Zero, Whole, Dot, Fraction, E, Sign, Exponent };

struct Thread {
    bool operator==(const Thread&) const = default;

    std::vector<Open> open;
    At                at    = At::Value;
    Part              part  = Part::Minus;
    bool              free  = false;
    bool              tight = false;  // Hex: the first digit was D, so the second must be 0 to 7
    Utf8              utf8{};
    uint32_t          node  = 0u;
    uint32_t          gap   = 0u;     // blanks since the last part, `line`: they began with a new line
    bool              line  = false;
    uint32_t          count = 0u;
    uint32_t          pos   = 0u;
    uint32_t          low   = 0u;
    uint32_t          high  = 0u;
};

class Walk {
public:
    Walk() = default;
    explicit Walk(const Plan& plan) : plan_(&plan) {
        Thread t;
        t.node = plan.root;
        threads_.push_back(std::move(t));
    }

    // Takes one byte; false: the format refuses it (the state is then void).
    bool take(uint8_t c) {
        next_.clear();
        for (Thread& t : threads_) step(t, c);
        threads_.swap(next_);
        return !threads_.empty();
    }

    // The answer may end here.
    bool complete() const {
        for (const Thread& t : threads_) {
            if (t.at == At::Done || (t.open.empty() && scalar_ends(t))) return true;
        }
        return false;
    }

    // What `chars` whole characters with no quote, backslash or control byte do here: taken, refused, or not known
    // without trying their bytes.
    enum class Plain : uint8_t { Taken, Refused, Try };
    Plain plain(uint32_t chars) const noexcept {
        bool all_strings = true;
        for (const Thread& t : threads_) {
            const bool text = (t.at == At::InString || (t.at == At::InKey && t.free)) && t.utf8.owed == 0u;
            if (t.at != At::InString || !text) all_strings = false;
            if (!text) continue;
            const uint32_t max = t.at == At::InKey ? kUnbounded : plan_->nodes[t.node].max;
            if (max == kUnbounded || (t.count <= max && chars <= max - t.count)) return Plain::Taken;
        }
        return all_strings ? Plain::Refused : Plain::Try;
    }

    // Two states of one plan that take the same texts from here on.
    bool same(const Walk& o) const { return plan_ == o.plan_ && threads_ == o.threads_; }

    size_t threads() const noexcept { return threads_.size(); }

private:
    const Node& node(uint32_t id) const { return plan_->nodes[id]; }
    void        keep(Thread&& t) {
        if (next_.size() < kMaxThreads) next_.push_back(std::move(t));
    }
    // Where blanks may stand: after an opening bracket and a comma, and before a closing one (then nothing else may
    // follow, so not while a part is owed): one blank, or a new line and its indent. After a colon one blank. Nowhere
    // else: not around the answer, before a colon or before a comma.
    enum class Room : uint8_t { None, One, Line };
    Room room(const Thread& t) const {
        switch (t.at) {
            case At::Value:
                if (t.open.empty()) return Room::None;
                return node(t.open.back().node).kind == NodeKind::Object ? Room::One : Room::Line;
            case At::FirstKey:
            case At::NextKey:
            case At::FirstItem: return Room::Line;
            case At::ObjectNext:
            case At::ArrayNext: return may_close(t.open.back()) ? Room::Line : Room::None;
            default: return Room::None;
        }
    }

    static bool is_blank(uint8_t c) noexcept { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

    void blank(Thread& t, uint8_t c) {
        const Room r = room(t);
        if (t.gap == 0u) {
            if (c == '\n' ? r != Room::Line : c != ' ' || r == Room::None) return;
            t.line = c == '\n';
        } else if (!t.line || (c != ' ' && c != '\t') || t.gap > kMaxIndent) {
            return;
        }
        ++t.gap;
        keep(std::move(t));
    }

    static bool number_ends(Part p) noexcept {
        return p == Part::Zero || p == Part::Whole || p == Part::Fraction || p == Part::Exponent;
    }
    bool fixed_ends(const Thread& t) const { return node(t.node).values[t.low].size() == t.pos; }
    bool scalar_ends(const Thread& t) const {
        return (t.at == At::Number && number_ends(t.part)) || (t.at == At::Fixed && fixed_ends(t));
    }

    // Leftovers of the last part go too: like states compare equal (Walk::same).
    static void go(Thread& t, At at) noexcept {
        t.at    = at;
        t.part  = Part::Minus;
        t.utf8  = Utf8{};
        t.free  = false;
        t.tight = false;
        t.line  = false;
        t.gap = t.count = t.pos = t.low = t.high = 0u;
    }

    // The value is over: back to the object or array it stands in.
    void end_value(Thread& t) const {
        t.node = 0u;
        if (t.open.empty()) return go(t, At::Done);
        go(t, node(t.open.back().node).kind == NodeKind::Object ? At::ObjectNext : At::ArrayNext);
    }

    void step(Thread& t, uint8_t c) {
        switch (t.at) {
            case At::InKey: return in_key(t, c);
            case At::InString: return in_string(t, c);
            case At::Escape: return escape(t, c);
            case At::Hex: return hex(t, c);
            case At::Number: return number(t, c);
            case At::Fixed: return fixed(t, c);
            case At::Done: return;
            default: break;
        }
        if (is_blank(c)) return blank(t, c);
        between(t, c);
    }

    void between(Thread& t, uint8_t c) {
        switch (t.at) {
            case At::Value: return value(t, c);
            case At::FirstKey: return c == '}' ? close(t) : first_quote(t, c);
            case At::NextKey: return first_quote(t, c);
            case At::Colon:
                if (c != ':') return;
                go(t, At::Value);
                return keep(std::move(t));
            case At::ObjectNext: return c == '}' ? close(t) : comma(t, c, At::NextKey);
            case At::FirstItem:
                if (c == ']') return close(t);
                if (node(t.open.back().node).max == 0u) return;
                t.open.back().count = 1u;
                t.node              = node(t.open.back().node).other;
                return value(t, c);
            case At::ArrayNext: return c == ']' ? close(t) : comma(t, c, At::Value);
            default: return;
        }
    }

    bool key_left(const Open& o) const {
        const Node&    n   = node(o.node);
        const uint64_t all = n.keys.size() == 64u ? ~0ull : (1ull << n.keys.size()) - 1u;
        return n.other != kNoNode || (o.seen & all) != all;
    }

    bool may_close(const Open& o) const {
        const Node& n = node(o.node);
        return n.kind == NodeKind::Object ? (o.seen & n.required) == n.required : o.count >= n.min;
    }

    void close(Thread& t) {
        if (!may_close(t.open.back())) return;
        t.open.pop_back();
        end_value(t);
        keep(std::move(t));
    }

    void comma(Thread& t, uint8_t c, At at) {
        Open& o = t.open.back();
        if (c != ',' || t.gap > 0u) return;
        if (at == At::NextKey) {
            if (!key_left(o)) return;
        } else {
            if (o.count >= node(o.node).max) return;
            ++o.count;
            t.node = node(o.node).other;
        }
        go(t, at);
        keep(std::move(t));
    }

    void first_quote(Thread& t, uint8_t c) {
        if (c != '"' || !key_left(t.open.back())) return;
        const Node& n = node(t.open.back().node);
        go(t, At::InKey);
        t.high = static_cast<uint32_t>(n.keys.size());
        t.free = n.other != kNoNode;
        keep(std::move(t));
    }

    // The key ends at this quote as the named key `low` or as a key not named (never one spelt like a named key).
    void end_key(Thread& t) {
        Open&       o     = t.open.back();
        const Node& n     = node(o.node);
        const bool  named = t.low < t.high && n.keys[t.low].text.size() == t.pos;
        if (named) {
            if ((o.seen >> t.low & 1u) != 0u) return;
            o.seen |= 1ull << t.low;
            t.node = n.keys[t.low].node;
        } else {
            if (!t.free || t.utf8.owed != 0u) return;
            t.node = n.other;
        }
        go(t, At::Colon);
        keep(std::move(t));
    }

    void in_key(Thread& t, uint8_t c) {
        const std::vector<Key>& keys = node(t.open.back().node).keys;
        const uint64_t          seen = t.open.back().seen;
        const auto fits = [&](uint32_t i) { return keys[i].text.size() > t.pos && uint8_t(keys[i].text[t.pos]) == c; };
        uint32_t low = t.low, high = t.high;
        while (low < high && !fits(low)) ++low;
        while (high > low && !fits(high - 1u)) --high;
        bool left = false;
        for (uint32_t i = low; i < high; ++i) left = left || (seen >> i & 1u) == 0u;
        if (c == '"' && !left) return end_key(t);
        t.free = t.free && c >= 0x20u && c != '\\' && c != '"' && t.utf8.take(c);
        if (!left && !t.free) return;
        t.low  = low;
        t.high = high;
        ++t.pos;
        keep(std::move(t));
    }

    void value(Thread& t, uint8_t c) {
        const Node& n = node(t.node);
        if (n.kind != NodeKind::Choice) return start(t, c);
        for (const uint32_t id : n.choices) {
            Thread one = t;
            one.node   = id;
            start(one, c);
        }
    }

    void start(Thread& t, uint8_t c) {
        const Node& n = node(t.node);
        switch (n.kind) {
            case NodeKind::Object:
            case NodeKind::Array:
                if (c != (n.kind == NodeKind::Object ? '{' : '[') || t.open.size() >= kMaxNested) return;
                t.open.push_back(Open{t.node, 0u, 0u});
                go(t, n.kind == NodeKind::Object ? At::FirstKey : At::FirstItem);
                return keep(std::move(t));
            case NodeKind::String:
                if (c != '"') return;
                go(t, At::InString);
                return keep(std::move(t));
            case NodeKind::Number:
            case NodeKind::Integer:
                if (c != '-' && (c < '0' || c > '9')) return;
                go(t, At::Number);
                t.part = c == '-' ? Part::Minus : c == '0' ? Part::Zero : Part::Whole;
                t.pos  = 1u;
                return keep(std::move(t));
            case NodeKind::Fixed:
                go(t, At::Fixed);
                t.high = static_cast<uint32_t>(n.values.size());
                return fixed(t, c);
            case NodeKind::Choice: return;
        }
    }

    void in_string(Thread& t, uint8_t c) {
        const Node& n = node(t.node);
        if (t.utf8.owed == 0u) {
            if (c == '"') {
                if (t.count < n.min) return;
                end_value(t);
                return keep(std::move(t));
            }
            if (c < 0x20u || t.count >= n.max) return;
            if (n.max != kUnbounded || t.count < n.min) ++t.count;  // past its use the count stands still
            if (c == '\\') {
                t.at = At::Escape;
                return keep(std::move(t));
            }
        }
        if (t.utf8.take(c)) keep(std::move(t));
    }

    void escape(Thread& t, uint8_t c) {
        static constexpr std::string_view kShort = "\"\\/bfnrt";
        if (c == 'u') {
            t.at  = At::Hex;
            t.pos = 0u;
        } else if (kShort.find(char(c)) != std::string_view::npos) {
            t.at = At::InString;
        } else {
            return;
        }
        keep(std::move(t));
    }

    // Four hex digits; D800 to DFFF (half a character) are refused, the character itself is written instead.
    void hex(Thread& t, uint8_t c) {
        const bool digit = c >= '0' && c <= '9';
        const uint8_t up = c & 0xDFu;
        if (!digit && (up < 'A' || up > 'F')) return;
        if (t.pos == 1u && t.tight && !(digit && c <= '7')) return;
        t.tight = t.pos == 0u && !digit && up == 'D';
        if (++t.pos == 4u) {
            t.at  = At::InString;
            t.pos = 0u;
        }
        keep(std::move(t));
    }

    static bool number_goes(Thread& t, uint8_t c, bool whole_only) noexcept {
        const bool digit = c >= '0' && c <= '9';
        const Part was   = t.part;
        if (digit) {
            if (was == Part::Zero) return false;
            if (was == Part::Minus) t.part = c == '0' ? Part::Zero : Part::Whole;
            if (was == Part::Dot) t.part = Part::Fraction;
            if (was == Part::E || was == Part::Sign) t.part = Part::Exponent;
        } else if (whole_only) {
            return false;
        } else if (c == '.' && (was == Part::Zero || was == Part::Whole)) {
            t.part = Part::Dot;
        } else if ((c == 'e' || c == 'E') && number_ends(was) && was != Part::Exponent) {
            t.part = Part::E;
        } else if ((c == '+' || c == '-') && was == Part::E) {
            t.part = Part::Sign;
        } else {
            return false;
        }
        t.pos = t.part == was ? t.pos + 1u : 1u;
        return t.pos <= (t.part == Part::Exponent ? kMaxExponent : kMaxDigits);
    }

    void number(Thread& t, uint8_t c) {
        Thread longer = t;
        if (number_goes(longer, c, node(t.node).kind == NodeKind::Integer)) return keep(std::move(longer));
        if (!number_ends(t.part)) return;
        end_value(t);
        step(t, c);
    }

    void fixed(Thread& t, uint8_t c) {
        const std::vector<std::string>& v = node(t.node).values;
        const auto fits = [&](uint32_t i) { return v[i].size() > t.pos && uint8_t(v[i][t.pos]) == c; };
        uint32_t low = t.low, high = t.high;
        while (low < high && !fits(low)) ++low;
        while (high > low && !fits(high - 1u)) --high;
        if (low < high) {
            t.low  = low;
            t.high = high;
            ++t.pos;
            if (high - low == 1u && v[low].size() == t.pos) end_value(t);
            return keep(std::move(t));
        }
        if (t.pos == 0u || !fixed_ends(t)) return;
        end_value(t);
        step(t, c);
    }

    const Plan*         plan_ = nullptr;
    std::vector<Thread> threads_;
    std::vector<Thread> next_;
};

}  // namespace banz::core::guided
