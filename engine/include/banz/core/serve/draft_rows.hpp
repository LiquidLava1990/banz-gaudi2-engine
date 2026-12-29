// SPDX-License-Identifier: Apache-2.0
// Common core: how many rows each writing chat checks in one step at a chat count (its anchor and rows - 1 drafts),
// the serve loop's draft choice as a number per count, not a rule per model. The value BANZ_CORE_DRAFT_ROWS lists
// "<count>:<rows>" entries with rising counts, e.g. "1:7,2:3,4:4,8:3,12:3,16:1": a count takes the entry of the largest
// count at or below it, a count below the first entry and rows 0 or 1 mean plain steps (one row a chat). Counts 1 to
// 64, rows 0 to 16. Unset, empty or "0": off (the model's own depth rule, no change); a misspelt value is refused
// with its reason. Each model's card measures where drafts pay (step time of N x rows against N rows, kept tokens a
// check) and the spec value carries the result.
#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>

namespace banz::core::serve::draft_rows {

inline constexpr uint32_t kMostCount = 64u;
inline constexpr uint32_t kMostRows  = 16u;

class Table {
public:
    // Rows a chat checks when `chats` write in the step (1: plain).
    [[nodiscard]] constexpr uint32_t rows(uint32_t chats) const noexcept {
        const uint32_t r = rows_[chats < kMostCount ? chats : kMostCount];
        return r < 2u ? 1u : r;
    }
    // The deepest check any count asks.
    [[nodiscard]] constexpr uint32_t most() const noexcept {
        uint32_t m = 1u;
        for (const uint32_t r : rows_) m = r > m ? r : m;
        return m;
    }
    [[nodiscard]] const std::string& text() const noexcept { return text_; }

private:
    friend std::optional<Table> parse(std::string_view s);
    std::array<uint32_t, kMostCount + 1u> rows_{};
    std::string                           text_;
};

namespace detail {
inline bool digits(std::string_view s, uint32_t most, uint32_t& out) {
    if (s.empty() || s.size() > 2u) return false;
    uint32_t v = 0u;
    for (const char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10u + uint32_t(c - '0');
    }
    out = v;
    return v <= most;
}
}  // namespace detail

// "<count>:<rows>[,...]" with counts rising from 1 to 64 and rows 0 to 16; empty on anything else.
inline std::optional<Table> parse(std::string_view s) {
    Table    t;
    uint32_t last = 0u;
    uint32_t prev = 1u;  // rows below the first entry: plain
    t.text_       = std::string(s);
    if (s.empty()) return std::nullopt;
    while (true) {
        const size_t           comma = s.find(',');
        const std::string_view item  = s.substr(0u, comma);
        const size_t           colon = item.find(':');
        uint32_t               count = 0u, rows = 0u;
        if (colon == std::string_view::npos || !detail::digits(item.substr(0u, colon), kMostCount, count) ||
            !detail::digits(item.substr(colon + 1u), kMostRows, rows) || count <= last) {
            return std::nullopt;
        }
        for (uint32_t c = last + 1u; c < count; ++c) t.rows_[c] = prev;
        t.rows_[count] = rows;
        prev           = rows;
        last           = count;
        if (comma == std::string_view::npos) break;
        s.remove_prefix(comma + 1u);
    }
    for (uint32_t c = last + 1u; c <= kMostCount; ++c) t.rows_[c] = prev;
    return t;
}

// The switch, read here only. Off (unset, empty, "0"): no table and no reason; a misspelt value: no table, `err` says why.
inline std::optional<Table> from_env(std::string& err) {
    err.clear();
    const char* v = std::getenv("BANZ_CORE_DRAFT_ROWS");
    if (v == nullptr || *v == '\0' || std::string_view(v) == "0") return std::nullopt;
    auto t = parse(v);
    if (!t) {
        err = std::string("BANZ_CORE_DRAFT_ROWS=\"") + v +
              "\" is not \"<count>:<rows>,...\" (counts rising 1 to 64, rows 0 to 16)";
    }
    return t;
}

inline std::string start_line(const Table& t) { return "[DRAFT_ROWS] on: " + t.text(); }

}  // namespace banz::core::serve::draft_rows
