// Weight windows: weights that are expanded just before a matrix job go to a few on-chip banks in turn, and the
// producer (the vector engines) runs ahead of the consumer (the matrix engine) by at most the free banks.
// Plan, launch order and the checks of both, for any part size, engine count and region. No launch code here.
//
//   bank:     0        1        0        1          produce w waits for consume w - banks (same bank)
//   window:   0        1        2        3          consume w waits for produce w
//
// Every bank has one signal slot a side, so a wait names one bank and never the whole chain.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kWindowMaxBanks = 7u; // eight matrix signal slots, slot 0 stays with the plain chain ops

struct WindowRequest {
    uint64_t region_va    = 0ULL;
    uint64_t region_bytes = 0ULL;
    uint64_t part_bytes   = 0ULL; // one expanded part (an expert's matrix, a tile)
    uint32_t parts        = 0u;
    uint32_t banks        = 2u;
    uint32_t per_window   = 0u;   // 0: the size that keeps the most engines busy
};

struct WindowPlan {
    uint64_t region_va  = 0ULL;
    uint64_t bank_bytes = 0ULL;
    uint64_t part_bytes = 0ULL;
    uint32_t parts      = 0u;
    uint32_t per_window = 0u;
    uint32_t banks      = 0u;

    uint32_t windows() const noexcept { return per_window == 0u ? 0u : (parts + per_window - 1u) / per_window; }
    uint32_t window_of(uint32_t part) const noexcept { return part / per_window; }
    uint32_t first(uint32_t w) const noexcept { return w * per_window; }
    uint32_t count(uint32_t w) const noexcept { return std::min(per_window, parts - first(w)); }
    uint32_t bank(uint32_t w) const noexcept { return w % banks; }
    uint64_t bank_va(uint32_t w) const noexcept { return region_va + uint64_t(bank(w)) * bank_bytes; }
    uint64_t part_va(uint32_t part) const noexcept {
        return bank_va(window_of(part)) + uint64_t(part % per_window) * part_bytes;
    }
    // True when [va, va + bytes) lies in the parts that window `w` holds.
    bool holds(uint32_t w, uint64_t va, uint64_t bytes) const noexcept {
        const uint64_t lo = bank_va(w);
        const uint64_t hi = lo + uint64_t(count(w)) * part_bytes;
        return w < windows() && bytes != 0ULL && va >= lo && va < hi && bytes <= hi - va;
    }
};

// `work_of(n)`: the largest engine share, in index items, of one expansion of n parts; `items`: index items of a part.
// The best window keeps the most engines busy, n * items / work_of(n); among equals the largest (fewer handoffs).
template <class WorkOf>
uint32_t best_window(uint32_t max_parts, uint64_t items, WorkOf work_of) {
    uint32_t best      = 1u;
    uint64_t best_work = std::max<uint64_t>(1u, work_of(1u));
    for (uint32_t n = 2u; n <= max_parts; ++n) {
        const uint64_t work = std::max<uint64_t>(1u, work_of(n));
        if (uint64_t(n) * items * best_work >= uint64_t(best) * items * work) {
            best      = n;
            best_work = work;
        }
    }
    return best;
}

// Fills `out`; the return is empty, or the reason of the refusal.
template <class WorkOf>
[[nodiscard]] std::string plan_windows(const WindowRequest& r, uint64_t items, WorkOf work_of, WindowPlan& out) {
    out = WindowPlan{};
    if (r.region_va == 0ULL || r.part_bytes == 0ULL || r.parts == 0u) return "weight windows: no region or no parts";
    if (r.banks < 2u || r.banks > kWindowMaxBanks)
        return "weight windows: " + std::to_string(r.banks) + " banks, 2 to " + std::to_string(kWindowMaxBanks) + " fit";
    const uint64_t fit = r.region_bytes / r.banks / r.part_bytes;
    if (fit == 0ULL || r.per_window > fit)
        return "weight windows: " + std::to_string(r.banks) + " banks of " +
               std::to_string(std::max(1u, r.per_window)) + " parts of " + std::to_string(r.part_bytes) +
               " bytes do not fit in " + std::to_string(r.region_bytes) + " bytes";
    const uint32_t max_parts = static_cast<uint32_t>(std::min<uint64_t>(fit, r.parts));
    out.region_va  = r.region_va;
    out.part_bytes = r.part_bytes;
    out.parts      = r.parts;
    out.banks      = r.banks;
    out.per_window = r.per_window != 0u ? r.per_window : best_window(max_parts, items, work_of);
    out.bank_bytes = uint64_t(out.per_window) * r.part_bytes;
    return {};
}

struct WindowStep {
    bool     produce = false;
    uint32_t window  = 0u;
    bool     waits   = false; // on the other side's slot of this window's bank
    uint32_t slot    = 0u;    // signal slot of this step, 1 + bank, on its own side
};

// Windows from .. to - 1, for one chain. A chain starts when the one before it has ended, so every bank is free then.
struct WindowSpan {
    uint32_t from = 0u;
    uint32_t to   = 0u;
};

inline WindowSpan all_windows(const WindowPlan& p) noexcept { return {0u, p.windows()}; }

// produce the first `banks` windows, then consume w and produce w + banks in turn.
inline std::vector<WindowStep> window_steps(const WindowPlan& p, WindowSpan span) {
    std::vector<WindowStep> steps;
    steps.reserve(size_t(span.to - span.from) * 2u);
    const auto produce = [&](uint32_t w) {
        if (w < span.to) steps.push_back({true, w, w >= span.from + p.banks, 1u + p.bank(w)});
    };
    for (uint32_t w = span.from; w < span.from + p.banks; ++w) produce(w);
    for (uint32_t w = span.from; w < span.to; ++w) {
        steps.push_back({false, w, true, 1u + p.bank(w)});
        produce(w + p.banks);
    }
    return steps;
}

// Replays the order: a wait covers what the other side's slot of the bank was given before it. Empty when no window
// is written while it is still read, or read before it is written; else the first fault.
[[nodiscard]] inline std::string check_window_steps(const WindowPlan& p, WindowSpan span,
                                                    const std::vector<WindowStep>& steps) {
    const uint32_t       n = p.windows();
    if (span.from >= span.to || span.to > n) return "weight windows: a chain without windows";
    std::vector<int64_t> held(p.banks, -1); // the window whose parts the bank holds
    std::vector<uint8_t> read(n, 0u);
    uint32_t             produced = 0u;
    for (const WindowStep& s : steps) {
        const auto name = [&s] {
            return std::string(s.produce ? "write" : "read") + " of window " + std::to_string(s.window);
        };
        if (s.window >= n || s.slot != 1u + p.bank(s.window)) return "weight windows: " + name() + " has no such bank";
        int64_t& bank = held[p.bank(s.window)];
        if (!s.produce) {
            if (bank != int64_t(s.window)) return "weight windows: " + name() + " comes when the bank holds another";
            if (!s.waits) return "weight windows: " + name() + " does not wait for its write";
            read[s.window] = 1u;
            continue;
        }
        if (bank >= 0 && read[size_t(bank)] == 0u)
            return "weight windows: " + name() + " overruns window " + std::to_string(bank) + ", not read yet";
        if (bank >= 0 && !s.waits) return "weight windows: " + name() + " does not wait for the read before it";
        bank = int64_t(s.window);
        ++produced;
    }
    const bool all = produced == span.to - span.from &&
                     std::all_of(read.begin() + span.from, read.begin() + span.to, [](uint8_t r) { return r != 0u; });
    return all ? std::string{} : "weight windows: not every window is written and read";
}

// `off` (or nothing), `on`, or `<up>x<down>` parts a window with an optional `x<banks>`, for example 5x10 or 3x6x3.
struct WindowSwitch {
    bool     on    = false;
    uint32_t up    = 0u;
    uint32_t down  = 0u;
    uint32_t banks = 2u;
};

[[nodiscard]] inline std::string parse_window_switch(std::string_view text, WindowSwitch& out) {
    out = WindowSwitch{};
    if (text.empty() || text == "off" || text == "0") return {};
    out.on = true;
    if (text == "on" || text == "1") return {};
    const std::string raw(text.substr(0u, 16u));
    uint32_t          up = 0u, down = 0u, banks = 2u;
    char              rest = '\0';
    const bool        chars = text.size() <= 16u && raw.find_first_not_of("0123456789x") == std::string::npos;
    const int         got   = chars ? std::sscanf(raw.c_str(), "%3ux%3ux%3u%c", &up, &down, &banks, &rest) : 0;
    const bool        whole = got == 3 || (got == 2 && raw.back() != 'x');
    if (!whole || up == 0u || down == 0u || banks < 2u || banks > kWindowMaxBanks) {
        out = WindowSwitch{};
        return "weight windows: '" + std::string(text) + "' is not off, on or <up>x<down>[x<banks>]";
    }
    out.up    = up;
    out.down  = down;
    out.banks = banks;
    return {};
}

} // namespace banz::core
