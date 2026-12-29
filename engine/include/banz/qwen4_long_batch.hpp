#pragma once
// Which long chats may draft and be checked together. BANZ_QWEN4_BDF2_LONG: 0 off, <n> up to n chats in slots 0 to n-1, <n>any up to n
// chats in any slots (qwen4_slot_table.hpp).
// Without "any" the card checks a group in one chain only when its chats sit in slots 0 to B-1. Other groups take the old path, which unpacks
// each chat's whole KV: 164 ms a step for 2 chats of 40,600 tokens, against 23 ms. A chat whose index keys have a gap makes the one
// chain read every token: 199 ms for 4 chats, against 38 ms.
#include "banz/core/draft_pay.hpp"
#include "banz/qwen4_idx_rule.hpp"
#include "banz/qwen4_slot_table.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace banz::qwen4::long_batch {

struct Rule { uint32_t most_chats = 0u; bool any_slot = false; };

// Empty when `text` is neither a number up to kMostChats nor one followed by "any".
inline std::optional<Rule> parse_rule(const char* text) {
    std::string_view s = text ? text : "";
    if (s.empty()) return Rule{};
    if (s.front() < '0' || s.front() > '0' + static_cast<int>(slot_table::kMostChats)) return std::nullopt;
    const Rule rule{static_cast<uint32_t>(s.front() - '0'), s.size() > 1u};
    s.remove_prefix(1u);
    if (!s.empty() && s != "any") return std::nullopt;
    return rule;
}

enum class CheckPath { kOneChain, kAllTokens, kOldPath };

// `slots` in ascending order; `positions[i]` is the next token of the chat in `slots[i]`.
inline CheckPath check_path(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& positions, const idx_rule::Coverage& keys,
                            bool any_slot = false) {
    if (!slot_table::in_order(slots) && (!any_slot || slots.size() > slot_table::kMostChats)) return CheckPath::kOldPath;
    bool complete = slots.size() == positions.size();
    for (size_t b = 0u; b < slots.size(); ++b) complete = complete && keys.covers(slots[b], positions[b]);
    return complete ? CheckPath::kOneChain : CheckPath::kAllTokens;
}

class Gate {
public:
    explicit Gate(uint32_t most_chats) : most_chats_(most_chats) {}

    // `group` names the chats that write now; a change starts the group afresh.
    bool may_join(size_t chats, uint64_t group, CheckPath path) {
        if (group != group_) {
            group_        = group;
            slow_         = 0u;
            rearm_unused_ = true;
        }
        open_ = chats >= 2u && chats <= most_chats_ && path == CheckPath::kOneChain && slow_ < kSlowInARow;
        return open_;
    }
    // True once for a group that may draft: its chats get back the drafters that plain steps took.
    bool take_rearm() {
        const bool now = open_ && rearm_unused_;
        if (now) rearm_unused_ = false;
        return now;
    }
    // The time of a check of the current group. The first use of a chain is slow once, so two in a row close the group.
    void checked(double ms) { slow_ = ms > kSlowMs ? slow_ + 1u : (slow_ < kSlowInARow ? 0u : slow_); }

private:
    static constexpr double   kSlowMs     = 60.0;
    static constexpr uint32_t kSlowInARow = 2u;

    uint32_t most_chats_   = 0u;
    uint64_t group_        = 0ULL;
    uint32_t slow_         = 0u;
    bool     open_         = false;
    bool     rearm_unused_ = true;
};

// One step's answer for long chats: may they draft together (open), do their lost drafters come back first (rearm),
// and did the draft pay rule decide (by_pay).
struct LongStep {
    bool open   = false;
    bool rearm  = false;
    bool by_pay = false;
};

// Chat counts outside the pay table (or no table) take the gate's path unchanged. The pay rule only narrows the gate:
// at a count in its table it is asked only when the gate opens (chat cap, one chain, slow guard), and only with
// DF2_REARM on, because its plain stretches take the drafters and only a rearm gives them back; with DF2_REARM off those
// counts stay plain, as under a cap below them. Each check is timed by the gate as before (the caller's checked()).
template <class PayOpen>
LongStep long_step(Gate& gate, const ::banz::core::draft_pay::Table* pay, size_t chats, uint64_t group, CheckPath path, bool rearm_on,
                   PayOpen&& pay_open) {
    const bool open = gate.may_join(chats, group, path);
    if (pay == nullptr || !pay->has(chats)) return {open, rearm_on && gate.take_rearm(), false};
    const bool by = open && rearm_on && pay_open();
    if (by) (void)gate.take_rearm();
    return {by, by, by};
}

}  // namespace banz::qwen4::long_batch
