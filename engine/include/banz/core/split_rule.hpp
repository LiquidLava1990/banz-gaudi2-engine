// Core rows split rule: which prompt rounds take a rows split over the cards and which stay with the tensor split of
// today, from a price a round kind (measured or from a spec), never from a model name. Two kinds: a cut round runs
// only the layers below its ladder end, a full round runs every layer. A kind takes the split when its split price is
// under today's. The weights the split keeps on a card then follow the kinds that take it: the cut layers alone when
// only cut rounds take it. Switch BANZ_CORE_SPLIT_RULE, off by default (unset or "0": every round as before):
//   "1"                        the prices measured on cards (rows split session rs1, 4 cards, 4,096 row rounds);
//   "cut=S/T,full=S/T"         own prices in ms, S the split, T today's; a kind left out takes no split.
// Header only, no card call.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

namespace banz::core {

inline constexpr const char* kSplitRuleEnv = "BANZ_CORE_SPLIT_RULE";

// One round kind's two prices in ms; unknown (0) never takes the split.
struct SplitPrice {
    double split_ms = 0.0;
    double today_ms = 0.0;

    bool known() const noexcept { return split_ms > 0.0 && today_ms > 0.0; }
    bool wins() const noexcept { return known() && split_ms < today_ms; }
};

struct SplitRule {
    bool        on = false;
    SplitPrice  cut;
    SplitPrice  full;
    std::string why;  // a value it could not read, else empty
};

// rs1 (12-24, cards 4 to 7): a cut 4,096 row round 421.2 ms against two of today's 2,048 row launches, 456 to 468;
// a full round 1,472.7 against 1,126 to 1,140 (middles taken).
inline constexpr SplitPrice kSplitCutMeasured{421.2, 462.0};
inline constexpr SplitPrice kSplitFullMeasured{1472.7, 1133.0};

namespace split_rule_detail {

// "S/T" into a price; false when either side is not a positive number.
inline bool read_price(const std::string& s, SplitPrice& out) {
    const size_t slash = s.find('/');
    if (slash == std::string::npos) return false;
    char*        end   = nullptr;
    const double split = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + slash) return false;
    const char*  t     = s.c_str() + slash + 1;
    const double today = std::strtod(t, &end);
    if (end == t || *end != '\0' || !(split > 0.0) || !(today > 0.0)) return false;
    out = SplitPrice{split, today};
    return true;
}

// One "kind=S/T" item into `rule`; false (why set) when the kind or the price is unknown.
inline bool read_item(const std::string& item, SplitRule& rule) {
    const size_t eq   = item.find('=');
    const std::string kind = eq == std::string::npos ? item : item.substr(0, eq);
    SplitPrice*  dst  = kind == "cut" ? &rule.cut : (kind == "full" ? &rule.full : nullptr);
    if (dst == nullptr || eq == std::string::npos || !read_price(item.substr(eq + 1), *dst)) {
        rule.why = std::string(kSplitRuleEnv) + ": cannot read \"" + item + "\" (want cut=S/T or full=S/T in ms)";
        return false;
    }
    return true;
}

}  // namespace split_rule_detail

// The rule of a switch value. A value it cannot read turns the rule on with no kind taking the split (why says so):
// a typo never sends full rounds to the split.
inline SplitRule parse_split_rule(const char* v) {
    SplitRule rule;
    if (v == nullptr || v[0] == '\0' || std::string(v) == "0") return rule;
    rule.on = true;
    if (std::string(v) == "1") {
        rule.cut  = kSplitCutMeasured;
        rule.full = kSplitFullMeasured;
        return rule;
    }
    const std::string all(v);
    size_t            beg = 0;
    while (beg <= all.size()) {
        const size_t comma = all.find(',', beg);
        const size_t end   = comma == std::string::npos ? all.size() : comma;
        if (!split_rule_detail::read_item(all.substr(beg, end - beg), rule)) {
            rule.cut  = SplitPrice{};
            rule.full = SplitPrice{};
            return rule;
        }
        if (comma == std::string::npos) break;
        beg = comma + 1;
    }
    return rule;
}

// Whether a round of this kind takes the split; with the rule off every round does (as before).
inline bool split_takes(const SplitRule& rule, bool cut_round) noexcept {
    if (!rule.on) return true;
    return cut_round ? rule.cut.wins() : rule.full.wins();
}

// The layers [0, n) whose split weights a card keeps: all with the rule off or when full rounds take the split, the
// cut layers when only cut rounds take it, 0 when no kind does (the split stays off).
inline uint32_t split_bank_layers(const SplitRule& rule, uint32_t cut_layers, uint32_t all_layers) noexcept {
    if (!rule.on || split_takes(rule, false)) return all_layers;
    if (split_takes(rule, true) && cut_layers > 0u) return cut_layers < all_layers ? cut_layers : all_layers;
    return 0u;
}

}  // namespace banz::core
