// CTest test_core_split_rule: the core rows split rule (banz/core/split_rule.hpp). Off: every round takes the split and
// the bank keeps every layer (today's behavior). "1": the measured prices, so cut rounds take it, full rounds stay with
// today's way and the bank keeps the cut layers only. Own prices per kind, a kind left out takes nothing, a value it
// cannot read takes nothing and says why, a cut at or past the last layer keeps them all.
#include "banz/core/split_rule.hpp"

#include <cstdio>
#include <string>

namespace {

namespace core = banz::core;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
}

void test_off_keeps_today() {
    for (const char* v : {static_cast<const char*>(nullptr), "", "0"}) {
        const core::SplitRule r = core::parse_split_rule(v);
        check(!r.on, "off: rule off");
        check(core::split_takes(r, true) && core::split_takes(r, false), "off: every round takes the split");
        check(core::split_bank_layers(r, 21u, 40u) == 40u, "off: bank keeps every layer");
    }
}

void test_measured_prices() {
    const core::SplitRule r = core::parse_split_rule("1");
    check(r.on && r.why.empty(), "1: on, nothing refused");
    check(core::split_takes(r, true), "1: a cut round takes the split (421.2 under 462)");
    check(!core::split_takes(r, false), "1: a full round stays with today's way (1472.7 over 1133)");
    check(core::split_bank_layers(r, 21u, 40u) == 21u, "1: bank keeps the 21 cut layers");
    check(core::split_bank_layers(r, 0u, 40u) == 0u, "1: no ladder, no cut round: the split stays off");
}

void test_own_prices() {
    const core::SplitRule both = core::parse_split_rule("cut=400/460,full=900/1100");
    check(core::split_takes(both, true) && core::split_takes(both, false), "own: both kinds win");
    check(core::split_bank_layers(both, 21u, 40u) == 40u, "own: full rounds take it, bank keeps all");
    const core::SplitRule cut_only = core::parse_split_rule("cut=400/460");
    check(core::split_takes(cut_only, true) && !core::split_takes(cut_only, false), "own: a kind left out takes nothing");
    const core::SplitRule tie = core::parse_split_rule("cut=460/460");
    check(!core::split_takes(tie, true), "own: an equal price keeps today's way");
    check(core::split_bank_layers(cut_only, 40u, 40u) == 40u, "own: a cut at the last layer keeps them all");
    check(core::split_bank_layers(cut_only, 55u, 40u) == 40u, "own: a cut past the last layer keeps them all");
}

void test_unreadable_takes_nothing() {
    for (const char* v : {"yes", "cut=400", "cut=x/460", "cut=400/460,ful=1/2", "cut=-1/460", "cut=400/460x"}) {
        const core::SplitRule r = core::parse_split_rule(v);
        check(r.on && !r.why.empty(), std::string("unreadable \"") + v + "\": on with a reason");
        check(!core::split_takes(r, true) && !core::split_takes(r, false),
              std::string("unreadable \"") + v + "\": no round takes the split");
        check(core::split_bank_layers(r, 21u, 40u) == 0u, std::string("unreadable \"") + v + "\": no bank");
    }
}

}  // namespace

int main() {
    test_off_keeps_today();
    test_measured_prices();
    test_own_prices();
    test_unreadable_takes_nothing();
    std::printf("test_core_split_rule: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
