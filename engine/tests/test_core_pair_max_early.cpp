// CPU test of the common core's early pair bound (banz/core/drafts/pair_max_early.hpp): the switch reads "1" only,
// the bound built on its own thread equals the blocking build float for float, a second start and unready tables
// are refused, take without a start falls back, and a started build left untaken is joined on destruction.
#include "banz/core/drafts/pair_max_early.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace dd = banz::core::drafts;
static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

struct Tables {
    std::vector<float> pred;
    std::vector<float> succ;
    uint32_t           rank  = 16u;
    uint32_t           vocab = 3001u;
    banz::spec::PairTables view() const { return banz::spec::PairTables{pred.data(), succ.data(), rank, vocab}; }
};

static Tables make_tables() {
    Tables                                t;
    std::mt19937                          rng(20261224u);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    t.pred.resize(size_t(t.vocab) * t.rank);
    t.succ.resize(size_t(t.vocab) * t.rank);
    for (float& v : t.pred) v = u(rng);
    for (float& v : t.succ) v = u(rng);
    return t;
}

static bool same_bounds(const dd::PairMax& a, const dd::PairMax& b, uint32_t vocab) {
    for (uint32_t p = 0u; p < vocab; ++p) {
        const float x = a.bound(int32_t(p));
        const float y = b.bound(int32_t(p));
        if (std::memcmp(&x, &y, sizeof(float)) != 0) return false;
    }
    return true;
}

static void switch_text() {
    check(!dd::pair_bound_early_from(nullptr), "unset: off (the blocking build, today's order)");
    check(!dd::pair_bound_early_from(""), "empty: off");
    check(!dd::pair_bound_early_from("0"), "0: off");
    check(!dd::pair_bound_early_from("on"), "on: off (only 1 turns it on)");
    check(dd::pair_bound_early_from("1"), "1: on");
}

static void same_floats() {
    const Tables t = make_tables();
    dd::PairMax  blocking;
    check(blocking.build(t.view(), 3u), "blocking build of the test tables");
    for (unsigned threads : {0u, 1u, 7u}) {
        dd::PairMaxEarly early;
        check(early.start(t.view(), threads), "early start on " + std::to_string(threads) + " threads");
        check(early.started(), "started after start");
        dd::PairMax got;
        double      wait_ms = -1.0;
        check(early.take(got, wait_ms) && got.ready() && wait_ms >= 0.0, "take joins and hands the bound over");
        check(same_bounds(blocking, got, t.vocab), "early bound equals the blocking bound float for float, threads " +
                                                       std::to_string(threads));
        dd::PairMax again;
        check(!early.take(again, wait_ms) && !again.ready(), "a second take hands nothing");
    }
}

static void refusals() {
    const Tables     t = make_tables();
    dd::PairMaxEarly early;
    dd::PairMax      got;
    double           wait_ms = 0.0;
    check(!early.started() && !early.take(got, wait_ms), "take without a start: false, the caller builds as before");
    check(!early.start(banz::spec::PairTables{}, 0u) && !early.started(), "unready tables refused, nothing started");
    check(early.start(t.view(), 2u), "start after a refusal");
    check(!early.start(t.view(), 2u), "a second start refused");
    check(early.take(got, wait_ms) && got.ready(), "the first build still taken");
    {
        dd::PairMaxEarly left;
        check(left.start(t.view(), 2u), "a build left untaken");
    }
    check(true, "an untaken build is joined when its holder ends (no terminate)");
}

int main() {
    switch_text();
    same_floats();
    refusals();
    std::printf("%s: %d failure(s)\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
