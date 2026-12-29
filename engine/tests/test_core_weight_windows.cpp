// CTest core_weight_windows: the bank plan and the launch order of weight windows (banz/core/weight_windows.hpp) for
// expert shapes of every card layout, replayed on two engine queues with random run times, and with planted overruns.
#include "banz/core/weight_windows.hpp"

#include <cstdio>
#include <random>

namespace {

using banz::core::WindowPlan;
using banz::core::WindowRequest;
using banz::core::WindowSpan;
using banz::core::WindowStep;
using banz::core::WindowSwitch;

int g_failed = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

constexpr uint64_t kMiB = 1ULL << 20;

// The largest box when `items` index items of each of n parts are cut for 24 engines, whole engines a part.
uint64_t even_work(uint32_t n, uint64_t items) {
    const uint64_t engines = std::max(1u, 24u / n);
    return (items + engines - 1u) / engines;
}

WindowPlan plan(const WindowRequest& r, uint64_t items, std::string* why = nullptr) {
    WindowPlan        p;
    const std::string w = plan_windows(r, items, [&](uint32_t n) { return even_work(n, items); }, p);
    if (why) *why = w;
    return p;
}

// Two queues in order, one step at a time each, every step as long as `rng` says. A step starts when its queue is free
// and what it waits for (all the other side signalled on its slot before it) has ended. Returns a clash, or nothing:
// two uses of a bank at one time with a write among them, or a read of a bank last written for another window.
std::string replay(const WindowPlan& p, const std::vector<WindowStep>& steps, std::mt19937& rng) {
    struct Use { double from, to; bool write; uint32_t window; };
    std::vector<std::vector<Use>> bank(p.banks);
    std::vector<double>           slot_end[2] = {std::vector<double>(p.banks + 1u, 0.0), std::vector<double>(p.banks + 1u, 0.0)};
    double                        queue[2]    = {0.0, 0.0};
    std::uniform_real_distribution<double> len(0.1, 30.0);
    for (const WindowStep& s : steps) {
        const int    side  = s.produce ? 1 : 0;
        const double from  = std::max(queue[side], s.waits ? slot_end[1 - side][s.slot] : 0.0);
        const double to    = from + len(rng);
        queue[side]        = to;
        slot_end[side][s.slot] = std::max(slot_end[side][s.slot], to);
        const Use* last = nullptr;
        for (const Use& u : bank[p.bank(s.window)]) {
            if ((u.write || s.produce) && u.from < to && from < u.to)
                return "window " + std::to_string(s.window) + " meets window " + std::to_string(u.window);
            if (u.write) last = &u;
        }
        if (!s.produce && (last == nullptr || last->window != s.window))
            return "window " + std::to_string(s.window) + " reads another window's parts";
        bank[p.bank(s.window)].push_back({from, to, s.produce, s.window});
    }
    return {};
}

void check_plan(const WindowRequest& r, uint64_t items, const std::string& tag, std::mt19937& rng) {
    std::string      why;
    const WindowPlan p = plan(r, items, &why);
    if (!why.empty()) {
        check(false, tag + ": " + why);
        return;
    }
    uint32_t sum = 0u;
    bool     in  = true;
    for (uint32_t w = 0u; w < p.windows(); ++w) sum += p.count(w);
    for (uint32_t e = 0u; e < p.parts; ++e) {
        in = in && p.holds(p.window_of(e), p.part_va(e), p.part_bytes) && p.part_va(e) >= r.region_va &&
             p.part_va(e) + p.part_bytes <= r.region_va + r.region_bytes;
    }
    check(sum == r.parts && in, tag + ": every part once and inside the region");
    for (const uint32_t length : {p.windows(), 1u + uint32_t(rng() % 20u)}) { // in one chain, and cut into several
        uint32_t covered = 0u;
        for (WindowSpan c{0u, 0u}; c.to < p.windows();) {
            c = {c.to, std::min(p.windows(), c.to + length)};
            covered += c.to - c.from;
            const std::vector<WindowStep> steps = window_steps(p, c);
            check(check_window_steps(p, c, steps).empty(), tag + ": order " + check_window_steps(p, c, steps));
            for (int i = 0; i < 20; ++i) {
                const std::string clash = replay(p, steps, rng);
                if (!clash.empty()) return check(false, tag + ": " + clash);
            }
        }
        check(covered == p.windows(), tag + ": every window in one chain");
    }
}

void test_layouts(std::mt19937& rng) {
    const uint64_t regions[] = {48u * kMiB - 65536u, 28u * kMiB};
    for (uint32_t cards : {1u, 2u, 4u, 8u}) {
        for (uint32_t parts : {1u, 2u, 3u, 7u, 61u, 181u, 256u}) {
            for (uint32_t banks : {2u, 3u}) {
                for (uint64_t region : regions) {
                    const uint32_t inner = 512u / cards;
                    const std::string tag = std::to_string(cards) + " cards, " + std::to_string(parts) + " parts, " +
                                            std::to_string(banks) + " banks, " + std::to_string(region);
                    WindowRequest up{0x1000000ULL, region, 2ULL * 2048u * 2u * inner, parts, banks, 0u};
                    WindowRequest down{0x1000000ULL, region, 2ULL * 2048u * inner, parts, banks, 0u};
                    check_plan(up, 64u / cards, tag + ", up", rng);
                    check_plan(down, 32u / cards, tag + ", down", rng);
                }
            }
        }
    }
}

void test_sizes() {
    WindowRequest r{0x1000ULL, 48u * kMiB - 65536u, 4u * kMiB, 181u, 2u, 5u};
    std::string   why;
    WindowPlan    p = plan(r, 64u, &why);
    check(why.empty() && p.windows() == 37u && p.count(36u) == 1u && p.bank_bytes == 20u * kMiB, "two banks of five");
    r.per_window = 0u;
    p            = plan(r, 64u, &why);
    check(p.per_window == 3u, "whole engines a part: three parts use all 24, took " + std::to_string(p.per_window));
    r.per_window = 6u;
    p            = plan(r, 64u, &why);
    check(!why.empty() && p.windows() == 0u, "two banks of six do not fit and are refused");
    r.per_window = 0u;
    r.region_bytes = 7u * kMiB;
    plan(r, 64u, &why);
    check(!why.empty(), "a region under two parts is refused");
    r.banks = 8u;
    plan(r, 64u, &why);
    check(!why.empty(), "more banks than signal slots are refused");
}

// Each planted fault must be named by the check, and must clash in the replay where run times decide.
void test_planted_overruns(std::mt19937& rng) {
    const WindowPlan              p    = plan({0x1000ULL, 48u * kMiB, 4u * kMiB, 40u, 2u, 5u}, 64u);
    const WindowSpan              all  = all_windows(p);
    const std::vector<WindowStep> good = window_steps(p, all);
    const auto fault = [&](const char* what, std::vector<WindowStep> steps, bool clashes) {
        check(!check_window_steps(p, all, steps).empty(), std::string("the check names: ") + what);
        bool seen = false;
        for (int i = 0; i < 200 && !seen; ++i) seen = !replay(p, steps, rng).empty();
        check(seen || !clashes, std::string("the replay meets: ") + what);
    };
    std::vector<WindowStep> s = good;
    for (WindowStep& x : s) x.waits = x.waits && !(x.produce && x.window == 4u);
    fault("a write that does not wait for the read before it", s, true);
    s = good;
    for (WindowStep& x : s) x.waits = x.waits && !(!x.produce && x.window == 3u);
    fault("a read that does not wait for its write", s, true);
    s = good;
    for (size_t i = 1u; i < s.size(); ++i) {
        if (s[i].produce && s[i].window == 4u) { std::swap(s[i], s[i - 1u]); break; }
    }
    fault("a write one step early", s, true);
    s = good;
    s.pop_back();
    fault("a window that is never read", s, false);
    s         = good;
    s[3].slot = 2u + p.banks;
    check(!check_window_steps(p, all, s).empty(), "the check names: a slot of no bank");
    check(!check_window_steps(p, {0u, 5u}, good).empty(), "the check names: windows of another chain");
    check(!check_window_steps(p, {3u, 3u}, {}).empty(), "the check names: a chain without windows");
}

void test_switch() {
    WindowSwitch s;
    check(parse_window_switch("", s).empty() && !s.on, "nothing is off");
    check(parse_window_switch("off", s).empty() && !s.on, "off");
    check(parse_window_switch("on", s).empty() && s.on && s.up == 0u && s.banks == 2u, "on");
    check(parse_window_switch("5x10", s).empty() && s.on && s.up == 5u && s.down == 10u && s.banks == 2u, "5x10");
    check(parse_window_switch("3x6x3", s).empty() && s.up == 3u && s.down == 6u && s.banks == 3u, "3x6x3");
    for (const char* bad : {"yes", "5", "5x", "x5", "0x4", "5x10x1", "5x10x9", "5x10x2x2", "5x10x", "-1x4", "5x10 ", "99999x2"})
        check(!parse_window_switch(bad, s).empty() && !s.on, std::string("refused: ") + bad);
}

} // namespace

int main() {
    std::mt19937 rng(7u);
    test_layouts(rng);
    test_sizes();
    test_planted_overruns(rng);
    test_switch();
    std::printf("core_weight_windows: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
