// CPU test of the drafts by measured price (banz/core/serve/draft_prices.hpp) on a made up card: the step time stands by
// the size a step runs at (1, 2, 4, 6, 8, 12, 16, 24, 32 ... rows), a draft call's by the chats in it. Chats keep each draft
// with a fixed chance. The planner knows neither: it has to come close to the best fixed table at every chat count, fall
// back to plain steps on text the drafter cannot guess, and give the drafts to the chats that keep them.
#include "banz/core/serve/draft_prices.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace dp = banz::core::serve::draft_prices;
static int  failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

namespace {

constexpr uint32_t kDeepest = 15u, kMostRows = 272u;

uint32_t run_rows(uint32_t n) {
    for (const uint32_t b : {1u, 2u, 4u, 6u, 8u, 12u, 16u, 20u, 24u, 32u, 48u, 64u, 96u, 128u, 256u}) if (n <= b) return b;
    return kMostRows;
}
uint32_t run_seats(uint32_t n) { return n <= 1u ? 1u : n <= 2u ? 2u : n <= 4u ? 4u : n <= 8u ? 8u : 16u; }

double step_ms(uint32_t rows) {  // a card's shape: a start and about 1.3 ms a row
    static const std::map<uint32_t, double> ms{{1u, 23.2}, {2u, 25.1}, {4u, 25.8}, {6u, 27.0}, {8u, 31.0}, {12u, 32.5}, {16u, 38.0}, {20u, 46.0}, {24u, 50.0}, {32u, 62.0}};
    const auto it = ms.find(run_rows(rows));
    return it != ms.end() ? it->second : 20.0 + 1.3 * double(run_rows(rows));
}
// Where a chat's rows read together: groups of 4, 8 or 16 rows, whichever takes the fewest waves, copies included; a wave
// holds 6 rows alone or 6 groups.
struct Laid { uint32_t rows = 0u, waves = 0u; };
Laid laid(std::span<const uint32_t> rows) {
    Laid best{0u, UINT32_MAX};
    for (const uint32_t share : {16u, 8u, 4u}) {
        uint32_t alone = 0u, groups = 0u;
        for (const uint32_t n : rows) n == 1u ? void(++alone) : void(groups += (n + share - 1u) / share);
        const Laid l{(alone > 0u ? run_rows(alone) : 0u) + groups * share, (alone + 5u) / 6u + (groups + 5u) / 6u};
        if (l.waves < best.waves || (l.waves == best.waves && l.rows < best.rows)) best = l;
    }
    return best;
}
double laid_ms(const Laid& l) { return 16.0 + 5.4 * double(l.waves) + 0.2 * double(l.rows); }
double draft_ms(uint32_t seats) { return 3.5 + 3.5 * double(run_seats(seats)); }

struct Card {
    uint32_t seed = 7u;
    bool     hit(double chance) {
        seed = seed * 1664525u + 1013904223u;
        return double(seed >> 8u) / double(1u << 24u) < chance;
    }
};

using Depths = std::vector<uint32_t>;
struct World {
    std::vector<double> chance;  // by chat: that a draft is kept once those before it were
    bool                together = false;  // a chat's rows read together
    double              ms = 0.0, tokens = 0.0;

    // One step with `depths`; the planner, when there is one, learns what a runner would tell it.
    void step(Card& card, const Depths& depths, dp::Planner* planner, bool counted) {
        uint32_t rows = 0u, seats = 0u;
        for (const uint32_t d : depths) rows += 1u + d, seats += d > 0u ? 1u : 0u;
        Depths each = depths;
        for (uint32_t& n : each) ++n;
        const Laid   l        = laid(each);
        const double drafting = seats > 0u ? draft_ms(seats) : 0.0, stepping = together ? laid_ms(l) : step_ms(rows);
        if (planner != nullptr && seats > 0u) planner->draft_took(seats, drafting);
        if (planner != nullptr) together ? planner->size_took(l.rows, stepping) : planner->step_took(rows, stepping);
        if (counted) ms += drafting + stepping;
        for (uint32_t c = 0u; c < depths.size(); ++c) {
            uint32_t kept = 0u;
            while (kept < depths[c] && card.hit(chance[c])) ++kept;
            if (planner != nullptr && depths[c] > 0u) planner->checked(c, depths[c], kept);
            if (counted) tokens += 1.0 + kept;
        }
    }
    double rate() const { return tokens * 1e3 / ms; }
};

double fixed(const std::vector<double>& chance, uint32_t depth, uint32_t steps = 4000u, bool together = false) {
    World w{chance, together};
    Card  card;
    for (uint32_t i = 0u; i < steps; ++i) w.step(card, Depths(chance.size(), depth), nullptr, true);
    return w.rate();
}

dp::Planner planner(uint32_t deepest = kDeepest) { return dp::Planner({deepest, kMostRows, run_rows, run_seats}); }

dp::Ask ask_of(size_t chats, uint32_t start, uint64_t first_id = 100u) {
    dp::Ask ask;
    ask.start = start;
    for (uint32_t c = 0u; c < chats; ++c) ask.chats.push_back({c, first_id + c, kDeepest});
    return ask;
}

double priced(const std::vector<double>& chance, uint32_t start, Depths* last = nullptr, bool together = false) {
    World      w{chance, together};
    Card       card;
    dp::Limits limits{kDeepest, kMostRows, run_rows, run_seats};
    if (together) limits.laid_rows = [](std::span<const uint32_t> rows) { return laid(rows).rows; };
    dp::Planner p(std::move(limits));
    for (uint32_t i = 0u; i < 3000u; ++i) {
        const Depths d = p.plan(ask_of(chance.size(), start));
        w.step(card, d, &p, i >= 100u);
        if (last != nullptr && !p.probing()) *last = d;
    }
    return w.rate();
}

void near_the_best_table() {
    for (const uint32_t chats : {1u, 2u, 4u, 8u, 12u, 16u}) {
        for (const double chance : {0.1, 0.6, 0.93}) {
            const std::vector<double> all(chats, chance);
            double                    best = 0.0;
            uint32_t                  rows = 0u;
            for (uint32_t d = 0u; d <= kDeepest && chats * (d + 1u) <= kMostRows; ++d) {
                const double r = fixed(all, d);
                if (r > best) best = r, rows = d + 1u;
            }
            const double got = priced(all, 4u), plain = fixed(all, 0u);
            char         line[200];
            std::snprintf(line, sizeof line, "%u chats, chance %.2f: %.0f tok/s, best table %.0f at %u rows, plain %.0f", chats, chance, got, best, rows, plain);
            check(got >= 0.93 * best && got >= 0.96 * plain, line);
        }
    }
}

// Chats whose rows read together: a group is paid whole, so its size is the choice, and the size of a step is that of its
// groups, not of its rows. The planner has to find the best depth there too.
void near_the_best_group() {
    for (const double keep : {0.3, 0.85, 0.97}) {
        for (const uint32_t n : {1u, 4u, 8u, 16u}) {
            const std::vector<double> chance(n, keep);
            double                    best = 0.0;
            for (uint32_t d = 0u; d <= kDeepest; ++d) best = std::max(best, fixed(chance, d, 4000u, true));
            const double got = priced(chance, 8u, nullptr, true);
            check(got >= 0.93 * best, std::to_string(n) + " chats in groups, keep " + std::to_string(keep) + ": " + std::to_string(got) + " tok/s, the best table " + std::to_string(best));
        }
    }
}

// Two chats copy, six write new text: the copying ones get the drafts, and that beats every table.
void drafts_go_to_those_who_keep_them() {
    const std::vector<double> mixed{0.97, 0.2, 0.2, 0.2, 0.97, 0.2, 0.2, 0.2};
    double                    best = 0.0;
    for (uint32_t d = 0u; d <= kDeepest; ++d) best = std::max(best, fixed(mixed, d));
    Depths       last;
    const double got = priced(mixed, 4u, &last);
    check(got > 1.1 * best, "mixed chats: " + std::to_string(got) + " tok/s, the best table " + std::to_string(best));
    check(last[0] >= 4u && last[4] >= 4u && last[1] <= 1u && last[7] <= 1u, "the drafts are the copying chats'");
}

void start_and_limits() {
    dp::Planner p = planner();
    check(p.plan(ask_of(1u, 16u)) == Depths{0u}, "the plain size is timed first");
    p.step_took(1u, 57.0), p.step_took(1u, 23.0), p.step_took(1u, 23.0);
    check(p.plan(ask_of(1u, 16u)) == Depths{15u}, "then the table's rows until their size is timed");
    dp::Ask ask = ask_of(3u, 16u);
    ask.chats[0].room = 2u, ask.chats[1].room = 0u;
    for (int i = 0; i < 3; ++i) p.step_took(3u, 25.0);
    const Depths d = p.plan(ask);
    check(d.size() == 3u && d[0] == 2u && d[1] == 0u && d[2] == 15u, "never past a chat's room, none without room");
    check(p.plan(dp::Ask{}).empty(), "no chat, no plan");
    dp::Planner small({15u, 20u, run_rows, run_seats});
    for (int i = 0; i < 3; ++i) small.step_took(4u, 25.0);
    uint32_t rows = 4u;
    for (const uint32_t n : small.plan(ask_of(4u, 16u))) rows += n;
    check(rows <= 20u, "never past the step's rows");
}

// The first launch of a size builds its chains and one slow step says nothing: neither moves a price.
void clock() {
    dp::Clock c;
    check(!c.known(8u), "nothing measured");
    c.add(8u, 90.0);
    check(!c.known(8u), "the first of a size does not count");
    for (const double ms : {31.0, 30.0, 400.0, 31.0}) c.add(8u, ms);
    check(c.known(8u) && c.at(8u) == 31.0, "the middle of the last ones");
    for (int i = 0; i < 3; ++i) c.add(16u, 39.0);
    check(c.at(12u) == 31.0 && c.at(4u) == 31.0 && c.at(24u) == 47.0, "between two sizes the least it can take, below the first, on past the last");
}

// A new chat on a slot starts from what all chats kept, not from the one before it.
void new_chat() {
    dp::Planner p = planner();
    for (int i = 0; i < 3; ++i) p.step_took(1u, 23.0), p.step_took(16u, 38.0), p.draft_took(1u, 7.0);
    (void)p.plan(ask_of(1u, 16u, 5u));
    for (int i = 0; i < 40; ++i) p.checked(0u, 15u, 15u);
    check(p.expected(0u, 15u) > 14.0, "a chat that keeps all");
    (void)p.plan(ask_of(1u, 16u, 6u));
    check(p.expected(0u, 15u) < 16.0 && p.expected(0u, 15u) > 8.0, "the next one starts from the pool");
    for (int i = 0; i < 12; ++i) p.checked(0u, 15u, 0u);
    check(p.expected(0u, 15u) < 2.5, "and learns its own in a few checks: " + std::to_string(p.expected(0u, 15u)));
}

// Prompt pieces ride in the step: it takes `extra` ms more, whatever the writers check. What the planner makes of it against
// no drafts and the best level, and that the rows it asks for leave room for the piece.
void beside_a_prompt() {
    constexpr uint32_t kPiece = 129u;
    for (const uint32_t n : {1u, 4u, 8u, 15u}) {
        for (const double keep : {0.05, 0.85}) {
            const std::vector<double> chance(n, keep);
            dp::Limits limits{kDeepest, kMostRows, run_rows, run_seats};
            limits.laid_rows = [](std::span<const uint32_t> rows) { return laid(rows).rows; };
            dp::Planner p(std::move(limits));
            World       alone{chance, true};
            Card        card;
            for (uint32_t i = 0u; i < 300u; ++i) alone.step(card, p.plan(ask_of(n, 8u)), &p, false);
            const auto  beside = [&](const Depths& d, double& ms, double& tokens) {
                uint32_t rows = 0u, seats = 0u;
                Depths   each = d;
                for (uint32_t& r : each) rows += ++r, seats += r > 1u ? 1u : 0u;
                const double extra = 30.0, step = laid_ms(laid(each)) + extra;
                if (seats > 0u) p.draft_took(seats, draft_ms(seats));
                p.beside_took(laid(each).rows, kPiece, step);
                check(laid(each).rows + kPiece <= kMostRows, "writers and the piece fit the step");
                ms += step + (seats > 0u ? draft_ms(seats) : 0.0);
                for (uint32_t c = 0u; c < n; ++c) {
                    uint32_t kept = 0u;
                    while (kept < d[c] && card.hit(chance[c])) ++kept;
                    if (d[c] > 0u) p.checked(c, d[c], kept);
                    tokens += 1.0 + kept;
                }
            };
            double ms = 0.0, tokens = 0.0, plain_ms = 0.0, plain_tokens = 0.0;
            for (uint32_t i = 0u; i < 1000u; ++i) {
                dp::Ask ask = ask_of(n, 8u);
                ask.beside  = kPiece, ask.readers = 1u;
                beside(p.plan(ask), ms, tokens);
            }
            for (uint32_t i = 0u; i < 1000u; ++i) beside(Depths(n, 0u), plain_ms, plain_tokens);
            const double got = tokens * 1e3 / ms, plain = plain_tokens * 1e3 / plain_ms;
            check(got >= (keep > 0.5 ? 1.5 : 0.95) * plain, std::to_string(n) + " chats beside a prompt, keep " + std::to_string(keep) + ": " +
                      std::to_string(got) + " tok/s, without drafts " + std::to_string(plain));
        }
    }
    // Two chats copy, ten keep nothing and one reads: more tokens for the two would be paid by the eleven others.
    dp::Limits limits{kDeepest, kMostRows, run_rows, run_seats};
    limits.laid_rows = [](std::span<const uint32_t> rows) { return laid(rows).rows; };
    dp::Planner         mixed(std::move(limits));
    std::vector<double> chance(12u, 0.05);
    chance[3] = chance[7] = 0.95;
    World      w{chance, true};
    Card       card;
    const auto step = [&](const Depths& d) {
        Depths each = d;
        for (uint32_t& r : each) ++r;
        return laid_ms(laid(each)) + 30.0 + (std::any_of(d.begin(), d.end(), [](uint32_t x) { return x > 0u; }) ? draft_ms(12u) : 0.0);
    };
    for (uint32_t i = 0u; i < 400u; ++i) w.step(card, mixed.plan(ask_of(12u, 8u)), &mixed, false);
    dp::Ask twelve = ask_of(12u, 8u);
    twelve.beside = kPiece, twelve.readers = 1u;
    const double longer = step(mixed.plan(twelve)) / step(Depths(12u, 0u));
    check(longer < 1.35, "twelve chats of which two copy, beside a prompt: a step takes " + std::to_string(longer) + " of one without drafts");
    dp::Planner fresh({kDeepest, kMostRows, run_rows, run_seats});
    dp::Ask     ask = ask_of(4u, 8u);
    ask.beside      = kPiece;
    check(fresh.plan(ask) == Depths(4u, 0u), "nothing timed yet: no drafts beside a prompt");
}

}  // namespace

int main() {
    clock();
    start_and_limits();
    new_chat();
    near_the_best_table();
    near_the_best_group();
    drafts_go_to_those_who_keep_them();
    beside_a_prompt();
    std::printf("%s test_core_draft_prices: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
