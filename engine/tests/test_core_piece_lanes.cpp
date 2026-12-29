// SPDX-License-Identifier: Apache-2.0
// CPU test of the two lane prompt piece (engine/include/banz/core/piece_lanes.hpp): the rows of each lane, the order of
// the parts, the receive banks two sums in flight need (random schedules of 4 cards), and the time of a piece. No card.
#include "banz/core/piece_lanes.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_fail;
}

void test_rows() {
    auto r = core::piece_lane_rows(2048u, 2u, 128u);
    check(r.size() == 2u && r[0].begin == 0u && r[0].count == 1024u && r[1].begin == 1024u && r[1].count == 1024u, "even halves");
    r = core::piece_lane_rows(1000u, 2u, 128u);
    check(r.size() == 2u && r[0].count == 512u && r[1].begin == 512u && r[1].count == 488u, "cut on a tile");
    check(core::piece_lane_rows(200u, 2u, 128u).size() == 2u, "two tiles, two lanes");
    check(core::piece_lane_rows(128u, 2u, 128u).size() == 1u, "one tile stays one lane");
    r = core::piece_lane_rows(2048u, 1u, 128u);
    check(r.size() == 1u && r[0].count == 2048u, "one lane is the whole piece");
    check(core::piece_lane_rows(0u, 2u, 128u).empty(), "no rows, no lanes");
}

// One lane is today's order; two lanes keep: a lane's parts in order, lane 1 of a layer after lane 0 wrote its keys.
void test_order() {
    const auto one = core::piece_lane_order(3u, 1u);
    check(one.size() == 6u, "one lane: attention and FFN a layer");
    for (uint32_t i = 0u; i < one.size(); ++i) {
        check(one[i].layer == i / 2u && one[i].lane == 0u && one[i].part == (i % 2u ? core::LanePart::kFfn : core::LanePart::kAttention),
              "one lane: today's order");
    }
    const auto two = core::piece_lane_order(3u, 2u);
    check(two.size() == 12u, "two lanes: twice the parts");
    std::vector<int> next(2u, 0);
    std::vector<int> keys(3u, 0);
    for (const auto& s : two) {
        const int part = static_cast<int>(2u * s.layer) + (s.part == core::LanePart::kFfn ? 1 : 0);
        check(next[s.lane]++ == part, "a lane's parts in order");
        if (s.part != core::LanePart::kAttention) continue;
        check(keys[s.layer] == static_cast<int>(s.lane), "keys of earlier rows are written first");
        ++keys[s.layer];
    }
}

// A card of the schedule: `sent` and `done` count its sums. One hop: a sum is done when all peers' parts of it landed
// and were read. Two phases: a card is done only when every card has read its first phase parts.
struct Cards {
    std::vector<uint32_t> sent, read, done;
};

bool can_send(const Cards& c, size_t i, uint32_t lanes, uint32_t sums) {
    return c.sent[i] < sums && c.sent[i] < c.done[i] + lanes;
}
bool all_past(const std::vector<uint32_t>& v, uint32_t at) {
    for (uint32_t x : v) if (x <= at) return false;
    return true;
}

// True when some schedule writes a receive slot of a bank that its owner has not read yet.
bool overwrites(bool two_phases, uint32_t lanes, uint32_t banks, uint32_t seed) {
    constexpr uint32_t kSums = 40u;
    std::mt19937       rng(seed);
    Cards              c{std::vector<uint32_t>(4u, 0u), std::vector<uint32_t>(4u, 0u), std::vector<uint32_t>(4u, 0u)};
    for (uint32_t move = 0u; move < 20000u; ++move) {
        const size_t i = (rng() % 8u) ? rng() % 3u : 3u;  // card 3 is slow
        switch (rng() % 3u) {
        case 0u:
            if (!can_send(c, i, lanes, kSums)) break;
            for (size_t p = 0u; p < 4u; ++p)
                if (p != i && c.sent[i] >= banks && c.read[p] <= c.sent[i] - banks) return true;
            ++c.sent[i];
            break;
        case 1u:
            if (c.read[i] < kSums && all_past(c.sent, c.read[i])) ++c.read[i];
            break;
        default:
            if (c.done[i] < c.read[i] && (!two_phases || all_past(c.read, c.done[i]))) ++c.done[i];
        }
    }
    return false;
}

bool any_overwrite(bool two_phases, uint32_t lanes, uint32_t banks) {
    for (uint32_t s = 0u; s < 200u; ++s)
        if (overwrites(two_phases, lanes, banks, s)) return true;
    return false;
}

void test_banks() {
    using core::ExchangeAlgo;
    check(core::piece_lane_banks(1u, ExchangeAlgo::kOneHop) == core::kExchangeBanks, "one lane, one hop: the core's two banks");
    for (uint32_t lanes : {1u, 2u}) {
        for (bool sg : {false, true}) {
            const uint32_t    n   = core::piece_lane_banks(lanes, sg ? ExchangeAlgo::kScatterGather : ExchangeAlgo::kOneHop);
            const std::string tag = std::to_string(lanes) + (sg ? " lanes, two phases" : " lanes, one hop");
            check(!any_overwrite(sg, lanes, n), tag + ": enough banks");
            check(n == 1u || any_overwrite(sg, lanes, n - 1u), tag + ": one bank less is caught");
        }
    }
    for (const auto& s : core::piece_lane_order(4u, 2u)) check(s.bank(2u) == s.lane, "two banks: a bank a lane");
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-6; }

void test_time() {
    core::PieceTimes t{};
    t.layers = 10u;
    t.attention_us = 100.0;
    t.ffn_us       = 100.0;
    t.sum_us       = 60.0;
    check(near(core::piece_lane_us(t, 1u), 10.0 * 2.0 * 160.0), "one lane: work plus wire");
    // Halves of 50 on the engine, 30 on the wire: the wire hides but for the last sum.
    check(near(core::piece_lane_us(t, 2u), 10.0 * 200.0 + 30.0), "two lanes: the engine sets the time");
    t.sum_us = 200.0;
    check(core::piece_lane_us(t, 2u) >= 20.0 * 200.0 && core::piece_lane_us(t, 2u) <= 20.0 * 200.0 + 100.0, "wire bound: the wire sets the time");
    t.sum_us     = 0.0;
    t.part_fixed_us = 5.0;
    check(near(core::piece_lane_us(t, 1u), 2100.0) && near(core::piece_lane_us(t, 2u), 2200.0), "a lane pays the fixed cost again");
    check(core::piece_lanes_pay(t) == 1u, "no wire: one lane");
    t.sum_us = 60.0;
    check(core::piece_lanes_pay(t) == 2u, "wire to hide: two lanes");
}

}  // namespace

int main() {
    test_rows();
    test_order();
    test_banks();
    test_time();
    std::printf("core_piece_lanes: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
