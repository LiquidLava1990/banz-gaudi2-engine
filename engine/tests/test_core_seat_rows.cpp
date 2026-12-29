// The rows of a step against the seats of their chats (core/serve/seat_rows.hpp), on a small model with every kind of
// kept state a serving card has: a three input window by seat, a running state by an index a row, paged K and V by a
// block table. Two ranks hold half of the heads each and sum. The chats join and leave in the order a card session
// recorded (16 seats, seat 0 empties first, two chats stay on seats 13 and 14 alone); every token of every chat must be
// the token of the same chat run alone. The same steps with rows taken for seats (what one batch did without the rules)
// must part, or the test proves nothing.
#include "banz/core/serve/seat_rows.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

namespace {

namespace cs = banz::core::serve;
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) ++fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
}

constexpr uint32_t kSeats = 16u, kBlockRows = 8u, kBlocks = 80u, kRanks = 2u;
constexpr uint64_t kP = 1000003ULL;

struct Rank {
    uint64_t                                         salt = 0u;
    std::array<std::array<uint64_t, 3>, kSeats>      window{};
    std::array<uint64_t, kSeats>                     running{};
    std::vector<uint64_t>                            kv = std::vector<uint64_t>(size_t(kSeats) * kBlocks * kBlockRows);
    void clear(uint32_t s) { window[s] = {}; running[s] = 0u; }
    // The window launch: rows row..row+n-1 of x with the state at seats seat..seat+n-1.
    void conv(std::vector<uint64_t>& x, const cs::SeatStretch& r) {
        for (uint32_t i = 0u; i < r.n; ++i) {
            auto&          w = window[r.seat + i];
            const uint64_t y = (x[r.row + i] * 7u + w[0] * 3u + w[1] * 5u + w[2] * 11u + salt) % kP;
            w                = {w[1], w[2], x[r.row + i]};
            x[r.row + i]     = y;
        }
    }
    uint64_t attend(const int32_t* line, uint32_t rows, uint64_t q) const {
        uint64_t sum = 0u;
        for (uint32_t p = 0u; p < rows; ++p) sum = (sum * 31u + q * kv[size_t(line[p / kBlockRows]) * kBlockRows + p % kBlockRows]) % kP;
        return sum;
    }
    std::vector<uint64_t> run(const std::vector<int32_t>& tok, const std::vector<uint32_t>& pos, const std::vector<uint32_t>& seats,
                              const std::vector<cs::SeatStretch>& stretches, const std::vector<int32_t>& table) {
        std::vector<uint64_t> x(tok.begin(), tok.end());
        for (const auto& r : stretches) conv(x, r);
        for (size_t b = 0u; b < x.size(); ++b) {  // the running state and the K and V write know the row's seat today
            running[seats[b]] = (running[seats[b]] * 13u + x[b]) % kP;
            kv[(size_t(seats[b]) * kBlocks) * kBlockRows + pos[b]] = running[seats[b]] + salt;
        }
        for (size_t b = 0u; b < x.size(); ++b) x[b] = attend(&table[b * kBlocks], pos[b] + 1u, x[b] + 1u);
        return x;
    }
};

struct Card {
    std::array<Rank, kRanks> ranks{Rank{17u, {}, {}}, Rank{91u, {}, {}}};
    bool                     by_seat = true;  // false: rows taken for seats 0..B-1
    void clear(uint32_t s) { for (auto& r : ranks) r.clear(s); }
    std::vector<int32_t> step(const std::vector<int32_t>& tok, const std::vector<uint32_t>& pos, const std::vector<uint32_t>& seats) {
        std::vector<uint32_t> as(seats);
        for (uint32_t b = 0u; !by_seat && b < as.size(); ++b) as[b] = b;
        const auto            stretches = cs::seat_stretches(as);
        const auto            table     = cs::seat_block_table(as, kBlocks);
        std::vector<uint64_t> sum(tok.size(), 0u);
        for (auto& r : ranks) {
            const auto part = r.run(tok, pos, seats, stretches, table);
            for (size_t b = 0u; b < sum.size(); ++b) sum[b] += part[b];
        }
        std::vector<int32_t> next;
        for (const uint64_t s : sum) next.push_back(int32_t(s % 9973u));
        return next;
    }
};

struct Chat { uint32_t seat, join, leave; };
// cq34, two cards, 12-25: a round of the writers is a step; the last chat is cut 60 steps after it was alone.
constexpr Chat kOrder[] = {{11, 0, 255},   {0, 255, 510},  {10, 264, 519}, {13, 266, 590}, {1, 267, 522},  {2, 267, 522},
                           {3, 267, 522},  {4, 267, 522},  {5, 267, 522},  {6, 267, 522},  {8, 268, 523},  {9, 268, 523},
                           {12, 269, 524}, {7, 270, 525},  {11, 270, 525}, {14, 270, 650}};

std::vector<int32_t> alone(const Chat& c, int32_t first) {
    Card                 card;
    std::vector<int32_t> out{first};
    for (uint32_t s = c.join; s < c.leave; ++s) out.push_back(card.step({out.back()}, {uint32_t(out.size()) - 1u}, {0u})[0]);
    return out;
}

// The recorded order; returns how many chats part from themselves alone, `gap_steps` the steps with a gap.
uint32_t replay(bool by_seat, uint32_t& gap_steps, uint32_t& first_bad) {
    Card card;
    card.by_seat = by_seat;
    std::map<size_t, std::vector<int32_t>> said;
    std::vector<std::vector<int32_t>>      ref;
    for (size_t c = 0u; c < std::size(kOrder); ++c) ref.push_back(alone(kOrder[c], int32_t(100 + c)));
    std::map<size_t, bool> bad;
    first_bad = UINT32_MAX;
    for (uint32_t s = 0u; s < 650u; ++s) {
        std::map<uint32_t, size_t> at;  // by seat, as the loop hands its rows over
        for (size_t c = 0u; c < std::size(kOrder); ++c) {
            if (kOrder[c].join == s) { card.clear(kOrder[c].seat); said[c] = {int32_t(100 + c)}; }
            if (kOrder[c].join <= s && s < kOrder[c].leave) at[kOrder[c].seat] = c;
        }
        std::vector<int32_t>  tok;
        std::vector<uint32_t> pos, seats;
        for (const auto& [seat, c] : at) { tok.push_back(said[c].back()); pos.push_back(uint32_t(said[c].size()) - 1u); seats.push_back(seat); }
        if (seats.empty()) continue;
        gap_steps += cs::seats_without_gap(seats) ? 0u : 1u;
        const auto next = card.step(tok, pos, seats);
        size_t     b    = 0u;
        for (const auto& [seat, c] : at) {
            said[c].push_back(next[b++]);
            if (said[c].back() == ref[c][said[c].size() - 1u]) continue;
            bad[c]    = true;
            first_bad = std::min(first_bad, s);
        }
    }
    return uint32_t(bad.size());
}

void rules() {
    using S = cs::SeatStretch;
    const std::vector<uint32_t> dense{0, 1, 2, 3}, gap{1, 2, 3, 7, 13, 14}, high{13, 14}, turned{2, 1};
    check(cs::seat_stretches(dense) == std::vector<S>{{0, 0, 4}}, "seats 0..B-1 are one stretch at seat 0");
    check(cs::seat_stretches(gap) == std::vector<S>{{0, 1, 3}, {3, 7, 1}, {4, 13, 2}}, "a gap opens a new stretch");
    check(cs::seat_stretches(turned) == std::vector<S>{{0, 2, 1}, {1, 1, 1}}, "seats out of order are stretches of one");
    check(cs::seats_without_gap(dense) && !cs::seats_without_gap(gap) && !cs::seats_without_gap(turned), "which steps have a gap");
    check(cs::seats_reach(high) == 15u && cs::seats_reach({}) == 0u, "how far the step reaches");
    check(cs::seat_block_table(high, 2u) == std::vector<int32_t>{26, 27, 28, 29}, "a row's line names its seat's blocks");
    const std::vector<uint32_t> twice{3, 3}, far{0, 16};
    check(cs::seats_fit_one_step(gap, 16u) && !cs::seats_fit_one_step(twice, 16u) && !cs::seats_fit_one_step(far, 16u) &&
              !cs::seats_fit_one_step({}, 16u), "a seat twice, a seat too high and no seat are refused");
}

void switch_reads() {
    unsetenv("BANZ_CORE_SEAT_ROWS");
    check(!cs::seat_rows_on_from_env(), "off when unset");
    setenv("BANZ_CORE_SEAT_ROWS", "0", 1);
    check(!cs::seat_rows_on_from_env(), "off at 0");
    setenv("BANZ_CORE_SEAT_ROWS", "1", 1);
    check(cs::seat_rows_on_from_env(), "on at 1");
}

}  // namespace

int main() {
    rules();
    switch_reads();
    uint32_t       gaps = 0u, first = 0u;
    const uint32_t bad = replay(true, gaps, first);
    std::printf("     by seat: %u of 16 chats part, %u steps with a gap\n", bad, gaps);
    check(bad == 0u && gaps > 300u, "recorded order, two ranks: every chat equals itself alone at every step");
    uint32_t       gaps2 = 0u;
    const uint32_t worse = replay(false, gaps2, first);
    std::printf("     rows as seats: %u of 16 chats part, first at step %u\n", worse, first);
    check(worse > 0u, "the same steps with rows taken for seats part");
    return fails == 0 ? 0 : 1;
}
