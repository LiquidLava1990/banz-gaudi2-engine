// Host test of the row mix of a sum (banz/core/sum_row_mix.hpp), lane q4mix 12-24.
// A replicated per row stream update that follows a tensor split sum (on 4 cards: the 4 stream hyper connection post
// and the next pre mix of a prompt piece, about 42 ms of a 2,048 row piece, the same on every card) can run on the rows
// of the card's own shard inside the sum's reduce step, between the reduce-scatter half and the all-gather half, so the
// gather carries mixed rows and every card mixes 1/W of them with no exchange added. The plan must use the very shard
// cut the sum uses (banz::compute_deterministic_ar_shards), so this test checks against that function.
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>

#include "banz/core/sum_row_mix.hpp"
#include "banz/direct_roce_nic.hpp"

namespace {
int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    if (g_failed <= 20) std::printf("FAIL %s\n", what.c_str());
}

namespace rm = banz::core;

// The sum's own cut of one chunk of rows x row_elems elements over world cards.
rm::RowMixPlan plan_of(uint32_t world, uint32_t rows, uint32_t row_elems, uint32_t min_rows = 1u) {
    std::array<banz::DeterministicArShard, ge::kMaxWorldSize> shards{};
    (void)banz::compute_deterministic_ar_shards(world, size_t(rows) * row_elems, shards, banz::kG2DetShardAlignElems);
    std::array<rm::ShardCut, rm::kRowMixMaxWorld> cuts{};
    for (uint32_t r = 0u; r < world && r < rm::kRowMixMaxWorld; ++r) {
        cuts[r] = {shards[r].elem_offset, shards[r].elem_count};
    }
    return rm::plan_row_mix(world, rows, row_elems, cuts.data(), world, min_rows);
}

void part1_switch() {
    check(!rm::parse_sum_row_mix(nullptr), "unset is off");
    check(!rm::parse_sum_row_mix(""), "empty is off");
    check(!rm::parse_sum_row_mix("0"), "0 is off");
    check(!rm::parse_sum_row_mix("off"), "off is off");
    check(!rm::parse_sum_row_mix("yes"), "anything else is off");
    check(rm::parse_sum_row_mix("1"), "1 is on");
    check(rm::parse_sum_row_mix("on"), "on is on");
}

void part2_shard_rows() {
    const rm::RowSpan a = rm::shard_rows(2u * 2048u, 3u * 2048u, 2048u);
    check(a.whole && a.first == 2u && a.rows == 3u, "whole rows: first 2, 3 rows");
    check(!rm::shard_rows(2048u + 128u, 2048u, 2048u).whole, "offset inside a row is not whole");
    check(!rm::shard_rows(0u, 2048u + 128u, 2048u).whole, "count inside a row is not whole");
    check(!rm::shard_rows(0u, 2048u, 0u).whole, "row width 0 is refused");
    const rm::RowSpan e = rm::shard_rows(4096u, 0u, 2048u);
    check(e.whole && e.rows == 0u, "an empty shard is whole (0 rows)");
}

void part3_plans_on_the_sum_cut() {
    for (uint32_t world : {2u, 4u, 8u}) {
        for (uint32_t rows : {64u, 512u, 2048u, 4096u}) {
            const rm::RowMixPlan p = plan_of(world, rows, 2048u);
            check(p.ok, "W" + std::to_string(world) + " rows " + std::to_string(rows) + " plans: " + p.reason);
            uint32_t next = 0u;
            for (uint32_t r = 0u; r < world; ++r) {
                check(p.spans[r].first == next && p.spans[r].rows == rows / world,
                      "W" + std::to_string(world) + " rows " + std::to_string(rows) + " card " + std::to_string(r) +
                          " holds its quarter in order");
                next += p.spans[r].rows;
            }
            check(next == rows, "spans cover every row once");
        }
    }
    const rm::RowMixPlan odd = plan_of(4u, 1558u, 2048u);
    check(!odd.ok && std::string(odd.reason).find("whole rows") != std::string::npos,
          "1,558 rows on 4 cards: the sum cuts inside a row, refused with the reason");
    const rm::RowMixPlan one = plan_of(1u, 2048u, 2048u);
    check(!one.ok && std::string(one.reason).find("one card") != std::string::npos, "one card: nothing to split");
    const rm::RowMixPlan few = plan_of(4u, 64u, 2048u, 32u);
    check(!few.ok && std::string(few.reason).find("rows a card") != std::string::npos,
          "16 rows a card under the floor of 32: refused");
    check(!rm::plan_row_mix(9u, 2048u, 2048u, nullptr, 0u, 1u).ok, "more than 8 cards refused");
    std::array<rm::ShardCut, 4> gap{{{0u, 2048u * 2u}, {2048u * 3u, 2048u}, {2048u * 4u, 2048u}, {2048u * 5u, 2048u}}};
    check(!rm::plan_row_mix(4u, 6u, 2048u, gap.data(), 4u, 1u).ok, "a cut with a gap is refused");
    check(!rm::plan_row_mix(4u, 2048u, 2048u, gap.data(), 3u, 1u).ok, "fewer cuts than cards refused");
}

void part4_cover_check() {
    const uint32_t quarter[4] = {512u, 512u, 512u, 512u};
    check(rm::row_mix_covered(quarter, 4u, 2048u), "shards: every row mixed once");
    const uint32_t full[4] = {2048u, 2048u, 2048u, 2048u};
    check(rm::row_mix_covered(full, 4u, 2048u), "full mesh sum: every card mixed every row");
    const uint32_t missing[4] = {512u, 512u, 0u, 512u};
    check(!rm::row_mix_covered(missing, 4u, 2048u), "a card that never mixed (hook not called) fails closed");
    const uint32_t mixed_forms[4] = {2048u, 512u, 512u, 512u};
    check(!rm::row_mix_covered(mixed_forms, 4u, 2048u), "mixed forms in one sum fail closed");
    check(!rm::row_mix_covered(quarter, 0u, 2048u), "no cards fails closed");
    check(!rm::row_mix_covered(quarter, 9u, 2048u), "more than 8 cards fails closed");
}

void part5_share() {
    check(rm::rows_a_card(2048u, 4u) == 512u && rm::rows_a_card(2048u, 1u) == 2048u && rm::rows_a_card(2048u, 0u) == 0u,
          "rows a card");
}
}  // namespace

int main() {
    part1_switch();
    part2_shard_rows();
    part3_plans_on_the_sum_cut();
    part4_cover_check();
    part5_share();
    std::printf("core_sum_row_mix %d/%d\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
