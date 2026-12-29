// Host test of the wide decode key search plan (engine/include/banz/core/idx_wide_plan.hpp): chat groups of a
// 6 to 144 row launch (1 to 24 chats of 6 rows), the reach of each group, the SRAM room of one gather tile and one dot block a bank, and every
// refusal that keeps today's per row TPC score. Layouts TP1, TP2, TP4, TP8, EP4, EP8 by their index heads a card.
#include "banz/core/idx_wide_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

using banz::core::IdxWideRow;

// `chats` chats of `per` rows each at positions base + 1000 x chat + row, then `pad` padding rows.
std::vector<IdxWideRow> batch(uint32_t chats, uint32_t per, uint32_t pad, int32_t base) {
    std::vector<IdxWideRow> rows;
    for (uint32_t c = 0; c < chats; ++c) {
        for (uint32_t r = 0; r < per; ++r) {
            rows.push_back({static_cast<int32_t>(c + 3u), base + static_cast<int32_t>(1000u * c + r)});
        }
    }
    for (uint32_t p = 0; p < pad; ++p) rows.push_back({-1, -1});
    return rows;
}

void test_groups_eight_chats() {
    const auto g = banz::core::idx_wide_groups(batch(8, 6, 0, 40000), 4u);
    check(g.size() == 8u, "8 chats x 6 rows give 8 groups");
    bool ok = g.size() == 8u;
    for (uint32_t c = 0; ok && c < 8u; ++c) {
        const uint32_t last = 40000u + 1000u * c + 5u;
        ok = g[c].slot == static_cast<int32_t>(c + 3u) && g[c].row0 == 6u * c && g[c].rows == 6u &&
             g[c].reach == (last + 1u) / 4u;
    }
    check(ok, "group slot, first row, row count and reach (last position + 1) / ratio");
}

void test_groups_padding_and_mixed() {
    std::vector<IdxWideRow> rows = batch(3, 4, 0, 100);
    rows.push_back({9, 5000});
    rows.push_back({9, 5001});
    rows.push_back({-1, -1});
    rows.push_back({3, 7});  // slot 3 again after a gap: its own group
    const auto g = banz::core::idx_wide_groups(rows, 4u);
    check(g.size() == 5u, "4 + 4 + 4 + 2 rows, a padding row, then 1 row: 5 groups");
    check(g.size() == 5u && g[3].rows == 2u && g[3].row0 == 12u && g[4].row0 == 15u && g[4].slot == 3,
          "padding row ends a run and is skipped; a slot met again later starts a new group");
    check(banz::core::idx_wide_groups(batch(0, 0, 48, 0), 4u).empty(), "only padding rows: no group");
    const auto one = banz::core::idx_wide_groups({{5, 2}}, 4u);
    check(one.size() == 1u && one[0].reach == 0u, "reach 0 below the first compressed row");
}

void test_sram_bytes() {
    banz::core::IdxWideShape s{};
    s.heads_local = 8u;
    s.key_dim     = 128u;
    s.tile_keys   = 1024u;
    s.max_m       = 256u;
    s.banks       = 2u;
    const auto g8 = banz::core::idx_wide_groups(batch(8, 6, 0, 40000), 4u);
    // two banks x (gather 1,024 x 128 x 2 B + dots (6 x 8) x 1,024 x 4 B)
    const uint64_t want = 2ull * (1024ull * 128ull * 2ull + 48ull * 1024ull * 4ull);
    check(banz::core::idx_wide_sram_bytes(g8, s) == want, "SRAM of 8 chats x 6 rows on 8 heads a card");
    const auto g1 = banz::core::idx_wide_groups(batch(1, 48, 0, 40000), 4u);
    const uint64_t want1 = 2ull * (1024ull * 128ull * 2ull + 256ull * 1024ull * 4ull);
    check(banz::core::idx_wide_sram_bytes(g1, s) == want1, "one chat of 48 rows: spans of 32 rows (M 256)");
    check(banz::core::idx_wide_sram_bytes({}, s) == 0u, "no group, no SRAM");
    s.banks = 1u;
    check(banz::core::idx_wide_sram_bytes(g1, s) == (1280ull << 10u), "one bank at M 256: 1.25 MiB");
}

banz::core::IdxWideInput base_input(const std::vector<IdxWideRow>& rows, uint32_t heads) {
    banz::core::IdxWideInput in{};
    in.on             = true;
    in.rows           = &rows;
    in.ratio          = 4u;
    in.slots          = 16384u;
    in.shape          = {heads, 128u, 1024u, 256u, 2u};
    in.sram_free      = 8ull << 20u;
    in.executor_ready = true;
    return in;
}

void test_decide_layouts() {
    // index heads a card: TP1 32, TP2 16, TP4 8, TP8 4, EP4 8, EP8 4 (32 index heads split over the cards)
    const uint32_t heads[6] = {32u, 16u, 8u, 4u, 8u, 4u};
    const char*    names[6] = {"TP1", "TP2", "TP4", "TP8", "EP4", "EP8"};
    for (int i = 0; i < 6; ++i) {
        for (uint32_t chats : {2u, 3u, 4u, 8u}) {
            const auto rows = batch(chats, 6, 48u - 6u * chats, 30000);
            const auto d    = banz::core::idx_wide_decide(base_input(rows, heads[i]));
            check(d.why == banz::core::IdxWideRefuse::kNone && d.groups.size() == chats,
                  std::string(names[i]) + " " + std::to_string(chats) + " chats in 48 rows taken");
        }
    }
}

void test_decide_refusals() {
    using banz::core::IdxWideRefuse;
    const auto rows = batch(8, 6, 0, 40000);
    auto in = base_input(rows, 8u);
    in.on = false;
    check(banz::core::idx_wide_decide(in).why == IdxWideRefuse::kOff, "switch off refuses first");
    const auto five = batch(1, 5, 0, 40000);
    check(banz::core::idx_wide_decide(base_input(five, 8u)).why == IdxWideRefuse::kRows, "5 rows refused");
    const auto over = batch(25, 6, 0, 4000);
    check(banz::core::idx_wide_decide(base_input(over, 8u)).why == IdxWideRefuse::kRows, "150 rows refused");
    const auto wide = batch(8, 8, 0, 40000);
    check(banz::core::idx_wide_decide(base_input(wide, 8u)).why == IdxWideRefuse::kNone, "64 rows taken");
    check(std::string(banz::core::idx_wide_refuse_name(IdxWideRefuse::kRows)) == "launch rows outside 6 to 144",
          "row refusal names the range");
    const auto pad = batch(0, 0, 24, 0);
    check(banz::core::idx_wide_decide(base_input(pad, 8u)).why == IdxWideRefuse::kNoRealRows, "no real row");
    in = base_input(rows, 8u);
    in.slots = 16383u;
    check(banz::core::idx_wide_decide(in).why == IdxWideRefuse::kSlots, "slots not a multiple of 128");
    in = base_input(rows, 8u);
    in.sram_free = 1024u;
    check(banz::core::idx_wide_decide(in).why == IdxWideRefuse::kSram, "SRAM room short");
    in = base_input(rows, 8u);
    in.executor_ready = false;
    check(banz::core::idx_wide_decide(in).why == IdxWideRefuse::kExecutor, "no executor yet: TPC score");
    in = base_input(rows, 8u);
    in.ratio = 0u;
    check(banz::core::idx_wide_decide(in).why == IdxWideRefuse::kShape, "ratio 0 refused");
    in = base_input(rows, 0u);
    check(banz::core::idx_wide_decide(in).why == IdxWideRefuse::kShape, "0 heads refused");
    check(std::string(banz::core::idx_wide_refuse_name(IdxWideRefuse::kExecutor)) == "no executor",
          "refusal names for the refusal log");
}

void test_twelve_and_eighteen() {
    const auto r12 = batch(2, 6, 0, 2000);
    const auto r18 = batch(3, 6, 0, 2000);
    check(banz::core::idx_wide_decide(base_input(r12, 8u)).why == banz::core::IdxWideRefuse::kNone, "12 rows taken");
    check(banz::core::idx_wide_decide(base_input(r18, 8u)).why == banz::core::IdxWideRefuse::kNone, "18 rows taken");
}

// 1, 2, 4, 8, 12, 16 and 24 chats of 6 rows at different lengths a chat (4K, 14K, 40K, 60K in turn), every layout:
// one group a chat, each reaching its own chat's length.
std::vector<IdxWideRow> mixed(uint32_t chats) {
    const int32_t           len[4] = {4000, 14000, 40000, 60000};
    std::vector<IdxWideRow> rows;
    for (uint32_t c = 0; c < chats; ++c) {
        for (int32_t r = 0; r < 6; ++r) rows.push_back({static_cast<int32_t>(c), len[c % 4u] + 7 * int32_t(c) + r});
    }
    return rows;
}

void test_one_to_twenty_four_chats() {
    const uint32_t heads[6] = {32u, 16u, 8u, 4u, 8u, 4u};
    for (uint32_t chats : {1u, 2u, 4u, 8u, 12u, 16u, 24u}) {
        const auto rows = mixed(chats);
        for (uint32_t h : heads) {
            const auto d  = banz::core::idx_wide_decide(base_input(rows, h));
            bool       ok = d.why == banz::core::IdxWideRefuse::kNone && d.groups.size() == chats;
            for (uint32_t c = 0; ok && c < chats; ++c) {
                const int32_t last = rows[6u * c + 5u].position;
                ok = d.groups[c].rows == 6u && d.groups[c].row0 == 6u * c &&
                     d.groups[c].reach == static_cast<uint32_t>(last + 1) / 4u;
            }
            check(ok, std::to_string(chats) + " chats (" + std::to_string(6u * chats) + " rows) at " +
                          std::to_string(h) + " heads a card: a group a chat, own reach");
        }
    }
}

// A bucket's host tables hold the step's rows when each real row's slot is the table's slot there. Padding rows carry
// the serve's padding slot (one past every chat slot, padding_row in the session) and a position below 0: they are
// not compared (ks4: 30 to 42 and 54 to 66 rows were refused with "no host block table" for this).
void test_tables_hold() {
    using banz::core::IdxWideRow;
    const std::vector<int32_t> table{3, 3, 3, 7, 7, 7, 5, -1};  // last row: padding, old content
    std::vector<IdxWideRow>    rows{{3, 100}, {3, 101}, {3, 102}, {7, 50}, {7, 51}, {7, 52}, {24, -1}, {24, -1}};
    check(banz::core::idx_wide_tables_hold(table, rows), "padding rows with the padding slot 24 are not compared");
    rows[3].slot = 5;
    check(!banz::core::idx_wide_tables_hold(table, rows), "a real row on another slot than its table row: refused");
    rows[3].slot = 7;
    rows.pop_back();
    check(!banz::core::idx_wide_tables_hold(table, rows), "row count unlike the table's: refused");
    rows.push_back({-1, 30});
    check(!banz::core::idx_wide_tables_hold(table, rows), "a real position on no slot: refused");
}

void test_switch() {
    unsetenv("BANZ_DECODE_IDX_MME_WIDE");
    check(!banz::core::idx_wide_switch_value(), "off when unset");
    setenv("BANZ_DECODE_IDX_MME_WIDE", "true", 1);
    check(!banz::core::idx_wide_switch_value(), "only exactly 1 turns it on");
    setenv("BANZ_DECODE_IDX_MME_WIDE", "1", 1);
    check(banz::core::idx_wide_switch_value(), "on at 1");
    unsetenv("BANZ_DECODE_IDX_MME_WIDE");
}

}  // namespace

int main() {
    test_groups_eight_chats();
    test_groups_padding_and_mixed();
    test_sram_bytes();
    test_decide_layouts();
    test_decide_refusals();
    test_twelve_and_eighteen();
    test_one_to_twenty_four_chats();
    test_tables_hold();
    test_switch();
    std::printf("core_idx_wide_plan: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
