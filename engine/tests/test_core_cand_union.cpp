// Host test of the common candidate list union (engine/include/banz/core/cand_union.hpp): list length, one ascending
// list a group of rows, its size against the row cap, and the per row compact back to each row's own score layout,
// checked against a direct per row score (the TPC kernel's layout: own slots, -inf to the end of the 128 slot tile).
#include <cstdint>
#include <cstdio>
#include <vector>

#include "banz/core/cand_union.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    ok ? ++g_pass : ++g_fail;
    if (!ok) std::printf("FAIL: %s\n", what);
}

using banz::core::IdxWideRow;

void test_list_len() {
    const std::vector<int32_t> a = {3, 5, 9, -1, -1, -1, -1, -1};
    const std::vector<int32_t> b = {0, 1, 2, 3};
    check(banz::core::cand_list_len(a.data(), 8u) == 3u, "length up to the first -1");
    check(banz::core::cand_list_len(b.data(), 4u) == 4u, "a full list is mc long");
}

void test_union_and_stats() {
    const uint32_t             mc   = 4u;
    const std::vector<int32_t> cand = {1, 3, 5, -1, /**/ 2, 3, 6, -1, /**/ 0, 1, 2, 3, /**/ -1, -1, -1, -1,
                                       /**/ 0, 1, 2, 3};
    const std::vector<IdxWideRow> rows = {{7, 100}, {7, 101}, {9, 50}, {-1, -1}, {9, 51}};
    const std::vector<int32_t>    u    = banz::core::cand_union(cand.data(), mc, {0u, 1u});
    check(u == std::vector<int32_t>({1, 2, 3, 5, 6}), "union ascending, no repeats");
    const std::vector<banz::core::CandUnionStat> st = banz::core::cand_union_stats(cand.data(), mc, rows);
    check(st.size() == 3u, "one stat a run of a chat (padding ends a run, the slot met again opens its own)");
    check(st.size() == 3u && st[0].slot == 7 && st[0].rows == 2u && st[0].union_blocks == 5u && st[0].max_own == 3u,
          "chat 7: 2 rows, union 5 blocks, longest own list 3");
    check(st.size() == 3u && st[1].union_blocks == 4u && st[2].union_blocks == 4u, "chat 9 runs: identity lists");
    check(banz::core::cand_union_over_cap(st[0], mc) == 1.25, "union over the row cap");
}

// The TPC kernel's own layout of row r: slot s holds the score of key cand[s / 8] * 8 + s % 8, -inf (0xFF80) from
// the own slots to the end of their 128 slot tile, untouched (here 0x1111) past it.
std::vector<uint16_t> own_layout(const std::vector<int32_t>& own, uint32_t s_out, uint16_t (*score)(int32_t)) {
    std::vector<uint16_t> out(s_out, 0x1111u);
    const uint32_t        n   = banz::core::cand_list_len(own.data(), uint32_t(own.size())) * 8u;
    const uint32_t        end = (n + 127u) / 128u * 128u;
    for (uint32_t s = 0u; s < end && s < s_out; ++s) {
        out[s] = s < n ? score(own[s / 8u] * 8 + int32_t(s % 8u)) : 0xFF80u;
    }
    return out;
}

uint16_t key_score(int32_t key) { return uint16_t(0x3000u + uint32_t(key) * 7u % 4093u); }

void test_compact() {
    const uint32_t       mc = 40u, s_out = 8u * mc + 128u;
    std::vector<int32_t> own_a(mc, -1), own_b(mc, -1);
    for (uint32_t i = 0u; i < 20u; ++i) own_a[i] = int32_t(3u * i);
    for (uint32_t i = 0u; i < 33u; ++i) own_b[i] = int32_t(2u * i + 1u);
    std::vector<int32_t> cand = own_a;
    cand.insert(cand.end(), own_b.begin(), own_b.end());
    const std::vector<int32_t> u  = banz::core::cand_union(cand.data(), mc, {0u, 1u});
    const uint32_t             su = uint32_t(u.size()) * 8u;
    std::vector<uint16_t>      us(size_t(su) * 2u);  // union scores [Su, 2], the same score a key for both rows
    for (uint32_t r = 0u; r < 2u; ++r) {
        for (uint32_t s = 0u; s < su; ++s) us[r * su + s] = key_score(u[s / 8u] * 8 + int32_t(s % 8u));
    }
    for (uint32_t r = 0u; r < 2u; ++r) {
        const std::vector<int32_t>& own = r == 0u ? own_a : own_b;
        std::vector<uint16_t>       out(s_out, 0x1111u);
        check(banz::core::cand_compact_row(us.data() + r * su, u.data(), uint32_t(u.size()), own.data(), mc,
                                           out.data(), s_out),
              "compact fits");
        check(out == own_layout(own, s_out, key_score), "compact equals the row's own score layout byte for byte");
    }
    std::vector<int32_t> stray = own_a;
    stray[0]                   = 999;  // a block missing from the union: refused, nothing half written is used
    std::vector<uint16_t> out(s_out);
    check(!banz::core::cand_compact_row(us.data(), u.data(), uint32_t(u.size()), stray.data(), mc, out.data(), s_out),
          "an own block outside the union is refused");
    check(!banz::core::cand_compact_row(us.data(), u.data(), uint32_t(u.size()), own_a.data(), mc, out.data(), 64u),
          "an output shorter than the own tile is refused");
}

}  // namespace

int main() {
    test_list_len();
    test_union_and_stats();
    test_compact();
    std::printf("core_cand_union: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
