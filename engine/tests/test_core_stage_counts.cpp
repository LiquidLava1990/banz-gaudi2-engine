// SPDX-License-Identifier: Apache-2.0
// test_core_stage_counts: the core stage counts (banz/core/stage_counts.hpp) a router launch writes on the card, one
// u32 per list section. Counts equal a stage by stage reference for every active value, the rows and the config
// block hold what the kernel reads, bad layouts are refused, a list that reads before its launch wrote sees full (it
// runs every stage, never skips), the firmware fault rule never runs fewer stages, and the card check finds a wrong
// word. Sections here are a generic two ring layer: a ring of 36 one-item stages split at 26, a ring of 18 two-item
// stages split at 2, and one more queue of each ring.

#include "banz/core/stage_counts.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using banz::core::CountLayout;
using banz::core::CountRow;
using banz::core::StageSection;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

CountLayout two_rings(uint32_t slots) {
    CountLayout l;
    l.slots    = slots;
    l.row_base = 64u;
    l.sections = {{0u, 1u, 26u}, {26u, 1u, 10u}, {0u, 2u, 2u}, {2u, 2u, 16u}, {0u, 1u, 36u}, {0u, 2u, 18u}};
    return l;
}

// Stage by stage: stage q of the ring runs when its first item q * batch is routed.
uint32_t reference(uint32_t active, const StageSection& s) {
    uint32_t n = 0u;
    for (uint32_t q = s.first_stage; q < s.first_stage + s.jobs; ++q) n += (q * s.batch < active) ? 1u : 0u;
    return n;
}

void test_counts() {
    const CountLayout l = two_rings(40u);
    for (uint32_t active = 0u; active <= 40u; ++active) {
        for (size_t s = 0u; s < l.sections.size(); ++s) {
            const uint32_t got = banz::core::stage_count(active, l.sections[s]);
            check(got == reference(active, l.sections[s]),
                  "active " + std::to_string(active) + " section " + std::to_string(s) + ": " + std::to_string(got));
        }
    }
    const CountRow zero = banz::core::count_row(l, 0u), one = banz::core::count_row(l, 1u);
    const CountRow full = banz::core::count_row(l, 36u), past = banz::core::count_row(l, 99u);
    const CountRow last = banz::core::count_row(l, 5u);
    const std::vector<uint32_t> want_one = {1u, 0u, 1u, 0u, 1u, 1u};
    for (size_t s = 0u; s < l.sections.size(); ++s) {
        check(zero[s] == 0u, "active 0 runs nothing in section " + std::to_string(s));
        check(one[s] == want_one[s], "active 1 in section " + std::to_string(s));
        check(full[s] == l.sections[s].jobs && past[s] == l.sections[s].jobs, "full in section " + std::to_string(s));
    }
    check(last[3] == 1u && last[2] == 2u, "the last two-item section is partly filled at active 5");
    check(banz::core::count_row(l, 27u)[1] == 1u, "the second one-item section starts at active 27");
}

void test_rows() {
    const CountLayout l = two_rings(3u);
    const CountRow full = banz::core::full_row(l), logr = banz::core::log_row(l, 5u);
    const CountRow cnt  = banz::core::count_row(l, 5u);
    bool tail_zero = true;
    for (uint32_t k = uint32_t(l.sections.size()); k < 63u; ++k) {
        tail_zero = tail_zero && full[k] == 0u && logr[k] == 0u && cnt[k] == 0u;
    }
    check(tail_zero && full[63] == 0u && cnt[63] == 0u, "lanes past the sections hold 0");
    check(full[0] == 26u && full[5] == 18u, "the full row holds the jobs");
    check(logr[63] == 5u && logr[0] == cnt[0] && logr[3] == cnt[3], "the log row holds the counts and active");
    check(banz::core::count_row_word(l, 0u) == 64u && banz::core::log_row_word(l, 0u) == 128u &&
              banz::core::count_row_word(l, 2u) == 320u && banz::core::region_words(l) == 448u,
          "slot rows: count row then log row, 128 words a slot");
}

void test_block() {
    const CountLayout l = two_rings(40u);
    std::vector<uint32_t> w(256u, 0xEEEEEEEEu);
    std::string err;
    check(banz::core::write_count_block(l, 7u, w.data(), w.size(), 197u, &err), "block written: " + err);
    check(w[197] == banz::core::kCountMagic && w[198] == (7u | (40u << 8) | (6u << 16)) && w[199] == 64u,
          "block head: magic, slot word, row base");
    check(w[200] == 0u && w[201] == 26u && w[206] == 0u && w[207] == 0u && w[208] == 1u && w[211] == 1u,
          "first stages and batch shifts");
    check(w[212] == 26u && w[217] == 18u && w[218] == 0xEEEEEEEEu && w[196] == 0xEEEEEEEEu,
          "jobs; no word outside the block touched");
    check(banz::core::block_words(l) == 21u, "21 words for 6 sections");
}

void test_refusals() {
    std::vector<uint32_t> w(256u, 0u);
    std::string err;
    auto refused = [&](CountLayout l, uint32_t own, size_t base, const char* what) {
        err.clear();
        check(!banz::core::write_count_block(l, own, w.data(), w.size(), base, &err) && !err.empty(),
              std::string("refused: ") + what);
    };
    CountLayout l = two_rings(1u);
    refused(l, 0u, 197u, "one slot: nobody resets it");
    l = two_rings(4u);
    refused(l, 4u, 197u, "own slot past the slots");
    refused(l, 0u, 240u, "block past the words");
    l.sections[2].batch = 3u;
    refused(l, 0u, 197u, "batch not a power of two");
    l = two_rings(4u);
    l.sections[1].jobs = 0u;
    refused(l, 0u, 197u, "a section without jobs");
    l = two_rings(4u);
    l.row_base = 65u;
    refused(l, 0u, 197u, "rows off a 64 word line");
    l = two_rings(4u);
    l.sections.assign(64u, StageSection{0u, 1u, 1u});
    refused(l, 0u, 0u, "64 sections: lane 63 is the log row's active");
    l.sections.clear();
    refused(l, 0u, 197u, "no sections");
}

// Steps of 4 launches with changing actives: between any two launches every count row holds full or the counts of
// the launch that just ran, so a list reading before its own launch wrote runs every stage.
void test_late_read() {
    const CountLayout l = two_rings(4u);
    std::vector<uint32_t> region(banz::core::region_words(l), 0u);
    banz::core::fill_full(l, region.data());
    const uint32_t actives[3][4] = {{3u, 0u, 36u, 1u}, {1u, 5u, 0u, 27u}, {36u, 2u, 2u, 0u}};
    const CountRow full = banz::core::full_row(l);
    bool held = true, late_full = true;
    for (const auto& step : actives) {
        for (uint32_t slot = 0u; slot < 4u; ++slot) {
            for (size_t s = 0u; s < l.sections.size(); ++s) {  // this layer's list reads before its launch wrote
                const uint32_t word = region[banz::core::count_row_word(l, slot) + s];
                late_full = late_full && banz::core::list_run_count(word, l.sections[s].jobs, true) == full[s];
            }
            banz::core::apply_launch(l, slot, step[slot], region.data());
            const CountRow want = banz::core::count_row(l, step[slot]);
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t* row = region.data() + banz::core::count_row_word(l, m);
                for (size_t s = 0u; s < l.sections.size(); ++s) held = held && row[s] == (m == slot ? want : full)[s];
            }
        }
    }
    check(held, "every count row holds full or the counts of the launch that just ran");
    check(late_full, "a list that reads before its launch wrote runs every stage");
    check(banz::core::list_run_count(3u, 10u, false) == 10u, "route wait timed out: every stage runs");
    check(banz::core::list_run_count(11u, 10u, true) == 10u, "a word past the jobs: every stage runs");
    check(banz::core::list_run_count(4u, 10u, true) == 4u, "a good word is taken");
}

void test_card_check() {
    const CountLayout l = two_rings(4u);
    std::vector<uint32_t> region(banz::core::region_words(l), 0u);
    banz::core::fill_full(l, region.data());
    const uint32_t acts[4] = {7u, 0u, 36u, 3u};
    for (uint32_t slot = 0u; slot < 4u; ++slot) banz::core::apply_launch(l, slot, acts[slot], region.data());
    std::string why;
    check(banz::core::check_rows(l, region.data(), 3u, 3u, &why), "a good region passes: " + why);
    check(!banz::core::check_rows(l, region.data(), 3u, 4u, &why), "the host's active 4 against a launch that saw 3");
    std::vector<uint32_t> bad = region;
    bad[banz::core::count_row_word(l, 3u) + 1u] += 1u;
    check(!banz::core::check_rows(l, bad.data(), 3u, 3u, &why), "a wrong count word of the last launch");
    bad = region;
    bad[banz::core::count_row_word(l, 1u) + 4u] = 0u;
    check(!banz::core::check_rows(l, bad.data(), 3u, 3u, &why), "another slot's count row not full");
    bad = region;
    bad[banz::core::log_row_word(l, 2u) + 0u] = 25u;
    check(!banz::core::check_rows(l, bad.data(), 3u, 3u, &why), "another slot's log row off its own active");
    const int32_t hits[6] = {3, 1, 2, 0, 0, 4};
    check(banz::core::active_from_hits(hits, 6u, 1u) == 3u, "active = the leading run of slots with hits");
    const int32_t none[3] = {0, 0, 0};
    check(banz::core::active_from_hits(none, 3u, 1u) == 0u, "no hits: active 0");
    const int32_t strided[6] = {2, 9, 9, 1, 9, 9};
    check(banz::core::active_from_hits(strided, 2u, 3u) == 2u, "hit rows a stride apart");
}

}  // namespace

int main() {
    test_counts();
    test_rows();
    test_block();
    test_refusals();
    test_late_read();
    test_card_check();
    std::printf("test_core_stage_counts: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
