// Host test of the core key split rule (banz/core/attention/key_split.hpp), lane q4two 12-25. Card session cq4tp (12-25,
// two cards): a step of 2 chats takes 29.7 ms where one card takes a third, because the paged attention cuts no chat's keys:
// 2 rows are 4 boxes on 24 cores and 20 cores wait. pick_key_splits cuts each box's keys so the cores are full.
#include <cstdint>
#include <cstdio>
#include <string>

#include "banz/core/attention/key_split.hpp"

namespace {
int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    if (g_failed <= 20) std::printf("FAIL %s\n", what.c_str());
}

using banz::core::attention::KeySplitCard;
using banz::core::attention::key_split_time;
using banz::core::attention::parse_key_split_switch;
using banz::core::attention::pick_key_splits;

void named_rows() {
    struct Want { uint32_t boxes, splits; };
    // boxes = rows x head groups; two head groups a card on two cards, one on four
    for (const Want w : {Want{2u, 12u}, Want{4u, 6u}, Want{6u, 4u}, Want{8u, 3u}, Want{16u, 3u}, Want{24u, 1u}, Want{32u, 3u}, Want{48u, 1u}}) {
        const uint32_t s = pick_key_splits(w.boxes, 4251u, KeySplitCard{});
        check(s == w.splits, std::to_string(w.boxes) + " boxes: " + std::to_string(s) + " splits, want " + std::to_string(w.splits));
    }
}

void never_slower_and_near_best() {
    const KeySplitCard card{};
    for (uint32_t boxes = 1u; boxes <= 256u; ++boxes) {
        const uint32_t s = pick_key_splits(boxes, 100000u, card);
        double best = 1e30;
        for (uint32_t t = 1u; t <= card.max_splits; ++t) best = std::min(best, key_split_time(boxes, t, card.cores));
        const std::string at = std::to_string(boxes) + " boxes";
        check(s >= 1u && s <= card.max_splits, at + ": in range");
        check(key_split_time(boxes, s, card.cores) <= key_split_time(boxes, 1u, card.cores), at + ": not slower than uncut");
        check(key_split_time(boxes, s, card.cores) <= best * 1.05 + 1e-12, at + ": within 5 percent of the best cut");
        for (uint32_t t = 1u; t < s; ++t)
            check(key_split_time(boxes, t, card.cores) > best * 1.05, at + ": a smaller cut would do");
    }
}

void short_chats_and_edges() {
    check(pick_key_splits(4u, 511u, KeySplitCard{}) == 1u, "under 256 keys a split there is no cut");
    check(pick_key_splits(4u, 1024u, KeySplitCard{}) == 4u, "1,024 keys take at most 4 splits");
    check(pick_key_splits(4u, 0u, KeySplitCard{}) == 1u, "no keys");
    check(pick_key_splits(0u, 4096u, KeySplitCard{}) == 1u, "no boxes");
    check(pick_key_splits(4u, 4096u, KeySplitCard{0u, 24u, 256u}) == 1u, "no cores");
    check(pick_key_splits(2u, 4096u, KeySplitCard{24u, 1u, 256u}) == 1u, "room for one split only");
}

void the_switch() {
    check(!parse_key_split_switch(nullptr) && !parse_key_split_switch("") && !parse_key_split_switch("0"), "off by default");
    check(!parse_key_split_switch("off") && !parse_key_split_switch("yes"), "anything but 1 and on is off");
    check(parse_key_split_switch("1") && parse_key_split_switch("on"), "1 and on are on");
}
}  // namespace

int main() {
    named_rows();
    never_slower_and_near_best();
    short_chats_and_edges();
    the_switch();
    std::printf("%s: %d checks, %d failed\n", g_failed == 0 ? "PASS" : "RED", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
