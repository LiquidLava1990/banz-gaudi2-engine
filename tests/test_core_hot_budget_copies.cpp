// CPU unit test for the hot set's room in the card memory order (engine/include/banz/core/experts/hot_budget.hpp): the
// chat memory owed, then the fixed scratch, then the FP8 hot set. Second expert copies (BANZ_CORE_HOLDER_LIST) come with
// the weights, so they are no longer in the free memory this order divides and nothing here counts them again.

#include "banz/core/experts/hot_budget.hpp"
#include "banz/core/experts/hot_set.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

namespace hb = banz::core::experts::hot_budget;

constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kGiB = 1024ull * kMiB;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

// hd1_r15 card 0 (runner_hd_r8.log:90): floor 6.88 GiB, 7.45 held, 10.44 GiB free.
hb::Card hd1_card() {
    hb::Card c;
    c.floor_tokens = 1638400u;
    c.chat_floor   = 7045u * kMiB;
    c.chat_held    = 7629u * kMiB;
    c.free         = 10690u * kMiB;
    return c;
}

void test_order() {
    const hb::Card c = hd1_card();
    check(hb::guard(c) == 4096u * kMiB, "the guard is owed + scratch");
    check(hb::plan_line(c) == "[INFO] hot_chat_first: the chat floor of 1638400 tokens needs 6.88 GiB on this card "
                              "(7.45 GiB held, 0.00 GiB owed), then the fixed scratch 4.00 GiB; hot set room 6.44 GiB "
                              "of 10.44 GiB free",
          "the start line is byte equal to release 16's: " + hb::plan_line(c));
}

// The copies' 1.56 GiB are gone from the free memory before the order divides it: the hot set's room shrinks by them.
void test_copies_already_out() {
    hb::Card c = hd1_card();
    const uint64_t before = hb::hot_room(c);
    c.free -= 1600u * kMiB;
    check(hb::fits(c) && before - hb::hot_room(c) == 1600u * kMiB && hb::guard(c) == 4096u * kMiB, "counted once");
    c.free = 3u * kGiB;
    check(!hb::fits(c) && hb::refusal(c, 2u).find("then the fixed scratch 4.00 GiB, but 3.00 GiB free") != std::string::npos,
          "a list too long for the card refuses the start by its numbers: " + hb::refusal(c, 2u));
    check(banz::core::experts::hot_fp8_reserve_bytes(false, true, hb::guard(c)) == hb::guard(c), "the hot set keeps the guard");
}

// BANZ_CORE_HOT_SCRATCH_MIB: the fixed scratch by number, 1,024 to 4,096 MiB; unset is today's 4 GiB.
void test_scratch_by_number() {
    uint64_t    bytes = 7u;
    std::string why;
    check(hb::scratch_from(nullptr, bytes, why) && bytes == 4096u * kMiB, "unset: 4 GiB");
    check(hb::scratch_from("", bytes, why) && bytes == 4096u * kMiB, "empty: 4 GiB");
    check(hb::scratch_from("3392", bytes, why) && bytes == 3392u * kMiB, "3392 MiB");
    for (const char* bad : {"1023", "4097", "3392x", "-1", "x", "99999999999999999999"}) {
        check(!hb::scratch_from(bad, bytes, why) && why.find(hb::kEnvScratch) != std::string::npos, std::string("refused: ") + bad);
    }
    hb::Card c = hd1_card();
    c.scratch  = 3392u * kMiB;
    check(hb::guard(c) == 3392u * kMiB, "the smaller scratch in the guard");
    check(hb::plan_line(c).find("then the fixed scratch 3.31 GiB; hot set room") != std::string::npos, hb::plan_line(c));
}

// A list that takes the hot set's one slot in every layer refuses the start: first by the plan's numbers, all or nothing.
void test_slots_beside_copies() {
    hb::Card       c     = hd1_card();
    const uint64_t slots = 40u * banz::core::experts::hot_fp8_slot_bytes(5120u, 2304u);
    check(slots == 1350u * kMiB, "a slot in each of 40 layers: 1,350 MiB as live's log says, " + std::to_string(slots / kMiB));
    c.free = hb::guard(c) + slots;
    check(hb::slots_fit(c, slots), "just enough fits");
    c.free -= 1u;
    check(hb::fits(c) && !hb::slots_fit(c, slots), "one byte less does not, though floor and scratch still fit");
    c.free                = hb::guard(c) + 1200u * kMiB;
    const std::string why = hb::slots_refusal(c, 3u, slots);
    check(why == "BANZ_CORE_HOLDER_LIST: rank 3: the second expert copies leave the hot expert set 1.17 GiB of 5.17 GiB free, one slot in "
                 "every layer needs 1.32 GiB; use a shorter list or a smaller BANZ_CORE_HOT_SCRATCH_MIB", why);
}

// Then by what the set really got at the warm-up. The card here is not open, so it gives no block: the case of a card whose
// memory other parts of the start took after the plan. Before, rank 0 said a warning and the start went on.
void test_slots_after_the_warm_up() {
    namespace ex = banz::core::experts;
    ::setenv("BANZ_DSV41_HOT_EXPERT_FP8_MIB", "auto", 1);
    ge::DirectScalCard      dev;
    ex::HotExpertFp8Cache   set;
    ex::CompactMoePlanIndex pi;
    pi.use_fp8 = true;
    pi.n_local = 96u;
    for (int32_t l = 0; l < 40; ++l) pi.layers[l];
    set.set_chat_guard(3712u * kMiB, 1638400u);
    check(set.slot_missing().empty(), "not tried yet: nothing is missing");
    std::string err;
    check(!set.ensure_initialized(dev, pi, 5120u, 2304u, 2u, &err) && !set.active(), "no block: no set");
    check(set.slot_missing() == "insufficient HBM headroom for the chat owed plus the fixed scratch", "the reason stays: " + set.slot_missing());
    set.clear(dev);
    check(set.slot_missing().empty(), "a cleared set has not tried");
}

}  // namespace

int main() {
    test_order();
    test_copies_already_out();
    test_scratch_by_number();
    test_slots_beside_copies();
    test_slots_after_the_warm_up();
    std::printf("test_core_hot_budget_copies: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
