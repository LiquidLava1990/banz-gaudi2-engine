// Boot loading of the kernels that used to load at first use (banz/core/boot_kernels.hpp), on the card class's own
// kernel epoch: plans built at boot stay valid over the first long prompt and the first multi-chat draft.
#include "banz/hw_direct_scal.hpp"
#include "banz/core/boot_kernels.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

namespace bk = banz::core::boot_kernels;

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAILED: %s\n", what);
}

struct Driver {};

// Loads once, as the real caches do; a load raises the card's epoch.
struct OnceLoader {
    int  loads = 0;
    bool tried = false;
    bool works = true;

    void load_once(ge::DirectScalCard& card) {
        if (tried) return;
        tried = true;
        ++loads;
        if (works) card.invalidate_tpc_icache();
    }
    void ensure_mid_kernel(ge::DirectScalCard& card, const std::string&, uint32_t) { load_once(card); }
    bool ensure_resources(ge::DirectScalCard& card, Driver&, const std::string&, std::string* err) {
        load_once(card);
        if (!works && err != nullptr) *err = "no file";
        return works;
    }
};

// The rule of CompactMoeCache::plan_for: a plan of another epoch is built again.
struct Plans {
    std::map<uint32_t, uint64_t> epoch_of;
    int                          builds = 0;

    void use(const ge::DirectScalCard& card, uint32_t rows) {
        const auto it = epoch_of.find(rows);
        if (it != epoch_of.end() && it->second == card.kernel_epoch()) return;
        epoch_of[rows] = card.kernel_epoch();
        ++builds;
    }
    void use_all(const ge::DirectScalCard& card) {
        for (const uint32_t rows : {5u, 6u, 8u, 24u, 32u, 48u, 64u, 96u}) use(card, rows);
    }
};

struct Serving {
    ge::DirectScalCard card;
    Driver             driver;
    OnceLoader         main_moe, draft_moe, indexer;
    Plans              plans;

    // Boot, then a long prompt, then the first draft of several chats, every bucket in use after each.
    int builds_after(bool at_boot) {
        std::string err;
        if (at_boot) check(bk::load(card, driver, "", 0u, &main_moe, &draft_moe, &indexer, err), "all load at boot");
        plans.use(card, 6u);
        main_moe.ensure_mid_kernel(card, "", 0u);
        plans.use_all(card);
        (void)indexer.ensure_resources(card, driver, "", &err);
        plans.use_all(card);
        draft_moe.ensure_mid_kernel(card, "", 0u);
        plans.use_all(card);
        return plans.builds;
    }
};

void test_plans_stay_valid() {
    Serving first_use, at_boot;
    check(first_use.builds_after(false) == 1 + 3 * 8, "loading at first use builds every bucket three times");
    check(at_boot.builds_after(true) == 8, "loaded at boot, each bucket is built once");
    check(at_boot.main_moe.loads == 1 && at_boot.draft_moe.loads == 1 && at_boot.indexer.loads == 1, "one load each");
}

void test_absent_and_failing() {
    Serving     s;
    std::string err;
    const uint64_t before = s.card.kernel_epoch();
    OnceLoader* none = nullptr;
    check(bk::load(s.card, s.driver, "", 0u, none, none, none, err) && s.card.kernel_epoch() == before,
          "nothing to load leaves the epoch");
    s.indexer.works = false;
    check(!bk::load(s.card, s.driver, "", 0u, &s.main_moe, none, &s.indexer, err) && err == "no file",
          "an indexer that does not load is named");
    check(s.main_moe.loads == 1, "the main kernel loads all the same");
}

// The late load note watches each card on its own. The ranks are threads that build their plans at different times:
// one flag for the process called rank 0's own first load late once ranks 1 to 3 had their plans (14 lines on module 0
// in the ds3e_lu card run, 12-23, none of them after rank 0's plans).
void test_late_load_each_card() {
    check(!bk::late_load::note(0u, "a.o"), "loads before the plans exist are not late");
    bk::late_load::watch(1u);
    check(!bk::late_load::note(0u, "a.o"), "card 1's plans leave card 0's own first load alone");
    check(bk::late_load::note(1u, "a.o"), "a load on card 1 after its plans is late");
    bk::late_load::watch(0u);
    check(bk::late_load::note(0u, "a.o"), "a load on card 0 after its plans is late");
    check(!bk::late_load::note(2u, "a.o"), "card 2 has no plans yet");
    bk::late_load::watch(64u);
    check(bk::late_load::note(2u, "a.o"), "a card id past 63 stands for every card");
}

// BANZ_DSV41_BOOT_KERNELS=2: the sets a step or a draft loads at its first use (card attention of the first step of
// several chats, the drafter's walk on the cards) load at boot too. The order is that of the card run micro_ds26.
int builds_with_first_use_sets(const char* setting) {
    ge::DirectScalCard card;
    OnceLoader         attn, walk;
    Plans              plans;
    std::string        err;
    const std::vector<bk::FirstUse> sets = {
        {"card attention", [&](std::string&) { attn.load_once(card); return true; }},
        {"draft walk", [&](std::string&) { walk.load_once(card); return true; }}};
    if (bk::first_use_too(setting)) check(bk::load_first_use(sets, err) && err.empty(), "both sets load at boot");
    plans.use_all(card);
    walk.load_once(card);  // the first draft
    plans.use_all(card);
    attn.load_once(card);  // the first step of several chats
    plans.use_all(card);
    check(attn.loads == 1 && walk.loads == 1, "each set loads once");
    return plans.builds;
}

void test_first_use_sets() {
    check(!bk::parse(nullptr) && !bk::parse("") && !bk::parse("0") && !bk::parse("3") && !bk::parse("21"), "off");
    check(bk::parse("1") && bk::parse("2"), "1 and 2 load the boot sets");
    check(!bk::first_use_too(nullptr) && !bk::first_use_too("0") && !bk::first_use_too("1") && bk::first_use_too("2"),
          "only 2 loads the first use sets");
    check(builds_with_first_use_sets("1") == 3 * 8, "with 1 every bucket is built three times, as today");
    check(builds_with_first_use_sets("2") == 8, "with 2 each bucket is built once");
}

void test_first_use_failure_is_named() {
    int               second = 0;
    std::string       err;
    const std::vector<bk::FirstUse> sets = {{"card attention", [](std::string& e) { e = "no file"; return false; }},
                                            {"draft walk", [&](std::string&) { ++second; return true; }}};
    check(!bk::load_first_use(sets, err) && err == "card attention: no file", "a set that does not load is named");
    check(second == 1, "the next set loads all the same");
    check(bk::load_first_use({}, err) && err.empty(), "no set, nothing to do");
}

}  // namespace

int main() {
    check(bk::parse("1") && !bk::parse(nullptr) && !bk::parse("0") && !bk::parse("") && !bk::parse("10"), "switch text");
    check(!bk::on(), "off without the variable");
    test_plans_stay_valid();
    test_absent_and_failing();
    test_late_load_each_card();
    test_first_use_sets();
    test_first_use_failure_is_named();
    std::printf("boot_kernels: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
