// CTest test_core_bank_order: the core bank order check (engine/include/banz/core/chain/bank_order.hpp) and the key
// gather release rule (engine/include/banz/core/attention/gather_release.hpp).
//   Order only through waits on signal slots made by earlier ops, closed over the waited ops' waits; a writer and a
//   reader of one bank without a wait between them is a race, two readers are not; a wait on a slot signalled only
//   after the op does not order it. The release rule: no wait for a bank's first use, the merge (off) or the matrix job
//   (on) of the tile that used the bank last; BANZ_CORE_ATTN_GATHER_EARLY on only at "1".
#include "banz/core/attention/gather_release.hpp"
#include "banz/core/chain/bank_order.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

using banz::core::BankUse;
using banz::core::OrderedOp;

constexpr uint64_t kBankA = 0x1000ULL;
constexpr uint64_t kBankB = 0x2000ULL;

OrderedOp op(int slot, uint32_t wait, std::vector<BankUse> uses) {
    OrderedOp o{};
    o.signal_slot = slot;
    o.wait_mask   = wait;
    o.uses        = std::move(uses);
    return o;
}

void test_pairs() {
    const OrderedOp w = op(0, 0u, {{kBankA, true}});
    const OrderedOp r_wait = op(1, 1u << 0u, {{kBankA, false}});
    const OrderedOp r_free = op(1, 0u, {{kBankA, false}});
    check(!banz::core::first_bank_race({w, r_wait}).found, "a reader waiting for the writer's slot is ordered");
    const banz::core::BankRace race = banz::core::first_bank_race({w, r_free});
    check(race.found && race.first == 0u && race.second == 1u && race.va == kBankA, "a reader with no wait races");
    check(!banz::core::first_bank_race({op(0, 0u, {{kBankA, false}}), op(1, 0u, {{kBankA, false}})}).found,
          "two readers do not race");
    check(!banz::core::first_bank_race({w, op(1, 0u, {{kBankB, true}})}).found, "other banks do not race");
}

void test_transitive_and_late_signal() {
    // writer -> mid (waits slot 0) -> reader (waits slot 1): ordered through mid.
    const std::vector<OrderedOp> chain = {op(0, 0u, {{kBankA, true}}), op(1, 1u << 0u, {}),
                                          op(2, 1u << 1u, {{kBankA, false}})};
    check(!banz::core::first_bank_race(chain).found, "order is closed over the waited ops' waits");
    // The reader waits on slot 3, but slot 3 is signalled only after it: no order to the writer.
    const std::vector<OrderedOp> late = {op(0, 0u, {{kBankA, true}}), op(2, 1u << 3u, {{kBankA, false}}),
                                         op(3, 1u << 0u, {})};
    check(banz::core::first_bank_race(late).found, "a slot signalled after the waiter does not order it");
    // A second reader added after the signal the writer waits on: the rewrite races with it.
    const std::vector<OrderedOp> added = {op(0, 0u, {{kBankA, false}}), op(1, 0u, {{kBankA, false}}),
                                          op(2, 1u << 0u, {{kBankA, true}})};
    const banz::core::BankRace race = banz::core::first_bank_race(added);
    check(race.found && race.first == 1u && race.second == 2u, "a reader the writer does not wait for races");
}

void test_release_rule() {
    using banz::core::GatherRelease;
    check(banz::core::gather_release(0u, 3u, true) == GatherRelease::kNone, "tile 0: first use of its bank");
    check(banz::core::gather_release(2u, 3u, true) == GatherRelease::kNone, "tile 2 of 3 banks: first use");
    check(banz::core::gather_release(3u, 3u, false) == GatherRelease::kAfterMerge, "off: after the merge");
    check(banz::core::gather_release(3u, 3u, true) == GatherRelease::kAfterMatrix, "on: after the matrix job");
    check(banz::core::gather_release(9u, 0u, true) == GatherRelease::kNone, "no banks: no wait");
    const char* v = std::getenv("BANZ_CORE_ATTN_GATHER_EARLY");
    const bool want = v != nullptr && std::string(v) == "1";
    check(banz::core::attn_gather_early_on() == want, "switch on only at 1");
}

}  // namespace

int main() {
    test_pairs();
    test_transitive_and_late_signal();
    test_release_rule();
    std::printf("test_core_bank_order: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
