// CPU test of the shared expert in the route wait (banz/core/experts/shared_in_route.hpp, BANZ_CORE_SHARED_IN_ROUTE_ROWS):
// the switch and its ceiling, which steps take it, the turns' form bit, and the guard that every layer whose shared
// output moved is read at the new address and no other layer is (planted faults both ways).
#include "banz/core/experts/shared_in_route.hpp"
#include "banz/core/rows_once.hpp"
#include "banz_dsv41_dense_fp8.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

namespace ab = banz::core::ab;
namespace ex = banz::core::experts;
using Plan   = banz::dsv41::DenseFp8Cache::SkipQuantPlan;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

void test_switch() {
    for (const char* off : {"", "0", "x", "-1", "24x", " 24", "4294967297"}) {
        check(ex::parse_shared_in_route_rows(off) == 0u, std::string("off: '") + off + "'");
    }
    check(ex::parse_shared_in_route_rows(nullptr) == 0u, "unset is off");
    check(ex::parse_shared_in_route_rows("24") == 24u, "24 rows");
    check(ex::parse_shared_in_route_rows("2048") == ex::kSharedInRouteMaxRows, "prompt pieces are never moved");
    check(!ex::takes_shared_in_route(16u, 0u, true), "off");
    check(ex::takes_shared_in_route(16u, 24u, true) && ex::takes_shared_in_route(24u, 24u, true), "up to the row count");
    check(!ex::takes_shared_in_route(32u, 24u, true), "above the row count");
    check(!ex::takes_shared_in_route(16u, 24u, false), "never outside the main graph");
    check(!ex::takes_shared_in_route(0u, 24u, true), "no rows");
}

void test_turns() {
    std::string why;
    check(ex::shared_in_route_rows() == 0u, "own value: unset");
    check(ab::find(ex::kSharedInRouteEnv) == &ex::g_shared_in_route_turns, "the switch can take turns");
    check(ex::g_shared_in_route_turns.open("0", "96", why), "two sides " + why);
    check(ex::shared_in_route_rows() == 0u, "side a");
    check(ex::shared_in_route_ceiling() == 96u, "the buffers are sized for the larger side");
    ex::g_shared_in_route_turns.turn(1u);
    check(ex::shared_in_route_rows() == 96u, "side b");
    ex::g_shared_in_route_turns.close();
    check((ab::kFormSharedInRoute & (ab::kFormSplitSums | ab::kFormLateMix)) == 0u, "a form bit of its own");
}

Plan plan_of(const std::vector<uint64_t>& moved_to) {
    Plan p;
    p.usable = true;
    for (size_t l = 0u; l < moved_to.size(); ++l) {
        auto& c              = p.shdown_combine_by_layer[static_cast<int32_t>(l)];
        c.active             = true;
        c.shared_va_override = moved_to[l];
    }
    return p;
}

int32_t fault(const std::vector<uint8_t>& moved, const std::vector<uint64_t>& reads, uint64_t at) {
    const Plan p = plan_of(reads);
    return ex::first_misread_layer(moved, reads.size(), at, [&p](int32_t l) { return p.shared_read_va(l); });
}

void test_guard() {
    constexpr uint64_t kAt = 0x1000u;
    check(fault({1, 1, 1}, {kAt, kAt, kAt}, kAt) == -1, "every layer moved and read there");
    check(fault({0, 1, 1}, {0u, kAt, kAt}, kAt) == -1, "a layer that kept its place");
    check(fault({1, 1, 1}, {kAt, 0u, kAt}, kAt) == 1, "planted: moved, read at the old place");
    check(fault({1, 0, 1}, {kAt, kAt, kAt}, kAt) == 1, "planted: not moved, read at the new place");
    check(fault({1, 1}, {kAt, kAt, kAt}, kAt) == 2, "planted: past the mask, read at the new place");
    check(fault({1, 1, 1}, {kAt, kAt, 0x2000u}, kAt) == 2, "planted: read somewhere else");
    check(ex::first_misread_layer({1}, 1u, kAt, [](int32_t) { return uint64_t{0u}; }) == 0, "planted: no plan at all");
    check(Plan{}.shared_read_va(0) == 0u, "a plan that is not usable moves nothing");
}

// The proof line: every row count says it once (one log bit for all plans of 64 rows and more had hidden a line, session xw1).
void test_proof_line() {
    banz::core::RowsOnce once;
    check(once.first(64u) && once.first(72u) && once.first(2048u), "every row count says its line");
    check(!once.first(64u) && !once.first(2048u), "once");
}

}  // namespace

int main() {
    ::unsetenv(ex::kSharedInRouteEnv);
    test_switch();
    test_turns();
    test_guard();
    test_proof_line();
    std::printf("test_core_shared_in_route: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
