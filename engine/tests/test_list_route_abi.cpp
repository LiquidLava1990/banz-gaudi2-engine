// Host test for the list route ABI (engine/include/banz/list_route_abi.hpp): block offsets against the firmware list
// ABI, the placement of experts on every card layout (TP1, TP2, TP4, TP8, EP4, EP8, strided and blocked), variant
// choice, job order, the parameter checks and words, and the host check of a route block read back from a card.
#include "banz/list_route_abi.hpp"
#include "banz_list_abi.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
}
#define CHECK(cond) check((cond), #cond, __LINE__)

namespace lr = banz::list_route;

static_assert(lr::kCountOff == 0u && lr::kOrderOff == 64u, "count at +0 and order at +64 as the lists read them");
static_assert(lr::kMaxJobs == BANZ_LIST_MAX_JOBS, "one order entry per list job");
static_assert(lr::kBadCount > BANZ_LIST_MAX_JOBS, "the error count must make every list refuse");
static_assert(lr::kErrorOff < lr::kOrderOff && lr::kPicksOff < lr::kOrderOff, "diagnostics stay before the order");

lr::Params good_params() {
    lr::Params p{};
    p.n_global = 384u;
    p.top_k = 6u;
    p.rows = 48u;
    p.place = lr::Placement{1u, 4u, 96u};
    p.n_variants = 2u;
    p.heights[0] = 8u;
    p.heights[1] = 48u;
    return p;
}

// Every expert lands on exactly `copies` cards, at the local index the layout names.
void check_layout(uint32_t n_global, uint32_t world, bool tp, bool blocked) {
    std::vector<uint32_t> seen(n_global, 0u);
    for (uint32_t rank = 0u; rank < world; ++rank) {
        const uint32_t n_local = tp ? n_global : n_global / world;
        const lr::Placement p = tp ? lr::Placement{0u, 1u, n_global}
                                   : (blocked ? lr::Placement{rank * n_local, 1u, n_local}
                                              : lr::Placement{rank, world, n_local});
        for (uint32_t g = 0u; g < n_global; ++g) {
            const int32_t l = lr::local_expert(p, static_cast<int32_t>(g));
            const bool mine = tp || (blocked ? g / n_local == rank : g % world == rank);
            const int32_t want = !mine ? -1 : static_cast<int32_t>(tp ? g : (blocked ? g % n_local : g / world));
            CHECK(l == want);
            if (l >= 0) ++seen[g];
        }
        CHECK(lr::local_expert(p, -1) == -1);
    }
    for (uint32_t g = 0u; g < n_global; ++g) CHECK(seen[g] == (tp ? world : 1u));
}

void test_layouts() {
    for (uint32_t w : {1u, 2u, 4u, 8u}) check_layout(256u, w, true, false);
    check_layout(384u, 4u, false, false);
    check_layout(384u, 8u, false, false);
    check_layout(384u, 4u, false, true);
    check_layout(256u, 8u, false, true);
}

void test_variants_and_jobs() {
    const lr::Params p = good_params();
    CHECK(lr::variant_for(p, 0u) == -1);
    CHECK(lr::variant_for(p, 1u) == 0);
    CHECK(lr::variant_for(p, 8u) == 0);
    CHECK(lr::variant_for(p, 9u) == 1);
    CHECK(lr::variant_for(p, 48u) == 1);
    CHECK(lr::variant_for(p, 49u) == -1);
    CHECK(lr::n_jobs(p) == 192u);
    CHECK(lr::m_max(p) == 48u);
    // Any variant choice keeps the order ascending: expert e's first job lies above expert e - 1's last.
    for (uint32_t e = 1u; e < p.place.n_local; ++e) {
        CHECK(lr::job_index(e, 0u, p.n_variants) > lr::job_index(e - 1u, p.n_variants - 1u, p.n_variants));
    }
    CHECK(lr::job_index(p.place.n_local - 1u, p.n_variants - 1u, p.n_variants) == lr::n_jobs(p) - 1u);
}

void test_params() {
    CHECK(lr::params_error(good_params()) == nullptr);
    lr::Params p = good_params();
    p.top_k = 0u;
    CHECK(lr::params_error(p) != nullptr);
    p = good_params();
    p.place.n_local = 97u;  // the last local expert would be 1 + 4 * 96 = 385
    CHECK(lr::params_error(p) != nullptr);
    p = good_params();
    p.heights[1] = 8u;
    CHECK(lr::params_error(p) != nullptr);
    p = good_params();
    p.heights[1] = 40u;  // under the 48 rows of the step
    CHECK(lr::params_error(p) != nullptr);
    p = good_params();
    p.n_variants = 0u;
    CHECK(lr::params_error(p) != nullptr);
    p = good_params();
    p.n_variants = 9u;
    CHECK(lr::params_error(p) != nullptr);
    p = good_params();
    p.n_global = 8192u;
    p.place = lr::Placement{0u, 1u, 4097u};
    p.n_variants = 1u;
    p.heights[0] = 48u;
    CHECK(lr::params_error(p) != nullptr);
}

void test_words() {
    uint32_t w[lr::kParamWords] = {};
    lr::to_words(good_params(), w);
    CHECK(w[BANZ_LRP_ABI] == BANZ_LROUTE_ABI && w[BANZ_LRP_HEIGHT0 + 1] == 48u && w[BANZ_LRP_STRIDE] == 4u);
    lr::Params back{};
    CHECK(lr::from_words(w, back));
    CHECK(back.n_global == 384u && back.place.first == 1u && back.place.n_local == 96u && back.heights[1] == 48u);
    CHECK(lr::params_error(back) == nullptr);
    w[BANZ_LRP_ABI] = 2u;
    CHECK(!lr::from_words(w, back));
    w[BANZ_LRP_ABI] = BANZ_LROUTE_ABI;
    w[BANZ_LRP_N_VARIANTS] = 9u;
    CHECK(!lr::from_words(w, back));
}

void test_block_check() {
    const uint16_t good[4] = {0u, 5u, 6u, 191u};
    CHECK(lr::block_error(4u, good, 192u) == nullptr);
    CHECK(lr::block_error(0u, nullptr, 192u) == nullptr);
    CHECK(lr::block_error(lr::kBadCount, good, 192u) != nullptr);
    CHECK(lr::block_error(193u, good, 192u) != nullptr);
    const uint16_t same[2] = {5u, 5u};
    CHECK(lr::block_error(2u, same, 192u) != nullptr);
    const uint16_t down[2] = {6u, 5u};
    CHECK(lr::block_error(2u, down, 192u) != nullptr);
    const uint16_t out[1] = {192u};
    CHECK(lr::block_error(1u, out, 192u) != nullptr);
    CHECK(lr::block_error(1u, nullptr, 192u) != nullptr);
}

}  // namespace

int main() {
    test_layouts();
    test_variants_and_jobs();
    test_params();
    test_words();
    test_block_check();
    if (failures != 0) {
        std::fprintf(stderr, "list_route_abi: %d checks failed\n", failures);
        return 1;
    }
    std::printf("list_route_abi: all checks passed\n");
    return 0;
}
