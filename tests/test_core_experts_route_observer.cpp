// Host test of the core route observer (banz/core/experts/route_observer.hpp): the expert loop reports each layer's
// router picks through it; with none registered the report is a no-op; the DeepSeek side registers its route count.
#include "banz/core/experts/route_observer.hpp"
#include "banz_dsv41_experts.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

namespace ex = banz::core::experts;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

struct Seen {
    int      calls = 0;
    uint32_t rank = 0u, rows = 0u, top_k = 0u;
    size_t   layers = 0u;
    int32_t  layer = -1;
    bool     start = false;
    const int32_t* ids = nullptr;
};
Seen g_seen;

void fake(uint32_t rank, size_t plan_layers, int32_t layer, bool step_start, const int32_t* ids, uint32_t rows,
          uint32_t top_k) {
    g_seen = Seen{g_seen.calls + 1, rank, rows, top_k, plan_layers, layer, step_start, ids};
}

}  // namespace

int main() {
    check(ex::route_observer() == &banz::dsv41::route_count_hook, "the model registers its route count before main");
    const int32_t ids[12] = {0};
    banz::dsv41::route_count_hook(0u, 43u, 0, true, ids, 2u, 6u);
    check(banz::dsv41::route_count() == nullptr, "the model's count is off without BANZ_DSV41_ROUTE_COUNT_DIR");
    ex::register_route_observer(nullptr);
    ex::observe_routes(0u, 43u, 5, true, ids, 2u, 6u);
    check(g_seen.calls == 0, "no observer: nothing is called");
    ex::register_route_observer(&fake);
    ex::observe_routes(1u, 43u, 5, true, ids, 2u, 6u);
    check(g_seen.calls == 1 && g_seen.rank == 1u && g_seen.layers == 43u && g_seen.layer == 5 && g_seen.start &&
              g_seen.ids == ids && g_seen.rows == 2u && g_seen.top_k == 6u,
          "the observer gets every argument as given");
    std::printf("test_core_experts_route_observer: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
