// Host test of engine/include/banz/core/experts/hot_interleave.hpp: flag parsing, and the hot schedule over every cold and hot count
// a stage can have (0 to 96 cold units, 0 to 16 hot units): monotone, nothing before the first cold unit, all hot
// units pushed exactly once, runs of at most ceil(hot / cold) hot units, replayed in the chain builder's order.
// usage: test_dsv41_cm_hot_interleave <expected flag 0|1>
#include "banz/core/experts/hot_interleave.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

namespace dsv = banz::core::experts;

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const char* what, uint32_t cold, uint32_t hot) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::fprintf(stderr, "FAIL %s cold=%u hot=%u\n", what, cold, hot);
}

// Push order as the chain builder makes it: 'h' hot unit, 'c' cold unit.
std::vector<char> replay(uint32_t cold, uint32_t hot) {
    std::vector<char> order;
    uint32_t done = 0u;
    for (uint32_t p = 0u; p < cold; ++p) {
        while (done < dsv::hot_units_due(p, cold, hot)) {
            order.push_back('h');
            ++done;
        }
        order.push_back('c');
    }
    while (done < hot) {
        order.push_back('h');
        ++done;
    }
    return order;
}

void schedule(uint32_t cold, uint32_t hot) {
    const std::vector<char> order = replay(cold, hot);
    uint32_t n_hot = 0u, n_cold = 0u, run = 0u, worst = 0u;
    for (char c : order) {
        n_hot += c == 'h';
        n_cold += c == 'c';
        run = c == 'h' ? run + 1u : 0u;
        worst = run > worst ? run : worst;
    }
    check(n_hot == hot && n_cold == cold, "every unit once", cold, hot);
    check(cold == 0u || order.empty() || order.front() == 'c', "a cold unit first", cold, hot);
    const uint32_t cap = cold == 0u ? hot : (hot + cold - 1u) / cold;
    check(worst <= cap, "hot runs at most ceil(hot / cold)", cold, hot);
    uint32_t prev = 0u;
    for (uint32_t p = 0u; p <= cold; ++p) {
        const uint32_t d = dsv::hot_units_due(p, cold, hot);
        check(d >= prev && d <= hot, "due is monotone and bounded", cold, hot);
        prev = d;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test_dsv41_cm_hot_interleave <expected flag 0|1>\n");
        return 2;
    }
    check(dsv::cm_hot_interleave_on() == (std::atoi(argv[1]) == 1), "flag from the environment", 0u, 0u);
    check(!dsv::parse_cm_hot_interleave(nullptr) && !dsv::parse_cm_hot_interleave("") &&
              !dsv::parse_cm_hot_interleave("0") && !dsv::parse_cm_hot_interleave("2") &&
              !dsv::parse_cm_hot_interleave("1x") && dsv::parse_cm_hot_interleave("1"),
          "flag parse", 0u, 0u);
    for (uint32_t cold = 0u; cold <= 96u; ++cold) {
        for (uint32_t hot = 0u; hot <= 16u; ++hot) schedule(cold, hot);
    }
    std::printf("test_dsv41_cm_hot_interleave: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
