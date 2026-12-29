// CPU unit test for the scaled CompactMoE kickoff (`BANZ_DSV41_CM_KICKOFF_SCALE`).
//
// With the flag on, the auto stage-1 kickoff of small-M decode layers holds even ceil(n_eg / 3) experts, clamped to
// [2, min(10, n_eg - 4)], so stage 1 runs long enough to hide the stage-2 compile. Every other case (flag off, an
// explicit BANZ_DSV41_COMPACT_MOE_KICKOFF_E, large-M layers) must pick exactly today's value. CTest runs the binary
// once per environment: argv[1] = expected flag state (0|1).

#include "banz_dsv41_experts.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

// Independent reference: smallest even k >= 2 with 3k >= n, then the [2, min(10, n - 4)] clamp kept even.
uint32_t reference_k(uint32_t n) {
    if (n < 6u) return 0u;
    uint32_t k = 2u;
    while (3u * k < n) k += 2u;
    uint32_t cap = (n - 4u < 10u) ? n - 4u : 10u;
    if (cap & 1u) --cap;
    return k < cap ? k : cap;
}

void test_scaled_table() {
    using banz::dsv41::choose_cm_kickoff_scaled_k_up;
    for (uint32_t n = 0u; n <= 128u; ++n) {
        const uint32_t k = choose_cm_kickoff_scaled_k_up(n);
        const std::string tag = "n_eg=" + std::to_string(n) + ": ";
        check(k == reference_k(n), tag + "matches the reference rule");
        if (n < 6u) {
            check(k == 0u, tag + "below 6 experts stays one chain");
        } else {
            check((k & 1u) == 0u && k >= 2u && k + 4u <= n && k <= 10u, tag + "even, in [2, min(10, n - 4)]");
        }
    }
    const uint32_t pts[][2] = {{6u, 2u}, {7u, 2u}, {8u, 4u}, {12u, 4u}, {13u, 6u}, {16u, 6u},
                               {19u, 8u}, {25u, 10u}, {28u, 10u}, {96u, 10u}};
    for (const auto& p : pts) {
        check(choose_cm_kickoff_scaled_k_up(p[0]) == p[1], "n_eg=" + std::to_string(p[0]) + " gives k_up=" +
                                                               std::to_string(p[1]));
    }
}

void test_selector_keeps_today() {
    using namespace banz::dsv41;
    const uint32_t cfgs[] = {kCompactMoeKickoffAuto, 0u, 2u, 4u, 6u, 8u};
    for (uint32_t n = 0u; n <= 128u; ++n) {
        for (const uint32_t cfg : cfgs) {
            for (const bool m8 : {false, true}) {
                const uint32_t today = choose_compact_moe_phase_split_k_up(n, cfg, m8);
                const std::string tag = "n_eg=" + std::to_string(n) + " cfg=" + std::to_string(cfg) +
                                        " small_m8=" + std::to_string(m8) + ": ";
                check(choose_cm_phase_k_up(n, cfg, m8, false) == today, tag + "flag off is today's value");
                const bool scaled = m8 && cfg == kCompactMoeKickoffAuto;
                const uint32_t want = scaled ? choose_cm_kickoff_scaled_k_up(n) : today;
                check(choose_cm_phase_k_up(n, cfg, m8, true) == want,
                      tag + (scaled ? "flag on scales the auto kickoff" : "flag on keeps explicit or large-M value"));
            }
        }
    }
}

void test_parse() {
    using banz::dsv41::parse_cm_kickoff_scale;
    check(!parse_cm_kickoff_scale(nullptr) && !parse_cm_kickoff_scale("") && !parse_cm_kickoff_scale("0") &&
              !parse_cm_kickoff_scale("2") && !parse_cm_kickoff_scale("on"),
          "only \"1\" turns the flag on");
    check(parse_cm_kickoff_scale("1"), "\"1\" turns the flag on");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "0") != 0 && std::strcmp(argv[1], "1") != 0)) {
        std::fprintf(stderr, "usage: %s <expected flag state 0|1>\n", argv[0]);
        return 2;
    }
    test_scaled_table();
    test_selector_keeps_today();
    test_parse();
    check(banz::dsv41::cm_kickoff_scale_on() == (argv[1][0] == '1'), "env flag read as expected");
    std::printf("test_dsv41_cm_kickoff_scale (expect %s): %d checks, %d failures\n", argv[1], g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
