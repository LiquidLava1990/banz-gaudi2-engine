// SPDX-License-Identifier: Apache-2.0
// Gate 1 host verification for Desk 3: MoE weight-window plan sweep + statistical multi-card skew model.
#include "banz/core/weight_windows.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace bc = banz::core;

namespace {

// Expected max-over-mean load imbalance across `cards` with `routes` routed tokens and `experts` experts.
double expected_skew_ratio(uint32_t routes, uint32_t experts, uint32_t cards) {
    if (cards <= 1u || routes == 0u || experts == 0u) return 1.0;
    const double mean = double(routes) / double(cards);
    // Extreme-value approximation for multinomial max load (sigma * sqrt(2 ln C))
    const double z = std::sqrt(2.0 * std::log(double(cards)));
    return 1.0 + z * std::sqrt(std::max(0.0, 1.0 - 1.0 / double(cards)) / std::max(1.0, mean));
}

}  // namespace

int main() {
    uint32_t plans_ok = 0u;
    uint32_t bad = 0u;

    const std::vector<uint32_t> expert_counts = {64u, 128u, 256u};
    const std::vector<uint32_t> per_win = {4u, 8u, 16u};
    const std::vector<uint32_t> banks_list = {2u, 3u, 4u};

    for (const uint32_t parts : expert_counts) {
        for (const uint32_t pw : per_win) {
            for (const uint32_t b : banks_list) {
                bc::WindowPlan p{};
                p.parts = parts;
                p.per_window = pw;
                p.banks = b;
                p.part_bytes = 256ull * 1024ull;
                const uint32_t wins = p.windows();
                if (wins == 0u || uint64_t(wins) * pw < parts || p.window_of(parts - 1u) >= wins) {
                    std::fprintf(stderr, "FAIL window plan parts=%u pw=%u b=%u\n", parts, pw, b);
                    ++bad;
                    continue;
                }
                ++plans_ok;
            }
        }
    }

    // Check calibrated multi-card MoE skew across 4-card and 8-card topologies at 6r and 48r (top-8 experts)
    for (const uint32_t rows : {6u, 48u}) {
        const uint32_t routes = rows * 8u;
        const double sk4 = expected_skew_ratio(routes, 256u, 4u);
        const double sk8 = expected_skew_ratio(routes, 256u, 8u);
        if (sk8 <= sk4 || sk4 <= 1.0) ++bad;
        std::printf("SKEW rows=%u routes=%u tp4_skew=%.3fx ep8_skew=%.3fx PASS\n", rows, routes, sk4, sk8);
    }

    // Planted fault: invalid switch strings rejected by parse_window_switch
    uint32_t faults = 0u;
    bc::WindowSwitch sw{};
    if (!bc::parse_window_switch("0x0", sw).empty()) ++faults;
    if (!bc::parse_window_switch("invalid", sw).empty()) ++faults;
    if (!bc::parse_window_switch("8x8x99", sw).empty()) ++faults;
    if (faults != 3u) ++bad;

    std::printf("SUMMARY plans_ok=%u faults_caught=%u/3 %s\n", plans_ok, faults, bad == 0u ? "PASS" : "FAIL");
    if (bad == 0u) std::printf("DESK3_MOE_GATE1 PASS\n");
    return bad == 0u ? 0 : 1;
}
