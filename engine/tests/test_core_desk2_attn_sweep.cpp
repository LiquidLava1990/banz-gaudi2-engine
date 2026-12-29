// SPDX-License-Identifier: Apache-2.0
// Gate 1 host verification for Desk 2: real attention key_split scheduler sweep across 24 TPC cores.
#include "banz/core/attention/key_split.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace att = banz::core::attention;

int main() {
    att::KeySplitCard card{};
    card.cores = 24u;
    card.max_splits = 24u;
    card.min_keys = 256u;

    const std::vector<uint32_t> boxes_list = {1u, 2u, 4u, 6u, 12u, 16u, 24u, 28u, 48u};
    const std::vector<uint32_t> keys_list = {512u, 2048u, 4096u, 14000u, 40960u};

    uint32_t cases = 0u;
    uint32_t improved = 0u;
    uint32_t bad = 0u;

    for (const uint32_t keys : keys_list) {
        for (const uint32_t boxes : boxes_list) {
            const uint32_t s = att::pick_key_splits(boxes, keys, card);
            const double t1 = att::key_split_time(boxes, 1u, card.cores);
            const double ts = att::key_split_time(boxes, s, card.cores);
            if (s == 0u || s > card.max_splits || ts > t1 + 1e-9) {
                std::fprintf(stderr, "FAIL boxes=%u keys=%u s=%u t1=%.3f ts=%.3f\n", boxes, keys, s, t1, ts);
                ++bad;
                continue;
            }
            ++cases;
            if (s > 1u && ts < t1) ++improved;
            if (keys == 14000u || keys == 40960u) {
                std::printf("SPLIT keys=%u boxes=%u splits=%u t1=%.3f ts=%.3f speedup=%.2fx PASS\n",
                            keys, boxes, s, t1, ts, t1 / ts);
            }
        }
    }

    // Planted fault checks: invalid switch strings stay off; zero boxes/cores return 1
    uint32_t faults = 0u;
    if (!att::parse_key_split_switch("yes") && !att::parse_key_split_switch("2") && !att::parse_key_split_switch(nullptr)) ++faults;
    if (att::pick_key_splits(0u, 4096u, card) == 1u) ++faults;
    att::KeySplitCard z{}; z.cores = 0u;
    if (att::pick_key_splits(8u, 4096u, z) == 1u) ++faults;
    if (faults != 3u) ++bad;
    std::printf("SUMMARY cases=%u improved=%u faults_caught=%u/3 %s\n", cases, improved, faults, bad == 0u ? "PASS" : "FAIL");
    if (bad == 0u) std::printf("DESK2_ATTN_GATE1 PASS\n");
    return bad == 0u ? 0 : 1;
}
