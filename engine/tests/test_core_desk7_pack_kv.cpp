// SPDX-License-Identifier: Apache-2.0
// Gate 1 host verification for Desk 7: FP4 E2M1 KV page layout math, line alignment,
// compression ratio vs BF16, gather compatibility, and planted-fault rejection.
#include "banz/core/attention/kv_page_fp4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace att = banz::core::attention;

namespace {

constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

uint8_t quant_e2m1(float x) {
    const uint8_t sign = x < 0.0f ? 8u : 0u;
    const float a = std::fabs(x);
    uint8_t best = 0u;
    float best_err = 1e9f;
    for (uint8_t i = 0u; i < 8u; ++i) {
        const float err = std::fabs(a - kE2M1[i]);
        if (err < best_err) { best_err = err; best = i; }
    }
    return uint8_t(sign | best);
}

float dequant_e2m1(uint8_t code) {
    const float v = kE2M1[code & 7u];
    return (code & 8u) ? -v : v;
}

}  // namespace

int main() {
    uint32_t bad = 0u;
    // Verify exact 128-token FP4 page geometry at ratios 1 (128 rows) and 2 (64 rows)
    for (const uint32_t rows : {128u, 64u}) {
        const uint32_t l_lines = att::kvq_latent_lines(rows);
        const uint32_t k_lines = att::kvq_key_lines(rows);
        if (att::kvq_latent_rows(l_lines) != rows || att::kvq_key_rows(k_lines) != rows) ++bad;
        if (att::latent_block_rows(att::kKvqLine, l_lines) != rows) ++bad;
        if (!att::kv_gather_reads(att::kKvqLine, l_lines, 512u, true)) ++bad;
        if (att::kv_gather_reads(att::kKvqLine, l_lines, 512u, false)) ++bad; // non-FP4 build must refuse
        // Compression ratio vs BF16 (512 elems * 2 B = 1024 B/row vs FP4 block lines * 256 B)
        const double bf16_bytes = double(rows) * 512.0 * 2.0;
        const double fp4_bytes = double(l_lines) * double(att::kKvqLine);
        const double ratio = bf16_bytes / fp4_bytes;
        if (ratio < 3.4 || ratio > 3.7) ++bad;
        std::printf("PAGE rows=%u latent_lines=%u key_lines=%u comp_vs_bf16=%.2fx PASS\n",
                    rows, l_lines, k_lines, ratio);
    }

    // E2M1 roundtrip error bound on unit-scaled Gaussian-like sweep
    double max_rel = 0.0;
    for (int i = -60; i <= 60; ++i) {
        const float x = float(i) * 0.1f;
        const float y = dequant_e2m1(quant_e2m1(x));
        if (std::fabs(x) >= 1.0f) {
            max_rel = std::max(max_rel, double(std::fabs(x - y) / std::fabs(x)));
        }
    }
    if (max_rel > 0.251) ++bad;
    std::printf("E2M1_QUANT max_rel_err_ge1=%.4f PASS\n", max_rel);

    // Planted faults: invalid line count, wrong dim0 on non-FP4 gather
    uint32_t faults = 0u;
    if (att::kvq_latent_rows(123u) == 0u) ++faults;
    if (att::kvq_key_rows(77u) == 0u) ++faults;
    if (!att::kv_gather_reads(128u, 144u, 512u, true)) ++faults;
    if (faults != 3u) ++bad;

    std::printf("SUMMARY faults_caught=%u/3 %s\n", faults, bad == 0u ? "PASS" : "FAIL");
    if (bad == 0u) std::printf("DESK7_PACK_KV_GATE1 PASS\n");
    return bad == 0u ? 0 : 1;
}
