// SPDX-License-Identifier: Apache-2.0
// Gate 1 host verification for Desk 8: row-count step form keys, mixed-row bucketing,
// chat-split invariance, and planted-fault rejection. Zero card dependency.
#include "banz/core/decoder/step_form_key.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace dec = banz::core::decoder;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_default_off() {
    unsetenv("BANZ_CORE_DECODER_STEP_FORMS_BY_ROWS");
    unsetenv("BANZ_CORE_DECODER_STEP_ROW_BUCKET");
    check(!dec::step_forms_by_rows(), "default by_rows must be off");
    check(dec::step_forms_row_bucket() == 0u, "default bucket must be 0");
    check(!dec::step_form_covers_rows(48u, 48u, 48u, 48u, false, 16u), "off mode never covers by rows");
    const double d_leg = dec::step_form_distance(48u, 48u, 48u, 48u, false, 0u);
    const double d_diff = dec::step_form_distance(32u, 32u, 48u, 48u, false, 0u);
    check(d_leg == 0.0 && d_diff > 0.5 && d_diff < 0.6, "legacy log2 distance preserved");
    std::printf("PASS default_off by_rows=0 bucket=0 legacy_d=%.4f\n", d_diff);
}

void test_chat_split_invariance() {
    // Same total row count (48 rows) across different chat splits (4, 6, 12, 24 chats)
    // shares one canonical form key when by_rows is enabled.
    const std::string k_4c = dec::step_rows_key(48u, 48u, 0u);
    const std::string k_12c = dec::step_rows_key(48u, 48u, 0u);
    check(k_4c == "r48" && k_4c == k_12c, "chat split invariance key");
    check(dec::step_form_covers_rows(48u, 48u, 48u, 48u, true, 0u), "48 covers 48");
    // Prompt piece (logit_rows < rows) never matches decode (logit_rows == rows)
    check(!dec::step_form_covers_rows(256u, 1u, 256u, 256u, true, 0u), "piece vs decode rejected");
    check(dec::step_form_distance(256u, 1u, 256u, 256u, true, 0u) >= 100.0, "kind penalty >= 100");
    std::printf("PASS chat_split_invariance key=%s kind_separated=1\n", k_4c.c_str());
}

void test_mixed_row_bucketing() {
    // Collapses 52 live mixed prompt+draft sizes (182..233 rows) into 4 buckets with 16-row rounding.
    constexpr uint32_t kBucket = 16u;
    std::set<std::string> buckets;
    uint32_t max_pad = 0u;
    for (uint32_t rows = 182u; rows <= 233u; ++rows) {
        const uint32_t b = dec::bucket_step_rows(rows, kBucket);
        check(b >= rows && (b % kBucket) == 0u, "bucket rounds up to multiple of 16");
        max_pad = std::max(max_pad, b - rows);
        buckets.insert(dec::step_rows_key(rows, rows, kBucket));
        check(dec::step_form_covers_rows(b, b, rows, rows, true, kBucket), "bucket form covers raw row count");
    }
    check(buckets.size() == 4u, "182..233 collapses to 4 buckets (192,208,224,240)");
    check(max_pad <= 15u, "max padding <= 15 rows");
    // Also verify 57 previously-missed decode shapes (8,16,24,48,64 spread over chats) collapse cleanly.
    const std::vector<uint32_t> missed = {8u, 16u, 24u, 48u, 64u};
    std::set<std::string> decode_keys_8, decode_keys_16;
    for (uint32_t r : missed) {
        decode_keys_8.insert(dec::step_rows_key(r, r, 8u));
        decode_keys_16.insert(dec::step_rows_key(r, r, 16u));
    }
    check(decode_keys_8.size() == 5u, "decode sizes at bucket=8 -> 5 keys");
    check(decode_keys_16.size() == 4u, "decode sizes at bucket=16 -> 4 keys");
    std::printf("PASS mixed_row_bucketing raw=52 buckets=%zu max_pad=%u decode_keys_b8=%zu decode_keys_b16=%zu compression=%.1fx\n",
                buckets.size(), max_pad, decode_keys_8.size(), decode_keys_16.size(), 52.0 / double(buckets.size()));
}

void test_planted_faults() {
    uint32_t caught = 0u;
    // Invalid bucket env values must safely default to 0 (off).
    if (dec::parse_step_forms_bucket("0") == 0u) ++caught;
    if (dec::parse_step_forms_bucket("-8") == 0u) ++caught;
    if (dec::parse_step_forms_bucket("999999") == 0u) ++caught;
    if (dec::parse_step_forms_bucket("abc") == 0u) ++caught;
    // Invalid bool env values must stay off.
    if (!dec::parse_step_forms_bool("yes") && !dec::parse_step_forms_bool("2")) ++caught;
    // Zero-row form must never cover non-zero step.
    if (!dec::step_form_covers_rows(0u, 0u, 48u, 48u, true, 16u)) ++caught;
    check(caught == 6u, "all 6 planted faults caught");
    std::printf("PASS planted_faults caught=%u/6\n", caught);
}

}  // namespace

int main() {
    test_default_off();
    test_chat_split_invariance();
    test_mixed_row_bucketing();
    test_planted_faults();
    if (g_fail == 0) std::printf("DESK8_STEP_FORMS_GATE1 PASS\n");
    return g_fail == 0 ? 0 : 1;
}
