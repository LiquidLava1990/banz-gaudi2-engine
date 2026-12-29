// The Qwen4 prompt scratch region's size comes from the parts' own layouts (no fixed number): the grouped MoE's need
// for a typical 4,096 row plan (card 7 12-23: about 1.9 GB in the prompt's SRAM BF16 dequant mode) and the WY GDN's
// need for the same rows. A piece over the region is run as two launches, so each half of the worst plan must fit.
#include "banz_qwen4_p3_helpers.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using banz_moe_mme::BlockScaleMode;
using banz_qwen4_p3::GroupedMoeContext;
using banz_qwen4_p3::WyGdnPrefillContext;

constexpr uint32_t kH = 2048u, kI = 512u, kE = 256u, kK = 8u, kRows = 4096u;
constexpr uint32_t kQkHeads = 16u, kVHeads = 32u, kWyChunk = 64u;
int g_failed = 0;

void expect(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

// What try_run_layer lays out for these routes in the prompt mode (no expert dedup: one dequant copy per bucket).
uint64_t need_for(const int32_t* ids, uint32_t rows) {
    const std::vector<float> w(size_t(rows) * kK, 1.0f / float(kK));
    banz_moe_mme::MoeBucketPlan plan;
    banz_moe_mme::plan_moe_buckets(rows, kK, kE, ids, w.data(), false,
                                   banz_qwen4_p3::grouped_moe_prompt_max_bucket_m(), true, plan);
    banz_qwen4_p3::GroupedMoeScratchShape s;
    s.m_tot     = plan.m_tot;
    s.routes    = uint64_t(rows) * kK;
    s.in_eb     = 2u;
    s.n_act     = static_cast<uint32_t>(plan.buckets.size());
    s.n_deq_exp = s.n_act;
    s.H         = kH;
    s.I_local   = kI;
    s.hbm_deq   = true;
    return banz_qwen4_p3::grouped_moe_scratch_layout(s).total;
}

std::vector<int32_t> round_robin(uint32_t rows, uint32_t spread) {
    std::vector<int32_t> ids(size_t(rows) * kK);
    for (size_t r = 0; r < ids.size(); ++r) ids[r] = static_cast<int32_t>(r % spread);
    return ids;
}

std::vector<int32_t> random_routes(uint32_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> ids;
    std::vector<int32_t> all(kE);
    for (uint32_t t = 0; t < rows; ++t) {
        for (uint32_t e = 0; e < kE; ++e) all[e] = static_cast<int32_t>(e);
        std::shuffle(all.begin(), all.end(), rng);
        ids.insert(ids.end(), all.begin(), all.begin() + kK);
    }
    return ids;
}

uint64_t region_bytes() {
    const uint64_t moe = GroupedMoeContext::typical_scratch_bytes(
        kRows, kK, kE, kH, kI, {BlockScaleMode::kSramBf16Dequant, BlockScaleMode::kPerNBlock128Fp8});
    const uint64_t wy = WyGdnPrefillContext::max_scratch_bytes(kRows, kQkHeads, kVHeads, kWyChunk);
    return std::max(moe, wy);
}

void check_size_from_plan() {
    const uint64_t moe = GroupedMoeContext::typical_scratch_bytes(
        kRows, kK, kE, kH, kI, {BlockScaleMode::kSramBf16Dequant, BlockScaleMode::kPerNBlock128Fp8});
    const uint64_t wy = WyGdnPrefillContext::max_scratch_bytes(kRows, kQkHeads, kVHeads, kWyChunk);
    std::printf("grouped MoE typical %.2f MiB, WY GDN %.2f MiB\n", double(moe) / 1048576.0, double(wy) / 1048576.0);
    expect(moe >= 1800000000u && moe <= 2050000000u, "size: a typical 4,096 row plan needs about 1.9 GB");
    expect(wy > 0u && wy < moe, "size: the WY GDN's 4,096 row need fits inside the region");
    const uint64_t pernblk = GroupedMoeContext::typical_scratch_bytes(kRows, kK, kE, kH, kI,
                                                                      {BlockScaleMode::kPerNBlock128Fp8});
    expect(pernblk > 0u && pernblk < moe / 3u, "size: it follows the plan's mode (no dequant copies, far smaller)");
}

void check_one_split_is_enough(const char* name, const std::vector<int32_t>& ids, uint32_t rows) {
    const uint64_t region = region_bytes();
    const uint32_t half = rows / 2u;
    const uint64_t whole = need_for(ids.data(), rows);
    const uint64_t a = need_for(ids.data(), half);
    const uint64_t b = need_for(ids.data() + size_t(half) * kK, rows - half);
    expect(a <= region && b <= region, std::string(name) + ": whole " + std::to_string(whole) + ", halves " +
                                           std::to_string(a) + " and " + std::to_string(b) + " <= region " +
                                           std::to_string(region));
}

void check_moe_rows_knob() {
    unsetenv("BANZ_PROMPT_SCRATCH_MOE_ROWS");
    expect(banz_qwen4_p3::prompt_scratch_moe_rows(4096u) == 4096u, "rows knob: unset sizes for max_m");
    setenv("BANZ_PROMPT_SCRATCH_MOE_ROWS", "1024", 1);
    expect(banz_qwen4_p3::prompt_scratch_moe_rows(4096u) == 1024u, "rows knob: 1024 sizes the MoE share for 1024 rows");
    for (const char* bad : {"64", "8192", "12x", "abc"}) {
        setenv("BANZ_PROMPT_SCRATCH_MOE_ROWS", bad, 1);
        expect(banz_qwen4_p3::prompt_scratch_moe_rows(4096u) == 4096u,
               std::string("rows knob: '") + bad + "' is ignored (max_m)");
    }
    unsetenv("BANZ_PROMPT_SCRATCH_MOE_ROWS");
}

}  // namespace

int main() {
    check_moe_rows_knob();
    check_size_from_plan();
    check_one_split_is_enough("4,096 rows, 129 routes on 254 experts", round_robin(kRows, 254u), kRows);
    check_one_split_is_enough("4,096 rows, 8 hot experts take every route", round_robin(kRows, 8u), kRows);
    check_one_split_is_enough("4,096 rows, random", random_routes(kRows, 7u), kRows);
    check_one_split_is_enough("3,944 rows, random", random_routes(3944u, 11u), 3944u);
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
