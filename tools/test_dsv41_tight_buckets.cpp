// SPDX-License-Identifier: Apache-2.0
// CTest dsv41_tight_buckets: the runner's launch sizes with BANZ_CORE_TIGHT_STEP_BUCKETS under the bucket list a release
// sets, and that no launch leaves the direct decode for a finer size. No card. A dry run of the runner with the same
// settings (cmake/core_tight_host_pipe.cmake) plans every finer size.
#include "banz_dsv41_session.hpp"
#include "../engine/tests/again.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace ss = banz::dsv41::session;

int g_fails = 0;

void check(bool ok, const std::string& what) {
    if (!ok) ++g_fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

int sizes() {
    for (const uint32_t b : ss::row_buckets()) std::printf("%u ", b);
    std::printf("|");
    for (const uint32_t n : {1u, 6u, 11u, 14u, 18u, 20u, 28u, 35u, 40u, 42u, 48u}) std::printf(" %u", ss::bucket_for(n, 0u));
    std::printf("\n");
    return 0;
}

std::string with(const char* tight, const char* direct, const char* most, const char* mme_min = "") {
    return again::run("sizes", {{"BANZ_DSV41_BUCKETS", "1,6,8,16,24,32,48,64,72,96,128,256,512,1024,2048"},
                                {"BANZ_CORE_TIGHT_STEP_BUCKETS", tight}, {"BANZ_DSV41_DIRECT_DECODE", direct},
                                {"BANZ_DSV41_DIRECT_DECODE_MAX_ROWS", most},
                                {"BANZ_DSV41_MME_ATTN_MIN_ROWS", mme_min}}).text;
}

}  // namespace

int main(int argc, char**) {
    if (argc > 1) return sizes();
    const std::string off = with("0", "1", "6");
    check(off == "1 6 8 16 24 32 48 64 72 96 128 256 512 1024 2048 | 1 6 16 16 24 24 32 48 48 48 48\n", "off: the list as it is: " + off);
    const std::string on = with("1", "1", "6");
    check(on == "1 6 8 12 16 20 24 28 32 36 40 44 48 56 64 72 80 96 128 256 512 1024 2048 | 1 6 12 16 20 20 28 36 40 44 48\n",
          "on, direct decode to 6 rows: " + on);
    const std::string wide = with("1", "1", "96");
    check(wide.find("| 1 6 12 16 24 24 28 48 48 48 48\n") != std::string::npos, "direct decode to 96 rows keeps its launches: " + wide);
    check(with("1", "0", "96") == on, "without direct decode nothing is kept back");

    // DeepSeek MME attention min-rows guard: never add finer rungs below BANZ_DSV41_MME_ATTN_MIN_ROWS.
    const std::string mme16 = with("1", "1", "6", "16");
    check(mme16.find(" 12 ") == std::string::npos && mme16.find("| 1 6 16 16 20 20 28 36 40 44 48\n") != std::string::npos,
          "MME min rows 16 excludes bucket 12: " + mme16);
    const std::string mme24 = with("1", "1", "6", "24");
    check(mme24.find(" 20 ") == std::string::npos &&
          mme24.find("| 1 6 12 16 24 24 28 36 40 44 48\n") != std::string::npos,
          "MME min rows 24 excludes bucket 20: " + mme24);

    // HBM headroom cap: stop adding finer buckets when free hbm_shared headroom is tight.
    const uint64_t MiB = 1024ULL * 1024ULL;
    check(ss::tight_extra_cap_for_hbm(64ULL * MiB) == 0u, "64 MiB free adds zero extra buckets");
    check(ss::tight_extra_cap_for_hbm(96ULL * MiB) == 2u, "96 MiB free adds at most 2 extra buckets");
    check(ss::tight_extra_cap_for_hbm(128ULL * MiB) == 4u, "128 MiB free adds at most 4 extra buckets");
    check(ss::tight_extra_cap_for_hbm(512ULL * MiB) == ::banz::core::tight::kMostExtra, "large pool capped at kMostExtra");
    return g_fails == 0 ? 0 : 1;
}
