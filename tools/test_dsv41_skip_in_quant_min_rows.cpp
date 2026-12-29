// SPDX-License-Identifier: Apache-2.0
// test_dsv41_skip_in_quant_min_rows: the one row plan must be able to keep plain input quant. On the card (speed4
// onerow lane, 12-22) skip_in_quant paths (a) oa, (b) mhc_pre and (d) q_norm gave garbage at rows=1 only;
// BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT=0 fixed it. BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT_MIN_ROWS=2 turns those paths off
// on the one row plan alone, so live buckets keep them. Default 1 keeps today's plans. No card.

#include "banz_dsv41_dense_fp8.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

namespace dw = banz::dsv41;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

void check_rule() {
    check(dw::skip_in_quant_paths_for_rows(true, 1u, 1u), "default min 1: the one row plan keeps the paths (today)");
    check(!dw::skip_in_quant_paths_for_rows(true, 1u, 2u), "min 2: the one row plan drops the paths");
    for (const uint32_t rows : {5u, 6u, 8u, 24u, 48u, 64u}) {
        check(dw::skip_in_quant_paths_for_rows(true, rows, 2u),
              "min 2: live bucket " + std::to_string(rows) + " keeps the paths");
    }
    check(!dw::skip_in_quant_paths_for_rows(false, 8u, 1u), "SKIP_IN_QUANT=0 still turns the paths off everywhere");
}

} // namespace

int main() {
    if (setenv("BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT_MIN_ROWS", "2", 1) != 0) {
        std::printf("FAIL setenv\n");
        return 1;
    }
    check_rule();
    check(dw::dense_fp8_skip_in_quant_min_rows() == 2u, "env BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT_MIN_ROWS=2 is read");
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
