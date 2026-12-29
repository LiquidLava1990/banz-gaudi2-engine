// SPDX-License-Identifier: Apache-2.0
// The key gather's faster build (banz/core/attention/key_gather.hpp, BANZ_CORE_KV_UNPACK_FP4_FAST): grid and box, which
// build is tried, and the way back to the plain one. argv[1] = the switch state this run expects (0|1).
#include "banz/core/attention/key_gather.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace att = banz::core::attention;
using banz::core::KernelFile;

int g_checks = 0, g_fails = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fails, std::fprintf(stderr, "FAIL: %s\n", what);
}

void test_shape() {
    bool plain = true, whole = true, covers = true, first = true;
    for (uint32_t rows = 1u; rows <= 4096u; ++rows) {
        plain  = plain && att::gather_grid(rows, 1u) == rows && att::gather_box(rows, 1u, 24u) == (rows + 23u) / 24u;
        const uint32_t grid = att::gather_grid(rows, 4u), box = att::gather_box(rows, 4u, 24u);
        whole  = whole && box % 16u == 0u;
        covers = covers && grid == 4u * rows && (grid + box - 1u) / box <= 24u;
        first  = first && box >= 16u;
    }
    check(plain, "one index point a row keeps today's grid and box");
    check(whole && first, "four points a row: a box holds whole groups of four rows");
    check(covers, "four points a row: 24 cores hold every row");
}

void test_choice() {
    check(!att::fast_gather_for(false, true).named() && !att::fast_gather_for(false, false).named(), "off: no other build");
    check(!att::fast_gather_for(true, false).named(), "on over BF16 pages: no other build");
    const att::GatherBuild b = att::fast_gather_for(true, true);
    check(b.named() && b.vectors == 4u && std::strcmp(b.kernel.name, "core_kv_unpack_fp4_fast") == 0 &&
              std::string(b.kernel.name) + ".o" == b.kernel.file,
          "on over FP4 pages: the fast build, four points a row, never the identity one");
}

void test_load() {
    const KernelFile         plain{"plain", "plain.o"};
    std::vector<std::string> asked;
    std::string              refuse, err;
    const auto load = [&](const KernelFile& k, std::string* why) {
        asked.emplace_back(k.file);
        if (refuse.find(k.file) == std::string::npos) return true;
        if (why != nullptr) *why = "missing";
        return false;
    };
    uint32_t vectors = 9u;
    check(att::load_gather(plain, {}, vectors, load, &err) && vectors == 1u && asked == std::vector<std::string>{"plain.o"},
          "no fast build named: only the plain file is asked for");
    asked.clear();
    check(att::load_gather(plain, att::kKvUnpackFp4Fast, vectors, load, &err) && vectors == 4u && asked.size() == 1u,
          "the fast build loads: four points a row");
    asked.clear(), refuse = "core_kv_unpack_fp4_fast.o";
    check(att::load_gather(plain, att::kKvUnpackFp4Fast, vectors, load, &err) && vectors == 1u && asked.size() == 2u && err.empty(),
          "the fast file is missing: the plain build loads and no error is left");
    refuse += " plain.o";
    check(!att::load_gather(plain, att::kKvUnpackFp4Fast, vectors, load, &err) && vectors == 1u && err == "missing",
          "both missing: the plain build's error comes back");
}

}  // namespace

int main(int argc, char** argv) {
    check(argc == 2 && att::kv_unpack_fp4_fast_on() == (argv[1][0] == '1'), "the switch is on at \"1\" alone");
    test_shape();
    test_choice();
    test_load();
    std::printf("test_core_key_gather: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
