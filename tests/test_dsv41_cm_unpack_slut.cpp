// CPU unit test for the scaled-LUT CompactMoE unpack flag (`BANZ_DSV41_CM_UNPACK_SLUT`).
//
// The flag swaps `banz_dsv4_mxfp4_unpack_sram_f8_fast_swz` for `banz_dsv4_mxfp4_unpack_sram_f8_slut` (same
// ABI and output bytes, proved in the TPC simulator) and only when the fast SWZ unpack is the choice.
// Flag off must pick exactly today's kernel. CTest runs the binary once per environment:
// argv[1] = expected flag state (0|1).

#include "banz_dsv41_fp8_mme.hpp"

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

bool same(const char* a, const char* b) {
    return std::strcmp(a, b) == 0;
}

void test_choice_table() {
    using namespace banz::dsv41;
    for (const bool slut : {false, true}) {
        const std::string tag = slut ? "slut on: " : "slut off: ";
        const Fp8UnpackKernelChoice lin = choose_fp8_unpack_kernel(true, false, slut);
        check(same(lin.file, kDsv41Fp8UnpackFastKernelFile) && same(lin.name, kDsv41Fp8UnpackFastKernelName),
              tag + "fast linear keeps its kernel");
        const Fp8UnpackKernelChoice lin_swz = choose_fp8_unpack_kernel(true, true, slut);
        check(same(lin_swz.file, kDsv41Fp8UnpackFastKernelFile), tag + "fast linear wins over fast SWZ");
        const Fp8UnpackKernelChoice pc = choose_fp8_unpack_kernel(false, false, slut);
        check(same(pc.file, kDsv41Fp8UnpackKernelFile) && same(pc.name, kDsv41Fp8UnpackKernelName),
              tag + "per-channel kernel unchanged");
    }
    const Fp8UnpackKernelChoice swz = choose_fp8_unpack_kernel(false, true, false);
    check(same(swz.file, kDsv41Fp8UnpackFastSwzKernelFile) && same(swz.name, kDsv41Fp8UnpackFastSwzKernelName),
          "slut off: fast SWZ is today's kernel");
    const Fp8UnpackKernelChoice slut = choose_fp8_unpack_kernel(false, true, true);
    check(same(slut.file, kDsv41Fp8UnpackSlutKernelFile) && same(slut.name, kDsv41Fp8UnpackSlutKernelName),
          "slut on: fast SWZ becomes the scaled-LUT kernel");
    check(same(kDsv41Fp8UnpackSlutKernelFile, "banz_dsv4_mxfp4_unpack_sram_f8_slut.o"), "slut file name");
}

void test_parse() {
    using banz::dsv41::parse_cm_unpack_slut;
    check(!parse_cm_unpack_slut(nullptr) && !parse_cm_unpack_slut("") && !parse_cm_unpack_slut("0") &&
              !parse_cm_unpack_slut("2") && !parse_cm_unpack_slut("yes"),
          "only \"1\" turns the flag on");
    check(parse_cm_unpack_slut("1"), "\"1\" turns the flag on");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "0") != 0 && std::strcmp(argv[1], "1") != 0)) {
        std::fprintf(stderr, "usage: %s <expected flag state 0|1>\n", argv[0]);
        return 2;
    }
    test_choice_table();
    test_parse();
    check(banz::dsv41::cm_unpack_slut_on() == (argv[1][0] == '1'), "env flag read as expected");
    std::printf("test_dsv41_cm_unpack_slut (expect %s): %d checks, %d failures\n", argv[1], g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
