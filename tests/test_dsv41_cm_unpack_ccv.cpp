// CPU unit test for the vector code read form of the scaled-LUT CompactMoE unpack (`BANZ_DSV41_CM_UNPACK_CCV`).
//
// The switch swaps `banz_dsv4_mxfp4_unpack_sram_f8_slut` for `banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv` (the same
// source with SLUT_CC_VEC=1: same ABI and output bytes, the unpack of ds3e's kernel folder), and only where the slut
// kernel is the choice. Off, every table loads exactly what it loads today. CTest runs the binary once per pair of
// switch values: argv[1] = expected ccv state, argv[2] = expected slut state (0|1).
//   1. Choice: only the slut choice changes; fast linear, per channel and fast SWZ stay.
//   2. CompactMoE's table (the hook point): the files it asks for, in order, when every load fails, when only the
//      ccv ELF fails, and when the first load works; the loaded unpack is marked.
//   3. Direct Decode's and the drafter's direct tables (no unpack slot) keep today's kernel with the switch on.

#include "banz_dsv41_fp8_mme.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace dw = banz::dsv41;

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

// Records each file asked for; fails every load, or only the files named in `refuse`.
struct FakeLoad {
    std::vector<std::string> files;
    bool                     ok = false;
    std::vector<std::string> refuse;
    bool operator()(const char*, const char* file, dw::RoceFp32Kernel&, bool& borrowed, uint64_t& va, uint64_t& hash,
                    bool& small_vlm) {
        files.emplace_back(file);
        bool loads = ok;
        for (const std::string& r : refuse) loads = loads && r != file;
        borrowed  = true;
        va        = loads ? 0x7000ULL : 0ULL;
        hash      = 1ULL;
        small_vlm = false;
        return loads;
    }
};

void test_choice() {
    const dw::Fp8UnpackKernelChoice slut = dw::choose_fp8_unpack_kernel(false, true, true);
    const dw::Fp8UnpackKernelChoice ccv  = dw::with_unpack_ccv(slut, true);
    check(same(ccv.file, dw::kDsv41Fp8UnpackCcvKernelFile) && same(ccv.name, dw::kDsv41Fp8UnpackCcvKernelName),
          "ccv on: the slut choice becomes the vector code read ELF");
    check(same(dw::kDsv41Fp8UnpackCcvKernelFile, "banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv.o") &&
              same(dw::kDsv41Fp8UnpackCcvKernelName, "banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv"),
          "ccv file and kernel name");
    check(same(dw::with_unpack_ccv(slut, false).file, dw::kDsv41Fp8UnpackSlutKernelFile), "ccv off: slut stays");
    for (const bool lin : {false, true}) {
        for (const bool swz : {false, true}) {
            const dw::Fp8UnpackKernelChoice other = dw::choose_fp8_unpack_kernel(lin, swz, false);
            check(same(dw::with_unpack_ccv(other, true).file, other.file),
                  std::string("ccv on: a non-slut choice stays (lin ") + (lin ? "1" : "0") + ", swz " +
                      (swz ? "1" : "0") + ")");
        }
    }
}

// The files CompactMoE's table asks for in order when every load fails, for the switch values of this run.
std::vector<std::string> expected_order(bool ccv, bool slut) {
    std::vector<std::string> order;
    if (ccv && slut) order.emplace_back(dw::kDsv41Fp8UnpackCcvKernelFile);
    if (slut) order.emplace_back(dw::kDsv41Fp8UnpackSlutKernelFile);
    order.emplace_back(dw::kDsv41Fp8UnpackFastSwzKernelFile);
    return order;
}

void test_compact_moe_table(bool ccv, bool slut) {
    dw::MoeChanScaleTable t{dw::ChanScaleReader::kCompactMoe};
    t.prefer_fast_swz_unpack = true;
    std::string err;
    FakeLoad    fail{};
    check(!t.load_unpack_kernel(fail, &err), "every load fails: the table does not load");
    check(fail.files == expected_order(ccv, slut), "every load fails: the order is ccv, slut, fast SWZ (as switched)");

    FakeLoad no_ccv{};
    no_ccv.ok     = true;
    no_ccv.refuse = {dw::kDsv41Fp8UnpackCcvKernelFile};
    check(t.load_unpack_kernel(no_ccv, &err), "only the ccv ELF fails: the table loads");
    check(same(no_ccv.files.back().c_str(), slut ? dw::kDsv41Fp8UnpackSlutKernelFile
                                                 : dw::kDsv41Fp8UnpackFastSwzKernelFile),
          "only the ccv ELF fails: the slut ELF (or today's) is loaded");
    check(!t.unpack_is_ccv, "a fallback is not marked ccv");

    FakeLoad ok{};
    ok.ok = true;
    check(t.load_unpack_kernel(ok, &err) && ok.files.size() == 1u, "first load works: one file asked");
    check(t.unpack_is_ccv == (ccv && slut), "the loaded unpack is marked ccv only when it is the ccv ELF");
    check(ok.files[0] == expected_order(ccv, slut)[0], "first load works: the switched choice");
}

void test_direct_tables(bool ccv) {
    const dw::Fp8UnpackKernelChoice live = dw::choose_fp8_unpack_kernel(false, false, false);
    dw::MoeChanScaleTable table{};
    FakeLoad load{};
    load.ok = true;
    std::string err;
    check(table.load_unpack_kernel(load, &err), "direct table: its unpack loads");
    check(load.files.size() == 1u && load.files[0] == live.file && !table.unpack_is_ccv,
          std::string("direct table: today's per channel unpack, ccv ") + (ccv ? "on" : "off"));
}

bool flag_arg(const char* a) {
    return a != nullptr && (std::strcmp(a, "0") == 0 || std::strcmp(a, "1") == 0);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || !flag_arg(argv[1]) || !flag_arg(argv[2])) {
        std::fprintf(stderr, "usage: %s <expected ccv 0|1> <expected slut 0|1>\n", argv[0]);
        return 2;
    }
    const bool ccv  = argv[1][0] == '1';
    const bool slut = argv[2][0] == '1';
    check(dw::cm_unpack_ccv_on() == ccv, "ccv switch read from the environment");
    check(dw::cm_unpack_slut_on() == slut, "slut switch read from the environment");
    test_choice();
    test_compact_moe_table(ccv, slut);
    test_direct_tables(ccv);
    std::printf("test_dsv41_cm_unpack_ccv (ccv %s, slut %s): %d checks, %d failures\n", argv[1], argv[2], g_checks,
                g_fails);
    return g_fails == 0 ? 0 : 1;
}
