// CPU unit test for the CompactMoE fused mid body flag (`BANZ_DSV41_CM_MID_AHEAD`).
//
// The flag picks the ELF of the fused mid launches (mode 6 of banz_moe_mme_ops_bf16): 1 = loads one trip
// ahead, 2 = the card proof's control. Off, an unknown value, or a body ELF that did not load must keep the live
// kernel. CTest runs the binary once per environment: argv[1] = expected body (0|1|2).

#include "banz/core/experts/mid_body.hpp"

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

bool same_ref(const banz::core::experts::CmMidKernelRef& a, const banz::core::experts::CmMidKernelRef& b) {
    return a.va == b.va && a.hash == b.hash && a.small_vlm == b.small_vlm;
}

void test_parse() {
    using banz::core::experts::CmMidBody;
    using banz::core::experts::parse_cm_mid_ahead;
    for (const char* off : {static_cast<const char*>(nullptr), "", "0", "3", "11", "yes", " 1"}) {
        check(parse_cm_mid_ahead(off) == CmMidBody::kLive,
              std::string("live body for value '") + (off != nullptr ? off : "(unset)") + "'");
    }
    check(parse_cm_mid_ahead("1") == CmMidBody::kAhead, "\"1\" picks the ahead body");
    check(parse_cm_mid_ahead("2") == CmMidBody::kInline, "\"2\" picks the control body");
}

void test_files() {
    using banz::core::experts::CmMidBody;
    using banz::core::experts::cm_mid_kernel_file;
    check(cm_mid_kernel_file(CmMidBody::kLive) == nullptr, "live body loads no extra ELF");
    const char* ahead = cm_mid_kernel_file(CmMidBody::kAhead);
    const char* ctrl  = cm_mid_kernel_file(CmMidBody::kInline);
    check(ahead != nullptr && std::strcmp(ahead, "banz_dsv41_cm_mid_ahead_bf16.o") == 0, "ahead ELF file name");
    check(ctrl != nullptr && std::strcmp(ctrl, "banz_dsv41_cm_mid_inline_bf16.o") == 0, "control ELF file name");
}

void test_pick() {
    using banz::core::experts::CmMidKernelRef;
    using banz::core::experts::pick_fused_mid_kernel;
    const CmMidKernelRef live{0x1000ULL, 0xabcULL, false};
    const CmMidKernelRef body{0x2000ULL, 0xdefULL, true};
    const CmMidKernelRef none{};
    check(same_ref(pick_fused_mid_kernel(live, none), live), "no body ELF keeps the live kernel");
    check(same_ref(pick_fused_mid_kernel(live, body), body), "a loaded body ELF runs the fused mid");
    const CmMidKernelRef no_va{0ULL, 0x77ULL, true};
    check(same_ref(pick_fused_mid_kernel(live, no_va), live), "a body without a device address is not used");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 || std::strlen(argv[1]) != 1 || argv[1][0] < '0' || argv[1][0] > '2') {
        std::fprintf(stderr, "usage: %s <expected body 0|1|2>\n", argv[0]);
        return 2;
    }
    test_parse();
    test_files();
    test_pick();
    const auto want = static_cast<banz::core::experts::CmMidBody>(argv[1][0] - '0');
    check(banz::core::experts::cm_mid_body() == want, "env flag read as expected");
    std::printf("test_dsv41_cm_mid_ahead (expect %s): %d checks, %d failures\n", argv[1], g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
