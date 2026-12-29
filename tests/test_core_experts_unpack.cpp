// Host test of the core expert unpack interface (banz/core/experts/unpack_kernel.hpp): the core names what it needs
// (one matrix to FP8, the w1 and w3 pair), the model side supplies the kernel form. The swizzle form the DeepSeek code
// registers must give the same launch, field by field, as the FP8 unpack builders it wraps, so the card bytes stay.
#include "banz/core/experts/unpack_kernel.hpp"
#include "banz_dsv41_experts.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>

namespace {

namespace ex  = banz::core::experts;
namespace dsv = banz::dsv41;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

bool same_launch(const ::ge::TpcLaunchParams& a, const ::ge::TpcLaunchParams& b) {
    static_assert(std::is_trivially_copyable_v<::ge::BlockTpcTensor>, "tensor descriptors compare as bytes");
    return a.kernel_text_hbm_va == b.kernel_text_hbm_va && a.code_hash == b.code_hash && a.small_vlm == b.small_vlm &&
           a.srfs == b.srfs && std::memcmp(a.base_cord, b.base_cord, sizeof(a.base_cord)) == 0 &&
           std::memcmp(a.grid_size, b.grid_size, sizeof(a.grid_size)) == 0 &&
           std::memcmp(a.box_size, b.box_size, sizeof(a.box_size)) == 0 &&
           a.wr_rate_limit_rst_token == b.wr_rate_limit_rst_token &&
           a.rd_rate_limit_rst_token == b.rd_rate_limit_rst_token && a.tensors.size() == b.tensors.size() &&
           (a.tensors.empty() ||
            std::memcmp(a.tensors.data(), b.tensors.data(), a.tensors.size() * sizeof(a.tensors[0])) == 0);
}

void test_registered() {
    const ex::UnpackKernelForm& form = ex::unpack_kernel_form();
    check(form.ready(), "the model side registers an unpack kernel form before main");
    check(form.trans_b, "the swizzle form writes [C][K]: matrix jobs read it with trans_b 1");
    check(form.name != nullptr && std::strlen(form.name) > 0u, "the form has a name for refusals");
    check(!ex::UnpackKernelForm{}.ready(), "an empty form is not ready");
}

void test_one(uint32_t k, uint32_t n, bool swz) {
    const ex::UnpackKernelRef kern{0x7000ULL, 0xabcdULL, true};
    const ex::UnpackSource    src{0x10000ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, swz};
    const ::ge::TpcLaunchParams got  = ex::unpack_one(kern, src, 0x50000ULL, k, n);
    const ::ge::TpcLaunchParams want = dsv::make_fp8_unpack_sram_params(0x7000ULL, 0xabcdULL, true, 0x10000ULL,
                                                                        0x20000ULL, 0x50000ULL, 0x30000ULL,
                                                                        0x40000ULL, k, n, swz);
    check(same_launch(got, want), "one matrix " + std::to_string(k) + " x " + std::to_string(n) +
                                      (swz ? " swizzled" : " linear") + ": same launch as the builder");
}

void test_pair(uint32_t k, uint32_t n) {
    const ex::UnpackKernelRef kern{0x7100ULL, 0x1234ULL, false};
    const ex::UnpackSource    w1{0x11000ULL, 0x21000ULL, 0x31000ULL, 0x41000ULL, true};
    const ex::UnpackSource    w3{0x12000ULL, 0x22000ULL, 0x32000ULL, 0x42000ULL, true};
    const ::ge::TpcLaunchParams got  = ex::unpack_pair(kern, w1, 0x51000ULL, w3, 0x52000ULL, k, n);
    const ::ge::TpcLaunchParams want = dsv::make_fp8_unpack_sram_dual_w13_params(
        0x7100ULL, 0x1234ULL, false, 0x11000ULL, 0x21000ULL, 0x51000ULL, 0x31000ULL, 0x41000ULL, 0x12000ULL,
        0x22000ULL, 0x52000ULL, 0x32000ULL, k, n);
    check(same_launch(got, want), "pair " + std::to_string(k) + " x " + std::to_string(n) + ": same launch");
}

}  // namespace

int main() {
    test_registered();
    for (const uint32_t k : {512u, 2048u, 4096u}) {
        for (const uint32_t n : {256u, 576u, 1024u, 2304u}) {
            test_one(k, n, true);
            test_one(k, n, false);
            test_pair(k, n);
        }
    }
    std::printf("test_core_experts_unpack: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
