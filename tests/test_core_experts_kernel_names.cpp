// Host test of the core expert kernel names (banz/core/experts/kernel_names.hpp): the expert loop looks its kernels
// and op prefixes up through names the model registers; the DeepSeek side registers the names the loop used to spell
// out itself; unregistered names find nothing and match nothing.
#include "banz/core/experts/kernel_names.hpp"
#include "banz_dsv41_experts.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

namespace ex = banz::core::experts;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

bool same(const char* got, const char* want) { return got != nullptr && std::strcmp(got, want) == 0; }

void test_model_names() {
    const ex::ExpertKernelNames& n = ex::expert_kernel_names();
    check(n.ready(), "the model registers every name before main");
    check(same(n.unpack_main, banz::dsv41::kDsv41Fp8UnpackKernelName), "unpack_main is the FP8 unpack kernel");
    check(same(n.unpack_permuted, "banz_dsv4_mxfp4_unpack_sram_f8_a2"), "unpack_permuted is the A2 unpack");
    check(same(n.swiglu, "banz_dsv4_swiglu_q32_bf16"), "swiglu kernel name");
    check(same(n.up_op_prefix, "dsv4_moe_up/") && same(n.down_op_prefix, "dsv4_moe_down/"), "op prefixes");
    check(ex::op_has_prefix("dsv4_moe_up/w13", n.up_op_prefix), "an up op matches the up prefix");
    check(!ex::op_has_prefix("dsv4_moe_down/w2", n.up_op_prefix), "a down op does not match the up prefix");
}

void test_unregistered() {
    const ex::ExpertKernelNames saved = ex::expert_kernel_names();
    ex::register_expert_kernel_names(ex::ExpertKernelNames{});
    const ex::ExpertKernelNames& n = ex::expert_kernel_names();
    check(!n.ready(), "an empty set is not ready");
    check(!ex::op_has_prefix("anything", n.up_op_prefix), "an empty prefix matches nothing");
    check(!ex::op_has_prefix("x", nullptr), "a null prefix matches nothing");
    check(n.swiglu != nullptr && *n.swiglu == '\0', "an unregistered name is empty, never null");
    ex::register_expert_kernel_names(saved);
}

}  // namespace

int main() {
    test_model_names();
    test_unregistered();
    std::printf("test_core_experts_kernel_names: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
