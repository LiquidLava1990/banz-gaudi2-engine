// SPDX-License-Identifier: Apache-2.0
// CPU test of the final logits softcap (engine/include/banz/core/sampling/logit_softcap.hpp): cap x tanh(x / cap),
// bit exact no op when off, the greedy pick unchanged, and the kernel arguments of the batched sampler.
//
// Build: g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -Iengine/include engine/tests/test_core_logit_softcap.cpp

#include "../include/banz/core/sampling/logit_softcap.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

using banz::core::LogitSoftcap;

void test_off_is_bit_exact() {
    for (double cap : {0.0, -3.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        const LogitSoftcap c = banz::core::logit_softcap_from(cap);
        CHECK(!c.on(), "cap <= 0 or not finite is off");
        std::vector<float> row = {1.5f, -0.0f, 1e30f, -7.25f};
        const std::vector<float> was = row;
        banz::core::logit_softcap_row(row.data(), row.size(), c);
        CHECK(std::memcmp(row.data(), was.data(), row.size() * sizeof(float)) == 0, "off leaves every bit");
    }
}

void test_values_follow_cap_tanh() {
    const LogitSoftcap c = banz::core::logit_softcap_from(20.0);
    CHECK(c.on() && c.cap == 20.0f, "cap 20 is on");
    for (float x : {0.0f, 1.0f, -5.0f, 19.0f, 200.0f, -1e6f}) {
        const float want = static_cast<float>(20.0 * std::tanh(static_cast<double>(x) / 20.0));
        CHECK(std::fabs(banz::core::logit_softcap(x, c) - want) <= 2e-6f * 20.0f, "cap x tanh(x / cap)");
    }
    CHECK(std::fabs(banz::core::logit_softcap(1e6f, c)) <= 20.0f, "never past the cap");
}

void test_greedy_pick_does_not_change() {
    const LogitSoftcap c = banz::core::logit_softcap_from(20.0);
    std::vector<float> row = {3.0f, 41.0f, -2.0f, 40.5f, 12.0f};
    std::vector<float> capped = row;
    banz::core::logit_softcap_row(capped.data(), capped.size(), c);
    CHECK(banz::core::argmax_row(row.data(), row.size()) == banz::core::argmax_row(capped.data(), capped.size()),
          "tanh keeps the order: the greedy pick is the same");
    CHECK(!banz::core::softcap_changes_greedy_pick(), "the rule the step uses to skip it for greedy rows");
}

void test_kernel_arguments() {
    const banz::core::SoftcapKernelArgs on  = banz::core::softcap_kernel_args(banz::core::logit_softcap_from(20.0));
    const banz::core::SoftcapKernelArgs off = banz::core::softcap_kernel_args(banz::core::logit_softcap_from(0.0));
    CHECK(on.use_softcap == 1 && on.final_softcap == 20.0f && on.inv_softcap == 1.0 / 20.0, "on arguments");
    CHECK(off.use_softcap == 0 && off.final_softcap == 0.0f && off.inv_softcap == 0.0, "off arguments");
}

}  // namespace

int main() {
    test_off_is_bit_exact();
    test_values_follow_cap_tanh();
    test_greedy_pick_does_not_change();
    test_kernel_arguments();
    std::printf("test_core_logit_softcap: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
