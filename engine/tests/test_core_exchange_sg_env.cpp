// SPDX-License-Identifier: Apache-2.0
// Standalone host unit test for BANZ_CORE_EXCHANGE_SG_MIN_BYTES env override helper,
// calibrated_tp4_sg_min_bytes(), and default-preserving exchange_cost() behavior.
#include "banz/core/exchange_cost.hpp"
#include "banz/core/exchange_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

void set_env_var(const char* name, const char* value) {
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
}

void test_calibrated_threshold() {
    constexpr uint64_t kCal = banz::core::calibrated_tp4_sg_min_bytes();
    static_assert(kCal == 1048576u, "TP4 SG calibrated crossover must be 1 MiB (1048576 B)");
    check(kCal == 1048576u, "calibrated_tp4_sg_min_bytes() returns 1048576u (1 MiB)");

    // Default ExchangeWire threshold remains 256 KiB unchanged.
    const banz::core::ExchangeWire default_wire{};
    check(default_wire.scatter_gather_min_bytes == 262144u,
          "default ExchangeWire scatter_gather_min_bytes remains 262144u");
}

void test_env_parsing() {
    constexpr const char* kVar = "BANZ_CORE_EXCHANGE_SG_MIN_BYTES";

    // Unset -> 0
    set_env_var(kVar, nullptr);
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "unset env returns 0");

    // Empty -> 0
    set_env_var(kVar, "");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "empty env returns 0");

    // Zero -> 0
    set_env_var(kVar, "0");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "0 returns 0");
    set_env_var(kVar, "000");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "000 returns 0");

    // Negative -> 0
    set_env_var(kVar, "-1");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "-1 returns 0");
    set_env_var(kVar, "-1048576");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "-1048576 returns 0");

    // Signed positive, whitespace, non-numeric, suffix, overflow -> 0
    set_env_var(kVar, "+1048576");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "+1048576 returns 0");
    set_env_var(kVar, " 1048576");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "leading space returns 0");
    set_env_var(kVar, "1048576 ");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "trailing space returns 0");
    set_env_var(kVar, "abc");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "abc returns 0");
    set_env_var(kVar, "1024k");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "1024k returns 0");
    set_env_var(kVar, "999999999999999999999999999999");
    check(banz::core::exchange_sg_min_bytes_from_env() == 0u, "overflow returns 0");

    // Valid overrides
    set_env_var(kVar, "524288");
    check(banz::core::exchange_sg_min_bytes_from_env() == 524288u, "524288 parses to 524288u");
    set_env_var(kVar, "1048576");
    check(banz::core::exchange_sg_min_bytes_from_env() == 1048576u, "1048576 parses to 1048576u");

    // Pure parser check for nullptr
    check(banz::core::parse_exchange_sg_min_bytes(nullptr) == 0u, "nullptr returns 0");

    set_env_var(kVar, nullptr);
}

void test_exchange_cost_default_and_override() {
    constexpr const char* kVar = "BANZ_CORE_EXCHANGE_SG_MIN_BYTES";
    constexpr uint64_t k512K = 524288u;
    constexpr uint64_t k960K = 983040u;
    constexpr uint64_t k1M   = 1048576u;

    // Unset env: default behavior byte-exact unchanged (256 KiB crossover on TP4).
    set_env_var(kVar, nullptr);
    const banz::core::ExchangeCost c512_def = banz::core::exchange_cost(
        k512K, 4u, banz::core::ExchangeForm::kInChain, banz::core::ExchangeAlgo::kNone);
    check(c512_def.algo == banz::core::ExchangeAlgo::kScatterGather,
          "unset env: 512 KiB TP4 selects scatter-gather");
    const double us512_def = banz::core::exchange_cost_us(k512K, 4u, banz::core::ExchangeForm::kInChain);
    check(std::fabs(us512_def - c512_def.total_us()) < 1e-12,
          "unset env: exchange_cost_us matches default exchange_cost");

    // Invalid env: still preserves exact default behavior.
    set_env_var(kVar, "-5");
    check(std::fabs(banz::core::exchange_cost_us(k512K, 4u, banz::core::ExchangeForm::kInChain) - us512_def) < 1e-12,
          "invalid env (-5): exchange_cost_us matches default");
    set_env_var(kVar, "0");
    check(std::fabs(banz::core::exchange_cost_us(k512K, 4u, banz::core::ExchangeForm::kInChain) - us512_def) < 1e-12,
          "invalid env (0): exchange_cost_us matches default");
    set_env_var(kVar, "bogus");
    check(std::fabs(banz::core::exchange_cost_us(k512K, 4u, banz::core::ExchangeForm::kInChain) - us512_def) < 1e-12,
          "invalid env (bogus): exchange_cost_us matches default");

    // Explicit env override at calibrated 1 MiB threshold.
    set_env_var(kVar, "1048576");
    const banz::core::ExchangeCost c960_one = banz::core::exchange_cost(
        k960K, 4u, banz::core::ExchangeForm::kInChain, banz::core::ExchangeAlgo::kOneHop);
    const banz::core::ExchangeCost c1m_sg = banz::core::exchange_cost(
        k1M, 4u, banz::core::ExchangeForm::kInChain, banz::core::ExchangeAlgo::kScatterGather);
    check(std::fabs(banz::core::exchange_cost_us(k960K, 4u, banz::core::ExchangeForm::kInChain) -
                    c960_one.total_us()) < 1e-12,
          "env 1048576: 960 KiB TP4 uses one hop");
    check(std::fabs(banz::core::exchange_cost_us(k1M, 4u, banz::core::ExchangeForm::kInChain) -
                    c1m_sg.total_us()) < 1e-12,
          "env 1048576: 1 MiB TP4 uses scatter-gather");

    // Explicit ExchangeWire passed to exchange_cost() is never silently overridden by env.
    const banz::core::ExchangeWire explicit_wire{};
    const banz::core::ExchangeCost c512_explicit = banz::core::exchange_cost(
        k512K, 4u, banz::core::ExchangeForm::kInChain, banz::core::ExchangeAlgo::kNone, explicit_wire);
    check(c512_explicit.algo == banz::core::ExchangeAlgo::kScatterGather,
          "explicit ExchangeWire to exchange_cost() stays pure regardless of env");

    set_env_var(kVar, nullptr);
}

}  // namespace

int main() {
    test_calibrated_threshold();
    test_env_parsing();
    test_exchange_cost_default_and_override();
    std::printf("test_core_exchange_sg_env: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
