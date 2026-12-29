// Standalone host unit test for BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES env override helper,
// apply_env_exchange_wire_overrides(), and TP4 960 KiB scatter-gather link count transition.
// No card.
#include "banz/core/exchange_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

void set_env_var(const char* name, const char* val) {
    if (val == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, val, 1);
    }
}

void test_parsing() {
    check(!banz::core::parse_exchange_3link_min_bytes(nullptr).has_value(), "nullptr -> nullopt");
    check(!banz::core::parse_exchange_3link_min_bytes("").has_value(), "empty -> nullopt");
    check(!banz::core::parse_exchange_3link_min_bytes("-1").has_value(), "negative -> nullopt");
    check(!banz::core::parse_exchange_3link_min_bytes("+65536").has_value(), "plus sign -> nullopt");
    check(!banz::core::parse_exchange_3link_min_bytes("abc").has_value(), "alpha -> nullopt");
    check(!banz::core::parse_exchange_3link_min_bytes("12x").has_value(), "trailing garbage -> nullopt");
    check(!banz::core::parse_exchange_3link_min_bytes("4294967296").has_value(), "UINT32_MAX+1 -> nullopt");
    check(!banz::core::parse_exchange_3link_min_bytes("99999999999999999999999999").has_value(),
          "huge overflow -> nullopt");
    check(!banz::core::parse_exchange_3link_min_bytes(" 65536").has_value(), "leading space -> nullopt");
    check(!banz::core::parse_exchange_3link_min_bytes("65536 ").has_value(), "trailing space -> nullopt");

    check(banz::core::parse_exchange_3link_min_bytes("0") == std::optional<uint32_t>{0u}, "0 -> 0 (valid)");
    check(banz::core::parse_exchange_3link_min_bytes("1") == std::optional<uint32_t>{1u}, "1 -> 1");
    check(banz::core::parse_exchange_3link_min_bytes("65536") == std::optional<uint32_t>{65536u}, "65536 -> 65536");
    check(banz::core::parse_exchange_3link_min_bytes("131072") == std::optional<uint32_t>{131072u}, "131072 -> 131072");
    check(banz::core::parse_exchange_3link_min_bytes("262144") == std::optional<uint32_t>{262144u}, "262144 -> 262144");
    check(banz::core::parse_exchange_3link_min_bytes("4294967295") == std::optional<uint32_t>{4294967295u},
          "UINT32_MAX -> UINT32_MAX");
}

void test_env_leaves_default_untouched() {
    constexpr const char* kVar = "BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES";
    constexpr const char* kSg  = "BANZ_CORE_EXCHANGE_SG_MIN_BYTES";
    set_env_var(kSg, nullptr);

    const char* bad_vals[] = {nullptr, "", "-1", "abc", "12x", "4294967296", " 65536"};
    for (const char* v : bad_vals) {
        set_env_var(kVar, v);
        check(!banz::core::env_exchange_3link_min_bytes().has_value(),
              std::string("env invalid -> nullopt: ") + (v ? v : "<unset>"));
        banz::core::ExchangeWire wire{};
        wire.single_link_below_bytes = 262144u;
        banz::core::apply_env_exchange_wire_overrides(wire);
        check(wire.single_link_below_bytes == 262144u,
              std::string("wire default preserved for: ") + (v ? v : "<unset>"));
    }

    // Zero is a valid override meaning always use all provisioned links.
    set_env_var(kVar, "0");
    check(banz::core::env_exchange_3link_min_bytes() == std::optional<uint32_t>{0u}, "env 0 -> valid 0");
    banz::core::ExchangeWire wire{};
    wire.single_link_below_bytes = 262144u;
    banz::core::apply_env_exchange_wire_overrides(wire);
    check(wire.single_link_below_bytes == 0u, "env 0 overrides single_link_below_bytes to 0");

    // Combined override check with SG threshold.
    set_env_var(kSg, "1048576");
    set_env_var(kVar, "131072");
    banz::core::ExchangeWire both{};
    banz::core::apply_env_exchange_wire_overrides(both);
    check(both.scatter_gather_min_bytes == 1048576u, "combined override applies SG min bytes");
    check(both.single_link_below_bytes == 131072u, "combined override applies 3-link min bytes");

    set_env_var(kSg, nullptr);
    set_env_var(kVar, nullptr);
}

void test_tp4_960k_sg_link_transition() {
    constexpr const char* kVar  = "BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES";
    constexpr const char* kSg   = "BANZ_CORE_EXCHANGE_SG_MIN_BYTES";
    constexpr uint64_t    k960K = 983040u;  // 960 KiB total BF16 (240 KiB = 245760 B shard on TP4)
    set_env_var(kSg, nullptr);

    banz::core::CardLayout layout{};
    layout.world       = 4u;
    layout.rank        = 0u;
    layout.tensor_ways = 4u;
    layout.expert_ways = 4u;

    // Baseline: single_link_below_bytes = 262144 (256 KiB) puts 245760 B shard on 1 link/peer.
    set_env_var(kVar, nullptr);
    banz::core::ExchangeRequest req_base{};
    req_base.numel                        = k960K / 2u;
    req_base.elem_bytes                   = 2u;
    req_base.group                        = banz::core::ExchangeGroup::kTensor;
    req_base.wire.links_per_peer          = 3u;
    req_base.wire.single_link_below_bytes = 262144u;
    banz::core::apply_env_exchange_wire_overrides(req_base.wire);

    banz::core::ExchangePlan plan_base{};
    std::string err;
    check(banz::core::make_exchange_plan(layout, req_base, plan_base, &err),
          "TP4 960 KiB base plan succeeds: " + err);
    check(plan_base.algo == banz::core::ExchangeAlgo::kScatterGather, "TP4 960 KiB base uses scatter-gather");
    check(plan_base.shards.size() == 4u && plan_base.shards[0].byte_count(2u) == 245760u,
          "TP4 960 KiB shard is 245760 B");
    check(plan_base.links == 1u, "TP4 960 KiB with 262144 threshold uses 1 link/peer");

    // Override: BANZ_CORE_EXCHANGE_3LINK_MIN_BYTES=131072 moves 245760 B shard to 3 links/peer.
    set_env_var(kVar, "131072");
    banz::core::ExchangeRequest req_ovr = req_base;
    banz::core::apply_env_exchange_wire_overrides(req_ovr.wire);
    check(req_ovr.wire.single_link_below_bytes == 131072u, "env 131072 sets single_link_below_bytes");

    banz::core::ExchangePlan plan_ovr{};
    err.clear();
    check(banz::core::make_exchange_plan(layout, req_ovr, plan_ovr, &err),
          "TP4 960 KiB override plan succeeds: " + err);
    check(plan_ovr.algo == banz::core::ExchangeAlgo::kScatterGather, "TP4 960 KiB override uses scatter-gather");
    check(plan_ovr.links == 3u, "TP4 960 KiB with 131072 threshold uses 3 links/peer");

    // Override 0: always all provisioned links even for tiny shard.
    set_env_var(kVar, "0");
    banz::core::ExchangeRequest req_zero = req_base;
    req_zero.numel = 4096u / 2u;  // 4 KiB total, 1 KiB shard
    req_zero.wire.scatter_gather_min_bytes = 0u;
    banz::core::apply_env_exchange_wire_overrides(req_zero.wire);
    banz::core::ExchangePlan plan_zero{};
    err.clear();
    check(banz::core::make_exchange_plan(layout, req_zero, plan_zero, &err),
          "TP4 4 KiB zero-threshold plan succeeds: " + err);
    check(plan_zero.links == 3u, "env 0 forces 3 links/peer even for 1 KiB shard");

    set_env_var(kVar, nullptr);
}

}  // namespace

int main() {
    test_parsing();
    test_env_leaves_default_untouched();
    test_tp4_960k_sg_link_transition();
    std::printf("test_core_exchange_3link_env: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
