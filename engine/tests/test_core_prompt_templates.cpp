// Host test of the expert template bank through the core lookup rule (banz/core/mme_template_find.hpp), lane q4prompt
// 12-24. Card session q4b1 (12-24 5:09 PM, 4 cards) read every 2,048 row prompt piece's experts on the vector units:
//   [P3-MOE-MME] ... mme_grouped_moe_prefill: missing gate_up MME template M=128
// The bank read only the pack cache. Now it takes a cached template first and builds a missing one natively only when
// its owner turned the core rule on; off keeps the old refusal, so callers that do not turn it on keep every path.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>

#include "banz/core/experts/mme_dispatch.hpp"
namespace {
int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    if (g_failed <= 20) std::printf("FAIL %s\n", what.c_str());
}

ge::MmeShapeKey moe_key(uint32_t m, uint32_t k, uint32_t n, uint8_t trans_b) {
    return ge::MmeShapeKey{m, k, n, ge::MmeDType::BF16, 0u, trans_b, ge::MmeDType::BF16, 1u};
}

void put(ge::MmeDescriptorCache& c, const ge::MmeShapeKey& key, uint32_t mark) {
    ge::MmeDescriptorTemplate t{};
    t.key           = key;
    t.a_addr_lo_idx = static_cast<uint16_t>(mark);  // tells a cached template from a built one
    c.insert(t);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void part1_bank() {
    ge::MmeDescriptorCache cache;
    const ge::MmeShapeKey  held = moe_key(64u, 2048u, 256u, 0u);
    const ge::MmeShapeKey  miss = moe_key(128u, 2048u, 256u, 0u);  // q4b1's gate_up M=128
    put(cache, held, 5u);

    banz_moe_mme::MmeTemplateBank off;
    const auto* h0 = off.get_or_load(cache, held);
    check(h0 != nullptr && h0->a_addr_lo_idx == 5u, "bank off: a cached template is taken as is");
    check(off.get_or_load(cache, miss) == nullptr && off.built == 0u, "bank off: a miss stays a refusal, no build");

    banz_moe_mme::MmeTemplateBank on;
    on.build_on_miss = true;
    const auto* h1   = on.get_or_load(cache, held);
    check(h1 != nullptr && h1->a_addr_lo_idx == 5u && on.built == 0u, "bank on: a cached template still wins");
    const auto* b1 = on.get_or_load(cache, miss);
    check(b1 != nullptr && b1->key == miss && on.built == 1u, "bank on: the missing gate_up M=128 is built");
    check(on.get_or_load(cache, miss) == b1 && on.built == 1u, "bank on: a built template is kept, built once");

    // Every bucket row count the grouped prefill builder asks at 4 cards (rows padded to 16, up to a 2,048 row
    // piece) for both expert matrices (gate and up: K=2048 N=256; down: K=128 N=2048), both weight orders.
    ge::MmeDescriptorCache        empty;
    banz_moe_mme::MmeTemplateBank all;
    all.build_on_miss = true;
    const auto t0     = std::chrono::steady_clock::now();
    uint32_t   asked  = 0u;
    for (uint32_t m = 16u; m <= 2048u; m += 16u) {
        for (uint8_t tb = 0u; tb <= 1u; ++tb) {
            const ge::MmeShapeKey gu = moe_key(m, 2048u, 256u, tb);
            const ge::MmeShapeKey dn = moe_key(m, 128u, 2048u, tb);
            const auto*           g  = all.get_or_load(empty, gu);
            const auto*           d  = all.get_or_load(empty, dn);
            asked += 2u;
            check(g != nullptr && g->key == gu, "gate_up built " + banz::core::mme::shape_text(gu));
            check(d != nullptr && d->key == dn, "down built " + banz::core::mme::shape_text(dn));
        }
    }
    check(all.built == asked, "every asked shape built once");
    std::printf("[info] expert bank: %u shapes built natively in %.1f ms\n", asked, ms_since(t0));
}

}  // namespace

int main() {
    part1_bank();
    std::printf("%s core_prompt_templates: %d checks, %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_checks,
                g_failed);
    return g_failed == 0 ? 0 : 1;
}
