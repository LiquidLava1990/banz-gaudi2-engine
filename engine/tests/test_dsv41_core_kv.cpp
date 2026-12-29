// L4 step 4 hook 1: BANZ_CORE_KV_POOL=1 sizes DeepSeek V4.1's shared KV pool from core data (tools/banz_dsv41_serve.hpp).
// The switch is off unless exactly "1"; it refuses BANZ_UNIFIED_KV_POOL=0 beside it; the pool defaults to the owner's
// floor of the layout (1,638,400 tokens on four cards, owner 12-23 2:4x) and refuses less; one card's bytes are
// 3,200 B a token plus 85 MiB of window rings a slot.
#include "banz_dsv41_serve.hpp"

#include <cstdio>
#include <string>

namespace {

namespace ck = banz::dsv41::core_kv;

int g_fails = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

constexpr uint64_t kMiB = 1024u * 1024u;

void test_switch() {
    check(!ck::on(nullptr) && !ck::on("") && !ck::on("0") && !ck::on("true"), "off unless exactly 1");
    check(ck::on("1"), "on with 1");
}

void test_unified_off_refused() {
    ck::PoolPlan plan{};
    std::string  err;
    check(!ck::plan_pool("0", ck::kPoolTokensEnv, nullptr, 4u, 8u, 262144u, ck::shape(), plan, err), "BANZ_UNIFIED_KV_POOL=0 beside the switch refused");
    check(err.find("BANZ_UNIFIED_KV_POOL=0") != std::string::npos && err.find("BANZ_CORE_KV_POOL=1") != std::string::npos,
          "the message names both switches: " + err);
    check(ck::plan_pool("1", ck::kPoolTokensEnv, nullptr, 4u, 8u, 262144u, ck::shape(), plan, err) && ck::plan_pool(nullptr, ck::kPoolTokensEnv, nullptr, 4u, 8u, 262144u, ck::shape(), plan, err),
          "unified 1 or unset accepted");
}

void test_owner_floor_first() {
    ck::PoolPlan plan{};
    std::string  err;
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, nullptr, 4u, 8u, 262144u, ck::shape(), plan, err), "four cards, no size given: " + err);
    check(plan.tokens == 1638400u && plan.floor == 1638400u, "pool at the owner's floor, " + std::to_string(plan.tokens));
    check(plan.card_bytes == (5000u + 680u) * kMiB, "8 slots: 5,000 + 680 MiB a card, " + std::to_string(plan.card_bytes / kMiB));
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, nullptr, 4u, 16u, 163840u, ck::shape(), plan, err) && plan.card_bytes == (5000u + 1360u) * kMiB,
          "16 slots: 5,000 + 1,360 MiB a card");
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, "2097152", 4u, 8u, 262144u, ck::shape(), plan, err) && plan.card_bytes == 7080u * kMiB,
          "a larger pool of 2,097,152: 7,080 MiB a card with 8 slots");
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, "2097152", 4u, 16u, 262144u, ck::shape(), plan, err) && plan.card_bytes == 7760u * kMiB,
          "and 7,760 MiB with 16");
    check(!ck::plan_pool(nullptr, ck::kPoolTokensEnv, "1638399", 4u, 8u, 163840u, ck::shape(), plan, err) && err.find("1638400") != std::string::npos,
          "a pool below the floor refused: " + err);
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, "3000000", 4u, 8u, 262144u, ck::shape(), plan, err) && plan.tokens == 3000000u, "a larger pool kept");
    check(!ck::plan_pool(nullptr, ck::kPoolTokensEnv, "12x", 4u, 8u, 262144u, ck::shape(), plan, err), "a size that is not a count refused");
}

void test_other_layouts() {
    ck::PoolPlan plan{};
    std::string  err;
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, nullptr, 8u, 8u, 163840u, ck::shape(), plan, err) && plan.floor == 0u &&
              plan.tokens == 8u * 163840u,
          "eight cards: no floor, every slot's whole room");
    check(ck::shape().page_tokens == 128u && ck::shape().page_bytes == 128u * 3200u && ck::shape().kv_heads == 1u &&
              ck::shape().slot_fixed_bytes == 85u * kMiB,
          "shape: 3,200 B a token on every card, 85 MiB rings a slot");
    check(ck::shape().page_bytes == banz::dsv41::KvPages::kPageBytes &&
              ck::shape().page_tokens == banz::dsv41::KvPages::kPageTokens,
          "shape: the page bytes of the serve's own KV pages, one source");
}

// Review of a1866dd: the floor's card bytes come from the caller's spec (owner_floor_card_bytes), not a fixed model.
void test_floor_bytes_from_the_shape() {
    banz::core::KvShape made_up{};
    made_up.page_tokens = 128u;
    made_up.page_bytes  = 128u * 1000u;
    made_up.kv_heads    = 1u;
    ck::PoolPlan plan{};
    std::string  err;
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, nullptr, 4u, 8u, 163840u, made_up, plan, err), "made up model on four cards: " + err);
    check(plan.floor_card_bytes == 12800ull * 131072ull && plan.card_bytes == plan.floor_card_bytes,
          "made up model: 12,800 pages of its own 128 KiB card page, no rings");
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, nullptr, 4u, 8u, 163840u, ck::shape(), plan, err) &&
              plan.floor_card_bytes == 5000u * kMiB,
          "DeepSeek: the floor is 5,000 MiB a card of pages");
}

// BANZ_DSV41_KV_QUANT=1: the floor and the pool count the 4 bit pages the serve really maps (890 B a token), so the
// card room BF16 pages take holds more tokens. BF16 pages keep every number above.
void test_fp4_pages() {
    const banz::core::KvShape bf16 = ck::shape(false);
    const banz::core::KvShape fp4  = ck::shape(true);
    check(bf16.page_bytes == ck::shape().page_bytes && bf16.slot_fixed_bytes == ck::shape().slot_fixed_bytes,
          "BF16 pages: the shape of before");
    check(fp4.page_bytes == 128u * 890u && fp4.page_tokens == bf16.page_tokens && fp4.kv_heads == bf16.kv_heads &&
              fp4.slot_fixed_bytes == bf16.slot_fixed_bytes,
          "4 bit pages: 890 B a token, tokens a page, heads and rings unchanged");
    ck::PoolPlan plan{};
    std::string  err;
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, nullptr, 4u, 24u, 262144u, fp4, plan, err) && plan.tokens == 1638400u &&
              plan.floor_card_bytes == 1400u * kMiB,
          "4 bit pages: the floor stays 1,638,400 tokens and takes 1,400 MiB a card (4 KiB steps)");
    check(ck::plan_pool(nullptr, ck::kPoolTokensEnv, "5849088", 4u, 24u, 262144u, fp4, plan, err) && plan.card_bytes <= (5000u + 2040u) * kMiB,
          "5,849,088 tokens in 4 bit pages fit the room of the BF16 floor with 24 slots");
}

}  // namespace

int main() {
    test_switch();
    test_unified_off_refused();
    test_owner_floor_first();
    test_other_layouts();
    test_floor_bytes_from_the_shape();
    test_fp4_pages();
    std::printf("test_dsv41_core_kv: %d failures\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
