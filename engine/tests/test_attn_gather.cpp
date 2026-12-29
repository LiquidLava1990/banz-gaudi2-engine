// Host test of banz/core/attention/attn_gather.hpp: heads a card for all six card layouts, what the kernels refuse, the switch.
#include "banz/core/attention/attn_gather.hpp"

#include <cstdio>

namespace {

using banz::AttnGatherForm;
using banz::AttnGatherShape;

int g_checks = 0, g_failed = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAILED %s\n", what);
}

template <class F>
bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

AttnGatherShape shape(uint32_t cards, uint64_t slots) {
    AttnGatherShape s;
    s.heads = banz::attn_card_heads(16u, 2u, cards);
    s.slot_positions = 262144u;
    s.slots = slots;
    return s;
}

// A 16 query, 2 KV head layer on every layout, at the layout's most chats and 262,144 positions a chat.
void test_layouts() {
    struct Row { const char* name; uint32_t cards, chats, kv, each; };
    const Row rows[] = {{"TP1", 1u, 8u, 2u, 8u},  {"TP2", 2u, 12u, 1u, 8u}, {"TP4", 4u, 16u, 1u, 4u},
                        {"TP8", 8u, 32u, 1u, 2u}, {"EP4", 4u, 16u, 1u, 4u}, {"EP8", 8u, 32u, 1u, 2u}};
    for (const Row& r : rows) {
        const AttnGatherShape s = shape(r.cards, r.chats);
        check(s.heads.kv == r.kv && s.heads.each == r.each, r.name);
        check(!banz::attn_gather_refusal(AttnGatherForm::kExact, s).has_value(), r.name);
        check(!banz::attn_gather_refusal(AttnGatherForm::kBlock, s).has_value(), r.name);
    }
    check(throws([] { banz::attn_card_heads(16u, 2u, 3u); }), "3 cards");
    check(throws([] { banz::attn_card_heads(16u, 0u, 1u); }), "no KV heads");
    check(throws([] { banz::attn_card_heads(24u, 3u, 2u); }), "3 KV heads on 2 cards");
}

void test_refusals() {
    const auto no = [](AttnGatherForm f, const AttnGatherShape& s) { return banz::attn_gather_refusal(f, s).has_value(); };
    AttnGatherShape s = shape(1u, 8u);
    check(no(AttnGatherForm::kOff, s), "off");
    s.paged_kv = true;
    check(no(AttnGatherForm::kExact, s), "paged");
    s = shape(1u, 8u), s.int4_swizzled = false;
    check(no(AttnGatherForm::kExact, s), "plain INT4");
    s = shape(1u, 8u), s.head_dim = 128u;
    check(no(AttnGatherForm::kExact, s), "head size");
    s = shape(1u, 8u), s.heads.each = 3u;
    check(no(AttnGatherForm::kExact, s), "3 heads");
    s.heads.each = 1u;
    check(!no(AttnGatherForm::kExact, s), "1 head, exact form");
    check(no(AttnGatherForm::kBlock, s), "1 head, block form");
    s = shape(1u, 0u);
    check(no(AttnGatherForm::kExact, s), "no slots");
    check(!no(AttnGatherForm::kExact, shape(1u, 8191u)), "most rows an int32 holds");
    check(no(AttnGatherForm::kExact, shape(1u, 8192u)), "too many rows");
}

void test_switch() {
    check(banz::attn_gather_form("") == AttnGatherForm::kOff, "unset is off");
    check(banz::attn_gather_form("0") == AttnGatherForm::kOff, "0 is off");
    check(banz::attn_gather_elf(banz::attn_gather_form("exact")) == "banz_attn_gather_int4_bf16", "exact ELF");
    check(banz::attn_gather_elf(banz::attn_gather_form("block")) == "banz_attn_gather_block_int4_bf16", "block ELF");
    check(banz::attn_gather_elf(AttnGatherForm::kOff).empty(), "off has no ELF");
    check(throws([] { banz::attn_gather_form("1"); }), "unknown value");
}

}  // namespace

int main() {
    test_layouts();
    test_refusals();
    test_switch();
    std::printf("attn_gather: %d of %d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
