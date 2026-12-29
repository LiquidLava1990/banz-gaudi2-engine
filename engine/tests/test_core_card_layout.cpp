// Core card layout (parts_registry.hpp): the six required layouts give a valid layout for every rank, what is split
// follows the layout family, and bad layouts are refused with a reason.
#include "banz/core/parts_registry.hpp"

#include <cstdio>
#include <string>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

// Every rank of one layout: counts and placement as the family says.
void check_layout(banz::core::LayoutKey key) {
    using banz::core::LayoutKind;
    const std::string name = banz::core::layout_name(key);
    for (uint32_t r = 0u; r < key.world; ++r) {
        banz::core::CardLayout l{};
        std::string            err;
        check(banz::core::make_layout(key, r, l, &err), name + " rank " + std::to_string(r) + " accepted " + err);
        check(l.world == key.world && l.rank == r, name + " world and rank");
        check(l.tensor_ways == key.world, name + " attention and dense split over all cards");
        check(l.expert_ways == key.world, name + " experts over all cards");
        check(l.experts_whole() == (key.kind == LayoutKind::kExpert), name + " expert placement");
        check(l.attention_split() == (key.world > 1u), name + " one card copies nothing");
    }
}

void check_refusals() {
    using banz::core::LayoutKind;
    banz::core::CardLayout l{};
    std::string            err;
    check(!banz::core::make_layout({LayoutKind::kTensor, 0u}, 0u, l, &err) && !err.empty(), "world 0 refused");
    err.clear();
    check(!banz::core::make_layout({LayoutKind::kTensor, 4u}, 4u, l, &err) && !err.empty(), "rank 4 of 4 refused");
    err.clear();
    check(!banz::core::make_layout({LayoutKind::kExpert, 1u}, 0u, l, &err) && !err.empty(), "EP1 refused");
    check(banz::core::make_layout({LayoutKind::kTensor, 16u}, 15u, l, nullptr), "TP16 accepted: no fixed card count");
}

void check_names() {
    const char* want[] = {"TP1", "TP2", "TP4", "TP8", "EP4", "EP8"};
    const auto  keys   = banz::core::required_layouts();
    check(keys.size() == 6u, "six required layouts");
    for (size_t i = 0u; i < keys.size() && i < 6u; ++i) {
        check(banz::core::layout_name(keys[i]) == want[i], std::string("layout name ") + want[i]);
    }
}

}  // namespace

int main() {
    for (const auto& key : banz::core::required_layouts()) check_layout(key);
    check_refusals();
    check_names();
    std::printf("test_core_card_layout: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
