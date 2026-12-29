// The one kernel lookup of the step parts (core/chain/part_kernel.hpp) against the two hand forms it replaces, with a
// registry, a card and a kernel object of this test: known by name only (few_rows_loop, mme_idx, mme_indexer,
// mme_attn, fp8_mme) and only with its code on the card (dense_fp8, kv_prep, shared_mid, mhc_pre).
#include "banz/core/chain/part_kernel.hpp"

#include <cstdio>

namespace fake {

struct Registry {
    const ::ge::TpcKernelSlot* slot = nullptr;
    const ::ge::TpcKernelSlot* find(const std::string& name) const noexcept { return name == "known" ? slot : nullptr; }
};
struct Card {
    bool loads = true;
    int  calls = 0;
};
struct Kernel {
    uint64_t va = 0ULL, code_hash = 0ULL;
    bool     small_vlm = false;
    uint64_t dev_va() const noexcept { return va; }
};
bool load_roce_kernel_file(Card& card, const std::string& dir, const char* file, Kernel& out, std::string& err) {
    ++card.calls;
    out = Kernel{};
    if (!card.loads) {
        err = "failed to load " + dir + "/" + file;
        return false;
    }
    out = Kernel{0x5000ULL, 0x77ULL, true};
    return true;
}

}  // namespace fake

namespace {

int g_checks = 0, g_failures = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok && ++g_failures < 20) std::fprintf(stderr, "[FAIL] %s\n", what);
}

struct State {
    fake::Kernel own{9u, 9u, false};
    bool         borrowed = false, small_vlm = false, ok = false;
    uint64_t     va = 1u, hash = 2u;
    std::string  err = "before";
    int          calls = 0;
};
bool same(const State& a, const State& b) {
    return a.own.va == b.own.va && a.own.code_hash == b.own.code_hash && a.own.small_vlm == b.own.small_vlm &&
           a.borrowed == b.borrowed && a.small_vlm == b.small_vlm && a.ok == b.ok && a.va == b.va && a.hash == b.hash &&
           a.err == b.err && a.calls == b.calls;
}

// The hand form of ed2572d (dense_fp8 ensure_kernels; mme_idx load_one without the two last conditions).
bool old_load_or_borrow(const fake::Registry& reg, fake::Card& dev, const char* reg_name, const char* file_name,
                        bool on_card, State& s, std::string* err) {
    if (const ::ge::TpcKernelSlot* slot = reg.find(reg_name);
        slot != nullptr && (!on_card || (slot->loaded && slot->hbm_va != 0ULL))) {
        s.borrowed  = true;
        s.va        = slot->hbm_va;
        s.hash      = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
        s.small_vlm = slot->image.small_vlm;
        return true;
    }
    std::string lerr;
    if (!load_roce_kernel_file(dev, "elfs", file_name, s.own, lerr)) {
        if (err != nullptr) *err = std::string("part: ") + lerr;
        return false;
    }
    s.borrowed  = false;
    s.va        = s.own.dev_va();
    s.hash      = s.own.code_hash;
    s.small_vlm = s.own.small_vlm;
    return true;
}

void compare(const fake::Registry& reg, const char* name, bool on_card, bool loads, bool with_err) {
    using banz::core::SlotRule;
    State             was, is;
    fake::Card        c1{loads}, c2{loads};
    const std::string elfs = "elfs";
    was.ok    = old_load_or_borrow(reg, c1, name, "k.o", on_card, was, with_err ? &was.err : nullptr);
    was.calls = c1.calls;
    is.ok     = banz::core::borrow_or_load_kernel(
        reg, c2, {name, "k.o", elfs, on_card ? SlotRule::kOnCard : SlotRule::kKnown},
        banz::core::PartKernel<fake::Kernel>{is.own, is.borrowed, {is.va, is.hash, is.small_vlm}}, "part: ",
        with_err ? &is.err : nullptr);
    is.calls = c2.calls;
    check(same(was, is), "borrow or load");
}

void test_card_kernel(const fake::Registry& reg, const char* name) {
    const ::ge::TpcKernelSlot* s     = reg.find(name);
    const bool                 there = s != nullptr && s->loaded && s->hbm_va != 0ULL;
    uint64_t                   va = 5u, hash = 6u;
    bool                       sv = true;
    check(banz::core::use_card_kernel(reg, name, {va, hash, sv}) == there, "on the card");
    if (!there) {
        check(va == 0u && hash == 0u && !sv, "cleared");
        return;
    }
    check(va == s->hbm_va && hash == (s->code_hash != 0u ? s->code_hash : s->fnv1a_hash) && sv == s->image.small_vlm,
          "taken from the slot");
    ::ge::TpcLaunchParams p{};
    banz::core::use_kernel(*s, p);
    check(p.kernel_text_hbm_va == va && p.code_hash == hash && p.small_vlm == sv, "launch gets the same");
}

}  // namespace

int main() {
    for (uint32_t bits = 0u; bits < 32u; ++bits) {
        ::ge::TpcKernelSlot slot{};
        slot.loaded          = (bits & 1u) != 0u;
        slot.hbm_va          = (bits & 2u) != 0u ? 0x9000ULL : 0ULL;
        slot.code_hash       = (bits & 4u) != 0u ? 0x44ULL : 0ULL;
        slot.fnv1a_hash      = 0x33ULL;
        slot.image.small_vlm = (bits & 8u) != 0u;
        const fake::Registry reg{(bits & 16u) != 0u ? &slot : nullptr};
        for (const char* name : {"known", "other"}) {
            for (uint32_t k = 0u; k < 8u; ++k) compare(reg, name, (k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u);
            test_card_kernel(reg, name);
        }
    }
    std::printf("core_part_kernel: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
