// The kernel a step part runs: borrowed from the driver's registry when it is there, else the part's own copy loaded
// from its ELF. Every part had its own copy of these steps. The loader is found by the type of the part's kernel
// object: load_roce_kernel_file(card, folder, file, kernel, error text) beside that type.
#pragma once

#include <cstdint>
#include <string>

#include "banz/layer_graph.hpp"

namespace banz::core {

// What a launch needs of a kernel, as the part's own fields.
struct KernelUse {
    uint64_t& va;
    uint64_t& hash;
    bool&     small_vlm;
};

inline uint64_t kernel_hash(const ::ge::TpcKernelSlot& slot) noexcept {
    return slot.code_hash != 0ULL ? slot.code_hash : slot.fnv1a_hash;
}

inline void use_kernel(const ::ge::TpcKernelSlot& slot, KernelUse use) noexcept {
    use.va        = slot.hbm_va;
    use.hash      = kernel_hash(slot);
    use.small_vlm = slot.image.small_vlm;
}

inline void use_kernel(const ::ge::TpcKernelSlot& slot, ::ge::TpcLaunchParams& p) noexcept {
    use_kernel(slot, KernelUse{p.kernel_text_hbm_va, p.code_hash, p.small_vlm});
}

// Which registry entry counts: one that is known by name, or only one whose code is on the card.
enum class SlotRule : uint8_t { kKnown, kOnCard };

template <class Registry>
const ::ge::TpcKernelSlot* find_kernel(const Registry& registry, const char* name, SlotRule rule) {
    const ::ge::TpcKernelSlot* slot = registry.find(name);
    if (slot == nullptr || rule == SlotRule::kKnown) return slot;
    return slot->loaded && slot->hbm_va != 0ULL ? slot : nullptr;
}

// Points `use` at the registry's kernel when its code is on the card, else clears it. True: it is there.
template <class Registry>
bool use_card_kernel(const Registry& registry, const char* name, KernelUse use) {
    const ::ge::TpcKernelSlot* slot = find_kernel(registry, name, SlotRule::kOnCard);
    if (slot != nullptr) {
        use_kernel(*slot, use);
        return true;
    }
    use.va        = 0ULL;
    use.hash      = 0ULL;
    use.small_vlm = false;
    return false;
}

// A kernel on the card, held by value; va 0: it is not there.
struct CardKernel {
    uint64_t va        = 0ULL;
    uint64_t hash      = 0ULL;
    bool     small_vlm = false;

    bool loaded() const noexcept { return va != 0ULL; }
};

template <class Registry>
CardKernel card_kernel(const Registry& registry, const char* name) {
    CardKernel k;
    (void)use_card_kernel(registry, name, {k.va, k.hash, k.small_vlm});
    return k;
}

// The part's kernel: `owned` holds the code when it is not borrowed.
template <class Kernel>
struct PartKernel {
    Kernel&   owned;
    bool&     borrowed;
    KernelUse use;
};

// Where the kernel comes from: its registry name and rule, or the ELF file in a folder.
struct KernelSource {
    const char*        name;
    const char*        file;
    const std::string& folder;
    SlotRule           rule;
};

// False: the ELF did not load, `err` holds `err_prefix` and the loader's reason.
template <class Registry, class Card, class Kernel>
bool borrow_or_load_kernel(const Registry& registry, Card& card, const KernelSource& from, PartKernel<Kernel> part,
                           const std::string& err_prefix, std::string* err) {
    if (const ::ge::TpcKernelSlot* slot = find_kernel(registry, from.name, from.rule)) {
        part.borrowed = true;
        use_kernel(*slot, part.use);
        return true;
    }
    std::string reason;
    if (!load_roce_kernel_file(card, from.folder, from.file, part.owned, reason)) {
        if (err != nullptr) *err = err_prefix + reason;
        return false;
    }
    part.borrowed      = false;
    part.use.va        = part.owned.dev_va();
    part.use.hash      = part.owned.code_hash;
    part.use.small_vlm = part.owned.small_vlm;
    return true;
}

}  // namespace banz::core
