#pragma once
// Kernels that used to load at first use, loaded at boot instead (`BANZ_DSV41_BOOT_KERNELS`, "1" or "2" = on, default off).
//
// Loading a kernel raises the card's kernel epoch, and a new epoch voids every prepared plan of every bucket. Three sets
// loaded while serving: the main and the drafter's fused mid kernel (BANZ_DSV41_CM_MID_AHEAD) and the prompt indexer's.
// Each cost one slow step a bucket (about 130 ms). Loaded before the first plan is built, they void nothing. The rule
// that voids plans is unchanged, so no plan can go stale.
//
// "2" loads the first use sets as well (FirstUse): kernels a part loads on its own first step or draft, long after the
// buckets were warmed, which made every warmed bucket pay for its plans once more inside a request.
//
// `late_load`: one stderr line for each kernel that still loads after its card's bucket plans exist, with or without
// the switch.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace banz::core::boot_kernels {

inline bool first_use_too(const char* v) noexcept { return v != nullptr && v[0] == '2' && v[1] == '\0'; }

inline bool parse(const char* v) noexcept {
    return first_use_too(v) || (v != nullptr && v[0] == '1' && v[1] == '\0');
}

inline const char* setting() noexcept { return std::getenv("BANZ_DSV41_BOOT_KERNELS"); }

inline bool on() noexcept {
    static const bool enabled = parse(setting());
    return enabled;
}

inline bool first_use_on() noexcept {
    static const bool enabled = first_use_too(setting());
    return enabled;
}

// A kernel set some part loads at its first use: its name, and its own loader, which loads once however often it is
// called and gives the reason when it cannot.
struct FirstUse {
    const char*                       name = "";
    std::function<bool(std::string&)> load;
};

// Loads every set; `err` names the ones that did not load. Their part then behaves at its first use as without this.
inline bool load_first_use(const std::vector<FirstUse>& sets, std::string& err) {
    err.clear();
    for (const FirstUse& set : sets) {
        std::string why;
        if (set.load(why)) continue;
        err += (err.empty() ? "" : "; ") + std::string(set.name) + ": " + why;
    }
    return err.empty();
}

// Loads the mid kernels of the main and the drafter's CompactMoE and the prompt indexer's kernels; a null cache is off.
// Each cache remembers that it tried, so its later calls load nothing. `err` names an indexer that did not load; it then
// declines at its first prompt as it does without the switch.
template <class Card, class Driver, class Moe, class Indexer>
bool load(Card& card, Driver& driver, const std::string& elfs, uint32_t rank, Moe* main_moe, Moe* draft_moe,
          Indexer* indexer, std::string& err) {
    if (main_moe != nullptr) main_moe->ensure_mid_kernel(card, elfs, rank);
    if (draft_moe != nullptr) draft_moe->ensure_mid_kernel(card, elfs, rank);
    return indexer == nullptr || indexer->ensure_resources(card, driver, elfs, &err);
}

namespace late_load {

// One bit a card: the ranks are threads that build their plans at different times, and a load raises only its own
// card's epoch, so a load is late only after its own card's plans exist.
inline std::atomic<uint64_t>& watching() noexcept {
    static std::atomic<uint64_t> cards{0u};
    return cards;
}

// The bit of card `module`; an id past 63 stands for every card.
inline constexpr uint64_t card_bit(uint32_t module) noexcept { return module < 64u ? (1ULL << module) : ~0ULL; }

// The bucket plans of card `module` exist from here on.
inline void watch(uint32_t module) noexcept { watching().fetch_or(card_bit(module), std::memory_order_relaxed); }

// True when the load of `file` on card `module` voided that card's plans; says so.
inline bool note(uint32_t module, const char* file) noexcept {
    if ((watching().load(std::memory_order_relaxed) & card_bit(module)) == 0u) return false;
    std::fprintf(stderr, "[INFO] dsv41 late kernel load: module %u, %s; every bucket plan is rebuilt at its next use\n",
                 module, file);
    return true;
}

}  // namespace late_load
}  // namespace banz::core::boot_kernels
