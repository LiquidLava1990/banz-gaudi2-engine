// Which kernel makes the decode attention's key lists on the card (core, any model): the pages, rows and mask bits each
// query row reads, [K, rows] a launch, which the key gather waits for.
//
// BANZ_KV_SLOT_LIST_VECTOR=1: kernels/src/banz_kv_slot_list_i32.c, 64 entries a pass, vector stores only. 0 (default): the
// scalar kernel the caller names. Same tensors, scalars, grid and bytes (kernels/tests/kv_slot_list), so a launch changes
// its kernel text and nothing else. The switch may take turns inside one start (banz/core/ab_turns.hpp): both kernels are
// loaded then, and a step runs its side's.
#pragma once

#include "banz/core/ab_switch.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace banz::core {

inline constexpr const char* kSlotListVectorEnv    = "BANZ_KV_SLOT_LIST_VECTOR";
inline constexpr const char* kSlotListVectorKernel = "banz_kv_slot_list_i32";

inline ab::Live<bool> g_slot_list_turns{kSlotListVectorEnv, ab::parse_01};

inline bool own_slot_list_vector() noexcept {
    static const bool own = [] {
        const char* v = std::getenv(kSlotListVectorEnv);
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return own;
}

// Whether this step's lists come from the vector kernel.
inline bool slot_list_vector() noexcept { return g_slot_list_turns.pick(own_slot_list_vector()); }

// Whether a start has to load the vector kernel (true) or the scalar one (false): both by turns.
inline bool slot_list_needs(bool vector) noexcept {
    return g_slot_list_turns.any(own_slot_list_vector(), [vector](bool v) { return v == vector; });
}

// The proof that the switch is taken: how many steps of one user got their lists from which kernel, said at 1, 2, 4, 8 ..
// steps of a kernel. Says nothing in a start that never runs the vector kernel.
class SlotListProof {
public:
    explicit SlotListProof(const char* user) noexcept : user_(user) {}

    void step(uint32_t rows, bool vector) noexcept {
        if (!slot_list_needs(true)) return;
        const uint64_t n = ++steps_[vector ? 1 : 0];
        if ((n & (n - 1u)) != 0u) return;
        std::fprintf(stderr, "[SLOT_LIST] %s rows=%u now=%s steps scalar=%llu vector=%llu\n", user_, rows,
                     vector ? kSlotListVectorKernel : "scalar", static_cast<unsigned long long>(steps_[0]),
                     static_cast<unsigned long long>(steps_[1]));
    }

    uint64_t steps(bool vector) const noexcept { return steps_[vector ? 1 : 0]; }

private:
    const char* user_;
    uint64_t    steps_[2] = {0u, 0u};
};

}  // namespace banz::core
