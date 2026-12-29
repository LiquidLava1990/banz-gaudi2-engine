// Which kernel turns a key selection into its list on the card (core, any model whose steps have the list emit op,
// ge::kKeyListEmitKernel): the top k list the attention reads, and the candidate blocks.
//
// BANZ_KEY_LIST_SQUEEZE=1: kernels/src/banz_key_list_squeeze_i32.c, 64 slots a pass, vector stores only. 0 (default): the
// kernel loaded under the op's own name (BANZ_TPC_VARIANTS included). Same tensors, scalars, grid and bytes
// (kernels/tests/key_list_squeeze), so a launch changes its kernel text and nothing else: every site that launches the op
// asks list_slot() for the slot. The switch may take turns inside one start (banz/core/ab_turns.hpp): both kernels are
// loaded then, a step runs its side's, and each side keeps its own bound launches and prepared chains.
#pragma once

#include "banz/core/ab_switch.hpp"
#include "banz/layer_graph.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace banz::core::key_search {

inline constexpr const char* kListSqueezeEnv = "BANZ_KEY_LIST_SQUEEZE";

inline ab::Live<bool> g_list_squeeze_turns{kListSqueezeEnv, ab::parse_01};

inline bool own_list_squeeze() noexcept {
    static const bool own = [] {
        const char* v = std::getenv(kListSqueezeEnv);
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return own;
}

// Whether this step's lists come from the squeeze kernel.
inline bool list_squeeze() noexcept { return g_list_squeeze_turns.pick(own_list_squeeze()); }

// Whether a start has to load the squeeze kernel beside the op's own.
inline bool list_squeeze_needed() noexcept {
    return g_list_squeeze_turns.any(own_list_squeeze(), [](bool v) { return v; });
}

inline bool is_list_emit(std::string_view kernel) noexcept { return kernel == ::ge::kKeyListEmitKernel; }

// The slot whose text a launch of `kernel` runs this step (nullptr: not loaded); every other kernel's is its own.
template <class Registry>
const ::ge::TpcKernelSlot* list_slot(const Registry& reg, const std::string& kernel) {
    return reg.find(is_list_emit(kernel) && list_squeeze() ? ::ge::kKeyListSqueezeKernel : kernel);
}

// The same for a launch that is kept over steps without the side in its key: no slot while the kernels take turns.
template <class Registry>
const ::ge::TpcKernelSlot* list_slot_kept(const Registry& reg, const std::string& kernel) {
    return is_list_emit(kernel) && g_list_squeeze_turns.live() ? nullptr : list_slot(reg, kernel);
}

// The form bit of the step's prepared chains: only by turns, on the squeeze kernel's side.
inline uint32_t list_form() noexcept {
    return g_list_squeeze_turns.live() && list_squeeze() ? ab::kFormListSqueeze : 0u;
}

// The key a plan's bound launches are kept under: the plan's own, another one on the squeeze kernel's side of the turns.
inline uint64_t list_bind_key(uint64_t plan_key) noexcept {
    return list_form() != 0u ? plan_key ^ 0x9E3779B97F4A7C15ULL : plan_key;
}

// The proof that the switch is taken: how many launches of one user ran which kernel, a line at 1, 2, 4, 8 .. launches of
// a kernel ("" else, and always in a start without the squeeze kernel).
class ListFormProof {
public:
    explicit ListFormProof(const char* user) noexcept : user_(user) {}

    std::string note(uint32_t rows, bool squeeze) {
        if (!list_squeeze_needed()) return {};
        const uint64_t n = ++launches_[squeeze ? 1 : 0];
        if ((n & (n - 1u)) != 0u) return {};
        return std::string("[KEY_LIST_FORM] ") + user_ + " rows=" + std::to_string(rows) +
               " now=" + (squeeze ? ::ge::kKeyListSqueezeKernel : "own") + " launches own=" + std::to_string(launches_[0]) +
               " squeeze=" + std::to_string(launches_[1]);
    }

    uint64_t launches(bool squeeze) const noexcept { return launches_[squeeze ? 1 : 0]; }

private:
    const char* user_;
    uint64_t    launches_[2] = {0u, 0u};
};

}  // namespace banz::core::key_search
