#pragma once
// Tables that lie at an even distance in card memory, one an expert: a launch can then name the first and the step
// instead of an address an expert.
#include <cstdint>
#include <limits>

namespace banz::core::experts {

struct EvenSpacing {
    uint64_t first = 0ULL;
    uint32_t step  = 0u;     // 0 with a single table, and when not even
    bool     even  = false;
};

// `n` tables at `va`. Even: rising by one step that fits 32 bits. No table at all is even, too.
inline EvenSpacing even_spacing(const uint64_t* va, uint32_t n) noexcept {
    if (n == 0u) return {0ULL, 0u, true};
    if (n == 1u) return {va[0], 0u, true};
    if (va[1] <= va[0] || va[1] - va[0] > std::numeric_limits<uint32_t>::max()) return {va[0], 0u, false};
    const uint64_t step = va[1] - va[0];
    for (uint32_t i = 2u; i < n; ++i) {
        if (va[i] != va[0] + i * step) return {va[0], 0u, false};
    }
    return {va[0], static_cast<uint32_t>(step), true};
}

}  // namespace banz::core::experts
