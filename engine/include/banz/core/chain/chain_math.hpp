// Core step chain: small integer helpers shared by the chain builders of every model. Header only.
#pragma once

#include <cstdint>

namespace banz::core {

// `v` rounded up to a power of two `align` (0 leaves `v` as is).
inline constexpr uint64_t chain_align_up(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : ((v + align - 1ULL) & ~(align - 1ULL));
}

}  // namespace banz::core
