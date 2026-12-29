// Core step chain: the fields of a vector launch that every launch sets the same way, for launches made or changed in
// place: which kernel runs, and how the index space spreads over the engines. Header only, no switch.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <cstddef>
#include <cstdint>

namespace banz::core::chain {

inline void put_kernel(::ge::TpcLaunchParams& p, uint64_t va, uint64_t code_hash, bool small_vlm) noexcept {
    p.kernel_text_hbm_va = va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
}

// `Kernel`: a registry slot (its text hash when no code hash was taken at load) or a kernel file loaded by itself.
template <class Kernel>
void put_kernel(::ge::TpcLaunchParams& p, const Kernel& k) noexcept {
    if constexpr (requires { k.fnv1a_hash; }) {
        put_kernel(p, k.hbm_va, k.code_hash != 0ULL ? k.code_hash : k.fnv1a_hash, k.image.small_vlm);
    } else {
        put_kernel(p, k.dev_va(), k.code_hash, k.small_vlm);
    }
}

// The index space and the box one engine takes at a time; dims not named keep what they have.
template <size_t N, size_t M>
void put_grid(::ge::TpcLaunchParams& p, const uint32_t (&size)[N], const uint32_t (&box)[M]) noexcept {
    static_assert(N <= 5u && M <= 5u);
    for (size_t i = 0u; i < N; ++i) p.grid_size[i] = size[i];
    for (size_t i = 0u; i < M; ++i) p.box_size[i] = box[i];
}

}  // namespace banz::core::chain
