// CTest core_chain_tensor: the core TPC tensor descriptors (banz/core/chain/tpc_tensor.hpp) give the same bytes as
// the two step chains' own makers before the move (kept below word for word as the oracle, renamed old_dd_* for the
// four card step chain and old_q4_* for the fixed last dim chain): 1d, 2d, 2d strided, 3d, 4d, 3d and 4d strided, and
// the fixed last dim 3d, 4d and 3d strided, over sizes 0 to 3 and wide sizes, strides below, at and above dense, every
// data type nibble, with and without the L0 bypass. Host only.
#include "banz/core/chain/tpc_tensor.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

inline ::ge::BlockTpcTensor old_dd_1d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32u);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                       (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_0_size     = std::max(1u, dim0_size);
    t.dim_0_stride   = 1u;
    t.dim_1_size     = 1u;
    t.dim_1_stride   = t.dim_0_size;
    t.dim_2_size     = 1u;
    t.dim_3_size     = 1u;
    t.dim_4_size     = 1u;
    return t;
}

inline ::ge::BlockTpcTensor old_dd_2d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_dd_1d(dev_va, dt, dim0_size, bypass_l0);
    const uint32_t d1      = std::max(1u, dim1_size);
    const uint32_t last_d  = (d1 > 1u) ? 1u : 0u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_1_size           = d1;
    t.dim_1_stride         = t.dim_0_size;
    return t;
}

inline ::ge::BlockTpcTensor old_dd_3d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim2_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_dd_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    const uint32_t d2      = std::max(1u, dim2_size);
    const uint32_t last_d  = (d2 > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u);
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_2_size           = d2;
    t.dim_2_stride         = t.dim_0_size * t.dim_1_size;
    return t;
}

inline ::ge::BlockTpcTensor old_dd_4d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim2_size,
                                                  uint32_t dim3_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_dd_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    const uint32_t d3      = std::max(1u, dim3_size);
    const uint32_t last_d  = (d3 > 1u) ? 3u : ((t.dim_2_size > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u));
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_3_size           = d3;
    t.dim_3_stride         = t.dim_0_size * t.dim_1_size * t.dim_2_size;
    return t;
}

inline ::ge::BlockTpcTensor old_dd_2d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim1_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_dd_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    t.dim_1_stride         = std::max(t.dim_0_size, dim1_stride);
    return t;
}

inline ::ge::BlockTpcTensor old_dd_3d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim1_stride,
                                                          uint32_t dim2_size,
                                                          uint32_t dim2_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_dd_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    t.dim_1_stride         = std::max(1u, dim1_stride);
    t.dim_2_stride         = std::max(1u, dim2_stride);
    return t;
}

// A 4D view with explicit element strides of dims 1..3 (the runners' `tensor_4d_strided` encoding).
inline ::ge::BlockTpcTensor old_dd_4d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim2_size,
                                                          uint32_t dim3_size,
                                                          uint32_t dim1_stride,
                                                          uint32_t dim2_stride,
                                                          uint32_t dim3_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t =
        old_dd_4d(dev_va, dt, dim0_size, dim1_size, dim2_size, dim3_size, bypass_l0);
    t.dim_1_stride = std::max(1u, dim1_stride);
    t.dim_2_stride = std::max(1u, dim2_stride);
    t.dim_3_stride = std::max(1u, dim3_stride);
    return t;
}

inline ::ge::BlockTpcTensor old_q4_1d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32u);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                       (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_0_size     = std::max(1u, dim0_size);
    t.dim_0_stride   = 1u;
    t.dim_1_size     = 1u;
    t.dim_1_stride   = t.dim_0_size;
    t.dim_2_size     = 1u;
    t.dim_3_size     = 1u;
    t.dim_4_size     = 1u;
    return t;
}

inline ::ge::BlockTpcTensor old_q4_2d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_q4_1d(dev_va, dt, dim0_size, bypass_l0);
    const uint32_t d1      = std::max(1u, dim1_size);
    const uint32_t last_d  = (d1 > 1u) ? 1u : 0u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_1_size           = d1;
    t.dim_1_stride         = t.dim_0_size;
    return t;
}

inline ::ge::BlockTpcTensor old_q4_2d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim1_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_q4_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    t.dim_1_stride         = std::max(t.dim_0_size, dim1_stride);
    return t;
}

inline ::ge::BlockTpcTensor old_q4_3d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim2_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_q4_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    const uint32_t d2      = std::max(1u, dim2_size);
    constexpr uint32_t last_d = 2u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_2_size           = d2;
    t.dim_2_stride         = t.dim_0_size * t.dim_1_size;
    return t;
}

inline ::ge::BlockTpcTensor old_q4_3d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim2_size,
                                                          uint32_t dim1_stride,
                                                          uint32_t dim2_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_q4_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    t.dim_1_stride         = std::max(t.dim_0_size, dim1_stride);
    t.dim_2_stride         = std::max(t.dim_1_stride * t.dim_1_size, dim2_stride);
    return t;
}

inline ::ge::BlockTpcTensor old_q4_4d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim2_size,
                                                  uint32_t dim3_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = old_q4_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    const uint32_t d3      = std::max(1u, dim3_size);
    constexpr uint32_t last_d = 3u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_3_size           = d3;
    t.dim_3_stride         = t.dim_0_size * t.dim_1_size * t.dim_2_size;
    return t;
}

namespace cc = ::banz::core::chain;

int g_checks   = 0;
int g_failures = 0;

void same(const ::ge::BlockTpcTensor& a, const ::ge::BlockTpcTensor& b, const std::string& what) {
    ++g_checks;
    if (std::memcmp(&a, &b, sizeof(a)) != 0) {
        ++g_failures;
        if (g_failures <= 20) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

const std::vector<uint32_t> kSizes{0u, 1u, 2u, 3u, 64u, 5120u};
const std::vector<uint32_t> kStrides{0u, 1u, 7u, 64u, 8192u, 9216u};

void check_dense(uint64_t va, ::ge::TpcTensorDataType dt, bool bp, const std::string& tag) {
    for (uint32_t a : kSizes) {
        same(cc::tpc_tensor_1d(va, dt, a, bp), old_dd_1d(va, dt, a, bp), tag + " 1d");
        same(cc::tpc_tensor_1d(va, dt, a, bp), old_q4_1d(va, dt, a, bp), tag + " 1d q4");
        for (uint32_t b : kSizes) {
            same(cc::tpc_tensor_2d(va, dt, a, b, bp), old_dd_2d(va, dt, a, b, bp), tag + " 2d");
            same(cc::tpc_tensor_2d(va, dt, a, b, bp), old_q4_2d(va, dt, a, b, bp), tag + " 2d q4");
            for (uint32_t c : kSizes) {
                same(cc::tpc_tensor_3d(va, dt, a, b, c, bp), old_dd_3d(va, dt, a, b, c, bp), tag + " 3d");
                same(cc::tpc_tensor_3d_fixed_last(va, dt, a, b, c, bp), old_q4_3d(va, dt, a, b, c, bp),
                     tag + " 3d fixed last");
                for (uint32_t d : {0u, 1u, 3u}) {
                    same(cc::tpc_tensor_4d(va, dt, a, b, c, d, bp), old_dd_4d(va, dt, a, b, c, d, bp), tag + " 4d");
                    same(cc::tpc_tensor_4d_fixed_last(va, dt, a, b, c, d, bp), old_q4_4d(va, dt, a, b, c, d, bp),
                         tag + " 4d fixed last");
                }
            }
        }
    }
}

void check_strided(uint64_t va, ::ge::TpcTensorDataType dt, bool bp, const std::string& tag) {
    for (uint32_t a : kSizes) {
        for (uint32_t b : kSizes) {
            for (uint32_t s1 : kStrides) {
                same(cc::tpc_tensor_2d_strided(va, dt, a, b, s1, bp), old_dd_2d_strided(va, dt, a, b, s1, bp),
                     tag + " 2d strided");
                same(cc::tpc_tensor_2d_strided(va, dt, a, b, s1, bp), old_q4_2d_strided(va, dt, a, b, s1, bp),
                     tag + " 2d strided q4");
                for (uint32_t c : {0u, 1u, 3u}) {
                    for (uint32_t s2 : kStrides) {
                        same(cc::tpc_tensor_3d_strided(va, dt, a, b, s1, c, s2, bp),
                             old_dd_3d_strided(va, dt, a, b, s1, c, s2, bp), tag + " 3d strided");
                        same(cc::tpc_tensor_3d_strided_fixed_last(va, dt, a, b, c, s1, s2, bp),
                             old_q4_3d_strided(va, dt, a, b, c, s1, s2, bp), tag + " 3d strided fixed last");
                        same(cc::tpc_tensor_4d_strided(va, dt, a, b, c, 2u, s1, s2, s2 + 1u, bp),
                             old_dd_4d_strided(va, dt, a, b, c, 2u, s1, s2, s2 + 1u, bp), tag + " 4d strided");
                    }
                }
            }
        }
    }
}

}  // namespace

// The raw form: every word as given, sizes 0 and strides below dense too (the makers both runners had).
void check_raw() {
    namespace raw = banz::core::chain::raw_tensor;
    const auto dt = ::ge::kTpcDtFp32;
    const auto t  = raw::make_tpc_tensor_nd(0x1234'5678'9ABCULL, dt, 2u, {7u, 0u, 5u, 4u, 3u}, {1u, 2u, 3u, 4u, 5u}, true);
    const uint32_t want[20] = {0x56789ABCu, 0x1234u, 0u, (static_cast<uint32_t>(dt) & 0xFu) | 0x02021F00u,
                               7u, 1u, 0u, 2u, 5u, 3u, 4u, 4u, 3u, 5u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t       got[20];
    std::memcpy(got, &t, sizeof(got));
    ++g_checks;
    if (std::memcmp(got, want, sizeof(got)) != 0) ++g_failures;
    using Five = std::array<uint32_t, 5>;
    const auto nd = [&](uint32_t last, const Five& sz, const Five& st) { return raw::make_tpc_tensor_nd(0x9000u, dt, last, sz, st); };
    same(raw::make_tpc_1d(0x9000u, dt, 6u), nd(0u, {6u, 1u, 1u, 1u, 1u}, {1u, 6u, 0u, 0u, 0u}), "raw 1d");
    same(raw::make_tpc_2d_strided(0x9000u, dt, 6u, 1u, 9u), nd(0u, {6u, 1u, 1u, 1u, 1u}, {1u, 9u, 0u, 0u, 0u}), "raw 2d of one row");
    same(raw::make_tpc_2d_strided(0x9000u, dt, 6u, 2u, 3u), nd(1u, {6u, 2u, 1u, 1u, 1u}, {1u, 3u, 0u, 0u, 0u}), "raw 2d");
    same(raw::make_tpc_3d(0x9000u, dt, 6u, 2u, 1u), nd(2u, {6u, 2u, 1u, 1u, 1u}, {1u, 6u, 12u, 0u, 0u}), "raw 3d");
    same(raw::make_tpc_3d_strided(0x9000u, dt, 6u, 2u, 4u, 8u, 5u), nd(2u, {6u, 2u, 4u, 1u, 1u}, {1u, 8u, 5u, 0u, 0u}), "raw 3d strided");
    same(raw::make_tpc_4d(0x9000u, dt, 6u, 2u, 4u, 3u), nd(3u, {6u, 2u, 4u, 3u, 1u}, {1u, 6u, 12u, 48u, 0u}), "raw 4d");
}

int main() {
    check_raw();
    for (const uint64_t va : {0ULL, 0x1000ULL, 0x1234'5678'9ABCULL, 0xFFFF'FFFF'FFFF'FF00ULL}) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            const auto dt = static_cast<::ge::TpcTensorDataType>(nib);
            for (const bool bp : {false, true}) {
                const std::string tag = "va " + std::to_string(va) + " dt " + std::to_string(nib) +
                                        (bp ? " bypass" : "");
                check_dense(va, dt, bp, tag);
                check_strided(va, dt, bp, tag);
            }
        }
    }
    ++g_checks;
    const ::ge::BlockTpcTensor t = cc::tpc_tensor_1d(0x1234'5678'9ABCULL, static_cast<::ge::TpcTensorDataType>(0), 1u);
    if (cc::tpc_tensor_va(t) != 0x1234'5678'9ABCULL) ++g_failures;
    std::printf("core_chain_tensor: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
