// Core step chain: TPC tensor descriptors (1d to 4d, dense and strided) for the chain builders of every model.
// Header only. One encoding a shape: tensor_config names the highest dim with a size above 1 as the last dim, and a
// strided view takes its strides as given (at least 1). The fixed last dim encoding (3d: dim 2, 4d: dim 3, strides
// raised to dense) is kept by name for the step chain that still builds its bytes with it, until its chain hash
// reference is refreshed with the one form (core/MOVE_CHAIN_RESULT.md, tensor builder pairs).
#pragma once

#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace banz::core::chain {

inline uint32_t tpc_tensor_config(::ge::TpcTensorDataType dt, uint32_t last_dim, bool bypass_l0) noexcept {
    return (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) | (last_dim << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
}

// A dim's DIM_n_SIZE_STRIDE_HIGH word for a stride in elements: the stride's bits 32 to 43 at bits 0 to 11, as the vendor
// header has them (TPC_IO_REG_SPACE_GEN6.h; the bits at 16 belong to the SIZE), the size's high bits 0. The program still
// forms 32 bit element offsets (vendor simulator), so a tensor over 2^32 elements needs a base of its own a part.
inline uint32_t tpc_stride_high(uint64_t stride) noexcept { return static_cast<uint32_t>(stride >> 32u) & 0xFFFu; }

inline ::ge::BlockTpcTensor tpc_tensor_1d(uint64_t dev_va,
                                          ::ge::TpcTensorDataType dt,
                                          uint32_t dim0_size,
                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32u);
    t.tensor_config  = tpc_tensor_config(dt, 0u, bypass_l0);
    t.dim_0_size     = std::max(1u, dim0_size);
    t.dim_0_stride   = 1u;
    t.dim_1_size     = 1u;
    t.dim_1_stride   = t.dim_0_size;
    t.dim_2_size     = 1u;
    t.dim_3_size     = 1u;
    t.dim_4_size     = 1u;
    return t;
}

inline ::ge::BlockTpcTensor tpc_tensor_2d(uint64_t dev_va,
                                          ::ge::TpcTensorDataType dt,
                                          uint32_t dim0_size,
                                          uint32_t dim1_size,
                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = tpc_tensor_1d(dev_va, dt, dim0_size, bypass_l0);
    const uint32_t d1      = std::max(1u, dim1_size);
    t.tensor_config        = tpc_tensor_config(dt, (d1 > 1u) ? 1u : 0u, bypass_l0);
    t.dim_1_size           = d1;
    t.dim_1_stride         = t.dim_0_size;
    return t;
}

inline ::ge::BlockTpcTensor tpc_tensor_3d(uint64_t dev_va,
                                          ::ge::TpcTensorDataType dt,
                                          uint32_t dim0_size,
                                          uint32_t dim1_size,
                                          uint32_t dim2_size,
                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    const uint32_t d2      = std::max(1u, dim2_size);
    const uint32_t last_d  = (d2 > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u);
    t.tensor_config        = tpc_tensor_config(dt, last_d, bypass_l0);
    t.dim_2_size           = d2;
    t.dim_2_stride         = t.dim_0_size * t.dim_1_size;
    return t;
}

inline ::ge::BlockTpcTensor tpc_tensor_4d(uint64_t dev_va,
                                          ::ge::TpcTensorDataType dt,
                                          uint32_t dim0_size,
                                          uint32_t dim1_size,
                                          uint32_t dim2_size,
                                          uint32_t dim3_size,
                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = tpc_tensor_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    const uint32_t d3      = std::max(1u, dim3_size);
    const uint32_t last_d  = (d3 > 1u) ? 3u : ((t.dim_2_size > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u));
    t.tensor_config        = tpc_tensor_config(dt, last_d, bypass_l0);
    t.dim_3_size           = d3;
    t.dim_3_stride         = t.dim_0_size * t.dim_1_size * t.dim_2_size;
    return t;
}

inline ::ge::BlockTpcTensor tpc_tensor_2d_strided(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim1_stride,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    t.dim_1_stride         = std::max(t.dim_0_size, dim1_stride);
    return t;
}

// Strides as given (at least 1): overlapped and broadcast views are allowed.
inline ::ge::BlockTpcTensor tpc_tensor_3d_strided(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim1_stride,
                                                  uint32_t dim2_size,
                                                  uint32_t dim2_stride,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = tpc_tensor_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    t.dim_1_stride         = std::max(1u, dim1_stride);
    t.dim_2_stride         = std::max(1u, dim2_stride);
    return t;
}

inline ::ge::BlockTpcTensor tpc_tensor_4d_strided(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim2_size,
                                                  uint32_t dim3_size,
                                                  uint32_t dim1_stride,
                                                  uint32_t dim2_stride,
                                                  uint32_t dim3_stride,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = tpc_tensor_4d(dev_va, dt, dim0_size, dim1_size, dim2_size, dim3_size, bypass_l0);
    t.dim_1_stride         = std::max(1u, dim1_stride);
    t.dim_2_stride         = std::max(1u, dim2_stride);
    t.dim_3_stride         = std::max(1u, dim3_stride);
    return t;
}

inline uint64_t tpc_tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
    return static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
}

// The fixed last dim encoding (kept by name, see the head comment): 3d names dim 2 as last whatever the sizes.
inline ::ge::BlockTpcTensor tpc_tensor_3d_fixed_last(uint64_t dev_va,
                                                     ::ge::TpcTensorDataType dt,
                                                     uint32_t dim0_size,
                                                     uint32_t dim1_size,
                                                     uint32_t dim2_size,
                                                     bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    t.tensor_config        = tpc_tensor_config(dt, 2u, bypass_l0);
    t.dim_2_size           = std::max(1u, dim2_size);
    t.dim_2_stride         = t.dim_0_size * t.dim_1_size;
    return t;
}

// 4d names dim 3 as last whatever the sizes.
inline ::ge::BlockTpcTensor tpc_tensor_4d_fixed_last(uint64_t dev_va,
                                                     ::ge::TpcTensorDataType dt,
                                                     uint32_t dim0_size,
                                                     uint32_t dim1_size,
                                                     uint32_t dim2_size,
                                                     uint32_t dim3_size,
                                                     bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = tpc_tensor_3d_fixed_last(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    t.tensor_config        = tpc_tensor_config(dt, 3u, bypass_l0);
    t.dim_3_size           = std::max(1u, dim3_size);
    t.dim_3_stride         = t.dim_0_size * t.dim_1_size * t.dim_2_size;
    return t;
}

// Strided 3d of the fixed last dim encoding: strides raised to at least dense (sizes before strides).
inline ::ge::BlockTpcTensor tpc_tensor_3d_strided_fixed_last(uint64_t dev_va,
                                                             ::ge::TpcTensorDataType dt,
                                                             uint32_t dim0_size,
                                                             uint32_t dim1_size,
                                                             uint32_t dim2_size,
                                                             uint32_t dim1_stride,
                                                             uint32_t dim2_stride,
                                                             bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = tpc_tensor_3d_fixed_last(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    t.dim_1_stride         = std::max(t.dim_0_size, dim1_stride);
    t.dim_2_stride         = std::max(t.dim_1_stride * t.dim_1_size, dim2_stride);
    return t;
}

// The raw form: sizes and strides as given, the last dim named by the caller (3d: dim 2, 4d: dim 3 whatever the
// sizes). The per op launch paths of the runners and the attention parts build their descriptors with these names.
namespace raw_tensor {

inline ::ge::BlockTpcTensor make_tpc_tensor_nd(uint64_t dev_va,
                                               ::ge::TpcTensorDataType dt,
                                               uint32_t last_dim,
                                               const std::array<uint32_t, 5>& sizes,
                                               const std::array<uint32_t, 5>& strides,
                                               bool bypass_l0_cache = false) noexcept {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu)
                     | (0x1Fu << 8)
                     | ((last_dim & 0x7u) << 16)
                     | (bypass_l0_cache ? (1u << 25) : 0u);
    t.dim_0_size = sizes[0]; t.dim_0_stride = strides[0];
    t.dim_1_size = sizes[1]; t.dim_1_stride = strides[1];
    t.dim_2_size = sizes[2]; t.dim_2_stride = strides[2];
    t.dim_3_size = sizes[3]; t.dim_3_stride = strides[3];
    t.dim_4_size = sizes[4]; t.dim_4_stride = strides[4];
    return t;
}

inline ::ge::BlockTpcTensor make_tpc_1d(uint64_t va, ::ge::TpcTensorDataType dt, uint32_t d0) noexcept {
    return make_tpc_tensor_nd(va, dt, 0u, {d0, 1, 1, 1, 1}, {1, d0, 0, 0, 0});
}

inline ::ge::BlockTpcTensor make_tpc_2d_strided(uint64_t va, ::ge::TpcTensorDataType dt,
                                                uint32_t d0, uint32_t d1, uint32_t s1) noexcept {
    return make_tpc_tensor_nd(va, dt, (d1 > 1u) ? 1u : 0u, {d0, d1, 1, 1, 1}, {1, s1, 0, 0, 0});
}

inline ::ge::BlockTpcTensor make_tpc_3d(uint64_t va, ::ge::TpcTensorDataType dt,
                                        uint32_t d0, uint32_t d1, uint32_t d2) noexcept {
    return make_tpc_tensor_nd(va, dt, 2u, {d0, d1, d2, 1, 1}, {1, d0, d0 * d1, 0, 0});
}

inline ::ge::BlockTpcTensor make_tpc_3d_strided(uint64_t va, ::ge::TpcTensorDataType dt,
                                                uint32_t d0, uint32_t d1, uint32_t d2,
                                                uint32_t s1, uint32_t s2) noexcept {
    return make_tpc_tensor_nd(va, dt, 2u, {d0, d1, d2, 1, 1}, {1, s1, s2, 0, 0});
}

inline ::ge::BlockTpcTensor make_tpc_4d(uint64_t va, ::ge::TpcTensorDataType dt,
                                        uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) noexcept {
    return make_tpc_tensor_nd(va, dt, 3u, {d0, d1, d2, d3, 1},
                              {1, d0, d0 * d1, d0 * d1 * d2, 0});
}

}  // namespace raw_tensor

}  // namespace banz::core::chain
