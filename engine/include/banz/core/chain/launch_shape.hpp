// SPDX-License-Identifier: Apache-2.0
#pragma once
// What a check of any kernel's TPC launch asks first: a kernel, the count of tensors and words it reads, an address in
// each tensor, a grid without an empty dimension. `who` names the kernel in a refusal's text. No model.
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace banz::core::chain {

inline uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept { return (uint64_t(t.base_addr_high) << 32) | t.base_addr_low; }
inline uint32_t tensor_dtype(const ::ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; }

// `why` behind the kernel's name into `err`; false.
inline bool refuse_launch(std::string* err, const char* who, const std::string& why) {
    if (err != nullptr) *err = std::string(who) + ": " + why;
    return false;
}

// A kernel without lookup tables, `tensors` tensors, all with an address, and `srfs` words.
inline bool launch_whole(const ::ge::TpcLaunchParams& p, const char* who, size_t tensors, size_t srfs, std::string* err) {
    if (p.kernel_text_hbm_va == 0u) return refuse_launch(err, who, "null kernel_text_hbm_va");
    if (p.small_vlm) return refuse_launch(err, who, "small_vlm must be false (meta4=0x00 LUT-free kernel)");
    if (p.wr_rate_limit_rst_token == 0u || p.rd_rate_limit_rst_token == 0u) return refuse_launch(err, who, "rate_limit_rst_token must be non-zero");
    if (p.tensors.size() != tensors) return refuse_launch(err, who, "expected exactly " + std::to_string(tensors) + " tensors");
    if (p.srfs.size() != srfs) return refuse_launch(err, who, "expected exactly " + std::to_string(srfs) + " SRFs");
    for (size_t i = 0u; i < tensors; ++i) {
        if (tensor_va(p.tensors[i]) == 0u) return refuse_launch(err, who, "tensor " + std::to_string(i) + " has null VA");
    }
    return true;
}

inline bool grid_whole(const ::ge::TpcLaunchParams& p, const char* who, std::string* err) {
    for (int d = 0; d < 5; ++d) {
        if (p.grid_size[d] == 0u || p.box_size[d] == 0u) return refuse_launch(err, who, "zero grid_size or box_size");
    }
    return true;
}

// The launch's index space: n0 x n1, cut into boxes of b0 x b1.
inline void set_grid(::ge::TpcLaunchParams& p, uint32_t n0, uint32_t b0, uint32_t n1 = 1u, uint32_t b1 = 1u) noexcept {
    for (int d = 0; d < 5; ++d) p.grid_size[d] = p.box_size[d] = 1u;
    p.grid_size[0] = n0, p.box_size[0] = b0;
    p.grid_size[1] = n1, p.box_size[1] = b1;
}

}  // namespace banz::core::chain
