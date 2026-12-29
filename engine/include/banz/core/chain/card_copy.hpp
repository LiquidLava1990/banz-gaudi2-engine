// SPDX-License-Identifier: Apache-2.0
#pragma once
// Bytes between the host and card memory through the card's scratch buffer, a scratch buffer full at a time.
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

namespace ge {
void set_next_temp_chain_pdma_wait(DirectScalCard* card, uint64_t* io_h2d_target, double timeout_ms) noexcept;
} // namespace ge

namespace banz::core::chain {

// The next chain of one use waits on the card for a copy still under way (`io_target`), for this scope only.
struct ScopedTempChainPdmaWait {
    explicit ScopedTempChainPdmaWait(::ge::DirectScalCard* card, uint64_t* io_target, double timeout_ms) noexcept {
        ::ge::set_next_temp_chain_pdma_wait(card, io_target, timeout_ms);
    }
    ~ScopedTempChainPdmaWait() noexcept {
        ::ge::set_next_temp_chain_pdma_wait(nullptr, nullptr, 0.0);
    }
    ScopedTempChainPdmaWait(const ScopedTempChainPdmaWait&) = delete;
    ScopedTempChainPdmaWait& operator=(const ScopedTempChainPdmaWait&) = delete;
};

inline bool copy_d2h(::ge::DirectScalCard& dev, uint64_t src_va, void* dst, size_t bytes, std::string* err) {
    if (bytes == 0u) return true;
    const size_t cap = static_cast<size_t>(dev.scratch_bytes());
    uint8_t* out = static_cast<uint8_t*>(dst);
    for (size_t off = 0u; off < bytes; off += cap) {
        const size_t chunk = std::min(cap, bytes - off);
        if (!dev.memcpy_d2h(dev.scratch_dev_va(), src_va + off, chunk, nullptr, err)) return false;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        std::memcpy(out + off, dev.scratch_host_ptr(), chunk);
    }
    return true;
}

inline bool copy_h2d(::ge::DirectScalCard& dev, uint64_t dst_va, const void* src, size_t bytes, std::string* err) {
    if (bytes == 0u) return true;
    const size_t cap = static_cast<size_t>(dev.scratch_bytes());
    const uint8_t* in = static_cast<const uint8_t*>(src);
    for (size_t off = 0u; off < bytes; off += cap) {
        const size_t chunk = std::min(cap, bytes - off);
        std::memcpy(dev.scratch_host_ptr(), in + off, chunk);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!dev.memcpy_h2d(dst_va + off, dev.scratch_dev_va(), chunk, nullptr, err)) return false;
    }
    return true;
}

}  // namespace banz::core::chain
