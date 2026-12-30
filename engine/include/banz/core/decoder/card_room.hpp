// SPDX-License-Identifier: Apache-2.0
// The memory a rank's card has left: the usable budget less all this rank took of it, the rule the other runners report
// by. The HTTP server reads it from every ended chat and refuses new ones under its reserve. Model free.
#pragma once

#include "banz/layer_graph.hpp"
#include "banz/load/weight_upload.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace banz::core::decoder {

class CardRoom {
public:
    void take(uint64_t bytes) noexcept { taken_ += bytes; }

    void give_back(uint64_t bytes) noexcept {
        uint64_t cur = taken_.load(std::memory_order_relaxed);
        while (true) {
            const uint64_t next = bytes < cur ? cur - bytes : 0u;
            if (taken_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
        }
    }

    // `ops` with every allocation and release counted, including evicted step sizes.
    weights::DmaOps counted(weights::DmaOps ops) {
        ops.alloc = [this, inner = std::move(ops.alloc)](uint64_t bytes, uint64_t& va, std::string* err) {
            if (!inner(bytes, va, err)) return false;
            {
                std::lock_guard<std::mutex> lock(mu_);
                sizes_[va] = bytes;
            }
            take(bytes);
            return true;
        };
        if (ops.release) {
            ops.release = [this, inner = std::move(ops.release)](uint64_t va) {
                uint64_t bytes = 0u;
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    const auto                  it = sizes_.find(va);
                    if (it != sizes_.end()) {
                        bytes = it->second;
                        sizes_.erase(it);
                    }
                }
                if (bytes > 0u) give_back(bytes);
                inner(va);
            };
        }
        return ops;
    }

    uint64_t free_bytes() const noexcept {
        const uint64_t taken = taken_;
        return taken < ge::kGaudi2UsableHbmBytes ? ge::kGaudi2UsableHbmBytes - taken : 0u;
    }

private:
    std::atomic<uint64_t>                 taken_{0u};
    std::mutex                            mu_;
    std::unordered_map<uint64_t, uint64_t> sizes_;
};

}  // namespace banz::core::decoder
