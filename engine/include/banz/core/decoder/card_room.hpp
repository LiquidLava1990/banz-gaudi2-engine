// SPDX-License-Identifier: Apache-2.0
// The memory a rank's card has left: the usable budget less all this rank took of it, the rule the other runners report
// by. The HTTP server reads it from every ended chat and refuses new ones under its reserve. Model free.
#pragma once

#include "banz/layer_graph.hpp"
#include "banz/load/weight_upload.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <utility>

namespace banz::core::decoder {

class CardRoom {
public:
    void take(uint64_t bytes) noexcept { taken_ += bytes; }

    // `ops` with every allocation counted, those of a later step size too. A rank gives nothing back before it closes.
    weights::DmaOps counted(weights::DmaOps ops) {
        ops.alloc = [this, inner = std::move(ops.alloc)](uint64_t bytes, uint64_t& va, std::string* err) {
            if (!inner(bytes, va, err)) return false;
            take(bytes);
            return true;
        };
        return ops;
    }

    uint64_t free_bytes() const noexcept {
        const uint64_t taken = taken_;
        return taken < ge::kGaudi2UsableHbmBytes ? ge::kGaudi2UsableHbmBytes - taken : 0u;
    }

private:
    std::atomic<uint64_t> taken_{0u};
};

}  // namespace banz::core::decoder
