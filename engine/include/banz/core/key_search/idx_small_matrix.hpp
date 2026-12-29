// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace banz::core::key_search::small_matrix {

inline bool enabled(const char* value) noexcept {
    return value != nullptr && std::strcmp(value, "1") == 0;
}

inline bool on() noexcept {
    static const bool value = enabled(std::getenv("BANZ_CORE_IDX_SMALL_MATRIX"));
    return value;
}

template <class Tensor>
bool dense_q(const Tensor& q, uint32_t dim, uint32_t rows) noexcept {
    return q.dim_0_size == dim && q.dim_1_stride == dim && q.dim_2_stride == dim * q.dim_1_size &&
           q.dim_2_size >= rows;
}

struct Step {
    const int32_t* positions = nullptr;
    size_t positions_n = 0;
    const int32_t* slots = nullptr;
    size_t slots_n = 0;
};

struct Layout {
    uint32_t tile = 0;
    uint32_t live = 0;
    bool mixed = false;
    bool needs_shared_table = false;
};

// Every boundary must fall between tiles. Never round a Q read or a score write
// past the physical rows. Without slots we require a single table at dispatch.
inline Layout layout(bool opt_in, uint32_t rows, Step step) noexcept {
    if (!opt_in || rows == 0 || rows >= 64 || !step.positions || step.positions_n < rows) return {};
    uint32_t live = 0;
    while (live < rows && step.positions[live] >= 0) ++live;
    if (live == 0) return {};
    for (uint32_t r = live; r < rows; ++r)
        if (step.positions[r] != -1) return {};
    Layout out{std::gcd(rows, live), live, false, !step.slots && live > 1};
    if (step.slots) {
        if (step.slots_n < live) return {};
        for (uint32_t r = 0; r < live; ++r) {
            if (step.slots[r] < 0) return {};
            if (r && step.slots[r] != step.slots[r - 1]) {
                out.tile = std::gcd(out.tile, r);
                out.mixed = true;
            }
        }
    }
    return out;
}

inline bool valid_run(Layout shape, uint32_t tile, uint32_t live, uint32_t bt_rows,
                      uint32_t slots, uint32_t full_slots) noexcept {
    return shape.tile && shape.tile == tile && shape.live == live &&
           ((!shape.mixed && bt_rows == 1) || (!shape.needs_shared_table && bt_rows >= live)) &&
           slots && slots <= full_slots && slots % 128 == 0;
}

// Zero reach drives the existing explicit BF16 negative infinity fill. A
// padded tile never issues a gather, a Q read or a normal reduce.
inline bool reaches(Layout shape, Step step, uint32_t rows, uint32_t ratio, uint32_t slots,
                    uint64_t capacity, std::vector<uint32_t>& out) {
    if (!ratio || !capacity || !shape.tile || rows % shape.tile || shape.live % shape.tile ||
        !shape.live || shape.live > rows || !step.positions || step.positions_n < rows) return false;
    out.assign(rows / shape.tile, 0u);
    for (uint32_t r = 0; r < shape.live; ++r) {
        const uint32_t n = std::min(slots, (uint32_t(step.positions[r]) + 1u) / ratio);
        if (n > capacity) return false;
        auto& reach = out[r / shape.tile];
        reach = std::max(reach, n);
    }
    return true;
}

}  // namespace banz::core::key_search::small_matrix
