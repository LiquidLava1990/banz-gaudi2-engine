// The pair table's word rows (PairTables::succ) once more in BF16, for tables a pack holds in BF16: every FP32 value
// has a zero low half then, so a widened row is the same row, and a walk step reads half the bytes from memory (the
// rows are cold: a walk's time is mostly their load). Refused when any value needs FP32, when the rank is no multiple
// of 64, without AVX-512, or when the caller's dot product adds up in another order than half_dot.
#pragma once

#include "banz/core/drafts/spec_verify.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace banz::core::drafts {

using DotFn = float (*)(const float*, const float*, uint32_t) noexcept;

// The order of sums half_dot uses, on FP32 rows (n a multiple of 64): 4 vectors of 16 lanes, fused, added at the end.
float half_order_dot(const float* a, const float* b, uint32_t n) noexcept;

class HalfRows {
public:
    // nullptr when refused (see above); the rows sit on huge pages where the host has them free.
    static std::shared_ptr<const HalfRows> make(const banz::spec::PairTables& t, DotFn dot);

    DotFn           dot() const noexcept { return dot_; }
    const uint16_t* row(int32_t id) const noexcept { return rows_.get() + size_t(id) * rank_; }
    // The caller's dot(pred, succ row of `id`), bit for bit.
    float pair(const float* pred, int32_t id) const noexcept;

private:
    std::shared_ptr<uint16_t[]> rows_;
    uint32_t                    rank_ = 0u;
    DotFn                       dot_  = nullptr;
};

}  // namespace banz::core::drafts
