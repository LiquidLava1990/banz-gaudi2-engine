// The memory a matrix job reads and writes, from its descriptor template. The launch layer lets two jobs of one engine
// overlap only when both carry these ranges and they are disjoint.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <cstdint>

namespace banz {

struct MmeJobRange {
    uint64_t bytes_a = 0ULL;
    uint64_t bytes_b = 0ULL;
    uint64_t bytes_c = 0ULL;
    bool     valid   = false;
};

inline uint64_t mme_type_bytes(ge::MmeDType t) noexcept {
    switch (t) {
    case ge::MmeDType::FP8_143:
    case ge::MmeDType::FP8_152: return 1ULL;
    case ge::MmeDType::BF16:
    case ge::MmeDType::FP16: return 2ULL;
    case ge::MmeDType::FP32: return 4ULL;
    default: return 0ULL;
    }
}

namespace mme_job_detail {

inline bool plain_write(const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw) noexcept {
    constexpr uint32_t kAdd = 0x0Du; // read-modify-write user data: the job also reads its output
    if (ge::MmeDescriptorTemplate::has_store_en1(dw)) return false;
    const uint32_t ud = dw[ge::kGaudi2MmeUserDataDwordIdx];
    return (ud & 0x3Fu) != kAdd && ((ud >> 10) & 0x3Fu) != kAdd;
}

// One output, no address offsets, no read of the output: the ranges below are then all the job touches.
inline bool plain(const ge::MmeDescriptorTemplate& t) noexcept {
    if (t.delta_a != 0 || t.delta_b != 0 || t.delta_c != 0 || t.delta_cout1 != 0) return false;
    if (t.descs.empty()) return plain_write(t.dwords);
    for (const auto& d : t.descs) {
        if (d.delta_a != 0 || d.delta_b != 0 || d.delta_c != 0 || d.delta_cout1 != 0) return false;
        if (!plain_write(d.dwords)) return false;
    }
    return true;
}

} // namespace mme_job_detail

inline MmeJobRange mme_job_range(const ge::MmeDescriptorTemplate& t) noexcept {
    const ge::MmeShapeKey& k   = t.key;
    const uint64_t         in  = mme_type_bytes(k.dtype);
    const uint64_t         out = mme_type_bytes(k.out_dtype);
    if (k.m == 0u || k.k == 0u || k.n == 0u || k.batch != 1u || k.trans_a != 0u || in == 0ULL || out == 0ULL) return {};
    if (k.a_pitch() < k.k || k.c_pitch() < k.n || !mme_job_detail::plain(t)) return {};
    return {(uint64_t(k.m - 1u) * k.a_pitch() + k.k) * in, uint64_t(k.k) * k.n * in,
            (uint64_t(k.m - 1u) * k.c_pitch() + k.n) * out, true};
}

// Clears the ranges of `op` when they are not known: the launch layer then keeps the barrier.
inline void stamp_mme_job_range(ge::ChainOpSpec& op, const MmeJobRange& r) noexcept {
    op.mme_b2b_read_count      = 0u;
    op.mme_b2b_write_count     = 0u;
    op.mme_b2b_footprint_valid = false;
    const uint64_t a = op.mme_addr_a, b = op.mme_addr_b, c = op.mme_addr_c;
    if (!r.valid || a == 0ULL || b == 0ULL || c == 0ULL || op.mme_addr_cout1 != 0ULL) return;
    if (a > UINT64_MAX - r.bytes_a || b > UINT64_MAX - r.bytes_b || c > UINT64_MAX - r.bytes_c) return;
    op.mme_b2b_reads[0]        = {a, a + r.bytes_a};
    op.mme_b2b_reads[1]        = {b, b + r.bytes_b};
    op.mme_b2b_writes[0]       = {c, c + r.bytes_c};
    op.mme_b2b_read_count      = 2u;
    op.mme_b2b_write_count     = 1u;
    op.mme_b2b_footprint_valid = true;
}

// The same with the range of the op's own template; no template: not known.
inline void stamp_mme_job_range_of(ge::ChainOpSpec& op) noexcept {
    stamp_mme_job_range(op, op.mme_tmpl == nullptr ? MmeJobRange{} : mme_job_range(*op.mme_tmpl));
}

} // namespace banz
