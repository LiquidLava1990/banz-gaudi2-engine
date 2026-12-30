// Core step chain: a prepared chain whose image lives in host memory (host_shared slices, or CPU copies on the host)
// and is patched in place before a launch. The model gives its patch table (sites found by the core scanner) and its
// patch values; with `kDelta` the chain remembers the last values, skips a patch of equal values and hands the last
// values to the table so it writes only what changed. A model adds its own fields by deriving. Header only.
#pragma once

#include "banz/core/chain/host_ecb_arena.hpp"
#include "banz/hw_direct_scal.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace banz::core {

namespace chain_patch {

template <typename Values, bool kDelta>
struct LastValues {};

template <typename Values>
struct LastValues<Values, true> {
    Values last_applied{};
    bool   has_last_applied = false;
};

}  // namespace chain_patch

template <typename Table, typename Values, bool kDelta = false>
struct PatchedHostChain : chain_patch::LastValues<Values, kDelta> {
    std::vector<uint8_t> tpc_cpu_copy;
    std::vector<uint8_t> mme_cpu_copy;
    uint8_t*                     tpc_host_ptr   = nullptr;
    uint8_t*                     mme_host_ptr   = nullptr;
    ::banz::core::HostEcbSlice   tpc_host_slice{};
    ::banz::core::HostEcbSlice   mme_host_slice{};
    ::ge::PreparedChain  prepared{};
    Table                patches{};
    uint32_t             op_count      = 0u;
    uint32_t             tpc_op_count  = 0u;
    uint32_t             mme_op_count  = 0u;
    uint32_t             barrier_count = 0u;
    uint64_t             uniform_isa   = 0ULL;   // the one kernel every TPC engine starts and ends on, 0 when mixed
    bool                 warm_entry    = false;  // entered without the instruction cache invalidate
    bool                 valid         = false;

    uint8_t* tpc_mutable_ptr() noexcept {
        return (tpc_host_ptr != nullptr) ? tpc_host_ptr : (tpc_cpu_copy.empty() ? nullptr : tpc_cpu_copy.data());
    }
    uint8_t* mme_mutable_ptr() noexcept {
        return (mme_host_ptr != nullptr) ? mme_host_ptr : (mme_cpu_copy.empty() ? nullptr : mme_cpu_copy.data());
    }
    bool   tpc_writable() const noexcept { return tpc_host_ptr != nullptr || !tpc_cpu_copy.empty(); }
    size_t tpc_bytes() const noexcept { return prepared.tpc_image_bytes; }
    size_t mme_bytes() const noexcept { return prepared.mme_image_bytes; }
    size_t image_bytes() const noexcept { return tpc_bytes() + mme_bytes(); }

    bool patch(const Values& vals, size_t* patched_count = nullptr) noexcept {
        if (!valid) return false;
        if constexpr (kDelta) {
            if (this->has_last_applied && this->last_applied == vals) return true;
            const Values* prev = this->has_last_applied ? &this->last_applied : nullptr;
            if (!patches.apply(tpc_mutable_ptr(), tpc_bytes(), mme_mutable_ptr(), mme_bytes(), vals, patched_count,
                               prev)) {
                return false;
            }
            this->last_applied     = vals;
            this->has_last_applied = true;
            return true;
        } else {
            return patches.apply(tpc_mutable_ptr(), tpc_bytes(), mme_mutable_ptr(), mme_bytes(), vals, patched_count);
        }
    }
};

}  // namespace banz::core
