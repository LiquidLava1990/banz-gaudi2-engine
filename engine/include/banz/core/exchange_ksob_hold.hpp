// kSob's side of the common plan rule (act::mark_returns_before_sent, OpDispatchRecord::returns_before_sent): which
// all-reduce may return before its sends have read the caller's bytes, and when the last all-reduce of a plan may not
// take that early return.
#pragma once

#include "banz/core/switch_text.hpp"
#include "banz/activation_plan.hpp"
#include "banz/step_executor.hpp"
#include "banz/core/exchange_ksob.hpp"
#include "banz/core/last_sum.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace banz::dsv41 {

// kSob's fact, read once when the plan is built (kSob reads the same switches once at its init): a RoCE all-reduce of
// at least `elems` elements may return before its sends have read the caller's buffer. Only the deferred fused reduce
// does (Dsv41KsobAllReduce::can_defer_reduce): it needs BANZ_DSV41_ROCE_FUSED_REDUCE on and at most
// BANZ_DSV41_ROCE_FUSED_REDUCE_MAX_BYTES on the wire, and a wire element is at least 2 bytes; every larger payload
// takes RS+AG or the overlap rule's TX wait in place, which wait for their own sends. RS+AG readiness and the slot
// sizes, unknown before kSob opens, can only turn a true into a wait. An FP32 wire (4 bytes) holds rows 26 to 51 at
// hidden 5120 without need. A shared memory all-reduce has no fact of its own here and stays held.
inline act::ReturnsBeforeSent ksob_returns_before_sent() {
    const bool     fused   = roce_ksob_fused_reduce_on();
    const uint64_t ceiling = roce_ksob_fused_reduce_max_bytes();
    return [fused, ceiling](const OpDispatchRecord& rec, uint64_t elems) {
        if (rec.op_kind != StepOpKind::ALLREDUCE_NIC) return true;
        return fused && elems * sizeof(uint16_t) <= ceiling;
    };
}

using ::banz::core::ksob_may_defer;
using ::banz::core::last_allreduce;
using ::banz::core::LastAllreduce;
using ::banz::core::LastArCount;

// BANZ_DSV41_HOLD_LOG=1 prints one line a step on rank 0 (off by default, a card check's log).
inline bool hold_log_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_HOLD_LOG"); }

inline void print_last_ar(const LastArCount& c, uint32_t rank, uint32_t rows) {
    if (rank != 0u || c.early + c.waited == 0u || !hold_log_on()) return;
    std::fprintf(stderr, "[HOLD] rows=%u last_ar early=%u staged=%u waited=%u\n", rows,
                 c.early, c.early_staged, c.waited);
}

} // namespace banz::dsv41
