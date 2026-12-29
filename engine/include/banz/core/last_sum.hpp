// SPDX-License-Identifier: Apache-2.0
#pragma once
// The last all-reduce of a plan and when it may return before its sends have read the caller's bytes. No model: the
// experts' sum is known by the name the caller gives it.
#include "banz/step_executor.hpp"

#include <climits>
#include <cstdint>
#include <string_view>

namespace banz::core {

// The plan's last all-reduce: its dispatch index (UINT32_MAX when none) and, when it is the sum of the
// experts' output (`experts_sum`), its layer (INT32_MIN otherwise), which a sum started early knows it by.
struct LastAllreduce {
    uint32_t idx       = UINT32_MAX;
    int32_t  ffn_layer = INT32_MIN;
};

inline LastAllreduce last_allreduce(const StepExecTrace& trace, std::string_view experts_sum = "ffn_allreduce") noexcept {
    LastAllreduce last;
    for (size_t i = trace.ops.size(); i-- > 0u && last.idx == UINT32_MAX;) {  // from the end: every step asks
        const StepOpKind k = trace.ops[i].op_kind;
        if (k == StepOpKind::ALLREDUCE_NIC || k == StepOpKind::ALLREDUCE_SHM) last.idx = static_cast<uint32_t>(i);
    }
    if (last.idx != UINT32_MAX && trace.ops[last.idx].op_name == experts_sum) {
        last.ffn_layer = trace.ops[last.idx].layer_idx;
    }
    return last;
}

// Whether an all-reduce may leave its reduction to its reader. The plan holds an in place buffer only to its own end;
// between crew orders every peer has finished (the rank crew keeps one order out), but inside one order the rank can run
// the plan again or another plan on its arena (prompt chunks, draft stages) before the peers have read the bytes. So the
// last all-reduce of a plan defers only when its wire is a staging copy; else it takes the in place path, whose fence
// also counts its own sends.
inline bool ksob_may_defer(bool is_last, bool staged) noexcept {
    return !is_last || staged;
}

// Per step count of the plan's last all-reduce calls: returned early (each must be on a staging copy) or waited.
struct LastArCount {
    uint32_t early        = 0u;
    uint32_t early_staged = 0u;
    uint32_t waited       = 0u;

    void note(bool deferred, bool staged) noexcept {
        early += deferred ? 1u : 0u;
        early_staged += (deferred && staged) ? 1u : 0u;
        waited += deferred ? 0u : 1u;
    }
};

}  // namespace banz::core
