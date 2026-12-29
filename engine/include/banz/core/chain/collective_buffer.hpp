// SPDX-License-Identifier: Apache-2.0
#pragma once
// The planned buffer every rank's partial of a collective record sits in: what its binding names "X".
#include "banz/activation_plan.hpp"
#include "banz/step_executor.hpp"

namespace banz::core::chain {

inline const act::PlannedBuffer* collective_buffer(const act::ActivationPlan& plan, const banz::OpDispatchRecord& rec) {
    if (rec.dispatch_idx >= plan.records.size()) return nullptr;
    for (const act::ParamBinding& b : plan.records[rec.dispatch_idx].params) {
        if (b.param == "X" && b.buffer < plan.buffers.size()) return &plan.buffers[b.buffer];
    }
    return nullptr;
}

}  // namespace banz::core::chain
