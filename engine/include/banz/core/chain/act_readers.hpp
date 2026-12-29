// SPDX-License-Identifier: Apache-2.0
#pragma once
// Who reads and writes a step's planned buffers: the questions every part asks that lets one op do a neighbour's work
// (is this reader the only one, does anything touch these bytes in between). Header only, no switch.
#include "banz/activation_plan.hpp"
#include "banz/core/chain/part_ops.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace banz::core::chain {

inline constexpr size_t kNoOp = static_cast<size_t>(-1);

struct BufferUse {
    bool reads  = false;
    bool writes = false;
};

// Weights, layouts of another module and step inputs are no buffers of the arena's life cycle.
inline bool is_arena_role(act::Role r) noexcept {
    return r != act::Role::Weight && r != act::Role::External && r != act::Role::StepIn;
}

inline BufferUse use_of_buffer(const act::RecordBinding& rec, uint32_t buffer) noexcept {
    BufferUse u;
    for (const act::ParamBinding& pb : rec.params) {
        if (pb.buffer != buffer || !is_arena_role(pb.role)) continue;
        u.reads  = u.reads || pb.role == act::Role::In || pb.role == act::Role::InOut;
        u.writes = u.writes || pb.role == act::Role::Out || pb.role == act::Role::InOut;
    }
    return u;
}

// The buffer the op at `pos` writes as `param`, -1: none.
inline int32_t out_buffer_of(const act::ActivationPlan& plan, size_t pos, std::string_view param) noexcept {
    if (pos >= plan.records.size()) return -1;
    for (const act::ParamBinding& pb : plan.records[pos].params) {
        if (pb.param == param && (pb.role == act::Role::Out || pb.role == act::Role::InOut)) {
            return static_cast<int32_t>(pb.buffer);
        }
    }
    return -1;
}

// Every op that reads what the op at `pos` left in `buffer`, up to the next writer.
inline void collect_readers(const act::ActivationPlan& plan, size_t pos, int32_t buffer, std::vector<size_t>& readers) {
    readers.clear();
    if (buffer < 0) return;
    for (size_t k = pos + 1u; k < plan.records.size(); ++k) {
        const BufferUse u = use_of_buffer(plan.records[k], static_cast<uint32_t>(buffer));
        if (u.reads) readers.push_back(k);
        if (u.writes) break;
    }
}

// The one op that reads what `pos` writes as `param`; kNoOp: none or several.
inline size_t sole_reader(const act::ActivationPlan& plan, size_t pos, std::string_view param) noexcept {
    const int32_t buffer = out_buffer_of(plan, pos, param);
    if (buffer < 0) return kNoOp;
    size_t found = kNoOp;
    for (size_t k = pos + 1u; k < plan.records.size(); ++k) {
        const BufferUse u = use_of_buffer(plan.records[k], static_cast<uint32_t>(buffer));
        if (u.reads && found != kNoOp) return kNoOp;
        if (u.reads) found = k;
        if (u.writes) break;
    }
    return found;
}

// True when no op of [first, last) reads or writes a byte of [va, va + bytes) in the arena at `arena`.
inline bool span_untouched(const act::ActivationPlan& plan, uint64_t arena, size_t first, size_t last, uint64_t va,
                           uint64_t bytes) noexcept {
    if (bytes == 0ULL) return false;
    for (size_t k = first; k < last && k < plan.records.size(); ++k) {
        for (const act::ParamBinding& pb : plan.records[k].params) {
            if (!is_arena_role(pb.role) || pb.buffer >= plan.buffers.size()) continue;
            const act::PlannedBuffer& b = plan.buffers[pb.buffer];
            if (part_ops::ranges_overlap(arena + b.offset, b.bytes, va, bytes)) return false;
        }
    }
    return true;
}

// The same for writers only; a write into a buffer the plan does not know counts as one.
inline bool span_unwritten(const act::ActivationPlan& plan, uint64_t arena, size_t first, size_t last, uint64_t va,
                           uint64_t bytes) noexcept {
    for (size_t k = first; k < last && k < plan.records.size(); ++k) {
        for (const act::ParamBinding& pb : plan.records[k].params) {
            if (pb.role != act::Role::Out && pb.role != act::Role::InOut) continue;
            if (pb.buffer >= plan.buffers.size()) return false;
            const act::PlannedBuffer& b = plan.buffers[pb.buffer];
            if (part_ops::ranges_overlap(va, bytes, arena + b.offset, b.bytes)) return false;
        }
    }
    return true;
}

// The last op of [first, pos) that wrote what the op at `pos` reads as `param` (its buffer or bytes of it); kNoOp:
// none, the bytes come from before the step or before `first`.
inline size_t last_writer_before(const act::ActivationPlan& plan, size_t first, size_t pos,
                                 std::string_view param) noexcept {
    if (pos >= plan.records.size()) return kNoOp;
    uint32_t buffer = UINT32_MAX;
    for (const act::ParamBinding& pb : plan.records[pos].params) {
        if (pb.param != param || pb.role != act::Role::In) continue;
        buffer = pb.buffer;
        break;
    }
    if (buffer >= plan.buffers.size()) return kNoOp;
    const act::PlannedBuffer& mine = plan.buffers[buffer];
    for (size_t k = pos; k > first; --k) {
        for (const act::ParamBinding& pb : plan.records[k - 1u].params) {
            if (pb.role != act::Role::Out && pb.role != act::Role::InOut) continue;
            if (pb.buffer == buffer) return k - 1u;
            if (pb.buffer >= plan.buffers.size()) continue;
            const act::PlannedBuffer& b = plan.buffers[pb.buffer];
            if (part_ops::ranges_overlap(b.offset, b.bytes, mine.offset, mine.bytes)) return k - 1u;
        }
    }
    return kNoOp;
}

}  // namespace banz::core::chain
