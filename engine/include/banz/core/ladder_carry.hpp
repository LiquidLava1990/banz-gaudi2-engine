// What a launch takes along when it goes on in a smaller row bucket's plan (BANZ_CORE_LADDER_ROWS, ladder_row_steps in
// core/prompt_pass.hpp): the arena buffers written before the layer it changes at and read from that layer on, matched
// by name between the two plans, and the card copies that bring the rows still needed to the other plan's places.
//
// Two plans of one rank share one arena, so a copy is only taken when no byte the other plan's step writes before its
// first op (the carried places and its step inputs) touches a byte still to be read; else the launch stays whole.
// Rows past the needed ones (the smaller bucket's padding) get the launch's first rows: no reader takes them, but every
// row the kernels touch then holds real numbers.
#pragma once

#include "banz/activation_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace banz::core {

// A buffer as the two plans place it. `lanes`: 1 when a row's bytes lie together; else the buffer holds that many
// values a row with the rows of one value together (the row runs fastest), row_bytes then being one value's.
struct CarriedBuffer {
    std::string name;
    uint64_t    from      = 0u;  // card address or arena offset in the plan it leaves
    uint64_t    to        = 0u;
    uint64_t    row_bytes = 0u;
    uint32_t    lanes     = 1u;
};

struct CardCopy {
    uint64_t from  = 0u;
    uint64_t to    = 0u;
    uint64_t bytes = 0u;
    bool     operator==(const CardCopy&) const = default;
};

// A plan as the carry reads it: its rows and the first op of the layer the launch changes at.
struct CarryPlan {
    const act::ActivationPlan& plan;
    uint32_t                   rows = 0u;
    size_t                     cut  = 0u;
};

// Whether a record of `plan` from op `cut` on reads buffer `buffer`.
inline bool read_from_op(const act::ActivationPlan& plan, size_t buffer, size_t cut) {
    for (size_t i = cut; i < plan.records.size(); ++i) {
        for (const act::ParamBinding& p : plan.records[i].params) {
            const bool reads = p.role == act::Role::In || p.role == act::Role::InOut || p.role == act::Role::StepIn;
            if (reads && p.buffer == buffer) return true;
        }
    }
    return false;
}

constexpr bool bytes_meet(uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes) noexcept {
    return a < b + b_bytes && b < a + a_bytes;
}

// The first name whose bytes the copies or the step inputs of `to` would write over before they are read; empty: none.
inline std::string carry_overlap(const std::vector<CarriedBuffer>& carried, const CarryPlan& from, const CarryPlan& to) {
    for (const CarriedBuffer& c : carried) {
        const uint64_t held = c.row_bytes * c.lanes * from.rows;
        for (const act::PlannedBuffer& b : to.plan.buffers) {
            const bool written = b.kind == act::Role::StepIn || std::any_of(carried.begin(), carried.end(), [&](const auto& o) {
                                     return o.name == b.name;
                                 });
            if (written && bytes_meet(c.from, held, b.offset, b.bytes)) return c.name + " by " + b.name;
        }
    }
    return {};
}

// The buffers a launch carries from `from` to `to`, as arena offsets; `lanes_of(name)` is a buffer's lanes. False with
// `err` when a buffer has no twin, does not split into rows alike, or would be written over (carry_overlap).
inline bool ladder_carry(const CarryPlan& from, const CarryPlan& to,
                         const std::function<uint32_t(const std::string&)>& lanes_of, std::vector<CarriedBuffer>& out,
                         std::string* err) {
    const auto fail = [err](const std::string& why) { return err != nullptr ? (*err = why, false) : false; };
    out.clear();
    if (from.cut == 0u || to.cut == 0u || to.rows == 0u || to.rows >= from.rows) return fail("no smaller plan to go on in");
    for (size_t i = 0u; i < to.plan.buffers.size(); ++i) {
        const act::PlannedBuffer& b = to.plan.buffers[i];
        if (b.kind == act::Role::StepIn || b.first >= to.cut || !read_from_op(to.plan, i, to.cut)) continue;
        const act::PlannedBuffer* a     = from.plan.find(b.name);
        const uint32_t            lanes = std::max(1u, lanes_of(b.name));
        const uint64_t            row   = b.bytes / to.rows / lanes;
        if (a == nullptr || row == 0u || row * lanes * to.rows != b.bytes || row * lanes * from.rows != a->bytes) {
            return fail(b.name + " has no twin of the same rows");
        }
        out.push_back({b.name, a->offset, b.offset, row, lanes});
    }
    if (out.empty()) return fail("nothing crosses the layer: not a stack this plan knows");
    const std::string over = carry_overlap(out, from, to);
    return over.empty() || fail("it would write over " + over);
}

// The copies of rows [first, first + rows) of each carried buffer to rows 0 on, then of the launch's first rows into
// the padding up to `to_rows`.
inline std::vector<CardCopy> carry_copies(std::span<const CarriedBuffer> carried, uint32_t from_rows, uint32_t to_rows,
                                          uint32_t first, uint32_t rows) {
    std::vector<CardCopy> out;
    if (rows == 0u || rows > to_rows || to_rows > from_rows || uint64_t(first) + rows > from_rows) return out;
    for (const CarriedBuffer& c : carried) {
        for (uint32_t lane = 0u; lane < c.lanes; ++lane) {
            const uint64_t from = c.from + c.row_bytes * from_rows * lane, to = c.to + c.row_bytes * to_rows * lane;
            out.push_back({from + c.row_bytes * first, to, c.row_bytes * rows});
            if (rows < to_rows) out.push_back({from, to + c.row_bytes * rows, c.row_bytes * (to_rows - rows)});
        }
    }
    return out;
}

}  // namespace banz::core
