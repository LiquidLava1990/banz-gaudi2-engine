// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_LADDER_ROWS on a rank's launches: a prompt launch goes on in a smaller row bucket's plan once the rows its
// next layers need fit it (banz/core/prompt_pass.hpp ladder_row_steps, banz/core/ladder_carry.hpp). Off by default: one
// leg, the whole launch. No model: `R` is the caller's rank (chat_memory.hpp, bucket_plans.hpp), and it says by
// functions found beside its own type
//   carried_lanes(r, name)              the lanes of a carried buffer (banz/core/ladder_carry.hpp)
//   carry_block_list(r, from, to, out)  a list a layer below the change made, which each plan holds for itself
//   card_copy(r, bucket, to, from, bytes, err)  a bit exact copy on the card
#pragma once

#include "banz/core/ladder_carry.hpp"
#include "banz/core/session/bucket_plans.hpp"
#include "banz/core/session/launch_ladder.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

// The layers a launch may change its plan at: from such a layer on, every layer reads key lists made there or later
// (list_slices), so no list of the plan left behind is read. `lists`: each sink layer's list source, by index.
template <class Kv>
inline std::vector<uint32_t> list_free_layers(const std::vector<Kv>& kv, const std::vector<size_t>& lists) {
    std::vector<uint32_t> out;
    for (size_t i = 0u; i < kv.size() && lists.size() == kv.size(); ++i) {
        const bool own = std::all_of(lists.begin() + std::ptrdiff_t(i), lists.end(), [i](size_t s) { return s >= i; });
        if (own && kv[i].layer > 0) out.push_back(static_cast<uint32_t>(kv[i].layer));
    }
    return out;
}

// The legs of launch `l`: one unless the switch is on and a planned smaller bucket holds the rows a later layer needs.
template <class R>
inline std::vector<LadderRowStep> launch_row_steps(const R& r, const BatchRow* rows, const Launch& l) {
    if (!ladder_rows_on() || !prompt_ladder_on() || l.bucket <= kLadderRowsMinBucket) return {{0u, l.bucket, 0u}};
    std::vector<uint32_t> buckets;
    for (const auto& [b, plan] : r.buckets) {
        if (plan != nullptr && b >= kLadderRowsMinBucket) buckets.push_back(b);
    }
    std::sort(buckets.begin(), buckets.end());
    std::vector<LadderRow> need;
    need.reserve(l.at.size());
    for (const size_t i : l.at) need.push_back(ladder_row_of(rows[i]));
    const std::vector<uint32_t> layers = list_free_layers(r.views.kv, r.list_slice);
    return ladder_row_steps(rank_ladder(r), need, l.bucket, {buckets, layers});
}

// A leg of a launch past its first: the plan it leaves, what it takes along and its first row there and in the launch.
template <class Bucket>
struct LadderLeg {
    const Bucket*                     from          = nullptr;  // nullptr: the launch's first leg
    const std::vector<CarriedBuffer>* carried       = nullptr;
    uint32_t                          first_layer   = 0u;
    uint32_t                          from_row      = 0u;  // its first row in the leg before
    uint32_t                          launch_row    = 0u;  // its first row in the launch
    uint32_t                          launch_bucket = 0u;
    bool                              goes_on       = false;
};

// A step input that holds one int32 a launch row (positions, chat slots, group positions, flags).
inline bool word_a_row(const act::PlannedBuffer& b, uint32_t rows) {
    return b.kind == act::Role::StepIn && b.bytes == uint64_t(rows) * 4u;
}

// The step inputs of a later leg in `b`: the launch's own words (r.cached_batch_in) from the leg's first row on, padded
// as batch_inputs pads; an input no op of the leg reads (ladder_carry_of made sure) is not sent.
template <class R, class Bucket>
inline void leg_inputs(R& r, const LadderLeg<Bucket>& leg, size_t n, const Bucket& b, Inputs& in) {
    r.feed.drain(r.card.dev());
    r.step_in_dev_va.clear();
    for (auto& hook : r.feed.hook) hook = nullptr;
    for (const act::PlannedBuffer& pb : b.driver.activation_plan().buffers) {
        if (pb.kind != act::Role::StepIn) continue;
        const auto it = r.cached_batch_in.find(pb.name);
        if (!word_a_row(pb, b.driver.rows()) || it == r.cached_batch_in.end() ||
            it->second.size() != size_t(leg.launch_bucket) * 4u) {
            r.step_in_dev_va[pb.name] = ~0ULL;
            continue;
        }
        const int32_t pad = pb.name == R::kInputs.position ? -1 : pb.name == R::kInputs.slot ? int32_t(slots_of(r)) : 0;
        auto&         to  = in[pb.name];
        to.resize(pb.bytes);
        std::memcpy(to.data(), it->second.data() + size_t(leg.launch_row) * 4u, n * 4u);
        for (size_t j = n; j < b.driver.rows(); ++j) std::memcpy(to.data() + j * 4u, &pad, 4u);
    }
}

// Whether every step input a layer of `b` from op `cut` on reads is one leg_inputs gives.
template <class Bucket>
inline bool leg_inputs_known(const Bucket& b, size_t cut, std::string& why) {
    const act::ActivationPlan& plan = b.driver.activation_plan();
    for (size_t i = 0u; i < plan.buffers.size(); ++i) {
        const act::PlannedBuffer& pb = plan.buffers[i];
        if (pb.kind != act::Role::StepIn || word_a_row(pb, b.driver.rows())) continue;
        if (read_from_op(plan, i, cut)) return (why = pb.name + " is read past the change", false);
    }
    return true;
}

// What a launch takes from plan `a` to the smaller plan `b` at `layer`, by card address: worked out once and met over
// the ranks (all go on or none does). Empty: the launch stays whole; rank 0 says once which it is.
template <class R, class Bucket>
inline const std::vector<CarriedBuffer>& ladder_carry_of(const R& r, Bucket& a, Bucket& b, uint32_t layer) {
    const auto key = std::pair(a.driver.rows(), layer);
    if (const auto it = b.ladder_carries.find(key); it != b.ladder_carries.end()) return it->second;
    const CarryPlan from{a.driver.activation_plan(), a.driver.rows(), ladder_cut_of(r, a, a.driver.rows(), layer)};
    const CarryPlan to{b.driver.activation_plan(), b.driver.rows(), ladder_cut_of(r, b, b.driver.rows(), layer)};
    std::vector<CarriedBuffer> c;
    std::string                why;
    size_t vote = ladder_carry(from, to, [&](const std::string& n) { return carried_lanes(r, n); }, c, &why) &&
                          leg_inputs_known(b, to.cut, why) ? 1u : 0u;
    for (CarriedBuffer& x : c) x.from += a.arena, x.to += b.arena;
    carry_block_list(r, a, b, c);
    agree_ladder_cut(r.reduce, r.rank, r.cfg != nullptr ? r.cfg->world : 1u, vote, &why);
    if (vote == 0u) c.clear();
    if (r.rank == 0u) {
        std::fprintf(stderr, "[%s] BANZ_CORE_LADDER_ROWS: from layer %u on rows of the %u row bucket %s the %u row bucket%s%s "
                     "(%zu buffers taken along)\n", vote != 0u ? "INFO" : "WARN", layer, a.driver.rows(),
                     vote != 0u ? "go on in" : "do not go on in", b.driver.rows(), why.empty() ? "" : ": ", why.c_str(), c.size());
    }
    return b.ladder_carries.emplace(key, std::move(c)).first->second;
}

// The carried rows on the card before the leg's step: its `n` rows at their places in `b`, the padding real rows.
template <class R, class Bucket>
inline bool carry_rows(R& r, const LadderLeg<Bucket>& leg, Bucket& b, uint32_t n, std::string& err) {
    for (const CardCopy& c : carry_copies(*leg.carried, leg.from->driver.rows(), b.driver.rows(), leg.from_row, n)) {
        if (!card_copy(r, b, c.to, c.from, c.bytes, err)) return (err = "ladder rows carry: " + err, false);
    }
    return true;
}

}  // namespace banz::core::session
