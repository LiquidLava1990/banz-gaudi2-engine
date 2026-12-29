// SPDX-License-Identifier: Apache-2.0
#pragma once
// The key source work of one layer in a step that runs on chains (core/chain/step_walk.hpp): the hook between a layer's
// attention and its sum. The planned records up to the sum of the index scores go as one kept chain, the scores are
// summed over the ranks, and the selects behind them go as a second one. The scores run on the slots in use
// (slot_launch.hpp); a layer whose every key fits its list (short_lists.hpp) writes its keys and searches nothing. No
// model: records are found by the names every planned step gives them, the caller's Parts say what it launches another
// way and which addresses a step moves.
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/key_search/idx_real_rows.hpp"
#include "banz/core/key_search/short_lists.hpp"
#include "banz/core/key_search/slot_launch.hpp"
#include "banz/core/session/rank_sums.hpp"
#include "banz/core/session/staged_chains.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::session {

// The planned ops of the search itself; every other one of a key source layer writes keys.
inline bool is_search_op(std::string_view name) noexcept {
    for (const char* n : {"idx_wq_b", "idx_q_rope", "idx_q_fp4", "idx_wproj", "idx_score", "idx_allreduce", "idx_cand_select",
                          "idx_cand_emit", "idx_select", "idx_emit"}) {
        if (name == n) return true;
    }
    return false;
}

// One layer's records, in plan order.
struct KeySourceRecords {
    using Rec = banz::OpDispatchRecord;
    std::vector<const Rec*> before;     // up to the sum of the scores
    std::vector<const Rec*> keys_only;  // what a layer without a search runs
    std::vector<const Rec*> after;
    const Rec*              sum    = nullptr;
    uint64_t                sum_va = 0ULL;  // the planned scores, 0: not whole BF16 values
    size_t                  values = 0u;

    void add(const Rec& rec) {
        if (rec.op_name == "idx_allreduce") sum = &rec;
        else (sum == nullptr ? before : after).push_back(&rec);
        if (!is_search_op(rec.op_name)) keys_only.push_back(&rec);
    }
    // After the last add: where the planned sum works.
    void find_sum(const act::ActivationPlan& plan, uint64_t arena) {
        const act::PlannedBuffer* x = sum == nullptr ? nullptr : chain::collective_buffer(plan, *sum);
        if (x == nullptr || x->dtype != ::ge::kTpcDtBf16 || (x->bytes % sizeof(uint16_t)) != 0u) return;
        sum_va = arena + x->offset, values = x->bytes / sizeof(uint16_t);
    }
};

// What a step says of its search.
struct ChainIndexFacts {
    const key_search::ActiveIdxPlanIndex* cut = nullptr;  // scores on the slots in use; nullptr: on the planned ones
    uint64_t short_layers = 0ULL;  // short_list_layers
    int32_t  max_pos      = -1;
    uint32_t rows         = 0u;
    bool     async        = false;  // the hook's chains go on the ordered queue
};

// The scores of a layer this step: `slots` of `full`; `cut`: fewer than planned.
struct ScoreSlots {
    uint64_t va    = 0ULL;
    uint32_t slots = 0u, full = 0u;
    bool     cut   = false;
};

// `R`: the caller's rank by its field names (card, cfg, roce, roce_ksob, reduce). Parts:
//   HookKey key(bool after, li, slots_or_0, bool searched)      a chain's key; slots only of a cut layer
//   bool run(HookKey&, bool async, build, err)                  run_hook_chain on the caller's kept chains
//   void begin(li, const ScoreSlots&, bool searched, HookKey&)  before the first chain: another score's signature
//   bool append(rec, li, const ScoreSlots&, ops, last_group, HookKey&, err)      one record of the first chain
//   bool scored(li, const ScoreSlots&, const HookKey&, err)     behind the first chain
//   bool append_after(records, size_t& i, li, const ScoreSlots&, ops, last_group, err)   of the second (may take two)
//   void listed(records)                                        behind the second chain
//   wide()                                                      a host buffer for sums past the card's scratch
template <class R, class Parts>
struct ChainIndex {
    using Ops = std::vector<::ge::ChainOpSpec>;
    R&                     r;
    Parts&                 parts;
    const ChainIndexFacts& facts;

    bool run(uint32_t li, const KeySourceRecords& recs, std::string* err) {
        const bool       search = !key_search::has_layer(facts.short_layers, li);
        const ScoreSlots at     = search ? slots_of(li) : ScoreSlots{};
        uint64_t         va     = at.va;
        size_t           values = 0u;
        const bool       sums   = search && recs.sum != nullptr;
        if (sums && at.cut) {
            values = size_t(at.slots) * size_t(facts.rows);
        } else if (sums) {
            if (recs.sum_va == 0ULL) return refuse(err, "invalid idx_allreduce buffer");
            va = recs.sum_va, values = recs.values;
        }
        const auto& first = search ? recs.before : recs.keys_only;
        if (!first.empty() && !run_first(li, first, at, search, facts.async && sum_is_ordered(sums, values), err)) return false;
        if (sums && !sum_bf16(r, va, values, parts.wide(), err)) return false;
        return !search || recs.after.empty() || run_after(li, recs.after, at, err);
    }

private:
    static bool refuse(std::string* err, const char* why) {
        if (err != nullptr) *err = std::string("direct_decode kv_source: ") + why;
        return false;
    }

    ScoreSlots slots_of(uint32_t li) const {
        ScoreSlots at{};
        if (facts.cut == nullptr) return at;
        const auto it = facts.cut->layers.find(static_cast<int32_t>(li));
        if (it == facts.cut->layers.end()) return at;
        auto&          dev  = r.card.dev();
        const uint32_t need = key_search::slots_in_use(it->second, facts.max_pos);
        const uint64_t cap  = dev.scratch_host_ptr() != nullptr ? dev.scratch_bytes() : 0ULL;
        const bool     fits = card_sums_bf16(r) || uint64_t(need) * uint64_t(facts.rows) * sizeof(uint16_t) <= cap;
        at.va    = it->second.scores_va;
        at.full  = it->second.full_slots;
        at.cut   = need < at.full && fits && at.va != 0ULL;
        at.slots = at.cut ? need : at.full;
        return at;
    }

    // Whether the sum orders itself behind the chain in front of it.
    bool sum_is_ordered(bool sums, size_t values) const {
        return !sums || r.cfg == nullptr || r.cfg->world <= 1u || values == 0u || chain_sums_bf16(r, values * sizeof(uint16_t));
    }

    bool run_first(uint32_t li, const std::vector<const KeySourceRecords::Rec*>& recs, const ScoreSlots& at, bool search, bool async,
                   std::string* err) {
        HookKey key = parts.key(false, li, at.cut ? at.slots : 0u, search);
        parts.begin(li, at, search, key);
        const auto build = [&](Ops& ops, uint8_t& last_group, std::string* e) {
            ops.reserve(recs.size() + 4u);
            for (const auto* rec : recs) {
                if (!parts.append(*rec, li, at, ops, last_group, key, e)) return false;
            }
            return true;
        };
        return parts.run(key, async, build, err) && parts.scored(li, at, key, err);
    }

    bool run_after(uint32_t li, const std::vector<const KeySourceRecords::Rec*>& recs, const ScoreSlots& at, std::string* err) {
        HookKey    key   = parts.key(true, li, at.cut ? at.slots : 0u, true);
        const auto build = [&](Ops& ops, uint8_t& last_group, std::string* e) {
            ops.reserve(recs.size());
            for (size_t i = 0u; i < recs.size(); ++i) {
                if (recs[i]->op_kind == banz::StepOpKind::TPC && !parts.append_after(recs, i, li, at, ops, last_group, e)) return false;
            }
            return true;
        };
        if (!parts.run(key, facts.async, build, err)) return false;
        parts.listed(recs);
        return true;
    }
};

// A planned launch that scores (`select` false) or selects, cut to the slots in use; an uncut layer's stays as bound.
inline bool cut_to_slots(const ScoreSlots& at, uint32_t rows, bool select, ::ge::TpcLaunchParams& tp, std::string* err) {
    if (!at.cut) return true;
    if (!key_search::cut_scores(at.va, at.full, rows, at.slots, tp)) {
        if (err != nullptr) *err = "direct_decode kv_source: failed to patch trimmed idx_scores tensor";
        return false;
    }
    const key_search::idx_rows::Space sp = key_search::idx_rows::space(select ? 1u : 0u, at.slots, rows);
    for (size_t i = 0u; i < sp.grid.size(); ++i) tp.grid_size[i] = sp.grid[i], tp.box_size[i] = sp.box[i];
    return true;
}

}  // namespace banz::core::session
