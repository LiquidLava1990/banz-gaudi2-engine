// SPDX-License-Identifier: Apache-2.0
#pragma once
// The second copies behind BANZ_CORE_HOLDER_LIST (banz/core/experts/holder_route.hpp): the bytes of one expert's
// record, the fixed plan a copy list gives, and the router that runs each copied expert WHOLE on one of its two holders.
// The weight loader puts the copies on the cards (guest_records.hpp). No model names.

#include "banz/core/scalar.hpp"
#include "banz/core/experts/holder_route.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::experts {

inline constexpr uint32_t kEplbMaxWorld                 = 8u;

namespace eplb_detail {

using ::banz::core::scalar::align_up_256;

} // namespace eplb_detail

// The copies balance whole experts across the ranks of an EP pack (expert e on rank e % world). A TP-sharded pack holds
// a 1 / world slice of every expert on every rank: the load is equal by construction, and a copy would add an expert's
// slice to the all-reduce twice. So the copies stay off there. `owner_world` is the world the picks are split over (1 on
// a TP-sharded pack).
inline bool eplb_applies(bool tp_sharded_moe, uint32_t owner_world) noexcept {
    return holder_switch_set() && !tp_sharded_moe && owner_world > 1u;
}

// The owner card of an expert and its place there, as the expert loops spread them.
inline constexpr uint32_t eplb_primary_rank(uint32_t expert_id, uint32_t world) noexcept {
    return world > 0u ? (expert_id % world) : 0u;
}

inline constexpr uint32_t eplb_primary_local_idx(uint32_t expert_id, uint32_t world) noexcept {
    return world > 0u ? (expert_id / world) : 0u;
}

// The expert set's shape and exact MXFP4 single-layer expert HBM sizing.
struct EplbGeometry {
    uint32_t num_layers  = 0u;  // All from the model's spec; 0 is not valid()
    uint32_t num_experts = 0u;
    uint32_t world       = 0u;
    uint32_t n_local     = 0u;
    uint32_t hidden      = 0u;
    uint32_t inter       = 0u;

    bool valid() const noexcept {
        return num_layers > 0u && num_experts > 0u && world > 0u && world <= kEplbMaxWorld &&
               n_local > 0u && n_local * world == num_experts &&
               hidden > 0u && (hidden % 32u) == 0u && inter > 0u && (inter % 32u) == 0u;
    }

    // MXFP4 E2M1 packed weights (2 nibbles/byte) and UE8M0 block-32 scales along K.
    uint64_t w1_weight_bytes() const noexcept { return uint64_t(inter) * uint64_t(hidden / 2u); }
    uint64_t w1_scale_bytes()  const noexcept { return uint64_t(inter) * uint64_t(hidden / 32u); }
    uint64_t w3_weight_bytes() const noexcept { return uint64_t(inter) * uint64_t(hidden / 2u); }
    uint64_t w3_scale_bytes()  const noexcept { return uint64_t(inter) * uint64_t(hidden / 32u); }
    uint64_t w2_weight_bytes() const noexcept { return uint64_t(hidden) * uint64_t(inter / 2u); }
    uint64_t w2_scale_bytes()  const noexcept { return uint64_t(hidden) * uint64_t(inter / 32u); }

    uint64_t expert_packed_bytes() const noexcept {
        return eplb_detail::align_up_256(w1_weight_bytes()) +
               eplb_detail::align_up_256(w3_weight_bytes()) +
               eplb_detail::align_up_256(w2_weight_bytes());
    }

    uint64_t expert_scale_bytes() const noexcept {
        return eplb_detail::align_up_256(w1_scale_bytes()) +
               eplb_detail::align_up_256(w3_scale_bytes()) +
               eplb_detail::align_up_256(w2_scale_bytes());
    }

    // Exact HBM cost for one single-layer expert replica on a destination rank.
    uint64_t expert_replica_bytes() const noexcept {
        return expert_packed_bytes() + expert_scale_bytes();
    }

    template <typename RankDriverT>
    static EplbGeometry from_driver(const RankDriverT& driver) noexcept {
        const auto& spec = driver.graph().spec();
        EplbGeometry g{};
        g.num_layers  = std::max<uint32_t>(1u, spec.num_hidden_layers);
        g.world       = std::max<uint32_t>(1u, driver.graph().world_size());
        g.num_experts = spec.ffn.moe.n_routed_experts;
        g.n_local     = g.num_experts / g.world;
        g.hidden      = spec.hidden_size;
        g.inter       = spec.ffn.moe.moe_intermediate_size;
        return g;
    }

};

// One copy: whose expert it is, where it runs and its bytes.
struct EplbCopyOp {
    uint32_t layer_idx      = 0u;
    uint32_t expert_id      = 0u;
    uint32_t src_rank       = 0u;
    uint32_t dst_rank       = 0u;
    uint32_t src_local_idx  = 0u; // expert_id / world (0 .. n_local - 1)
    uint32_t dst_local_slot = 0u; // n_local + replica_ordinal_in_layer_on_dst

    uint64_t w1_weight_bytes = 0ULL;
    uint64_t w1_scale_bytes  = 0ULL;
    uint64_t w3_weight_bytes = 0ULL;
    uint64_t w3_scale_bytes  = 0ULL;
    uint64_t w2_weight_bytes = 0ULL;
    uint64_t w2_scale_bytes  = 0ULL;
    uint64_t packed_w_bytes  = 0ULL; // Aligned sum of w1 + w3 + w2 packed MXFP4 weights.
    uint64_t scale_bytes     = 0ULL; // Aligned sum of w1 + w3 + w2 UE8M0 scales.
    uint64_t total_bytes     = 0ULL; // Total destination HBM footprint for this replica.
};

// The copy of expert `expert` of layer `layer` from its primary rank into slot `dst_slot` of rank `dst`.
inline EplbCopyOp eplb_copy_op(const EplbGeometry& g, uint32_t layer, uint32_t expert, uint32_t dst,
                               uint32_t dst_slot) noexcept {
    EplbCopyOp op{};
    op.layer_idx       = layer;
    op.expert_id       = expert;
    op.src_rank        = eplb_primary_rank(expert, g.world);
    op.dst_rank        = dst;
    op.src_local_idx   = eplb_primary_local_idx(expert, g.world);
    op.dst_local_slot  = dst_slot;
    op.w1_weight_bytes = g.w1_weight_bytes();
    op.w1_scale_bytes  = g.w1_scale_bytes();
    op.w3_weight_bytes = g.w3_weight_bytes();
    op.w3_scale_bytes  = g.w3_scale_bytes();
    op.w2_weight_bytes = g.w2_weight_bytes();
    op.w2_scale_bytes  = g.w2_scale_bytes();
    op.packed_w_bytes  = g.expert_packed_bytes();
    op.scale_bytes     = g.expert_scale_bytes();
    op.total_bytes     = g.expert_replica_bytes();
    return op;
}

// The copies of every layer and card, the same on every card: the fixed plan of the copy list.
struct EplbReplicaPlan {
    EplbGeometry geom{};
    uint64_t     generation            = 0ULL;
    uint64_t     budget_bytes_per_rank = 0ULL;
    bool         active                = false;

    std::shared_ptr<const HolderTable>  holders;          // The list these copies are; null: the router's own.
    std::vector<EplbCopyOp>             copies;           // Ordered copy operations across all layers.
    std::vector<uint8_t>                layer_has_rep;    // [num_layers]: 1 iff layer has >= 1 replica.
    std::vector<uint16_t>               layer_rank_reps;  // [num_layers * world]: replicas hosted on (L, r).
    std::array<uint64_t, kEplbMaxWorld> rank_used_bytes{};

    void init_identity(const EplbGeometry& g, uint64_t budget_bytes, uint64_t gen = 0ULL) {
        geom                  = g;
        generation            = gen;
        budget_bytes_per_rank = budget_bytes;
        active                = false;
        copies.clear();
        rank_used_bytes.fill(0ULL);
        layer_has_rep.assign(g.num_layers, 0u);
        layer_rank_reps.assign(size_t(g.num_layers) * size_t(g.world), 0u);
    }

    bool has_layer_replicas(uint32_t layer_idx) const noexcept {
        return active && layer_idx < layer_has_rep.size() && layer_has_rep[layer_idx] != 0u;
    }

    uint32_t replicas_on_rank(uint32_t layer_idx, uint32_t rank) const noexcept {
        if (!active || layer_idx >= geom.num_layers || rank >= geom.world) return 0u;
        return layer_rank_reps[size_t(layer_idx) * size_t(geom.world) + size_t(rank)];
    }

    uint64_t total_used_bytes() const noexcept {
        uint64_t sum = 0ULL;
        for (uint32_t r = 0u; r < geom.world && r < kEplbMaxWorld; ++r) {
            sum += rank_used_bytes[r];
        }
        return sum;
    }

    uint64_t max_rank_used_bytes() const noexcept {
        uint64_t mx = 0ULL;
        for (uint32_t r = 0u; r < geom.world && r < kEplbMaxWorld; ++r) {
            mx = std::max(mx, rank_used_bytes[r]);
        }
        return mx;
    }

    // Format a concise one-line summary for stderr/telemetry logging.
    std::string summary() const {
        char buf[320];
        uint32_t hot_layers = 0u;
        for (uint8_t h : layer_has_rep) {
            if (h != 0u) ++hot_layers;
        }
        std::snprintf(buf, sizeof(buf),
                      "eplb gen=%llu active=%u replicas=%zu layers=%u/%u max_rank_mib=%.2f/%.2f tot_mib=%.2f",
                      static_cast<unsigned long long>(generation),
                      active ? 1u : 0u,
                      copies.size(),
                      hot_layers,
                      geom.num_layers,
                      double(max_rank_used_bytes()) / double(1ULL << 20u),
                      double(budget_bytes_per_rank) / double(1ULL << 20u),
                      double(total_used_bytes()) / double(1ULL << 20u));
        return std::string(buf);
    }
};

// The fixed plan of a holder table (BANZ_CORE_HOLDER_LIST): every entry is a second host of its expert on the extra
// card, in the copy's slot of the table; generation 1, budget = the busiest card's copies. A table for
// another geometry gives the identity plan (inactive).
inline EplbReplicaPlan eplb_plan_from_holders(const HolderTable& t, const EplbGeometry& g) {
    const HolderList& hl = t.list;
    const uint64_t rep_b = g.expert_replica_bytes();
    EplbReplicaPlan plan{};
    plan.init_identity(g, uint64_t(t.most_copies_a_card()) * eplb_detail::align_up_256(rep_b), 1ULL);
    if (!g.valid() || hl.layers != g.num_layers || hl.experts != g.num_experts || hl.cards != g.world) return plan;
    for (size_t i = 0u; i < hl.entries.size(); ++i) {
        const HolderEntry& en = hl.entries[i];
        plan.layer_has_rep[en.layer] = 1u;
        ++plan.layer_rank_reps[size_t(en.layer) * size_t(g.world) + size_t(en.extra)];
        plan.rank_used_bytes[en.extra] += rep_b;
        plan.copies.push_back(eplb_copy_op(g, en.layer, en.expert, en.extra, t.extra_slot[i]));
    }
    plan.active = !plan.copies.empty();
    return plan;
}

// A rank's routing handle: the installed plan, the copy list, and the counts of what ran on a copy.
class EplbRouter {
public:
    void reset() noexcept {
        plan_.reset();
        bindings_ready_ = false;
        offloaded_tokens_   = 0ULL;
        holders_.reset();
        holder_chunks_open_ = false;
        holder_counter_     = HolderCounter{};
    }

    // route_layer runs each copied expert whole on one holder once the table's plan is active; without it, nothing.
    void install_holders(std::shared_ptr<const HolderTable> table) noexcept {
        holders_            = std::move(table);
        check_bindings();
        holder_chunks_open_ = false;
    }
    // The installed plan's list where it brings one (the copies that fit), else the one handed in.
    const HolderTable* holders() const noexcept { return plan_ && plan_->holders ? plan_->holders.get() : holders_.get(); }
    bool holders_on() const noexcept { return holders() != nullptr && plan_ && plan_->active; }
    HolderCounter& holder_counter() noexcept { return holder_counter_; }

    // A layer routed in chunks (a prompt piece): the choice over every chunk's active rows, held for the chunks'
    // route_layer calls until end_holder_chunks.
    void begin_holder_chunks(uint32_t layer_idx, const int32_t* topk_ids, uint32_t num_chunks, uint32_t chunk_rows,
                             const uint32_t* chunk_active, uint32_t top_k) {
        if (!holders_on() || topk_ids == nullptr || chunk_active == nullptr) return;
        holder_begin(holders()->list, layer_idx, holder_step_);
        uint32_t rows = 0u;
        for (uint32_t c = 0u; c < num_chunks; ++c) {
            const uint32_t act = std::min(chunk_active[c], chunk_rows);
            holder_add_rows(holders()->list, topk_ids + size_t(c) * chunk_rows * top_k, act, top_k, holder_step_);
            rows += act;
        }
        if (const uint32_t depth = route_depth(rows); depth > 0u)
            holder_decide(holders()->list, holder_load_for(rows), holder_step_, depth);
        holder_counter_.add(holder_step_);
        holder_chunks_open_ = true;
    }
    void end_holder_chunks() noexcept { holder_chunks_open_ = false; }

    void install_plan(std::shared_ptr<const EplbReplicaPlan> plan) noexcept {
        plan_ = std::move(plan);
        holder_chunks_open_ = false;
        check_bindings();
    }

    const std::shared_ptr<const EplbReplicaPlan>& plan() const noexcept { return plan_; }

    uint64_t generation() const noexcept { return plan_ ? plan_->generation : 0ULL; }

    bool has_layer_replicas(uint32_t layer_idx) const noexcept {
        return plan_ && plan_->has_layer_replicas(layer_idx);
    }

    uint64_t offloaded_tokens()   const noexcept { return offloaded_tokens_; }

    template <typename EmitLocalFn>
    void route_layer(uint32_t layer_idx,
                     uint32_t rank,
                     const int32_t* topk_ids,
                     const float* topk_w,
                     uint32_t eff_rows,
                     uint32_t top_k,
                     EmitLocalFn&& on_local) {
        if (holders_on()) route_holders(layer_idx, rank, topk_ids, topk_w, eff_rows, top_k, plan_->geom.n_local, on_local);
    }

private:
    void check_bindings() noexcept {
        bindings_ready_ = holders_on() && holder_skew_balance() && holder_bindings_ready(*holders(), *plan_);
    }
    uint32_t route_depth(uint32_t rows) const noexcept {
        const uint32_t cards = holders()->list.cards;
        if ((cards == 4u || cards == 8u) && holder_load_for(rows) == HolderLoad::kPairedExperts && !bindings_ready_)
            return 0u;
        return holder_route_depth();
    }

    // Holder routing of one stretch: the held chunk choice of this layer, else the choice over this stretch.
    template <typename EmitLocalFn>
    void route_holders(uint32_t layer_idx, uint32_t rank, const int32_t* topk_ids, const float* topk_w,
                       uint32_t eff_rows, uint32_t top_k, uint32_t n_local, EmitLocalFn& on_local) {
        if (!holder_chunks_open_ || holder_step_.layer != layer_idx) {
            if (const uint32_t depth = route_depth(eff_rows); depth > 0u) {
                choose_holders(holders()->list, layer_idx, topk_ids, eff_rows, top_k, holder_load_for(eff_rows), holder_step_, depth);
            } else {
                holder_begin(holders()->list, layer_idx, holder_step_);  // no choice: every expert on its owner
            }
            holder_counter_.add(holder_step_);
        }
        holder_route(*holders(), holder_step_, holder_slots_, rank, topk_ids, topk_w, eff_rows, top_k,
                         [&](uint32_t tk, uint32_t tok, uint32_t eid, uint32_t local_slot, float w) {
                             if (local_slot >= n_local) ++offloaded_tokens_;
                             on_local(tk, tok, eid, local_slot, w);
                         });
    }

    std::shared_ptr<const EplbReplicaPlan> plan_;
    uint64_t                               offloaded_tokens_   = 0ULL;
    std::shared_ptr<const HolderTable> holders_;
    HolderStep      holder_step_{};
    HolderSlots     holder_slots_{};
    bool                                   bindings_ready_ = false;
    bool                                   holder_chunks_open_ = false;
    HolderCounter   holder_counter_{};
};

} // namespace banz::core::experts
