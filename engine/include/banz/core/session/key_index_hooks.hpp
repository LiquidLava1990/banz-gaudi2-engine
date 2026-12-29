// SPDX-License-Identifier: Apache-2.0
#pragma once
// The key index of one step, hung on the executor's hooks for that step alone: the scores run on the slots in use, over
// the matrix paths where a plan covers the layer, their sum over the ranks starts right behind them where other work of
// the layer stands between score and sum, and the selects run on the summed slots. No model: `R` is the caller's rank
// and `D` its step driver, read by field names; what the caller's switches say comes in as fields; the records are found
// by the names every planned step gives them (idx_score, idx_allreduce, idx_select and the block list's two).
// A KeyIndexStep lives as long as its step: its hooks point at it, and the caller puts the buffers' own hooks back
// before it goes. The collective it wraps is the step's too.
#include "banz/core/attention/mme_attn.hpp"
#include "banz/core/key_search/early_emit.hpp"
#include "banz/core/key_search/idx_paths.hpp"
#include "banz/core/key_search/slot_launch.hpp"
#include "banz/core/session/rank_sums.hpp"
#include "banz/core/session/step_hooks.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>

namespace banz::core::session {

namespace ks = ::banz::core::key_search;

// What the caller says of a step's plan and of how its crew sums scores.
struct KeyIndexFacts {
    size_t                   shm_max    = 0u;     // sums up to it over the shared memory arena; 0: none
    size_t                   chain_min  = 0u;     // sums from it on the card's in chain exchange
    size_t                   early_min  = 0u;     // sums from it may start behind the score on the mesh
    bool                     mesh_early = false;  // the mesh may sum behind the score
    bool                     chain      = false;  // the in chain exchange is there and may sum scores
    bool                     chain_async = false; // its launches need no drain before them
    bool                     chain_split = false; // it may start behind the score and end at the sum's record
    bool                     main_graph = false;  // the model's own graph, not a drafter's
    std::array<uint8_t, 128> split{};             // layers with other work between score and sum
};

template <class R, class D, class ChainToken, class Wide = ks::WideSearch>
struct KeyIndexStep {
    using Rec        = banz::OpDispatchRecord;
    using LayerBytes = std::array<uint8_t, 128>;

    // How a layer's sum starts right behind its score.
    enum Early : uint8_t { kNo = 0u, kFull = 1u, kCut = 2u };     // mesh: not, whole scores, cut scores
    enum Chain : uint8_t { kOff = 0u, kAtSum = 1u, kSplit = 2u };  // in chain exchange: not, at the sum, split

    struct Inflight {
        banz::AsyncFp32ArHandle mesh{};
        ChainToken              chain{};
        int32_t                 layer = -1;
        uint32_t                s_act = 0u;
        bool                    cut   = false;
    };

    R&                         r;
    D&                         d;
    ks::SlotLauncher<R, D, Wide> slots;
    ks::MmeIdxPlanIndex*       mi        = nullptr;
    uint32_t                   mi_rows   = 0u;
    ks::MmeIndexerPlanIndex*   mmi       = nullptr;
    ks::MatrixRows             mmi_rows{};
    uint32_t                   real_rows = 0u;  // the step's rows up to its last position, 0: not known
    KeyIndexFacts              facts{};
    std::array<uint32_t, 128>  active{};      // slots a cut layer runs on, 0: the planned ones
    LayerBytes                 handled{};     // the sum is made here, the step's own collective does not see it
    LayerBytes                 chain_mode{};  // Chain
    Inflight                   inflight{};
    int32_t                    max_pos  = -1;
    uint32_t                   cut_from = 0u, cut_to = 0u;  // the first cut layer's slots, for the caller's log line

    KeyIndexStep(R& rank, D& driver, uint64_t arena, const banz::LiveStepBuffers& bufs)
        : r(rank), d(driver), slots{rank, driver, arena, bufs.tpc_params_cb} {}
    KeyIndexStep(const KeyIndexStep&)            = delete;
    KeyIndexStep& operator=(const KeyIndexStep&) = delete;

    // The matrix plans of the step and what they read of its rows. Before every other part of the step plans, so a
    // kernel loaded here raises the card's kernel epoch before chains are built against it.
    template <class Inputs>
    void plan(const Inputs& in, const banz::LiveStepBuffers& bufs) {
        const StepInts pos = step_ints(in, "step.positions"), row_slots = step_ints(in, "step.row_slots");
        const uint64_t arena = slots.arena;
        real_rows = pos.there ? rows_in_use(pos, UINT32_MAX) : 0u;
        for (size_t j = 0u; j < pos.n; ++j) max_pos = std::max(max_pos, pos.at[j]);
        const bool ready = r.cfg != nullptr && r.cfg->indexer && r.card.dev().is_open();
        if (ks::mme_indexer_on() && ready) {
            mmi = r.mme_indexer.plan_for(r.card.dev(), d, arena, bufs, r.cfg->elfs,
                                         {pos.at, pos.n, row_slots.at, row_slots.n});
        }
        if (mmi != nullptr) {
            r.mme_indexer.begin_step();
            mmi_rows = {rows_in_use(pos, mmi->rows), row_slots.at, row_slots.n, pos.at, pos.n};
        }
        if (idx_wide::rows_on()) {
            const bool both = row_slots.there && pos.there;
            idx_wide::note_step_rows(both ? row_slots.at : nullptr, both ? row_slots.n : 0u, both ? pos.at : nullptr,
                                     both ? pos.n : 0u);
        }
        if (ks::mme_idx_on() && ready) mi = r.mme_idx.plan_for(r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank);
        if (mi != nullptr) {
            mi_rows = rows_in_use(pos, mi->rows);
            r.mme_idx.begin_step();
            if (row_slots.there) r.mme_idx.set_host_row_slots(row_slots.at, row_slots.n);
        }
    }

    // Hangs the step's index on `bufs` and `cb`. `cut`: scores run on the slots in use. `facts_of` is asked once, for
    // a step that has index layers. True: at least one hook was set.
    template <class Inputs, class FactsOf>
    bool install(const Inputs& in, banz::LiveStepBuffers& bufs, bool cut, const FactsOf& facts_of,
                 banz::StepOpHooks& saved, bool& wrapped, CollectiveCb& cb) {
        if ((!cut && mi == nullptr && mmi == nullptr) || r.cfg == nullptr || !r.cfg->indexer || !r.card.dev().is_open()) {
            return false;
        }
        idx = &r.active_idx.index_for(d, slots.arena);
        if (ks::idx_paths::on() && r.rank == 0u) ks::idx_paths::note_step(idx->layers, mmi == nullptr, in);
        launch_keep::note_step(r.active_idx.keep, r.rank, r.active_idx.launches.size(), r.active_idx.parked.size(),
                               launch_keep::on());
        if (idx->layers.empty()) return false;
        facts       = facts_of();
        mesh_bf16   = r.roce != nullptr && r.roce->has_deterministic_reduce_hook();
        cand_unread = mi == nullptr && ks::block_list_unread(r, d, *idx);
        bool any = false;
        for (const auto& [lid, lo] : idx->layers) {
            if (lid >= 0 && static_cast<size_t>(lid) < active.size()) any |= decide(lid, lo, cut);
        }
        if (ks::idx_prebuild_on() && mmi != nullptr && !mmi->small && facts.main_graph) {
            r.compact_moe.on_route_wait =
                ks::make_idx_prebuild_hook(r.mme_indexer, r.card.dev(), *mmi, active, mmi_rows.active, mmi_rows.slots,
                                           mmi_rows.slots_n, mmi_rows.positions, mmi_rows.positions_n, r.rank);
        }
        if (!any) return false;
        keep_hooks(bufs, saved, wrapped);
        set_hooks(bufs.op_hooks);
        cb = [this, inner = std::move(cb)](const Rec& rec, uint64_t token, std::string* e) {
            return sum(rec, token, e, inner);
        };
        return true;
    }

    // After the step: the FP8 path's launches drained, a chain sum nobody finished given up. False: there was one.
    bool end_chain_sum() {
        if (mi != nullptr) r.mme_idx.drain_async(r.card.dev());
        if (!inflight.chain.active) return true;
        drop_chain_sum();
        return false;
    }
    // The same for a sum on the mesh.
    bool end_mesh_sum() {
        if (!inflight.mesh.active || r.roce == nullptr) return true;
        r.roce->abort_inflight_bf16_deterministic_rank(inflight.mesh);
        return false;
    }

private:
    const ks::ActiveIdxPlanIndex* idx = nullptr;
    LayerBytes cand{};       // cut layers that search in the block list first
    LayerBytes early{};      // Early
    LayerBytes untrimmed{};  // a matrix path covers the layer on its planned slots
    LayerBytes fused{};      // the query weight projection runs inside the score's launch
    bool       mesh_bf16   = false;
    bool       cand_unread = false;

    static bool at(const Rec& rec, size_t& l) noexcept {
        l = static_cast<size_t>(rec.layer_idx);
        return rec.layer_idx >= 0 && l < std::tuple_size_v<LayerBytes>;
    }
    static uint64_t score_bytes(const ks::ActiveIdxLayerOps& lo, uint32_t s) noexcept {
        return uint64_t(s) * uint64_t(lo.rows) * sizeof(uint16_t);
    }
    static bool fail(std::string* e, const char* why) {
        if (e != nullptr) *e = why;
        return false;
    }

    // How layer `lid` runs this step. True: it needs a hook.
    bool decide(int32_t lid, const ks::ActiveIdxLayerOps& lo, bool cut) {
        const size_t l = static_cast<size_t>(lid);
        if (cut) cut_layer(l, lo);
        const uint64_t bytes = score_bytes(lo, active[l] > 0u ? active[l] : lo.full_slots);
        if (facts.chain && lo.scores_va != 0ULL && bytes >= facts.chain_min &&
            r.roce_ksob.supports_op("idx_allreduce", ::ge::kTpcDtBf16, bytes)) {
            chain_mode[l] = facts.chain_split && facts.split[l] != 0u ? kSplit : kAtSum;
            handled[l]    = 0u;
        } else if (cut && facts.split[l] != 0u && mesh_sums_early() && bytes >= early_min() && lo.scores_va != 0ULL) {
            early[l]   = active[l] > 0u ? kCut : kFull;
            handled[l] = 1u;
        }
        const bool by_indexer = mmi != nullptr && mmi->covers_layer(lid);
        if ((by_indexer || (mi != nullptr && mi->covers_layer(lid))) && active[l] == 0u) untrimmed[l] = 1u;
        if (!by_indexer && mi != nullptr && mi->can_fuse_wproj(lid) && (active[l] != 0u || untrimmed[l] != 0u)) fused[l] = 1u;
        return active[l] != 0u || chain_mode[l] != kOff || early[l] != kNo || untrimmed[l] != 0u;
    }

    void cut_layer(size_t l, const ks::ActiveIdxLayerOps& lo) {
        const uint64_t cap = r.card.dev().scratch_host_ptr() != nullptr ? r.card.dev().scratch_bytes() : 0u;
        const uint32_t s   = ks::slots_in_use(lo, max_pos);
        if (s >= lo.full_slots || (!mesh_bf16 && score_bytes(lo, s) > cap)) return;
        if (cut_to == 0u) {
            cut_from = lo.full_slots;
            cut_to   = s;
        }
        active[l]  = s;
        handled[l] = 1u;
        cand[l]    = lo.cand_select != nullptr ? 1u : 0u;
    }

    bool mesh_sums_early() const {
        return facts.mesh_early && mesh_bf16 && r.cfg->world > 1u &&
               r.roce->active_backend() == banz::RoceBackendKind::DirectHblRoce;
    }
    size_t early_min() const noexcept {
        return facts.shm_max > 0u ? std::max(facts.early_min, facts.shm_max + 1u) : facts.early_min;
    }

    // The records that do not run where they stand: a cut layer's index ops, an untrimmed matrix layer's score.
    bool skips(const Rec& rec) const {
        const std::string& op = rec.op_name;
        if (cand_unread && (op == "idx_cand_select" || op == "idx_cand_emit")) return true;
        size_t l = 0u;
        if (!at(rec, l)) return false;
        if (active[l] == 0u) return untrimmed[l] != 0u && op == "idx_score";
        if (op == "idx_score" || op == "idx_cand_select" || op == "idx_select") return true;
        return mi != nullptr && mi->can_fuse_post_ar(rec.layer_idx) && (op == "idx_cand_emit" || op == "idx_emit");
    }

    // Whether the launches of this step stand right behind `rec`: a cut layer's list select behind the block list, a
    // score behind the query weight projection.
    bool selects_after(const Rec& rec, size_t l) const {
        return active[l] != 0u && cand[l] != 0u && rec.op_name == "idx_cand_emit";
    }
    bool scores_after(const Rec& rec, size_t l) const {
        return fused[l] == 0u && rec.op_name == "idx_wproj" &&
               ((active[l] != 0u && facts.split[l] != 0u) || untrimmed[l] != 0u);
    }
    // A layer whose own score record runs as planned and whose sum starts right behind it.
    bool chain_sum_after(const Rec& rec, size_t l) const {
        return untrimmed[l] == 0u && active[l] == 0u && chain_mode[l] == kSplit && rec.op_name == "idx_score";
    }
    bool mesh_sum_after(const Rec& rec, size_t l) const {
        return untrimmed[l] == 0u && early[l] == kFull && rec.op_name == "idx_score";
    }
    bool fuses(const Rec& rec) const {
        size_t l = 0u;
        return at(rec, l) && fused[l] != 0u && rec.op_name == "idx_wproj";
    }

    void set_hooks(banz::StepOpHooks& h) {
        h.skip       = [this, orig = h.skip](const Rec& rec) { return (orig && orig(rec)) || skips(rec); };
        h.sync_after = [this, orig = h.sync_after](const Rec& rec) {
            size_t l = 0u;
            return (orig && orig(rec)) || (at(rec, l) && mesh_sum_after(rec, l));
        };
        h.async_after = [this, orig = h.async_after](const Rec& rec) {
            size_t l = 0u;
            return (orig && orig(rec)) ||
                   (at(rec, l) && (selects_after(rec, l) || scores_after(rec, l) || chain_sum_after(rec, l)));
        };
        if (std::any_of(fused.begin(), fused.end(), [](uint8_t f) { return f != 0u; })) {
            h.replace_fn = [this, pred = h.replace_pred, orig = h.replace_fn](const Rec& rec, std::string* e) {
                if (pred && orig && pred(rec)) return orig(rec, e);
                if (fuses(rec)) return score_and_sum(rec.layer_idx, /*fuse=*/true, e);
                if (e != nullptr) *e = "mme_idx fuse_wproj: unexpected op in replace_fn: " + rec.op_name;
                return false;
            };
            h.replace_pred = [this, orig = h.replace_pred](const Rec& rec) { return (orig && orig(rec)) || fuses(rec); };
        }
        h.after = [this, orig = h.after](const Rec& rec, std::string* e) {
            return (!orig || orig(rec, e)) && launch_after(rec, e);
        };
    }

    bool launch_after(const Rec& rec, std::string* e) {
        size_t l = 0u;
        if (!at(rec, l)) return true;
        if (selects_after(rec, l)) return slots.select_list(idx->layers.at(rec.layer_idx), active[l], real_rows, e);
        if (scores_after(rec, l)) return score_and_sum(rec.layer_idx, /*fuse=*/false, e);
        if (chain_sum_after(rec, l)) return start_chain_sum(rec.layer_idx, idx->layers.at(rec.layer_idx).full_slots, e);
        if (mesh_sum_after(rec, l)) return start_mesh_sum(rec.layer_idx, idx->layers.at(rec.layer_idx).full_slots, e);
        return true;
    }

    // A layer's score on its slots, then its sum started where that is the layer's way.
    bool score_and_sum(int32_t lid, bool fuse, std::string* e) {
        const size_t   l  = static_cast<size_t>(lid);
        const auto&    lo = idx->layers.at(lid);
        const uint32_t s  = active[l] != 0u ? active[l] : lo.full_slots;
        ks::SlotAsk    ask{0u, s, real_rows};
        ask.async      = early[l] == kNo && (facts.split[l] != 0u || (chain_mode[l] != kOff && facts.chain_async));
        ask.mi         = mi;
        ask.mi_rows    = mi_rows;
        ask.fuse_wproj = fuse;
        ask.mmi        = mmi;
        ask.mmi_rows   = mmi_rows;
        if (!slots.launch(lo, ask, e)) return give_up();
        if (chain_mode[l] == kSplit) return start_chain_sum(lid, s, e);
        return early[l] == kNo || start_mesh_sum(lid, s, e);
    }

    void note_sum(int32_t lid, uint32_t s) {
        inflight.layer = lid;
        inflight.s_act = s;
        inflight.cut   = active[static_cast<size_t>(lid)] != 0u;
    }
    void drop_chain_sum() {
        r.roce_ksob.abort_split_inflight();
        inflight.chain.reset();
    }
    bool give_up() {
        r.reduce->abort();
        return false;
    }
    bool chain_idle(std::string* e) { return !r.roce_ksob.has_inflight() || r.roce_ksob.wait_inflight(kMeshSumTimeoutMs, e); }

    bool start_chain_sum(int32_t lid, uint32_t s, std::string* e) {
        if (inflight.chain.active) {
            drop_chain_sum();
            return fail(e, "ksob split idx_allreduce: overlapping inflight token");
        }
        note_sum(lid, s);
        const auto& lo = idx->layers.at(lid);
        return r.roce_ksob.kick_allreduce_async(lo.scores_va, lo.scores_va, size_t(score_bytes(lo, s)), /*is_fp32=*/false,
                                                inflight.chain, e, kMeshSumTimeoutMs);
    }

    bool start_mesh_sum(int32_t lid, uint32_t s, std::string* e) {
        if (inflight.mesh.active) {
            r.roce->abort_inflight_bf16_deterministic_rank(inflight.mesh);
            return fail(e, "async idx_allreduce: overlapping inflight handle");
        }
        if (!chain_idle(e)) return false;
        note_sum(lid, s);
        const auto& lo = idx->layers.at(lid);
        return r.roce->kick_allreduce_device_bf16_deterministic_rank(r.rank, lo.scores_va, lo.scores_va,
                                                                     size_t(s) * size_t(lo.rows), kMeshSumTimeoutMs,
                                                                     &inflight.mesh, e);
    }

    // The step's collective: a score sum under way is finished, a cut layer's is made here, every other goes on.
    bool sum(const Rec& rec, uint64_t token, std::string* e, const CollectiveCb& inner) {
        if (rec.op_name != "idx_allreduce") return inner(rec, token, e);
        if (inflight.chain.active && rec.layer_idx == inflight.layer) {
            const bool ok = r.roce_ksob.finish_allreduce_async(inflight.chain, e, kMeshSumTimeoutMs);
            inflight.chain.reset();
            return ok && (!inflight.cut || select(rec.layer_idx, inflight.s_act, e));
        }
        if (inflight.mesh.active && rec.layer_idx == inflight.layer) {
            return r.roce->finish_allreduce_device_bf16_deterministic_rank(inflight.mesh, e) &&
                   (!inflight.cut || select(rec.layer_idx, inflight.s_act, e));
        }
        size_t     l      = 0u;
        const bool inside = at(rec, l);
        if (inside && active[l] != 0u) return sum_cut(rec.layer_idx, active[l], e);
        if (!inside || chain_mode[l] == kOff) r.mme_idx.drain_async(r.card.dev());
        return inner(rec, token, e);
    }

    // A cut layer's sum at its record: the score first when nothing ran it yet, the sum, the selects.
    bool sum_cut(int32_t lid, uint32_t s, std::string* e) {
        const size_t l  = static_cast<size_t>(lid);
        const auto&  lo = idx->layers.at(lid);
        if (facts.split[l] == 0u && fused[l] == 0u) {
            ks::SlotAsk ask{0u, s, real_rows, chain_mode[l] != kOff && facts.chain_async, mi, mi_rows};
            // Unsplit cut layers first score here, bypassing score_and_sum.
            if (mmi != nullptr && mmi->small && mmi->covers_layer(lid)) {
                ask.mmi = mmi;
                ask.mmi_rows = mmi_rows;
            }
            if (!slots.launch(lo, ask, e)) return give_up();
        } else if (chain_mode[l] == kOff) {
            r.mme_idx.drain_async(r.card.dev());
        }
        return sum_scores(lo, s, chain_mode[l] != kOff, e) && select(lid, s, e);
    }

    bool sum_scores(const ks::ActiveIdxLayerOps& lo, uint32_t s, bool by_chain, std::string* e) {
        const size_t numel = size_t(s) * size_t(lo.rows), bytes = numel * sizeof(uint16_t);
        if (by_chain) return r.roce_ksob.allreduce_bf16(lo.scores_va, lo.scores_va, numel, kMeshSumTimeoutMs, e);
        const bool by_shm = facts.shm_max > 0u && bytes <= facts.shm_max && shm_sum_ready(r);
        if (!by_shm && !mesh_bf16) return sum_on_host(lo.scores_va, bytes, e);
        if (!chain_idle(e)) return false;
        if (by_shm) return shm_all_reduce(r, lo.scores_va, bytes, banz::ReduceDtype::Bf16, e);
        return r.roce->allreduce_device_bf16_deterministic_rank(r.rank, lo.scores_va, lo.scores_va, numel,
                                                                kMeshSumTimeoutMs, e);
    }

    bool sum_on_host(uint64_t va, size_t bytes, std::string* e) {
        auto& dev = r.card.dev();
        if (!dev.memcpy_d2h(dev.scratch_dev_va(), va, bytes, nullptr, e)) return give_up();
        if (!r.reduce->all_reduce(r.rank, dev.scratch_host_ptr(), bytes, banz::ReduceDtype::Bf16, e)) return false;
        return dev.memcpy_h2d(va, dev.scratch_dev_va(), bytes, nullptr, e) || give_up();
    }

    // The selects of a cut layer on its summed scores; the attention's builder learns when the list is ready.
    bool select(int32_t lid, uint32_t s, std::string* e) {
        const auto& lo = idx->layers.at(lid);
        if (mi != nullptr && mi->can_fuse_post_ar(lid)) return select_and_emit(lid, s, e);
        const bool ok = lo.cand_select != nullptr && !cand_unread
                            ? slots.launch(lo, {1u, s, real_rows, /*async=*/true}, e)
                            : slots.select_list(lo, s, real_rows, e);
        if (!ok) return give_up();
        // A lone select: the emit is a later record of the step, so no list-ready target.
        if (attention::mme_attn_on()) {
            r.mme_attn.record_mask_ready_target(lid, r.card.dev().last_async_chain_target(), /*launch_ends_with_emit=*/false);
        }
        return true;
    }

    // Selects and emits in one chain; with BANZ_CORE_EARLY_SHARD_LIST (early_shard.hpp) the own list rows first.
    bool select_and_emit(int32_t lid, uint32_t s, std::string* e) {
        auto&       dev = r.card.dev();
        ks::RowSpan own{};
        uint64_t    own_tgt = 0ULL;
        const bool  attn    = attention::mme_attn_on();
        const bool  first   = attn && ks::early_shard_list_on() && r.mme_attn.early_shard_rows(own);
        const bool  ok      = first ? r.mme_idx.run_post_ar_emit_early(dev, *mi, lid, s, own, own_tgt, e)
                                    : r.mme_idx.run_post_ar_emit(dev, *mi, lid, s, e, /*async_launch=*/true);
        if (!ok) return give_up();
        if (!attn) return true;
        r.mme_attn.record_mask_ready_target(lid, dev.last_async_chain_target(), /*launch_ends_with_emit=*/true);
        if (own_tgt != 0ULL) r.mme_attn.record_early_target(lid, own_tgt, own);
        return true;
    }
};

}  // namespace banz::core::session
