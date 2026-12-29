// SPDX-License-Identifier: Apache-2.0
#pragma once
// The key index of a step over the slots in use only. The score and select kernels read their slot count from the
// scores tensor, so a launch with that tensor cut to the slots the step's highest position can have filled does the
// same work on less: fewer bytes to sum between the ranks and a score split over all 24 TPCs. Here: which slots a step
// uses, the records of each index layer, the prepared launches kept between steps, and the launch itself, which first
// offers a score to the matrix paths (mme_indexer.hpp, mme_idx.hpp) and to the wide search (wide_hook.hpp).
// No model: `R` is the caller's rank and `D` its step driver, both read by their field and call names.
#include "banz/core/chain/collective_buffer.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/key_search/idx_cand_check.hpp"
#include "banz/core/key_search/idx_real_rows.hpp"
#include "banz/core/key_search/idx_trace.hpp"
#include "banz/core/key_search/list_need.hpp"
#include "banz/core/key_search/mme_idx.hpp"
#include "banz/core/key_search/mme_indexer.hpp"
#include "banz/core/key_search/wide_rank.hpp"
#include "banz/core/launch_keep.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::key_search {

// The records of one index layer and what their scores tensor holds.
struct ActiveIdxLayerOps {
    const banz::OpDispatchRecord* score       = nullptr;
    const banz::OpDispatchRecord* allreduce   = nullptr;
    const banz::OpDispatchRecord* cand_select = nullptr;
    const banz::OpDispatchRecord* select      = nullptr;
    uint64_t                      scores_va   = 0u;
    uint32_t                      full_slots  = 0u;
    uint32_t                      rows        = 0u;
    uint32_t                      ratio       = 1u;
    uint32_t                      cand        = 0u;
    bool                          use_cand    = false;
    uint32_t                      idx_heads   = 0u;  // index heads of the model (wide key search hook)
    uint32_t                      key_dim     = 0u;  // values an index key (wide key search hook)
};

struct ActiveIdxPlanIndex {
    std::unordered_map<int32_t, ActiveIdxLayerOps> layers;
    ListReaders                                    cand_readers;  // ops of the layers that search in the block list
};

// The slots a layer's launch needs when no row stands past `max_pos`: a power of two times 128 up to 2,048, then the
// next multiple of 512, at most the compiled ones.
inline uint32_t slots_in_use(const ActiveIdxLayerOps& lo, int32_t max_pos) noexcept {
    const uint32_t c    = max_pos < 0 ? 0u : static_cast<uint32_t>(max_pos + 1) / lo.ratio;
    const uint32_t need = lo.use_cand ? 8u * std::min((c + 7u) / 8u, lo.cand) : c;
    uint32_t       s    = 128u;
    if (need <= 2048u) {
        while (s < need && s < lo.full_slots) s <<= 1u;
    } else {
        s = ((need + 511u) / 512u) * 512u;
    }
    return std::min(s, lo.full_slots);
}

// The scores tensor of a launch ([full, rows] at `va`) cut to `slots`; false when the launch has none of that size.
inline bool cut_scores(uint64_t va, uint32_t full, uint32_t rows, uint32_t slots, ::ge::TpcLaunchParams& params) {
    for (::ge::BlockTpcTensor& t : params.tensors) {
        const uint64_t at = uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
        if (at != va || t.dim_0_size != full || t.dim_1_size != rows) continue;
        const uint32_t cfg = t.tensor_config, pad = t.padding_value;
        t               = ::ge::make_tpc_tensor_2d(va, ::ge::kTpcDtBf16, slots, rows);
        t.tensor_config = cfg;
        t.padding_value = pad;
        return true;
    }
    return false;
}

// BANZ_CORE_LAUNCH_KEEP: the card's side of the kept launches (banz/core/launch_keep.hpp). Prepared launches run on
// compute0 only, so an idle compute0 means no queued launch can read a parked image.
template <class Dev>
struct IdxKeepCard {
    Dev& dev;
    bool busy() noexcept { return dev.has_async_chain() && dev.compute_busy(); }
    bool wait(std::string* err) { return !dev.has_async_chain() || dev.wait_chain(err, 5000.0); }
    void free(::ge::PreparedLaunch& pl) noexcept { dev.free_prepared_launch(pl); }
};

struct ActiveIdxCache {
    struct LaunchEntry {
        ::ge::PreparedLaunch pl{};
        uint64_t             last_use = 0ULL;
        // The bound launch: idx_trace relaunches it as a stamped one-op chain; the wide key search reads the score's
        // tensors from it. Kept only in timeline builds or with BANZ_DECODE_IDX_MME_WIDE=1.
        ::ge::TpcLaunchParams params{};
        bool                  range = false;  // BANZ_CORE_LAUNCH_KEEP: a slow range launch, in the range pool
    };
    using Launches = std::unordered_map<uint64_t, LaunchEntry>;
    std::unordered_map<uint64_t, ActiveIdxPlanIndex> plans;
    Launches                                         launches;
    uint64_t                                         use_tick = 0ULL;
    bool                                             logged_active = false;
    bool                                             logged_skip_zero = false;
    std::vector<::ge::PreparedLaunch>                parked;  // BANZ_CORE_LAUNCH_KEEP: thrown out, freed when idle
    launch_keep::Counts                              keep;    // the counter line, both states

    static uint64_t mix(uint64_t h, uint64_t v) noexcept { return (h ^ v) * 1099511628211ULL; }

    // A prepared launch for the cache, its bound launch kept beside it when a reader needs it.
    static LaunchEntry entry(::ge::PreparedLaunch&& pl, uint64_t tick, const ::ge::TpcLaunchParams& params) {
        LaunchEntry ent{};
        ent.pl       = std::move(pl);
        ent.last_use = tick;
#ifdef BANZ_DEVICE_TIMELINE
        ent.params = params;
#else
        if (idx_wide::rows_on()) ent.params = params;
#endif
        return ent;
    }

    template <class Dev>
    void clear(Dev& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : launches) {
                if (kv.second.pl.valid()) dev.free_prepared_launch(kv.second.pl);
            }
        }
        IdxKeepCard<Dev> card{dev};
        launch_keep::clear(parked, card, keep, dev.is_open());
        launches.clear();
        plans.clear();
    }

    // The index layers of driver `d`'s plan at `arena`, worked out once a plan.
    template <class D>
    const ActiveIdxPlanIndex& index_for(const D& d, uint64_t arena) {
        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(d.trace().ops.size()));
        if (const auto it = plans.find(key); it != plans.end()) return it->second;
        ActiveIdxPlanIndex out;
        const auto&        spec = d.graph().spec();
        for (auto& [lid, lo] : layer_records(spec, d.trace().ops, out.cand_readers)) {
            if (measure(spec, d.activation_plan(), arena, static_cast<uint32_t>(lid), lo)) out.layers.emplace(lid, lo);
        }
        return plans.emplace(key, std::move(out)).first->second;
    }

private:
    template <class Spec, class Ops>
    static std::unordered_map<int32_t, ActiveIdxLayerOps> layer_records(const Spec& spec, const Ops& ops,
                                                                        ListReaders& readers) {
        std::unordered_map<int32_t, ActiveIdxLayerOps> found;
        for (size_t at = 0u; at < ops.size(); ++at) {
            const banz::OpDispatchRecord& op = ops[at];
            if (op.layer_idx < 0 || !spec.is_index_source_layer(static_cast<uint32_t>(op.layer_idx))) continue;
            if (spec.uses_candidates(static_cast<uint32_t>(op.layer_idx))) readers.add(at);
            if (op.op_name == "idx_score") {
                found[op.layer_idx].score = &op;
            } else if (op.op_name == "idx_allreduce") {
                found[op.layer_idx].allreduce = &op;
            } else if (op.op_name == "idx_cand_select") {
                found[op.layer_idx].cand_select = &op;
            } else if (op.op_name == "idx_select") {
                found[op.layer_idx].select = &op;
            }
        }
        return found;
    }

    // The scores tensor of a layer: whole BF16 rows of a multiple of 128 slots, else the layer is left as planned.
    template <class Spec>
    static bool measure(const Spec& spec, const act::ActivationPlan& plan, uint64_t arena, uint32_t lid,
                        ActiveIdxLayerOps& lo) {
        if (lo.score == nullptr || lo.allreduce == nullptr || lo.select == nullptr) return false;
        const act::PlannedBuffer* x    = chain::collective_buffer(plan, *lo.allreduce);
        const uint32_t            rows = lo.score->rows;
        if (x == nullptr || x->dtype != ::ge::kTpcDtBf16 || rows == 0u) return false;
        const uint64_t row_bytes = uint64_t(rows) * sizeof(uint16_t);
        if (x->bytes == 0u || (x->bytes % row_bytes) != 0u) return false;
        const uint64_t full = x->bytes / row_bytes;
        if (full == 0u || full > 0xFFFFFFFFull || (full % 128u) != 0u) return false;
        const auto& search = spec.attention.sparse_indexer;
        lo.scores_va  = arena + x->offset;
        lo.full_slots = static_cast<uint32_t>(full);
        lo.rows       = rows;
        lo.ratio      = std::max(1u, spec.compress_ratio(lid));
        lo.use_cand   = spec.uses_candidates(lid);
        lo.cand       = search.candidate_topk_blocks;
        lo.idx_heads  = search.num_heads;
        lo.key_dim    = search.head_dim;
        return true;
    }
};

// A step's rows as the matrix index over several chats reads them.
struct MatrixRows {
    uint32_t       active      = 0u;
    const int32_t* slots       = nullptr;
    size_t         slots_n     = 0u;
    const int32_t* positions   = nullptr;
    size_t         positions_n = 0u;
};

// One launch: which op of the layer (0 score, 1 select in the block list, 2 select of the key list), on how many slots,
// behind the launches before it or on its own, and the matrix plans a score may take.
struct SlotAsk {
    uint32_t                   kind       = 0u;
    uint32_t                   s_act      = 0u;
    uint32_t                   real_rows  = 0u;  // the step's, 0: not known
    bool                       async      = false;
    const MmeIdxPlanIndex*     mi         = nullptr;
    uint32_t                   mi_rows    = 0u;
    bool                       fuse_wproj = false;  // the query weight projection was left to this launch
    const MmeIndexerPlanIndex* mmi        = nullptr;
    MatrixRows                 mmi_rows{};
    uint32_t                   range_r0   = 0u;  // these rows only (range_rows 0: all)
    uint32_t                   range_rows = 0u;

    // BANZ_CORE_LIST_NEED=2: a select named with a range runs on those rows only.
    bool part_select() const noexcept { return kind == 2u && range_rows != 0u; }
    bool slow_range() const noexcept { return kind != 2u && range_rows != 0u; }
};

using TpcBinder = std::function<bool(const banz::OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*)>;

// The wide key search (wide_rank.hpp) as a score's launch meets it: the list read before it, and the search in its place.
struct WideSearch {
    template <class R>
    static bool read_lists(R& r, const ActiveIdxCache::LaunchEntry& ent, int32_t layer, std::string* err) {
        return !idx_wide::lists_on() || idx_wide::read_lists(r, ent, layer, err);
    }

    // `done` when it took the launch. False: it failed after it had begun.
    template <class R, class D>
    static bool take(R& r, D& d, const ActiveIdxLayerOps& lo, const SlotAsk& ask, const ActiveIdxCache::LaunchEntry& ent,
                     bool& done, std::string* err) {
        if (!idx_wide::on()) return true;
        const uint32_t world = (r.cfg != nullptr && r.cfg->world != 0u) ? r.cfg->world : 1u;
        idx_wide::Exec x     = idx_wide::rank_exec(r, d, MmeIdxCache::mme_idx_chain_opts(), ask.async);
        std::string    why;
        const idx_wide::Took took = idx_wide::try_score({static_cast<uint32_t>(lo.score->layer_idx), lo.ratio, ask.s_act,
                                                         lo.idx_heads, world, lo.key_dim, &ent.params}, &x, why);
        if (took == idx_wide::Took::kError) {
            if (err != nullptr) *err = "wide key search: " + why;
            return false;
        }
        done = took == idx_wide::Took::kTaken;
        return !done || !idx_wide::check_on() || idx_wide::check_taken(r, ent, err);
    }
};

template <class R, class D, class Wide = WideSearch>
struct SlotLauncher {
    R&               r;
    D&               d;
    uint64_t         arena;
    const TpcBinder& bind;

    bool launch(const ActiveIdxLayerOps& lo, const SlotAsk& ask, std::string* err) {
        const banz::OpDispatchRecord* op = ask.kind == 0u ? lo.score : (ask.kind == 1u ? lo.cand_select : lo.select);
        if (op == nullptr) return fail(err, "active_idx: missing op record for kind " + std::to_string(ask.kind));
        bool done = false;
        if (ask.kind == 0u && !by_matrix(lo, *op, ask, done, err)) return false;
        return done || by_slots(lo, *op, ask, err);
    }

    // The select of a layer's key list, behind the launches before it; with BANZ_CORE_LIST_NEED=2 on the rows this
    // card makes in the step under way (MmeAttnCache::note_list_rows; the emit asks for the same rows).
    bool select_list(const ActiveIdxLayerOps& lo, uint32_t s_act, uint32_t real_rows, std::string* err) {
        const uint32_t grid = idx_rows::launch_rows(lo.rows, real_rows, idx_rows::on());
        const RowSpan  made = cut_rows(r.mme_attn.list_rows_made(lo.select->layer_idx), grid);
        SlotAsk ask{2u, s_act, real_rows, /*async=*/true};
        ask.range_r0   = made.r0;
        ask.range_rows = made.rows();
        return launch(lo, ask, err);
    }

private:
    using Rec     = banz::OpDispatchRecord;
    using Entries = ActiveIdxCache::Launches;
    using Entry   = typename Entries::iterator;

    static bool fail(std::string* err, std::string why) {
        if (err != nullptr) *err = std::move(why);
        return false;
    }

    static SlotAsk plain(const SlotAsk& ask) { return {ask.kind, ask.s_act, ask.real_rows, ask.async}; }

    // The matrix paths of a score: `done` when one took it. False: a path failed after it had begun.
    bool by_matrix(const ActiveIdxLayerOps& lo, const Rec& op, const SlotAsk& ask, bool& done, std::string* err) {
        if (ask.mmi != nullptr && !ask.fuse_wproj && ask.mmi->covers_layer(op.layer_idx)) {
            if (!by_indexer(lo, op, ask, done, err)) return false;
            if (done) return true;
        }
        return ask.mi == nullptr || by_fp8(op, ask, done, err);
    }

    bool by_indexer(const ActiveIdxLayerOps& lo, const Rec& op, const SlotAsk& ask, bool& done, std::string* err) {
        const MatrixRows&   m = ask.mmi_rows;
        std::string         why;
        std::vector<RowRun> slow;  // rows the matrix windows left to the slow score
        if (!r.mme_indexer.run_layer(r.card.dev(), *ask.mmi, op.layer_idx, ask.s_act, m.active, m.slots, m.slots_n,
                                     m.positions, m.positions_n, r.rank, &why, ask.async, &slow)) {
            return why.empty() || fail(err, std::move(why));
        }
        const uint64_t falls = range_fallbacks();  // a fallback scores the whole step
        for (const RowRun& s : slow) {
            if (range_fallbacks() != falls) break;
            SlotAsk part{0u, ask.s_act, lo.rows, ask.async};
            part.range_r0   = s.r0;
            part.range_rows = s.rows;
            if (!launch(lo, part, err)) return false;
        }
        return done = true;
    }

    bool by_fp8(const Rec& op, const SlotAsk& ask, bool& done, std::string* err) {
        std::string why;
        const bool  fuse = ask.fuse_wproj && ask.mi->can_fuse_wproj(op.layer_idx);
        if (r.mme_idx.run_layer(r.card.dev(), *ask.mi, op.layer_idx, ask.s_act, ask.mi_rows, &why, ask.async,
                                /*bt_uniform_hint=*/false, fuse)) {
            r.mme_indexer.drop_cand_check(op.layer_idx, r.rank, "the mme_idx path took the layer");
            return done = true;
        }
        if (!why.empty()) return fail(err, std::move(why));
        if (!fuse) return true;
        // The projection was replaced for the fused launch, so it runs on its own before the kernel's score.
        const auto it = ask.mi->layers.find(op.layer_idx);
        if (it == ask.mi->layers.end() || !it->second.has_wproj) {
            return fail(err, "active_idx: fused idx_wproj fallback missing layer plan");
        }
        const auto& lp = it->second;
        return r.card.dev().launch_mme_sync(ask.mi->tmpl_wproj, lp.wproj_a_va, lp.wproj_b_va, lp.wproj_c_va, nullptr, err);
    }

    // The kernel's own launch, prepared once and kept.
    bool by_slots(const ActiveIdxLayerOps& lo, const Rec& op, const SlotAsk& ask, std::string* err) {
        const uint32_t grid_rows = idx_rows::launch_rows(lo.rows, ask.real_rows, idx_rows::on());
        const uint64_t key       = key_of(lo, op, ask, grid_rows);
        auto&          c         = r.active_idx;
        auto           it        = c.launches.find(key);
        if (it != c.launches.end() && it->second.pl.valid()) {
            it->second.last_use = ++c.use_tick;
            return run_kept(lo, op, ask, it, err);
        }
        ::ge::TpcLaunchParams params{};
        bool                  whole = false;
        if (!make_params(lo, op, ask, grid_rows, params, whole, err)) return false;
        if (whole) return launch(lo, plain(ask), err);
        ++c.keep.misses;
        const int kept = launch_keep::on() ? prepare_parking(params, key, ask.slow_range(), it, err)
                                           : prepare(params, key, it, err);
        if (kept < 0) return false;
        // A prepare with no card room even in an empty cache launches at once.
        if (kept == 0) return r.card.dev().launch_tpc_sync(params, nullptr, err) && checked(op, ask, err);
        return run_kept(lo, op, ask, it, err);
    }

    uint64_t key_of(const ActiveIdxLayerOps& lo, const Rec& op, const SlotAsk& ask, uint32_t grid_rows) const {
        uint64_t key = 14695981039346656037ULL;
        for (const uint64_t v : {arena, static_cast<uint64_t>(op.layer_idx), uint64_t(ask.kind), uint64_t(lo.rows),
                                 uint64_t(ask.s_act)}) {
            key = ActiveIdxCache::mix(key, v);
        }
        if (grid_rows != lo.rows) key = ActiveIdxCache::mix(key, grid_rows);
        if (ask.range_rows != 0u) {
            key = ActiveIdxCache::mix(key, uint64_t(ask.range_r0) | (uint64_t(ask.range_rows) << 20u) | (uint64_t{1} << 40u));
        }
        return ActiveIdxCache::mix(key, r.card.dev().kernel_epoch());
    }

    // The launch as the record binds it, on the ask's slots and rows. `whole`: a slow range whose tensors cannot move,
    // so the slow score takes the whole piece (it writes the windows' rows once more with the same scores).
    bool make_params(const ActiveIdxLayerOps& lo, const Rec& op, const SlotAsk& ask, uint32_t grid_rows,
                     ::ge::TpcLaunchParams& params, bool& whole, std::string* err) {
        const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(op.tpc_kernel_name);
        if (slot == nullptr) return fail(err, "active_idx: kernel not loaded: " + op.tpc_kernel_name);
        chain::put_kernel(params, *slot);
        params.grid_size[0] = op.tpc_grid_x;
        params.box_size[0]  = 1u;
        if (!bind || !bind(op, params, err)) return false;
        if (!cut_scores(lo.scores_va, lo.full_slots, lo.rows, ask.s_act, params)) {
            return fail(err, "active_idx: failed to locate scores tensor for " + op.op_name);
        }
        if (ask.slow_range() && !move_score_rows(params.tensors, lo.rows, ask.range_r0, ask.range_rows)) {
            say_range_fallback(op.op_name, ask.range_r0, ask.range_rows);
            return whole = true;
        }
        if (grid_rows != lo.rows) idx_rows::note_first_cut(ask.kind, grid_rows, lo.rows);
        const idx_rows::Space sp = idx_rows::space(ask.kind, ask.s_act, ask.slow_range() ? ask.range_rows : grid_rows);
        for (size_t i = 0u; i < sp.grid.size(); ++i) {
            params.grid_size[i] = sp.grid[i];
            params.box_size[i]  = sp.box[i];
        }
        if (!ask.part_select()) return true;
        const ::ge::TpcLaunchParams all = params;
        return row_part_launch(all, grid_rows, {ask.range_r0, ask.range_r0 + ask.range_rows}, idx_rows::kTpcs, params) ||
               fail(err, "list need: " + op.op_name + " is not one member a row");
    }

    // Prepares the launch of `key` and keeps it. 1 kept (`it` points at it), 0 no card room even with the cache empty,
    // -1 a failed wait. A full cache, or a card without room, throws out the least used launch behind one wait.
    int prepare(::ge::TpcLaunchParams& params, uint64_t key, Entry& it, std::string* err) {
        auto& c       = r.active_idx;
        auto& dev     = r.card.dev();
        bool  drained = false;
        auto  drain   = [&]() -> bool {
            if (drained || !dev.has_async_chain()) return true;
            if (!dev.wait_chain(err, 5000.0)) return false;
            ++c.keep.waits;
            return drained = true;
        };
        auto throw_out = [&]() -> bool {
            if (!drain()) return false;
            const Entry victim = launch_keep::least_used(c.launches, false, /*any=*/true);
            if (victim->second.pl.valid()) dev.free_prepared_launch(victim->second.pl);
            if (victim == it) it = c.launches.end();
            c.launches.erase(victim);
            idx_rows::note_evict();
            ++c.keep.throw_outs;
            return true;
        };
        if (c.launches.size() >= launch_keep::kMainCap && !throw_out()) return -1;
        ::ge::PreparedLaunch pl{};
        std::string          perr;
        while (!dev.prepare_tpc_launch(params, pl, &perr, /*invalidate_icache=*/true)) {
            if (c.launches.empty()) return 0;
            if (!throw_out()) return -1;
        }
        if (it != c.launches.end() && it->second.pl.valid()) {
            if (!drain()) return -1;
            dev.free_prepared_launch(it->second.pl);
        }
        it = c.launches.insert_or_assign(key, ActiveIdxCache::entry(std::move(pl), ++c.use_tick, params)).first;
        return 1;
    }

    // The same with BANZ_CORE_LAUNCH_KEEP: range launches in a pool of their own, thrown out launches parked, not
    // waited for. The launch's bytes are the same.
    int prepare_parking(::ge::TpcLaunchParams& params, uint64_t key, bool range, Entry& it, std::string* err) {
        namespace lk = launch_keep;
        auto&          c    = r.active_idx;
        auto&          dev  = r.card.dev();
        const uint64_t outs = c.keep.throw_outs;
        IdxKeepCard<std::remove_reference_t<decltype(dev)>> card{dev};
        lk::drop_stale(c.launches, it, c.keep);
        it = c.launches.end();
        ::ge::PreparedLaunch pl{};
        std::string          perr;
        int                  room = lk::make_room(c.launches, range, c.parked, card, c.keep, err) ? 1 : -1;
        while (room > 0 && !dev.prepare_tpc_launch(params, pl, &perr, /*invalidate_icache=*/true)) {
            room = lk::free_for_prepare(c.launches, c.parked, card, c.keep, err);
        }
        for (uint64_t n = outs; n < c.keep.throw_outs; ++n) idx_rows::note_evict();
        if (room <= 0) return room;
        ActiveIdxCache::LaunchEntry ent = ActiveIdxCache::entry(std::move(pl), ++c.use_tick, params);
        ent.range                       = range;
        it = lk::insert(c.launches, key, std::move(ent), c.keep);
        return 1;
    }

    // The check of the dense block scores against this score, for a layer the matrix index covers on a step past 16K.
    bool checked(const Rec& op, const SlotAsk& ask, std::string* err) {
        if (ask.kind != 0u) return true;
        const bool past = ask.mmi != nullptr && ask.mmi->covers_layer(op.layer_idx) &&
                          cand_check::past_16k(ask.mmi_rows.positions, ask.mmi_rows.positions_n);
        return r.mme_indexer.finish_cand_check(r.card.dev(), op.layer_idx, ask.s_act, past, r.rank, err);
    }

    bool run_kept(const ActiveIdxLayerOps& lo, const Rec& op, const SlotAsk& ask, const Entry& it, std::string* err) {
        bool done = false;
        if (ask.kind == 0u && (!Wide::read_lists(r, it->second, op.layer_idx, err) ||
                               !Wide::take(r, d, lo, ask, it->second, done, err))) {
            return false;
        }
        if (done) return true;
        auto&      dev   = r.card.dev();
        const bool async = ask.async && dev.has_async_chain();
#ifdef BANZ_DEVICE_TIMELINE
        if (idx_trace::on()) return idx_trace::launch(dev, it->second.params, async, err) && checked(op, ask, err);
#endif
        const ::ge::PreparedLaunch& pl = it->second.pl;
        return (async ? dev.launch_prepared_async(pl, err, pl.code_hash)
                      : dev.launch_prepared_sync(pl, nullptr, err, pl.code_hash)) && checked(op, ask, err);
    }
};

}  // namespace banz::core::key_search
