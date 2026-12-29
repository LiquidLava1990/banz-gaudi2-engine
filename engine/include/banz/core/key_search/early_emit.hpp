// SPDX-License-Identifier: Apache-2.0
#pragma once
// The key list's emit of a prompt step as launches of its own, in place of its record in the step's chain
// (BANZ_CORE_EARLY_SHARD_LIST, early_shard.hpp), the form for a key index that runs from the step's records. The record
// is an op inside the chain that ends at the query's rotary, so the attention's builder waited for that whole chain.
// Here a covered layer's emit leaves the chain (an async replace: the chain before it flushes without a drain) and runs
// as part launches, the rank's own shard rows first; the builder then reads its rows at the own part's target and the
// list at the emit's end. Same kernel, same words (one member a row). With BANZ_CORE_LIST_NEED=2 (list_need.hpp) only
// the rows this card reads are made. No model: `R` is the caller's rank and `D` its step driver, read by field names.
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/key_search/early_shard.hpp"
#include "banz/core/key_search/list_form.hpp"
#include "banz/core/key_search/list_need.hpp"
#include "banz/core/key_search/mme_idx.hpp"
#include "banz/core/key_search/slot_launch.hpp"
#include "banz/step_executor.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::key_search {

template <class D>
inline bool whole_emit_launch(D& d, const banz::LiveStepBuffers& bufs, const banz::OpDispatchRecord& rec,
                              ::ge::TpcLaunchParams& whole, std::string* e) {
    const ::ge::TpcKernelSlot* slot = list_slot(d.registry(), rec.tpc_kernel_name);
    if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ULL) {
        if (e != nullptr) *e = "early emit: kernel not loaded: " + rec.tpc_kernel_name;
        return false;
    }
    chain::put_kernel(whole, *slot);
    whole.grid_size[0] = rec.tpc_grid_x;
    whole.box_size[0]  = 1u;
    return banz::StepExecutor::bind_tpc_launch(rec, bufs, whole, e);
}

// BANZ_CORE_LIST_NEED=2: the proof line of an emit cut to the rows this card reads.
template <class R>
inline void say_list_rows(R& r, int32_t lid, RowSpan own, uint32_t rows) {
    if (!r.mme_attn.need_tally.note_cut()) return;
    std::fprintf(stderr, "[LIST_NEED] rank %u layer %d select and emit on rows %u..%u of %u; cut %llu\n",
                 static_cast<unsigned>(r.rank), lid, own.r0, own.r1, rows,
                 static_cast<unsigned long long>(r.mme_attn.need_tally.cut()));
}

template <class R>
inline void say_early_emit(R& r, int32_t lid, uint32_t launches, RowSpan own, uint32_t rows) {
    auto& tally = r.mme_attn.emit_tally;
    if (!tally.note(launches)) return;
    std::fprintf(stderr, "[EARLY_EMIT] rank %u layer %d emit in %u launches, own rows %u..%u of %u; cut %llu whole %llu\n",
                 static_cast<unsigned>(r.rank), lid, launches, own.r0, own.r1, rows,
                 static_cast<unsigned long long>(tally.cut()), static_cast<unsigned long long>(tally.whole()));
}

template <class R, class D>
inline bool launch_early_emit(R& r, D& d, const banz::LiveStepBuffers& bufs, const banz::OpDispatchRecord& rec,
                              std::string* e) {
    ::ge::TpcLaunchParams whole{};
    if (!whole_emit_launch(d, bufs, rec, whole, e)) return false;
    RowSpan    own  = cut_rows(r.mme_attn.list_rows_made(rec.layer_idx), whole.grid_size[1]);
    const bool only = !own.empty();  // BANZ_CORE_LIST_NEED=2: nobody reads the other rows, they stay unmade
    if (!only && !r.mme_attn.early_shard_rows(own)) own = {};
    std::array<::ge::TpcLaunchParams, 3> pl{};
    uint32_t n = trace_emit_parts(whole, own, kMmeIdxEmitMembers, pl);
    if (only && n < 2u) {
        if (e != nullptr) *e = "list need: " + rec.op_name + " is not one member a row";
        return false;
    }
    if (only) {
        n = 1u;
        say_list_rows(r, rec.layer_idx, own, whole.grid_size[1]);
    }
    auto&          dev     = r.card.dev();
    const uint64_t salt    = (dev.kernel_epoch() << 8u) | static_cast<uint64_t>(rec.layer_idx & 0xFF);
    uint64_t       own_tgt = 0ULL;
    for (uint32_t i = 0u; i < n; ++i) {
        std::vector<::ge::ChainOpSpec> ops;
        MmeIdxCache::push_post_ar_tpc(ops, pl[i], ::ge::ChainBarrierMode::kNone, 0u, false, 5u);
        if (!r.mme_idx.launch_cached_or_temp(dev, launch_key(pl[i], salt), ops, e)) return false;
        if (i == 0u && n > 1u) own_tgt = dev.last_async_chain_target();
    }
    r.mme_attn.record_mask_ready_target(rec.layer_idx, dev.last_async_chain_target(), /*launch_ends_with_emit=*/true);
    if (own_tgt != 0ULL) r.mme_attn.record_early_target(rec.layer_idx, own_tgt, own);
    if (!only) say_early_emit(r, rec.layer_idx, n, own, whole.grid_size[1]);
    return true;
}

// Installs the form for a prompt step (kTraceEmitMinRows rows or more) with the switch on; else nothing. `lmask`: the
// layers whose attention the matrix path runs.
template <class R, class D>
inline void install_early_emit_hooks(R& r, D& d, banz::LiveStepBuffers& bufs, const std::array<uint8_t, 128>& lmask,
                                     uint32_t step_rows) {
    using Rec = banz::OpDispatchRecord;
    if (!trace_emit_split(early_shard_list_on(), step_rows)) return;
    auto is_emit = [lmask](const Rec& rec) -> bool {
        return rec.op_name == "idx_emit" && rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
               lmask[static_cast<size_t>(rec.layer_idx)] != 0u;
    };
    auto orig_pred = bufs.op_hooks.replace_pred;
    bufs.op_hooks.replace_fn = [&r, &d, bp = &bufs, orig_pred, orig_fn = bufs.op_hooks.replace_fn](const Rec& rec,
                                                                                                   std::string* e) -> bool {
        if (orig_pred && orig_fn && orig_pred(rec)) return orig_fn(rec, e);
        return launch_early_emit(r, d, *bp, rec, e);
    };
    bufs.op_hooks.replace_pred = [orig_pred, is_emit](const Rec& rec) -> bool {
        return (orig_pred && orig_pred(rec)) || is_emit(rec);
    };
    bufs.op_hooks.replace_async_pred = [orig = bufs.op_hooks.replace_async_pred, is_emit](const Rec& rec) -> bool {
        return (orig && orig(rec)) || is_emit(rec);
    };
}

// BANZ_CORE_LIST_NEED (list_need.hpp): whether this launch of `d` leaves its block list out, because every layer that
// searches in it lies past the launch's op range (a prompt piece that runs the lower layers only).
template <class R, class D>
inline bool block_list_unread(R& r, const D& d, const ActiveIdxPlanIndex& idx) {
    if (list_need_mode() == 0u || idx.cand_readers.read_in(d.step_op_range_end())) return false;
    if (d.step_goes_on()) return false;  // a later leg of the launch reads it in another plan
    for (const auto& [lid, lo] : idx.layers) {
        if (lo.cand_select == nullptr) continue;
        if (r.mme_attn.need_tally.note_unread()) {
            std::fprintf(stderr, "[LIST_NEED] rank %u layer %d block list left out, no reader in ops 0..%zu of %zu; left out %llu\n",
                         static_cast<unsigned>(r.rank), lid, d.step_op_range_end(), d.trace().ops.size(),
                         static_cast<unsigned long long>(r.mme_attn.need_tally.unread()));
        }
        return true;
    }
    return false;
}

}  // namespace banz::core::key_search
