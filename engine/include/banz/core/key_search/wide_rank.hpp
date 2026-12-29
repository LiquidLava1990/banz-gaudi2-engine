// SPDX-License-Identifier: Apache-2.0
// The wide key search on a rank: its card resources, the executor call of one score launch, the check mode and the list
// read. No model: `R` is the caller's rank, read by its field names (cfg, card, rank, mme_indexer, wide_idx), the
// launch entry by its bound launch `params` and its prepared one `pl`.
#pragma once

#include "banz/core/cand_union.hpp"
#include "banz/core/key_search/wide_hook.hpp"
#include "banz/core/session/host_card.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace banz::core::idx_wide {

// The wide key search's rank resources, looked up once with the switch on: the prompt indexer's gather and reduce
// kernels (the rank's indexer, loaded here when not yet), the key tile and dots at d.slots()[0] (the matrix attention
// region's start, idle while a layer scores) and the bound arrays' HBM ring. Not ready keeps the reason, and every
// launch then keeps today's TPC score with that reason in the refusal log.
template <class R, class Driver>
inline void open_rank(R& r, Driver& d) {
    RankState& st = r.wide_idx;
    if (st.tried) return;
    st.tried  = true;
    auto& dev = r.card.dev();
    if (r.cfg == nullptr || !dev.is_open()) {
        st.why = "no card";
        return;
    }
    std::string e;
    (void)r.mme_indexer.ensure_resources(dev, d, r.cfg->elfs, &e);  // its own SRAM plan is not used here
    const auto&    mi   = r.mme_indexer;
    const uint64_t             base = d.slots()[0];
    const auto                 win  = dev.query_sram_window();
    const uint64_t             need = form_sram_bytes(form());
    if (mi.kg_va == 0ULL || mi.red_va == 0ULL) {
        st.why = "gather or reduce kernel not loaded" + (e.empty() ? std::string{} : ": " + e);
    } else if (!win.has_value() || !exec_sram_fits(base, win->base, win->bytes, need)) {
        st.why = "no SRAM room";
    } else if (!st.open_ring(dev, e)) {
        st.why = "bound arrays ring: " + e;
    }
    if (!st.why.empty()) return;
    st.res.kernels.gather = {mi.kg_va, mi.kg_hash, mi.kg_sv};
    st.res.kernels.reduce = {mi.red_va, mi.red_hash, mi.red_sv};
    st.res.sram_tile      = base;
    st.res.sram_dots      = base + banz::idx_exec_sizes(banz::kIdxExecTileSlots, 1u, 1u, 0u).sram_tile;
    st.res.sram_win_base  = win->base;
    st.res.sram_win_bytes = win->bytes;
    st.ready              = true;
}

// Check mode (BANZ_DECODE_IDX_MME_WIDE_CHECK=1, card sessions only): after a taken launch the wide scores are read
// back, the TPC idx_score runs on the same tensor and is read back, and the two are compared byte for byte up to
// each row's tile end ("scores equal" or "scores differ" a layer in the check log). The TPC scores stay. Two syncs
// and two reads a launch: never for speed.
template <class R, class Entry>
inline bool check_taken(R& r, const Entry& ent, std::string* err) {
    auto&                       dev = r.card.dev();
    const LastTaken&  t   = last_taken();
    const ::ge::BlockTpcTensor& sc  = ent.params.tensors[kScores];
    const uint32_t              S = sc.dim_0_size, rows = sc.dim_1_size;
    const uint64_t              va = tensor_va(sc), bytes = score_bytes(S, rows);
    std::vector<uint16_t>       a(size_t(S) * rows), b(a.size());
    std::string                 e;
    const bool ok = rows >= banz::idx_rows(t.launch) && (!dev.has_async_chain() || dev.wait_chain(&e, 5000.0)) &&
                    r.card.get(va, a.data(), bytes, e) &&
                    dev.launch_prepared_sync(ent.pl, nullptr, &e, ent.pl.code_hash) &&
                    r.card.get(va, b.data(), bytes, e);
    if (!ok) {
        if (err != nullptr) *err = "wide key search check: " + (e.empty() ? std::string("rows past the scores") : e);
        return false;
    }
    note_check(t.layer, compare_scores(a.data(), b.data(), S, t.launch));
    return true;
}

// List read (BANZ_DECODE_IDX_LIST_READ=1, card runs only): before a due candidate layer's score, the chain is waited,
// the candidate lists [MC, R] the layer reads are read back and one [IDX_LISTS] line prints the union size a chat over
// the row cap. The score then runs as today.
template <class R, class Entry>
inline bool read_lists(R& r, const Entry& ent, int32_t layer, std::string* err) {
    const std::vector<banz::core::IdxWideRow>& rows = step_rows();
    if (!lists_due(ent.params, r.rank, rows.size(), step_id())) return true;
    const ::ge::BlockTpcTensor& c  = ent.params.tensors[kCand];
    const uint32_t              mc = c.dim_0_size;
    if (c.dim_1_size != rows.size() || mc == 0u) return true;
    auto&                dev = r.card.dev();
    std::vector<int32_t> cand(size_t(mc) * rows.size());
    std::string          e;
    if ((dev.has_async_chain() && !dev.wait_chain(&e, 5000.0)) ||
        !r.card.get(tensor_va(c), cand.data(), cand.size() * sizeof(int32_t), e)) {
        if (err != nullptr) *err = "candidate list read: " + e;
        return false;
    }
    const std::string line = lists_line(step_id(), static_cast<uint32_t>(layer),
                                                  banz::core::cand_union_stats(cand.data(), mc, rows), mc);
    std::fprintf(stderr, "%s\n", line.c_str());
    return true;
}

// The executor call of one score launch: the card, the rank's state, the bounds upload, this step, the switched form
// (BANZ_DECODE_IDX_MME_WIDE_FORM: plain, sets or batches) and the chain options of the existing matrix indexer chains.
template <class R, class Driver>
inline Exec rank_exec(R& r, Driver& d, const ::ge::ChainBuildOptions& opts, bool async_launch) {
    open_rank(r, d);
    Exec x;
    x.dev    = &r.card.dev();
    x.st     = &r.wide_idx;
    x.step   = step_id();
    x.async  = async_launch;
    x.form   = form();
    x.opts   = opts;
    x.upload = [&r](uint64_t va, const void* src, size_t bytes, std::string& err) {
        return r.card.put_batch({session::Card::PutSlice{va, src, bytes, 0ULL}}, err);
    };
    return x;
}

// True when the bucket's tables hold the wide key search's step rows (core idx_wide_tables_hold: same row count,
// same slot on every real row; padding rows, which carry the padding slot, are not compared).
template <class Bucket>
inline bool rows_match(const Bucket& b) {
    return banz::core::idx_wide_tables_hold(b.table_slots, step_rows());
}

// The wide key search's host table reader of a bucket: the launch rows of the table written to `va` (point_batch_tables
// puts table t at table_vas[t]), `width` entries a row, from the pinned host copy or the staging buffers, so nothing
// is read back from the card. False when the bucket's rows are not the step's, no table of that width sits at `va`
// or the host copy lacks rows (session/row_fill.hpp).
template <class Bucket>
inline TableReader bucket_tables(const Bucket& b) {
    return [&b](uint64_t va, uint32_t width, std::vector<int32_t>& out) {
        if (b.host_stale || !rows_match(b)) return false;  // host_stale: the card filled rows the host copy lacks
        const bool pinned = b.table_host.ready();
        for (size_t t = 0u; t < b.table_vas.size(); ++t) {
            if (b.table_vas[t] != va || b.table_per_row[t] != width || (!pinned && t >= b.table_bufs.size())) continue;
            const auto*    host = static_cast<const uint8_t*>(b.table_host.host);
            const int32_t* src  = pinned ? reinterpret_cast<const int32_t*>(host + b.table_offsets[t])
                                         : b.table_bufs[t].values.data();
            out.assign(src, src + b.table_slots.size() * size_t(width));
            return true;
        }
        return false;
    };
}

}  // namespace banz::core::idx_wide
