// SPDX-License-Identifier: Apache-2.0
// A drafter's walk over every word on the cards (BANZ_DRAFT_FULL_WALK=1; rules in banz/core/drafts/full_walk.hpp). After
// the draft graph has left its logits [rows][V / world] on the card, each rank runs, per position s: the part kernel (its
// best word a box after the winner of the last exchange), the slot kernel (its slot of the exchange buffer, zeros
// elsewhere) and the sum of the buffer over the ranks (FP32; one slot with a word and zeros elsewhere make any sum order
// exact, so the sum is an all-gather bit for bit). Position s + 1 reads buffer s. At the end rank 0 reads every buffer
// once and picks the words (drafts_from_heads); the host's logits read, top k and walk do not run.
// The sum goes by wire when the rank's FP32 sums do (Rank::fp32_by_wire), else by the host rank order reduce; one host
// call a position. Tables: the host quantizes the pair tables once and hands them over (tables_slot); each rank uploads
// its part in the FP8 card order on its first walk. Fail closed: a rank that cannot open the walk fails the draft with
// the reason (the ranks must sum together), never a silent fallback. Asked per launch (RankDraftTop::walk_ask, cleared on
// use). No model: widths, vocabulary and tables come from the caller.
#pragma once

#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/drafts/full_walk.hpp"
#include "banz/core/exchange_fp32_sum.hpp"
#include "banz/core/session/draft_walk.hpp"
#include "banz/core/session/rank_sums.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace banz::core::session {

namespace card_walk {

inline constexpr const char* kPartKernel = "banz_pair_walk_part_fp8.o";
inline constexpr const char* kWideKernel = "banz_pair_walk_part_wide.o";
inline constexpr const char* kSlotKernel = "banz_pair_walk_slot_fp8.o";

// The host FP8 tables, set once by the runner before the first draft.
inline std::shared_ptr<const drafts::Fp8Pairs>& tables_slot() {
    static std::shared_ptr<const drafts::Fp8Pairs> t;
    return t;
}

// One rank's card state (one rank thread each).
struct RankState {
    bool               tried = false, ready = false, wide = false;  // wide: lever 2, words across the lanes
    std::string        why;
    KernelText part, slot;
    ge::HbmAlloc       succ, succ_scale, pred, pred_scale, prev, boxes, xout;
    drafts::VocabPart     words;
    uint64_t           walks = 0u;
    uint32_t           most_chats = 0u;  // the largest launch the proof line has named
    std::vector<float> host;
};

inline RankState& state(uint32_t rank) {
    static std::array<RankState, 8> s;
    return s[rank & 7u];
}

inline bool alloc(ge::DirectScalCard& dev, uint64_t bytes, ge::HbmAlloc& out, std::string& err) {
    out = dev.alloc_hbm(std::max<uint64_t>(bytes, 4096u), &err);
    return out.valid() || (err = "full walk: no HBM for " + std::to_string(bytes) + " B: " + err, false);
}

// One FP8 table part: codes in the card order (wide: the words across the lanes form), then its scales.
template <class R>
inline bool upload_table(R& r, bool wide, const std::vector<uint8_t>& codes, const std::vector<float>& scales,
                         drafts::VocabPart w, ge::HbmAlloc& c_buf, ge::HbmAlloc& s_buf, std::string& err) {
    std::vector<uint8_t>  rows;
    std::vector<uint16_t> wide_rows;
    std::string           why;
    const bool made = wide ? drafts::wide_card_rows(codes.data(), codes.size(), drafts::kCardWalkRank, w, wide_rows, &why)
                           : drafts::fp8_card_rows(codes.data(), codes.size(), drafts::kCardWalkRank, w, rows, &why);
    if (!made) return (err = why, false);
    const void*    from  = wide ? static_cast<const void*>(wide_rows.data()) : rows.data();
    const uint64_t bytes = wide ? wide_rows.size() * sizeof(uint16_t) : rows.size();
    auto&          dev   = r.card.dev();
    return alloc(dev, bytes, c_buf, err) && alloc(dev, uint64_t(w.count) * 4u, s_buf, err) &&
           r.card.put(c_buf.dev_va, from, bytes, err) &&
           r.card.put(s_buf.dev_va, scales.data() + w.first, uint64_t(w.count) * 4u, err);
}

// The two kernels, once each: at boot (the tables come later) or from open().
template <class R>
inline bool load_kernels(R& r, std::string& err) {
    RankState& st   = state(r.rank);
    auto       load = [&](const char* file, KernelText& k) {
        return k.valid() || load_roce_kernel_file(r.card.dev(), r.cfg->elfs, file, k, err);
    };
    st.wide = drafts::full_walk_wide_from_env();
    return load(st.wide ? kWideKernel : kPartKernel, st.part) && load(kSlotKernel, st.slot);
}

// Kernels, table parts and the buffers for the largest chat limit of this start (walk_chats_room).
template <class R>
inline bool open(R& r, RankState& st, std::string& err) {
    const auto  t0 = std::chrono::steady_clock::now();
    const auto& q  = tables_slot();
    if (q == nullptr || !q->ready() || q->rank != drafts::kCardWalkRank || r.cfg == nullptr) {
        return (err = "full walk: no FP8 pair tables of rank 256 handed to the session", false);
    }
    const uint32_t world = std::max(1u, r.cfg->world);
    st.words             = drafts::vocab_part(q->vocab, world, r.rank);
    const drafts::CardWalkBytes b =
        drafts::card_walk_bytes(drafts::CardWalkShape{q->vocab, world, r.rank, drafts::walk_chats_room(), 0u, 0u});
    auto& dev = r.card.dev();
    const bool ok = load_kernels(r, err) &&
                    upload_table(r, st.wide, q->succ, q->succ_scale, st.words, st.succ, st.succ_scale, err) &&
                    upload_table(r, false, q->pred, q->pred_scale, st.words, st.pred, st.pred_scale, err) &&
                    alloc(dev, b.exchange, st.prev, err) && alloc(dev, b.boxes, st.boxes, err) &&
                    alloc(dev, b.exchange * drafts::kCardWalkRowsPerChat, st.xout, err);
    if (!ok) return false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[INFO] BANZ_DRAFT_FULL_WALK: rank %u card walk ready: words %u to %u, %.1f MB of tables, %.0f ms, %s\n",
                 r.rank, st.words.first, st.words.first + st.words.count - 1u, double((st.wide ? b.wide_codes : b.codes) + b.codes + 2u * b.scales) / 1e6,
                 ms, st.wide ? kWideKernel : kPartKernel);
    return true;
}

inline ge::TpcLaunchParams launch(const KernelText& k, std::vector<ge::BlockTpcTensor> tensors,
                                  std::vector<uint32_t> srfs, uint32_t grid0, uint32_t grid1) {
    ge::TpcLaunchParams lp{};
    chain::put_kernel(lp, k);
    chain::put_grid(lp, {grid0, grid1}, {1u, grid1});
    lp.tensors            = std::move(tensors);
    lp.srfs               = std::move(srfs);
    return lp;
}

// The FP32 sum of one exchange buffer over the ranks, in place: Direct-RoCE when the drafter's FP32 sums take it, else
// the host rank order reduce through a host copy.
template <class R>
inline bool sum(R& r, RankState& st, uint64_t va, uint64_t bytes, std::string& err) {
    if (r.cfg == nullptr || r.cfg->world <= 1u) return true;
    if (r.fp32_by_wire() && r.roce != nullptr) {
        return r.roce->allreduce_device_fp32_deterministic_rank(r.rank, va, va, bytes / 4u, kMeshSumTimeoutMs, &err);
    }
    if (r.reduce == nullptr) return (err = "full walk: no reduce for the exchange", false);
    st.host.resize(bytes / 4u);
    return r.card.get(va, st.host.data(), bytes, err) &&
           r.reduce->all_reduce(r.rank, st.host.data(), bytes, banz::ReduceDtype::Fp32, &err) &&
           r.card.put(va, st.host.data(), bytes, err);
}

// One position: part kernel, slot kernel, the sum of buffer s.
template <class R>
inline bool position(R& r, RankState& st, const drafts::CardWalkShape& sh, uint64_t logits_va, uint32_t s,
                     std::string& err) {
    using chain::tpc_tensor_1d;
    using chain::tpc_tensor_2d;
    using chain::tpc_tensor_3d;
    const drafts::CardWalkBytes b    = drafts::card_walk_bytes(sh);
    const uint32_t           P    = st.words.count, slot_f = drafts::full_walk_slot_floats(drafts::kCardWalkRank);
    const uint64_t           prev = s == 0u ? st.prev.dev_va : st.xout.dev_va + uint64_t(s - 1u) * b.exchange;
    const uint64_t           out  = st.xout.dev_va + uint64_t(s) * b.exchange;
    const auto               ps   = drafts::card_walk_part_srfs(sh, s);
    const auto               ss_  = drafts::card_walk_slot_srfs(sh);
    const auto               succ =
        st.wide ? tpc_tensor_3d(st.succ.dev_va, ge::kTpcDtBf16, drafts::kWideWords, drafts::kCardWalkRank,
                                (P + drafts::kWideWords - 1u) / drafts::kWideWords)
                : tpc_tensor_2d(st.succ.dev_va, ge::kTpcDtInt32, 64u, P);
    const ge::TpcLaunchParams a   = launch(
        st.part,
        {tpc_tensor_2d(logits_va, ge::kTpcDtFp32, P, sh.rows), succ,
         tpc_tensor_1d(st.succ_scale.dev_va, ge::kTpcDtFp32, P), tpc_tensor_3d(prev, ge::kTpcDtFp32, slot_f, sh.world, sh.chats),
         tpc_tensor_3d(st.boxes.dev_va, ge::kTpcDtFp32, 2u, drafts::kCardWalkBoxes, sh.chats)},
        {ps.begin(), ps.end()}, drafts::kCardWalkBoxes, sh.chats);
    const ge::TpcLaunchParams c = launch(
        st.slot,
        {tpc_tensor_3d(st.boxes.dev_va, ge::kTpcDtFp32, 2u, drafts::kCardWalkBoxes, sh.chats),
         tpc_tensor_2d(st.pred.dev_va, ge::kTpcDtInt32, 64u, P), tpc_tensor_1d(st.pred_scale.dev_va, ge::kTpcDtFp32, P),
         tpc_tensor_3d(out, ge::kTpcDtFp32, slot_f, sh.world, sh.chats)},
        {ss_.begin(), ss_.end()}, sh.chats, 1u);
    auto& dev = r.card.dev();
    if (!dev.launch_tpc_sync(a, nullptr, &err)) return (err = "full walk part kernel: " + err, false);
    if (!dev.launch_tpc_sync(c, nullptr, &err)) return (err = "full walk slot kernel: " + err, false);
    return sum(r, st, out, b.exchange, err) || (err = "full walk exchange: " + err, false);
}

// The walk of `anchors.size()` chats after the draft graph: drafts into out.walk_drafts on rank 0, walk_done on every
// rank. False with the reason when the walk could not run (the draft then fails, as a failed draft launch does).
template <class R>
inline bool run(R& r, uint64_t logits_va, uint32_t rows, std::span<const int32_t> anchors, uint32_t steps,
                RankDraftTop& out, std::string& err) {
    RankState& st = state(r.rank);
    if (!st.tried) {
        st.tried = true;
        st.ready = open(r, st, st.why);
    }
    if (!st.ready) return (err = "BANZ_DRAFT_FULL_WALK: " + st.why, false);
    const auto&             q = *tables_slot();
    const drafts::CardWalkShape sh{q.vocab, std::max(1u, r.cfg->world), r.rank, uint32_t(anchors.size()), rows, steps,
                                drafts::walk_chats_room()};
    std::string              why;
    if (!drafts::card_walk_shape_ok(sh, &why)) return (err = "BANZ_DRAFT_FULL_WALK: " + why, false);
    std::vector<float> first;
    drafts::anchor_slots(q, anchors, sh.world, first);
    if (!r.card.put(st.prev.dev_va, first.data(), first.size() * 4u, err)) return false;
    for (uint32_t s = 0u; s < steps; ++s) {
        if (!position(r, st, sh, logits_va, s, err)) return false;
    }
    out.walk_done = true;
    out.walk_drafts.clear();
    ++st.walks;
    if (r.rank != 0u) return true;
    const uint64_t one = drafts::card_walk_bytes(sh).exchange;
    st.host.resize(size_t(one / 4u) * steps);
    if (!r.card.get(st.xout.dev_va, st.host.data(), one * steps, err)) return false;
    const uint32_t     slot_f = drafts::full_walk_slot_floats(drafts::kCardWalkRank);
    std::vector<float> heads(size_t(steps) * sh.chats * sh.world * 2u);
    for (size_t i = 0u; i < heads.size() / 2u; ++i) std::memcpy(&heads[i * 2u], &st.host[i * slot_f], 8u);
    out.walk_drafts = drafts::drafts_from_heads(heads, steps, sh.chats, sh.world);
    if (st.walks == 1u || (sh.chats > st.most_chats && sh.chats > drafts::kCardWalkMaxChats)) {
        st.most_chats = sh.chats;
        std::fprintf(stderr, "[INFO] BANZ_DRAFT_FULL_WALK: the card walk ran: %u chats, %u positions, %u cards\n",
                     sh.chats, steps, sh.world);
    }
    return true;
}

}  // namespace card_walk

// The hook after a draft graph (block_draft.hpp): runs the card walk when the caller asked
// for it on this launch, and clears the ask. walk_done false: nothing ran, the caller reads the logits as today.
template <class R>
inline bool full_walk_after_draft(R& r, uint64_t logits_va, uint32_t rows, std::span<const int32_t> anchors,
                                  RankDraftTop& out, std::string& err) {
    const uint32_t steps = out.walk_steps;
    out.walk_ask         = false;
    return card_walk::run(r, logits_va, rows, anchors, steps, out, err);
}

}  // namespace banz::core::session
