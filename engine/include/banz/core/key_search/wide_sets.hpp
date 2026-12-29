// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wide key search, tile sets in turn and batches: the executor's score records (banz/core/key_search/idx_exec.hpp, built with its own
// per record op functions, unchanged) laid out in the caller's SRAM room (ExecRoom: region, sets in flight 1 or 2,
// tiles a batch; the step path passes the attention region start, two sets of 3.5 MiB, 8 tiles or 1 in the sets form;
// the one chat hook its room above its highest region), the sets taking turns, each key tile and each matrix job's
// dots in its own region of the batch's set. Waits use explicit SOB slots, so the vector cores gather batch b + 1 and
// reduce batch b - 1 while the matrix engine works on batch b:
//   TPC slot s: gathers of set s; TPC slot 2 + s: reduces of set s; MME slot s: matrix jobs of set s.
//   gather (set s):     after the matrix jobs and reduces of set s so far (the batch two back read this set);
//   matrix job (set s): after the gathers and reduces of set s so far (its own tiles; the dots two back read);
//   reduce (set s):     after the matrix jobs of set s so far;
//   the last op:        after every op, so the chain's end is the scores' end.
// With one set, a batch's gathers follow the previous batch's reduces (nothing overlaps, nothing is overwritten early).
// Same ops as the plain form record for record, only the SRAM addresses differ, so the scores are the same bytes.
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "banz/hw_direct_scal.hpp"
#include "banz/core/key_search/idx_exec.hpp"
#include "banz/core/key_search/idx_score_mme.hpp"
#include "banz/core/key_search/idx_score_mme_jobs.hpp"
#include "banz/core/key_search/wide_exec.hpp"
#include "banz/core/key_search/wide_launch.hpp"

namespace banz::core::idx_wide {

inline constexpr uint64_t kSetBytes      = 3584ull << 10u;  // one SRAM set: 3.5 MiB
inline constexpr uint32_t kMaxBatchTiles = 8u;
inline constexpr uint64_t kSramAlign     = 256u;

enum class Form : uint8_t { kPlain, kSets, kBatches };

// The caller's SRAM room: `bytes` from `base`, cut into `sets` equal sets (1 or 2) that take turns, at most
// `batch_tiles` key tiles a batch.
struct ExecRoom {
    uint64_t base        = 0ULL;
    uint64_t bytes       = 0ULL;
    uint32_t sets        = 2u;
    uint32_t batch_tiles = 8u;
    uint64_t set_bytes() const noexcept { return sets == 0u ? 0ULL : bytes / sets / kSramAlign * kSramAlign; }
};

// The step path's room of a form: two sets of 3.5 MiB from `base`, 1 tile a batch for sets, 8 for batches.
inline ExecRoom room_of(Form f, uint64_t base) noexcept {
    return {base, 2u * kSetBytes, 2u, f == Form::kSets ? 1u : kMaxBatchTiles};
}

inline std::string room_refusal(const ExecRoom& room) {
    if (room.sets != 1u && room.sets != 2u) return "room sets not 1 or 2";
    if (room.batch_tiles == 0u) return "room tiles a batch 0";
    return {};
}
enum class OpKind : uint8_t { kGather, kMat, kReduce };

struct OpRec {
    OpKind   kind  = OpKind::kGather;
    uint32_t index = 0u;  // into the records' gathers, mats or reduces
};

struct SetsChain {
    std::vector<::ge::ChainOpSpec>           ops;
    std::vector<OpRec>                       recs;         // the record of each op
    std::vector<uint64_t>                    tile;         // SRAM key tile a gather
    std::vector<uint64_t>                    dots;         // SRAM dots a matrix job
    std::vector<uint32_t>                    batch_tiles;  // tiles a batch, in order
    std::vector<::ge::MmeDescriptorTemplate> tmpls;        // the matrix ops point here: keep with the chain
};

inline uint64_t sram_align(uint64_t b) noexcept { return (b + kSramAlign - 1u) / kSramAlign * kSramAlign; }

inline uint64_t tile_bytes(const banz::IdxMmeGatherRec& g) noexcept { return sram_align(uint64_t(g.s_tile) * 256u); }

inline uint64_t dots_bytes(const banz::IdxMmeMatRec& m) noexcept {
    return sram_align(uint64_t(m.shape.m) * m.shape.n * 4u);
}

// The records grouped: matrix jobs a gather, reduces a matrix job, and the fills.
struct RecIndex {
    std::vector<std::vector<uint32_t>> mats_of, reduces_of;
    std::vector<uint32_t>              fills;
};

inline RecIndex rec_index(const banz::IdxMmeJobs& j) {
    RecIndex x;
    x.mats_of.resize(j.gathers.size());
    x.reduces_of.resize(j.mats.size());
    for (uint32_t m = 0u; m < j.mats.size(); ++m) x.mats_of[j.mats[m].gather].push_back(m);
    for (uint32_t r = 0u; r < j.reduces.size(); ++r) {
        if (j.reduces[r].mat == banz::kIdxMmeNoMat) {
            x.fills.push_back(r);
        } else {
            x.reduces_of[j.reduces[r].mat].push_back(r);
        }
    }
    return x;
}

struct Batch {
    uint32_t g0 = 0u, g1 = 0u, set = 0u;  // gathers [g0, g1) in SRAM set `set`
};

// Batches of consecutive gathers, each with its matrix jobs' dots inside one set; addresses into sc.tile and sc.dots.
inline bool plan_batches(const banz::IdxMmeJobs& j, const RecIndex& x, const ExecRoom& room,
                         SetsChain& sc, std::vector<Batch>& out, std::string& why) {
    sc.tile.assign(j.gathers.size(), 0ULL);
    sc.dots.assign(j.mats.size(), 0ULL);
    uint32_t g = 0u, set = 0u;
    while (g < j.gathers.size()) {
        const uint32_t g0  = g;
        uint64_t       cur = room.base + set * room.set_bytes();
        while (g < j.gathers.size() && g - g0 < room.batch_tiles) {
            uint64_t need = tile_bytes(j.gathers[g]);
            for (uint32_t m : x.mats_of[g]) need += dots_bytes(j.mats[m]);
            if (cur + need > room.base + (set + 1u) * room.set_bytes()) break;
            sc.tile[g] = cur;
            cur += tile_bytes(j.gathers[g]);
            for (uint32_t m : x.mats_of[g]) {
                sc.dots[m] = cur;
                cur += dots_bytes(j.mats[m]);
            }
            ++g;
        }
        if (g == g0) {
            why = "a key tile and its dots above one SRAM set";
            return false;
        }
        out.push_back({g0, g, set});
        sc.batch_tiles.push_back(g - g0);
        set = (set + 1u) % room.sets;
    }
    return true;
}

inline constexpr uint32_t tpc_bit(uint32_t slot) noexcept { return 1u << slot; }
inline constexpr uint32_t mme_bit(uint32_t slot) noexcept { return 1u << (16u + slot); }
inline constexpr uint32_t kAllSetBits =
    tpc_bit(0u) | tpc_bit(1u) | tpc_bit(2u) | tpc_bit(3u) | mme_bit(0u) | mme_bit(1u);

inline void push_op(SetsChain& sc, ::ge::ChainOpSpec op, OpKind kind, uint32_t index, uint32_t slot, uint32_t mask) {
    op.flags           = static_cast<uint8_t>(op.flags | ::ge::kChainOpExplicitSobSlots);
    op.wait_before     = ::ge::ChainBarrierMode::kNone;
    op.signal_after    = true;
    op.signal_sob_slot = static_cast<uint8_t>(slot);
    op.wait_sob_mask   = mask;
    sc.ops.push_back(std::move(op));
    sc.recs.push_back({kind, index});
}

// What every op of a launch shares: the launch, records, inputs, kernels, record index and the bound arrays' VA.
struct SetsCtx {
    const banz::IdxMmeLaunch&   l;
    const banz::IdxMmeJobs&     j;
    const banz::IdxExecScoreIn& in;
    const banz::IdxExecKernels& k;
    const RecIndex&             x;
    uint64_t                    bounds = 0ULL;
};

inline banz::IdxExecScratch scratch(const SetsCtx& c, uint64_t tile, uint64_t dots) noexcept {
    banz::IdxExecScratch s{};
    s.sram_tile = tile;
    s.sram_dots = dots;
    s.bounds    = c.bounds;
    return s;
}

inline void push_gathers(const SetsCtx& c, const Batch& b, SetsChain& sc) {
    for (uint32_t g = b.g0; g < b.g1; ++g) {
        push_op(sc, banz::idx_exec_gather_op(c.l, c.j.gathers[g], c.in, scratch(c, sc.tile[g], 0ULL), c.k),
                OpKind::kGather, g, b.set, mme_bit(b.set) | tpc_bit(2u + b.set));
    }
}

inline void push_mats_reduces(const SetsCtx& c, const Batch& b, SetsChain& sc) {
    for (uint32_t g = b.g0; g < b.g1; ++g) {
        for (uint32_t m : c.x.mats_of[g]) {
            push_op(sc, banz::idx_exec_mat_op(c.j, c.j.mats[m], c.in, scratch(c, sc.tile[g], sc.dots[m]), c.k),
                    OpKind::kMat, m, b.set, tpc_bit(b.set) | tpc_bit(2u + b.set));
        }
    }
    for (uint32_t g = b.g0; g < b.g1; ++g) {
        for (uint32_t m : c.x.mats_of[g]) {
            for (uint32_t r : c.x.reduces_of[m]) {
                const auto s = scratch(c, sc.tile[g], sc.dots[m]);
                push_op(sc, banz::idx_exec_reduce_op(c.l, c.j, c.j.reduces[r], c.in, s, c.k), OpKind::kReduce, r,
                        2u + b.set, mme_bit(b.set));
            }
        }
    }
}

// Ops in turn: gathers of batch 0; then a batch at a time, the next batch's gathers (two sets; with one set they come
// after this batch's reduces), this batch's matrix jobs and reduces; the fills last; the last op waits every slot.
inline void push_all(const SetsCtx& c, const std::vector<Batch>& batches, uint32_t sets, SetsChain& sc) {
    if (!batches.empty()) push_gathers(c, batches[0], sc);
    for (size_t b = 0u; b < batches.size(); ++b) {
        const bool next = b + 1u < batches.size();
        if (next && sets > 1u) push_gathers(c, batches[b + 1u], sc);
        push_mats_reduces(c, batches[b], sc);
        if (next && sets == 1u) push_gathers(c, batches[b + 1u], sc);
    }
    for (uint32_t r : c.x.fills) {
        const auto s = scratch(c, 0ULL, 0ULL);
        push_op(sc, banz::idx_exec_reduce_op(c.l, c.j, c.j.reduces[r], c.in, s, c.k), OpKind::kReduce, r, 2u, 0u);
    }
    if (!sc.ops.empty()) sc.ops.back().wait_sob_mask |= kAllSetBits;
}

// The sets or batches chain of a launch in the caller's room; false with the reason and no ops (the caller keeps the
// TPC score).
inline bool sets_chain(const banz::IdxMmeLaunch& l, const banz::IdxMmeJobs& j, const ::ge::TpcLaunchParams& bound,
                       const ExecRes& res, const ExecRoom& room, uint64_t bounds_va, TmplCache& cache,
                       SetsChain& sc, std::string& why) {
    sc  = SetsChain{};
    why = room_refusal(room);
    if (why.empty()) why = inputs_refusal(bound, room.base, room.base + room.bytes);
    if (!why.empty() || !cache.get(j.shapes, sc.tmpls, why)) return false;
    banz::IdxExecKernels k = res.kernels;
    k.tmpls                = &sc.tmpls;
    const banz::IdxExecScoreIn in = score_in(bound);
    const RecIndex             x  = rec_index(j);
    const SetsCtx              c{l, j, in, k, x, bounds_va};
    why = banz::idx_exec_score_refusal(j, in, scratch(c, room.base, room.base + kSramAlign), k);
    std::vector<Batch> batches;
    if (!why.empty() || !plan_batches(j, c.x, room, sc, batches, why)) return false;
    push_all(c, batches, room.sets, sc);
    return true;
}

// BANZ_DECODE_IDX_MME_WIDE_FORM: "plain" (default; each op waits on all before), "sets" or "batches", exactly.
inline Form parse_form(const char* v) noexcept {
    const std::string_view s = v == nullptr ? std::string_view{} : std::string_view(v);
    return s == "sets" ? Form::kSets : s == "batches" ? Form::kBatches : Form::kPlain;
}

inline Form form() noexcept {
    static const Form f = parse_form(std::getenv("BANZ_DECODE_IDX_MME_WIDE_FORM"));
    return f;
}

inline uint64_t form_sram_bytes(Form f) noexcept { return f == Form::kPlain ? exec_sram_bytes() : 2u * kSetBytes; }

// Score ops of a launch in form `f` from res.sram_tile; `tmpls` holds the templates the matrix ops point at (keep it
// with the chain). False with the reason and no ops when refused.
inline bool form_ops(Form f, const banz::IdxMmeLaunch& l, const banz::IdxMmeJobs& j, const ::ge::TpcLaunchParams& bound,
                     const ExecRes& res, uint64_t bounds_va, TmplCache& cache,
                     std::vector<::ge::MmeDescriptorTemplate>& tmpls, std::vector<::ge::ChainOpSpec>& ops,
                     std::string& why) {
    if (f == Form::kPlain) return score_ops(l, j, bound, res, bounds_va, cache, tmpls, ops, why);
    SetsChain sc;
    ops.clear();
    if (!sets_chain(l, j, bound, res, room_of(f, res.sram_tile), bounds_va, cache, sc, why)) return false;
    tmpls = std::move(sc.tmpls);  // a moved vector keeps its buffer, so the matrix ops' pointers stay valid
    ops   = std::move(sc.ops);
    return true;
}

}  // namespace banz::core::idx_wide
