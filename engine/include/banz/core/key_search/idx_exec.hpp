// SPDX-License-Identifier: Apache-2.0
#pragma once
// The decode indexer executor: one launch of today's TPC score (idx_score) and pick (idx_select + idx_emit) turned into
// card ops, as a core module with no tie to a step path, no model name and no fixed row count (1 to 48 rows, mixed
// chats). Two halves, each usable alone:
//   score: banz/core/key_search/idx_score_mme_jobs.hpp's records (gathers, matrix jobs, reduces) into ops in record order.
//   pick:  banz_idx_pick_bf16 (kernels/src) in 10 phases over P parts a row (idx_pick_parts).
// Switches live in the hooks, not here: BANZ_DECODE_IDX_MME (score), BANZ_DECODE_IDX_PICK and
// BANZ_DECODE_IDX_PICK_MAX_ROWS (pick, default 12 rows), BANZ_DECODE_IDX_MME_CHECK (the score check mode).
//
// Inputs (read only, the caller's): the bound tensors of the launch it replaces, as device VAs and sizes
//   (IdxExecScoreIn: idx_score's q, w, positions, block tables, keys, candidates and w_scale; IdxExecPickIn:
//   idx_select's scores, positions and the select / emit SRFs, idx_emit's candidates and list), plus the planned
//   launch (banz/core/key_search/idx_score_mme.hpp IdxMmeLaunch) and its records (IdxMmeJobs, ready).
// Outputs: score writes the scores tensor the TPC kernel writes (BF16 [S, R], slot fastest), only up to each row's tile
//   end, padding rows untouched; pick writes the list idx_emit writes (I32 [L, R] from entry0, -1 tail), byte equal.
// Buffers (IdxExecScratch, all owned and allocated by the caller once at plan time, sized by idx_exec_sizes, reused
//   by every launch of the step in chain order, never shared between two chains in flight):
//   - SRAM key tile BF16 [1024, 128] (256 KiB) and SRAM dots FP32 [256, 1024] (1 MiB): 1.25 MiB of SRAM a card.
//   - HBM bound arrays I32 [count, R] (the records' bounds, uploaded by the caller before the chain runs).
//   - HBM pick state F32 [64, 36, P, R], pick words and flags I32 [64 ceil(S / 1024), R] each.
// Waits: the ops go into the caller's chain where the replaced launch stood. In: the score ops wait on what idx_score
//   waited on (q, keys and candidates written earlier in the chain); the pick ops on the scores' cross card sum, the
//   same signal idx_select waits on now. Out: the score's last reduce is the op the cross card sum waits on (the same
//   SOB as after idx_score); the pick's last phase is the op the list readers wait on, as after idx_emit. Inside: each
//   op waits on the one before (records and phases are ordered; no op reads what a later one writes).
// Refusal (an empty op list and the reason in *why): the caller keeps today's launch for that half, unchanged. Score
//   refuses when the records are not ready, a template does not compile, or a buffer is missing or too small; pick
//   refuses above BANZ_DECODE_IDX_PICK_MAX_ROWS rows, a too small buffer, or a launch idx_select would refuse.
//
// Ops are ::ge::ChainOpSpec (TPC launches and matrix jobs of the caller's chain): the score ops (records in order) and
// the pick ops (10 phase launches) are both built.
#include "banz/core/chain/launch_fields.hpp"
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "banz/hw_direct_scal.hpp"
#include "banz/core/key_search/idx_score_mme.hpp"
#include "banz/core/key_search/idx_score_mme_jobs.hpp"
#include "banz/scal_packets.hpp"

namespace banz {

inline constexpr uint32_t kIdxPickPhases     = 10u;
inline constexpr uint32_t kIdxPickStateWords = 36u;
inline constexpr uint32_t kIdxExecTileSlots  = 1024u;
inline constexpr uint32_t kIdxExecTpcs       = 24u;

// ABI of the key gather and the reduce the caller registers (the prompt path's two kernels).
inline constexpr uint32_t kIdxExecGatherModeBf16   = 0u;
inline constexpr uint32_t kIdxExecGatherUseCand    = 1u << 0;
inline constexpr uint32_t kIdxExecReduceDotsFp32   = 1u << 1;
inline constexpr uint32_t kIdxExecReduceWFp32      = 1u << 2;
inline constexpr uint32_t kIdxExecReducePosNvalid  = 1u << 3;
inline constexpr uint32_t kIdxExecReduceFillNegInf = 1u << 4;

// One TPC kernel the caller loaded: text VA, ELF hash, small VLM flag.
struct IdxExecKernel {
    uint64_t text      = 0ULL;
    uint64_t hash      = 0ULL;
    bool     small_vlm = false;
};

// The kernels and matrix templates the caller registered (the core names no model). tmpls[i] is the compiled
// template of IdxMmeJobs::shapes[i] (idx_mme_compile), kept alive by the caller while the ops are in flight.
struct IdxExecKernels {
    IdxExecKernel                                gather, reduce, pick;
    const std::vector<::ge::MmeDescriptorTemplate>* tmpls = nullptr;
};

// idx_score's bound tensors (read; scores written), its q VA and its w_scale SRF.
struct IdxExecScoreIn {
    uint64_t              q_va = 0ULL;
    ::ge::BlockTpcTensor  w{}, block_tables{}, keys{}, cand{}, scores{};
    uint32_t              w_scale_bits = 0u;
};

// idx_select's and idx_emit's bound tensors and SRFs.
struct IdxExecPickIn {
    ::ge::BlockTpcTensor scores{}, positions{}, cand{}, list{};
    uint32_t             mode = 0u, ratio = 1u, use_cand = 0u, topk = 0u, mc = 0u, entry0 = 0u, voff = 0u;
};

struct IdxExecScratch {
    uint64_t sram_tile  = 0ULL, sram_dots = 0ULL;                    // SRAM
    uint64_t bounds     = 0ULL;                                      // HBM I32 [count, R], filled by the caller
    uint64_t pick_state = 0ULL, pick_bits = 0ULL, pick_summ = 0ULL;  // HBM
    uint64_t pick_state_bytes = 0ULL, pick_words_bytes = 0ULL;       // sizes of pick_state and of bits, summ each
};

struct IdxExecSizes {
    uint64_t sram_tile = 0ULL, sram_dots = 0ULL, bounds = 0ULL, pick_state = 0ULL, pick_words = 0ULL;
};

// Parts a row for the pick: 4 up to 6 rows, 2 up to 12, else 1 (24 TPCs a card).
inline uint32_t idx_pick_parts(uint32_t rows) noexcept { return rows <= 6u ? 4u : rows <= 12u ? 2u : 1u; }

// Buffer sizes for the largest launch the caller plans (S slots, R rows, P pick parts, the records' bound count).
inline IdxExecSizes idx_exec_sizes(uint32_t S, uint32_t R, uint32_t parts, uint32_t bound_arrays) noexcept {
    IdxExecSizes z;
    z.sram_tile  = uint64_t(kIdxExecTileSlots) * 128u * 2u;
    z.sram_dots  = uint64_t(kIdxMmeMaxM) * kIdxExecTileSlots * 4u;
    z.bounds     = uint64_t(bound_arrays) * R * 4u;
    z.pick_state = uint64_t(64u) * kIdxPickStateWords * parts * R * 4u;
    z.pick_words = uint64_t(64u) * ((S + 1023u) / 1024u) * R * 4u;
    return z;
}

// A dense tensor of up to 2 dims at va with row stride dim0 (elements).
inline ::ge::BlockTpcTensor idx_exec_tensor(uint64_t va, ::ge::TpcTensorDataType dt, uint32_t dim0, uint32_t dim1,
                                            uint32_t stride1) noexcept {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32u);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) | ((dim1 > 1u ? 1u : 0u) << 16u);
    t.dim_0_size     = dim0;
    t.dim_0_stride   = 1u;
    t.dim_1_size     = dim1;
    t.dim_1_stride   = stride1;
    t.dim_2_size = t.dim_3_size = t.dim_4_size = 1u;
    return t;
}

// A TPC op over a 1D index space of `items`, spread over the 24 TPCs, after every op before it.
inline ::ge::ChainOpSpec idx_exec_tpc_op(const IdxExecKernel& k, uint32_t items,
                                         std::vector<::ge::BlockTpcTensor> tensors, std::vector<uint32_t> srfs) {
    ::ge::ChainOpSpec op{};
    op.engine_group          = ::ge::kScalGroupTpc;
    ::banz::core::chain::put_kernel(op.tpc, k.text, k.hash, k.small_vlm);
    op.tpc.grid_size[0] = items;
    op.tpc.box_size[0] = std::max(1u, (items + kIdxExecTpcs - 1u) / kIdxExecTpcs);
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    return op;
}

inline uint32_t idx_exec_dtype(const ::ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; }

// Why the score ops cannot be built for these records, inputs and scratch; empty when they can.
inline std::string idx_exec_score_refusal(const IdxMmeJobs& j, const IdxExecScoreIn& in, const IdxExecScratch& s,
                                          const IdxExecKernels& k) {
    if (!j.ready) return "records not ready: " + j.why;
    if (k.gather.text == 0ULL || k.reduce.text == 0ULL) return "gather or reduce kernel not loaded";
    if (k.tmpls == nullptr || k.tmpls->size() != j.shapes.size()) return "matrix templates missing";
    if (s.sram_tile == 0ULL || s.sram_dots == 0ULL || (s.bounds == 0ULL && !j.bounds.empty())) return "scratch missing";
    if (in.q_va == 0ULL || j.heads == 0u || j.rows == 0u) return "score inputs missing";
    return {};
}

// The reduce or fill op of record rd (its bound array as the row bounds).
inline ::ge::ChainOpSpec idx_exec_reduce_op(const IdxMmeLaunch& l, const IdxMmeJobs& j, const IdxMmeReduceRec& rd,
                                            const IdxExecScoreIn& in, const IdxExecScratch& s,
                                            const IdxExecKernels& k) {
    const bool     fill   = rd.mat == kIdxMmeNoMat;
    const auto     bound  = idx_exec_tensor(s.bounds + uint64_t(rd.bounds) * j.rows * 4u, ::ge::kTpcDtInt32, j.rows, 1u,
                                            j.rows);
    ::ge::BlockTpcTensor dots = bound, w = bound;
    uint32_t       flags  = kIdxExecReducePosNvalid | (fill ? kIdxExecReduceFillNegInf : kIdxExecReduceDotsFp32);
    if (!fill) {
        const IdxMmeMatRec& m = j.mats[rd.mat];
        const uint64_t      off = uint64_t(rd.r_start - m.r_start) * j.heads * m.shape.n + rd.dots_off;
        dots  = idx_exec_tensor(s.sram_dots + off * 4u, ::ge::kTpcDtFp32, m.shape.n - rd.dots_off, rd.r_tile * j.heads,
                                m.shape.n);
        w     = in.w;
        flags |= idx_exec_dtype(in.w) == ::ge::kTpcDtFp32 ? kIdxExecReduceWFp32 : 0u;
    }
    return idx_exec_tpc_op(k.reduce, rd.r_tile * (rd.s_tile / 128u),
                           {dots, w, bound, l.use_cand ? in.cand : bound, in.scores},
                           {j.heads, rd.r_start, rd.r_tile, j.rows, rd.s_start, rd.s_tile, l.ratio, l.use_cand ? 1u : 0u,
                            in.w_scale_bits, flags});
}

// The gather of record g into the SRAM key tile.
inline ::ge::ChainOpSpec idx_exec_gather_op(const IdxMmeLaunch& l, const IdxMmeGatherRec& g, const IdxExecScoreIn& in,
                                            const IdxExecScratch& s, const IdxExecKernels& k) {
    const auto tile = idx_exec_tensor(s.sram_tile, ::ge::kTpcDtBf16, 128u, g.s_tile, 128u);
    return idx_exec_tpc_op(k.gather, g.s_tile, {in.keys, in.block_tables, l.use_cand ? in.cand : in.block_tables, tile},
                           {kIdxExecGatherModeBf16, g.s_start, g.s_tile, g.c_limit, g.key_row,
                            l.use_cand ? kIdxExecGatherUseCand : 0u});
}

// The matrix job of record m: q rows of its span (HBM) times the key tile (SRAM) into the dots (SRAM).
inline ::ge::ChainOpSpec idx_exec_mat_op(const IdxMmeJobs& j, const IdxMmeMatRec& m, const IdxExecScoreIn& in,
                                         const IdxExecScratch& s, const IdxExecKernels& k) {
    const auto it  = std::find(j.shapes.begin(), j.shapes.end(), m.shape);
    ::ge::ChainOpSpec op{};
    op.engine_group = ::ge::kScalGroupMme;
    op.mme_tmpl     = &(*k.tmpls)[size_t(it - j.shapes.begin())];
    op.mme_addr_a   = in.q_va + uint64_t(m.r_start) * j.heads * 128u * 2u;
    op.mme_addr_b   = s.sram_tile;
    op.mme_addr_c   = s.sram_dots;
    return op;
}

// Score ops of a launch in record order: each gather, the matrix jobs on its tile, the reduces of each job, then the
// fills. Every op waits on all before it (one key tile and one dots buffer). Empty with *why on refusal.
inline std::vector<::ge::ChainOpSpec> idx_exec_score_ops(const IdxMmeLaunch& l, const IdxMmeJobs& j,
                                                         const IdxExecScoreIn& in, const IdxExecScratch& s,
                                                         const IdxExecKernels& k, std::string* why) {
    const std::string no = idx_exec_score_refusal(j, in, s, k);
    if (!no.empty()) {
        if (why != nullptr) *why = "idx_exec score: " + no;
        return {};
    }
    std::vector<::ge::ChainOpSpec> ops;
    for (uint32_t g = 0u; g < j.gathers.size(); ++g) {
        ops.push_back(idx_exec_gather_op(l, j.gathers[g], in, s, k));
        for (uint32_t m = 0u; m < j.mats.size(); ++m) {
            if (j.mats[m].gather != g) continue;
            ops.push_back(idx_exec_mat_op(j, j.mats[m], in, s, k));
            for (const IdxMmeReduceRec& rd : j.reduces) {
                if (rd.mat == m) ops.push_back(idx_exec_reduce_op(l, j, rd, in, s, k));
            }
        }
    }
    for (const IdxMmeReduceRec& rd : j.reduces) {
        if (rd.mat == kIdxMmeNoMat) ops.push_back(idx_exec_reduce_op(l, j, rd, in, s, k));
    }
    return ops;
}

// Why the pick ops cannot be built for this launch and scratch; empty when they can.
inline std::string idx_exec_pick_refusal(const IdxExecPickIn& in, const IdxExecScratch& s, const IdxExecKernels& k,
                                         uint32_t max_rows) {
    const uint32_t R = in.scores.dim_1_size, S = in.scores.dim_0_size;
    if (k.pick.text == 0ULL) return "pick kernel not loaded";
    if (R == 0u || R > max_rows) return "rows " + std::to_string(R) + " outside 1.." + std::to_string(max_rows);
    if (S == 0u || S % kIdxMmeSlotTile != 0u) return "slots " + std::to_string(S) + " not a multiple of 128";
    if (in.mode > 1u || in.use_cand > 1u || in.ratio == 0u || in.topk == 0u) return "select SRFs idx_select refuses";
    const IdxExecSizes z = idx_exec_sizes(S, R, idx_pick_parts(R), 0u);
    if (s.pick_state == 0ULL || s.pick_bits == 0ULL || s.pick_summ == 0ULL || s.pick_state_bytes < z.pick_state ||
        s.pick_words_bytes < z.pick_words)
        return "pick scratch missing or too small";
    return {};
}

// The pick state tensor F32 [64, 36, P, R] at va.
inline ::ge::BlockTpcTensor idx_exec_pick_state(uint64_t va, uint32_t parts, uint32_t rows) noexcept {
    ::ge::BlockTpcTensor t = idx_exec_tensor(va, ::ge::kTpcDtFp32, 64u, kIdxPickStateWords, 64u);
    t.dim_2_size           = parts;
    t.dim_2_stride         = 64u * kIdxPickStateWords;
    t.dim_3_size           = rows;
    t.dim_3_stride         = 64u * kIdxPickStateWords * parts;
    return t;
}

// Pick ops of a launch: kIdxPickPhases launches of the pick kernel over {P, R}, each after the one before (the launch
// boundary orders the state a phase writes before the next reads it). Empty with *why on refusal (the caller keeps
// idx_select + idx_emit).
inline std::vector<::ge::ChainOpSpec> idx_exec_pick_ops(const IdxExecPickIn& in, const IdxExecScratch& s,
                                                        const IdxExecKernels& k, uint32_t max_rows,
                                                        std::string* why) {
    const std::string no = idx_exec_pick_refusal(in, s, k, max_rows);
    if (!no.empty()) {
        if (why != nullptr) *why = "idx_exec pick: " + no;
        return {};
    }
    const uint32_t R = in.scores.dim_1_size, P = idx_pick_parts(R), W = 64u * ((in.scores.dim_0_size + 1023u) / 1024u);
    const auto     state = idx_exec_pick_state(s.pick_state, P, R);
    const auto     bits  = idx_exec_tensor(s.pick_bits, ::ge::kTpcDtInt32, W, R, W);
    const auto     summ  = idx_exec_tensor(s.pick_summ, ::ge::kTpcDtInt32, W, R, W);
    std::vector<::ge::ChainOpSpec> ops;
    for (uint32_t ph = 0u; ph < kIdxPickPhases; ++ph) {
        ::ge::ChainOpSpec op = idx_exec_tpc_op(k.pick, P, {in.scores, in.positions, in.cand, state, bits, summ, in.list},
                                               {in.mode, in.ratio, in.use_cand, in.topk, in.mc, in.entry0, in.voff, ph});
        op.tpc.grid_size[1] = R;
        op.tpc.box_size[0]  = 1u;
        op.tpc.box_size[1]  = std::max(1u, (P * R + kIdxExecTpcs - 1u) / kIdxExecTpcs);
        ops.push_back(std::move(op));
    }
    return ops;
}

}  // namespace banz
