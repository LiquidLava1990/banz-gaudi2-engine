// SPDX-License-Identifier: Apache-2.0
#pragma once
// Thin Direct Decode hook of the decode indexer score on the matrix engine: in kv_source_layer_fn phase 1 the bound
// idx_score launch of a dense index layer is replaced by the executor's score ops (banz/core/key_search/idx_exec.hpp) on stable
// records (banz/core/key_search/idx_score_mme_stable.hpp). Switch BANZ_DECODE_IDX_MME, exactly "1"; off by default. Off: nothing is
// read, allocated, logged or launched and every hook key keeps idx_sig 0, so the submits are today's byte for byte.
// On, per launch; a refusal keeps today's TPC idx_score (reason counted, the first of each logged on rank 0):
//   - inputs: the step's host positions and row slots (rows of one slot share one block table, so the records need no
//     table values), the bound idx_score tensors (q [128, H, R], w [H, R], block tables [MB, R], keys [128, B, 1, N],
//     scores [S, R]) and its SRFs (ratio, use_cand, w_scale);
//   - per step: the records' real -inf bounds into this layer's HBM bound slab (one small put) and the records'
//     signature into the hook key, so a staged chain is reused while every row keeps its tile end;
//   - SRAM: the key tile and the dots above every region the bucket keeps in SRAM (dd_idx_sram_place over
//     dd_idx_live_regions, proven by the layout test on the live dims), sized for the bucket's rows x heads;
//   - rows: a step above BANZ_DECODE_IDX_MME_MAX_ROWS (unset: no limit) keeps the TPC on every layer, counted in one
//     [IDX_MME_DD] line on rank 0.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "banz/core/attention/kv_page_fp4.hpp"
#include "banz/core/key_search/idx_exec.hpp"
#include "banz/core/key_search/idx_small_matrix.hpp"
#include "banz/core/key_search/idx_score_mme_check.hpp"
#include "banz/core/key_search/idx_score_mme_stable.hpp"
#include "banz/core/direct/bank.hpp"
#include "banz/core/direct/sram.hpp"
#include "banz/core/direct/dims.hpp"

namespace banz::core::direct {

inline constexpr uint32_t kDdIdxMaxLayers    = 64u;
inline constexpr uint64_t kDdIdxBoundsLayerB = 16ull << 10u;  // bound arrays of one layer (4,096 I32)
inline constexpr uint64_t kDdIdxTileBytes    = uint64_t(kIdxExecTileSlots) * kIdxMmeDim * 2u;

// SRAM bytes of the key tile plus the dots of matrix jobs of up to m_max q rows.
inline uint64_t dd_idx_sram_need(uint32_t m_max) noexcept {
    return kDdIdxTileBytes + uint64_t(m_max) * kIdxExecTileSlots * 4u;
}

struct DdIdxSram {
    uint64_t    tile = 0u, dots = 0u, end = 0u;
    uint32_t    m_max = 0u;
    std::string why;  // empty when placed
};

// The key tile and dots in [the end of the highest live region, window end): every region of the list lies below.
inline DdIdxSram dd_idx_sram_place(uint64_t win_base, uint64_t win_bytes, const std::vector<SramRegion>& live,
                                   uint32_t m_max) {
    DdIdxSram s;
    s.m_max      = m_max;
    uint64_t top = win_base;
    for (const SramRegion& g : live) top = std::max(top, g.addr + g.bytes);
    const uint64_t start = dd_align_up(top, kDirectDecodeSramAlignBytes), end = win_base + win_bytes;
    const uint64_t need  = dd_idx_sram_need(m_max);
    if (m_max == 0u || m_max > kIdxMmeMaxM || start + need > end) {
        s.why = "SRAM: " + std::to_string(end > start ? end - start : 0u) + " B free above the bucket, " +
                std::to_string(need) + " B needed for " + std::to_string(m_max) + " q rows";
        return s;
    }
    s.tile = start;
    s.dots = start + kDdIdxTileBytes;
    s.end  = start + need;
    return s;
}

// Every SRAM region a Direct Decode bucket keeps: the bottom guard, the attention and RMW layouts, the ping-pong
// banks, the matrix attention tiles when active and the step driver's tile buffers (start, bytes each).
template <class Bucket>
inline std::vector<SramRegion> dd_idx_live_regions(const Bucket& bs, uint64_t win_base,
                                                   const std::vector<std::pair<uint64_t, uint64_t>>& tiles) {
    std::vector<SramRegion> v{{"bottom_guard", win_base, kDirectDecodeSramReservedBottom}};
    v.insert(v.end(), bs.attn_sram.regions.begin(), bs.attn_sram.regions.end());
    v.insert(v.end(), bs.rmw_sram.regions.begin(), bs.rmw_sram.regions.end());
    const auto& pp = bs.ep4_pp_binding.sram;
    if (pp.total_bytes != 0u) v.push_back({"ep4_pp_banks", pp.bank[0], pp.total_bytes});
    if (bs.mme_attn_active) {
        const auto& ma = bs.mme_attn_plan.sram.regions;
        v.insert(v.end(), ma.begin(), ma.end());
    }
    for (const auto& [va, bytes] : tiles) v.push_back({"driver_tile", va, bytes});
    return v;
}

// A layer's bound idx_score as the hook reads it (kept per bucket rows, layer and slots) and its step's records.
struct DdIdxLayer {
    IdxExecScoreIn                           in;
    uint32_t                                 heads = 0u, ratio = 1u, use_cand = 0u;
    IdxMmeStable                             st;
    std::vector<::ge::MmeDescriptorTemplate> tmpls;  // of st.jobs.shapes, kept while its ops may be in flight
    uint64_t                                 tmpl_sig = 0u;
    ::ge::TpcLaunchParams                    tpc{};  // the bound idx_score, for the check mode's TPC run
};

// Check mode tallies (BANZ_DECODE_IDX_MME_CHECK=1): matrix scores against today's TPC scores read back on the card.
struct DdIdxVerify {
    uint64_t launches = 0u, rows = 0u, slots = 0u, differ = 0u, scratch_va = 0u, scratch_bytes = 0u;
};

// The phase 3 pick's kernel and scratch (state, slot words and word flags), grown to the largest launch seen; a
// smaller earlier scratch stays allocated (a staged chain may still name it).
struct DdIdxPick {
    bool           tried = false;
    std::string    off_why;
    IdxExecKernel  k;
    IdxExecScratch s;
    uint64_t       taken = 0u;
};

struct DdIdxHook {
    bool                                            tried = false, ready = false;
    std::string                                     off_why;
    uint64_t                                        bounds_va = 0u;
    IdxExecKernels                                  k;
    std::map<uint32_t, DdIdxSram>                   sram;  // by bucket rows
    std::vector<int32_t>                            pos, slots;
    std::map<std::array<uint32_t, 3>, DdIdxLayer>   layers;
    std::map<std::string, uint64_t>                 refused;
    uint64_t                                        taken = 0u;
    uint64_t                                        over_rows = 0u;  // steps above BANZ_DECODE_IDX_MME_MAX_ROWS
    DdIdxVerify                                     verify;
    DdIdxPick                                       pick;
};

// What the hook calls on the rank's card: HBM alloc and put, the gather and reduce kernels, the SRAM window and the
// bucket's live regions.
struct DdIdxCard {
    std::function<uint64_t(uint64_t)>                    alloc;
    std::function<bool(uint64_t, const void*, uint64_t)> put;
    std::function<bool(IdxExecKernels&, std::string&)>   kernels;
    uint64_t                                             win_base = 0u, win_bytes = 0u;
    std::vector<SramRegion>                              live;
    uint32_t                                             rank = 0u;
    std::function<bool(uint64_t, void*, uint64_t)>       read;     // D2H after the step's chain is done
    std::function<bool(const ::ge::TpcLaunchParams&)>    run_tpc;  // one TPC launch, synchronous
    std::function<bool(IdxExecKernel&, std::string&)>    pick_kernel;  // banz_idx_pick_bf16 loaded on the card
};

inline bool dd_idx_on() noexcept { return idx_score_mme_on(); }

// Counts a refusal (the TPC stays); the first of each reason is logged on rank 0. Returns 0, the TPC signature.
inline uint64_t dd_idx_refuse(DdIdxHook& h, uint32_t rank, uint32_t layer, const std::string& why) {
    if (h.refused[why]++ == 0u && rank == 0u)
        std::fprintf(stderr, "[IDX_MME_DD] L%u keeps idx_score: %s\n", layer, why.c_str());
    return 0u;
}

// The row limit of a step, BANZ_DECODE_IDX_MME_MAX_ROWS read once (0: no limit).
inline uint32_t dd_idx_max_rows() noexcept {
    static const uint32_t n = idx_score_mme_max_rows(std::getenv(kIdxScoreMmeMaxRowsEnv));
    return n;
}

// Counts a step above the row limit; rank 0 prints the first and the count again at 64, 128, 256 ... steps.
inline void dd_idx_note_over(DdIdxHook& h, uint32_t rows, uint32_t max_rows, uint32_t rank) {
    const uint64_t n = ++h.over_rows;
    if (rank != 0u || (n != 1u && (n < 64u || (n & (n - 1u)) != 0u))) return;
    std::fprintf(stderr, "[IDX_MME_DD] step of %u rows above %s=%u keeps idx_score (%llu steps so far)\n", rows,
                 kIdxScoreMmeMaxRowsEnv, max_rows, static_cast<unsigned long long>(n));
}

// Keeps the step's host positions and row slots of `rows` launch rows (nothing when off). Without both the step's
// launches keep the TPC (rows of unknown slots could not be grouped); so does a step of more real rows (position at
// least 0; padding rows not counted) than `max_rows` (counted).
inline void dd_idx_note_step(DdIdxHook& h, const int32_t* pos, const int32_t* slots, uint32_t rows,
                             uint32_t max_rows = dd_idx_max_rows(), uint32_t rank = 0u) {
    if (!dd_idx_on()) return;
    h.pos.clear();
    h.slots.clear();
    if (pos == nullptr || slots == nullptr) return;
    const auto real = static_cast<uint32_t>(std::count_if(pos, pos + rows, [](int32_t p) { return p >= 0; }));
    if (!idx_score_mme_rows_allowed(real, max_rows)) return dd_idx_note_over(h, real, max_rows, rank);
    h.pos.assign(pos, pos + rows);
    h.slots.assign(slots, slots + rows);
}

// One-time card setup (kernels, the HBM bound slab of every layer), then the SRAM place of a bucket.
inline const DdIdxSram* dd_idx_setup(DdIdxHook& h, const DdIdxCard& c, uint32_t rows, uint32_t m_max) {
    if (!h.tried) {
        h.tried = true;
        if (!c.kernels(h.k, h.off_why)) h.off_why = "kernels: " + h.off_why;
        if (h.off_why.empty() && (h.bounds_va = c.alloc(kDdIdxMaxLayers * kDdIdxBoundsLayerB)) == 0u)
            h.off_why = "bound slab alloc failed";
        h.ready = h.off_why.empty();
        if (!h.ready && c.rank == 0u) std::fprintf(stderr, "[IDX_MME_DD] off: %s\n", h.off_why.c_str());
    }
    if (!h.ready) return nullptr;
    auto [it, fresh] = h.sram.try_emplace(rows);
    if (fresh) {
        it->second = dd_idx_sram_place(c.win_base, c.win_bytes, c.live, m_max);
        if (c.rank == 0u)
            std::fprintf(stderr, "[IDX_MME_DD] rows=%u sram %s tile=0x%llx dots=0x%llx end=0x%llx window_end=0x%llx\n",
                         rows, it->second.why.empty() ? "placed" : it->second.why.c_str(),
                         (unsigned long long)it->second.tile, (unsigned long long)it->second.dots,
                         (unsigned long long)it->second.end, (unsigned long long)(c.win_base + c.win_bytes));
    }
    return it->second.why.empty() ? &it->second : nullptr;
}

// Compressed rows a block of the bound key pool: BF16 rows, or 4 bit pages, for which the card loads the gather that
// unpacks them; 0 for any other pool.
inline uint32_t dd_idx_key_rows(const ::ge::BlockTpcTensor& keys) noexcept {
    namespace at = ::banz::core::attention;
    if (idx_exec_dtype(keys) == ::ge::kTpcDtBf16) return keys.dim_1_size;
    const bool pages = idx_exec_dtype(keys) == ::ge::kTpcDtUint8 && keys.dim_0_size == at::kKvqLine;
    return pages ? at::kvq_key_rows(keys.dim_1_size) : 0u;
}

// The dense launch the records see: one block table row a slot (distinct values a slot, shared by its rows).
inline IdxMmeLaunch dd_idx_launch(const DdIdxHook& h, const DdIdxLayer& li) {
    IdxMmeLaunch l;
    l.world       = 1u;
    l.index_heads = li.heads;
    l.ratio       = li.ratio;
    l.block_rows  = dd_idx_key_rows(li.in.keys);
    l.slots       = li.in.scores.dim_0_size;
    l.use_cand    = li.use_cand != 0u;
    l.table_width = li.in.block_tables.dim_0_size;
    l.positions   = h.pos;
    l.block_tables.reserve(h.pos.size() * size_t(l.table_width));
    for (size_t r = 0u; r < h.pos.size(); ++r) {
        const int64_t base = (int64_t(h.slots[r]) + 2) * l.table_width;
        for (uint32_t i = 0u; i < l.table_width; ++i) l.block_tables.push_back(int32_t(base + i));
    }
    return l;
}

// Why the bound idx_score cannot be read as the hook needs it; empty when it can.
inline std::string dd_idx_bind_refusal(const ::ge::TpcLaunchParams& tp, const DdIdxCard& c, uint32_t rows) {
    if (tp.tensors.size() < 7u || tp.srfs.size() < 3u) return "idx_score binds fewer than 7 tensors or 3 SRFs";
    const ::ge::BlockTpcTensor& q    = tp.tensors[0];
    const uint64_t              q_va = (uint64_t(q.base_addr_high) << 32u) | q.base_addr_low;
    if (q_va >= c.win_base && q_va < c.win_base + c.win_bytes) return "q in SRAM (the template reads q from HBM)";
    if (!::banz::core::key_search::small_matrix::dense_q(q, kIdxMmeDim, rows))
        return "q not a dense [128, H, R] tensor";
    if (dd_idx_key_rows(tp.tensors[4]) == 0u) return "keys neither BF16 rows nor 4 bit pages";
    if (rows == 0u || uint64_t(rows) * 4u > kDdIdxBoundsLayerB) return "rows outside the bound slab";
    return {};
}

// Takes the layer's inputs from the bound idx_score (tensors q, w, positions, tables, keys, cand, scores; SRFs
// ratio, use_cand, w_scale), keeping its records and templates.
inline void dd_idx_take_inputs(DdIdxLayer& li, const ::ge::TpcLaunchParams& tp) {
    const ::ge::BlockTpcTensor& q = tp.tensors[0];
    li.in.q_va                    = (uint64_t(q.base_addr_high) << 32u) | q.base_addr_low;
    li.in.w                       = tp.tensors[1];
    li.in.block_tables            = tp.tensors[3];
    li.in.keys                    = tp.tensors[4];
    li.in.cand                    = tp.tensors[5];
    li.in.scores                  = tp.tensors[6];
    li.in.w_scale_bits            = tp.srfs[2];
    li.heads                      = q.dim_1_size;
    li.ratio                      = tp.srfs[0];
    li.use_cand                   = tp.srfs[1];
}

// The matrix path's smallest slot count (BANZ_DECODE_IDX_MME_MIN_SLOTS), read once per process: every layer of every
// step asks.
inline uint32_t dd_idx_min_slots() noexcept {
    static const uint32_t min_slots = idx_score_mme_min_slots(std::getenv(kIdxScoreMmeMinSlotsEnv));
    return min_slots;
}

// This step's records of the layer and its bound upload; the signature, 0 when the TPC stays.
inline uint64_t dd_idx_step_records(DdIdxHook& h, const DdIdxCard& c, uint32_t layer, DdIdxLayer& li) {
    const uint32_t min_slots = dd_idx_min_slots();
    li.st                    = idx_mme_stable_jobs(dd_idx_launch(h, li), true, min_slots);
    if (!li.st.jobs.ready) return dd_idx_refuse(h, c.rank, layer, li.st.jobs.why);
    const uint64_t bytes = li.st.jobs.bounds.size() * 4u;
    if (layer >= kDdIdxMaxLayers || bytes > kDdIdxBoundsLayerB)
        return dd_idx_refuse(h, c.rank, layer, "bound arrays past the layer's slab");
    if (bytes != 0u && !c.put(h.bounds_va + layer * kDdIdxBoundsLayerB, li.st.jobs.bounds.data(), bytes))
        return dd_idx_refuse(h, c.rank, layer, "bound upload failed");
    return li.st.sig;
}

// Before the hook key: the records of a layer bound in an earlier step (same rows and slots); 0 keeps the TPC key.
inline uint64_t dd_idx_prepare(DdIdxHook& h, const DdIdxCard& c, uint32_t rows, uint32_t layer, uint32_t slots) {
    if (!dd_idx_on() || !h.ready || h.pos.size() != rows) return 0u;
    const auto it = h.layers.find({rows, layer, slots});
    return it == h.layers.end() ? 0u : dd_idx_step_records(h, c, layer, it->second);
}

// Compiles the matrix templates of the layer's records when they changed.
inline bool dd_idx_templates(DdIdxLayer& li, std::string& why) {
    if (li.tmpl_sig == li.st.sig) return true;
    li.tmpl_sig = 0u;
    li.tmpls.assign(li.st.jobs.shapes.size(), {});
    for (size_t i = 0u; i < li.tmpls.size(); ++i) {
        if (!idx_mme_compile(li.st.jobs.shapes[i], li.tmpls[i], &why)) return false;
    }
    li.tmpl_sig = li.st.sig;
    return true;
}

// The executor's ops of the layer's records with this bucket's SRAM; empty with *why on refusal.
inline std::vector<::ge::ChainOpSpec> dd_idx_ops(const DdIdxHook& h, const DdIdxSram& sr, uint32_t layer,
                                                 DdIdxLayer& li, std::string& why) {
    for (const IdxMmeShape& s : li.st.jobs.shapes) {
        if (s.m > sr.m_max) {
            why = "matrix job of " + std::to_string(s.m) + " q rows past the SRAM dots";
            return {};
        }
    }
    if (!dd_idx_templates(li, why)) return {};
    IdxExecScratch s;
    s.sram_tile      = sr.tile;
    s.sram_dots      = sr.dots;
    s.bounds         = h.bounds_va + layer * kDdIdxBoundsLayerB;
    IdxExecKernels k = h.k;
    k.tmpls          = &li.tmpls;
    return idx_exec_score_ops(dd_idx_launch(h, li), li.st.jobs, li.in, s, k, &why);
}

// At the bound idx_score of the miss path: the score ops in place of it (true, sig set) or false to keep it.
// sig_now is what dd_idx_prepare gave this step (0: the records are built here).
inline bool dd_idx_score_ops(DdIdxHook& h, const DdIdxCard& c, uint32_t rows, uint32_t layer,
                             const ::ge::TpcLaunchParams& tp, uint64_t sig_now, std::vector<::ge::ChainOpSpec>& out,
                             uint64_t& sig) {
    if (!dd_idx_on() || h.pos.size() != rows) return false;
    if (const std::string no = dd_idx_bind_refusal(tp, c, rows); !no.empty()) return dd_idx_refuse(h, c.rank, layer, no);
    const DdIdxSram* sr = dd_idx_setup(h, c, rows, rows * tp.tensors[0].dim_1_size);
    if (sr == nullptr) return false;
    DdIdxLayer& li = h.layers[{rows, layer, tp.tensors[6].dim_0_size}];
    dd_idx_take_inputs(li, tp);
    li.tpc = tp;
    if (sig_now == 0u && (sig_now = dd_idx_step_records(h, c, layer, li)) == 0u) return false;
    std::string why;
    out = dd_idx_ops(h, *sr, layer, li, why);
    if (out.empty()) return dd_idx_refuse(h, c.rank, layer, why);
    if (h.taken++ == 0u && c.rank == 0u)
        std::fprintf(stderr, "[IDX_MME] Direct Decode L%u takes idx_score: %zu ops, %zu gathers, rows=%u\n", layer, out.size(),
                     li.st.jobs.gathers.size(), rows);
    sig = sig_now;
    return true;
}

// The phase 3 pick: BANZ_DECODE_IDX_PICK exactly "1" (off by default); rows up to BANZ_DECODE_IDX_PICK_MAX_ROWS (1 to
// 48, default 12).
inline bool dd_pick_on() noexcept {
    static const bool on = idx_score_mme_on(std::getenv("BANZ_DECODE_IDX_PICK"));
    return on;
}

inline uint32_t dd_pick_max_rows(const char* v) noexcept {
    const unsigned long n = v == nullptr ? 0ul : std::strtoul(v, nullptr, 10);
    return n >= 1ul && n <= 48ul ? static_cast<uint32_t>(n) : 12u;
}

inline uint32_t dd_pick_max_rows() noexcept {
    static const uint32_t n = dd_pick_max_rows(std::getenv("BANZ_DECODE_IDX_PICK_MAX_ROWS"));
    return n;
}

// The pick's inputs from a bound select (scores, positions, bits, summ, meta; SRFs mode, ratio, use_cand, topk, mc)
// and its emit (positions, meta, bits, summ, cand, list; SRFs mode, ratio, use_cand, entry0, voff); empty why when
// they belong together.
inline IdxExecPickIn dd_pick_in(const ::ge::TpcLaunchParams& sel, const ::ge::TpcLaunchParams& emit, std::string& why) {
    IdxExecPickIn in;
    if (sel.tensors.size() < 5u || sel.srfs.size() < 5u || emit.tensors.size() < 6u || emit.srfs.size() < 5u) {
        why = "select or emit binds too few tensors or SRFs";
        return in;
    }
    if (sel.srfs[0] != emit.srfs[0] || sel.srfs[1] != emit.srfs[1] || sel.srfs[2] != emit.srfs[2]) {
        why = "select and emit SRFs do not match";
        return in;
    }
    in.scores = sel.tensors[0], in.positions = sel.tensors[1], in.cand = emit.tensors[4], in.list = emit.tensors[5];
    in.mode = sel.srfs[0], in.ratio = sel.srfs[1], in.use_cand = sel.srfs[2], in.topk = sel.srfs[3], in.mc = sel.srfs[4];
    in.entry0 = emit.srfs[3], in.voff = emit.srfs[4];
    return in;
}

// Grows the pick scratch to this launch; false when an alloc fails.
inline bool dd_pick_scratch(DdIdxPick& p, const DdIdxCard& c, uint32_t slots, uint32_t rows) {
    const IdxExecSizes z = idx_exec_sizes(slots, rows, idx_pick_parts(rows), 0u);
    if (p.s.pick_state_bytes < z.pick_state) {
        p.s.pick_state       = c.alloc(z.pick_state);
        p.s.pick_state_bytes = p.s.pick_state != 0u ? z.pick_state : 0u;
    }
    if (p.s.pick_words_bytes < z.pick_words) {
        p.s.pick_bits        = c.alloc(z.pick_words);
        p.s.pick_summ        = c.alloc(z.pick_words);
        p.s.pick_words_bytes = p.s.pick_bits != 0u && p.s.pick_summ != 0u ? z.pick_words : 0u;
    }
    return p.s.pick_state_bytes >= z.pick_state && p.s.pick_words_bytes >= z.pick_words;
}

// At a bound select and its emit in phase 3: the pick ops in place of both (true) or false to keep them.
inline bool dd_pick_ops(DdIdxHook& h, const DdIdxCard& c, uint32_t layer, const ::ge::TpcLaunchParams& sel,
                        const ::ge::TpcLaunchParams& emit, std::vector<::ge::ChainOpSpec>& out) {
    DdIdxPick& p = h.pick;
    if (!dd_pick_on()) return false;
    if (!p.tried) {
        p.tried = true;
        if (!c.pick_kernel || !c.pick_kernel(p.k, p.off_why)) p.off_why = "pick kernel: " + p.off_why;
        if (!p.off_why.empty() && c.rank == 0u) std::fprintf(stderr, "[IDX_PICK_DD] off: %s\n", p.off_why.c_str());
    }
    if (!p.off_why.empty()) return false;
    std::string         why;
    const IdxExecPickIn in = dd_pick_in(sel, emit, why);
    if (!why.empty()) return dd_idx_refuse(h, c.rank, layer, "pick: " + why);
    if (!dd_pick_scratch(p, c, in.scores.dim_0_size, in.scores.dim_1_size))
        return dd_idx_refuse(h, c.rank, layer, "pick: scratch alloc failed");
    IdxExecKernels k;
    k.pick = p.k;
    out    = idx_exec_pick_ops(in, p.s, k, dd_pick_max_rows(), &why);
    if (out.empty()) return dd_idx_refuse(h, c.rank, layer, why);
    if (p.taken++ == 0u && c.rank == 0u)
        std::fprintf(stderr, "[IDX_PICK] Direct Decode L%u takes idx_select + idx_emit: %zu launches, parts %u, rows %u\n",
                     layer, out.size(), idx_pick_parts(in.scores.dim_1_size), in.scores.dim_1_size);
    return true;
}

// Slots that differ between matrix and TPC scores [S, R] (row stride `stride`): every scored row up to its tile end.
inline uint64_t dd_idx_score_differ(const IdxMmeLaunch& l, const uint16_t* mme, const uint16_t* tpc, uint32_t stride,
                                    DdIdxVerify& v) {
    uint64_t differ = 0u;
    for (uint32_t r = 0u; r < idx_rows(l); ++r) {
        const uint32_t end = idx_row_end(l, r);
        v.rows += end > 0u ? 1u : 0u;
        v.slots += end;
        for (uint32_t s = 0u; s < end; ++s) differ += mme[size_t(r) * stride + s] != tpc[size_t(r) * stride + s] ? 1u : 0u;
    }
    return differ;
}

// Check mode, after phase 1 of a layer whose score ran on the matrix engine: reads its scores back, runs today's TPC
// idx_score once more into a scratch buffer, reads that back and compares every scored row up to its tile end.
inline void dd_idx_verify(DdIdxHook& h, const DdIdxCard& c, uint32_t rows, uint32_t layer, uint32_t slots) {
    const auto it = h.layers.find({rows, layer, slots});
    if (!idx_score_mme_check_on() || it == h.layers.end() || !it->second.st.jobs.ready || !c.read || !c.run_tpc) return;
    DdIdxLayer&          li     = it->second;
    ::ge::TpcLaunchParams t     = li.tpc;
    ::ge::BlockTpcTensor& sc    = t.tensors[6];
    const uint32_t       stride = sc.dim_1_stride != 0u ? sc.dim_1_stride : sc.dim_0_size;
    const uint64_t       bytes  = uint64_t(stride) * rows * 2u, va = (uint64_t(sc.base_addr_high) << 32u) | sc.base_addr_low;
    if (h.verify.scratch_bytes < bytes && (h.verify.scratch_va = c.alloc(bytes)) != 0u) h.verify.scratch_bytes = bytes;
    std::vector<uint16_t> mme(bytes / 2u), tpc(bytes / 2u);
    sc.base_addr_low  = static_cast<uint32_t>(h.verify.scratch_va);
    sc.base_addr_high = static_cast<uint32_t>(h.verify.scratch_va >> 32u);
    if (h.verify.scratch_bytes < bytes || !c.read(va, mme.data(), bytes) || !c.run_tpc(t) ||
        !c.read(h.verify.scratch_va, tpc.data(), bytes)) {
        dd_idx_refuse(h, c.rank, layer, "check mode: score read back failed");
        return;
    }
    const uint64_t differ = dd_idx_score_differ(dd_idx_launch(h, li), mme.data(), tpc.data(), stride, h.verify);
    h.verify.differ += differ;
    if (++h.verify.launches == 1u || differ != 0u || h.verify.launches % 256u == 0u)
        std::fprintf(stderr, "[IDX_MME_VERIFY] rank=%u layer=%u launches=%llu rows=%llu slots=%llu differ=%llu now=%llu\n",
                     c.rank, layer, (unsigned long long)h.verify.launches, (unsigned long long)h.verify.rows,
                     (unsigned long long)h.verify.slots, (unsigned long long)h.verify.differ,
                     (unsigned long long)differ);
}

}  // namespace banz::core::direct
