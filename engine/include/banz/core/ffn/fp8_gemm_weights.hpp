// SPDX-License-Identifier: Apache-2.0
#pragma once
// The weights of a rank's dense GEMMs as native FP8 with one power of two scale a column, made once at start, any
// model: from stored block scaled FP8 pieces (convert_pieces) or from BF16 matrices already on the card (convert_bf16).
// A matrix that lies alone in its own buffer is turned in place; two GEMMs on one buffer share the turned one. The
// model gives the list of matrices under its own keys ("L<layer>.<op>"), the two kernels and the word its log lines
// start with. Header only, no switch.
#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/ffn/fp8_gemm_launch.hpp"
#include "banz/core/scalar.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::core::ffn {

using part_ops::fail_text;

inline std::string dense_op_key(int32_t layer_idx, std::string_view op_name) {
    std::string out = "L";
    out += std::to_string(layer_idx);
    out.push_back('.');
    out.append(op_name.data(), op_name.size());
    return out;
}

// Texts looked up as they lie, no string made for it. Not noexcept: libstdc++ then keeps each entry's hash beside it
// instead of working it out again for every neighbour a lookup passes.
struct TextHash {
    using is_transparent = void;
    size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
};

// One stored piece of B on the card: rows [row, row + rows) and columns [col, col + cols), FP8 with block scales.
struct StoredPiece {
    uint64_t weight_va = 0ULL;
    uint64_t scale_va  = 0ULL;
    int64_t  row = 0, col = 0, rows = 0, cols = 0;
};

// B [n, k] and the pieces that tile it.
struct StoredGemm {
    std::string              key;
    int64_t                  n = 0, k = 0;
    std::vector<StoredPiece> pieces;
};

// B [groups, n, k] in BF16.
struct Bf16Gemm {
    std::string key;
    uint64_t    va     = 0ULL;
    uint32_t    groups = 1u;
    uint32_t    n      = 0u;
    uint32_t    k      = 0u;
};

struct DenseWeightEntry {
    std::string key;
    uint64_t    weight_f8_va = 0ULL;  // FP8 [groups, n, k]
    uint64_t    c_scale_va   = 0ULL;  // FP32 [groups, n]
    uint32_t    n            = 0u;
    uint32_t    k            = 0u;
    uint32_t    groups       = 1u;
    bool        in_place     = false;
    bool        multi_k      = false;
};

// The launches of one conversion: chains of at most 128, or one by one when the card runs no chains.
struct BootChain {
    static constexpr size_t kMaxOps = 128u;

    ::ge::DirectScalCard&          dev;
    const char*                    poisoned_text;
    std::string*                   err;
    std::vector<::ge::ChainOpSpec> ops{};
    bool                           has_dependent = false;  // ops that wait on one another are in it
    size_t                         launches      = 0u;

    bool flush() {
        if (ops.empty()) return true;
        if (dev.has_qman_chain_sync()) {
            ::ge::ChainBuildOptions opts{};
            opts.in_chain_sob_reset           = true;
            opts.enable_qman_delta_compaction = false;
            opts.enable_qman_compaction       = true;
            std::string cerr;
            if (dev.launch_temp_chain_sync(ops, opts, &cerr, 15000.0)) return emptied();
            if (dev.poisoned()) {
                if (err != nullptr) *err = poisoned_text + cerr;
                return false;
            }
        }
        for (const auto& op : ops) {
            if (!dev.launch_tpc_sync(op.tpc, nullptr, err)) return false;
        }
        return emptied();
    }

    // `beside`: starts with the op before it, else it waits for the TPC jobs before.
    bool add(::ge::TpcLaunchParams lp, bool beside) {
        ::ge::ChainOpSpec op{};
        op.engine_group = ::ge::kScalGroupTpc;
        op.wait_before  = (ops.empty() || beside) ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitTpc;
        if (beside && !ops.empty()) op.flags = static_cast<uint8_t>(op.flags | ::ge::kChainOpSameGroupAsPrev);
        op.tpc = std::move(lp);
        ops.push_back(std::move(op));
        ++launches;
        return ops.size() < kMaxOps || flush();
    }

    bool emptied() noexcept {
        ops.clear();
        has_dependent = false;
        return true;
    }
};

// Copies on the card through its host scratch.
inline bool copy_hbm_via_host_scratch(::ge::DirectScalCard& dev, uint64_t dst_va, uint64_t src_va, uint64_t bytes,
                                      std::string* err) {
    const uint64_t cap     = dev.scratch_bytes();
    const uint64_t host_va = dev.scratch_dev_va();
    if (cap == 0ULL || dev.scratch_host_ptr() == nullptr || host_va == 0ULL) {
        if (err != nullptr) *err = "dense_fp8: DirectScalCard host scratch unavailable for in-place D2D copy";
        return false;
    }
    for (uint64_t off = 0ULL; off < bytes; off += cap) {
        const uint64_t n = std::min<uint64_t>(cap, bytes - off);
        if (!dev.memcpy_d2h(host_va, src_va + off, n, nullptr, err)) return false;
        if (!dev.memcpy_h2d(dst_va + off, host_va, n, nullptr, err)) return false;
    }
    return true;
}

struct DenseFp8Weights {
    using WeightEntry = DenseWeightEntry;

    struct InPlaceRecord {
        uint64_t weight_f8_va = 0ULL;
        uint64_t c_scale_va   = 0ULL;
        uint32_t n            = 0u;
        uint32_t k            = 0u;
        uint32_t groups       = 1u;
    };

    const char* log_name = "dense_fp8";

    ::banz::core::KernelText conv_kernel{};  // block scaled FP8 -> FP8 with column scales
    bool                     conv_borrowed  = false;
    uint64_t                 conv_va        = 0ULL;
    uint64_t                 conv_hash      = 0ULL;
    bool                     conv_small_vlm = false;

    ::banz::core::KernelText row_kernel{};  // BF16 rows -> FP8, and the rescale behind a job
    bool                     row_borrowed  = false;
    uint64_t                 row_va        = 0ULL;
    uint64_t                 row_hash      = 0ULL;
    bool                     row_small_vlm = false;

    ::ge::HbmAlloc                              weight_scale_alloc{};       // all that found no place of its own
    std::vector<::ge::HbmAlloc>                 extra_weight_scale_allocs;  // the same of the BF16 conversion
    std::unordered_set<uint64_t>                seen_in_w_vas;
    std::unordered_map<uint64_t, InPlaceRecord> inplace_by_orig_va;
    std::unordered_map<std::string, WeightEntry, TextHash, std::equal_to<>> entries;  // by dense_op_key
    uint64_t bf16_equivalent_bytes  = 0ULL;  // what the same matrices take in BF16
    uint64_t fp8_weight_alloc_bytes = 0ULL;  // new memory for values (none in place)
    uint64_t scale_alloc_bytes      = 0ULL;  // new memory for scales
    uint32_t max_k                  = 0u;    // widest input row, all groups
    uint32_t max_groups             = 1u;

    uint64_t saved_vs_bf16_bytes() const noexcept {
        const uint64_t used = fp8_weight_alloc_bytes + scale_alloc_bytes;
        return bf16_equivalent_bytes > used ? (bf16_equivalent_bytes - used) : 0ULL;
    }

    const WeightEntry* find(std::string_view key) const noexcept {
        const auto it = entries.find(key);
        return it == entries.end() ? nullptr : &it->second;
    }

    const WeightEntry* find(int32_t layer_idx, std::string_view op_name) const {
        char       key[96] = {'L'};  // dense_op_key's text: a step asks for every operation, several times
        char*      at      = std::to_chars(key + 1, key + 16, layer_idx).ptr;
        const auto room    = static_cast<size_t>(key + sizeof(key) - at);
        if (op_name.size() + 1u > room) return find(std::string_view(dense_op_key(layer_idx, op_name)));
        *at++ = '.';
        at    = std::copy(op_name.begin(), op_name.end(), at);
        return find(std::string_view(key, static_cast<size_t>(at - key)));
    }

    // Turns every GEMM of `gemms` not held yet. False: `err` says why, nothing is held.
    bool convert_pieces(::ge::DirectScalCard& dev, const std::vector<StoredGemm>& gemms, uint32_t rank,
                        std::string* err, bool in_place) {
        const auto t0 = std::chrono::steady_clock::now();
        PiecePlan  plan;
        for (const StoredGemm& g : gemms) {
            if (!plan_pieces(g, in_place, plan, err)) return false;
        }
        if (plan.gemms.empty()) {
            max_k = std::max(max_k, plan.max_k);
            hold(std::move(plan.ready));
            return true;
        }
        const uint64_t w_bytes = scalar::align_up_256(plan.w_off);
        const uint64_t s_bytes = scalar::align_up_256(plan.s_off);
        ::ge::HbmAlloc slab    = dev.alloc_hbm(scalar::align_up_256(w_bytes + s_bytes), err);
        if (!slab.valid()) return false;
        BootChain                boot{dev, "dense_fp8: boot conversion chain poisoned device: ", err};
        std::vector<WeightEntry> made;
        for (const PlannedGemm& pg : plan.gemms) {
            made.push_back(entry_of(pg, slab.dev_va, slab.dev_va + w_bytes));
            if (!(pg.multi_k ? add_split_k(boot, pg, made.back()) : add_whole_k(boot, pg, made.back()))) {
                return give_back(dev, slab);
            }
        }
        if (!boot.flush()) return give_back(dev, slab);
        weight_scale_alloc = slab;
        bf16_equivalent_bytes += plan.bf16_bytes;
        fp8_weight_alloc_bytes += w_bytes;
        scale_alloc_bytes += s_bytes;
        max_k = std::max(max_k, plan.max_k);
        if (rank == 0u) log_pieces(plan, boot.launches, w_bytes, s_bytes, t0);
        keep(plan, std::move(made));
        return true;
    }

    // Turns BF16 matrices, in place through one staging buffer where the matrix is alone in its buffer and the card
    // has host scratch, else into new memory. `what` names the family in the log.
    bool convert_bf16(::ge::DirectScalCard& dev, const std::vector<Bf16Gemm>& gemms, const char* what, uint32_t rank,
                      std::string* err) {
        const auto t0 = std::chrono::steady_clock::now();
        const bool can_copy =
            dev.scratch_bytes() > 0ULL && dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL;
        Bf16Plan plan;
        for (const Bf16Gemm& g : gemms) plan_bf16(g, can_copy, plan);
        if (plan.gemms.empty()) {
            hold(std::move(plan.ready));
            return true;
        }
        const uint64_t w_bytes = scalar::align_up_256(plan.w_off);
        const uint64_t s_bytes = scalar::align_up_256(plan.s_off);
        ::ge::HbmAlloc slab{};
        if (w_bytes + s_bytes > 0ULL) {
            slab = dev.alloc_hbm(scalar::align_up_256(w_bytes + s_bytes), err);
            if (!slab.valid()) return false;
        }
        const std::string poisoned = std::string("dense_fp8 ") + what + ": boot chain poisoned device: ";
        BootChain         boot{dev, poisoned.c_str(), err};
        if (!turn_in_place(dev, plan, err) || !turn_into(boot, plan, slab.dev_va, slab.dev_va + w_bytes)) {
            return slab.valid() ? give_back(dev, slab) : false;
        }
        if (slab.valid()) extra_weight_scale_allocs.push_back(slab);
        bf16_equivalent_bytes += plan.bf16_bytes;
        fp8_weight_alloc_bytes += w_bytes;
        scale_alloc_bytes += s_bytes;
        if (rank == 0u) log_bf16(plan, what, w_bytes, s_bytes, t0);
        keep_bf16(plan, slab.dev_va, slab.dev_va + w_bytes);
        return true;
    }

    void free_weights(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            if (weight_scale_alloc.valid()) dev.free_hbm(weight_scale_alloc);
            for (auto& extra : extra_weight_scale_allocs) {
                if (extra.valid()) dev.free_hbm(extra);
            }
        }
        weight_scale_alloc = ::ge::HbmAlloc{};
        extra_weight_scale_allocs.clear();
        seen_in_w_vas.clear();
        inplace_by_orig_va.clear();
        entries.clear();
        bf16_equivalent_bytes  = 0ULL;
        fp8_weight_alloc_bytes = 0ULL;
        scale_alloc_bytes      = 0ULL;
        max_k                  = 0u;
        max_groups             = 1u;
    }

private:
    using Clock = std::chrono::steady_clock::time_point;

    struct PlannedGemm {
        std::string              key;
        uint32_t                 n           = 0u;
        uint32_t                 k           = 0u;
        bool                     multi_k     = false;  // k lies in several pieces
        bool                     in_place    = false;
        uint64_t                 weight_off  = 0ULL;
        uint64_t                 scale_off   = 0ULL;
        std::vector<StoredPiece> pieces;
    };

    struct PlannedBf16 {
        Bf16Gemm gemm;
        uint64_t w_aligned  = 0ULL;
        uint64_t weight_off = 0ULL;
        uint64_t scale_off  = 0ULL;
        bool     in_place   = false;
    };

    struct PendingAlias {
        std::string key;
        size_t      planned_idx = 0u;
    };

    template <class Planned>
    struct Plan {
        std::vector<Planned>                 gemms;
        std::vector<PendingAlias>            pending;  // on a buffer this very plan turns in place
        std::vector<WeightEntry>             ready;    // on a buffer turned before
        std::unordered_set<std::string>      keys;
        std::unordered_map<uint64_t, size_t> in_place_idx;
        std::unordered_set<uint64_t>         seen_vas;
        uint64_t                             w_off      = 0ULL;
        uint64_t                             s_off      = 0ULL;
        uint64_t                             bf16_bytes = 0ULL;
        uint64_t                             fp8_bytes  = 0ULL;
        uint64_t                             tmp_bytes  = 0ULL;
        uint32_t                             max_k      = 0u;
    };
    using PiecePlan = Plan<PlannedGemm>;
    using Bf16Plan  = Plan<PlannedBf16>;

    enum class Shared : uint8_t { kNo, kTaken, kError };

    static bool give_back(::ge::DirectScalCard& dev, ::ge::HbmAlloc& slab) {
        if (dev.is_open()) dev.free_hbm(slab);
        return false;
    }

    static bool whole_piece(const PlannedGemm& pg) noexcept {
        const StoredPiece& p = pg.pieces[0];
        return !pg.multi_k && pg.pieces.size() == 1u && p.row == 0 && p.rows == int64_t(pg.n);
    }

    static WeightEntry alias_of(const std::string& key, const InPlaceRecord& r) {
        return {key, r.weight_f8_va, r.c_scale_va, r.n, r.k, r.groups, /*in_place=*/true, /*multi_k=*/false};
    }

    static WeightEntry entry_of(const PlannedGemm& pg, uint64_t w_base, uint64_t s_base) {
        return {pg.key, pg.in_place ? pg.pieces[0].weight_va : w_base + pg.weight_off, s_base + pg.scale_off,
                pg.n, pg.k, 1u, pg.in_place, pg.multi_k};
    }

    void hold(std::vector<WeightEntry> made) {
        entries.reserve(entries.size() + made.size());
        for (WeightEntry& e : made) {
            max_k      = std::max(max_k, e.groups * e.k);
            max_groups = std::max(max_groups, e.groups);
            std::string k = e.key;
            entries.emplace(std::move(k), std::move(e));
        }
    }

    // A whole matrix on a buffer that is, or will be, turned in place shares it instead of turning it twice.
    Shared share_in_place(const PlannedGemm& pg, PiecePlan& plan, std::string* err) const {
        static constexpr const char* kMismatch = "dense_fp8: shape mismatch on shared in-place VA for ";
        const uint64_t va = pg.pieces[0].weight_va;
        if (const auto it = inplace_by_orig_va.find(va); it != inplace_by_orig_va.end()) {
            if (it->second.n != pg.n || it->second.k != pg.k) return fail_text(err, kMismatch + pg.key), Shared::kError;
            InPlaceRecord r = it->second;
            r.groups        = 1u;
            plan.ready.push_back(alias_of(pg.key, r));
        } else if (const auto bi = plan.in_place_idx.find(va); bi != plan.in_place_idx.end()) {
            const PlannedGemm& prev = plan.gemms[bi->second];
            if (prev.n != pg.n || prev.k != pg.k) return fail_text(err, kMismatch + pg.key), Shared::kError;
            plan.pending.push_back({pg.key, bi->second});
        } else {
            return Shared::kNo;
        }
        plan.max_k = std::max(plan.max_k, pg.k);
        return Shared::kTaken;
    }

    bool plan_pieces(const StoredGemm& g, bool in_place, PiecePlan& plan, std::string* err) const {
        if (g.n <= 0 || g.k <= 0 || g.pieces.empty()) return true;
        if (entries.find(g.key) != entries.end() || !plan.keys.insert(g.key).second) return true;
        PlannedGemm pg{g.key, uint32_t(g.n), uint32_t(g.k), false, false, 0ULL, 0ULL, g.pieces};
        for (const StoredPiece& p : g.pieces) {
            if (p.row < 0 || p.col < 0 || p.rows <= 0 || p.cols <= 0 || p.row + p.rows > g.n || p.col + p.cols > g.k) {
                return fail_text(err, "dense_fp8: out-of-bounds piece in " + g.key);
            }
            pg.multi_k = pg.multi_k || p.col != 0 || p.cols != g.k;
        }
        const bool whole = whole_piece(pg);
        if (whole) {
            const Shared s = share_in_place(pg, plan, err);
            if (s != Shared::kNo) return s == Shared::kTaken;
        }
        bool fresh = whole;
        for (const StoredPiece& p : pg.pieces) {
            if (inplace_by_orig_va.count(p.weight_va) != 0u || plan.in_place_idx.count(p.weight_va) != 0u) {
                return fail_text(err, "dense_fp8: source piece VA already converted in-place for " + g.key);
            }
            fresh = fresh && seen_in_w_vas.count(p.weight_va) == 0u && plan.seen_vas.count(p.weight_va) == 0u;
        }
        for (const StoredPiece& p : pg.pieces) plan.seen_vas.insert(p.weight_va);
        pg.in_place = in_place && fresh && (pg.k % 256u) == 0u && (pg.pieces[0].weight_va % 256ULL) == 0ULL;
        place(std::move(pg), plan);
        return true;
    }

    static void place(PlannedGemm pg, PiecePlan& plan) {
        const uint64_t values = uint64_t(pg.n) * uint64_t(pg.k);
        plan.bf16_bytes += values * sizeof(uint16_t);
        plan.fp8_bytes += values;
        plan.max_k = std::max(plan.max_k, pg.k);
        if (pg.in_place) {
            plan.in_place_idx.emplace(pg.pieces[0].weight_va, plan.gemms.size());
        } else {
            pg.weight_off = plan.w_off;
            plan.w_off += scalar::align_up_256(values);
        }
        pg.scale_off = plan.s_off;
        plan.s_off += scalar::align_up_256(uint64_t(pg.n) * sizeof(float));
        plan.gemms.push_back(std::move(pg));
    }

    ::ge::TpcLaunchParams piece_launch(const StoredPiece& p, uint64_t out_va, uint64_t cs_va, uint32_t k,
                                       uint32_t mode, uint32_t flags) const {
        return make_block_fp8_to_f8_params(conv_va, conv_hash, conv_small_vlm, p.weight_va, p.scale_va, out_va, cs_va,
                                           uint32_t(p.cols), uint32_t(p.rows), k, mode, flags);
    }

    bool add_whole_k(BootChain& boot, const PlannedGemm& pg, const WeightEntry& e) const {
        if (boot.has_dependent && !boot.flush()) return false;
        for (const StoredPiece& p : pg.pieces) {
            if (!boot.add(piece_launch(p, e.weight_f8_va + uint64_t(p.row) * pg.k,
                                       e.c_scale_va + uint64_t(p.row) * sizeof(float), pg.k, 0u, 0u),
                          /*beside=*/true)) {
                return false;
            }
        }
        return true;
    }

    // Pieces over the same rows make one scale: first every piece's largest exponent, then the values.
    bool add_split_k(BootChain& boot, const PlannedGemm& pg, const WeightEntry& e) const {
        std::vector<std::vector<const StoredPiece*>> bands;
        for (const StoredPiece& p : pg.pieces) {
            auto it = std::find_if(bands.begin(), bands.end(), [&](const auto& b) {
                return b[0]->row == p.row && b[0]->rows == p.rows;
            });
            if (it == bands.end()) it = bands.insert(bands.end(), std::vector<const StoredPiece*>{});
            it->push_back(&p);
        }
        boot.has_dependent = true;
        for (const auto& band : bands) {
            const uint64_t cs_va = e.c_scale_va + uint64_t(band[0]->row) * sizeof(float);
            for (const StoredPiece* p : band) {
                if (!boot.add(piece_launch(*p, cs_va, cs_va, pg.k, 1u, p == band[0] ? 0u : 1u), false)) return false;
            }
            for (const StoredPiece* p : band) {
                const uint64_t out_va = e.weight_f8_va + uint64_t(p->row) * pg.k + uint64_t(p->col);
                if (!boot.add(piece_launch(*p, out_va, cs_va, pg.k, 2u, 0u), false)) return false;
            }
        }
        return true;
    }

    void keep(PiecePlan& plan, std::vector<WeightEntry> made) {
        seen_in_w_vas.insert(plan.seen_vas.begin(), plan.seen_vas.end());
        for (size_t i = 0u; i < plan.gemms.size(); ++i) {
            const WeightEntry& e = made[i];
            if (e.in_place) inplace_by_orig_va[e.weight_f8_va] = {e.weight_f8_va, e.c_scale_va, e.n, e.k, 1u};
        }
        add_aliases(plan, made);
        hold(std::move(made));
    }

    template <class P>
    static void add_aliases(P& plan, std::vector<WeightEntry>& made) {
        for (const PendingAlias& a : plan.pending) {
            const WeightEntry& b = made[a.planned_idx];
            made.push_back(alias_of(a.key, {b.weight_f8_va, b.c_scale_va, b.n, b.k, b.groups}));
        }
        for (WeightEntry& e : plan.ready) made.push_back(std::move(e));
    }

    static bool same_shape(const Bf16Gemm& g, uint32_t groups, uint32_t n, uint32_t k) noexcept {
        return g.groups == groups && g.n == n && g.k == k;
    }

    void plan_bf16(const Bf16Gemm& g, bool can_copy, Bf16Plan& plan) const {
        if (g.groups == 0u || g.n == 0u || g.k == 0u) return;
        if (entries.find(g.key) != entries.end() || !plan.keys.insert(g.key).second || g.va == 0ULL) return;
        if (const auto it = inplace_by_orig_va.find(g.va);
            it != inplace_by_orig_va.end() && same_shape(g, it->second.groups, it->second.n, it->second.k)) {
            plan.ready.push_back(alias_of(g.key, it->second));
            return;
        }
        if (const auto bi = plan.in_place_idx.find(g.va); bi != plan.in_place_idx.end()) {
            const Bf16Gemm& prev = plan.gemms[bi->second].gemm;
            if (same_shape(g, prev.groups, prev.n, prev.k)) return plan.pending.push_back({g.key, bi->second});
        }
        const uint64_t rows   = uint64_t(g.groups) * uint64_t(g.n);
        const uint64_t values = rows * uint64_t(g.k);
        const uint64_t s_size = scalar::align_up_256(rows * sizeof(float));
        PlannedBf16    p{g, scalar::align_up_256(values), 0ULL, 0ULL, false};
        p.in_place = can_copy && (g.va % 256ULL) == 0ULL && p.w_aligned + s_size <= values * sizeof(uint16_t) &&
                     seen_in_w_vas.count(g.va) == 0u;
        if (p.in_place) {
            plan.tmp_bytes = std::max(plan.tmp_bytes, p.w_aligned + s_size);
            plan.in_place_idx.emplace(g.va, plan.gemms.size());
        } else {
            p.weight_off = plan.w_off;
            p.scale_off  = plan.s_off;
            plan.w_off += p.w_aligned;
            plan.s_off += s_size;
        }
        plan.bf16_bytes += values * sizeof(uint16_t);
        plan.fp8_bytes += values;
        plan.gemms.push_back(std::move(p));
    }

    ::ge::TpcLaunchParams bf16_launch(const Bf16Gemm& g, uint64_t w_va, uint64_t s_va) const {
        return make_bf16_to_f8_quant_params(row_va, row_hash, row_small_vlm, g.va, w_va, s_va, s_va, g.k,
                                            g.groups * g.n);
    }

    bool turn_in_place(::ge::DirectScalCard& dev, const Bf16Plan& plan, std::string* err) const {
        if (plan.tmp_bytes == 0ULL) return true;
        ::ge::HbmAlloc tmp = dev.alloc_hbm(scalar::align_up_256(plan.tmp_bytes), err);
        if (!tmp.valid()) return false;
        bool ok = true;
        for (const PlannedBf16& p : plan.gemms) {
            if (!p.in_place || !ok) continue;
            const uint64_t s_raw = uint64_t(p.gemm.groups) * uint64_t(p.gemm.n) * sizeof(float);
            ok = dev.launch_tpc_sync(bf16_launch(p.gemm, tmp.dev_va, tmp.dev_va + p.w_aligned), nullptr, err) &&
                 copy_hbm_via_host_scratch(dev, p.gemm.va, tmp.dev_va, p.w_aligned + s_raw, err);
        }
        if (dev.is_open()) dev.free_hbm(tmp);
        return ok;
    }

    bool turn_into(BootChain& boot, const Bf16Plan& plan, uint64_t w_base, uint64_t s_base) const {
        for (const PlannedBf16& p : plan.gemms) {
            if (p.in_place) continue;
            if (!boot.add(bf16_launch(p.gemm, w_base + p.weight_off, s_base + p.scale_off), /*beside=*/true)) return false;
        }
        return boot.flush();
    }

    void keep_bf16(Bf16Plan& plan, uint64_t w_base, uint64_t s_base) {
        std::vector<WeightEntry> made;
        for (const PlannedBf16& p : plan.gemms) {
            const Bf16Gemm& g = p.gemm;
            const uint64_t  w = p.in_place ? g.va : w_base + p.weight_off;
            const uint64_t  s = p.in_place ? g.va + p.w_aligned : s_base + p.scale_off;
            made.push_back({g.key, w, s, g.n, g.k, g.groups, p.in_place, false});
            seen_in_w_vas.insert(g.va);
            if (p.in_place) inplace_by_orig_va[g.va] = {w, s, g.n, g.k, g.groups};
        }
        add_aliases(plan, made);
        hold(std::move(made));
    }

    static double ms_since(Clock t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void log_pieces(const PiecePlan& plan, size_t launches, uint64_t w_bytes, uint64_t s_bytes, Clock t0) const {
        const double     ms       = ms_since(t0);
        constexpr double kGiB     = double(1ULL << 30u);
        const auto       of       = [&](auto&& is) { return size_t(std::count_if(plan.gemms.begin(), plan.gemms.end(), is)); };
        const size_t     multi_k  = of([](const PlannedGemm& g) { return g.multi_k; });
        const size_t     in_place = of([](const PlannedGemm& g) { return g.in_place; });
        std::fprintf(stderr,
                     "[INFO] %s: converted %zu dense GEMMs (%zu single-K, %zu multi-K, "
                     "%zu in-place, %zu launches) -> FP8_143 %.2f GiB alloc (%.2f GiB logical) + "
                     "c_scale %.2f MiB (saves %.2f GiB/rank vs %.2f GiB BF16 cache, init=%.1f ms)\n",
                     log_name, plan.gemms.size(), plan.gemms.size() - multi_k, multi_k, in_place, launches,
                     double(w_bytes) / kGiB, double(plan.fp8_bytes) / kGiB, double(s_bytes) / double(1ULL << 20u),
                     double(saved_vs_bf16_bytes()) / kGiB, double(bf16_equivalent_bytes) / kGiB, ms);
    }

    void log_bf16(const Bf16Plan& plan, const char* what, uint64_t w_bytes, uint64_t s_bytes, Clock t0) const {
        constexpr double kMiB = double(1ULL << 20u);
        const Bf16Gemm&  g    = plan.gemms.front().gemm;
        const auto in_place = std::count_if(plan.gemms.begin(), plan.gemms.end(), [](const auto& p) { return p.in_place; });
        std::fprintf(stderr,
                     "[INFO] %s %s: converted %zu BF16 BGEMMs (%zu in-place, %ug x [%u, %u]) -> "
                     "FP8_143 %.1f MiB new alloc (%.1f MiB logical) + c_scale %.2f MiB (cuts weight reads %.1f -> %.1f MiB/step, init=%.1f ms)\n",
                     log_name, what, plan.gemms.size(), size_t(in_place), g.groups, g.n, g.k, double(w_bytes) / kMiB,
                     double(plan.fp8_bytes) / kMiB, double(s_bytes) / kMiB, double(plan.bf16_bytes) / kMiB,
                     double(plan.fp8_bytes) / kMiB, ms_since(t0));
    }
};

}  // namespace banz::core::ffn
