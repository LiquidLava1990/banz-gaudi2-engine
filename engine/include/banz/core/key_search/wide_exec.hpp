// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wide key search, executor call: the stable records of a launch (wide_launch.hpp) into the executor's
// plain score ops (banz/core/key_search/idx_exec.hpp): the resources (the prompt indexer's gather and reduce kernels, the SRAM key
// tile and dots at the matrix attention region's start, idle while a layer scores), the templates a shape, the input
// guard. The run (state, chains, launch): wide_run.hpp; sets and batches: wide_sets.hpp.
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "banz/hw_direct_scal.hpp"
#include "banz/core/key_search/idx_exec.hpp"
#include "banz/core/key_search/idx_score_mme.hpp"
#include "banz/core/key_search/idx_score_mme_jobs.hpp"
#include "banz/core/key_search/idx_score_mme_stable.hpp"
#include "banz/core/key_search/wide_launch.hpp"

namespace banz::core::idx_wide {

inline constexpr uint64_t kBoundSlotBytes = 64ull << 10u;  // bound arrays of one launch: [count, rows] I32
inline constexpr uint32_t kBoundSlots     = 4u;            // distinct bound contents a step
inline constexpr size_t   kMaxChains      = 128u;          // prepared chains a rank (2 a layer by step parity)

struct ExecRes {
    banz::IdxExecKernels kernels{};  // gather and reduce (tmpls set a launch)
    uint64_t             sram_tile      = 0ULL;
    uint64_t             sram_dots      = 0ULL;
    uint64_t             sram_win_base  = 0ULL;  // the card's SRAM window
    uint64_t             sram_win_bytes = 0ULL;
};

// SRAM the score half takes (key tile then dots), from `base` inside the card's window.
inline uint64_t exec_sram_bytes() noexcept {
    const banz::IdxExecSizes z = banz::idx_exec_sizes(banz::kIdxExecTileSlots, 1u, 1u, 0u);
    return z.sram_tile + z.sram_dots;
}

// True when `bytes` of SRAM from `base` lie inside the card's window (default: the plain form's tile and dots).
inline bool exec_sram_fits(uint64_t base, uint64_t win_base, uint64_t win_bytes,
                           uint64_t bytes = exec_sram_bytes()) noexcept {
    return base != 0ULL && base >= win_base && base + bytes <= win_base + win_bytes;
}

// The launch's records keyed by a staged chain (core idx_mme_wide_jobs: rows at their key tile ends, real bounds,
// each chat's last row as key row), so a chain stays while no row's key tile end moves; false with the reason.
inline bool stable_jobs(const banz::IdxMmeLaunch& l, banz::IdxMmeJobs& j, std::string& why) {
    j = banz::idx_mme_wide_jobs(l, banz::kIdxMmeSlotTile);
    if (!j.ready) {
        why = j.why.empty() ? std::string("records not ready") : j.why;
        return false;
    }
    return true;
}

// Matrix templates a shape, compiled once a rank. A template reads its operands at the VAs the op gives, HBM or SRAM
// alike (the compiler reads no memory space option: native_mme_desc.hpp NativeMmeOptions mem_a/b/c are hints), so a
// q in SRAM takes the same template.
class TmplCache {
public:
    bool get(const std::vector<banz::IdxMmeShape>& shapes, std::vector<::ge::MmeDescriptorTemplate>& out,
             std::string& why) {
        out.clear();
        out.reserve(shapes.size());
        for (const banz::IdxMmeShape& s : shapes) {
            auto it = done_.find({s.m, s.n});
            if (it == done_.end()) {
                ::ge::MmeDescriptorTemplate t;
                if (!banz::idx_mme_compile(s, t, &why)) return false;
                it = done_.emplace(std::make_pair(s.m, s.n), std::move(t)).first;
            }
            out.push_back(it->second);
        }
        return true;
    }
    size_t compiled() const noexcept { return done_.size(); }
    void   clear() noexcept { done_.clear(); }

private:
    std::map<std::pair<uint32_t, uint32_t>, ::ge::MmeDescriptorTemplate> done_;
};

// Why the bound inputs cannot meet the executor's SRAM [lo, hi), empty when they can: no input may sit where the
// score writes.
inline std::string inputs_refusal(const ::ge::TpcLaunchParams& bound, uint64_t lo, uint64_t hi) {
    for (const ::ge::BlockTpcTensor& t : bound.tensors) {
        const uint64_t va = tensor_va(t);
        if (va >= lo && va < hi) return "an input inside the executor's SRAM";
    }
    return {};
}

// Score ops of a launch; `tmpls` holds the templates the matrix ops point at (keep it with the chain). False with
// the reason and no ops when the executor refuses.
inline bool score_ops(const banz::IdxMmeLaunch& l, const banz::IdxMmeJobs& j, const ::ge::TpcLaunchParams& bound,
                      const ExecRes& res, uint64_t bounds_va, TmplCache& cache,
                      std::vector<::ge::MmeDescriptorTemplate>& tmpls, std::vector<::ge::ChainOpSpec>& ops,
                      std::string& why) {
    ops.clear();
    why = inputs_refusal(bound, res.sram_tile, res.sram_tile + exec_sram_bytes());
    if (!why.empty() || !cache.get(j.shapes, tmpls, why)) return false;
    banz::IdxExecKernels k = res.kernels;
    k.tmpls                = &tmpls;
    banz::IdxExecScratch s{};
    s.sram_tile = res.sram_tile;
    s.sram_dots = res.sram_dots;
    s.bounds    = bounds_va;
    ops         = banz::idx_exec_score_ops(l, j, score_in(bound), s, k, &why);
    return !ops.empty();
}

}  // namespace banz::core::idx_wide
