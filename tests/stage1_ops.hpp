// SPDX-License-Identifier: Apache-2.0
#pragma once
// Stage 1 of the many row expert loop as the live path builds it, for host tests: the operator list from a plan, the
// compiler it is launched with, and the byte check of two compiled images. Test code: it checks through check().

#include "banz/core/chain/stage_image.hpp"
#include "banz/core/experts/mme_dispatch.hpp"
#include "banz/core/experts/stage1_shape.hpp"
#include "banz/core/experts/tight_m_plan.hpp"
#include "banz/mme_job_range.hpp"
#include "banz_dsv41_experts.hpp"
#include "banz_dsv41_fp8_mme.hpp"

#include <cstdio>
#include <map>
#include <memory>
#include <string>

namespace stage1_ops {

namespace cc = banz::core::chain;
namespace ex = banz::core::experts;
using Ops    = std::vector<ge::ChainOpSpec>;
using Images = ge::CompiledChainImages;

inline int g_checks = 0;
inline int g_fails  = 0;

inline void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    }
}

inline constexpr uint32_t kHidden = 5120u, kInter = 576u, kLayers = 40u;
inline constexpr uint64_t kTile   = uint64_t(kHidden) * kInter;
inline constexpr uint64_t kSram0 = 0x1000007FF6000000ULL, kSram1 = kSram0 + (20ULL << 20u);
inline constexpr uint64_t kHbm    = 0x1001000000000000ULL;
inline constexpr uint64_t kXf8 = kHbm + 0x10000000ULL, kGu = kHbm + 0x20000000ULL, kMeta = kHbm + 0x30000000ULL;

inline ge::ChainSyncConfig sync_cfg() {
    ge::ChainSyncConfig cfg{};
    cfg.num_tpc      = 24u;
    cfg.num_mme      = 2u;
    cfg.sm_index     = 1u;
    cfg.sm_base_addr = 0x1000007FFC200000ULL;
    for (uint32_t k = 0u; k < 16u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2544u + k);
    for (uint32_t k = 0u; k < 8u; ++k) cfg.mme_sobs[k] = static_cast<uint16_t>(2536u + k);
    for (uint32_t i = 0u; i < 24u; ++i) cfg.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) cfg.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return cfg;
}

// The options stage 1 launches with (compact_loop.hpp default_chain_opts under best_config.env, fast temp compile).
inline bool compile(const Ops& ops, Images& out, std::string* err) {
    static const ge::ChainSyncConfig sync = sync_cfg();
    ge::ChainBuildOptions            o{};
    o.initial_cold_icache = false;
    o.enable_tpc_shadow_preload_fix = o.enable_mme_hw_autosignal = o.enable_qman_compaction = true;
    o.enable_mme_b2b_no_eb = true;
    return ge::compile_temp_chain_images(ops, sync, o, out, err);
}

struct HeadJobs {  // the two matrix templates of a height, one an engine
    ge::MmeDescriptorTemplate e[2];
    banz::MmeJobRange         r[2];
};

inline const HeadJobs& jobs_of(uint32_t m) {
    static std::map<uint32_t, std::unique_ptr<HeadJobs>> all;
    auto& j = all[m];
    if (j == nullptr) {
        j = std::make_unique<HeadJobs>();
        std::string err;
        const auto key = banz::dsv41::compact_moe_up_key(ge::MmeShapeKey{}, m, kHidden, kInter);
        const auto t   = banz::dsv41::compile_fp8_mme_template(key, true, ge::MmeMemorySpace::SRAM, &err);
        check(t.has_value() && banz::dsv41::split_dual_mme_template(*t, j->e[0], j->e[1]), "matrix job " + err);
        for (int i = 0; i < 2; ++i) j->r[i] = banz::mme_job_range(j->e[i]);
    }
    return *j;
}

inline ge::ChainOpSpec& tpc_job(Ops& ops, uint32_t sob, uint32_t wait) {
    ops.emplace_back();
    ge::ChainOpSpec& op = ops.back();
    op.wait_before      = ge::ChainBarrierMode::kNone;
    op.flags            = ge::kChainOpExplicitSobSlots;
    op.signal_sob_slot  = static_cast<uint8_t>(sob);
    op.wait_sob_mask    = wait;
    return op;
}

inline void unpack_job(Ops& ops, uint32_t layer, uint32_t e, uint32_t half, uint32_t wait) {
    const uint64_t w  = kHbm + 0x100000000ULL + (uint64_t(layer) * 96u + e) * 0x500000ULL;
    const uint64_t cs = kHbm + 0x40000000ULL + (uint64_t(layer) * 96u + e) * 0x1000ULL;
    tpc_job(ops, 1u + 2u * half, wait).tpc = banz::dsv41::make_fp8_unpack_sram_dual_w13_params(
        kHbm + 0x9000000ULL, 0x77ULL, true, w, w + 0x180000ULL, kSram0 + half * kTile, cs, kMeta + 0x90000ULL,
        w + 0x200000ULL, w + 0x380000ULL, kSram1 + half * kTile, cs + kInter, kHidden, kInter);
}

inline void matrix_jobs(Ops& ops, const ex::SlotPlan& p, const ex::SlotRun& g, uint32_t half) {
    for (uint32_t part = 0u; part < 2u; ++part) {
        for (uint32_t c = g.chunk_beg; c < g.chunk_end; ++c) {
            const ex::SlotChunk& ch = p.chunks[c];
            const HeadJobs&      j  = jobs_of(ch.m_rows);
            ops.emplace_back();
            ge::ChainOpSpec& op = ops.back();
            op.engine_group     = ge::kScalGroupMme;
            op.wait_before      = ge::ChainBarrierMode::kNone;
            op.flags            = ge::kChainOpExplicitSobSlots;
            op.signal_sob_slot  = static_cast<uint8_t>(1u + 2u * half + part);
            op.wait_sob_mask    = c == g.chunk_beg ? (1u << (1u + 2u * half)) | 1u : 0u;
            op.mme_tmpl         = &j.e[part];
            op.mme_addr_a       = kXf8 + uint64_t(ch.row_off) * kHidden;
            op.mme_addr_b       = (part == 0u ? kSram0 : kSram1) + half * kTile;
            op.mme_addr_c       = kGu + uint64_t(ch.row_off) * 4u * kInter + part * 2u * kInter;
            banz::stamp_mme_job_range(op, j.r[part]);
        }
    }
}

// Stage 1 as the live path builds it (compact_loop.hpp, kGatherAndUpHead, fused pair unpack, turn overlap preload).
inline void build_stage1(Ops& ops, const ex::SlotPlan& p, uint32_t head, uint32_t layer, uint32_t rows, uint32_t gather) {
    ops.clear();
    const auto t2   = [](uint64_t va, ge::TpcTensorDataType dt, uint32_t x, uint32_t y) { return ge::make_tpc_tensor_2d(va, dt, x, y); };
    const auto none = t2(kMeta + 0x90000ULL, ge::kTpcDtFp32, 1u, 1u);
    const bool cyc  = gather >= 24u * 8u;
    const uint32_t cores = cyc ? 24u : std::min(gather, 24u);
    ge::ChainOpSpec& g = tpc_job(ops, 0u, 0u);
    banz_moe_mme::fill_moe_ops_params_into(
        g.tpc, banz_moe_mme::MoeOpsKernel{kHbm + 0x8000000ULL, 0x66ULL, true},
        {t2(kHbm + 0x7000000ULL, ge::kTpcDtBf16, kHidden, rows), t2(kMeta, ge::kTpcDtInt32, gather, 1u), none,
         t2(kXf8, ge::kTpcDtUint8, kHidden, gather), t2(kMeta + 0x80000ULL, ge::kTpcDtFp32, gather, 1u), none},
        {7u, kHidden, gather, cyc ? cores : 0u, cyc ? 24u : 8u, 0u}, {cyc ? cores : gather, 1u, 1u},
        {cyc ? 1u : std::max(1u, (gather + cores - 1u) / cores), 1u, 1u});
    uint32_t busy[2] = {0u, 0u};
    for (uint32_t i = 0u; i < head; ++i) {
        const uint32_t half = i & 1u;
        unpack_job(ops, layer, p.groups[i].local_e, half, busy[half]);
        matrix_jobs(ops, p, p.groups[i], half);
        busy[half] = 3u << (16u + 1u + 2u * half);
    }
    if (p.groups.size() >= size_t(head) + 2u) unpack_job(ops, layer, p.groups[head].local_e, head & 1u, busy[head & 1u]);
}

inline bool same_images(const Images& a, const Images& b) {
    return a.tpc_img == b.tpc_img && cc::stage_detail::same_frame(a, b) && a.wave_op9_count == b.wave_op9_count &&
           a.dyn_hbm_qman_count == b.dyn_hbm_qman_count && a.dyn_hbm_tpc_count == b.dyn_hbm_tpc_count &&
           a.mme_eb_emitted == b.mme_eb_emitted && a.mme_eb_elided == b.mme_eb_elided &&
           a.mme_eb_deferred == b.mme_eb_deferred;
}

inline ex::SlotPlan plan_of(const std::vector<uint32_t>& counts) {
    ex::SlotPlan p;
    const auto   n = static_cast<uint32_t>(counts.size());
    check(ex::build_tight_m_plan(n, 768u, ex::kTightMAllMask, counts.data(), p, n), "plan");
    return p;
}

inline std::vector<uint32_t> counts_at(uint32_t first, uint32_t step) {
    std::vector<uint32_t> c(96u, 0u);
    const uint32_t        h[] = {30u, 14u, 13u, 7u, 7u, 6u, 3u, 3u, 2u, 2u, 1u, 1u};
    for (uint32_t i = 0u; i < 12u; ++i) c[(first + i * step) % 96u] = h[i];
    return c;
}

inline Ops list_at(uint32_t layer, uint32_t first, uint32_t step) {
    Ops ops;
    build_stage1(ops, plan_of(counts_at(first, step)), 6u, layer, 48u, 128u);
    return ops;
}

}  // namespace stage1_ops
