// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifndef BANZ_CORE_EXPERTS_MODEL_PARTS
#error "this loop needs its model's parts (rank driver, scale table, switches): include the model's header that names them first"
#endif
#include "banz/core/async_host_pipe.hpp"
#include "banz/core/chain/card_copy.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/finite_guard.hpp"
#include "banz/core/fresh_fill.hpp"
// Opt-in compact MoE MME path of a routed expert layer for large-row prompt and decode steps.
// Controlled by BANZ_DSV41_COMPACT_MOE_MME=1 (default off), BANZ_DSV41_COMPACT_MOE_MIN_ROWS (default 256,
// range [6..2048]), BANZ_DSV41_COMPACT_MOE_M (auto/explicit), BANZ_DSV41_COMPACT_MOE_TIGHT_M
// (default 1 whenever rows >= compact_moe_min_rows(); 0 forces legacy fixed-bucket lp.chain),
// BANZ_DSV41_COMPACT_MOE_TRUE_OVERLAP (default 1; per-slot explicit SOB Quad-SRAM TPC/MME ping-pong),
// and BANZ_DSV41_COMPACT_MOE_RMW3OP (default 0; single-loop 3-OP SRAM pipelined MoE for rows <= 128).
//
// In dense prefill (rows=2048, L=96 local experts), fixed M_exp=128 packs 96 * 128 = 12,288 rows even
// though only ~2048 * 6 / 4 = 3,072 token-expert pairs are active per rank (~32 tokens/expert avg); in
// decode (rows=48..128, e.g. B=24 x MTP4 = 96), only ~144 pairs are active across ~26..55 experts (~1.5..5
// tokens/expert). Tight-M dynamic bucketing reads topk_ids/topk_w after moe_route, skips zero-count experts
// completely, packs each active expert (and any EPLB replica) contiguously at tight bucket height
// M in {8, 16, 32, 64, 128, 256} (>256 split into 256-row chunks + tight tail), collapses all primary local
// post-MME rescales into ONE 24-TPC batched Mode-2 launch per phase, and dispatches ONE batched async
// temp-chain with 4-slot quad-SRAM Dual-MME overlap across tightly packed rows.

#include "banz/core/experts/compact_ecb_patch.hpp"
#include "banz/core/experts/hot_set.hpp"
#include "banz/core/experts/unpack_kernel.hpp"
#include "banz/core/experts/route_observer.hpp"
#include "banz/core/experts/oncard_route.hpp"
#include "banz/core/experts/stage1_images.hpp"
#include "banz/core/experts/kernel_names.hpp"
#include "banz/core/experts/job_program.hpp"
#include "banz/core/experts/mme_dispatch.hpp"

namespace banz::core::experts {

// The core job program's tile steps are the chain's tile pipe values (the single tile path casts one to the other).
static_assert(static_cast<uint8_t>(TileStep::kOff) == static_cast<uint8_t>(TilePipe::kOff) &&
                  static_cast<uint8_t>(TileStep::kExpandLead) == static_cast<uint8_t>(TilePipe::kExpandLead) &&
                  static_cast<uint8_t>(TileStep::kExpandSibling) == static_cast<uint8_t>(TilePipe::kExpandSibling) &&
                  static_cast<uint8_t>(TileStep::kMmeSibling) == static_cast<uint8_t>(TilePipe::kMmeSibling) &&
                  static_cast<uint8_t>(TileStep::kMmeLead) == static_cast<uint8_t>(TilePipe::kMmeLead),
              "TileStep and TilePipe must keep the same values");

using ::banz::core::chain::ScopedTempChainPdmaWait;

inline constexpr const char* kCompactMoeGatherFile = "banz_moe_mme_ops_bf16.o";

// BANZ_CORE_MOE_ONCARD_ROUTE on 24 engines: the one launch of the contract (route_bucket.hpp) goes out as one chain of two
// kernels, because one kernel with every stage has more code than a TPC launch may (64 KB). Contract, tables and stages:
// kernels/tpc/core_moe_route_24tpc.h.
inline constexpr const char* kRoute24CountFile = "core_moe_route_24tpc_part1.o";
inline constexpr const char* kRoute24PackFile  = "core_moe_route_24tpc_part2.o";
enum Route24Stage : uint32_t { kRoute24Hist = 0u, kRoute24Prefix = 1u, kRoute24Fused = 2u, kRoute24Pack = 3u };
inline constexpr uint32_t kRoute24Members   = 24u;
inline constexpr uint32_t kRoute24TopK      = 6u;
inline constexpr uint32_t kRoute24WorkLines = 51u;
// Buckets below it count and add up in one stage; from it on two stages are faster (24.8 against 25.7 us at 16 rows).
inline constexpr uint32_t kRoute24SplitRows = 16u;
inline constexpr uint64_t kRoute24WorkBytes = uint64_t(chain::kRouteBucketMaxExpert) * kRoute24WorkLines * 4u;

struct Route24Parts {
    chain::RouteBucketCode count{};         // part 1: counts and layout
    chain::RouteBucketCode pack{};          // part 2: head, rows and pads
    uint64_t               work_va = 0ULL;  // kRoute24WorkBytes between them
};

// Why the pair cannot run the contract's launch `one`; nullptr: it can.
inline const char* route24_refusal(const ::ge::TpcLaunchParams& one, const Route24Parts& parts) noexcept {
    if (parts.count.va == 0ULL || parts.pack.va == 0ULL) return "a kernel is not loaded";
    if (parts.work_va == 0ULL || (parts.work_va & 0xFFULL) != 0ULL) return "no table between the kernels on a 256 byte boundary";
    if (one.tensors.size() != 8u || one.srfs.size() != 8u) return "another contract";
    const uint32_t top_k = one.srfs[1], experts = one.srfs[2], world = one.srfs[4];
    if (top_k != kRoute24TopK) return "picks a row";
    const bool known = (world == 1u && experts == 384u) || (world == 4u && experts == 96u);
    return known ? nullptr : "experts a card";
}

// The chain for `one`: count and add up, then pack, each stage behind the one before. False (`ops` empty): refused.
inline bool route24_chain(const ::ge::TpcLaunchParams& one, const Route24Parts& parts, std::vector<::ge::ChainOpSpec>& ops) {
    ops.clear();
    if (route24_refusal(one, parts) != nullptr) return false;
    const uint32_t bucket_rows = one.tensors[0].dim_1_size;
    const uint32_t line        = chain::route_bucket_line(one.srfs[2]);
    const auto     add         = [&](const chain::RouteBucketCode& code, Route24Stage stage) {
        ::ge::ChainOpSpec op{};
        op.engine_group           = ::ge::kScalGroupTpc;
        op.wait_before            = ops.empty() ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitTpc;
        op.tpc                    = one;
        op.tpc.kernel_text_hbm_va = code.va;
        op.tpc.code_hash          = code.hash;
        op.tpc.small_vlm          = code.small_vlm;
        ::banz::core::chain::put_grid(op.tpc, {kRoute24Members, 1u}, {1u, 1u});
        // The weights move as bits: integer descriptors, as in this code's card runs.
        op.tpc.tensors[1].tensor_config = one.tensors[0].tensor_config;
        op.tpc.tensors[5].tensor_config = one.tensors[4].tensor_config;
        op.tpc.tensors.push_back(::ge::make_tpc_tensor_2d(parts.work_va, ::ge::kTpcDtInt32, line, kRoute24WorkLines));
        op.tpc.srfs.push_back(stage);
        ops.push_back(std::move(op));
    };
    if (bucket_rows < kRoute24SplitRows) {
        add(parts.count, kRoute24Fused);
    } else {
        add(parts.count, kRoute24Hist);
        add(parts.count, kRoute24Prefix);
    }
    add(parts.pack, kRoute24Pack);
    return true;
}

// The card as OncardRoute sees it: every call goes to `Card`, the route's launch as the chain above. A launch the pair
// cannot take is not sent, and the host places the layer's rows.
template <class Card>
class Route24Card {
public:
    Route24Card& on(Card& dev) noexcept {
        dev_ = &dev;
        return *this;
    }
    // The memory between the kernels. False: without it, and nothing is launched.
    bool open(const chain::RouteBucketCode& count, const chain::RouteBucketCode& pack, std::string& err) {
        close();
        work_  = dev_->alloc_hbm(kRoute24WorkBytes, &err);
        parts_ = {count, pack, work_.valid() && work_.bytes >= kRoute24WorkBytes ? work_.dev_va : 0ULL};
        if (count.va != 0ULL && pack.va != 0ULL && parts_.work_va != 0ULL && (parts_.work_va & 0xFFULL) == 0ULL) return true;
        if (err.empty()) err = "no memory between its two kernels";
        close();
        return false;
    }
    void close() noexcept {
        if (work_.valid() && dev_ != nullptr && dev_->is_open()) dev_->free_hbm(work_);
        work_  = {};
        parts_ = {};
    }

    bool launch_temp_chain_async(const std::vector<::ge::ChainOpSpec>& one, const ::ge::ChainBuildOptions& opts,
                                 std::string* err, double timeout_ms) {
        if (one.size() != 1u || !route24_chain(one[0].tpc, parts_, ops_)) return false;
        return dev_->launch_temp_chain_async(ops_, opts, err, timeout_ms);
    }
    bool           is_open() const noexcept { return dev_->is_open(); }
    ::ge::HbmAlloc alloc_hbm(uint64_t bytes, std::string* err) { return dev_->alloc_hbm(bytes, err); }
    void           free_hbm(::ge::HbmAlloc& alloc) noexcept { dev_->free_hbm(alloc); }
    void*          scratch_host_ptr() const noexcept { return dev_->scratch_host_ptr(); }
    uint64_t       scratch_dev_va() const noexcept { return dev_->scratch_dev_va(); }
    uint64_t       scratch_bytes() const noexcept { return dev_->scratch_bytes(); }
    bool submit_pdma_async(::ge::SchedPdmaDir dir, uint64_t dst, uint64_t src, uint64_t bytes, uint64_t* at, std::string* err) {
        return dev_->submit_pdma_async(dir, dst, src, bytes, at, err);
    }
    bool wait_pdma_cg(::ge::SchedPdmaDir dir, uint64_t at, double timeout_ms, std::string* err) {
        return dev_->wait_pdma_cg(dir, at, timeout_ms, err);
    }

private:
    Card*                          dev_ = nullptr;
    ::ge::HbmAlloc                 work_{};
    Route24Parts                   parts_{};
    std::vector<::ge::ChainOpSpec> ops_;
};

struct CompactMoeCache {
    // The step's first layer whose real rows' router weights were not finite (BANZ_CORE_FINITE_GUARD); the
    // session resets it before a step and refuses the step at its end when it tripped.
    ::banz::core::finite::StepLatch                    finite_latch{};
    // Called once when that latch trips, before the layer goes on (BANZ_CORE_FINITE_FINDER; empty = none).
    std::function<void(int32_t)>                       on_bad_layer;
    // Card spans a plan rebuild handed over, filled with 0xFF before its first launch (BANZ_CORE_FRESH_FILL).
    ::banz::core::fresh_fill::Notes                    fresh_notes{};
    // Host work run while a layer's route read is in flight (set for one step by the session; empty = none).
    std::function<void(int32_t)>                       on_route_wait;
    RoceFp32Kernel                                     gather_kernel{};
    bool                                               gather_borrowed = false;
    uint64_t                                           gather_va       = 0ULL;
    uint64_t                                           gather_hash     = 0ULL;
    bool                                               gather_small_vlm = false;
    bool                                               gather_tried    = false;
    bool                                               gather_is_kperm = false;  // BANZ_DSV41_CM_SLUT_LU
    RoceFp32Kernel                                     mid_kernel{};
    CmMidKernelRef                                     mid_ref{};
    RoceFp32Kernel                                     oncard_count_kernel{};  // kRoute24CountFile
    RoceFp32Kernel                                     oncard_pack_kernel{};   // kRoute24PackFile
    bool                                               mid_tried       = false;
    bool                                               mid_is_kperm    = false;  // BANZ_DSV41_CM_SLUT_LU
    bool                                               logged_active   = false;
    uint64_t                                           ovf_chunks_run  = 0ULL;
    MoeChanScaleTable                                  fp8_scales{ChanScaleReader::kCompactMoe};
    ::ge::HbmAlloc                                     fp8_act_alloc{};
    uint64_t                                           fp8_act_bytes   = 0ULL;
    ::ge::HbmAlloc                                     tail_scratch_alloc{};
    uint64_t                                           tail_scratch_bytes = 0ULL;
    HotExpertFp8Cache                                  hot_fp8_cache{};
    std::shared_ptr<const GuestRecords>                guests;  // this card's second copies, given by the session; null: none
    EplbReplicaBank                                    eplb_bank{};
    EplbRouter                                         eplb_router{};
    bool                                               holder_said = false;  // BANZ_CORE_HOLDER_LIST start line given
    Stage1Images<::ge::DirectScalCard>                 stage1_images{};  // BANZ_CORE_PATCHED_STAGE1
    CmEcbPatch<::ge::DirectScalCard>                   ecb_patch{};      // BANZ_CORE_CM_ECB_PATCH
    Route24Card<::ge::DirectScalCard>                  oncard_card{};    // what oncard_route launches through
    OncardRoute<Route24Card<::ge::DirectScalCard>>     oncard_route{};   // BANZ_CORE_MOE_ONCARD_ROUTE
    std::vector<uint8_t>                               h_stage1_resident;
    SlotPlanScratch                                    h_stage1_order{};

    std::unordered_map<uint64_t, CompactMoePlanIndex>  plans;
    uint32_t                                           slut_lu_refused_plans = 0u;  // slut_lu_admit refusals
    std::string                                        slut_lu_first_refusal;       // the one logged

    // Reusable per-rank host packing buffers (owner thread only).
    std::vector<int32_t> h_topk_ids;
    std::vector<float>   h_topk_w;
    std::vector<int32_t> h_bkt_tok;
    std::vector<float>   h_bkt_w;
    std::vector<int32_t> h_slot_row;
    std::vector<uint32_t> h_counts;

    struct OvfEntry {
        uint32_t tk = 0u;
        int32_t  tok = -1;
        float    w = 0.0f;
    };
    struct OvfChunk {
        uint32_t             local_e  = 0u;
        uint32_t             row_base = 0u;
        uint32_t             m_rows   = 0u;
        uint32_t             ovf_off  = 0u;
        std::vector<int32_t> tok;
        std::vector<float>   w;
    };
    std::vector<std::vector<OvfEntry>> h_ovf_by_e;
    std::vector<OvfChunk>              h_ovf_chunks;
    std::vector<::ge::ChainOpSpec>     h_ovf_ops;
    std::vector<uint32_t>              h_tm_counts;
    std::vector<TightMRoutedItem>      h_tm_routed;
    std::vector<uint32_t>              h_tm_write_cur;
    std::vector<int32_t>               h_tm_bkt_exp;
    std::vector<TightMRescaleRun>      h_tm_rs_runs;
    using TmTile = ExpertTile<std::vector<::ge::TpcLaunchParams>>;
    std::vector<TmTile>                h_tm_tiles;  // single tile path: one phase's tiles (core job_program.hpp)
    struct PooledTpcVecs {
        std::vector<::ge::BlockTpcTensor> tensors;
        std::vector<uint32_t>             srfs;
    };
    std::vector<::ge::ChainOpSpec>     h_tm_ops;
    std::vector<PooledTpcVecs>         h_tm_tpc_pool;
    std::vector<uint32_t>         h_tm_hot_gis;
    std::vector<HotFp8ExpertSlot> h_tm_hot_slots;
    std::vector<uint32_t>         h_tm_cold_gis;
    TightMPackPlan                     h_tm_plan{};

    static CompactMmeFootprint compute_compact_mme_footprint(const ::ge::MmeDescriptorTemplate& tmpl) noexcept {
        return ::banz::mme_job_range(tmpl);
    }

    static void stamp_compact_mme_footprint_fast(::ge::ChainOpSpec& cop, const CompactMmeFootprint& fp) noexcept {
        ::banz::stamp_mme_job_range(cop, fp);
    }

    // Recycle TPC `tensors`/`srfs` heap buffers from `ops` back into a lightweight 48B pool
    // (7.5x smaller than moving 360B ChainOpSpec objects -> stays L1d-resident with zero per-layer mallocs).
    static void recycle_tm_ops(std::vector<::ge::ChainOpSpec>& ops,
                               std::vector<PooledTpcVecs>& tpc_pool) noexcept {
        if (ops.empty()) return;
        const size_t pool_cap = tpc_pool.capacity();
        for (::ge::ChainOpSpec& op : ops) {
            if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.tensors.capacity() > 0u &&
                tpc_pool.size() < pool_cap) {
                tpc_pool.push_back(PooledTpcVecs{std::move(op.tpc.tensors), std::move(op.tpc.srfs)});
            }
        }
        ops.clear();
    }

    static ::ge::ChainOpSpec& alloc_tpc_slot(std::vector<::ge::ChainOpSpec>& ops,
                                             std::vector<PooledTpcVecs>& tpc_pool) {
        ops.emplace_back();
        ::ge::ChainOpSpec& cop = ops.back();
        cop.engine_group       = ::ge::kScalGroupTpc;
        if (!tpc_pool.empty()) {
            PooledTpcVecs& pv = tpc_pool.back();
            cop.tpc.tensors   = std::move(pv.tensors);
            cop.tpc.srfs      = std::move(pv.srfs);
            tpc_pool.pop_back();
            return cop;
        }
        cop.tpc.tensors.reserve(10u);
        cop.tpc.srfs.reserve(14u);
        return cop;
    }

    static void copy_tpc_params_into(::ge::TpcLaunchParams& dst, const ::ge::TpcLaunchParams& src) {
        static_assert(std::is_trivially_copyable_v<::ge::BlockTpcTensor>,
                      "BlockTpcTensor must be trivially copyable for fast memcpy");
        dst.kernel_text_hbm_va      = src.kernel_text_hbm_va;
        const size_t nt = src.tensors.size();
        if (nt > 0u) {
            if (dst.tensors.capacity() < nt) dst.tensors.reserve(std::max<size_t>(nt, 10u));
            dst.tensors.resize(nt);
            std::memcpy(dst.tensors.data(), src.tensors.data(), nt * sizeof(::ge::BlockTpcTensor));
        } else {
            dst.tensors.clear();
        }
        const size_t ns = src.srfs.size();
        if (ns > 0u) {
            if (dst.srfs.capacity() < ns) dst.srfs.reserve(std::max<size_t>(ns, 14u));
            dst.srfs.resize(ns);
            std::memcpy(dst.srfs.data(), src.srfs.data(), ns * sizeof(uint32_t));
        } else {
            dst.srfs.clear();
        }
        std::memcpy(dst.base_cord, src.base_cord, sizeof(dst.base_cord));
        std::memcpy(dst.grid_size, src.grid_size, sizeof(dst.grid_size));
        std::memcpy(dst.box_size,  src.box_size,  sizeof(dst.box_size));
        dst.small_vlm               = src.small_vlm;
        dst.wr_rate_limit_rst_token = src.wr_rate_limit_rst_token;
        dst.rd_rate_limit_rst_token = src.rd_rate_limit_rst_token;
        dst.code_hash               = src.code_hash;
    }

    static void patch_tpc_sram_dst_inplace(::ge::TpcLaunchParams& p, uint64_t orig_va, uint64_t new_va) noexcept {
        if (new_va == 0ULL || orig_va == 0ULL || new_va == orig_va) return;
        for (::ge::BlockTpcTensor& bt : p.tensors) {
            if (tpc_tensor_va(bt) == orig_va) {
                bt.base_addr_low  = static_cast<uint32_t>(new_va & 0xFFFFFFFFULL);
                bt.base_addr_high = static_cast<uint32_t>(new_va >> 32u);
            }
        }
    }

    ::banz_moe_mme::MoeOpsKernel gather_ops_kernel() const noexcept {
        return ::banz_moe_mme::MoeOpsKernel{gather_va, gather_hash, gather_small_vlm};
    }

    // Byte gather of the active rows (`banz_moe_mme_ops_bf16.o` Mode 0, flags 4: no scales), one row a box.
    void fill_gather_params_into(::ge::TpcLaunchParams& p, uint64_t x_in_va, uint32_t rows, uint64_t tok_va,
                                 uint64_t x_bkt_va, uint64_t dummy_sc_va, uint32_t hidden, uint32_t m_tot) const {
        const uint32_t k_bytes = hidden * 2u;
        const uint32_t tpcs    = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
        const uint32_t box0    = std::max(1u, (m_tot + tpcs - 1u) / tpcs);
        const ::ge::BlockTpcTensor dummy = ::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u);
        ::banz_moe_mme::fill_moe_ops_params_into(
            p, gather_ops_kernel(),
            {::ge::make_tpc_tensor_2d(x_in_va, ::ge::kTpcDtUint8, k_bytes, rows),
             ::ge::make_tpc_tensor_2d(tok_va, ::ge::kTpcDtInt32, m_tot, 1u), dummy,
             ::ge::make_tpc_tensor_2d(x_bkt_va, ::ge::kTpcDtUint8, k_bytes, m_tot), dummy, dummy},
            {0u, k_bytes, m_tot, 0u, 4u, 0u}, {m_tot, 1u, 1u}, {box0, 1u, 1u});
    }

    // Fused Phase-1 BF16 gather + exact per-row FP8_143 dynamic quant via `banz_moe_mme_ops_bf16.o` Mode 7.
    void fill_fused_gather_f8_params_into(::ge::TpcLaunchParams& p, uint64_t x_in_va, uint32_t rows, uint64_t tok_va,
                                          uint64_t x_f8_va, uint64_t x_rs_va, uint64_t dummy_sc_va,
                                          uint32_t hidden, uint32_t m_tot,
                                          bool skip_inv_store = false,
                                          bool enable_blk8_cyclic = false,
                                          uint32_t alloc_tpcs = banz::kG2DefaultTpcCores) const {
        const uint32_t eff_tpcs = std::max(1u, alloc_tpcs);
        const bool use_blk8_cyclic = enable_blk8_cyclic && eff_tpcs >= 2u && m_tot >= eff_tpcs * 8u;
        const uint32_t tpcs = use_blk8_cyclic ? eff_tpcs : std::min(std::max(1u, m_tot), eff_tpcs);
        const uint32_t box0 = use_blk8_cyclic ? 1u : std::max(1u, (m_tot + tpcs - 1u) / tpcs);
        const uint32_t flags = (skip_inv_store ? 8u : 0u) | (use_blk8_cyclic ? 16u : 0u);
        const ::ge::BlockTpcTensor dummy = ::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u);
        ::banz_moe_mme::fill_moe_ops_params_into(
            p, gather_ops_kernel(),
            {::ge::make_tpc_tensor_2d(x_in_va, ::ge::kTpcDtBf16, hidden, rows),
             ::ge::make_tpc_tensor_2d(tok_va, ::ge::kTpcDtInt32, m_tot, 1u), dummy,
             ::ge::make_tpc_tensor_2d(x_f8_va, ::ge::kTpcDtUint8, hidden, m_tot),
             ::ge::make_tpc_tensor_2d(x_rs_va, ::ge::kTpcDtFp32, m_tot, 1u), dummy},
            {7u, hidden, m_tot, use_blk8_cyclic ? tpcs : 0u, flags, 0u},
            {use_blk8_cyclic ? tpcs : m_tot, 1u, 1u}, {box0, 1u, 1u});
    }

    static void fill_swiglu_params_into(::ge::TpcLaunchParams& p, uint64_t swiglu_va, uint64_t swiglu_hash,
                                        bool swiglu_small_vlm, uint64_t gu_va, uint64_t w_va,
                                        uint64_t act_va, uint32_t inter, uint32_t m_tot) {
        const uint32_t g0 = (inter + 127u) / 128u;
        const uint32_t d1 = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
        const uint32_t d0 = std::max(1u, banz::kG2DefaultTpcCores / d1);
        ::banz::core::chain::put_kernel(p, swiglu_va, swiglu_hash, swiglu_small_vlm);
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        for (int i = 0; i < 5; ++i) {
            p.base_cord[i] = 0u;
            p.grid_size[i] = 1u;
            p.box_size[i]  = 1u;
        }
        ::banz::core::chain::put_grid(p, {g0, m_tot}, {std::max(1u, (g0 + d0 - 1u) / d0),
                                         std::max(1u, (m_tot + d1 - 1u) / d1)});
        p.tensors.clear();
        if (p.tensors.capacity() < 3u) p.tensors.reserve(3u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(gu_va, ::ge::kTpcDtBf16, 2u * inter, m_tot));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(w_va, ::ge::kTpcDtFp32, m_tot, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(act_va, ::ge::kTpcDtBf16, inter, m_tot));
        uint32_t limit_bits = 0u;
        const float limit = 10.0f;
        std::memcpy(&limit_bits, &limit, sizeof(limit_bits));
        p.srfs.clear();
        if (p.srfs.capacity() < 2u) p.srfs.reserve(2u);
        p.srfs.push_back(limit_bits);
        p.srfs.push_back(1u);
    }

    static void fill_bf16_to_f8_quant_params_into(::ge::TpcLaunchParams& p, uint64_t kernel_va, uint64_t code_hash,
                                                  bool small_vlm, uint64_t in_bf16_va, uint64_t out_f8_va,
                                                  uint64_t row_scale_va, uint64_t dummy_col_va,
                                                  uint32_t k_dim, uint32_t rows) {
        const uint32_t box0 = std::max(1u, (rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
        ::banz::core::chain::put_kernel(p, kernel_va, code_hash, small_vlm);
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        for (int i = 0; i < 5; ++i) {
            p.base_cord[i] = 0u;
            p.grid_size[i] = 1u;
            p.box_size[i]  = 1u;
        }
        p.grid_size[0] = rows;
        p.box_size[0]  = box0;
        p.tensors.clear();
        if (p.tensors.capacity() < 4u) p.tensors.reserve(4u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(in_bf16_va, ::ge::kTpcDtBf16, k_dim, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(out_f8_va, ::ge::kTpcDtFp8_143, k_dim, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_col_va, ::ge::kTpcDtFp32, 1u, 1u));
        p.srfs.clear();
        if (p.srfs.capacity() < 3u) p.srfs.reserve(3u);
        p.srfs.push_back(0u);
        p.srfs.push_back(rows);
        p.srfs.push_back(k_dim);
    }

    static void fill_f8_post_mme_rescale_params_into(::ge::TpcLaunchParams& p, uint64_t kernel_va, uint64_t code_hash,
                                                     bool small_vlm, uint64_t in_va, uint64_t out_va,
                                                     uint64_t row_scale_va, uint64_t col_scale_va,
                                                     uint32_t n_dim, uint32_t rows, uint32_t alloc_tpcs,
                                                     bool f32_in = false) {
        const uint32_t n_chunks = (n_dim + 127u) / 128u;
        uint32_t box0 = 1u;
        uint32_t box1 = 1u;
        choose_tpc_2d_box(n_chunks, rows, std::max(1u, alloc_tpcs), box0, box1);
        ::banz::core::chain::put_kernel(p, kernel_va, code_hash, small_vlm);
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        for (int i = 0; i < 5; ++i) {
            p.base_cord[i] = 0u;
            p.grid_size[i] = 1u;
            p.box_size[i]  = 1u;
        }
        ::banz::core::chain::put_grid(p, {n_chunks, rows}, {box0, box1});
        p.tensors.clear();
        if (p.tensors.capacity() < 4u) p.tensors.reserve(4u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(in_va, f32_in ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16, n_dim, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(out_va, ::ge::kTpcDtBf16, n_dim, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(col_scale_va, ::ge::kTpcDtFp32, n_dim, 1u));
        p.srfs.clear();
        if (p.srfs.capacity() < 3u) p.srfs.reserve(3u);
        p.srfs.push_back(f32_in ? 2u : 1u);
        p.srfs.push_back(rows);
        p.srfs.push_back(n_dim);
    }

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    static void stamp_compact_mme_footprint(::ge::ChainOpSpec& cop) noexcept {
        ::banz::stamp_mme_job_range_of(cop);
    }

    static bool ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) noexcept {
        return a0 < b1 && b0 < a1;
    }

    static bool parse_tile_index(const std::string& op_name, uint32_t& out) noexcept {
        const size_t pos = op_name.rfind("/t");
        if (pos == std::string::npos || pos + 2u >= op_name.size()) return false;
        const char* s = op_name.c_str() + pos + 2u;
        if (*s < '0' || *s > '9') return false;
        char* end = nullptr;
        const unsigned long v = std::strtoul(s, &end, 10);
        if (end == s || *end != '\0' || v > 0xFFFFFFFFul) return false;
        out = static_cast<uint32_t>(v);
        return true;
    }

    static bool parse_expand_tile_index(const std::string& op_name, uint32_t& out) noexcept {
        const size_t pos = op_name.rfind("/x");
        if (pos == std::string::npos || pos + 2u >= op_name.size()) return false;
        const char* s = op_name.c_str() + pos + 2u;
        if (*s < '0' || *s > '9') return false;
        char* end = nullptr;
        const unsigned long v = std::strtoul(s, &end, 10);
        if (end == s || (*end != '.' && *end != '\0') || v > 0xFFFFFFFFul) return false;
        out = static_cast<uint32_t>(v);
        return true;
    }

    static bool is_routed_skip_op(const std::string& name) noexcept {
        return name == "moe_slots" || name == "moe_act" ||
               op_has_prefix(name, expert_kernel_names().up_op_prefix) || op_has_prefix(name, expert_kernel_names().down_op_prefix);
    }

    static ::ge::ChainBuildOptions default_chain_opts() noexcept { return ::banz::core::chain::step_chain_opts(); }

    static ::ge::ChainBarrierMode pipe_barrier(TilePipe pipe_in, uint8_t bank, uint8_t prev_group,
                                               ::ge::ChainBarrierMode lead_wait, bool& same_group) noexcept {
        const bool piped = pipe_in != TilePipe::kOff && bank != 0u && prev_group != 0xFFu;
        const TilePipe pipe = piped ? pipe_in : TilePipe::kOff;
        same_group = false;
        switch (pipe) {
        case TilePipe::kExpandLead:
            return ::ge::ChainBarrierMode::kWaitMme;
        case TilePipe::kExpandSibling:
            same_group = true;
            return lead_wait;
        case TilePipe::kMmeSibling:
            same_group = true;
            return ::ge::ChainBarrierMode::kWaitTpc;
        case TilePipe::kMmeLead:
            return ::ge::ChainBarrierMode::kWaitTpc;
        default:
            break;
        }
        if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
        if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
        return ::ge::ChainBarrierMode::kNone;
    }

    // Writes a chain in turns: a launch waits for the turn before it, or runs beside the launch before it.
    class TurnRows {
    public:
        using Wait = ::ge::ChainBarrierMode;
        explicit TurnRows(std::vector<::ge::ChainOpSpec>& ops) noexcept : ops_(ops) {}

        // A launch made for this row is moved into it, a kept one copied: the overflow chain is written in every step.
        template <typename Launch>
        void tpc(Launch&& params, Wait w, bool beside, int32_t explicit_tpc = -1) {
            ::ge::ChainOpSpec& cop = add(::ge::kScalGroupTpc, w == Wait::kWaitMme && !seen_mme_ ? Wait::kNone : w, beside);
            if (explicit_tpc >= 0) {
                cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpExplicitTpcStart);
                cop.tpc_start_engine = static_cast<uint8_t>(explicit_tpc);
            }
            cop.tpc = std::forward<Launch>(params);
        }
        void mme(const ::ge::MmeDescriptorTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c, Wait w, bool beside) {
            ::ge::ChainOpSpec& cop = add(::ge::kScalGroupMme, w, beside);
            cop.mme_tmpl   = &tmpl;
            cop.mme_addr_a = a;
            cop.mme_addr_b = b;
            cop.mme_addr_c = c;
            stamp_compact_mme_footprint(cop);
            seen_mme_ = true;
        }
        // The turn a tile's place in the ping-pong gives; without one, the launch waits for the turn before it.
        template <typename Launch>
        void tpc(Launch&& params, TilePipe pipe = TilePipe::kOff, uint8_t bank = 0u) {
            bool beside = false;
            const Wait w = pipe_barrier(pipe, bank, prev_group_, group_wait_, beside);
            tpc(std::forward<Launch>(params), w, beside);
        }
        void mme(const ::ge::MmeDescriptorTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c, TilePipe pipe, uint8_t bank) {
            bool beside = false;
            const Wait w = pipe_barrier(pipe, bank, prev_group_, group_wait_, beside);
            mme(tmpl, a, b, c, w, beside);
        }
        Wait after_last() const noexcept {
            bool beside = false;
            return pipe_barrier(TilePipe::kOff, 0u, prev_group_, group_wait_, beside);
        }

    private:
        ::ge::ChainOpSpec& add(uint8_t group, Wait w, bool beside) {
            ::ge::ChainOpSpec& cop = ops_.emplace_back();
            cop.engine_group = group;
            cop.wait_before  = w;
            if (beside) {
                cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
            } else {
                group_wait_ = w;
            }
            prev_group_ = group;
            return cop;
        }

        std::vector<::ge::ChainOpSpec>& ops_;
        uint8_t                         prev_group_ = 0xFFu;
        bool                            seen_mme_   = false;
        Wait                            group_wait_ = Wait::kNone;
    };

    // The matrix jobs of one side of the fixed chain: tiles, their unpack launches and weight banks, and templates.
    struct FixedPhase {
        uint32_t                                               n_tiles;
        const std::vector<std::vector<::ge::TpcLaunchParams>>& expands;
        const std::vector<uint64_t>&                           bank_vas;
        const ::ge::MmeDescriptorTemplate&                     e0;
        const ::ge::MmeDescriptorTemplate&                     e1;
        const ::ge::MmeDescriptorTemplate&                     both;       // One tile over both engines
        uint64_t                                               tile_bytes; // Of an FP8 tile; 0: two slots only
    };

    // Two tiles at a time, one an engine. With room for four tiles the next pair unpacks into the other half of the
    // banks while this one multiplies. Returns whether it did.
    static bool dual_phase(TurnRows& r, const FixedPhase& ph, const auto& a_of, const auto& c_of) {
        using Wait = TurnRows::Wait;
        const uint64_t b0 = ph.bank_vas[0], b1 = ph.bank_vas[1];
        const uint32_t n_pairs = ph.n_tiles / 2u;
        const bool quad = ph.tile_bytes != 0ULL && n_pairs >= 2u && (b0 < b1 ? b1 - b0 : b0 - b1) >= 2ULL * ph.tile_bytes;
        const auto half   = [&](uint32_t pair) { return quad && (pair & 1u) != 0u ? ph.tile_bytes : 0ULL; };
        const auto unpack = [&](uint32_t ti, uint64_t slot, Wait w, bool beside) {
            for (const ::ge::TpcLaunchParams& x : ph.expands[ti]) {
                r.tpc(remap_tpc_sram_dst(x, ph.bank_vas[ti], slot), w, beside);
                beside = true;
            }
        };
        const auto unpack_pair = [&](uint32_t pair, Wait w) {
            unpack(2u * pair, b0 + half(pair), w, false);
            unpack(2u * pair + 1u, b1 + half(pair), w, true);
        };
        for (uint32_t p = 0u; p < n_pairs; ++p) {
            const uint32_t t0    = 2u * p;
            const bool     ahead = quad && p + 1u < n_pairs;
            if (p == 0u || !quad) unpack_pair(p, p == 0u ? r.after_last() : Wait::kWaitMme);
            if (ahead) unpack_pair(p + 1u, p == 0u ? Wait::kNone : Wait::kWaitMme);
            r.mme(ph.e0, a_of(t0), b0 + half(p), c_of(t0), Wait::kWaitTpc, ahead);
            r.mme(ph.e1, a_of(t0 + 1u), b1 + half(p), c_of(t0 + 1u), Wait::kWaitTpc, true);
        }
        if ((ph.n_tiles & 1u) != 0u) {
            const uint32_t tl = ph.n_tiles - 1u;
            unpack(tl, b0, Wait::kWaitMme, false);
            r.mme(ph.both, a_of(tl), b0, c_of(tl), Wait::kWaitTpc, false);
        }
        return quad;
    }

    // One tile at a time over both engines, in the order and the turns of the step's own records.
    static bool recorded_phase(TurnRows& r, const FixedPhase& ph, const std::vector<const OpDispatchRecord*>& recs,
                               const auto& a_of, const auto& c_of) {
        std::vector<size_t> next(ph.n_tiles, 0u);
        for (const OpDispatchRecord* rec : recs) {
            uint32_t ti = 0u;
            if (rec->op_kind == StepOpKind::TPC) {
                if (!parse_expand_tile_index(rec->op_name, ti) || ti >= ph.n_tiles || next[ti] >= ph.expands[ti].size()) return false;
                r.tpc(ph.expands[ti][next[ti]++], rec->tile_pipe, rec->tile_bank);
            } else if (rec->op_kind == StepOpKind::MME) {
                if (!parse_tile_index(rec->op_name, ti) || ti >= ph.n_tiles) return false;
                r.mme(ph.both, a_of(ti), ph.bank_vas[ti], c_of(ti), rec->tile_pipe, rec->tile_bank);
            }
        }
        return true;
    }

    static bool copy_d2h(::ge::DirectScalCard& dev, uint64_t src_va, void* dst, size_t bytes, std::string* err) {
        return ::banz::core::chain::copy_d2h(dev, src_va, dst, bytes, err);
    }
    static bool copy_h2d(::ge::DirectScalCard& dev, uint64_t dst_va, const void* src, size_t bytes, std::string* err) {
        return ::banz::core::chain::copy_h2d(dev, dst_va, src, bytes, err);
    }

    ::ge::TpcLaunchParams make_gather_params(uint64_t x_in_va, uint32_t rows, uint64_t tok_va, uint64_t x_bkt_va,
                                             uint64_t dummy_sc_va, uint32_t hidden, uint32_t m_tot) const {
        ::ge::TpcLaunchParams p{};
        fill_gather_params_into(p, x_in_va, rows, tok_va, x_bkt_va, dummy_sc_va, hidden, m_tot);
        return p;
    }

    static ::ge::TpcLaunchParams make_swiglu_params(const ::ge::TpcKernelSlot& slot, uint64_t gu_va, uint64_t w_va,
                                                    uint64_t act_va, uint32_t inter, uint32_t m_tot) {
        const uint32_t g0 = (inter + 127u) / 128u;
        const uint32_t d1 = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
        const uint32_t d0 = std::max(1u, banz::kG2DefaultTpcCores / d1);
        ::ge::TpcLaunchParams p{};
        ::banz::core::use_kernel(slot, p);
        ::banz::core::chain::put_grid(p, {g0, m_tot}, {std::max(1u, (g0 + d0 - 1u) / d0),
                                         std::max(1u, (m_tot + d1 - 1u) / d1)});
        p.tensors = {
            ::ge::make_tpc_tensor_2d(gu_va, ::ge::kTpcDtBf16, 2u * inter, m_tot),
            ::ge::make_tpc_tensor_2d(w_va, ::ge::kTpcDtFp32, m_tot, 1u),
            ::ge::make_tpc_tensor_2d(act_va, ::ge::kTpcDtBf16, inter, m_tot),
        };
        uint32_t limit_bits = 0u;
        const float limit = 10.0f;
        std::memcpy(&limit_bits, &limit, sizeof(limit_bits));
        p.srfs = {limit_bits, 1u};
        return p;
    }

    bool ensure_gather_kernel(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir,
                              std::string* err) {
        if (gather_va != 0ULL) return true;
        if (gather_tried) return false;
        gather_tried = true;
        // BANZ_DSV41_CM_SLUT_LU=1: the K-permuted build of this ELF, own copy (the registry's is natural order).
        const bool lu = cm_slut_lu_on();
        const ::ge::TpcKernelSlot* slot = lu ? nullptr : d.executor().tpc_registry().find("banz_moe_mme_ops_bf16");
        if (slot != nullptr) {
            gather_borrowed  = true;
            ::banz::core::use_kernel(*slot, {gather_va, gather_hash, gather_small_vlm});
            return true;
        }
        std::string load_err;
        if (!load_roce_kernel_file(dev, elfs_dir, lu ? kCmSlutLuGatherFile : kCompactMoeGatherFile, gather_kernel,
                                   load_err)) {
            if (err != nullptr) *err = "compact_moe: " + load_err;
            return false;
        }
        gather_borrowed  = false;
        gather_va        = gather_kernel.dev_va();
        gather_hash      = gather_kernel.code_hash;
        gather_small_vlm = gather_kernel.small_vlm;
        gather_is_kperm  = lu;
        return true;
    }

    // Loads the fused mid body ELF chosen by BANZ_DSV41_CM_MID_AHEAD once (TPC_DIR); if it does not load, warns
    // and the live kernel keeps running the fused mid.
    void ensure_mid_kernel(::ge::DirectScalCard& dev, const std::string& elfs_dir, uint32_t rank) {
        const char* file = cm_slut_lu_on() ? cm_slut_lu_mid_file(cm_mid_body()) : cm_mid_kernel_file(cm_mid_body());
        if (file == nullptr || mid_tried) return;
        mid_tried = true;
        std::string load_err;
        if (!load_roce_kernel_file(dev, elfs_dir, file, mid_kernel, load_err)) {
            std::fprintf(stderr, "[WARN] cm_mid_ahead: %s did not load (%s); the live mid kernel runs\n",
                         file, load_err.c_str());
            return;
        }
        mid_ref      = CmMidKernelRef{mid_kernel.dev_va(), mid_kernel.code_hash, mid_kernel.small_vlm};
        mid_is_kperm = cm_slut_lu_on();
        if (rank == 0u) std::fprintf(stderr, "[INFO] cm_mid_ahead: fused mid runs %s\n", file);
    }

    static chain::RouteBucketCode code_of(const RoceFp32Kernel& k) noexcept { return {k.dev_va(), k.code_hash, k.small_vlm}; }

    // BANZ_CORE_MOE_ONCARD_ROUTE=1: the two kernels that place the routed rows on the card, once; with them the hot set
    // keeps what the steps reuse (hot_decode.hpp). Without one of their files or the memory between them nothing changes
    // but the one warning.
    void ensure_oncard_route(::ge::DirectScalCard& dev, const std::string& elfs_dir) {
        if (!moe_oncard_route_on()) return;
        oncard_route.ensure(oncard_card.on(dev), [&](chain::RouteBucketCode& code, std::string& why) {
            const bool loaded = load_roce_kernel_file(dev, elfs_dir, kRoute24CountFile, oncard_count_kernel, why) &&
                                load_roce_kernel_file(dev, elfs_dir, kRoute24PackFile, oncard_pack_kernel, why) &&
                                oncard_card.open(code_of(oncard_count_kernel), code_of(oncard_pack_kernel), why);
            if (!loaded) return free_oncard_kernels(dev), false;
            code = code_of(oncard_count_kernel);
            std::fprintf(stderr, "[INFO] moe_oncard_route: card %u runs %s (%zu B) and %s (%zu B)\n", dev.module_id(),
                         kRoute24CountFile, static_cast<size_t>(oncard_count_kernel.raw_size), kRoute24PackFile,
                         static_cast<size_t>(oncard_pack_kernel.raw_size));
            return true;
        });
        hot_fp8_cache.set_retention(oncard_route.ready());
    }
    void free_oncard_kernels(::ge::DirectScalCard& dev) noexcept {
        for (RoceFp32Kernel* k : {&oncard_count_kernel, &oncard_pack_kernel}) {
            if (k->text_alloc.valid() && dev.is_open()) dev.free_hbm(k->text_alloc);
            *k = RoceFp32Kernel{};
        }
    }

    // Heights of a layer's rows: 4 row runs only where the bucket is small.
    static bool small_heights(const CompactMoeLayerPlan& lp, uint32_t rows, bool chunks) noexcept {
        return !chunks && ((compact_moe_small_m8_on() && rows <= 96u) || (lp.m_exp >= rows));
    }
    static uint8_t tight_heights(const CompactMoePlanIndex& pi, bool small) noexcept {
        return small ? pi.tight_m_mask : static_cast<uint8_t>(pi.tight_m_mask & kTightMNoM4Mask);
    }

    static bool async_main_chain_on() noexcept {
        static const bool on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_COMPACT_MOE_ASYNC");
        return on;
    }

    // Whether the card places the rows of this step's layers; then the caller launches it behind each layer's route
    // (launch_oncard_route) in place of waiting for the route.
    bool oncard_route_takes(::ge::DirectScalCard& dev, const CompactMoePlanIndex& pi) {
        if (!oncard_route.ready()) return false;
        OncardRouteStep s;
        s.tight         = pi.tight_m_ready && compact_moe_tight_m_on(pi.rows);
        s.async_chain   = async_main_chain_on() && dev.has_async_chain();
        s.second_copies = eplb_bank.is_registered() || eplb_router.holders_on();
        s.stage1_images = patched_stage1_mode() != 0u;
        s.observed      = routes_observed();
        s.bucket_rows   = pi.rows;
        return oncard_route_blocker(s) == nullptr;
    }

    // Sends the kernel behind the route of layer `lid`, `rows` of the bucket in use. When it was not sent, run_layer
    // reads the picks as before.
    void launch_oncard_route(::ge::DirectScalCard& dev, const CompactMoePlanIndex& pi, int32_t lid, uint32_t rows) {
        const auto it = pi.layers.find(lid);
        if (it == pi.layers.end()) return;
        const CompactMoeLayerPlan& lp = it->second;
        chain::RouteBucketAsk a;
        a.ids_va      = lp.topk_ids_va;
        a.w_va        = lp.topk_w_va;
        a.tok_va      = lp.bkt_tok_va;
        a.rw_va       = lp.route_w_va;
        a.exp_va      = lp.ovf_tok_va;
        a.row_va      = lp.slot_row_va;
        a.bucket_rows = lp.rows;
        a.rows        = std::min(rows, lp.rows);
        a.top_k       = lp.top_k;
        a.n_local     = lp.n_local;
        a.rank        = pi.owner.rank;
        a.world       = pi.owner.world;
        a.cap         = lp.cap;
        a.heights     = tight_heights(pi, small_heights(lp, lp.rows, false));
        (void)oncard_route.launch(oncard_card.on(dev), lid, a, default_chain_opts());
    }

    // BANZ_DSV41_CM_SLUT_LU=1, at start: the first piece of this instance that is not the K-permuted set, as a
    // refusal naming it; empty when all of it is. Bucket plans do not exist yet then; slut_lu_admit checks each one
    // as plan_for builds it.
    std::string slut_lu_check(const std::string& who) const {
        CmSlutLuLoaded s{};
        s.unpack_lu      = fp8_scales.unpack_is_slut_lu;
        s.unpack_lu_va   = fp8_scales.slut_lu_va;
        s.unpack_va_used = fp8_scales.unpack_va;
        s.row_kperm      = fp8_scales.row_is_kperm;
        s.gather_kperm   = gather_is_kperm && gather_va != 0ULL;
        s.mid_needed     = cm_mid_kernel_file(cm_mid_body()) != nullptr;
        s.mid_kperm      = mid_is_kperm && mid_ref.va != 0ULL;
        s.external_hot   = hot_fp8_cache.using_external();
        return cm_slut_lu_mixed(s, who);
    }

    // The SLUT_LU switch on, once per plan as plan_for builds it (a row bucket's first step, a rebuild after a
    // scratch grow), never per step: a usable FP8 plan holding a weight launch the SLUT_LU unpack does not take hot
    // (it would write FP8 NaN) is not used, so its rows take the expert path without SLUT_LU (natural order, a
    // correct answer) and the server keeps running. Counted in slut_lu_refused_plans; the first refusal is logged.
    bool slut_lu_admit(CompactMoePlanIndex& pi, uint32_t rank) {
        if (!pi.usable || !pi.use_fp8) return true;
        const std::string why = slut_lu_plan_error(pi, "CompactMoE rows " + std::to_string(pi.rows));
        if (why.empty()) return true;
        pi.usable = false;
        if (slut_lu_refused_plans++ == 0u) {
            slut_lu_first_refusal = why;
            std::fprintf(stderr,
                         "[WARN] cm_slut_lu: rank %u refused a plan (%s); its rows run without SLUT_LU, later "
                         "refusals are counted only\n",
                         rank, why.c_str());
        }
        return false;
    }

    std::string slut_lu_plan_error(const CompactMoePlanIndex& pi, const std::string& who) const {
        std::string why;
        for (const auto& [lid, lp] : pi.layers) {
            if (!cm_slut_lu_geometry_ok(lp.hidden, lp.inter, &why)) return who + " L" + std::to_string(lid) + ": " + why;
            for_each_unpack_launch(lp, [&](const ::ge::TpcLaunchParams& p) {
                if (why.empty() && p.kernel_text_hbm_va == fp8_scales.unpack_va && !cm_slut_lu_launch_ok(p, &why)) {
                    why = who + " L" + std::to_string(lid) + ": " + why;
                }
            });
            if (!why.empty()) return why;
        }
        return why;
    }

    // Kernel of the fused mid launches (mode 6): the body ELF when loaded, else the live gather ELF.
    CmMidKernelRef fused_mid_kernel() const noexcept {
        return pick_fused_mid_kernel(CmMidKernelRef{gather_va, gather_hash, gather_small_vlm}, mid_ref);
    }

    bool ensure_fp8_act_scratch(::ge::DirectScalCard& dev, uint64_t need_bytes,
                                const CompactMoePlanIndex* keep_pi, std::string* err) {
        const uint64_t aligned = detail::align_up_256(need_bytes);
        if (fp8_act_alloc.valid() && fp8_act_bytes >= aligned) return true;
        if (fp8_act_alloc.valid() && dev.is_open()) {
            // Invalidate any other cached FP8 plan that baked the previous scratch VA.
            for (auto& kv : plans) {
                if (&kv.second != keep_pi && kv.second.use_fp8) {
                    free_plan_chains(dev, kv.second);
                    kv.second.attempted = false;
                }
            }
            dev.free_hbm(fp8_act_alloc);
        }
        fp8_act_alloc = dev.alloc_hbm(aligned, err);
        if (!fp8_act_alloc.valid()) {
            fp8_act_bytes = 0ULL;
            return false;
        }
        fp8_act_bytes = aligned;
        return true;
    }

    // Shared HBM scratch fallback used only when a small-row bucket's moe_gu tail is too small
    // to host x_bkt + metadata scratch (e.g. rows=24 at M_exp=8: ~9.65 MiB; 0 B allocated for rows >= 32).
    bool ensure_tail_scratch(::ge::DirectScalCard& dev, uint64_t need_bytes,
                             const CompactMoePlanIndex* keep_pi, std::string* err) {
        const uint64_t aligned = detail::align_up_256(need_bytes);
        if (tail_scratch_alloc.valid() && tail_scratch_bytes >= aligned) return true;
        if (tail_scratch_alloc.valid() && dev.is_open()) {
            for (auto& kv : plans) {
                if (&kv.second != keep_pi && kv.second.uses_tail_scratch) {
                    free_plan_chains(dev, kv.second);
                    kv.second.attempted = false;
                }
            }
            dev.free_hbm(tail_scratch_alloc);
        }
        tail_scratch_alloc = dev.alloc_hbm(aligned, err);
        if (!tail_scratch_alloc.valid()) {
            tail_scratch_bytes = 0ULL;
            return false;
        }
        tail_scratch_bytes = aligned;
        return true;
    }

    // How the fixed chain walks the up and the down matrices: a pair of tiles at a time on one engine each, or as recorded.
    struct FixedWalk {
        const std::vector<const OpDispatchRecord*>* up   = nullptr;  // Set: one tile at a time in this order
        const std::vector<const OpDispatchRecord*>* down = nullptr;
        bool quad_up = false, quad_down = false;                     // Out: the walk used four tile slots
    };

    // Gathers the picked rows into the layer's fixed buckets, as FP8 when the matrix jobs read FP8.
    void fixed_gather(TurnRows& r, const CompactMoePlanIndex& pi, const CompactMoeLayerPlan& lp) const {
        if (pi.use_fp8 && compact_moe_fused_gather_f8_on() && gather_va != 0ULL && (lp.hidden & 255u) == 0u && lp.hidden <= 6144u) {
            ::ge::TpcLaunchParams fg_p{};
            fill_fused_gather_f8_params_into(fg_p, lp.ffn_in_q8_va, lp.rows, lp.bkt_tok_va,
                                             lp.x_f8_va, lp.x_row_scale_va, lp.dummy_sc_va, lp.hidden, lp.cap);
            r.tpc(fg_p);
            return;
        }
        r.tpc(make_gather_params(lp.ffn_in_q8_va, lp.rows, lp.bkt_tok_va, lp.x_bkt_va, lp.dummy_sc_va, lp.hidden, lp.cap));
        if (pi.use_fp8) r.tpc(row_quant_params(lp.x_bkt_va, lp.x_f8_va, lp.x_row_scale_va, lp.dummy_sc_va, lp.hidden, lp.cap));
    }
    ::ge::TpcLaunchParams row_quant_params(uint64_t in_va, uint64_t f8_va, uint64_t scale_va, uint64_t dummy_va,
                                           uint32_t width, uint32_t rows) const {
        return make_bf16_to_f8_quant_params(fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm, in_va, f8_va,
                                            scale_va, dummy_va, width, rows);
    }
    // Every expert's rows times its columns' scales, in place, one launch for all experts.
    ::ge::TpcLaunchParams expert_rescale_params(const CompactMoeLayerPlan& lp, uint64_t io_va, uint64_t row_scale_va,
                                                uint64_t col_scale_va, uint64_t col_stride, uint32_t width) const {
        return make_f8_post_mme_rescale_batched_params(fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm, io_va,
                                                       io_va, row_scale_va, col_scale_va,
                                                       static_cast<uint32_t>(col_stride / sizeof(float)), width, lp.m_exp,
                                                       lp.n_local, false);
    }

    // Up rescale, SwiGLU with the route weight and the FP8 rows of the down matrices: one pass, or a launch each.
    void fixed_middle(TurnRows& r, const CompactMoePlanIndex& pi, const CompactMoeLayerPlan& lp, int32_t lid) const {
        if (pi.use_fp8 && compact_moe_fused_mid_on() && gather_va != 0ULL && (lp.inter & 255u) == 0u && lp.inter <= 6144u &&
            lp.act_row_scale_va >= lp.x_row_scale_va && ((lp.act_row_scale_va - lp.x_row_scale_va) & 3ULL) == 0ULL) {
            ::ge::TpcLaunchParams fm_p{};
            const CmMidKernelRef fmk = fused_mid_kernel();
            fill_fused_up_swiglu_q32_f8_params_into(
                fm_p, fmk.va, fmk.hash, fmk.small_vlm, lp.moe_gu_va, fp8_scales.up_scale_va(lid, 0u),
                static_cast<uint32_t>(fp8_scales.up_scale_stride / sizeof(float)), lp.n_local,
                lp.dummy_sc_va, lp.act_f8_va, lp.x_row_scale_va, lp.act_row_scale_va,
                lp.route_w_va, lp.inter, lp.cap, lp.m_exp, /*mode6_flags=*/2u, banz::kG2DefaultTpcCores);
            r.tpc(fm_p, ::ge::ChainBarrierMode::kWaitMme, false);
            return;
        }
        if (pi.use_fp8) {
            r.tpc(expert_rescale_params(lp, lp.moe_gu_va, lp.x_row_scale_va, fp8_scales.up_scale_va(lid, 0u),
                                        fp8_scales.up_scale_stride, 2u * lp.inter),
                  ::ge::ChainBarrierMode::kWaitMme, false);
        }
        ::ge::TpcLaunchParams sw_p{};
        fill_swiglu_params_into(sw_p, pi.swiglu_va, pi.swiglu_hash, pi.swiglu_small_vlm,
                                lp.moe_gu_va, lp.route_w_va, lp.moe_act_va, lp.inter, lp.cap);
        r.tpc(sw_p);
        if (pi.use_fp8) r.tpc(row_quant_params(lp.moe_act_va, lp.act_f8_va, lp.act_row_scale_va, lp.dummy_sc_va, lp.inter, lp.cap));
    }

    // The order of a layer's fixed chain (`m_exp` rows an expert): gather, up matrices, middle, down matrices, rescale.
    // False when a record does not fit the plan.
    bool fixed_chain_ops(const CompactMoePlanIndex& pi, const CompactMoeLayerPlan& lp, int32_t lid, FixedWalk& walk,
                         std::vector<::ge::ChainOpSpec>& ops) const {
        const uint64_t m = lp.m_exp, H = lp.hidden, I = lp.inter;
        const uint64_t tile_bytes = pi.use_fp8 ? detail::align_up_256(H * I) : 0ULL;
        ops.reserve(size_t(lp.n_local) * 6u + 16u);
        TurnRows r(ops);
        fixed_gather(r, pi, lp);
        const auto up_a = [&](uint32_t ti) { return pi.use_fp8 ? lp.x_f8_va + (ti / 2u) * m * H : lp.x_bkt_va + (ti / 2u) * m * H * 2ULL; };
        const auto up_c = [&](uint32_t ti) { return lp.moe_gu_va + (ti / 2u) * m * I * 4ULL + (ti & 1u) * I * 2ULL; };
        const FixedPhase up{2u * lp.n_local, lp.up_expands, lp.up_bank_vas, pi.tmpl_up_e0, pi.tmpl_up_e1, pi.tmpl_up, tile_bytes};
        if (walk.up == nullptr) walk.quad_up = dual_phase(r, up, up_a, up_c);
        else if (!recorded_phase(r, up, *walk.up, up_a, up_c)) return false;
        fixed_middle(r, pi, lp, lid);
        const auto dn_a = [&](uint32_t ti) { return pi.use_fp8 ? lp.act_f8_va + ti * m * I : lp.moe_act_va + ti * m * I * 2ULL; };
        const auto dn_c = [&](uint32_t ti) { return lp.moe_rout_va + ti * m * H * 2ULL; };
        const FixedPhase dn{lp.n_local, lp.down_expands, lp.down_bank_vas, pi.tmpl_down_e0, pi.tmpl_down_e1, pi.tmpl_down, tile_bytes};
        if (walk.down == nullptr) walk.quad_down = dual_phase(r, dn, dn_a, dn_c);
        else if (!recorded_phase(r, dn, *walk.down, dn_a, dn_c)) return false;
        if (pi.use_fp8) {
            r.tpc(expert_rescale_params(lp, lp.moe_rout_va, lp.act_row_scale_va, fp8_scales.w2_scale_va(lid, 0u),
                                        fp8_scales.dn_scale_stride, lp.hidden),
                  ::ge::ChainBarrierMode::kWaitMme, false);
        }
        return true;
    }

    // Lazily build and cache the fixed-bucket Dual-MME static chain for layer `lid` when Tight-M
    // deferred eager preparation (used only on the rare fail-closed total_packed_rows > cap fallback).
    bool prepare_fixed_dual_layer_chain(::ge::DirectScalCard& dev,
                                        const CompactMoePlanIndex& pi,
                                        const CompactMoeLayerPlan& lp,
                                        int32_t lid,
                                        std::string* err,
                                        std::vector<::ge::ChainOpSpec>* temp_ops = nullptr) const {
        if (lp.chain.valid()) return true;
        if (!pi.dual_up || !pi.dual_down || lp.n_local < 2u ||
            lp.up_bank_vas.size() < 2u || lp.down_bank_vas.size() < 2u ||
            lp.up_bank_vas[0] == 0ULL || lp.up_bank_vas[1] == 0ULL || lp.up_bank_vas[0] == lp.up_bank_vas[1] ||
            lp.down_bank_vas[0] == 0ULL || lp.down_bank_vas[1] == 0ULL || lp.down_bank_vas[0] == lp.down_bank_vas[1]) {
            if (err != nullptr) *err = "compact_moe: lazy fixed chain requires Dual-MME banks";
            return false;
        }
        if (pi.swiglu_va == 0ULL) {
            if (err != nullptr) *err = "compact_moe: missing swiglu VA for lazy fixed chain";
            return false;
        }

        std::vector<::ge::ChainOpSpec> ops;
        FixedWalk pairs{};
        (void)fixed_chain_ops(pi, lp, lid, pairs, ops);
        const banz::core::ChainPlacement route = banz::core::keep_or_run_temp(
            dev.chain_pool_budget(), [&] { return dev.prepare_chain(ops, lp.chain, default_chain_opts(), err); },
            [&] {
                if (temp_ops == nullptr) return false;
                *temp_ops = std::move(ops);
                return true;
            },
            err);
        return route != banz::core::ChainPlacement::kFailed;
    }

    // The layer's main chain: kept (`lp.chain`), or `temp_ops` once with no kept chain when host_shared was full.
    static bool launch_main_chain(::ge::DirectScalCard& dev, const CompactMoeLayerPlan& lp,
                                  const std::vector<::ge::ChainOpSpec>& temp_ops, bool async, std::string* err) {
        if (!temp_ops.empty()) {
            return async ? dev.launch_temp_chain_async(temp_ops, default_chain_opts(), err)
                         : dev.launch_temp_chain_sync(temp_ops, default_chain_opts(), err);
        }
        return async ? dev.launch_chain_async(lp.chain, err) : dev.launch_chain_sync(lp.chain, nullptr, err, 5000.0);
    }

    static ::ge::TpcLaunchParams remap_tpc_sram_dst(const ::ge::TpcLaunchParams& base,
                                                    uint64_t orig_va,
                                                    uint64_t new_va) {
        if (new_va == 0ULL || orig_va == 0ULL || new_va == orig_va) return base;
        ::ge::TpcLaunchParams p = base;
        for (::ge::BlockTpcTensor& bt : p.tensors) {
            if (tpc_tensor_va(bt) == orig_va) {
                bt.base_addr_low  = static_cast<uint32_t>(new_va & 0xFFFFFFFFULL);
                bt.base_addr_high = static_cast<uint32_t>(new_va >> 32u);
            }
        }
        return p;
    }

    void free_plan_chains(::ge::DirectScalCard& dev, CompactMoePlanIndex& pi) noexcept {
        if (dev.is_open()) {
            for (auto& kv : pi.layers) {
                if (kv.second.chain.valid()) dev.free_prepared_chain(kv.second.chain);
            }
        }
        pi.layers.clear();
        pi.layer_lut.fill(nullptr);
        pi.layer_mask.fill(0u);
        pi.usable          = false;
        pi.has_ovf32       = false;
        pi.has_ovf64       = false;
        pi.has_ovf128      = false;
        pi.use_fp8         = false;
        pi.dual_up         = false;
        pi.dual_down       = false;
        pi.quad_up         = false;
        pi.quad_down       = false;
        pi.tight_m_ready    = false;
        pi.lazy_fixed_chain = false;
        pi.uses_tail_scratch = false;
        pi.logged           = false;
        pi.tight_m_mask        = 0u;
        pi.tight_dual_up       = 0u;
        pi.tight_dual_down     = 0u;
        pi.tight_hbm_mask      = 0u;
        pi.tight_dual_up_hbm   = 0u;
        pi.tight_dual_down_hbm = 0u;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        stage1_images.clear();
        ecb_patch.clear();
        oncard_route.clear(oncard_card.on(dev));
        oncard_card.close();
        free_oncard_kernels(dev);
        eplb_bank.clear();
        eplb_router.reset();
        holder_said = false;
        hot_fp8_cache.clear(dev);
        for (auto& kv : plans) free_plan_chains(dev, kv.second);
        plans.clear();
        if (fp8_act_alloc.valid() && dev.is_open()) {
            dev.free_hbm(fp8_act_alloc);
        }
        fp8_act_alloc = ::ge::HbmAlloc{};
        fp8_act_bytes = 0ULL;
        if (tail_scratch_alloc.valid() && dev.is_open()) {
            dev.free_hbm(tail_scratch_alloc);
        }
        tail_scratch_alloc = ::ge::HbmAlloc{};
        tail_scratch_bytes = 0ULL;
        fp8_scales.clear(dev);
        if (!gather_borrowed && gather_kernel.text_alloc.valid() && dev.is_open()) {
            dev.free_hbm(gather_kernel.text_alloc);
        }
        gather_kernel = RoceFp32Kernel{};
        gather_va     = 0ULL;
        gather_tried  = false;
        if (mid_kernel.text_alloc.valid() && dev.is_open()) {
            dev.free_hbm(mid_kernel.text_alloc);
        }
        mid_kernel = RoceFp32Kernel{};
        mid_ref    = CmMidKernelRef{};
        mid_tried  = false;
    }

    // BANZ_CORE_FRESH_FILL: a layer's buffers in the activation arena and its scratch, as this rebuild hands them over.
    template <class Plan>
    void note_fresh_layer(const Plan& aplan, uint64_t arena, const std::string& pfx, uint64_t scr_base,
                          uint64_t scr_bytes) {
        static const char* const kNames[] = {"ffn_in_q8", "topk_ids", "topk_w", "route_w",
                                             "slot_row",  "moe_gu",   "moe_act", "moe_rout"};
        for (const char* name : kNames) {
            if (const auto* b = aplan.find(pfx + name)) fresh_notes.note(arena + b->offset, b->bytes, name);
        }
        fresh_notes.note(scr_base, scr_bytes, "compact scratch");
    }

    // BANZ_CORE_FRESH_FILL: fills every span this rebuild noted with 0xFF before the plan's first launch.
    void fill_fresh(::ge::DirectScalCard& dev, const CompactMoePlanIndex& pi, uint32_t rank) {
        namespace ff = ::banz::core::fresh_fill;
        if (pi.use_fp8 && fp8_act_alloc.valid()) fresh_notes.note(fp8_act_alloc.dev_va, fp8_act_bytes, "fp8 act");
        if (pi.uses_tail_scratch && tail_scratch_alloc.valid()) {
            fresh_notes.note(tail_scratch_alloc.dev_va, tail_scratch_bytes, "tail scratch");
        }
        ff::Port port;
        port.chunk = dev.scratch_bytes();
        port.host  = [&dev]() { return static_cast<uint8_t*>(dev.scratch_host_ptr()); };
        port.copy  = [&dev](uint64_t va, uint64_t n, std::string* err) {
            __atomic_thread_fence(__ATOMIC_RELEASE);
            return dev.memcpy_h2d(va, dev.scratch_dev_va(), n, nullptr, err);
        };
        port.idle = [&dev](std::string* err) {
            return !dev.compute_busy() || dev.wait_compute_cg(dev.compute_cg_target(), 5000.0, err);
        };
        std::string err;
        const ff::Result r = ff::fill(fresh_notes, port, &err);
        std::fprintf(stderr, "%s\n", ff::line(rank, pi.rows, r, err).c_str());
    }

    // Each step start with a copy list (rank 0 prints, the free memory every card): every 64 steps the experts moved and the busiest card's
    // planned work, and once the start line with the copies and the hot FP8 slots.
    void note_holder_step(::ge::DirectScalCard& dev, uint32_t rank, size_t layers) {
        std::string line;
        const bool  due = eplb_router.holder_counter().close_step(line);
        if (due && rank == 0u) std::fprintf(stderr, "%s\n", line.c_str());
        if (due && eplb_router.holders_on() && eplb_router.holder_counter().reading_due()) {
            std::fprintf(stderr, "%s\n", holder_scratch_text(eplb_router.holder_counter().steps, rank, hot_budget::probe_free(dev),
                                                             hot_fp8_cache.kept_free()).c_str());
        }
        if (rank != 0u || holder_said) return;
        holder_said = true;
        const std::string on = holder_on_text(eplb_bank.holder_line(), hot_fp8_cache.chat_floor_tokens(),
                                              hot_fp8_cache.k_per_layer(), layers);
        std::fprintf(stderr, "%s\n", on.c_str());
    }

    CompactMoePlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena,
                                  const LiveStepBuffers& bufs, const std::string& elfs_dir, uint32_t rank,
                                  uint32_t world) {
        if (!dev.is_open() || dev.scratch_host_ptr() == nullptr || dev.scratch_bytes() < 65536u ||
            !dev.has_qman_chain_sync()) {
            return nullptr;
        }
        uint32_t rows = 0u;
        int32_t  probe_lid = -1;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.op_name == "moe_route") {
                rows      = op.rows;
                probe_lid = op.layer_idx;
                break;
            }
        }
        const auto& spec = d.graph().spec();
        if (!spec.ffn.moe.enabled || spec.ffn.moe.n_routed_experts == 0u || world == 0u ||
            (spec.ffn.moe.n_routed_experts % world) != 0u) {
            return nullptr;
        }
        // Whose experts the plan runs: whole experts `e % world == rank` on an EP pack, every expert at this rank's
        // slice on a TP-sharded one (CompactMoeOwner). A slice with a 64 wide tail has no BF16 expand, so it claims
        // every row bucket (`rows >= 1`) when FP8 MME is on (and declines otherwise so the driver fails closed by name).
        const CompactMoeOwner owner = CompactMoeOwner::of(d.graph(), rank, world);
        if (!owner.needs_fp8() && rows < compact_moe_min_rows()) return nullptr;
        const uint32_t n_local = owner.n_local;
        const uint32_t hidden  = spec.hidden_size;
        const uint32_t inter   = owner.inter;
        const uint32_t top_k   = spec.ffn.moe.num_experts_per_tok;
        if (n_local == 0u || hidden == 0u || ((hidden * 2u) & 255u) != 0u || inter == 0u || top_k == 0u) {
            return nullptr;
        }
        if (owner.needs_fp8() && !fp8_moe_mme_on()) return nullptr;

        const bool want_tight_m = compact_moe_tight_m_on(rows);
        const uint32_t explicit_m = compact_moe_bucket_m_override();
        uint32_t m_exp = compact_moe_bucket_m(rows);
        if (m_exp == 0u) return nullptr;
        // Legacy fixed-bucket CompactMoE requires `m_exp < rows`, whereas dynamic Tight-M skips
        // inactive experts completely and stays compact down to `rows >= 6` (e.g. b=6 decode).
        const bool tight_m_only_small = (m_exp >= rows);
        if (tight_m_only_small && !want_tight_m) return nullptr;

        // Verify the activation arena fits the chosen M_exp (stepping down 256 -> 128 -> 64 or 16 -> 8
        // when moe_gu tail is tight, e.g. b=512 with M=256 or BANZ_DSV41_COMPACT_MOE_ARENA=1, instead of
        // spilling 246 MiB to tail_scratch_alloc or falling back to the dense legacy MoE graph).
        if (((explicit_m == 0u && (m_exp == 128u || m_exp == 16u)) || (m_exp == 256u && rows >= 512u)) &&
            probe_lid >= 0) {
            const auto& aplan_chk = d.activation_plan();
            const std::string pfx = "L" + std::to_string(probe_lid) + ".";
            const act::PlannedBuffer* b_rw   = aplan_chk.find(pfx + "route_w");
            const act::PlannedBuffer* b_gu   = aplan_chk.find(pfx + "moe_gu");
            const act::PlannedBuffer* b_act  = aplan_chk.find(pfx + "moe_act");
            const act::PlannedBuffer* b_rout = aplan_chk.find(pfx + "moe_rout");
            if (b_rw && b_gu && b_act && b_rout) {
                auto arena_fits_m = [&](uint32_t cand_m) noexcept -> bool {
                    const uint32_t cap_chk       = n_local * cand_m;
                    const uint64_t up_rb         = uint64_t(2u * inter) * 2ULL;
                    const uint64_t act_rb        = uint64_t(inter) * 2ULL;
                    const uint64_t h_rb          = uint64_t(hidden) * 2ULL;
                    const uint64_t need_gu_chk   = uint64_t(cap_chk) * up_rb;
                    const uint64_t need_act_chk  = uint64_t(cap_chk) * act_rb;
                    const uint64_t max_ovf_chk   = (uint64_t(rows) * top_k / (uint64_t(cand_m) + 1ULL) + 1ULL) * uint64_t(cand_m);
                    const uint64_t need_rt_chk   = (uint64_t(cap_chk) + max_ovf_chk) * h_rb;
                    const uint64_t scr_chk =
                        detail::align_up_256(uint64_t(cap_chk) * h_rb) +
                        detail::align_up_256(uint64_t(cand_m) * h_rb) +
                        detail::align_up_256(uint64_t(cand_m) * up_rb) +
                        detail::align_up_256(uint64_t(cand_m) * act_rb) +
                        detail::align_up_256(uint64_t(cap_chk) * sizeof(int32_t)) +
                        detail::align_up_256(uint64_t(cap_chk) * sizeof(int32_t)) +
                        detail::align_up_256(uint64_t(cap_chk) * sizeof(float)) + 4096ULL;
                    const uint64_t gu_va   = arena + b_gu->offset;
                    const uint64_t gu_end  = gu_va + b_gu->bytes;
                    const uint64_t rout_va = arena + b_rout->offset;
                    uint64_t scr_base = detail::align_up_256(gu_va + need_gu_chk + 4096ULL);
                    if (ranges_overlap(scr_base, scr_base + scr_chk, rout_va, rout_va + need_rt_chk)) {
                        scr_base = detail::align_up_256(rout_va + need_rt_chk + 4096ULL);
                    }
                    return (b_rw->bytes >= uint64_t(cap_chk) * sizeof(float)) &&
                           (b_act->bytes >= need_act_chk) &&
                           (b_rout->bytes >= need_rt_chk) &&
                           (scr_base >= gu_va + need_gu_chk) &&
                           (scr_base + scr_chk <= gu_end);
                };
                while ((m_exp == 256u || (explicit_m == 0u && (m_exp == 128u || m_exp == 16u))) &&
                       !arena_fits_m(m_exp)) {
                    const uint32_t prev_m = m_exp;
                    m_exp = (m_exp == 256u) ? 128u : ((m_exp == 128u) ? 64u : 8u);
                    if (rank == 0u) {
                        std::fprintf(stderr,
                                     "[INFO] compact_moe: M_exp=%u exceeds arena tail for rows=%u; "
                                     "stepping down to M_exp=%u\n",
                                     prev_m, rows, m_exp);
                    }
                }
            }
        }

        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(rows));
        key = mix(key, static_cast<uint64_t>(m_exp));
        key = mix(key, want_tight_m ? 1ULL : 0ULL);

        const uint64_t cur_epoch = dev.kernel_epoch();
        CompactMoePlanIndex& pi = plans[key];
        if (pi.attempted && pi.epoch == cur_epoch) {
            return pi.usable ? &pi : nullptr;
        }
        free_plan_chains(dev, pi);
        ecb_patch.renew_plans();  // new matrix templates may stand where old ones stood
        pi.attempted = true;
        pi.epoch     = cur_epoch;
        fresh_notes.clear();
        pi.rows      = rows;
        pi.m_exp     = m_exp;
        pi.n_local   = n_local;
        pi.owner     = owner;

        std::string warn_err;
        if (!ensure_gather_kernel(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u) std::fprintf(stderr, "[WARN] %s (falling back to dense MoE)\n", warn_err.c_str());
            return nullptr;
        }
        ensure_mid_kernel(dev, elfs_dir, rank);
        ensure_oncard_route(dev, elfs_dir);
        const ::ge::TpcKernelSlot* swiglu_slot = d.executor().tpc_registry().find(expert_kernel_names().swiglu);
        if (swiglu_slot == nullptr || !bufs.tpc_params_cb) return nullptr;
        ::banz::core::use_kernel(*swiglu_slot, {pi.swiglu_va, pi.swiglu_hash, pi.swiglu_small_vlm});

        // Group dense routed MoE dispatch records by layer.
        struct LayerRecs {
            std::vector<const OpDispatchRecord*> up;
            std::vector<const OpDispatchRecord*> down;
        };
        std::unordered_map<int32_t, LayerRecs> by_layer;
        const OpDispatchRecord* sample_up_mme   = nullptr;
        const OpDispatchRecord* sample_down_mme = nullptr;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= pi.layer_mask.size()) continue;
            if (op_has_prefix(op.op_name, expert_kernel_names().up_op_prefix)) {
                by_layer[op.layer_idx].up.push_back(&op);
                if (op.op_kind == StepOpKind::MME && sample_up_mme == nullptr) sample_up_mme = &op;
            } else if (op_has_prefix(op.op_name, expert_kernel_names().down_op_prefix)) {
                by_layer[op.layer_idx].down.push_back(&op);
                if (op.op_kind == StepOpKind::MME && sample_down_mme == nullptr) sample_down_mme = &op;
            }
        }
        if (sample_up_mme == nullptr || sample_down_mme == nullptr || by_layer.empty()) return nullptr;

        std::vector<int32_t> lids;
        lids.reserve(by_layer.size());
        for (const auto& kv : by_layer) lids.push_back(kv.first);
        std::sort(lids.begin(), lids.end());

        const uint32_t cap = tight_m_only_small
                                 ? std::min<uint32_t>(n_local * m_exp, n_local * rows)
                                 : (n_local * m_exp);
        const uint32_t max_ovf = tight_m_only_small ? 0u : (rows * top_k + n_local * m_exp); // worst case ceiling
        const uint64_t up_row_bytes   = uint64_t(2u * inter) * 2ULL;
        const uint64_t act_row_bytes  = uint64_t(inter) * 2ULL;
        const uint64_t h_row_bytes    = uint64_t(hidden) * 2ULL;
        const uint64_t need_gu_bytes  = uint64_t(cap) * up_row_bytes;
        const uint64_t need_act_bytes = uint64_t(cap) * act_row_bytes;
        const uint64_t max_ovf_rows   = tight_m_only_small
                                            ? 0ULL
                                            : ((uint64_t(rows) * top_k / (m_exp + 1u) + 1u) * m_exp);
        const uint64_t need_rt_bytes  = (uint64_t(cap) + max_ovf_rows) * h_row_bytes;
        const uint64_t x_bkt_bytes    = detail::align_up_256(uint64_t(cap) * h_row_bytes);
        const uint64_t ovf_x_bytes    = detail::align_up_256(uint64_t(m_exp) * h_row_bytes);
        const uint64_t ovf_gu_bytes   = detail::align_up_256(uint64_t(m_exp) * up_row_bytes);
        const uint64_t ovf_act_bytes  = detail::align_up_256(uint64_t(m_exp) * act_row_bytes);
        const uint64_t bkt_tok_bytes  = detail::align_up_256(uint64_t(cap) * sizeof(int32_t));
        const uint64_t ovf_tok_bytes  = detail::align_up_256(uint64_t(cap) * sizeof(int32_t));
        const uint64_t ovf_w_bytes    = detail::align_up_256(uint64_t(cap) * sizeof(float));
        const uint64_t dummy_bytes    = 4096ULL;
        const uint64_t total_scratch  = x_bkt_bytes + ovf_x_bytes + ovf_gu_bytes + ovf_act_bytes +
                                        bkt_tok_bytes + ovf_tok_bytes + ovf_w_bytes + dummy_bytes;

        // Optional FP8_143 MME setup (BANZ_DSV41_FP8_MME=1): parse MXFP4 packed/scale VAs,
        // compute boot-time PoT per-channel scales once, and allocate shared FP8 activation scratch.
        struct ParsedExpand {
            uint64_t packed_va = 0ULL;
            uint64_t scale_va  = 0ULL;
            bool     is_swz    = false;
            bool     valid     = false;
        };
        struct ParsedLayerExpands {
            std::vector<ParsedExpand> up;
            std::vector<ParsedExpand> down;
        };
        std::unordered_map<int32_t, ParsedLayerExpands> parsed_fp8;
        bool use_fp8 = false;
        const uint64_t fp8_x_bytes        = detail::align_up_256(std::max(uint64_t(cap) * hidden, uint64_t(cap) * inter));
        const uint64_t fp8_rs_bytes       = detail::align_up_256(uint64_t(cap) * sizeof(float));
        const uint64_t fp8_ovf_x_bytes    = detail::align_up_256(uint64_t(m_exp) * hidden);
        const uint64_t fp8_ovf_act_bytes  = detail::align_up_256(uint64_t(m_exp) * inter);
        const uint64_t fp8_ovf_rs_bytes   = detail::align_up_256(uint64_t(m_exp) * sizeof(float));
        const uint64_t fp8_act_need_bytes = fp8_x_bytes + 2ULL * fp8_rs_bytes +
                                            fp8_ovf_x_bytes + fp8_ovf_act_bytes + fp8_ovf_rs_bytes;

        if (fp8_moe_mme_on()) {
            std::string fp8_err;
            // The addresses of an expand record the plan takes over: the plan bind where the driver gives one
            // (it carries no launch refusal), else the launch binder.
            const auto& plan_bind = bufs.tpc_plan_bind_cb ? bufs.tpc_plan_bind_cb : bufs.tpc_params_cb;
            if (!owner.fp8_dims_ok(hidden)) {
                fp8_err = "hidden is not n x 256, or the intermediate is not n x 256 or n x 256 + 64";
            } else if (fp8_scales.ensure_kernels(dev, d, elfs_dir, &fp8_err)) {
                std::vector<MoeChanScaleTable::LayerScaleSource> scale_sources;
                scale_sources.reserve(lids.size());
                bool parse_ok = true;
                auto parse_phase = [&](const std::vector<const OpDispatchRecord*>& recs, uint32_t n_tiles,
                                       uint32_t k_dim, uint32_t n_dim,
                                       std::vector<ParsedExpand>& out_pe,
                                       std::vector<uint64_t>& out_sc) -> bool {
                    out_pe.assign(n_tiles, ParsedExpand{});
                    out_sc.assign(n_tiles, 0ULL);
                    uint32_t found = 0u;
                    for (const OpDispatchRecord* rec : recs) {
                        if (rec->op_kind != StepOpKind::TPC) continue;
                        uint32_t ti = 0u;
                        if (!parse_expand_tile_index(rec->op_name, ti) || ti >= n_tiles || out_pe[ti].valid) {
                            fp8_err = "multi-load or invalid expand tile " + rec->op_name;
                            return false;
                        }
                        const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec->tpc_kernel_name);
                        if (slot == nullptr) {
                            fp8_err = "missing BF16 expand slot " + rec->tpc_kernel_name;
                            return false;
                        }
                        ::ge::TpcLaunchParams params{};
                        ::banz::core::use_kernel(*slot, params);
                        params.grid_size[0]       = rec->tpc_grid_x;
                        params.box_size[0]        = 1u;
                        if (!plan_bind(*rec, params, &fp8_err)) return false;
                        if (params.tensors.size() < 3u ||
                            params.tensors[0].dim_0_size != k_dim / 2u || params.tensors[0].dim_1_size != n_dim ||
                            params.tensors[1].dim_0_size != k_dim / 32u || params.tensors[1].dim_1_size != n_dim) {
                            fp8_err = "unexpected MXFP4 tensor shape on " + rec->op_name;
                            return false;
                        }
                        if (params.srfs.size() >= 4u && params.srfs[3] != 0x3F800000u) {
                            fp8_err = "non-unit global_scale on " + rec->op_name;
                            return false;
                        }
                        const uint64_t pva = tpc_tensor_va(params.tensors[0]);
                        const uint64_t sva = tpc_tensor_va(params.tensors[1]);
                        if (pva == 0ULL || sva == 0ULL) {
                            fp8_err = "zero weight/scale VA on " + rec->op_name;
                            return false;
                        }
                        out_pe[ti].packed_va = pva;
                        out_pe[ti].scale_va  = sva;
                        out_pe[ti].is_swz    = (params.srfs.size() >= 3u &&
                                                (params.srfs[2] == 256u || params.srfs[2] == 0x100u));
                        out_pe[ti].valid     = true;
                        out_sc[ti]           = sva;
                        ++found;
                    }
                    if (found != n_tiles) {
                        fp8_err = "incomplete expand tile set";
                        return false;
                    }
                    return true;
                };
                for (int32_t lid : lids) {
                    const LayerRecs& lr = by_layer.at(lid);
                    ParsedLayerExpands ple{};
                    MoeChanScaleTable::LayerScaleSource src{};
                    src.layer_idx = lid;
                    if (!parse_phase(lr.up, 2u * n_local, hidden, inter, ple.up, src.up_scale_vas) ||
                        !parse_phase(lr.down, n_local, inter, hidden, ple.down, src.dn_scale_vas)) {
                        parse_ok = false;
                        break;
                    }
                    if (guests != nullptr) add_guest_scales(*guests, lid, src.up_scale_vas, src.dn_scale_vas);
                    parsed_fp8.emplace(lid, std::move(ple));
                    scale_sources.push_back(std::move(src));
                }
                if (parse_ok && unpack_kernel_form_ok(&fp8_err) &&
                    fp8_scales.ensure_initialized(dev, d, elfs_dir, n_local, hidden, inter, scale_sources, rank,
                                                  &fp8_err) &&
                    ensure_fp8_act_scratch(dev, fp8_act_need_bytes, &pi, &fp8_err)) {
                    use_fp8 = true;
                }
            }
            if (!use_fp8 && rank == 0u) {
                std::fprintf(stderr, "[WARN] compact_moe: BANZ_DSV41_FP8_MME=1 unavailable (%s); falling back to BF16\n",
                             fp8_err.c_str());
            }
        }

        const ::ge::MmeShapeKey up_key = compact_moe_up_key(sample_up_mme->mme_shape, m_exp, hidden, inter);
        const ::ge::MmeShapeKey dn_key = compact_moe_down_key(sample_down_mme->mme_shape, m_exp, hidden, inter);

        std::optional<::ge::MmeDescriptorTemplate> up_tmpl;
        std::optional<::ge::MmeDescriptorTemplate> dn_tmpl;
        if (use_fp8) {
            std::string f8_mme_err;
            up_tmpl = compile_fp8_mme_template(up_key, false, ::ge::MmeMemorySpace::SRAM, &f8_mme_err);
            if (up_tmpl.has_value()) {
                dn_tmpl = compile_fp8_mme_template(dn_key, false, ::ge::MmeMemorySpace::SRAM, &f8_mme_err);
            }
            if (!up_tmpl.has_value() || !dn_tmpl.has_value()) {
                if (rank == 0u) {
                    std::fprintf(stderr,
                                 "[WARN] compact_moe: FP8 MME template synthesis failed (%s); falling back to BF16\n",
                                 f8_mme_err.c_str());
                }
                use_fp8 = false;
                up_tmpl.reset();
                dn_tmpl.reset();
            }
        }
        if (!use_fp8 && owner.needs_fp8()) {
            if (rank == 0u) {
                std::fprintf(stderr,
                             "[WARN] compact_moe: a %u wide expert slice has no BF16 expand and the FP8 MME path is "
                             "not available; declining rows=%u\n",
                             inter, rows);
            }
            return nullptr;
        }
        if (!use_fp8) {
            up_tmpl = ::ge::synthesize_gaudi2_mme_template(up_key);
            dn_tmpl = ::ge::synthesize_gaudi2_mme_template(dn_key);
        }
        if (!up_tmpl.has_value() || !dn_tmpl.has_value()) {
            if (rank == 0u) {
                std::fprintf(stderr, "[WARN] compact_moe: failed to synthesize MME templates for M_exp=%u\n", m_exp);
            }
            return nullptr;
        }
        pi.use_fp8   = use_fp8;
        pi.tmpl_up   = std::move(*up_tmpl);
        pi.tmpl_down = std::move(*dn_tmpl);

        if (m_exp > 32u) {
            ::ge::MmeShapeKey uk32 = up_key; uk32.m = 32u;
            ::ge::MmeShapeKey dk32 = dn_key; dk32.m = 32u;
            auto u32 = use_fp8 ? compile_fp8_mme_template(uk32, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                               : ::ge::synthesize_gaudi2_mme_template(uk32);
            auto d32 = use_fp8 ? compile_fp8_mme_template(dk32, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                               : ::ge::synthesize_gaudi2_mme_template(dk32);
            if (u32.has_value() && d32.has_value()) {
                pi.tmpl_up32   = std::move(*u32);
                pi.tmpl_down32 = std::move(*d32);
                pi.has_ovf32   = true;
            }
        }
        if (m_exp > 64u) {
            ::ge::MmeShapeKey uk64 = up_key; uk64.m = 64u;
            ::ge::MmeShapeKey dk64 = dn_key; dk64.m = 64u;
            auto u64 = use_fp8 ? compile_fp8_mme_template(uk64, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                               : ::ge::synthesize_gaudi2_mme_template(uk64);
            auto d64 = use_fp8 ? compile_fp8_mme_template(dk64, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                               : ::ge::synthesize_gaudi2_mme_template(dk64);
            if (u64.has_value() && d64.has_value()) {
                pi.tmpl_up64   = std::move(*u64);
                pi.tmpl_down64 = std::move(*d64);
                pi.has_ovf64   = true;
            }
        }
        if (m_exp > 128u) {
            ::ge::MmeShapeKey uk128 = up_key; uk128.m = 128u;
            ::ge::MmeShapeKey dk128 = dn_key; dk128.m = 128u;
            auto u128 = use_fp8 ? compile_fp8_mme_template(uk128, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                                : ::ge::synthesize_gaudi2_mme_template(uk128);
            auto d128 = use_fp8 ? compile_fp8_mme_template(dk128, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                                : ::ge::synthesize_gaudi2_mme_template(dk128);
            if (u128.has_value() && d128.has_value()) {
                pi.tmpl_up128   = std::move(*u128);
                pi.tmpl_down128 = std::move(*d128);
                pi.has_ovf128   = true;
            }
        }

        // Optional Dual-MME (BANZ_DSV41_DUAL_MME=1): compile `single_engine_independent` templates
        // whenever `batch == 1 && N >= 64 && N % 64 == 0` (0 B HBM; supports BF16 and FP8 MME).
        if (dual_mme_on()) {
            if (dual_mme_shape_eligible(up_key)) {
                std::string derr;
                auto comb = compile_compact_mme_template(up_key, use_fp8, true, &derr);
                if (comb.has_value() && split_dual_mme_template(*comb, pi.tmpl_up_e0, pi.tmpl_up_e1)) {
                    pi.dual_up = true;
                } else if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] compact_moe: Dual-MME up compile skipped (%s)\n", derr.c_str());
                }
            }
            if (dual_mme_shape_eligible(dn_key)) {
                std::string derr;
                auto comb = compile_compact_mme_template(dn_key, use_fp8, true, &derr);
                if (comb.has_value() && split_dual_mme_template(*comb, pi.tmpl_down_e0, pi.tmpl_down_e1)) {
                    pi.dual_down = true;
                } else if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] compact_moe: Dual-MME down compile skipped (%s)\n", derr.c_str());
                }
            }
        }

        // Dynamic Tight-M bucket templates for M in {4, 8, 16, 32, 64, 128, 256} (single + Dual-MME, BF16 + FP8_143).
        // M=4 (bi == 0) is compiled when BANZ_DSV41_COMPACT_MOE_SMALL_M8=1 && rows <= 96, or in small-row Tight-M-only mode (rows <= m_exp).
        if (want_tight_m) {
            const bool allow_m4_bucket = (compact_moe_small_m8_on() && rows <= 96u) || tight_m_only_small;
            for (uint32_t bi = 0u; bi < kTightMBucketCount; ++bi) {
                const uint32_t m_b = kTightMBuckets[bi];
                if (m_b == 4u && !allow_m4_bucket) continue;
                const uint8_t  bit = static_cast<uint8_t>(1u << bi);
                ::ge::MmeShapeKey uk_b = up_key; uk_b.m = m_b;
                ::ge::MmeShapeKey dk_b = dn_key; dk_b.m = m_b;

                bool have_single = false;
                if (m_b == m_exp) {
                    pi.tight_up[bi]   = pi.tmpl_up;
                    pi.tight_down[bi] = pi.tmpl_down;
                    have_single       = true;
                } else if (m_b == 32u && pi.has_ovf32) {
                    pi.tight_up[bi]   = pi.tmpl_up32;
                    pi.tight_down[bi] = pi.tmpl_down32;
                    have_single       = true;
                } else if (m_b == 64u && pi.has_ovf64) {
                    pi.tight_up[bi]   = pi.tmpl_up64;
                    pi.tight_down[bi] = pi.tmpl_down64;
                    have_single       = true;
                } else if (m_b == 128u && pi.has_ovf128) {
                    pi.tight_up[bi]   = pi.tmpl_up128;
                    pi.tight_down[bi] = pi.tmpl_down128;
                    have_single       = true;
                } else {
                    auto ub = use_fp8 ? compile_fp8_mme_template(uk_b, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                                      : ::ge::synthesize_gaudi2_mme_template(uk_b);
                    auto db = use_fp8 ? compile_fp8_mme_template(dk_b, false, ::ge::MmeMemorySpace::SRAM, nullptr)
                                      : ::ge::synthesize_gaudi2_mme_template(dk_b);
                    if (ub.has_value() && db.has_value()) {
                        pi.tight_up[bi]   = std::move(*ub);
                        pi.tight_down[bi] = std::move(*db);
                        have_single       = true;
                    }
                }
                if (!have_single) continue;
                pi.tight_up_fp[bi]   = compute_compact_mme_footprint(pi.tight_up[bi]);
                pi.tight_down_fp[bi] = compute_compact_mme_footprint(pi.tight_down[bi]);
                pi.tight_m_mask |= bit;

                if (dual_mme_on()) {
                    if (m_b == m_exp && pi.dual_up) {
                        pi.tight_up_e0[bi] = pi.tmpl_up_e0;
                        pi.tight_up_e1[bi] = pi.tmpl_up_e1;
                        pi.tight_up_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_up_e0[bi]);
                        pi.tight_up_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_up_e1[bi]);
                        pi.tight_dual_up |= bit;
                    } else if (dual_mme_shape_eligible(uk_b)) {
                        auto comb = compile_compact_mme_template(uk_b, use_fp8, true, nullptr);
                        if (comb.has_value() &&
                            split_dual_mme_template(*comb, pi.tight_up_e0[bi], pi.tight_up_e1[bi])) {
                            pi.tight_up_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_up_e0[bi]);
                            pi.tight_up_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_up_e1[bi]);
                            pi.tight_dual_up |= bit;
                        }
                    }
                    if (m_b == m_exp && pi.dual_down) {
                        pi.tight_down_e0[bi] = pi.tmpl_down_e0;
                        pi.tight_down_e1[bi] = pi.tmpl_down_e1;
                        pi.tight_down_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_down_e0[bi]);
                        pi.tight_down_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_down_e1[bi]);
                        pi.tight_dual_down |= bit;
                    } else if (dual_mme_shape_eligible(dk_b)) {
                        auto comb = compile_compact_mme_template(dk_b, use_fp8, true, nullptr);
                        if (comb.has_value() &&
                            split_dual_mme_template(*comb, pi.tight_down_e0[bi], pi.tight_down_e1[bi])) {
                            pi.tight_down_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_down_e0[bi]);
                            pi.tight_down_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_down_e1[bi]);
                            pi.tight_dual_down |= bit;
                        }
                    }
                }

                // Opt-in HBM-B FP8_143 MME templates for Hot-Expert HBM Cache (0 overhead when disabled/bypassed).
                if (use_fp8 && hot_fp8_cache.want_hot_fp8_for_tight_m(n_local)) {
                    auto uh = compile_fp8_mme_template(uk_b, false, ::ge::MmeMemorySpace::HBM, nullptr);
                    auto dh = compile_fp8_mme_template(dk_b, false, ::ge::MmeMemorySpace::HBM, nullptr);
                    if (uh.has_value() && dh.has_value()) {
                        pi.tight_up_hbm[bi]      = std::move(*uh);
                        pi.tight_down_hbm[bi]    = std::move(*dh);
                        pi.tight_up_hbm_fp[bi]   = compute_compact_mme_footprint(pi.tight_up_hbm[bi]);
                        pi.tight_down_hbm_fp[bi] = compute_compact_mme_footprint(pi.tight_down_hbm[bi]);
                        pi.tight_hbm_mask |= bit;
                    }
                    if (dual_mme_on()) {
                        if (dual_mme_shape_eligible(uk_b)) {
                            auto comb = compile_fp8_mme_template(uk_b, true, ::ge::MmeMemorySpace::HBM, nullptr);
                            if (comb.has_value() &&
                                split_dual_mme_template(*comb, pi.tight_up_hbm_e0[bi], pi.tight_up_hbm_e1[bi])) {
                                pi.tight_up_hbm_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_up_hbm_e0[bi]);
                                pi.tight_up_hbm_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_up_hbm_e1[bi]);
                                pi.tight_dual_up_hbm |= bit;
                            }
                        }
                        if (dual_mme_shape_eligible(dk_b)) {
                            auto comb = compile_fp8_mme_template(dk_b, true, ::ge::MmeMemorySpace::HBM, nullptr);
                            if (comb.has_value() &&
                                split_dual_mme_template(*comb, pi.tight_down_hbm_e0[bi], pi.tight_down_hbm_e1[bi])) {
                                pi.tight_down_hbm_e0_fp[bi] = compute_compact_mme_footprint(pi.tight_down_hbm_e0[bi]);
                                pi.tight_down_hbm_e1_fp[bi] = compute_compact_mme_footprint(pi.tight_down_hbm_e1[bi]);
                                pi.tight_dual_down_hbm |= bit;
                            }
                        }
                    }
                }
            }
            pi.tight_m_ready = (pi.tight_m_mask != 0u);
            if (pi.tight_m_ready) {
                const size_t max_ops   = size_t(n_local) * 7u + 32u;
                const size_t pool_need = size_t(n_local) * 4u + 32u;
                if (h_tm_ops.capacity() < max_ops) h_tm_ops.reserve(max_ops);
                if (h_tm_tpc_pool.capacity() < pool_need) h_tm_tpc_pool.reserve(pool_need);
                // Pre-warm pooled TPC vector handles once so steady-state & first-step chain assembly never mallocs
                // (pair/dual unpacks use 9 tensors; reserving 10/14 prevents first-use vector growth).
                const size_t prewarm = std::min<size_t>(pool_need, 384u);
                while (h_tm_tpc_pool.size() < prewarm) {
                    h_tm_tpc_pool.emplace_back();
                    PooledTpcVecs& pv = h_tm_tpc_pool.back();
                    pv.tensors.reserve(10u);
                    pv.srfs.reserve(14u);
                }
                if (h_tm_hot_gis.capacity() < n_local + 16u) h_tm_hot_gis.reserve(n_local + 16u);
                if (h_tm_hot_slots.capacity() < n_local + 16u) h_tm_hot_slots.reserve(n_local + 16u);
                if (h_tm_cold_gis.capacity() < n_local + 16u) h_tm_cold_gis.reserve(n_local + 16u);
                if (h_tm_counts.capacity() < n_local + 16u) h_tm_counts.reserve(n_local + 16u);
                if (h_tm_write_cur.capacity() < n_local + 16u) h_tm_write_cur.reserve(n_local + 16u);
                if (h_tm_bkt_exp.capacity() < cap) h_tm_bkt_exp.reserve(cap);
                if (h_tm_rs_runs.capacity() < 32u) h_tm_rs_runs.reserve(32u);
                if (h_tm_plan.groups.capacity() < n_local + 16u) h_tm_plan.groups.reserve(n_local + 16u);
                if (h_tm_plan.chunks.capacity() < n_local * 2u + 32u) h_tm_plan.chunks.reserve(n_local * 2u + 32u);
            }
        }

        if (tight_m_only_small && !pi.tight_m_ready) {
            free_plan_chains(dev, pi);
            return nullptr;
        }

        const auto& aplan = d.activation_plan();
        const ::ge::ChainBuildOptions chain_opts = default_chain_opts();
        const std::optional<::ge::SramWindow> sram_win = dev.query_sram_window();

        for (int32_t lid : lids) {
            const std::string pfx = "L" + std::to_string(lid) + ".";
            const act::PlannedBuffer* b_in   = aplan.find(pfx + "ffn_in_q8");
            const act::PlannedBuffer* b_ids  = aplan.find(pfx + "topk_ids");
            const act::PlannedBuffer* b_tw   = aplan.find(pfx + "topk_w");
            const act::PlannedBuffer* b_rw   = aplan.find(pfx + "route_w");
            const act::PlannedBuffer* b_sr   = aplan.find(pfx + "slot_row");
            const act::PlannedBuffer* b_gu   = aplan.find(pfx + "moe_gu");
            const act::PlannedBuffer* b_act  = aplan.find(pfx + "moe_act");
            const act::PlannedBuffer* b_rout = aplan.find(pfx + "moe_rout");
            if (!b_in || !b_ids || !b_tw || !b_rw || !b_sr || !b_gu || !b_act || !b_rout) continue;
            if (b_rw->bytes < uint64_t(cap) * sizeof(float)) continue;
            if (b_sr->bytes < uint64_t(rows) * top_k * sizeof(int32_t)) continue;
            if (b_ids->bytes < uint64_t(rows) * top_k * sizeof(int32_t)) continue;
            if (b_tw->bytes < uint64_t(rows) * top_k * sizeof(float)) continue;
            if (b_act->bytes < need_act_bytes || b_rout->bytes < need_rt_bytes) continue;

            const uint64_t gu_va   = arena + b_gu->offset;
            const uint64_t gu_end  = gu_va + b_gu->bytes;
            const uint64_t act_va  = arena + b_act->offset;
            const uint64_t rout_va = arena + b_rout->offset;

            // Place scratch inside the unused tail of moe_gu without overlapping compact moe_gu or moe_rout.
            // If a small decode bucket (e.g. rows=24 at M_exp=8) has moe_gu slightly smaller than
            // need_gu + total_scratch, fall back cleanly to the shared HBM tail_scratch_alloc.
            uint64_t scr_base = detail::align_up_256(gu_va + need_gu_bytes + 4096ULL);
            if (ranges_overlap(scr_base, scr_base + total_scratch, rout_va, rout_va + need_rt_bytes)) {
                scr_base = detail::align_up_256(rout_va + need_rt_bytes + 4096ULL);
            }
            bool use_ext_scratch = false;
            if (scr_base < gu_va + need_gu_bytes || scr_base + total_scratch > gu_end) {
                if (b_gu->bytes >= need_gu_bytes &&
                    ensure_tail_scratch(dev, total_scratch, &pi, &warn_err)) {
                    scr_base        = tail_scratch_alloc.dev_va;
                    use_ext_scratch = true;
                    pi.uses_tail_scratch = true;
                } else {
                    if (rank == 0u) {
                        std::fprintf(stderr, "[WARN] compact_moe: L%d scratch does not fit in moe_gu tail (%s)\n",
                                     lid, warn_err.c_str());
                    }
                    free_plan_chains(dev, pi);
                    return nullptr;
                }
            }
            if ((!use_ext_scratch &&
                 ranges_overlap(scr_base, scr_base + total_scratch, act_va, act_va + need_act_bytes)) ||
                ranges_overlap(gu_va, gu_va + need_gu_bytes, act_va, act_va + need_act_bytes)) {
                free_plan_chains(dev, pi);
                return nullptr;
            }

            if (::banz::core::fresh_fill::fill_on()) note_fresh_layer(aplan, arena, pfx, scr_base, total_scratch);
            CompactMoeLayerPlan lp{};
            lp.layer_idx    = lid;
            lp.rows         = rows;
            lp.hidden       = hidden;
            lp.inter        = inter;
            lp.top_k        = top_k;
            lp.n_local      = n_local;
            lp.m_exp        = m_exp;
            lp.cap          = cap;
            const uint32_t rout_cap_rows = static_cast<uint32_t>(b_rout->bytes / h_row_bytes);
            lp.max_ovf      = (rout_cap_rows > cap) ? std::min<uint32_t>(max_ovf, rout_cap_rows - cap) : 0u;
            lp.ffn_in_q8_va = arena + b_in->offset;
            lp.topk_ids_va  = arena + b_ids->offset;
            lp.topk_w_va    = arena + b_tw->offset;
            lp.route_w_va   = arena + b_rw->offset;
            lp.slot_row_va  = arena + b_sr->offset;
            lp.moe_gu_va    = gu_va;
            lp.moe_act_va   = act_va;
            lp.moe_rout_va  = rout_va;

            uint64_t cur = scr_base;
            lp.x_bkt_va    = cur; cur += x_bkt_bytes;
            lp.ovf_x_va    = cur; cur += ovf_x_bytes;
            lp.ovf_gu_va   = cur; cur += ovf_gu_bytes;
            lp.ovf_act_va  = cur; cur += ovf_act_bytes;
            lp.bkt_tok_va  = cur; cur += bkt_tok_bytes;
            lp.ovf_tok_va  = cur; cur += ovf_tok_bytes;
            lp.ovf_w_va    = cur; cur += ovf_w_bytes;
            lp.dummy_sc_va = cur;

            if (use_fp8) {
                uint64_t fcur = fp8_act_alloc.dev_va;
                // x_f8 and act_f8 are strictly disjoint in time across the SwiGLU barrier.
                lp.x_f8_va          = fcur;
                lp.act_f8_va        = fcur; fcur += fp8_x_bytes;
                lp.x_row_scale_va   = fcur; fcur += fp8_rs_bytes;
                lp.act_row_scale_va = fcur; fcur += fp8_rs_bytes;
                lp.ovf_x_f8_va      = fcur; fcur += fp8_ovf_x_bytes;
                lp.ovf_act_f8_va    = fcur; fcur += fp8_ovf_act_bytes;
                lp.ovf_row_scale_va = fcur;
            }

            lp.up_expands.resize(2u * n_local);
            lp.up_bank_vas.assign(2u * n_local, 0ULL);
            lp.down_expands.resize(n_local);
            lp.down_bank_vas.assign(n_local, 0ULL);

            const LayerRecs& lr = by_layer.at(lid);

            // Collect up/down SRAM bank VAs and per-tile expand launches first so Tight-M slot caches
            // and lazy fixed-bucket Dual-MME chain decisions work without allocating dead chain_slab entries.
            uint32_t up_mme_cnt = 0u;
            bool ok = true;
            for (const OpDispatchRecord* rec : lr.up) {
                if (rec->op_kind == StepOpKind::MME) {
                    uint32_t ti = 0u;
                    if (!parse_tile_index(rec->op_name, ti) || ti >= 2u * n_local) { ok = false; break; }
                    const auto wit = bufs.op_weight_vas.find(pfx + rec->op_name);
                    if (wit == bufs.op_weight_vas.end()) { ok = false; break; }
                    lp.up_bank_vas[ti] = wit->second;
                    ++up_mme_cnt;
                }
            }
            if (!ok || up_mme_cnt != 2u * n_local) {
                free_plan_chains(dev, pi);
                return nullptr;
            }
            if (use_fp8) {
                const auto& ple = parsed_fp8.at(lid);
                for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                    const uint32_t l     = ti / 2u;
                    const bool     is_w3 = (ti & 1u) != 0u;
                    const uint64_t cc_va = is_w3 ? fp8_scales.w3_code_va(lid, l) : fp8_scales.w1_code_va(lid, l);
                    const uint64_t cs_va = is_w3 ? fp8_scales.w3_scale_va(lid, l) : fp8_scales.w1_scale_va(lid, l);
                    lp.up_expands[ti].push_back(unpack_one(
                        fp8_scales.one_matrix_ref(ple.up[ti].is_swz, hidden),
                        UnpackSource{ple.up[ti].packed_va, ple.up[ti].scale_va, cc_va, cs_va, ple.up[ti].is_swz},
                        lp.up_bank_vas[ti], hidden, inter));
                }
            } else {
                for (const OpDispatchRecord* rec : lr.up) {
                    if (rec->op_kind != StepOpKind::TPC) continue;
                    uint32_t ti = 0u;
                    if (!parse_expand_tile_index(rec->op_name, ti) || ti >= 2u * n_local) { ok = false; break; }
                    const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec->tpc_kernel_name);
                    if (slot == nullptr) { ok = false; break; }
                    ::ge::TpcLaunchParams params{};
                    ::banz::core::use_kernel(*slot, params);
                    params.grid_size[0]       = rec->tpc_grid_x;
                    params.box_size[0]        = 1u;
                    if (!bufs.tpc_params_cb(*rec, params, &warn_err)) { ok = false; break; }
                    lp.up_expands[ti].push_back(params);
                }
                if (!ok) {
                    free_plan_chains(dev, pi);
                    return nullptr;
                }
            }

            uint32_t dn_mme_cnt = 0u;
            for (const OpDispatchRecord* rec : lr.down) {
                if (rec->op_kind == StepOpKind::MME) {
                    uint32_t ti = 0u;
                    if (!parse_tile_index(rec->op_name, ti) || ti >= n_local) { ok = false; break; }
                    const auto wit = bufs.op_weight_vas.find(pfx + rec->op_name);
                    if (wit == bufs.op_weight_vas.end()) { ok = false; break; }
                    lp.down_bank_vas[ti] = wit->second;
                    ++dn_mme_cnt;
                }
            }
            if (!ok || dn_mme_cnt != n_local) {
                free_plan_chains(dev, pi);
                return nullptr;
            }
            if (use_fp8) {
                const auto& ple = parsed_fp8.at(lid);
                for (uint32_t ti = 0u; ti < n_local; ++ti) {
                    lp.down_expands[ti].push_back(unpack_one(
                        fp8_scales.one_matrix_ref(ple.down[ti].is_swz, inter),
                        UnpackSource{ple.down[ti].packed_va, ple.down[ti].scale_va, fp8_scales.w2_code_va(lid, ti),
                                     fp8_scales.w2_scale_va(lid, ti), ple.down[ti].is_swz},
                        lp.down_bank_vas[ti], inter, hidden));
                }
            } else {
                for (const OpDispatchRecord* rec : lr.down) {
                    if (rec->op_kind != StepOpKind::TPC) continue;
                    uint32_t ti = 0u;
                    if (!parse_expand_tile_index(rec->op_name, ti) || ti >= n_local) { ok = false; break; }
                    const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec->tpc_kernel_name);
                    if (slot == nullptr) { ok = false; break; }
                    ::ge::TpcLaunchParams params{};
                    ::banz::core::use_kernel(*slot, params);
                    params.grid_size[0]       = rec->tpc_grid_x;
                    params.box_size[0]        = 1u;
                    if (!bufs.tpc_params_cb(*rec, params, &warn_err)) { ok = false; break; }
                    lp.down_expands[ti].push_back(params);
                }
                if (!ok) {
                    free_plan_chains(dev, pi);
                    return nullptr;
                }
            }

            const bool can_dual_up = pi.dual_up && n_local >= 1u &&
                                     lp.up_bank_vas[0] != 0ULL && lp.up_bank_vas[1] != 0ULL &&
                                     lp.up_bank_vas[0] != lp.up_bank_vas[1];
            const bool can_dual_dn = pi.dual_down && n_local >= 2u &&
                                     lp.down_bank_vas[0] != 0ULL && lp.down_bank_vas[1] != 0ULL &&
                                     lp.down_bank_vas[0] != lp.down_bank_vas[1];

            // Pre-cache remapped SRAM-slot expand params for Tight-M hot path (zero per-layer VA remap).
            if (pi.tight_m_ready) {
                if (lp.up_bank_vas.size() >= 2u && lp.up_bank_vas[0] != 0ULL && lp.up_bank_vas[1] != 0ULL &&
                    lp.up_bank_vas[0] != lp.up_bank_vas[1]) {
                    const uint64_t b0 = lp.up_bank_vas[0];
                    const uint64_t b1 = lp.up_bank_vas[1];
                    const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
                    const uint64_t fp8_tile_bytes = detail::align_up_256(uint64_t(hidden) * uint64_t(inter));
                    lp.up_quad_tile_bytes = fp8_tile_bytes;
                    lp.has_up_slot0       = true;
                    lp.up_expands_slot0.resize(2u * n_local);
                    bool all_up_single = true;
                    for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                        const uint64_t dst_va = ((ti & 1u) != 0u) ? b1 : b0;
                        lp.up_expands_slot0[ti].reserve(lp.up_expands[ti].size());
                        for (const auto& ep : lp.up_expands[ti]) {
                            lp.up_expands_slot0[ti].push_back(remap_tpc_sram_dst(ep, lp.up_bank_vas[ti], dst_va));
                        }
                        if (lp.up_expands_slot0[ti].size() != 1u) all_up_single = false;
                    }
                    if (all_up_single) {
                        lp.has_up_fast_slot0 = true;
                        lp.up_fast_slot0.resize(2u * n_local);
                        for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                            lp.up_fast_slot0[ti] = lp.up_expands_slot0[ti][0];
                        }
                    }
                    if (use_fp8 && bank_gap >= 2ULL * fp8_tile_bytes) {
                        lp.has_up_slot1 = true;
                        pi.quad_up      = pi.quad_up || can_dual_up;
                        lp.up_expands_slot1.resize(2u * n_local);
                        for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                            const uint64_t dst_va = ((ti & 1u) != 0u) ? (b1 + fp8_tile_bytes) : (b0 + fp8_tile_bytes);
                            lp.up_expands_slot1[ti].reserve(lp.up_expands[ti].size());
                            for (const auto& ep : lp.up_expands[ti]) {
                                lp.up_expands_slot1[ti].push_back(remap_tpc_sram_dst(ep, lp.up_bank_vas[ti], dst_va));
                            }
                        }
                        if (all_up_single) {
                            lp.has_up_fast_slot1 = true;
                            lp.up_fast_slot1.resize(2u * n_local);
                            for (uint32_t ti = 0u; ti < 2u * n_local; ++ti) {
                                lp.up_fast_slot1[ti] = lp.up_expands_slot1[ti][0];
                            }
                        }
                    }
                    if (use_fp8) {
                        const auto& ple = parsed_fp8.at(lid);
                        bool all_swz = (ple.up.size() >= 2u * n_local);
                        bool all_lin = (ple.up.size() >= 2u * n_local);
                        for (uint32_t e = 0u; e < n_local && (all_swz || all_lin); ++e) {
                            if (!ple.up[2u * e].is_swz || !ple.up[2u * e + 1u].is_swz) all_swz = false;
                            if (ple.up[2u * e].is_swz || ple.up[2u * e + 1u].is_swz) all_lin = false;
                        }
                        if (all_swz || (fp8_scales.unpack_is_fast_linear && all_lin && !fp8_scales.fast_f8_takes(false, hidden))) {
                            lp.has_up_dual_slot0 = true;
                            lp.up_dual_fast_slot0.reserve(n_local);
                            for (uint32_t e = 0u; e < n_local; ++e) {
                                const uint32_t t1 = 2u * e, t3 = t1 + 1u;
                                lp.up_dual_fast_slot0.push_back(unpack_pair(
                                    fp8_scales.fast_f8_swz_takes(all_swz, hidden) ? fp8_scales.fast_f8_swz : fp8_scales.unpack_ref(),
                                    UnpackSource{ple.up[t1].packed_va, ple.up[t1].scale_va,
                                                 fp8_scales.w1_code_va(lid, e), fp8_scales.w1_scale_va(lid, e)},
                                    b0,
                                    UnpackSource{ple.up[t3].packed_va, ple.up[t3].scale_va,
                                                 fp8_scales.w3_code_va(lid, e), 0ULL},
                                    b1, hidden, inter));
                            }
                            if (lp.has_up_slot1) {
                                lp.has_up_dual_slot1 = true;
                                lp.up_dual_fast_slot1.reserve(n_local);
                                for (uint32_t e = 0u; e < n_local; ++e) {
                                    ::ge::TpcLaunchParams p = lp.up_dual_fast_slot0[e];
                                    const uint64_t va0 = b0 + fp8_tile_bytes;
                                    const uint64_t va1 = b1 + fp8_tile_bytes;
                                    p.tensors[2].base_addr_low  = static_cast<uint32_t>(va0 & 0xFFFFFFFFULL);
                                    p.tensors[2].base_addr_high = static_cast<uint32_t>(va0 >> 32u);
                                    p.tensors[7].base_addr_low  = static_cast<uint32_t>(va1 & 0xFFFFFFFFULL);
                                    p.tensors[7].base_addr_high = static_cast<uint32_t>(va1 >> 32u);
                                    lp.up_dual_fast_slot1.push_back(std::move(p));
                                }
                            }
                            if (lp.has_up_slot1 && fp8_tile_bytes == uint64_t(hidden) * uint64_t(inter)) {
                                const uint64_t w_stride  = uint64_t(hidden / 2u) * uint64_t(inter);
                                const uint64_t sc_stride = uint64_t(hidden / 32u) * uint64_t(inter);
                                lp.up_pair_src.resize(n_local);
                                bool any_up_contig = false;
                                for (uint32_t e = 0u; e < n_local; ++e) {
                                    const uint32_t t1 = 2u * e, t3 = t1 + 1u;
                                    const uint64_t c1 = fp8_scales.w1_code_va(lid, e);
                                    const uint64_t c3 = fp8_scales.w3_code_va(lid, e);
                                    if (ple.up[t3].packed_va == ple.up[t1].packed_va + w_stride &&
                                        ple.up[t3].scale_va == ple.up[t1].scale_va + sc_stride &&
                                        c3 == c1 + uint64_t(inter)) {
                                        lp.up_pair_src[e] = CompactMoeLayerPlan::PairUnpackSrc{
                                            ple.up[t1].packed_va, ple.up[t1].scale_va, c1,
                                            fp8_scales.w1_scale_va(lid, e), true};
                                        any_up_contig = true;
                                    }
                                }
                                if (any_up_contig && n_local > 0u) {
                                    lp.up_pair_tmpl = unpack_pair(
                                        fp8_scales.fast_f8_swz_takes(all_swz, hidden) ? fp8_scales.fast_f8_swz : fp8_scales.unpack_ref(),
                                        UnpackSource{ple.up[0].packed_va, ple.up[0].scale_va,
                                                     fp8_scales.w1_code_va(lid, 0u), fp8_scales.w1_scale_va(lid, 0u)},
                                        b0,
                                        UnpackSource{ple.up[0].packed_va, ple.up[0].scale_va,
                                                     fp8_scales.w1_code_va(lid, 0u), 0ULL},
                                        b1, hidden, 2u * inter);
                                    lp.has_up_pair_tmpl = (lp.up_pair_tmpl.tensors.size() == 9u);
                                }
                            }
                        }
                    }
                }
                if (lp.down_bank_vas.size() >= 2u && lp.down_bank_vas[0] != 0ULL && lp.down_bank_vas[1] != 0ULL &&
                    lp.down_bank_vas[0] != lp.down_bank_vas[1]) {
                    const uint64_t b0 = lp.down_bank_vas[0];
                    const uint64_t b1 = lp.down_bank_vas[1];
                    const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
                    const uint64_t fp8_tile_bytes = detail::align_up_256(uint64_t(inter) * uint64_t(hidden));
                    lp.dn_quad_tile_bytes = fp8_tile_bytes;
                    const bool has_q = use_fp8 && bank_gap >= 2ULL * fp8_tile_bytes;
                    lp.has_dn_base_slots = true;
                    lp.has_dn_quad_slots = has_q;
                    if (has_q && can_dual_dn) pi.quad_down = true;
                    const uint64_t dslots[4] = {
                        b0, b1,
                        has_q ? (b0 + fp8_tile_bytes) : b0,
                        has_q ? (b1 + fp8_tile_bytes) : b1,
                    };
                    const uint32_t n_slot_cnt = has_q ? 4u : 2u;
                    bool all_dn_single = true;
                    for (uint32_t s = 0u; s < n_slot_cnt; ++s) {
                        lp.down_expands_slot[s].resize(n_local);
                        for (uint32_t e = 0u; e < n_local; ++e) {
                            lp.down_expands_slot[s][e].reserve(lp.down_expands[e].size());
                            for (const auto& ep : lp.down_expands[e]) {
                                lp.down_expands_slot[s][e].push_back(remap_tpc_sram_dst(ep, lp.down_bank_vas[e], dslots[s]));
                            }
                            if (lp.down_expands_slot[s][e].size() != 1u) all_dn_single = false;
                        }
                    }
                    if (all_dn_single) {
                        lp.has_dn_fast_base = true;
                        lp.has_dn_fast_quad = has_q;
                        for (uint32_t s = 0u; s < n_slot_cnt; ++s) {
                            lp.down_fast_slot[s].resize(n_local);
                            for (uint32_t e = 0u; e < n_local; ++e) {
                                lp.down_fast_slot[s][e] = lp.down_expands_slot[s][e][0];
                            }
                        }
                    }
                    if (use_fp8) {
                        const auto& ple = parsed_fp8.at(lid);
                        if (ple.down.size() >= n_local) {
                            lp.dn_pair_src.resize(n_local);
                            bool any_dn_dual = false;
                            for (uint32_t e = 0u; e < n_local; ++e) {
                                if (ple.down[e].is_swz ||
                                    (fp8_scales.unpack_is_fast_linear && !fp8_scales.fast_f8_takes(false, inter))) {
                                    lp.dn_pair_src[e] = CompactMoeLayerPlan::PairUnpackSrc{
                                        ple.down[e].packed_va, ple.down[e].scale_va,
                                        fp8_scales.w2_code_va(lid, e), fp8_scales.w2_scale_va(lid, e), true};
                                    any_dn_dual = true;
                                }
                            }
                            if (any_dn_dual && n_local > 0u) {
                                lp.dn_pair_tmpl = unpack_pair(
                                    UnpackKernelRef{fp8_scales.unpack_va, fp8_scales.unpack_hash, fp8_scales.unpack_small_vlm},
                                    UnpackSource{ple.down[0].packed_va, ple.down[0].scale_va,
                                                 fp8_scales.w2_code_va(lid, 0u), fp8_scales.w2_scale_va(lid, 0u)},
                                    b0,
                                    UnpackSource{ple.down[0].packed_va, ple.down[0].scale_va,
                                                 fp8_scales.w2_code_va(lid, 0u), 0ULL},
                                    b1, inter, hidden);
                                lp.has_dn_pair_tmpl = (lp.dn_pair_tmpl.tensors.size() == 9u);
                            }
                        }
                    }
                }
                // Allocate ping-pong SRAM activation tiles (`gu_sram[2]`, `act_f8_sram[2]`) strictly above
                // the 45 MiB Quad-SRAM weight banks for single-loop 3-OP SRAM pipelined MoE (`RMW3OP`).
                if (use_fp8 && lp.has_up_slot1 && lp.has_dn_quad_slots &&
                    lp.up_bank_vas.size() >= 2u && lp.down_bank_vas.size() >= 2u &&
                    lp.up_bank_vas[0] == lp.down_bank_vas[0] &&
                    lp.up_bank_vas[1] == lp.down_bank_vas[1] &&
                    lp.up_quad_tile_bytes == lp.dn_quad_tile_bytes &&
                    lp.up_quad_tile_bytes != 0ULL &&
                    sram_win.has_value() && sram_win->valid()) {
                    const uint64_t b0      = lp.up_bank_vas[0];
                    const uint64_t b1      = lp.up_bank_vas[1];
                    const uint64_t tile_b  = lp.up_quad_tile_bytes;
                    const uint64_t bank_lo = std::min(b0, b1);
                    const uint64_t bank_hi = std::max(b0, b1);
                    const uint64_t sram_lo = sram_win->base;
                    const uint64_t sram_hi = sram_win->base + sram_win->bytes;
                    if (bank_lo >= sram_lo && bank_hi >= bank_lo + 2ULL * tile_b &&
                        bank_hi + 2ULL * tile_b <= sram_hi) {
                        const uint64_t act_base = detail::align_up_256(bank_hi + 2ULL * tile_b);
                        const uint64_t avail    = (sram_hi > act_base) ? (sram_hi - act_base) : 0ULL;
                        static constexpr uint32_t kRmwMChoices[4] = {64u, 32u, 16u, 8u};
                        for (uint32_t cand_m : kRmwMChoices) {
                            const uint64_t gu_b  = detail::align_up_256(uint64_t(cand_m) * uint64_t(2u * inter) * 2ULL);
                            const uint64_t act_b = detail::align_up_256(uint64_t(cand_m) * uint64_t(inter));
                            const uint64_t need  = 2ULL * gu_b + 2ULL * act_b;
                            if (need <= avail) {
                                lp.rmw_sram_ready        = true;
                                lp.rmw_max_m             = cand_m;
                                lp.rmw_gu_sram_va[0]     = act_base;
                                lp.rmw_gu_sram_va[1]     = act_base + gu_b;
                                lp.rmw_act_f8_sram_va[0] = act_base + 2ULL * gu_b;
                                lp.rmw_act_f8_sram_va[1] = act_base + 2ULL * gu_b + act_b;
                                pi.rmw_sram_ready        = true;
                                pi.rmw_max_m             = (pi.rmw_max_m == 0u) ? cand_m : std::min(pi.rmw_max_m, cand_m);
                                break;
                            }
                        }
                    }
                }
            }

            // Defer fixed-bucket `lp.chain` preparation when Tight-M is active (saves ~65-80 MiB of
            // chain_slab HBM per bucket; built lazily on-demand if a layer ever overflows `lp.cap`).
            const bool defer_fixed_chain = tight_m_only_small ||
                                           (pi.tight_m_ready && compact_moe_lazy_fixed_chain_on() &&
                                            can_dual_up && can_dual_dn);
            if (defer_fixed_chain) {
                pi.lazy_fixed_chain = true;
            } else {
                std::vector<::ge::ChainOpSpec> ops;
                FixedWalk walk{can_dual_up ? nullptr : &lr.up, can_dual_dn ? nullptr : &lr.down};
                if (!fixed_chain_ops(pi, lp, lid, walk, ops)) {
                    free_plan_chains(dev, pi);
                    return nullptr;
                }
                pi.quad_up   = pi.quad_up || walk.quad_up;
                pi.quad_down = pi.quad_down || walk.quad_down;
                if (!dev.prepare_chain(ops, lp.chain, chain_opts, &warn_err)) {
                    if (rank == 0u) {
                        std::fprintf(stderr, "[WARN] compact_moe: L%d prepare_chain failed: %s (falling back to dense)\n",
                                     lid, warn_err.c_str());
                    }
                    free_plan_chains(dev, pi);
                    return nullptr;
                }
            }
            pi.layer_mask[static_cast<size_t>(lid)] = 1u;
            auto [ins_it, _] = pi.layers.emplace(lid, std::move(lp));
            pi.layer_lut[static_cast<size_t>(lid)] = &ins_it->second;
        }

        pi.usable = !pi.layers.empty();
        if (cm_slut_lu_on() && !slut_lu_admit(pi, rank)) free_plan_chains(dev, pi);
        if (pi.usable) {
            pi.first_layer_idx = lids.front();
            pi.last_layer_idx  = lids.back();
            for (const auto& kv : pi.layers) {
                if (pi.first_layer_idx < 0 || kv.first < pi.first_layer_idx) pi.first_layer_idx = kv.first;
                if (kv.first > pi.last_layer_idx) pi.last_layer_idx = kv.first;
            }
            if (guests != nullptr && eplb_applies(owner.tp_sharded, owner.world)) {
                const bool swz = !parsed_fp8.empty() && parsed_fp8.begin()->second.up.front().is_swz;
                eplb_bank.install(EplbGeometry::from_driver(d), rank, guests, swz, pi.use_fp8 ? &fp8_scales : nullptr, eplb_router);
            }
        }
        if (pi.usable && pi.use_fp8 && pi.tight_m_ready && hot_fp8_cache.want_hot_fp8()) {
            std::string hot_err;
            const uint64_t hot_va_before = hot_fp8_cache.slab_va();
            (void)hot_fp8_cache.ensure_initialized(dev, &d, &bufs, elfs_dir, pi, hidden, inter, rank, world, &hot_err);
            if (::banz::core::fresh_fill::fill_on() && hot_fp8_cache.slab_va() != hot_va_before &&
                hot_fp8_cache.populated_slots() == 0u) {
                fresh_notes.note(hot_fp8_cache.slab_va(), hot_fp8_cache.slab_bytes(), "hot fp8 slab");
            }
        }
        if (pi.usable && ::banz::core::fresh_fill::fill_on()) fill_fresh(dev, pi, rank);
        if (pi.usable && rank == 0u && !pi.logged) {
            pi.logged     = true;
            logged_active = true;
            std::fprintf(stderr,
                         "[INFO] compact_moe_mme: enabled (rows=%u, M_exp=%u, L=%u, cap=%u vs dense=%u, "
                         "layers=%zu, dtype=%s, unpack=%s, dual_mme=%s/%s, quad_sram=%u/%u, tight_m=%s[mask=0x%x,dual=0x%x/0x%x], "
                         "fixed_chain=%s, tail_scr=%u, fused_mid=%u, fused_gat=%u, pair_unpack=%u/%u, rmw3op=%u(max_m=%u), hot_fp8=%u/%u%s, small_m8=%u, eplb=%s)\n",
                         rows, m_exp, n_local, cap, rows * n_local, pi.layers.size(),
                         pi.use_fp8 ? "FP8_143" : "BF16",
                         fp8_scales.unpack_is_fast_linear
                             ? (fp8_scales.fast_f8_takes(false, hidden) ? "fast5_lin+fast_f8" : "fast5_lin")
                             : (fp8_scales.unpack_is_fast_swz ? "fast5_swz" : "swz_pc"),
                         pi.dual_up ? "on" : "off", pi.dual_down ? "on" : "off",
                         pi.quad_up ? 1u : 0u, pi.quad_down ? 1u : 0u,
                         pi.tight_m_ready ? "on" : "off",
                         static_cast<unsigned>(pi.tight_m_mask),
                         static_cast<unsigned>(pi.tight_dual_up),
                         static_cast<unsigned>(pi.tight_dual_down),
                         pi.lazy_fixed_chain ? "lazy" : "eager",
                         pi.uses_tail_scratch ? 1u : 0u,
                         (pi.use_fp8 && compact_moe_fused_mid_on() && (inter & 255u) == 0u && inter <= 6144u) ? 1u : 0u,
                         (pi.use_fp8 && compact_moe_fused_gather_f8_on()) ? 1u : 0u,
                         (pi.use_fp8 && compact_moe_pair_unpack_up_on(rows)) ? 1u : 0u,
                         (pi.use_fp8 && compact_moe_pair_unpack_down_on(rows)) ? 1u : 0u,
                         (pi.use_fp8 && pi.rmw_sram_ready && compact_moe_rmw3op_on() &&
                          (inter & 255u) == 0u && inter <= 6144u && rows <= 128u) ? 1u : 0u,
                         pi.rmw_max_m,
                         hot_fp8_cache.active() ? hot_fp8_cache.k_per_layer() : 0u, n_local,
                         (hot_fp8_cache.active() && !compact_moe_hot_per_layer_on() && !hot_fp8_cache.coverage_ok_for(n_local))
                             ? "[skip]"
                             : (hot_fp8_cache.active() && compact_moe_hot_per_layer_on() ? "[per_layer]" : ""),
                         ((compact_moe_small_m8_on() && rows <= 96u) || tight_m_only_small) ? 1u : 0u,
                         eplb_applies(owner.tp_sharded, owner.world) ? "on" : "off");
        }
        return pi.usable ? &pi : nullptr;
    }

    bool run_layer(::ge::DirectScalCard& dev, RankDriver& d, const CompactMoePlanIndex& pi, int32_t lid,
                   uint32_t rank, uint32_t /*world*/, uint32_t active_rows, std::string* err,
                   const MultiChunkMoeExecArgs* mc = nullptr) {
        static const bool prof_on = []() { const char* v = std::getenv("BANZ_DSV41_PROF_STEP"); return v && v[0] == '1'; }();
        const bool async_main_chain = async_main_chain_on();
        static const bool batch_ovf_on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_BATCH_OVF");
        static thread_local double p_d2h = 0, p_route = 0, p_h2d = 0, p_chain = 0, p_ovf = 0;
        static thread_local uint64_t p_ovf_n = 0, p_tm_rows = 0, p_tm_act_e = 0, p_tm_layers = 0;
        static thread_local uint64_t p_tm_ops = 0, p_tm_rs_ops = 0, p_hot_hits = 0, p_hot_tot = 0;
        static thread_local CmReuseProf p_reuse{};
        static thread_local CmTurnProf p_turn{};
        if (prof_on && rank == 0u && lid == pi.first_layer_idx) {
            p_d2h = p_route = p_h2d = p_chain = p_ovf = 0;
            p_ovf_n = p_tm_rows = p_tm_act_e = p_tm_layers = 0;
            p_tm_ops = p_tm_rs_ops = p_hot_hits = p_hot_tot = 0;
        }
        auto pt0 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto pms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        // Optional Hot-Expert FP8 HBM cache warmup/refresh at step start (~1 ns fast-path between refreshes).
        // When `BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER=1`, evaluate hot-FP8 eligibility per layer (supporting
        // skew-weighted variable k_L per layer); otherwise retain legacy global k/n_local >= min_pct gate.
        const CompactMoeOwner& own      = pi.owner;  // whose picks this plan takes (one owner world when TP-sharded)
        const bool hot_fp8_active_layer = hot_fp8_cache.active();
        const bool hot_fp8_per_layer    = compact_moe_hot_per_layer_on();
        const bool hot_fp8_step_active  = hot_fp8_active_layer &&
                                          (hot_fp8_per_layer || hot_fp8_cache.coverage_ok_for(pi.n_local));
        bool use_hot_fp8_tight_m        = hot_fp8_active_layer &&
                                          (!hot_fp8_per_layer && hot_fp8_cache.coverage_ok_for(pi.n_local));
        if (hot_fp8_step_active && lid == pi.first_layer_idx) {
            if (!hot_fp8_cache.maybe_refresh_at_step_start(dev, pi, rank, err)) return false;
        }

        const bool eplb_active_cfg = eplb_bank.is_registered() && !own.tp_sharded && own.world > 1u;
        if (eplb_active_cfg && lid == pi.first_layer_idx) note_holder_step(dev, rank, pi.layers.size());
        if (lid == pi.first_layer_idx) ecb_patch.renew_plans();

        const CompactMoeLayerPlan* lp_ptr =
            (lid >= 0 && static_cast<size_t>(lid) < pi.layer_lut.size())
                ? pi.layer_lut[static_cast<size_t>(lid)]
                : nullptr;
        const CompactMoeLayerPlan& lp = (lp_ptr != nullptr) ? *lp_ptr : pi.layers.at(lid);
        const std::vector<EplbLayerReplicaSlot>* rep_slots = nullptr;
        const EplbLayerMergedScales* merged_sc = nullptr;
        if (eplb_active_cfg && lid >= 0 && eplb_router.has_layer_replicas(static_cast<uint32_t>(lid)) &&
            eplb_router.plan() != nullptr) {
            rep_slots = eplb_bank.layer_slots_for(pi, lid, rank, fp8_scales, *eplb_router.plan());
            if (rep_slots != nullptr && !rep_slots->empty() && pi.use_fp8) {
                merged_sc = eplb_bank.merged_scales_for(lid, eplb_router.plan()->generation);
            }
        }
        if (eplb_router.holders_on() && lid >= 0 && eplb_router.has_layer_replicas(static_cast<uint32_t>(lid)) &&
            rep_slots == nullptr) {  // the other cards route this layer by the list: an owner path here runs twice
            if (err != nullptr) {
                *err = "core holder: L" + std::to_string(lid) + " copy slots not bound on rank " + std::to_string(rank);
            }
            return false;
        }
        const uint32_t n_slots = lp.n_local + (rep_slots != nullptr ? static_cast<uint32_t>(rep_slots->size()) : 0u);
        const bool has_merged_eplb_scales = (merged_sc != nullptr && merged_sc->total_slots >= n_slots);
        const uint32_t eff_n_local = has_merged_eplb_scales ? n_slots : lp.n_local;
        struct LayerBufOverlay {
            uint32_t rows             = 0u;
            uint32_t cap              = 0u;
            uint64_t ffn_in_q8_va     = 0ULL;
            uint64_t x_bkt_va         = 0ULL;
            uint64_t x_f8_va          = 0ULL;
            uint64_t act_f8_va        = 0ULL;
            uint64_t x_row_scale_va   = 0ULL;
            uint64_t act_row_scale_va = 0ULL;
            uint64_t moe_gu_va        = 0ULL;
            uint64_t moe_act_va       = 0ULL;
            uint64_t moe_rout_va      = 0ULL;
            uint64_t bkt_tok_va       = 0ULL;
            uint64_t ovf_tok_va       = 0ULL;
            uint64_t ovf_w_va         = 0ULL;
            uint64_t route_w_va       = 0ULL;
            uint64_t slot_row_va      = 0ULL;
            uint64_t dummy_sc_va      = 0ULL;
        };
        const LayerBufOverlay lb = (mc != nullptr)
            ? LayerBufOverlay{mc->total_rows, mc->cap, mc->ffn_in_q8_va, mc->x_bkt_va, mc->x_f8_va,
                              mc->act_f8_va, mc->x_row_scale_va, mc->act_row_scale_va, mc->moe_gu_va,
                              mc->moe_act_va, mc->moe_rout_va, mc->bkt_tok_va, mc->ovf_tok_va,
                              mc->ovf_w_va, mc->route_w_va, mc->slot_row_va, mc->dummy_sc_va}
            : LayerBufOverlay{lp.rows, lp.cap, lp.ffn_in_q8_va, lp.x_bkt_va, lp.x_f8_va,
                              lp.act_f8_va, lp.x_row_scale_va, lp.act_row_scale_va, lp.moe_gu_va,
                              lp.moe_act_va, lp.moe_rout_va, lp.bkt_tok_va, lp.ovf_tok_va,
                              lp.ovf_w_va, lp.route_w_va, lp.slot_row_va, lp.dummy_sc_va};
        const bool try_tight_m = pi.tight_m_ready && ((mc != nullptr) || compact_moe_tight_m_on(lb.rows));
        if (mc != nullptr && !try_tight_m) {
            if (err != nullptr) *err = "compact_moe: multi-chunk mode requires tight_m_ready";
            return false;
        }
        const bool can_async_main = (mc == nullptr || !mc->force_sync_chain) && async_main_chain && dev.has_async_chain();

        const size_t n_tk = size_t(lb.rows) * size_t(lp.top_k);
        const uint32_t eff_rows = (mc != nullptr) ? lb.rows : std::min(active_rows, lb.rows);
        const size_t n_eff_tk = size_t(eff_rows) * size_t(lp.top_k);
        const size_t ids_bytes = n_eff_tk * sizeof(int32_t);
        const size_t w_bytes   = n_eff_tk * sizeof(float);
        const size_t w_off     = (ids_bytes + 63u) & ~size_t(63u);

        auto finish_layer_epilogue = [&]() {
            if (hot_fp8_step_active && lid == pi.last_layer_idx) {
                hot_fp8_cache.on_step_complete();
            }
            if (prof_on && rank == 0u && lid == pi.last_layer_idx) {
                if (p_tm_layers > 0u) {
                    const double inv = 1.0 / static_cast<double>(p_tm_layers);
                    if (hot_fp8_step_active) {
                        ::banz::core::pipe::log_line(
                                     "[PROF_CM] rows=%u eff=%u M=%u d2h=%.1f route=%.1f h2d=%.1f chain=%.1f ovf=%.1f "
                                     "ovf_n=%llu tight_m=%llu avg_rows=%.0f/%u avg_act_e=%.1f/%u avg_ops=%.0f rs_ops=%.1f "
                                     "hot_fp8=%llu/%llu eplb_off=%llu tot=%.1f ms\n",
                                     lp.rows, eff_rows, lp.m_exp, p_d2h, p_route, p_h2d, p_chain, p_ovf,
                                     static_cast<unsigned long long>(p_ovf_n),
                                     static_cast<unsigned long long>(p_tm_layers),
                                     static_cast<double>(p_tm_rows) * inv, lp.cap,
                                     static_cast<double>(p_tm_act_e) * inv, lp.n_local,
                                     static_cast<double>(p_tm_ops) * inv,
                                     static_cast<double>(p_tm_rs_ops) * inv,
                                     static_cast<unsigned long long>(p_hot_hits),
                                     static_cast<unsigned long long>(p_hot_tot),
                                     static_cast<unsigned long long>(eplb_router.offloaded_tokens()),
                                     p_d2h + p_route + p_h2d + p_chain + p_ovf);
                    } else {
                        ::banz::core::pipe::log_line(
                                     "[PROF_CM] rows=%u eff=%u M=%u d2h=%.1f route=%.1f h2d=%.1f chain=%.1f ovf=%.1f "
                                     "ovf_n=%llu tight_m=%llu avg_rows=%.0f/%u avg_act_e=%.1f/%u avg_ops=%.0f rs_ops=%.1f "
                                     "eplb_off=%llu tot=%.1f ms\n",
                                     lp.rows, eff_rows, lp.m_exp, p_d2h, p_route, p_h2d, p_chain, p_ovf,
                                     static_cast<unsigned long long>(p_ovf_n),
                                     static_cast<unsigned long long>(p_tm_layers),
                                     static_cast<double>(p_tm_rows) * inv, lp.cap,
                                     static_cast<double>(p_tm_act_e) * inv, lp.n_local,
                                     static_cast<double>(p_tm_ops) * inv,
                                     static_cast<double>(p_tm_rs_ops) * inv,
                                     static_cast<unsigned long long>(eplb_router.offloaded_tokens()),
                                     p_d2h + p_route + p_h2d + p_chain + p_ovf);
                    }
                    p_reuse.print_step(lp.rows);
                    oncard_route.print_step(lp.rows);
                    p_turn.print_step(lp.rows);
                } else {
                    ::banz::core::pipe::log_line(
                                 "[PROF_CM] rows=%u eff=%u M=%u d2h=%.1f route=%.1f h2d=%.1f chain=%.1f ovf=%.1f "
                                 "ovf_n=%llu eplb_off=%llu tot=%.1f ms\n",
                                 lp.rows, eff_rows, lp.m_exp, p_d2h, p_route, p_h2d, p_chain, p_ovf,
                                 static_cast<unsigned long long>(p_ovf_n),
                                 static_cast<unsigned long long>(eplb_router.offloaded_tokens()),
                                 p_d2h + p_route + p_h2d + p_chain + p_ovf);
                }
            }
        };

        auto reset_host_buffers = [&]() {
            if (h_slot_row.size() != n_tk) h_slot_row.resize(n_tk);
            std::memset(h_slot_row.data(), 0xFF, n_tk * sizeof(int32_t));
            if (try_tight_m) {
                if (h_tm_counts.size() != n_slots) h_tm_counts.resize(n_slots);
                std::memset(h_tm_counts.data(), 0, static_cast<size_t>(n_slots) * sizeof(uint32_t));
                // Grow-only routed scratch buffer (never cleared/shrunk per layer -> eliminates 196 KiB/layer
                // TightMRoutedItem default-init inside `p_route` on b=2048!).
                if (h_tm_routed.size() < n_eff_tk) {
                    h_tm_routed.resize(n_eff_tk);
                }
            } else {
                if (h_bkt_tok.size() != lp.cap) h_bkt_tok.resize(lp.cap);
                if (h_bkt_w.size() != lp.cap) h_bkt_w.resize(lp.cap);
                if (h_counts.size() != lp.n_local) h_counts.resize(lp.n_local);
                std::memset(h_bkt_tok.data(), 0xFF, lp.cap * sizeof(int32_t));
                std::memset(h_bkt_w.data(), 0, lp.cap * sizeof(float));
                std::memset(h_counts.data(), 0, lp.n_local * sizeof(uint32_t));
                if (h_ovf_by_e.size() < n_slots) h_ovf_by_e.resize(n_slots);
            }
        };
        const int32_t* topk_ids_ptr = nullptr;
        const float*   topk_w_ptr   = nullptr;
        // The card placed this layer's rows (BANZ_CORE_MOE_ONCARD_ROUTE): the counts are here, the tables where the
        // launches read them, and the picks stay on the card.
        bool card_tables = false;
        if (mc == nullptr && oncard_route.pending(lid)) {
            reset_host_buffers();
            using Taken     = decltype(oncard_route)::Take;
            const Taken got = oncard_route.take(oncard_card.on(dev), lid, h_tm_counts.data(), h_tm_plan, err);
            if (got == Taken::kFailed) return false;
            card_tables = got == Taken::kCard;
        } else if (mc == nullptr) {
            oncard_route.note_host();
        }
        if (card_tables) {
            // Nothing to read.
        } else if (mc != nullptr) {
            reset_host_buffers();
            topk_ids_ptr = mc->host_topk_ids;
            topk_w_ptr   = mc->host_topk_w;
        } else if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL && w_off + w_bytes <= dev.scratch_bytes()) {
            uint64_t tgt = 0u;
            if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, dev.scratch_dev_va(), lp.topk_ids_va, ids_bytes,
                                       &tgt, err) ||
                !dev.submit_pdma_async(::ge::kPdmaDev2Host, dev.scratch_dev_va() + w_off, lp.topk_w_va, w_bytes,
                                       &tgt, err)) {
                return false;
            }
            // Hide host buffer clearing under the in-flight D2H PDMA transfer.
            reset_host_buffers();
            if (on_route_wait) on_route_wait(lid);
            stage1_images.prepare(dev);
            if (h_topk_ids.size() < n_eff_tk) h_topk_ids.resize(n_eff_tk);
            if (h_topk_w.size() < n_eff_tk) h_topk_w.resize(n_eff_tk);
            if (!dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt, 5000.0, err)) return false;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const auto* sb = static_cast<const uint8_t*>(dev.scratch_host_ptr());
            // Stream-copy out of WC/DMA-coherent host_shared scratch into L1/L2-cached RAM via VMOVNTDQA
            // so the routing scan never stalls on 4-byte uncached scalar reads (~8-9 ms saved on b=2048).
            copy_from_wc_scratch(h_topk_ids.data(), sb, ids_bytes);
            copy_from_wc_scratch(h_topk_w.data(), sb + w_off, w_bytes);
            topk_ids_ptr = h_topk_ids.data();
            topk_w_ptr   = h_topk_w.data();
        } else {
            reset_host_buffers();
            h_topk_ids.resize(n_eff_tk);
            h_topk_w.resize(n_eff_tk);
            if (!copy_d2h(dev, lp.topk_ids_va, h_topk_ids.data(), ids_bytes, err)) return false;
            if (!copy_d2h(dev, lp.topk_w_va, h_topk_w.data(), w_bytes, err)) return false;
            topk_ids_ptr = h_topk_ids.data();
            topk_w_ptr   = h_topk_w.data();
        }
        auto pt1 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt0;
        if (prof_on && rank == 0u) p_d2h += pms(pt0, pt1);
        if (mc == nullptr && ::banz::core::finite::guard_on()) {
            const bool bad = card_tables ? finite_latch.note_found(lid, oncard_route.head().first_bad_row,
                                                                   oncard_route.head().bad_rows, eff_rows)
                                         : finite_latch.note(lid, topk_w_ptr, eff_rows, lp.top_k);
            if (bad && on_bad_layer) on_bad_layer(lid);
        }

        if (!card_tables) {
            observe_routes(rank, pi.layers.size(), lid, lid == pi.first_layer_idx, topk_ids_ptr, eff_rows, lp.top_k);
        }

        bool any_ovf = false;
        const bool pow2_world = (own.world > 0u) && ((own.world & (own.world - 1u)) == 0u);
        const uint32_t w_mask = own.world - 1u;
        const uint32_t w_shift = pow2_world ? static_cast<uint32_t>(__builtin_ctz(own.world)) : 0u;
        const uint32_t top_k = lp.top_k;
        const uint32_t m_exp = lp.m_exp;
        const uint32_t n_local = lp.n_local;
        int32_t* const slot_row_p = h_slot_row.data();

        // Tight-M dynamic expert bucketing fast path: skips zero-count experts, packs active experts
        // (and EPLB replicas) at M in {8, 16, 32, 64, 128, 256} inside [0..cap), collapses all primary
        // post-MME rescales into ONE 24-TPC batched Mode-2 launch per phase, and runs ONE batched async
        // temp-chain with 4-slot quad-SRAM Dual-MME overlap and zero overflow passes.
        if (try_tight_m) {
            uint32_t* const tm_cnt_p = h_tm_counts.data();
            if (h_tm_routed.size() < n_eff_tk) h_tm_routed.resize(n_eff_tk);
            TightMRoutedItem* const r_dst = h_tm_routed.data();
            size_t h_tm_routed_cnt = 0u;
            if (card_tables) {
                h_tm_routed_cnt = oncard_route.head().routed;
            } else if (mc != nullptr) {
                if (rep_slots != nullptr) {
                    uint32_t r_out = 0u;
                    eplb_router.begin_holder_chunks(static_cast<uint32_t>(lid), topk_ids_ptr, mc->num_chunks,
                                                    mc->chunk_rows, mc->chunk_active_rows, top_k);
                    for (uint32_t c = 0u; c < mc->num_chunks; ++c) {
                        const uint32_t act = std::min(mc->chunk_active_rows[c], mc->chunk_rows);
                        if (act == 0u) continue;
                        const uint32_t row_base = c * mc->chunk_rows;
                        const size_t tk_base = size_t(row_base) * size_t(top_k);
                        eplb_router.route_layer(
                            static_cast<uint32_t>(lid), rank, topk_ids_ptr + tk_base, topk_w_ptr + tk_base,
                            act, top_k,
                            [&](uint32_t tk_local, uint32_t tok_local, uint32_t /*eid*/, uint32_t local_slot, float w) {
                                if (local_slot < n_slots) {
                                    ++tm_cnt_p[local_slot];
                                    r_dst[r_out++] = TightMRoutedItem{
                                        static_cast<uint32_t>(tk_base) + tk_local,
                                        static_cast<int32_t>(row_base + tok_local), w, local_slot};
                                }
                            });
                    }
                    eplb_router.end_holder_chunks();
                    h_tm_routed_cnt = static_cast<size_t>(r_out);
                } else {
                    h_tm_routed_cnt = static_cast<size_t>(collect_tight_m_routed_multi_chunk_into(
                        topk_ids_ptr, topk_w_ptr, mc->num_chunks, mc->chunk_rows, mc->chunk_active_rows,
                        top_k, own.rank, own.world, n_local, tm_cnt_p, r_dst));
                }
            } else if (rep_slots != nullptr) {
                uint32_t r_out = 0u;
                eplb_router.route_layer(
                    static_cast<uint32_t>(lid), rank, topk_ids_ptr, topk_w_ptr, eff_rows, top_k,
                    [&](uint32_t tk, uint32_t tok, uint32_t /*eid*/, uint32_t local_slot, float w) {
                        if (local_slot < n_slots) {
                            ++tm_cnt_p[local_slot];
                            r_dst[r_out++] = TightMRoutedItem{tk, static_cast<int32_t>(tok), w, local_slot};
                        }
                    });
                h_tm_routed_cnt = static_cast<size_t>(r_out);
            } else {
                h_tm_routed_cnt = static_cast<size_t>(collect_tight_m_routed_into(
                    topk_ids_ptr, topk_w_ptr, eff_rows, top_k, own.rank, own.world, n_local, tm_cnt_p, r_dst));
            }
            if (hot_fp8_active_layer) {
                hot_fp8_cache.record_layer_counts(lid, tm_cnt_p, n_local);
                if (hot_fp8_per_layer) {
                    use_hot_fp8_tight_m = hot_fp8_cache.layer_hot_eligible(
                        lid, n_local, tm_cnt_p, static_cast<uint32_t>(h_tm_routed_cnt));
                }
            }
            if (prof_on && rank == 0u) {
                const HotFp8LayerState* reuse_hot = hot_fp8_cache.layer_state(lid);
                p_reuse.note_layer(lid, tm_cnt_p, n_local, [&](uint32_t e) {
                    HotFp8ExpertSlot sl{};
                    return hot_fp8_cache.lookup_in_layer_slot(reuse_hot, lid, e, sl);
                });
            }

            const bool    use_small_m8     = small_heights(lp, lb.rows, mc != nullptr);
            const uint8_t eff_tight_m_mask = tight_heights(pi, use_small_m8);

            // take() left the plan of the card's tables in h_tm_plan.
            if (card_tables || build_tight_m_plan(n_slots, lb.cap, eff_tight_m_mask, tm_cnt_p, h_tm_plan,
                                                  has_merged_eplb_scales ? 0u : lp.n_local)) {
                const uint32_t total_rows = h_tm_plan.total_packed_rows;
                const uint32_t n_eg       = h_tm_plan.active_experts;
                // Prepared stage 1 images want shapes that repeat: resident groups last, the gather over whole classes
                // of rows (the rows past the plan's are pad rows). Off: the plan and the gather as they are.
                const bool stage1_kept = mc == nullptr && !card_tables && can_async_main && patched_stage1_mode() != 0u;
                if (stage1_kept) {
                    const HotFp8LayerState* st = use_hot_fp8_tight_m ? hot_fp8_cache.layer_state(lid) : nullptr;
                    mark_resident(h_tm_plan, n_slots, h_stage1_resident, [&](uint32_t e) {
                        HotFp8ExpertSlot sl{};
                        return use_hot_fp8_tight_m && hot_fp8_cache.lookup_in_layer_slot(st, lid, e, sl);
                    });
                    order_resident_last(h_tm_plan, h_stage1_resident.data(), n_slots,
                                        has_merged_eplb_scales ? 0u : lp.n_local, h_stage1_order);
                }
                const uint32_t gather_class = stage1_gather_class(total_rows, kStage1GatherStep);
                const uint32_t gather_rows  = stage1_kept && gather_class <= lb.cap ? gather_class : total_rows;
                if (mc != nullptr) {
                    if (mc->out_packed_rows != nullptr) *mc->out_packed_rows = total_rows;
                    if (mc->out_active_experts != nullptr) *mc->out_active_experts = n_eg;
                }
                if (prof_on && rank == 0u) {
                    ++p_tm_layers;
                    p_tm_rows  += total_rows;
                    p_tm_act_e += n_eg;
                }

                if (total_rows == 0u) {
                    auto pt2 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt1;
                    if (prof_on && rank == 0u) p_route += pms(pt1, pt2);
                    const size_t b_sr = n_tk * sizeof(int32_t);
                    if (!card_tables && !copy_h2d(dev, lb.slot_row_va, slot_row_p, b_sr, err)) return false;
                    auto pt3 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt2;
                    if (prof_on && rank == 0u) p_h2d += pms(pt2, pt3);
                    finish_layer_epilogue();
                    return true;
                }

                uint64_t swiglu_va        = pi.swiglu_va;
                uint64_t swiglu_hash      = pi.swiglu_hash;
                bool     swiglu_small_vlm = pi.swiglu_small_vlm;
                if (swiglu_va == 0ULL) {
                    const ::ge::TpcKernelSlot* swiglu_slot =
                        d.executor().tpc_registry().find(expert_kernel_names().swiglu);
                    if (swiglu_slot == nullptr) {
                        if (err != nullptr) *err = "compact_moe: missing swiglu kernel for tight_m";
                        return false;
                    }
                    ::banz::core::use_kernel(*swiglu_slot, {swiglu_va, swiglu_hash, swiglu_small_vlm});
                }

                const bool use_batch_rescale = pi.use_fp8 && tight_m_batch_rescale_on() &&
                                               gather_va != 0ULL &&
                                               ((2u * lp.inter) & 127u) == 0u &&
                                               (lp.hidden & 127u) == 0u;

                if (h_bkt_tok.size() < gather_rows) h_bkt_tok.resize(gather_rows);
                std::fill(h_bkt_tok.begin() + total_rows, h_bkt_tok.begin() + gather_rows, -1);
                if (h_bkt_w.size() < total_rows) h_bkt_w.resize(total_rows);
                if (use_batch_rescale && h_tm_bkt_exp.size() < total_rows) h_tm_bkt_exp.resize(total_rows);
                if (!card_tables) {
                    scatter_tight_m_tokens_span(h_tm_plan, n_slots, r_dst, h_tm_routed_cnt, h_tm_write_cur,
                                                h_bkt_tok.data(), h_bkt_w.data(), slot_row_p, n_tk,
                                                /*clear_slot_row=*/false,
                                                use_batch_rescale ? h_tm_bkt_exp.data() : nullptr,
                                                eff_n_local);
                }

                auto pt2 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt1;
                if (prof_on && rank == 0u) p_route += pms(pt1, pt2);

                const size_t b_tok   = static_cast<size_t>(gather_rows) * sizeof(int32_t);
                const size_t b_w     = static_cast<size_t>(total_rows) * sizeof(float);
                const size_t b_sr    = n_tk * sizeof(int32_t);
                const size_t b_exp   = use_batch_rescale ? (static_cast<size_t>(total_rows) * sizeof(int32_t)) : 0u;
                // Coalesce [bkt_tok | route_w | bkt_exp] into ONE contiguous 256B-aligned H2D PDMA
                // at `lp.bkt_tok_va` (which has 3 * align_up_256(cap * 4) contiguous bytes across
                // bkt_tok_va / ovf_tok_va / ovf_w_va), cutting 4 PDMA doorbells/layer -> 2.
                const uint64_t cap_b      = detail::align_up_256(uint64_t(lb.cap) * sizeof(int32_t));
                const size_t   tm_off_w   = static_cast<size_t>(detail::align_up_256(b_tok));
                const size_t   tm_off_exp = tm_off_w + static_cast<size_t>(detail::align_up_256(b_w));
                const size_t   tm_meta_b  = tm_off_exp + b_exp;
                // The card's tables lie apart (weights at route_w_va, experts at ovf_tok_va): it cannot know the packed form.
                const bool     pack_meta_h2d = !card_tables &&
                    (lb.ovf_tok_va == lb.bkt_tok_va + cap_b) &&
                    (lb.ovf_w_va == lb.ovf_tok_va + cap_b) &&
                    (static_cast<uint64_t>(tm_meta_b) <= 3ULL * cap_b);
                const uint64_t tm_w_base_va   = pack_meta_h2d ? (lb.bkt_tok_va + tm_off_w) : lb.route_w_va;
                const uint64_t tm_exp_base_va = pack_meta_h2d ? (lb.bkt_tok_va + tm_off_exp) : lb.ovf_tok_va;

                const size_t off_w   = pack_meta_h2d ? tm_off_w : ((b_tok + 63u) & ~size_t(63u));
                const size_t off_exp = pack_meta_h2d ? tm_off_exp : ((off_w + b_w + 63u) & ~size_t(63u));
                const size_t off_sr  = (off_exp + b_exp + 63u) & ~size_t(63u);
                const size_t h2d_tot = off_sr + b_sr;
                const bool can_async_h2d = !card_tables &&
                                           (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                                            h2d_tot <= dev.scratch_bytes());
                uint64_t h2d_tgt = 0u;
                if (can_async_h2d) {
                    auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
                    std::memcpy(sb, h_bkt_tok.data(), b_tok);
                    std::memcpy(sb + off_w, h_bkt_w.data(), b_w);
                    if (b_exp > 0u) {
                        std::memcpy(sb + off_exp, h_tm_bkt_exp.data(), b_exp);
                    }
                    std::memcpy(sb + off_sr, slot_row_p, b_sr);
                    __atomic_thread_fence(__ATOMIC_RELEASE);
                    if (pack_meta_h2d) {
                        if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.bkt_tok_va, dev.scratch_dev_va(),
                                                   tm_meta_b, &h2d_tgt, err) ||
                            !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.slot_row_va,
                                                   dev.scratch_dev_va() + off_sr, b_sr, &h2d_tgt, err)) {
                            return false;
                        }
                    } else {
                        if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.bkt_tok_va, dev.scratch_dev_va(), b_tok,
                                                   &h2d_tgt, err) ||
                            !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.route_w_va, dev.scratch_dev_va() + off_w,
                                                   b_w, &h2d_tgt, err) ||
                            !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.slot_row_va,
                                                   dev.scratch_dev_va() + off_sr, b_sr, &h2d_tgt, err) ||
                            (b_exp > 0u &&
                             !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lb.ovf_tok_va,
                                                    dev.scratch_dev_va() + off_exp, b_exp, &h2d_tgt, err))) {
                            return false;
                        }
                    }
                }

                const uint64_t h_row_bytes   = uint64_t(lp.hidden) * 2ULL;
                const uint64_t up_row_bytes  = uint64_t(2u * lp.inter) * 2ULL;
                const uint64_t act_row_bytes = uint64_t(lp.inter) * 2ULL;
                // The layer's expert table for the core job program: w1 and w3 as two up parts side by side in one
                // row, FP8 or BF16 inputs, BF16 outputs.
                ExpertSpec tm_spec;
                tm_spec.hidden   = lp.hidden;
                tm_spec.inter    = lp.inter;
                tm_spec.up_parts = 2u;
                tm_spec.a_bytes  = pi.use_fp8 ? 1u : 2u;
                tm_spec.c_bytes  = 2u;
                const JobBuffers tm_bufs{pi.use_fp8 ? lb.x_f8_va : lb.x_bkt_va, lb.moe_gu_va, 0u,
                                         pi.use_fp8 ? lb.act_f8_va : lb.moe_act_va, lb.moe_rout_va};

                static const bool tm_pipe_on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_OVF_PIPE");

                struct TmOpsScopeRecycler {
                    std::vector<::ge::ChainOpSpec>& ops;
                    std::vector<PooledTpcVecs>&     pool;
                    ~TmOpsScopeRecycler() noexcept { recycle_tm_ops(ops, pool); }
                } tm_recycler{h_tm_ops, h_tm_tpc_pool};

                enum class TightMChainPhase : uint8_t {
                    kAll,
                    kGatherAndUpHead,
                    kUpTailAndMid,
                    kUpTailMidDownRescale,
                    kDownAndRescale,
                    kUpOnly,
                    kMidOnly,
                    kDownOnly,
                    kDownRescaleOnly,
                };

                // Check eligibility for Single-Loop 3-OP SRAM Pipelined MoE (`BANZ_DSV41_COMPACT_MOE_RMW3OP=1`):
                // eliminates the full-layer Up->Mid->Down barrier and HBM round-trips of `gu` and `act_f8`
                // for small-batch decode (`rows <= 128`) by keeping ping-pong `gu_sram[2]` + `act_f8_sram[2]`
                // hot in 48 MiB SRAM alongside the 45 MiB Quad-SRAM weight slots.
                bool can_rmw3op_layer = false;
                if (mc == nullptr && compact_moe_rmw3op_on() && pi.use_fp8 && lp.rmw_sram_ready && lb.rows <= 128u &&
                    use_batch_rescale && compact_moe_fused_mid_on() &&
                    (lp.inter & 255u) == 0u && lp.inter <= 6144u &&
                    lp.act_row_scale_va >= lp.x_row_scale_va &&
                    ((lp.act_row_scale_va - lp.x_row_scale_va) & 3ULL) == 0ULL &&
                    ((lp.act_row_scale_va - lp.x_row_scale_va) / sizeof(float)) <= 0xFFFFFFFFULL &&
                    lp.up_bank_vas.size() >= 2u && lp.down_bank_vas.size() >= 2u &&
                    lp.up_bank_vas[0] != 0ULL && lp.up_bank_vas[1] != 0ULL &&
                    lp.up_bank_vas[0] != lp.up_bank_vas[1] &&
                    lp.up_bank_vas[0] == lp.down_bank_vas[0] &&
                    lp.up_bank_vas[1] == lp.down_bank_vas[1] &&
                    lp.has_up_slot1 && lp.has_dn_quad_slots && n_eg > 0u) {
                    uint8_t all_bmask = 0u;
                    bool all_chunks_fit = true;
                    for (uint32_t gi = 0u; gi < n_eg; ++gi) {
                        const TightMExpertGroup& eg = h_tm_plan.groups[gi];
                        if (eg.chunk_end != eg.chunk_beg + 1u) {
                            all_chunks_fit = false;
                            break;
                        }
                        const uint32_t mr = h_tm_plan.chunks[eg.chunk_beg].m_rows;
                        const int bi = tight_m_bucket_idx(mr);
                        if (bi < 0 || mr > lp.rmw_max_m) {
                            all_chunks_fit = false;
                            break;
                        }
                        all_bmask |= static_cast<uint8_t>(1u << bi);
                    }
                    if (all_chunks_fit && all_bmask != 0u &&
                        ((pi.tight_dual_up & all_bmask) == all_bmask) &&
                        ((pi.tight_m_mask & all_bmask) == all_bmask)) {
                        can_rmw3op_layer = true;
                    }
                }

                uint32_t built_rs_ops   = 0u;
                uint32_t built_hot_hits = 0u;
                uint32_t built_hot_tot  = 0u;
                // Turn overlap bit 1: stage 1 records the expert it pre-unpacked; only the Up tail chain built next may
                // take it, every other build drops it (fallback rebuilds unpack again, which is always correct).
                CmUpPreload tm_up_preload{};
                const uint32_t turn_mode = cm_turn_overlap_mode();
                auto build_tight_m_ops_range = [&](uint32_t eg_beg, uint32_t eg_end,
                                                   TightMChainPhase phase = TightMChainPhase::kAll) {
                    const CmTurnRole turn_role = cm_turn_role(
                        phase == TightMChainPhase::kGatherAndUpHead, phase == TightMChainPhase::kUpOnly,
                        phase == TightMChainPhase::kUpTailMidDownRescale ||
                            phase == TightMChainPhase::kUpTailAndMid);
                    const bool turn_is_tail = turn_role.takes;
                    const CmUpPreload turn_pre = turn_is_tail ? tm_up_preload : CmUpPreload{};
                    tm_up_preload = CmUpPreload{};
                    const auto& groups      = h_tm_plan.groups;
                    const auto& chunks      = h_tm_plan.chunks;
                    const uint32_t sub_eg   = eg_end - eg_beg;
                    const uint32_t base_row = groups[eg_beg].row_off;
                    const uint32_t sub_rows = (groups[eg_end - 1u].row_off + groups[eg_end - 1u].total_rows) - base_row;

                    const bool do_gather  = (phase == TightMChainPhase::kAll ||
                                             phase == TightMChainPhase::kGatherAndUpHead);
                    const bool do_up      = (phase == TightMChainPhase::kAll ||
                                             phase == TightMChainPhase::kGatherAndUpHead ||
                                             phase == TightMChainPhase::kUpTailAndMid ||
                                             phase == TightMChainPhase::kUpTailMidDownRescale ||
                                             phase == TightMChainPhase::kUpOnly);
                    const bool do_mid     = (phase == TightMChainPhase::kAll ||
                                             phase == TightMChainPhase::kUpTailAndMid ||
                                             phase == TightMChainPhase::kUpTailMidDownRescale ||
                                             phase == TightMChainPhase::kMidOnly);
                    const bool do_down    = (phase == TightMChainPhase::kAll ||
                                             phase == TightMChainPhase::kUpTailMidDownRescale ||
                                             phase == TightMChainPhase::kDownAndRescale ||
                                             phase == TightMChainPhase::kDownOnly);
                    const bool do_dn_rs   = pi.use_fp8 && (phase == TightMChainPhase::kAll ||
                                                           phase == TightMChainPhase::kUpTailMidDownRescale ||
                                                           phase == TightMChainPhase::kDownAndRescale ||
                                                           phase == TightMChainPhase::kDownRescaleOnly);
                    const bool full_span     = (phase != TightMChainPhase::kAll);
                    const bool full_down     = (phase == TightMChainPhase::kUpTailMidDownRescale);
                    const uint32_t dn_eg_beg = full_down ? 0u : eg_beg;
                    const uint32_t dn_eg_end = full_down ? n_eg : eg_end;
                    const uint32_t dn_sub_eg = dn_eg_end - dn_eg_beg;
                    const uint32_t span_eg_beg   = full_span ? 0u : eg_beg;
                    const uint32_t span_eg_end   = full_span ? n_eg : eg_end;
                    const uint32_t span_base_row = full_span ? 0u : base_row;
                    const uint32_t span_rows     = full_span ? total_rows : sub_rows;
                    const uint32_t gat_rows      = phase == TightMChainPhase::kGatherAndUpHead ? gather_rows : span_rows;

                    recycle_tm_ops(h_tm_ops, h_tm_tpc_pool);
                    const size_t est_ops = size_t(sub_eg) * (do_up ? 4u : 0u) +
                                           size_t(dn_sub_eg) * (do_down ? 2u : 0u) +
                                           (use_batch_rescale ? 16u : size_t(span_eg_end - span_eg_beg) * 3u + 16u);
                    if (h_tm_ops.capacity() < est_ops) h_tm_ops.reserve(est_ops);
                    auto& ops = h_tm_ops;
                    uint8_t prev_grp = 0xFFu;
                    bool seen_mme = false;
                    ::ge::ChainBarrierMode group_wait = ::ge::ChainBarrierMode::kNone;
                    built_rs_ops   = 0u;
                    built_hot_hits = 0u;
                    built_hot_tot  = do_up ? sub_eg : 0u;

                    auto begin_tpc_op = [&](::ge::ChainBarrierMode w, bool same,
                                            int32_t explicit_tpc = -1) -> ::ge::TpcLaunchParams& {
                        ::ge::ChainOpSpec& cop = alloc_tpc_slot(ops, h_tm_tpc_pool);
                        if (w == ::ge::ChainBarrierMode::kWaitMme && !seen_mme) w = ::ge::ChainBarrierMode::kNone;
                        cop.wait_before = w;
                        if (same) {
                            cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                        } else {
                            group_wait = w;
                        }
                        if (explicit_tpc >= 0) {
                            cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpExplicitTpcStart);
                            cop.tpc_start_engine = static_cast<uint8_t>(explicit_tpc);
                        }
                        prev_grp = ::ge::kScalGroupTpc;
                        return cop.tpc;
                    };
                    auto begin_tpc_pipe = [&](TilePipe pipe, uint8_t bank) -> ::ge::TpcLaunchParams& {
                        bool same = false;
                        ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_grp, group_wait, same);
                        return begin_tpc_op(w, same);
                    };
                    auto push_tpc_copy = [&](const ::ge::TpcLaunchParams& p, ::ge::ChainBarrierMode w, bool same,
                                             int32_t explicit_tpc = -1) {
                        copy_tpc_params_into(begin_tpc_op(w, same, explicit_tpc), p);
                    };
                    auto push_mme_raw = [&](const ::ge::MmeDescriptorTemplate* tmpl,
                                            const CompactMmeFootprint& fp,
                                            uint64_t a, uint64_t b, uint64_t c,
                                            ::ge::ChainBarrierMode w, bool same) {
                        ops.emplace_back();
                        ::ge::ChainOpSpec& cop = ops.back();
                        cop.engine_group = ::ge::kScalGroupMme;
                        cop.wait_before  = w;
                        if (same) {
                            cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                        } else {
                            group_wait = w;
                        }
                        cop.mme_tmpl   = tmpl;
                        cop.mme_addr_a = a;
                        cop.mme_addr_b = b;
                        cop.mme_addr_c = c;
                        stamp_compact_mme_footprint_fast(cop, fp);
                        prev_grp = ::ge::kScalGroupMme;
                        seen_mme = true;
                    };
                    auto push_mme_pipe = [&](const ::ge::MmeDescriptorTemplate* tmpl,
                                             const CompactMmeFootprint& fp,
                                             uint64_t a, uint64_t b, uint64_t c,
                                             TilePipe pipe, uint8_t bank) {
                        bool same = false;
                        ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_grp, group_wait, same);
                        push_mme_raw(tmpl, fp, a, b, c, w, same);
                    };

                    auto emit_exp_direct = [&](const std::vector<::ge::TpcLaunchParams>& exps,
                                               ::ge::ChainBarrierMode w,
                                               bool first_same) {
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            push_tpc_copy(exps[j], w, (j == 0u) ? first_same : true);
                        }
                    };
                    auto emit_exp_to_slot_inplace = [&](const std::vector<::ge::TpcLaunchParams>& exps,
                                                        uint64_t orig_va,
                                                        uint64_t dst_slot,
                                                        ::ge::ChainBarrierMode w,
                                                        bool first_same) {
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            ::ge::TpcLaunchParams& dst = begin_tpc_op(w, (j == 0u) ? first_same : true);
                            copy_tpc_params_into(dst, exps[j]);
                            patch_tpc_sram_dst_inplace(dst, orig_va, dst_slot);
                        }
                    };

                    // Dedicated per-SRAM-slot SOBs for true 4-slot Quad-SRAM TPC/MME ping-pong overlap.
                    // Legacy non-explicit ops (Phase 1 gather/quant, rescales, Phase 3 SwiGLU/quant) signal
                    // TPC SOB 0 (mask bit 0) and MME SOB 0; Quad-SRAM slots s in [0..3] use TPC SOBs 1..4
                    // and MME SOBs 1..4 (mask bits 17..20) so Bank A and Bank B run concurrently with zero
                    // false cross-bank serialization.
                    constexpr uint32_t kWaitLegacyTpc0 = 1u << 0;
                    auto slot_tpc_sob  = [](uint32_t s) noexcept -> uint8_t { return static_cast<uint8_t>(1u + s); };
                    auto slot_mme_sob  = [](uint32_t s) noexcept -> uint8_t { return static_cast<uint8_t>(1u + s); };
                    auto slot_tpc_wait = [](uint32_t s) noexcept -> uint32_t { return 1u << (1u + s); };
                    auto slot_mme_wait = [](uint32_t s) noexcept -> uint32_t {
                        return 1u << (::ge::ChainSyncConfig::kNumTpcSobs + 1u + s);
                    };
                    auto begin_tpc_explicit = [&](uint8_t sig_slot, uint32_t wait_mask) -> ::ge::TpcLaunchParams& {
                        ::ge::ChainOpSpec& cop = alloc_tpc_slot(ops, h_tm_tpc_pool);
                        cop.wait_before     = ::ge::ChainBarrierMode::kNone;
                        cop.flags           = ::ge::kChainOpExplicitSobSlots;
                        cop.signal_sob_slot = sig_slot;
                        cop.wait_sob_mask   = wait_mask;
                        prev_grp            = ::ge::kScalGroupTpc;
                        return cop.tpc;
                    };
                    auto push_mme_explicit = [&](const ::ge::MmeDescriptorTemplate* tmpl,
                                                 const CompactMmeFootprint& fp,
                                                 uint64_t a, uint64_t b, uint64_t c,
                                                 uint8_t sig_slot, uint32_t wait_mask) {
                        ops.emplace_back();
                        ::ge::ChainOpSpec& cop = ops.back();
                        cop.engine_group    = ::ge::kScalGroupMme;
                        cop.wait_before     = ::ge::ChainBarrierMode::kNone;
                        cop.flags           = ::ge::kChainOpExplicitSobSlots;
                        cop.signal_sob_slot = sig_slot;
                        cop.wait_sob_mask   = wait_mask;
                        cop.mme_tmpl        = tmpl;
                        cop.mme_addr_a      = a;
                        cop.mme_addr_b      = b;
                        cop.mme_addr_c      = c;
                        stamp_compact_mme_footprint_fast(cop, fp);
                        prev_grp = ::ge::kScalGroupMme;
                        seen_mme = true;
                    };
                    auto emit_exp_direct_explicit = [&](const std::vector<::ge::TpcLaunchParams>& exps,
                                                        uint8_t sig_slot, uint32_t wait_mask) {
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            copy_tpc_params_into(begin_tpc_explicit(sig_slot, (j == 0u) ? wait_mask : 0u), exps[j]);
                        }
                    };
                    auto emit_exp_to_slot_inplace_explicit = [&](const std::vector<::ge::TpcLaunchParams>& exps,
                                                                 uint64_t orig_va, uint64_t dst_slot,
                                                                 uint8_t sig_slot, uint32_t wait_mask) {
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            ::ge::TpcLaunchParams& dst = begin_tpc_explicit(sig_slot, (j == 0u) ? wait_mask : 0u);
                            copy_tpc_params_into(dst, exps[j]);
                            patch_tpc_sram_dst_inplace(dst, orig_va, dst_slot);
                        }
                    };

                    auto get_up_exp = [&](uint32_t e_id, bool is_w3,
                                          const std::vector<::ge::TpcLaunchParams>*& exps,
                                          uint64_t& orig_va) noexcept {
                        if (e_id < lp.n_local) {
                            const uint32_t ti = e_id * 2u + (is_w3 ? 1u : 0u);
                            exps    = &lp.up_expands[ti];
                            orig_va = lp.up_bank_vas[ti];
                        } else {
                            const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                            exps    = is_w3 ? &rs.w3_expands : &rs.w1_expands;
                            orig_va = is_w3 ? rs.up_w3_bank_va : rs.up_w1_bank_va;
                        }
                    };
                    auto get_dn_exp = [&](uint32_t e_id,
                                          const std::vector<::ge::TpcLaunchParams>*& exps,
                                          uint64_t& orig_va) noexcept {
                        if (e_id < lp.n_local) {
                            exps    = &lp.down_expands[e_id];
                            orig_va = lp.down_bank_vas[e_id];
                        } else {
                            const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                            exps    = &rs.w2_expands;
                            orig_va = rs.dn_w2_bank_va;
                        }
                    };

                    // Matrix job addresses from the core job program's table (tm_spec, tm_bufs).
                    auto up_a_va = [&](const TightMChunk& ch) noexcept -> uint64_t {
                        return ::banz::core::experts::up_a_va(tm_spec, tm_bufs, ch.row_off);
                    };
                    auto up_c_va = [&](const TightMChunk& ch, bool is_w3) noexcept -> uint64_t {
                        return ::banz::core::experts::up_c_va(tm_spec, tm_bufs, ch.row_off, is_w3 ? 1u : 0u);
                    };
                    auto dn_a_va = [&](const TightMChunk& ch) noexcept -> uint64_t {
                        return ::banz::core::experts::down_a_va(tm_spec, tm_bufs, ch.row_off);
                    };
                    auto dn_c_va = [&](const TightMChunk& ch) noexcept -> uint64_t {
                        return ::banz::core::experts::down_c_va(tm_spec, tm_bufs, ch.row_off);
                    };
                    auto up_w1_va = [&](const TightMChunk& ch) noexcept -> uint64_t { return up_c_va(ch, false); };
                    auto up_w3_va = [&](const TightMChunk& ch) noexcept -> uint64_t { return up_c_va(ch, true); };

                    // One expert's matrix jobs on the weights at `b`, a job a row chunk, each on the template of its
                    // chunk's size. With slots of their own: the first waits for `after`, all signal `sig_slot`.
                    auto mme_after = [&](const TightMExpertGroup& g, const auto& tmpls, const auto& fps, const auto& a_of,
                                         uint64_t b, const auto& c_of, uint8_t sig_slot, uint32_t after) {
                        for (uint32_t ci = g.chunk_beg; ci < g.chunk_end; ++ci, after = 0u) {
                            const TightMChunk& ch = chunks[ci];
                            const int bi = tight_m_bucket_idx(ch.m_rows);
                            push_mme_explicit(&tmpls[bi], fps[bi], a_of(ch), b, c_of(ch), sig_slot, after);
                        }
                    };
                    // In turns: all run beside each other, the first beside the launch before it only with `beside`.
                    auto mme_beside = [&](const TightMExpertGroup& g, const auto& tmpls, const auto& fps, const auto& a_of,
                                          uint64_t b, const auto& c_of, bool beside) {
                        for (uint32_t ci = g.chunk_beg; ci < g.chunk_end; ++ci, beside = true) {
                            const TightMChunk& ch = chunks[ci];
                            const int bi = tight_m_bucket_idx(ch.m_rows);
                            push_mme_raw(&tmpls[bi], fps[bi], a_of(ch), b, c_of(ch), ::ge::ChainBarrierMode::kWaitTpc, beside);
                        }
                    };
                    // The two up matrices of one expert in turns, chunk by chunk, from the slots at `b1` and `b3`.
                    auto up_beside = [&](const TightMExpertGroup& g, uint64_t b1, uint64_t b3, bool beside) {
                        for (uint32_t ci = g.chunk_beg; ci < g.chunk_end; ++ci, beside = true) {
                            const TightMChunk& ch = chunks[ci];
                            const int bi = tight_m_bucket_idx(ch.m_rows);
                            push_mme_raw(&pi.tight_up_e0[bi], pi.tight_up_e0_fp[bi], up_a_va(ch), b1, up_w1_va(ch),
                                         ::ge::ChainBarrierMode::kWaitTpc, beside);
                            push_mme_raw(&pi.tight_up_e1[bi], pi.tight_up_e1_fp[bi], up_a_va(ch), b3, up_w3_va(ch),
                                         ::ge::ChainBarrierMode::kWaitTpc, true);
                        }
                    };

                    uint8_t used_bmask = 0u;
                    for (uint32_t gi = eg_beg; gi < eg_end; ++gi) {
                        for (uint32_t ci = groups[gi].chunk_beg; ci < groups[gi].chunk_end; ++ci) {
                            const int bi = tight_m_bucket_idx(chunks[ci].m_rows);
                            if (bi >= 0) used_bmask |= static_cast<uint8_t>(1u << bi);
                        }
                    }
                    uint8_t dn_used_bmask = used_bmask;
                    if (full_down) {
                        for (uint32_t gi = dn_eg_beg; gi < eg_beg; ++gi) {
                            for (uint32_t ci = groups[gi].chunk_beg; ci < groups[gi].chunk_end; ++ci) {
                                const int bi = tight_m_bucket_idx(chunks[ci].m_rows);
                                if (bi >= 0) dn_used_bmask |= static_cast<uint8_t>(1u << bi);
                            }
                        }
                    }

                    // Single tile path: the core job program walks the tiles (unpack jobs, matrix jobs, overlap on two
                    // banks); this caller fills the kernel parameters and picks the matrix template.
                    auto emit_single_tiles = [&](const std::vector<TmTile>& tiles) {
                        auto pipe_of = [](TileStep st) noexcept { return static_cast<TilePipe>(static_cast<uint8_t>(st)); };
                        emit_tile_jobs(
                            tm_spec, tm_bufs, chunks.data(), tiles.data(), tiles.size(), tm_pipe_on,
                            [&](const TmTile& t, size_t j, TileStep st, uint8_t bank) {
                                ::ge::TpcLaunchParams& dst = begin_tpc_pipe(pipe_of(st), bank);
                                copy_tpc_params_into(dst, (*t.unpack)[j]);
                                patch_tpc_sram_dst_inplace(dst, t.src_va, t.weight_va);
                            },
                            [&](const TmTile& t, uint32_t ci, TileStep st, uint8_t bank, uint64_t a_va, uint64_t c_va) {
                                const int bi = tight_m_bucket_idx(chunks[ci].m_rows);
                                const ::ge::MmeDescriptorTemplate* tmpl =
                                    t.resident ? (t.is_up ? &pi.tight_up_hbm[bi] : &pi.tight_down_hbm[bi])
                                               : (t.is_up ? &pi.tight_up[bi] : &pi.tight_down[bi]);
                                const CompactMmeFootprint& fp =
                                    t.resident ? (t.is_up ? pi.tight_up_hbm_fp[bi] : pi.tight_down_hbm_fp[bi])
                                               : (t.is_up ? pi.tight_up_fp[bi] : pi.tight_down_fp[bi]);
                                push_mme_pipe(tmpl, fp, a_va, t.weight_va, c_va, pipe_of(st), bank);
                            });
                    };

                    auto emit_tight_rescales = [&](bool is_up) {
                        const uint32_t n_tpc    = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);
                        const uint32_t n_dim    = is_up ? (2u * lp.inter) : lp.hidden;
                        const uint32_t n_chunks = (n_dim + 127u) / 128u;
                        const auto     rs_wait  = (is_up ? do_up : do_down)
                                                      ? ::ge::ChainBarrierMode::kWaitMme
                                                      : ::ge::ChainBarrierMode::kNone;

                        if (use_batch_rescale) {
                            build_tight_m_rescale_runs(groups, span_eg_beg, span_eg_end, eff_n_local, h_tm_rs_runs);
                            const uint32_t k_runs = static_cast<uint32_t>(h_tm_rs_runs.size());
                            if (k_runs == 0u) return;

                            const uint64_t col_base_va =
                                has_merged_eplb_scales
                                    ? (is_up ? merged_sc->up_scale_va : merged_sc->w2_scale_va)
                                    : (is_up ? fp8_scales.up_scale_va(lid, 0u) : fp8_scales.w2_scale_va(lid, 0u));
                            const uint32_t col_stride_elems =
                                has_merged_eplb_scales
                                    ? (is_up ? merged_sc->up_stride_elems : merged_sc->dn_stride_elems)
                                    : static_cast<uint32_t>(
                                          (is_up ? fp8_scales.up_scale_stride : fp8_scales.dn_scale_stride) /
                                          sizeof(float));

                            std::array<uint32_t, 32> run_tpcs{};
                            std::array<uint32_t, 32> tpc_load{};
                            if (k_runs >= 2u && k_runs <= n_tpc) {
                                allocate_tight_m_rescale_tpcs(h_tm_rs_runs, n_tpc, run_tpcs);
                            }
                            uint32_t t_cursor = 0u;
                            for (uint32_t si = 0u; si < k_runs; ++si) {
                                const TightMRescaleRun& r = h_tm_rs_runs[si];
                                const uint64_t io_va = is_up
                                    ? (lb.moe_gu_va + uint64_t(r.row_off) * up_row_bytes)
                                    : (lb.moe_rout_va + uint64_t(r.row_off) * h_row_bytes);
                                const uint64_t rs_va = (is_up ? lb.x_row_scale_va : lb.act_row_scale_va) +
                                                       uint64_t(r.row_off) * sizeof(float);
                                uint32_t alloc_tpcs  = n_tpc;
                                int32_t explicit_tpc = -1;
                                if (k_runs >= 2u && n_tpc >= 2u) {
                                    if (k_runs <= n_tpc) {
                                        alloc_tpcs   = run_tpcs[si];
                                        explicit_tpc = static_cast<int32_t>(t_cursor);
                                        t_cursor    += alloc_tpcs;
                                    } else {
                                        uint32_t best_t = 0u;
                                        for (uint32_t t = 1u; t < n_tpc; ++t) {
                                            if (tpc_load[t] < tpc_load[best_t]) best_t = t;
                                        }
                                        alloc_tpcs   = 1u;
                                        explicit_tpc = static_cast<int32_t>(best_t);
                                        tpc_load[best_t] += r.rows;
                                    }
                                }
                                ::ge::TpcLaunchParams& dst = begin_tpc_op(rs_wait, si > 0u, explicit_tpc);
                                if (!r.is_replica) {
                                    const uint64_t exp_va = tm_exp_base_va + uint64_t(r.row_off) * sizeof(int32_t);
                                    fill_tight_m_batched_rescale_params_into(
                                        dst, gather_va, gather_hash, gather_small_vlm,
                                        io_va, col_base_va, col_stride_elems, eff_n_local,
                                        exp_va, rs_va, lb.dummy_sc_va, n_dim, r.rows, alloc_tpcs,
                                        /*skip_invalid_store=*/!is_up);
                                } else {
                                    const EplbLayerReplicaSlot& rs = (*rep_slots)[r.e_id - lp.n_local];
                                    const uint64_t cs_va = is_up ? rs.up_c_scale_va : rs.w2_c_scale_va;
                                    fill_f8_post_mme_rescale_params_into(
                                        dst, fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                        io_va, io_va, rs_va, cs_va, n_dim, r.rows, alloc_tpcs, false);
                                }
                                if (k_runs > n_tpc && n_tpc >= 2u) {
                                    dst.box_size[0] = n_chunks;
                                    dst.box_size[1] = r.rows;
                                }
                            }
                            built_rs_ops += k_runs;
                            return;
                        }

                        // Legacy per-expert Mode-1 rescale fallback (BANZ_DSV41_TIGHT_M_BATCH_RESCALE=0).
                        struct RsSpan {
                            uint32_t e_id;
                            uint32_t row_off;
                            uint32_t rows;
                        };
                        std::vector<RsSpan> spans;
                        const uint32_t rs_eg_cnt = span_eg_end - span_eg_beg;
                        spans.reserve(rs_eg_cnt + 8u);
                        const bool split_large = (rs_eg_cnt > n_tpc);
                        for (uint32_t gi = span_eg_beg; gi < span_eg_end; ++gi) {
                            const TightMExpertGroup& eg = groups[gi];
                            if (!split_large || eg.total_rows <= 128u) {
                                spans.push_back(RsSpan{eg.local_e, eg.row_off, eg.total_rows});
                            } else {
                                uint32_t off = eg.row_off;
                                uint32_t rem = eg.total_rows;
                                while (rem > 0u) {
                                    const uint32_t take = std::min(rem, 128u);
                                    spans.push_back(RsSpan{eg.local_e, off, take});
                                    off += take;
                                    rem -= take;
                                }
                            }
                        }
                        const uint32_t k_spans = static_cast<uint32_t>(spans.size());
                        if (k_spans == 0u) return;
                        std::array<uint32_t, 32> tpc_load{};
                        uint32_t t_cursor = 0u;
                        for (uint32_t si = 0u; si < k_spans; ++si) {
                            const RsSpan& sp = spans[si];
                            const uint64_t io_va = is_up
                                ? (lb.moe_gu_va + uint64_t(sp.row_off) * up_row_bytes)
                                : (lb.moe_rout_va + uint64_t(sp.row_off) * h_row_bytes);
                            const uint64_t rs_va = (is_up ? lb.x_row_scale_va : lb.act_row_scale_va) +
                                                   uint64_t(sp.row_off) * sizeof(float);
                            uint64_t cs_va = 0ULL;
                            if (sp.e_id < lp.n_local) {
                                cs_va = is_up ? fp8_scales.up_scale_va(lid, sp.e_id)
                                              : fp8_scales.w2_scale_va(lid, sp.e_id);
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[sp.e_id - lp.n_local];
                                cs_va = is_up ? rs.up_c_scale_va : rs.w2_c_scale_va;
                            }
                            uint32_t alloc_tpcs  = n_tpc;
                            int32_t explicit_tpc = -1;
                            if (k_spans >= 2u && n_tpc >= 2u) {
                                if (k_spans <= n_tpc) {
                                    const uint32_t base  = n_tpc / k_spans;
                                    const uint32_t rem   = n_tpc % k_spans;
                                    alloc_tpcs           = base + (si < rem ? 1u : 0u);
                                    explicit_tpc         = static_cast<int32_t>(t_cursor);
                                    t_cursor            += alloc_tpcs;
                                } else {
                                    uint32_t best_t = 0u;
                                    for (uint32_t t = 1u; t < n_tpc; ++t) {
                                        if (tpc_load[t] < tpc_load[best_t]) best_t = t;
                                    }
                                    alloc_tpcs   = 1u;
                                    explicit_tpc = static_cast<int32_t>(best_t);
                                    tpc_load[best_t] += sp.rows;
                                }
                            }
                            ::ge::TpcLaunchParams& dst = begin_tpc_op(rs_wait, si > 0u, explicit_tpc);
                            fill_f8_post_mme_rescale_params_into(
                                dst, fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                io_va, io_va, rs_va, cs_va, n_dim, sp.rows, alloc_tpcs, false);
                            if (k_spans > n_tpc && n_tpc >= 2u) {
                                dst.box_size[0] = n_chunks;
                                dst.box_size[1] = sp.rows;
                            }
                        }
                        built_rs_ops += k_spans;
                    };

                    const uint64_t sub_tok_va    = lb.bkt_tok_va + uint64_t(span_base_row) * sizeof(int32_t);
                    const uint64_t sub_w_va      = tm_w_base_va + uint64_t(span_base_row) * sizeof(float);
                    const uint64_t sub_x_bkt_va  = lb.x_bkt_va + uint64_t(span_base_row) * h_row_bytes;
                    const uint64_t sub_x_f8_va   = lb.x_f8_va + uint64_t(span_base_row) * lp.hidden;
                    const uint64_t sub_x_rs_va   = lb.x_row_scale_va + uint64_t(span_base_row) * sizeof(float);
                    const uint64_t sub_gu_va     = lb.moe_gu_va + uint64_t(span_base_row) * up_row_bytes;
                    const uint64_t sub_act_va    = lb.moe_act_va + uint64_t(span_base_row) * act_row_bytes;
                    const uint64_t sub_act_f8_va = lb.act_f8_va + uint64_t(span_base_row) * lp.inter;
                    const uint64_t sub_act_rs_va = lb.act_row_scale_va + uint64_t(span_base_row) * sizeof(float);

                    const bool use_fused_gat_f8 = pi.use_fp8 && compact_moe_fused_gather_f8_on() &&
                                                  gather_va != 0ULL &&
                                                  (lp.hidden & 255u) == 0u && lp.hidden <= 6144u;
                    const bool use_fused_mid_tm = use_batch_rescale && compact_moe_fused_mid_on() &&
                                                  (lp.inter & 255u) == 0u && lp.inter <= 6144u &&
                                                  lb.act_row_scale_va >= lb.x_row_scale_va &&
                                                  ((lb.act_row_scale_va - lb.x_row_scale_va) & 3ULL) == 0ULL &&
                                                  ((lb.act_row_scale_va - lb.x_row_scale_va) / sizeof(float)) <= 0xFFFFFFFFULL;

                    auto emit_tight_fused_mid = [&]() {
                        const uint32_t n_tpc = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);
                        build_tight_m_rescale_runs(groups, span_eg_beg, span_eg_end, eff_n_local, h_tm_rs_runs);
                        const uint32_t k_runs = static_cast<uint32_t>(h_tm_rs_runs.size());
                        if (k_runs == 0u) return;

                        const uint64_t col_base_va =
                            has_merged_eplb_scales ? merged_sc->up_scale_va : fp8_scales.up_scale_va(lid, 0u);
                        const uint32_t col_stride_elems =
                            has_merged_eplb_scales
                                ? merged_sc->up_stride_elems
                                : static_cast<uint32_t>(fp8_scales.up_scale_stride / sizeof(float));
                        const auto mid_wait = do_up ? ::ge::ChainBarrierMode::kWaitMme
                                                    : ::ge::ChainBarrierMode::kNone;

                        std::array<uint32_t, 32> run_tpcs{};
                        std::array<uint32_t, 32> tpc_load{};
                        if (k_runs >= 2u && k_runs <= n_tpc) {
                            allocate_tight_m_rescale_tpcs(h_tm_rs_runs, n_tpc, run_tpcs);
                        }
                        uint32_t t_cursor = 0u;
                        for (uint32_t si = 0u; si < k_runs; ++si) {
                            const TightMRescaleRun& r = h_tm_rs_runs[si];
                            const uint64_t r_gu_va  = lb.moe_gu_va + uint64_t(r.row_off) * up_row_bytes;
                            const uint64_t r_af8_va = lb.act_f8_va + uint64_t(r.row_off) * lp.inter;
                            const uint64_t r_xrs_va = lb.x_row_scale_va + uint64_t(r.row_off) * sizeof(float);
                            const uint64_t r_ars_va = lb.act_row_scale_va + uint64_t(r.row_off) * sizeof(float);
                            const uint64_t r_rw_va  = tm_w_base_va + uint64_t(r.row_off) * sizeof(float);

                            uint32_t alloc_tpcs  = n_tpc;
                            int32_t explicit_tpc = -1;
                            if (k_runs >= 2u && n_tpc >= 2u) {
                                if (k_runs <= n_tpc) {
                                    alloc_tpcs   = run_tpcs[si];
                                    explicit_tpc = static_cast<int32_t>(t_cursor);
                                    t_cursor    += alloc_tpcs;
                                } else {
                                    uint32_t best_t = 0u;
                                    for (uint32_t t = 1u; t < n_tpc; ++t) {
                                        if (tpc_load[t] < tpc_load[best_t]) best_t = t;
                                    }
                                    alloc_tpcs   = 1u;
                                    explicit_tpc = static_cast<int32_t>(best_t);
                                    tpc_load[best_t] += r.rows;
                                }
                            }
                            ::ge::TpcLaunchParams& dst = begin_tpc_op(mid_wait, si > 0u, explicit_tpc);
                            const CmMidKernelRef fmk = fused_mid_kernel();
                            if (!r.is_replica) {
                                const uint64_t exp_va = tm_exp_base_va + uint64_t(r.row_off) * sizeof(int32_t);
                                fill_fused_up_swiglu_q32_f8_params_into(
                                    dst, fmk.va, fmk.hash, fmk.small_vlm,
                                    r_gu_va, col_base_va, col_stride_elems, eff_n_local,
                                    exp_va, r_af8_va, r_xrs_va, r_ars_va, r_rw_va,
                                    lp.inter, r.rows, 0u, /*mode6_flags=*/8u, alloc_tpcs);
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[r.e_id - lp.n_local];
                                fill_fused_up_swiglu_q32_f8_params_into(
                                    dst, fmk.va, fmk.hash, fmk.small_vlm,
                                    r_gu_va, rs.up_c_scale_va, 2u * lp.inter, 1u,
                                    lb.dummy_sc_va, r_af8_va, r_xrs_va, r_ars_va, r_rw_va,
                                    lp.inter, r.rows, 0u, /*mode6_flags=*/1u, alloc_tpcs);
                            }
                            if (k_runs > n_tpc && n_tpc >= 2u) {
                                dst.box_size[0] = r.rows;
                            }
                        }
                        built_rs_ops += k_runs;
                    };

                    // 1. Gather tightly packed active rows [span_base_row .. span_base_row + span_rows)
                    // (fused BF16 gather -> FP8_143 quant eliminates x_bkt HBM round-trip + 1 barrier).
                    if (do_gather) {
                        if (use_fused_gat_f8) {
                            const uint32_t gat_tpcs   = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);
                            const bool     skip_pad   = use_fused_mid_tm && use_batch_rescale;
                            fill_fused_gather_f8_params_into(begin_tpc_pipe(TilePipe::kOff, 0u), lb.ffn_in_q8_va,
                                                             lb.rows, sub_tok_va, sub_x_f8_va, sub_x_rs_va,
                                                             lb.dummy_sc_va, lp.hidden, gat_rows,
                                                             /*skip_inv_store=*/skip_pad,
                                                             /*enable_blk8_cyclic=*/true, gat_tpcs);
                        } else {
                            fill_gather_params_into(begin_tpc_pipe(TilePipe::kOff, 0u), lb.ffn_in_q8_va, lb.rows,
                                                    sub_tok_va, sub_x_bkt_va, lb.dummy_sc_va, lp.hidden, gat_rows);
                            if (pi.use_fp8) {
                                fill_bf16_to_f8_quant_params_into(begin_tpc_pipe(TilePipe::kOff, 0u),
                                                                  fp8_scales.row_va, fp8_scales.row_hash,
                                                                  fp8_scales.row_small_vlm, sub_x_bkt_va, sub_x_f8_va,
                                                                  sub_x_rs_va, lb.dummy_sc_va, lp.hidden, gat_rows);
                            }
                        }
                    }

                    // 1b. Single-Loop 3-OP SRAM Pipelined MoE (`BANZ_DSV41_COMPACT_MOE_RMW3OP=1`):
                    //   Weight SRAM (45.0 MiB): slot_w1=b0, slot_w3=b1, slot_w2[0]=b0+tile, slot_w2[1]=b1+tile.
                    //   Activation SRAM (<1.5 MiB above banks): gu_sram[0..1], act_f8_sram[0..1].
                    //   Pipeline per expert k (b = k&1):
                    //     - Prologue: unpack_w13(0) -> MME0 w1(0) || MME1 w3(0) || TPC unpack_w2(0)
                    //     - Steady-state k:
                    //         TPC[0..m-1] fused_mid(k) (SRAM->SRAM) -> MME w2(k) (2-eng SRAM->HBM)
                    //         || TPC unpack_w13(k+1) -> MME0 w1(k+1) || MME1 w3(k+1) || TPC unpack_w2(k+1)
                    //     - Epilogue: 1 batched 24-TPC `down_rescale` over all active rows.
                    if (can_rmw3op_layer && phase == TightMChainPhase::kAll && sub_eg > 0u) {
                        constexpr uint8_t kRmwTpcW13  = 1u; // TPC SOB 1: slot_w1 + slot_w3 ready
                        constexpr uint8_t kRmwTpcW2_0 = 2u; // TPC SOB 2..3: slot_w2[0..1] ready
                        constexpr uint8_t kRmwTpcMid0 = 4u; // TPC SOB 4..5: act_f8_sram[0..1] ready, gu_sram[0..1] free
                        constexpr uint8_t kRmwMmeW1   = 1u; // MME SOB 1: w1 done (slot_w1 free, gu left ready)
                        constexpr uint8_t kRmwMmeW3   = 2u; // MME SOB 2: w3 done (slot_w3 free, gu right ready)
                        constexpr uint8_t kRmwMmeW2_0 = 3u; // MME SOB 3..4: w2[0..1] done (slot_w2[b]+act_f8[b] free)

                        auto rmw_tpc_w = [](uint8_t sob) noexcept -> uint32_t { return 1u << sob; };
                        auto rmw_mme_w = [](uint8_t sob) noexcept -> uint32_t {
                            return 1u << (::ge::ChainSyncConfig::kNumTpcSobs + sob);
                        };

                        const uint64_t b0     = lp.up_bank_vas[0];
                        const uint64_t b1     = lp.up_bank_vas[1];
                        const uint64_t tile_b = lp.up_quad_tile_bytes;
                        const uint64_t rslots[4] = {b0, b1, b0 + tile_b, b1 + tile_b};
                        const uint32_t up_wait_gather = do_gather ? kWaitLegacyTpc0 : 0u;
                        const uint32_t n_tpc = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);

                        const bool rmw_can_hot = use_hot_fp8_tight_m && used_bmask != 0u &&
                                                 ((pi.tight_dual_up_hbm & used_bmask) == used_bmask) &&
                                                 ((pi.tight_hbm_mask & used_bmask) == used_bmask);
                        const HotFp8LayerState* rmw_hot_lst = rmw_can_hot ? hot_fp8_cache.layer_state(lid) : nullptr;

                        auto rmw_emit_w13_unpack = [&](uint32_t gi_in, uint32_t wait_mask) {
                            const uint32_t e_id = groups[gi_in].local_e;
                            if (compact_moe_fused_unpack_w13_on()) {
                                if (e_id < lp.n_local && lp.has_up_dual_slot0) {
                                    copy_tpc_params_into(begin_tpc_explicit(kRmwTpcW13, wait_mask),
                                                         lp.up_dual_fast_slot0[e_id]);
                                    return;
                                }
                                if (e_id >= lp.n_local) {
                                    const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                    if (rs.has_w13_dual) {
                                        copy_tpc_params_into(begin_tpc_explicit(kRmwTpcW13, wait_mask),
                                                             rs.w13_dual_slot0);
                                        return;
                                    }
                                }
                            }
                            auto emit_one_up = [&](bool is_w3, uint32_t wm) {
                                if (e_id < lp.n_local) {
                                    const uint32_t ti = e_id * 2u + (is_w3 ? 1u : 0u);
                                    if (lp.has_up_fast_slot0) {
                                        copy_tpc_params_into(begin_tpc_explicit(kRmwTpcW13, wm), lp.up_fast_slot0[ti]);
                                        return;
                                    }
                                    if (lp.has_up_slot0) {
                                        emit_exp_direct_explicit(lp.up_expands_slot0[ti], kRmwTpcW13, wm);
                                        return;
                                    }
                                } else {
                                    const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                    emit_exp_direct_explicit(is_w3 ? rs.w3_expands : rs.w1_expands, kRmwTpcW13, wm);
                                    return;
                                }
                                const std::vector<::ge::TpcLaunchParams>* ex = nullptr;
                                uint64_t orig_va = 0ULL;
                                get_up_exp(e_id, is_w3, ex, orig_va);
                                emit_exp_to_slot_inplace_explicit(*ex, orig_va, rslots[is_w3 ? 1u : 0u], kRmwTpcW13, wm);
                            };
                            emit_one_up(false, wait_mask);
                            emit_one_up(true, 0u);
                        };
                        auto rmw_emit_w2_unpack = [&](uint32_t gi_in, uint32_t slot_idx, uint8_t sig_sob,
                                                      uint32_t wait_mask) {
                            const uint32_t e_id = groups[gi_in].local_e;
                            if (e_id < lp.n_local) {
                                if (lp.has_dn_fast_quad) {
                                    copy_tpc_params_into(begin_tpc_explicit(sig_sob, wait_mask),
                                                         lp.down_fast_slot[slot_idx][e_id]);
                                    return;
                                }
                                if (lp.has_dn_quad_slots) {
                                    emit_exp_direct_explicit(lp.down_expands_slot[slot_idx][e_id], sig_sob, wait_mask);
                                    return;
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if (rs.has_dn_quad) {
                                    emit_exp_direct_explicit(rs.w2_expands_slot[slot_idx], sig_sob, wait_mask);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* d_ex = nullptr;
                            uint64_t orig_va = 0ULL;
                            get_dn_exp(e_id, d_ex, orig_va);
                            emit_exp_to_slot_inplace_explicit(*d_ex, orig_va, rslots[slot_idx], sig_sob, wait_mask);
                        };

                        bool w13_sram_mme_used   = false;
                        bool w2_sram_mme_used[2] = {false, false};
                        bool mid_tpc_used[2]     = {false, false};
                        std::array<HotFp8ExpertSlot, 2> hot_cur{};
                        std::array<bool, 2>             is_hot_cur = {false, false};

                        auto rmw_emit_up = [&](uint32_t k_idx) {
                            const uint32_t b  = k_idx & 1u;
                            const uint32_t gi = eg_beg + k_idx;
                            const TightMExpertGroup& eg = groups[gi];
                            const TightMChunk& ch       = chunks[eg.chunk_beg];
                            const int bi                = tight_m_bucket_idx(ch.m_rows);
                            HotFp8ExpertSlot hsl{};
                            const bool hot = rmw_can_hot &&
                                             hot_fp8_cache.lookup_in_layer_slot(rmw_hot_lst, lid, eg.local_e, hsl);
                            is_hot_cur[b] = hot;
                            hot_cur[b]    = hsl;
                            if (hot) ++built_hot_hits;

                            if (!hot) {
                                const uint32_t w13_wait =
                                    w13_sram_mme_used ? (rmw_mme_w(kRmwMmeW1) | rmw_mme_w(kRmwMmeW3)) : 0u;
                                rmw_emit_w13_unpack(gi, w13_wait);
                            }
                            const uint8_t  mid_sob_b   = static_cast<uint8_t>(kRmwTpcMid0 + b);
                            const uint32_t gu_free_w   = mid_tpc_used[b] ? rmw_tpc_w(mid_sob_b) : 0u;
                            const uint32_t up_mme_wait = (hot ? 0u : rmw_tpc_w(kRmwTpcW13)) | gu_free_w |
                                                         ((k_idx == 0u) ? up_wait_gather : 0u);
                            const uint64_t a_va        = up_a_va(ch);
                            const uint64_t gu_va       = lp.rmw_gu_sram_va[b];
                            push_mme_explicit(hot ? &pi.tight_up_hbm_e0[bi] : &pi.tight_up_e0[bi],
                                              hot ? pi.tight_up_hbm_e0_fp[bi] : pi.tight_up_e0_fp[bi],
                                              a_va, hot ? hsl.w1_va : rslots[0], gu_va,
                                              kRmwMmeW1, up_mme_wait);
                            push_mme_explicit(hot ? &pi.tight_up_hbm_e1[bi] : &pi.tight_up_e1[bi],
                                              hot ? pi.tight_up_hbm_e1_fp[bi] : pi.tight_up_e1_fp[bi],
                                              a_va, hot ? hsl.w3_va : rslots[1], gu_va + uint64_t(lp.inter) * 2ULL,
                                              kRmwMmeW3, up_mme_wait);
                            if (!hot) {
                                w13_sram_mme_used = true;
                                const uint8_t  w2_tpc_sob  = static_cast<uint8_t>(kRmwTpcW2_0 + b);
                                const uint8_t  w2_mme_sob  = static_cast<uint8_t>(kRmwMmeW2_0 + b);
                                const uint32_t w2_slot_w   = w2_sram_mme_used[b] ? rmw_mme_w(w2_mme_sob) : 0u;
                                rmw_emit_w2_unpack(gi, 2u + b, w2_tpc_sob, w2_slot_w);
                            }
                        };

                        auto rmw_emit_mid_and_down = [&](uint32_t k_idx) {
                            const uint32_t b  = k_idx & 1u;
                            const uint32_t gi = eg_beg + k_idx;
                            const TightMExpertGroup& eg = groups[gi];
                            const TightMChunk& ch       = chunks[eg.chunk_beg];
                            const int bi                = tight_m_bucket_idx(ch.m_rows);
                            const bool hot              = is_hot_cur[b];
                            const HotFp8ExpertSlot& hsl = hot_cur[b];
                            const uint8_t mid_sob_b     = static_cast<uint8_t>(kRmwTpcMid0 + b);
                            const uint8_t w2_tpc_sob    = static_cast<uint8_t>(kRmwTpcW2_0 + b);
                            const uint8_t w2_mme_sob    = static_cast<uint8_t>(kRmwMmeW2_0 + b);

                            const uint32_t mid_wait = rmw_mme_w(kRmwMmeW1) | rmw_mme_w(kRmwMmeW3) |
                                                      (w2_sram_mme_used[b] ? rmw_mme_w(w2_mme_sob) : 0u);
                            const uint64_t cs_va = (eg.local_e < lp.n_local)
                                                       ? fp8_scales.up_scale_va(lid, eg.local_e)
                                                       : (*rep_slots)[eg.local_e - lp.n_local].up_c_scale_va;
                            const uint64_t r_xrs_va = lp.x_row_scale_va + uint64_t(ch.row_off) * sizeof(float);
                            const uint64_t r_ars_va = lp.act_row_scale_va + uint64_t(ch.row_off) * sizeof(float);
                            const uint64_t r_rw_va  = tm_w_base_va + uint64_t(ch.row_off) * sizeof(float);
                            const CmMidKernelRef fmk = fused_mid_kernel();
                            fill_fused_up_swiglu_q32_f8_params_into(
                                begin_tpc_explicit(mid_sob_b, mid_wait),
                                fmk.va, fmk.hash, fmk.small_vlm,
                                lp.rmw_gu_sram_va[b], cs_va, 2u * lp.inter, 1u,
                                lp.dummy_sc_va, lp.rmw_act_f8_sram_va[b], r_xrs_va, r_ars_va, r_rw_va,
                                lp.inter, ch.m_rows, 0u, /*mode6_flags=*/1u,
                                std::min<uint32_t>(ch.m_rows, n_tpc));
                            mid_tpc_used[b] = true;

                            const uint32_t dn_mme_wait = rmw_tpc_w(mid_sob_b) | (hot ? 0u : rmw_tpc_w(w2_tpc_sob));
                            push_mme_explicit(hot ? &pi.tight_down_hbm[bi] : &pi.tight_down[bi],
                                              hot ? pi.tight_down_hbm_fp[bi] : pi.tight_down_fp[bi],
                                              lp.rmw_act_f8_sram_va[b], hot ? hsl.w2_va : rslots[2u + b],
                                              dn_c_va(ch), w2_mme_sob, dn_mme_wait);
                            w2_sram_mme_used[b] = true;
                        };

                        rmw_emit_up(0u);
                        for (uint32_t k = 0u; k < sub_eg; ++k) {
                            rmw_emit_mid_and_down(k);
                            if (k + 1u < sub_eg) {
                                rmw_emit_up(k + 1u);
                            }
                        }
                        if (do_dn_rs) {
                            emit_tight_rescales(/*is_up=*/false);
                        }
                        return;
                    }

                    // 2. Up projections (w1, w3) across active experts only, with 4-slot quad-SRAM Dual-MME overlap.
                    bool up_used_explicit_sram = false;
                    uint32_t up_slot_mme_wait_mask[4] = {0u, 0u, 0u, 0u};
                    uint32_t up_last_half = kCmNoHalf;
                    if (do_up) {
                    const uint32_t up_wait_gather = do_gather ? kWaitLegacyTpc0 : 0u;
                    const bool up_banks_ok = lp.up_bank_vas.size() >= 2u &&
                                             lp.up_bank_vas[0] != 0ULL && lp.up_bank_vas[1] != 0ULL &&
                                             lp.up_bank_vas[0] != lp.up_bank_vas[1];
                    const bool can_dual_up = up_banks_ok && used_bmask != 0u &&
                                             ((pi.tight_dual_up & used_bmask) == used_bmask);
                    if (can_dual_up) {
                        const uint64_t b0 = lp.up_bank_vas[0];
                        const uint64_t b1 = lp.up_bank_vas[1];
                        const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
                        const uint64_t fp8_tile_bytes = (lp.up_quad_tile_bytes != 0ULL)
                                                            ? lp.up_quad_tile_bytes
                                                            : detail::align_up_256(uint64_t(lp.hidden) * uint64_t(lp.inter));
                        const bool use_quad = pi.use_fp8 && sub_eg >= 2u && bank_gap >= 2ULL * fp8_tile_bytes;
                        const uint64_t slots[4] = {
                            b0, b1,
                            use_quad ? (b0 + fp8_tile_bytes) : b0,
                            use_quad ? (b1 + fp8_tile_bytes) : b1,
                        };
                        const auto entry_w = (prev_grp == ::ge::kScalGroupTpc)
                                                 ? ::ge::ChainBarrierMode::kWaitTpc
                                                 : (prev_grp == ::ge::kScalGroupMme ? ::ge::ChainBarrierMode::kWaitMme
                                                                                    : ::ge::ChainBarrierMode::kNone);
                        auto emit_up_pair_exp = [&](uint32_t gi, uint32_t slot_half, ::ge::ChainBarrierMode w) {
                            const uint32_t e_id = groups[gi].local_e;
                            if (e_id < lp.n_local) {
                                const uint32_t ti = e_id * 2u;
                                if (slot_half == 0u && lp.has_up_slot0) {
                                    emit_exp_direct(lp.up_expands_slot0[ti], w, false);
                                    emit_exp_direct(lp.up_expands_slot0[ti + 1u], w, true);
                                    return;
                                }
                                if (slot_half == 1u && lp.has_up_slot1) {
                                    emit_exp_direct(lp.up_expands_slot1[ti], w, false);
                                    emit_exp_direct(lp.up_expands_slot1[ti + 1u], w, true);
                                    return;
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if (slot_half == 0u) {
                                    emit_exp_direct(rs.w1_expands, w, false);
                                    emit_exp_direct(rs.w3_expands, w, true);
                                    return;
                                }
                                if (slot_half == 1u && rs.has_up_slot1) {
                                    emit_exp_direct(rs.w1_expands_slot1, w, false);
                                    emit_exp_direct(rs.w3_expands_slot1, w, true);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* e1 = nullptr;
                            const std::vector<::ge::TpcLaunchParams>* e3 = nullptr;
                            uint64_t o1 = 0ULL, o3 = 0ULL;
                            get_up_exp(e_id, false, e1, o1);
                            get_up_exp(e_id, true, e3, o3);
                            emit_exp_to_slot_inplace(*e1, o1, slots[slot_half * 2u], w, false);
                            emit_exp_to_slot_inplace(*e3, o3, slots[slot_half * 2u + 1u], w, true);
                        };
                        auto emit_up_one_exp_explicit = [&](uint32_t gi, bool is_w3, uint32_t slot_half,
                                                            uint8_t sig_slot, uint32_t wait_mask) {
                            const uint32_t e_id = groups[gi].local_e;
                            if (e_id < lp.n_local) {
                                const uint32_t ti = e_id * 2u + (is_w3 ? 1u : 0u);
                                if (slot_half == 0u) {
                                    if (lp.has_up_fast_slot0) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             lp.up_fast_slot0[ti]);
                                        return;
                                    }
                                    if (lp.has_up_slot0) {
                                        emit_exp_direct_explicit(lp.up_expands_slot0[ti], sig_slot, wait_mask);
                                        return;
                                    }
                                } else if (slot_half == 1u) {
                                    if (lp.has_up_fast_slot1) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             lp.up_fast_slot1[ti]);
                                        return;
                                    }
                                    if (lp.has_up_slot1) {
                                        emit_exp_direct_explicit(lp.up_expands_slot1[ti], sig_slot, wait_mask);
                                        return;
                                    }
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if (slot_half == 0u) {
                                    emit_exp_direct_explicit(is_w3 ? rs.w3_expands : rs.w1_expands, sig_slot, wait_mask);
                                    return;
                                }
                                if (slot_half == 1u && rs.has_up_slot1) {
                                    emit_exp_direct_explicit(is_w3 ? rs.w3_expands_slot1 : rs.w1_expands_slot1,
                                                             sig_slot, wait_mask);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* ex = nullptr;
                            uint64_t orig_va = 0ULL;
                            get_up_exp(e_id, is_w3, ex, orig_va);
                            emit_exp_to_slot_inplace_explicit(*ex, orig_va,
                                                              slots[slot_half * 2u + (is_w3 ? 1u : 0u)],
                                                              sig_slot, wait_mask);
                        };
                        const bool use_true_up = compact_moe_true_overlap_on() && pi.use_fp8;
                        const bool can_hot_up  = use_true_up && use_hot_fp8_tight_m && used_bmask != 0u &&
                                                 ((pi.tight_dual_up_hbm & used_bmask) == used_bmask);
                        if (use_true_up) {
                            // True per-slot explicit-SOB ping-pong + Hot-Expert HBM FP8 fast-path:
                            //   1. Cached hot experts run FIRST directly from HBM FP8 (`mem_b=HBM`, MME SOB 0,
                            //      zero TPC unpack ops, zero SRAM slots) while 24 TPCs concurrently pre-unpack
                            //      the first cold experts into Quad-SRAM slots [0..3]!
                            //   2. Cold experts ping-pong across Quad-SRAM slots [0..3] via dedicated SOBs 1..4.
                            // Hot W1/W3 launches of one resident expert (BANZ_DSV41_CM_HOT_INTERLEAVE places them).
                            uint32_t hot_up_cnt = 0u, hot_up_done = 0u;
                            auto emit_hot_up = [&](uint32_t hi) {
                                const TightMExpertGroup& eg = groups[h_tm_hot_gis[hi]];
                                const HotFp8ExpertSlot& hot = h_tm_hot_slots[hi];
                                mme_after(eg, pi.tight_up_hbm_e0, pi.tight_up_hbm_e0_fp, up_a_va,
                                          hot.w1_va, up_w1_va, 0u, up_wait_gather);
                                mme_after(eg, pi.tight_up_hbm_e1, pi.tight_up_hbm_e1_fp, up_a_va,
                                          hot.w3_va, up_w3_va, 0u, up_wait_gather);
                            };
                            uint32_t cold_cnt = sub_eg;
                            if (can_hot_up) {
                                const HotFp8LayerState* hot_lst = hot_fp8_cache.layer_state(lid);
                                h_tm_hot_gis.clear();
                                h_tm_hot_slots.clear();
                                h_tm_cold_gis.clear();
                                HotFp8ExpertSlot hot_sl{};
                                for (uint32_t p = 0u; p < sub_eg; ++p) {
                                    const uint32_t gi = eg_beg + p;
                                    if (hot_fp8_cache.lookup_in_layer_slot(hot_lst, lid, groups[gi].local_e, hot_sl)) {
                                        h_tm_hot_gis.push_back(gi);
                                        h_tm_hot_slots.push_back(hot_sl);
                                    } else {
                                        h_tm_cold_gis.push_back(gi);
                                    }
                                }
                                const uint32_t hot_cnt = static_cast<uint32_t>(h_tm_hot_gis.size());
                                built_hot_hits += hot_cnt;
                                hot_up_cnt = hot_cnt;
                                if (!cm_hot_interleave_on()) {
                                    while (hot_up_done < hot_up_cnt) emit_hot_up(hot_up_done++);
                                }
                                cold_cnt = static_cast<uint32_t>(h_tm_cold_gis.size());
                            }
                            const bool cold_use_quad = use_quad && cold_cnt >= 2u;
                            const bool use_fused_w13 = compact_moe_fused_unpack_w13_on() && lp.has_up_dual_slot0 &&
                                                       (!cold_use_quad || lp.has_up_dual_slot1);
                            const bool use_pair_up = compact_moe_pair_unpack_up_on(lp.rows) && cold_use_quad &&
                                                     lp.has_up_pair_tmpl &&
                                                     (fp8_tile_bytes == uint64_t(lp.hidden) * uint64_t(lp.inter));
                            // Turn overlap bit 1: stage 2's first cold Up expert as stage 2 will see it (not in the
                            // hot FP8 cache); a different pick in stage 2 only wastes the preload, never breaks it.
                            auto find_turn_next_gi = [&](uint32_t from, uint32_t& out) -> bool {
                                if (n_eg < from + 2u) return false;
                                const HotFp8LayerState* hl = use_hot_fp8_tight_m ? hot_fp8_cache.layer_state(lid)
                                                                                 : nullptr;
                                HotFp8ExpertSlot hs{};
                                for (uint32_t gi = from; gi < n_eg; ++gi) {
                                    if (hl != nullptr && hot_fp8_cache.lookup_in_layer_slot(hl, lid, groups[gi].local_e, hs)) {
                                        continue;
                                    }
                                    out = gi;
                                    return groups[gi].chunk_beg < groups[gi].chunk_end;
                                }
                                return false;
                            };
                            auto stamp_pair_unpack =[&](::ge::TpcLaunchParams& dst,
                                                         const ::ge::TpcLaunchParams& tmpl,
                                                         const CompactMoeLayerPlan::PairUnpackSrc& s0_src,
                                                         const CompactMoeLayerPlan::PairUnpackSrc& s1_src,
                                                         uint64_t out0_va, uint64_t out1_va) {
                                copy_tpc_params_into(dst, tmpl);
                                auto set_va = [](::ge::BlockTpcTensor& bt, uint64_t va) noexcept {
                                    bt.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                                    bt.base_addr_high = static_cast<uint32_t>(va >> 32u);
                                };
                                set_va(dst.tensors[0], s0_src.packed_va);
                                set_va(dst.tensors[1], s0_src.scale_va);
                                set_va(dst.tensors[2], out0_va);
                                set_va(dst.tensors[3], s0_src.code_va);
                                set_va(dst.tensors[4], s0_src.dummy_scale_va);
                                set_va(dst.tensors[5], s1_src.packed_va);
                                set_va(dst.tensors[6], s1_src.scale_va);
                                set_va(dst.tensors[7], out1_va);
                                set_va(dst.tensors[8], s1_src.code_va);
                            };
                            auto get_up_pair_src = [&](uint32_t e_id) noexcept
                                -> const CompactMoeLayerPlan::PairUnpackSrc* {
                                if (e_id < lp.n_local) {
                                    return (e_id < lp.up_pair_src.size() && lp.up_pair_src[e_id].valid)
                                               ? &lp.up_pair_src[e_id]
                                               : nullptr;
                                }
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                return rs.up_pair_src.valid ? &rs.up_pair_src : nullptr;
                            };
                            auto try_emit_up_dual_explicit = [&](uint32_t gi_in, uint32_t slot_half, uint8_t sig_slot,
                                                                 uint32_t wait_mask) -> bool {
                                const uint32_t e_id = groups[gi_in].local_e;
                                if (e_id < lp.n_local) {
                                    if (slot_half == 0u && lp.has_up_dual_slot0) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             lp.up_dual_fast_slot0[e_id]);
                                        return true;
                                    }
                                    if (slot_half == 1u && lp.has_up_dual_slot1) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             lp.up_dual_fast_slot1[e_id]);
                                        return true;
                                    }
                                } else {
                                    const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                    if (slot_half == 0u && rs.has_w13_dual) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             rs.w13_dual_slot0);
                                        return true;
                                    }
                                    if (slot_half == 1u && rs.has_w13_dual_slot1) {
                                        copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                             rs.w13_dual_slot1);
                                        return true;
                                    }
                                }
                                return false;
                            };
                            up_used_explicit_sram = true;
                            uint32_t slot_mme_wait_mask[4] = {0u, 0u, 0u, 0u};
                            // W1 GEMMs on MME0 from slots[s0], W3 GEMMs on MME1 from slots[s0 + 1]; both wait on the
                            // dual unpack's TPC SOB `tpc_wait` (0 when stage 1 already unpacked the expert).
                            auto emit_up_dual_mmes = [&](uint32_t gi_m, uint32_t s0_m, uint32_t tpc_wait) {
                                const TightMExpertGroup& eg_m = groups[gi_m];
                                const uint32_t s1_m = s0_m + 1u;
                                mme_after(eg_m, pi.tight_up_e0, pi.tight_up_e0_fp, up_a_va,
                                          slots[s0_m], up_w1_va, slot_mme_sob(s0_m), tpc_wait | up_wait_gather);
                                mme_after(eg_m, pi.tight_up_e1, pi.tight_up_e1_fp, up_a_va,
                                          slots[s1_m], up_w3_va, slot_mme_sob(s1_m), tpc_wait | up_wait_gather);
                                for (const uint32_t s : {s0_m, s1_m}) {
                                    slot_mme_wait_mask[s] = slot_mme_wait(s);
                                    up_slot_mme_wait_mask[s] |= slot_mme_wait(s);
                                }
                            };
                            const bool is_head = turn_role.feeds;
                            uint32_t turn_next_gi = 0u;
                            const bool turn_next = is_head && turn_mode != 0u && find_turn_next_gi(eg_end, turn_next_gi);
                            const uint32_t first_cold_gi = can_hot_up ? (cold_cnt > 0u ? h_tm_cold_gis[0] : 0u) : eg_beg;
                            const CmUpTurn up_turn = cm_plan_up_turn(CmUpTurnIn{
                                turn_mode, is_head, turn_is_tail, use_fused_w13 && !use_pair_up && lp.has_up_dual_slot1,
                                use_quad, cold_cnt, cold_use_quad, turn_next, first_cold_gi, cold_cnt > 0u, turn_pre});
                            for (uint32_t p = 0u; p < cold_cnt;) {
                                while (hot_up_done < hot_units_due(p, cold_cnt, hot_up_cnt)) emit_hot_up(hot_up_done++);
                                // 2-Expert Dual-Slot Batched SRAM Unpack + 4-GEMM B2B Dual-MME Burst:
                                // Unpacks E0(w1->b0, w3->b0+tile) + E1(w1->b1, w3->b1+tile) in ONE Mode-3 24-TPC
                                // launch, then fires 4 back-to-back FP8 GEMMs across MME0 (Bank 0) & MME1 (Bank 1).
                                // Both MME0 GEMMs signal `slot_mme_sob(0)` and both MME1 GEMMs signal `slot_mme_sob(1)`,
                                // halving MON_ARM+FENCE wait packets per pair (48 vs 96) and guaranteeing exact
                                // per-slot wait masks even when mixed with odd tails or non-contiguous replicas.
                                if (use_pair_up && (p + 1u < cold_cnt)) {
                                    const uint32_t gi0 = can_hot_up ? h_tm_cold_gis[p] : (eg_beg + p);
                                    const uint32_t gi1 = can_hot_up ? h_tm_cold_gis[p + 1u] : (eg_beg + p + 1u);
                                    const TightMExpertGroup& eg0 = groups[gi0];
                                    const TightMExpertGroup& eg1 = groups[gi1];
                                    const auto* src0 = get_up_pair_src(eg0.local_e);
                                    const auto* src1 = get_up_pair_src(eg1.local_e);
                                    if (src0 != nullptr && src1 != nullptr &&
                                        eg0.chunk_beg < eg0.chunk_end && eg1.chunk_beg < eg1.chunk_end) {
                                        const uint32_t pair_wait =
                                            slot_mme_wait_mask[0] | slot_mme_wait_mask[1] |
                                            slot_mme_wait_mask[2] | slot_mme_wait_mask[3];
                                        stamp_pair_unpack(begin_tpc_explicit(slot_tpc_sob(0u), pair_wait),
                                                          lp.up_pair_tmpl, *src0, *src1, slots[0], slots[1]);
                                        // Burst 1: MME0 E0.w1 (slots[0]=b0) || MME1 E1.w1 (slots[1]=b1)
                                        mme_after(eg0, pi.tight_up_e0, pi.tight_up_e0_fp, up_a_va,
                                                  slots[0], up_w1_va, slot_mme_sob(0u), slot_tpc_wait(0u) | up_wait_gather);
                                        mme_after(eg1, pi.tight_up_e1, pi.tight_up_e1_fp, up_a_va,
                                                  slots[1], up_w1_va, slot_mme_sob(1u), slot_tpc_wait(0u) | up_wait_gather);
                                        // Burst 2 (back-to-back, zero extra TPC wait): MME0 E0.w3 (slots[2]) || MME1 E1.w3 (slots[3])
                                        mme_after(eg0, pi.tight_up_e0, pi.tight_up_e0_fp, up_a_va,
                                                  slots[2], up_w3_va, slot_mme_sob(0u), 0u);
                                        mme_after(eg1, pi.tight_up_e1, pi.tight_up_e1_fp, up_a_va,
                                                  slots[3], up_w3_va, slot_mme_sob(1u), 0u);
                                        const uint32_t w_e0 = slot_mme_wait(0u);
                                        const uint32_t w_e1 = slot_mme_wait(1u);
                                        slot_mme_wait_mask[0]    = w_e0;
                                        slot_mme_wait_mask[2]    = w_e0;
                                        slot_mme_wait_mask[1]    = w_e1;
                                        slot_mme_wait_mask[3]    = w_e1;
                                        up_slot_mme_wait_mask[0] |= w_e0;
                                        up_slot_mme_wait_mask[2] |= w_e0;
                                        up_slot_mme_wait_mask[1] |= w_e1;
                                        up_slot_mme_wait_mask[3] |= w_e1;
                                        p += 2u;
                                        continue;
                                    }
                                }

                                const uint32_t gi       = can_hot_up ? h_tm_cold_gis[p] : (eg_beg + p);
                                const uint32_t cur_half = cm_cold_half(p, cold_use_quad, up_turn.first_half);
                                const uint32_t s0       = cur_half * 2u;
                                const uint32_t s1       = s0 + 1u;
                                const TightMExpertGroup& eg = groups[gi];

                                if (p == 0u && up_turn.consume) {
                                    // Stage 1 unpacked this expert into `cur_half`; its chain finished first.
                                    emit_up_dual_mmes(gi, s0, 0u);
                                    ++p_turn.turn_used;
                                    ++p;
                                    continue;
                                }
                                const uint32_t dual_wait = slot_mme_wait_mask[s0] | slot_mme_wait_mask[s1];
                                if (use_fused_w13 && try_emit_up_dual_explicit(gi, cur_half, slot_tpc_sob(s0), dual_wait)) {
                                    emit_up_dual_mmes(gi, s0, slot_tpc_wait(s0));
                                    ++p;
                                    continue;
                                }

                                emit_up_one_exp_explicit(gi, false, cur_half, slot_tpc_sob(s0), slot_mme_wait_mask[s0]);
                                mme_after(eg, pi.tight_up_e0, pi.tight_up_e0_fp, up_a_va,
                                          slots[s0], up_w1_va, slot_mme_sob(s0), slot_tpc_wait(s0) | up_wait_gather);
                                slot_mme_wait_mask[s0]    = slot_mme_wait(s0);
                                up_slot_mme_wait_mask[s0] |= slot_mme_wait(s0);

                                emit_up_one_exp_explicit(gi, true, cur_half, slot_tpc_sob(s1), slot_mme_wait_mask[s1]);
                                mme_after(eg, pi.tight_up_e1, pi.tight_up_e1_fp, up_a_va,
                                          slots[s1], up_w3_va, slot_mme_sob(s1), slot_tpc_wait(s1) | up_wait_gather);
                                slot_mme_wait_mask[s1]    = slot_mme_wait(s1);
                                up_slot_mme_wait_mask[s1] |= slot_mme_wait(s1);
                                ++p;
                            }
                            while (hot_up_done < hot_up_cnt) emit_hot_up(hot_up_done++);
                            up_last_half = up_turn.last_half;
                            if (up_turn.emit_preload) {
                                // Stage 2's first cold expert unpacks under this chain's last Up GEMMs; the wait is the
                                // GEMMs that last read the free half.
                                const uint32_t ps0 = up_turn.preload_half * 2u;
                                if (try_emit_up_dual_explicit(turn_next_gi, up_turn.preload_half, slot_tpc_sob(ps0),
                                                              slot_mme_wait_mask[ps0] | slot_mme_wait_mask[ps0 + 1u])) {
                                    tm_up_preload = CmUpPreload{true, turn_next_gi, up_turn.preload_half};
                                    ++p_turn.turn_pre;
                                }
                            }
                        } else if (use_quad) {
                            emit_up_pair_exp(eg_beg, 0u, entry_w);
                            for (uint32_t p = 0u; p < sub_eg; ++p) {
                                const uint32_t cur_grp = (p & 1u) * 2u;
                                const bool     ahead   = p + 1u < sub_eg;
                                if (ahead) {
                                    emit_up_pair_exp(eg_beg + p + 1u, (p + 1u) & 1u,
                                                     p == 0u ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitMme);
                                }
                                up_beside(groups[eg_beg + p], slots[cur_grp], slots[cur_grp + 1u], ahead);
                            }
                        } else {
                            for (uint32_t p = 0u; p < sub_eg; ++p) {
                                emit_up_pair_exp(eg_beg + p, 0u, p == 0u ? entry_w : ::ge::ChainBarrierMode::kWaitMme);
                                up_beside(groups[eg_beg + p], slots[0], slots[1], false);
                            }
                        }
                    } else {
                        const bool can_hot_up_s = use_hot_fp8_tight_m && used_bmask != 0u &&
                                                  ((pi.tight_hbm_mask & used_bmask) == used_bmask);
                        const WeightRule up_rule{up_banks_ok ? WeightPick::kBankFixed : WeightPick::kSource,
                                                 {0u, 0u}, 0u,
                                                 {up_banks_ok ? lp.up_bank_vas[0] : 0u,
                                                  up_banks_ok ? lp.up_bank_vas[1] : 0u}};
                        build_tiles<std::vector<::ge::TpcLaunchParams>>(
                            2u, true, groups.data(), eg_beg, eg_end, up_rule,
                            [&](uint32_t e_id, uint64_t va[2]) {
                                HotFp8ExpertSlot hot{};
                                if (!can_hot_up_s || !hot_fp8_cache.lookup_slot(lid, e_id, hot)) return false;
                                va[0] = hot.w1_va;
                                va[1] = hot.w3_va;
                                ++built_hot_hits;
                                return true;
                            },
                            [&](uint32_t e_id, uint32_t part, const std::vector<::ge::TpcLaunchParams>*& exps,
                                uint64_t& src) { get_up_exp(e_id, part != 0u, exps, src); },
                            h_tm_tiles);
                        emit_single_tiles(h_tm_tiles);
                    }
                    } // end if (do_up)
                    auto emit_mid_ops = [&]() {
                        if (use_fused_mid_tm) {
                            // 2b+3+3b fused: single 24-TPC pass (Up-Rescale + SwiGLU+Q32 + FP8_143 row quant).
                            emit_tight_fused_mid();
                            return;
                        }
                        if (pi.use_fp8) {
                            emit_tight_rescales(/*is_up=*/true);
                        }

                        // 3. Single SwiGLU over tightly packed `span_rows`.
                        fill_swiglu_params_into(begin_tpc_pipe(TilePipe::kOff, 0u), swiglu_va, swiglu_hash,
                                                swiglu_small_vlm, sub_gu_va, sub_w_va, sub_act_va, lp.inter,
                                                span_rows);
                        if (pi.use_fp8) {
                            fill_bf16_to_f8_quant_params_into(begin_tpc_pipe(TilePipe::kOff, 0u),
                                                              fp8_scales.row_va, fp8_scales.row_hash,
                                                              fp8_scales.row_small_vlm, sub_act_va, sub_act_f8_va,
                                                              sub_act_rs_va, lb.dummy_sc_va, lp.inter, span_rows);
                        }
                    };
                    const uint32_t dn_wait_mid = do_mid ? kWaitLegacyTpc0 : 0u;
                    const bool dn_banks_ok = lp.down_bank_vas.size() >= 2u &&
                                             lp.down_bank_vas[0] != 0ULL && lp.down_bank_vas[1] != 0ULL &&
                                             lp.down_bank_vas[0] != lp.down_bank_vas[1];
                    const bool can_dual_dn = dn_banks_ok && dn_sub_eg >= 2u && dn_used_bmask != 0u &&
                                             ((pi.tight_dual_down & dn_used_bmask) == dn_used_bmask);
                    const bool use_true_dn = compact_moe_true_overlap_on() && pi.use_fp8;
                    // Turn overlap bit 0: the mid moves into the per-slot Down path below, behind the first Down
                    // pair unpack (its only reader is the Down GEMMs, which wait for it via `dn_wait_mid`).
                    const bool defer_mid = (turn_mode & kCmTurnEarlyDown) != 0u && do_mid && do_down && can_dual_dn && use_fused_mid_tm &&
                                           use_true_dn;
                    if (do_mid && !defer_mid) emit_mid_ops();

                    // 4. Down projections (w2) across active experts only, paired by matching bucket height
                    // for balanced Dual-MME + 4-slot quad-SRAM overlap.
                    if (do_down) {
                    if (can_dual_dn) {
                        const uint64_t b0 = lp.down_bank_vas[0];
                        const uint64_t b1 = lp.down_bank_vas[1];
                        const uint64_t bank_gap = (b0 < b1) ? (b1 - b0) : (b0 - b1);
                        const uint64_t fp8_tile_bytes = (lp.dn_quad_tile_bytes != 0ULL)
                                                            ? lp.dn_quad_tile_bytes
                                                            : detail::align_up_256(uint64_t(lp.inter) * uint64_t(lp.hidden));
                        const uint32_t n_pairs  = dn_sub_eg / 2u;
                        const bool has_odd_tail = (dn_sub_eg & 1u) != 0u;
                        const bool use_quad     = pi.use_fp8 &&
                                                  (n_pairs >= 2u || (use_true_dn && n_pairs == 1u && has_odd_tail)) &&
                                                  bank_gap >= 2ULL * fp8_tile_bytes;
                        const uint64_t slots[4] = {
                            b0, b1,
                            use_quad ? (b0 + fp8_tile_bytes) : b0,
                            use_quad ? (b1 + fp8_tile_bytes) : b1,
                        };
                        const auto entry_w = (prev_grp == ::ge::kScalGroupTpc)
                                                 ? ::ge::ChainBarrierMode::kWaitTpc
                                                 : (prev_grp == ::ge::kScalGroupMme ? ::ge::ChainBarrierMode::kWaitMme
                                                                                    : ::ge::ChainBarrierMode::kNone);
                        auto emit_dn_one_exp = [&](uint32_t gi, uint32_t slot_idx,
                                                   ::ge::ChainBarrierMode w, bool first_same) {
                            const uint32_t e_id = groups[gi].local_e;
                            if (e_id < lp.n_local) {
                                if ((slot_idx < 2u && lp.has_dn_base_slots) ||
                                    (slot_idx >= 2u && lp.has_dn_quad_slots)) {
                                    emit_exp_direct(lp.down_expands_slot[slot_idx][e_id], w, first_same);
                                    return;
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if ((slot_idx < 2u && rs.has_dn_base) || (slot_idx >= 2u && rs.has_dn_quad)) {
                                    emit_exp_direct(rs.w2_expands_slot[slot_idx], w, first_same);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* d_ex = nullptr;
                            uint64_t orig_va = 0ULL;
                            get_dn_exp(e_id, d_ex, orig_va);
                            emit_exp_to_slot_inplace(*d_ex, orig_va, slots[slot_idx], w, first_same);
                        };
                        auto emit_dn_one_exp_explicit = [&](uint32_t gi, uint32_t slot_idx,
                                                            uint8_t sig_slot, uint32_t wait_mask) {
                            const uint32_t e_id = groups[gi].local_e;
                            if (e_id < lp.n_local) {
                                if ((slot_idx < 2u && lp.has_dn_fast_base) ||
                                    (slot_idx >= 2u && lp.has_dn_fast_quad)) {
                                    copy_tpc_params_into(begin_tpc_explicit(sig_slot, wait_mask),
                                                         lp.down_fast_slot[slot_idx][e_id]);
                                    return;
                                }
                                if ((slot_idx < 2u && lp.has_dn_base_slots) ||
                                    (slot_idx >= 2u && lp.has_dn_quad_slots)) {
                                    emit_exp_direct_explicit(lp.down_expands_slot[slot_idx][e_id], sig_slot, wait_mask);
                                    return;
                                }
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                if ((slot_idx < 2u && rs.has_dn_base) || (slot_idx >= 2u && rs.has_dn_quad)) {
                                    emit_exp_direct_explicit(rs.w2_expands_slot[slot_idx], sig_slot, wait_mask);
                                    return;
                                }
                            }
                            const std::vector<::ge::TpcLaunchParams>* d_ex = nullptr;
                            uint64_t orig_va = 0ULL;
                            get_dn_exp(e_id, d_ex, orig_va);
                            emit_exp_to_slot_inplace_explicit(*d_ex, orig_va, slots[slot_idx], sig_slot, wait_mask);
                        };
                        auto emit_dn_pair_exp = [&](uint32_t gi0, uint32_t gi1, uint32_t slot_half,
                                                    ::ge::ChainBarrierMode w) {
                            emit_dn_one_exp(gi0, slot_half * 2u, w, false);
                            emit_dn_one_exp(gi1, slot_half * 2u + 1u, w, true);
                        };
                        uint32_t odd_tail_slot  = 0u;
                        bool odd_tail_preloaded = false;
                        if (use_true_dn) {
                            // True per-slot explicit-SOB ping-pong for Down (w2) + Hot-Expert HBM FP8 fast-path:
                            //   1. Cached hot experts run FIRST directly from HBM FP8 (Dual-MME pairs + optional
                            //      2-engine odd tail on MME SOB 0, zero TPC unpack ops, zero SRAM slots) while
                            //      24 TPCs pre-unpack the first cold Down experts into Quad-SRAM [0..3]!
                            //   2. Cold Down experts ping-pong across Quad-SRAM slots [0..3] via SOBs 1..4.
                            const bool can_hot_dn = use_hot_fp8_tight_m && dn_used_bmask != 0u &&
                                                    ((pi.tight_dual_down_hbm & dn_used_bmask) == dn_used_bmask) &&
                                                    ((pi.tight_hbm_mask & dn_used_bmask) == dn_used_bmask);
                            uint32_t cold_cnt = dn_sub_eg;
                            if (can_hot_dn) {
                                const HotFp8LayerState* hot_lst = hot_fp8_cache.layer_state(lid);
                                h_tm_hot_gis.clear();
                                h_tm_hot_slots.clear();
                                h_tm_cold_gis.clear();
                                HotFp8ExpertSlot hot_sl{};
                                for (uint32_t p = 0u; p < dn_sub_eg; ++p) {
                                    const uint32_t gi = dn_eg_beg + p;
                                    if (hot_fp8_cache.lookup_in_layer_slot(hot_lst, lid, groups[gi].local_e, hot_sl)) {
                                        h_tm_hot_gis.push_back(gi);
                                        h_tm_hot_slots.push_back(hot_sl);
                                    } else {
                                        h_tm_cold_gis.push_back(gi);
                                    }
                                }
                                cold_cnt = static_cast<uint32_t>(h_tm_cold_gis.size());
                            }
                            // Hot Down GEMMs read HBM and wait only for the mid; they go out after it (deferred or not).
                            uint32_t hot_dn_done = 0u;
                            auto hot_dn_units = [&]() -> uint32_t {
                                const uint32_t n = static_cast<uint32_t>(h_tm_hot_gis.size());
                                return n / 2u + (n & 1u);
                            };
                            auto emit_hot_dn_unit = [&](uint32_t p) {
                                const uint32_t hot_cnt   = static_cast<uint32_t>(h_tm_hot_gis.size());
                                const uint32_t hot_pairs = hot_cnt / 2u;
                                if (p < hot_pairs) {
                                    const TightMExpertGroup& e0 = groups[h_tm_hot_gis[2u * p]];
                                    const TightMExpertGroup& e1 = groups[h_tm_hot_gis[2u * p + 1u]];
                                    const HotFp8ExpertSlot& h0  = h_tm_hot_slots[2u * p];
                                    const HotFp8ExpertSlot& h1  = h_tm_hot_slots[2u * p + 1u];
                                    mme_after(e0, pi.tight_down_hbm_e0, pi.tight_down_hbm_e0_fp, dn_a_va,
                                              h0.w2_va, dn_c_va, 0u, dn_wait_mid);
                                    mme_after(e1, pi.tight_down_hbm_e1, pi.tight_down_hbm_e1_fp, dn_a_va,
                                              h1.w2_va, dn_c_va, 0u, dn_wait_mid);
                                    return;
                                }
                                const TightMExpertGroup& et = groups[h_tm_hot_gis[hot_cnt - 1u]];
                                const HotFp8ExpertSlot& ht  = h_tm_hot_slots[hot_cnt - 1u];
                                mme_after(et, pi.tight_down_hbm, pi.tight_down_hbm_fp, dn_a_va,
                                          ht.w2_va, dn_c_va, 0u, dn_wait_mid);
                            };
                            auto emit_hot_dn_mmes = [&]() {
                                while (hot_dn_done < hot_dn_units()) emit_hot_dn_unit(hot_dn_done++);
                            };

                            const uint32_t cold_pairs    = cold_cnt / 2u;
                            const bool     cold_has_odd  = (cold_cnt & 1u) != 0u;
                            const bool     cold_use_quad = use_quad && (cold_pairs >= 2u ||
                                                                        (cold_pairs == 1u && cold_has_odd));
                            constexpr uint32_t kAllMmeSobMask =
                                ((1u << ::ge::ChainSyncConfig::kNumMmeSobs) - 1u) << ::ge::ChainSyncConfig::kNumTpcSobs;
                            const bool dn_same_banks =
                                lp.up_bank_vas.size() >= 2u &&
                                lp.down_bank_vas[0] == lp.up_bank_vas[0] &&
                                lp.down_bank_vas[1] == lp.up_bank_vas[1];
                            auto dn_init_slot_wait = [&](uint32_t s) noexcept -> uint32_t {
                                if (!do_up) return 0u;
                                if (!up_used_explicit_sram || !dn_same_banks) return kAllMmeSobMask;
                                return up_slot_mme_wait_mask[s];
                            };
                            const bool use_pair_dn = compact_moe_pair_unpack_down_on(lp.rows) && lp.has_dn_pair_tmpl;
                            auto get_dn_pair_src = [&](uint32_t e_id) noexcept
                                -> const CompactMoeLayerPlan::PairUnpackSrc* {
                                if (e_id < lp.n_local) {
                                    return (e_id < lp.dn_pair_src.size() && lp.dn_pair_src[e_id].valid)
                                               ? &lp.dn_pair_src[e_id]
                                               : nullptr;
                                }
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                                return rs.dn_pair_src.valid ? &rs.dn_pair_src : nullptr;
                            };
                            auto dn_cold_gi = [&](uint32_t i) noexcept -> uint32_t {
                                return can_hot_dn ? h_tm_cold_gis[i] : (dn_eg_beg + i);
                            };
                            // The 2-expert pair unpack runs for cold pair p when both W2 sources exist and both have rows.
                            auto dn_pair_srcs = [&](uint32_t p, const CompactMoeLayerPlan::PairUnpackSrc*& src0,
                                                    const CompactMoeLayerPlan::PairUnpackSrc*& src1) -> bool {
                                const TightMExpertGroup& g0 = groups[dn_cold_gi(2u * p)];
                                const TightMExpertGroup& g1 = groups[dn_cold_gi(2u * p + 1u)];
                                src0 = use_pair_dn ? get_dn_pair_src(g0.local_e) : nullptr;
                                src1 = use_pair_dn ? get_dn_pair_src(g1.local_e) : nullptr;
                                return src0 != nullptr && src1 != nullptr && g0.chunk_beg < g0.chunk_end &&
                                       g1.chunk_beg < g1.chunk_end;
                            };
                            auto emit_dn_pair_unpack = [&](const CompactMoeLayerPlan::PairUnpackSrc& src0,
                                                           const CompactMoeLayerPlan::PairUnpackSrc& src1, uint32_t s0,
                                                           uint32_t wait_mask) {
                                ::ge::TpcLaunchParams& dst = begin_tpc_explicit(slot_tpc_sob(s0), wait_mask);
                                copy_tpc_params_into(dst, lp.dn_pair_tmpl);
                                auto set_va = [](::ge::BlockTpcTensor& bt, uint64_t va) noexcept {
                                    bt.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                                    bt.base_addr_high = static_cast<uint32_t>(va >> 32u);
                                };
                                set_va(dst.tensors[0], src0.packed_va);
                                set_va(dst.tensors[1], src0.scale_va);
                                set_va(dst.tensors[2], slots[s0]);
                                set_va(dst.tensors[3], src0.code_va);
                                set_va(dst.tensors[4], src0.dummy_scale_va);
                                set_va(dst.tensors[5], src1.packed_va);
                                set_va(dst.tensors[6], src1.scale_va);
                                set_va(dst.tensors[7], slots[s0 + 1u]);
                                set_va(dst.tensors[8], src1.code_va);
                            };
                            const CompactMoeLayerPlan::PairUnpackSrc* early_src0 = nullptr;
                            const CompactMoeLayerPlan::PairUnpackSrc* early_src1 = nullptr;
                            const bool early_pair_ok = cold_pairs > 0u && dn_pair_srcs(0u, early_src0, early_src1);
                            const CmDnTurn dn_turn = cm_plan_dn_turn(CmDnTurnIn{
                                turn_mode, do_mid && do_down, up_used_explicit_sram, dn_same_banks, cold_use_quad,
                                early_pair_ok, cold_pairs, up_last_half});
                            if (defer_mid) {
                                // Turn overlap bit 0: the first cold pair unpacks into the half the last Up GEMMs do
                                // not read, while they finish; then the mid, then every Down GEMM (all wait for it).
                                if (dn_turn.early) {
                                    const uint32_t es0 = dn_turn.first_half * 2u;
                                    emit_dn_pair_unpack(*early_src0, *early_src1, es0,
                                                        dn_init_slot_wait(es0) | dn_init_slot_wait(es0 + 1u));
                                    ++p_turn.turn_early;
                                }
                                emit_mid_ops();
                            }
                            if (can_hot_dn && !cm_hot_interleave_on()) emit_hot_dn_mmes();
                            bool slot_mme_used[4] = {false, false, false, false};
                            for (uint32_t p = 0u; p < cold_pairs; ++p) {
                                while (can_hot_dn && hot_dn_done < hot_units_due(p, cold_pairs, hot_dn_units())) emit_hot_dn_unit(hot_dn_done++);
                                const uint32_t gi0      = dn_cold_gi(2u * p);
                                const uint32_t gi1      = dn_cold_gi(2u * p + 1u);
                                const uint32_t cur_half = cm_cold_half(p, cold_use_quad, dn_turn.first_half);
                                const uint32_t s0       = cur_half * 2u;
                                const uint32_t s1       = s0 + 1u;
                                const TightMExpertGroup& e0 = groups[gi0];
                                const TightMExpertGroup& e1 = groups[gi1];

                                // 2-Expert Dual-Slot Batched Down Unpack (Mode 3, 9 tensors, full Quad-SRAM overlap):
                                // Unpacks E0.w2 -> slots[s0] and E1.w2 -> slots[s1] in ONE 24-TPC launch while
                                // preserving ping-pong overlap with the alternate SRAM half-bank!
                                if (use_pair_dn) {
                                    const CompactMoeLayerPlan::PairUnpackSrc* src0 = nullptr;
                                    const CompactMoeLayerPlan::PairUnpackSrc* src1 = nullptr;
                                    if (dn_pair_srcs(p, src0, src1)) {
                                        const uint32_t pair_wait =
                                            (slot_mme_used[s0] ? slot_mme_wait(s0) : dn_init_slot_wait(s0)) |
                                            (slot_mme_used[s1] ? slot_mme_wait(s1) : dn_init_slot_wait(s1));
                                        if (p != 0u || !dn_turn.early) emit_dn_pair_unpack(*src0, *src1, s0, pair_wait);
                                        mme_after(e0, pi.tight_down_e0, pi.tight_down_e0_fp, dn_a_va,
                                                  slots[s0], dn_c_va, slot_mme_sob(s0), slot_tpc_wait(s0) | dn_wait_mid);
                                        mme_after(e1, pi.tight_down_e1, pi.tight_down_e1_fp, dn_a_va,
                                                  slots[s1], dn_c_va, slot_mme_sob(s1), slot_tpc_wait(s0) | dn_wait_mid);
                                        slot_mme_used[s0] = true;
                                        slot_mme_used[s1] = true;
                                        continue;
                                    }
                                }

                                emit_dn_one_exp_explicit(gi0, s0, slot_tpc_sob(s0),
                                                         slot_mme_used[s0] ? slot_mme_wait(s0) : dn_init_slot_wait(s0));
                                mme_after(e0, pi.tight_down_e0, pi.tight_down_e0_fp, dn_a_va,
                                          slots[s0], dn_c_va, slot_mme_sob(s0), slot_tpc_wait(s0) | dn_wait_mid);
                                slot_mme_used[s0] = true;

                                emit_dn_one_exp_explicit(gi1, s1, slot_tpc_sob(s1),
                                                         slot_mme_used[s1] ? slot_mme_wait(s1) : dn_init_slot_wait(s1));
                                mme_after(e1, pi.tight_down_e1, pi.tight_down_e1_fp, dn_a_va,
                                          slots[s1], dn_c_va, slot_mme_sob(s1), slot_tpc_wait(s1) | dn_wait_mid);
                                slot_mme_used[s1] = true;
                            }
                            if (cold_has_odd) {
                                const uint32_t gi_t      = dn_cold_gi(cold_cnt - 1u);
                                const uint32_t tail_slot =
                                    cold_use_quad ? (cm_cold_half(cold_pairs, true, dn_turn.first_half) * 2u) : 0u;
                                const TightMExpertGroup& et = groups[gi_t];
                                emit_dn_one_exp_explicit(gi_t, tail_slot, slot_tpc_sob(tail_slot),
                                                         slot_mme_used[tail_slot] ? slot_mme_wait(tail_slot)
                                                                                  : dn_init_slot_wait(tail_slot));
                                mme_after(et, pi.tight_down, pi.tight_down_fp, dn_a_va,
                                          slots[tail_slot], dn_c_va, slot_mme_sob(tail_slot), slot_tpc_wait(tail_slot) | dn_wait_mid);
                                slot_mme_used[tail_slot] = true;
                            }
                            if (can_hot_dn) emit_hot_dn_mmes();
                        } else {
                            if (use_quad) {
                                emit_dn_pair_exp(dn_eg_beg, dn_eg_beg + 1u, 0u, entry_w);
                                for (uint32_t p = 0u; p < n_pairs; ++p) {
                                    const uint32_t cur_half = p & 1u;
                                    const uint32_t nxt_half = (p + 1u) & 1u;
                                    const uint32_t cur_grp  = cur_half * 2u;
                                    const TightMExpertGroup& e0 = groups[dn_eg_beg + 2u * p];
                                    const TightMExpertGroup& e1 = groups[dn_eg_beg + 2u * p + 1u];
                                    if (p + 1u < n_pairs) {
                                        // Explicit kWaitMme at p==0 costs 0 ns (Up MMEs already completed before SwiGLU)
                                        // and guarantees Up-SRAM reuse safety before overwriting Down slots[2..3].
                                        emit_dn_pair_exp(dn_eg_beg + 2u * (p + 1u), dn_eg_beg + 2u * (p + 1u) + 1u,
                                                         nxt_half, ::ge::ChainBarrierMode::kWaitMme);
                                    } else if (has_odd_tail) {
                                        // Overlap odd tail expert unpack into the alternate quad-SRAM half-bank
                                        // while the final Dual-MME pair executes from `cur_grp`.
                                        odd_tail_slot      = nxt_half * 2u;
                                        odd_tail_preloaded = true;
                                        emit_dn_one_exp(dn_eg_end - 1u, odd_tail_slot, ::ge::ChainBarrierMode::kWaitMme, false);
                                    }
                                    mme_beside(e0, pi.tight_down_e0, pi.tight_down_e0_fp, dn_a_va, slots[cur_grp], dn_c_va,
                                               p + 1u < n_pairs || has_odd_tail);
                                    mme_beside(e1, pi.tight_down_e1, pi.tight_down_e1_fp, dn_a_va, slots[cur_grp + 1u], dn_c_va, true);
                                }
                            } else {
                                for (uint32_t p = 0u; p < n_pairs; ++p) {
                                    const TightMExpertGroup& e0 = groups[dn_eg_beg + 2u * p];
                                    const TightMExpertGroup& e1 = groups[dn_eg_beg + 2u * p + 1u];
                                    const auto exp_w = (p == 0u) ? entry_w : ::ge::ChainBarrierMode::kWaitMme;
                                    emit_dn_pair_exp(dn_eg_beg + 2u * p, dn_eg_beg + 2u * p + 1u, 0u, exp_w);
                                    mme_beside(e0, pi.tight_down_e0, pi.tight_down_e0_fp, dn_a_va,
                                               slots[0], dn_c_va, false);
                                    mme_beside(e1, pi.tight_down_e1, pi.tight_down_e1_fp, dn_a_va, slots[1], dn_c_va, true);
                                }
                            }
                            if (has_odd_tail) {
                                const TightMExpertGroup& et = groups[dn_eg_end - 1u];
                                if (!odd_tail_preloaded) {
                                    emit_dn_one_exp(dn_eg_end - 1u, 0u, ::ge::ChainBarrierMode::kWaitMme, false);
                                }
                                mme_beside(et, pi.tight_down, pi.tight_down_fp, dn_a_va,
                                           slots[odd_tail_slot], dn_c_va, false);
                            }
                        }
                    } else {
                        const bool can_hot_dn_s = use_hot_fp8_tight_m && dn_used_bmask != 0u &&
                                                  ((pi.tight_hbm_mask & dn_used_bmask) == dn_used_bmask);
                        const WeightRule dn_rule{dn_banks_ok ? WeightPick::kBankAlternate : WeightPick::kSource,
                                                 {0u, 0u}, 0u,
                                                 {dn_banks_ok ? lp.down_bank_vas[0] : 0u,
                                                  dn_banks_ok ? lp.down_bank_vas[1] : 0u}};
                        build_tiles<std::vector<::ge::TpcLaunchParams>>(
                            1u, false, groups.data(), dn_eg_beg, dn_eg_end, dn_rule,
                            [&](uint32_t e_id, uint64_t va[2]) {
                                HotFp8ExpertSlot hot{};
                                if (!can_hot_dn_s || !hot_fp8_cache.lookup_slot(lid, e_id, hot)) return false;
                                va[0] = hot.w2_va;
                                return true;
                            },
                            [&](uint32_t e_id, uint32_t, const std::vector<::ge::TpcLaunchParams>*& exps,
                                uint64_t& src) { get_dn_exp(e_id, exps, src); },
                            h_tm_tiles);
                        emit_single_tiles(h_tm_tiles);
                    }
                    } // end if (do_down)
                    if (do_dn_rs) {
                        emit_tight_rescales(/*is_up=*/false);
                    }
                };

                const bool     fast_temp_compile = compact_moe_temp_ecb_fast_compile_on();
                const uint32_t kickoff_cfg       = compact_moe_kickoff_experts();
                const uint32_t phase_split_mode  = (!can_rmw3op_layer && can_async_main) ? compact_moe_phase_split_mode() : 0u;
                const uint32_t phase_k_up        = (phase_split_mode != 0u)
                                                       ? choose_cm_phase_k_up(n_eg, kickoff_cfg, use_small_m8,
                                                                              cm_kickoff_scale_on())
                                                       : 0u;
                // Stage 1 holds Up[0, phase_head); the three-stage kickoff runs Up[phase_head, phase_k_up) as its own
                // chain. Flag off: phase_head == phase_k_up (two stages).
                const uint32_t phase_head        = (phase_k_up > 0u)
                                                       ? choose_cm_kickoff_head(phase_k_up, kickoff_cfg, use_small_m8,
                                                                                cm_kickoff_3stage_on())
                                                       : 0u;
                uint32_t kickoff_k0 = 0u;
                if (can_rmw3op_layer) {
                    if (can_async_main && kickoff_cfg != 0u && n_eg > 12u) {
                        const uint32_t cand = (kickoff_cfg == kCompactMoeKickoffAuto) ? 4u : kickoff_cfg;
                        if (cand >= 2u && cand + 4u <= n_eg) kickoff_k0 = cand;
                    }
                } else if (phase_k_up == 0u && can_async_main) {
                    kickoff_k0 = choose_compact_moe_kickoff_k0(n_eg, kickoff_cfg);
                }
                const uint32_t first_end         = (phase_k_up > 0u)
                                                       ? phase_head
                                                       : ((kickoff_k0 > 0u && kickoff_k0 < n_eg) ? kickoff_k0 : n_eg);
                const TightMChainPhase first_phase =
                    (phase_k_up > 0u) ? TightMChainPhase::kGatherAndUpHead : TightMChainPhase::kAll;
                // Adds the op list just built to the rank-0 profile counters.
                auto note_built_ops = [&]() {
                    if (prof_on && rank == 0u) {
                        p_tm_ops    += h_tm_ops.size();
                        p_tm_rs_ops += built_rs_ops;
                        p_hot_hits  += built_hot_hits;
                        p_hot_tot   += built_hot_tot;
                    }
                };

                // Overlap building the kickoff (or monolithic) Tight-M op chain on CPU while
                // bkt_tok + route_w + slot_row + bkt_exp H2D is in flight.
                build_tight_m_ops_range(0u, first_end, first_phase);
                note_built_ops();

                if (!can_async_h2d && !card_tables) {
                    if (!copy_h2d(dev, lb.bkt_tok_va, h_bkt_tok.data(), b_tok, err)) return false;
                    if (!copy_h2d(dev, tm_w_base_va, h_bkt_w.data(), b_w, err)) return false;
                    if (!copy_h2d(dev, lb.slot_row_va, slot_row_p, b_sr, err)) return false;
                    if (b_exp > 0u && !copy_h2d(dev, tm_exp_base_va, h_tm_bkt_exp.data(), b_exp, err)) return false;
                }

                auto pt3 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt2;
                if (prof_on && rank == 0u) p_h2d += pms(pt2, pt3);

                auto submit_current_tm_ops = [&](::ge::ChainBuildOptions& tm_opts, std::string& tm_err) -> bool {
                    bool ok = false;
                    {
                        // Overlap H2D PDMA wait (if still pending) with CPU ECB Stage-1 + Stage-2 compilation.
                        ScopedTempChainPdmaWait pdma_wait(
                            (can_async_h2d && h2d_tgt != 0ULL) ? &dev : nullptr,
                            (can_async_h2d && h2d_tgt != 0ULL) ? &h2d_tgt : nullptr,
                            5000.0);
                        ok = can_async_main
                                 ? dev.launch_temp_chain_async(h_tm_ops, tm_opts, &tm_err, 5000.0)
                                 : dev.launch_temp_chain_sync(h_tm_ops, tm_opts, &tm_err, 5000.0);
                    }
                    if (!ok && !dev.poisoned() && !tm_opts.enable_qman_delta_compaction) {
                        // Fail-closed retry with full QMAN delta compaction ON before sub-chain splitting.
                        tm_opts.enable_qman_delta_compaction = true;
                        tm_opts.enable_qman_compaction       = true;
                        tm_err.clear();
                        ScopedTempChainPdmaWait pdma_wait(
                            (can_async_h2d && h2d_tgt != 0ULL) ? &dev : nullptr,
                            (can_async_h2d && h2d_tgt != 0ULL) ? &h2d_tgt : nullptr,
                            5000.0);
                        ok = can_async_main
                                 ? dev.launch_temp_chain_async(h_tm_ops, tm_opts, &tm_err, 5000.0)
                                 : dev.launch_temp_chain_sync(h_tm_ops, tm_opts, &tm_err, 5000.0);
                    }
                    return ok;
                };

                // Stage 1 (the list just built) from its prepared image; false: compile it.
                auto launch_stage1_image = [&](TightMChainPhase phase, uint32_t head,
                                               const ::ge::ChainBuildOptions& tm_opts) -> bool {
                    if (phase != TightMChainPhase::kGatherAndUpHead) return false;
                    const uint64_t key = stage1_key_with(
                        stage1_shape_key({&h_tm_plan, head, h_stage1_resident.data(), n_slots, gather_rows, 1u,
                                          static_cast<uint32_t>(h_tm_ops.size())}),
                        {lb.rows, lb.moe_gu_va, tm_bufs.x});
                    uint64_t no_copy = 0u;
                    return stage1_images.launch(dev, key, h_tm_ops, tm_opts, can_async_h2d ? h2d_tgt : no_copy);
                };

                // The list just built from the template of its structure; false: compile it.
                const bool use_ecb_patch =
                    mc == nullptr && can_async_main && fast_temp_compile && cm_ecb_patch_on();
                auto launch_from_template = [&](TightMChainPhase phase, uint32_t experts,
                                                const ::ge::ChainBuildOptions& tm_opts) -> bool {
                    const CmEcbSignature sig{cm_rows_bucket(total_rows, banz::kG2DefaultTpcCores), experts,
                                             static_cast<uint8_t>(phase),
                                             static_cast<uint8_t>((pi.use_fp8 ? 1u : 0u) | (can_rmw3op_layer ? 2u : 0u))};
                    uint64_t no_copy = 0u;
                    return ecb_patch.launch(dev, sig, h_tm_ops, tm_opts, can_async_h2d ? h2d_tgt : no_copy);
                };

                auto launch_built_range = [&](uint32_t r_beg, uint32_t r_end, TightMChainPhase phase,
                                              std::string& tm_err) -> bool {
                    auto tm_opts = default_chain_opts();
                    if (fast_temp_compile) {
                        tm_opts.enable_qman_delta_compaction = false;
                    }
                    const auto t_launch = stage1_kept ? std::chrono::steady_clock::now()
                                                      : std::chrono::steady_clock::time_point{};
                    const bool from_image = stage1_kept && launch_stage1_image(phase, r_end, tm_opts);
                    bool ok = from_image || (use_ecb_patch && launch_from_template(phase, r_end - r_beg, tm_opts)) ||
                              submit_current_tm_ops(tm_opts, tm_err);
                    if (stage1_kept && phase == TightMChainPhase::kGatherAndUpHead && ok && !from_image) {
                        stage1_images.note_compiled(dev, 1000.0 * pms(t_launch, std::chrono::steady_clock::now()));
                    }
                    if (!ok && !dev.poisoned() &&
                        ((r_end - r_beg) > 1u || phase == TightMChainPhase::kUpTailMidDownRescale)) {
                        if (can_async_h2d && h2d_tgt != 0ULL) {
                            if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, h2d_tgt, 5000.0, err)) {
                                return false;
                            }
                            h2d_tgt = 0ULL;
                        }
                        // Single chain exceeded ECB staging capacity: split into bounded async sub-chains
                        // preserving exact phase semantics (fail-closed across all phase-split stages).
                        constexpr uint32_t kMaxTightExpertsPerSubChain = 24u;
                        bool all_sub_ok = true;
                        if (phase == TightMChainPhase::kAll) {
                            for (uint32_t es = r_beg; es < r_end; es += kMaxTightExpertsPerSubChain) {
                                const uint32_t ee = std::min(r_end, es + kMaxTightExpertsPerSubChain);
                                build_tight_m_ops_range(es, ee, TightMChainPhase::kAll);
                                tm_err.clear();
                                if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                    all_sub_ok = false;
                                    break;
                                }
                            }
                        } else if (phase == TightMChainPhase::kUpTailAndMid) {
                            for (uint32_t es = r_beg; es < r_end; es += kMaxTightExpertsPerSubChain) {
                                const uint32_t ee = std::min(r_end, es + kMaxTightExpertsPerSubChain);
                                build_tight_m_ops_range(es, ee, TightMChainPhase::kUpOnly);
                                tm_err.clear();
                                if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                    all_sub_ok = false;
                                    break;
                                }
                            }
                            if (all_sub_ok) {
                                build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kMidOnly);
                                tm_err.clear();
                                all_sub_ok = submit_current_tm_ops(tm_opts, tm_err);
                            }
                        } else if (phase == TightMChainPhase::kUpTailMidDownRescale) {
                            for (uint32_t es = r_beg; es < r_end; es += kMaxTightExpertsPerSubChain) {
                                const uint32_t ee = std::min(r_end, es + kMaxTightExpertsPerSubChain);
                                build_tight_m_ops_range(es, ee, TightMChainPhase::kUpOnly);
                                tm_err.clear();
                                if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                    all_sub_ok = false;
                                    break;
                                }
                            }
                            if (all_sub_ok) {
                                build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kMidOnly);
                                tm_err.clear();
                                all_sub_ok = submit_current_tm_ops(tm_opts, tm_err);
                            }
                            if (all_sub_ok) {
                                for (uint32_t es = 0u; es < n_eg; es += kMaxTightExpertsPerSubChain) {
                                    const uint32_t ee = std::min(n_eg, es + kMaxTightExpertsPerSubChain);
                                    build_tight_m_ops_range(es, ee, TightMChainPhase::kDownOnly);
                                    tm_err.clear();
                                    if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                        all_sub_ok = false;
                                        break;
                                    }
                                }
                            }
                            if (all_sub_ok && pi.use_fp8) {
                                build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kDownRescaleOnly);
                                tm_err.clear();
                                all_sub_ok = submit_current_tm_ops(tm_opts, tm_err);
                            }
                        } else if (phase == TightMChainPhase::kDownAndRescale) {
                            for (uint32_t es = r_beg; es < r_end; es += kMaxTightExpertsPerSubChain) {
                                const uint32_t ee = std::min(r_end, es + kMaxTightExpertsPerSubChain);
                                build_tight_m_ops_range(es, ee, TightMChainPhase::kDownOnly);
                                tm_err.clear();
                                if (!submit_current_tm_ops(tm_opts, tm_err)) {
                                    all_sub_ok = false;
                                    break;
                                }
                            }
                            if (all_sub_ok && pi.use_fp8) {
                                build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kDownRescaleOnly);
                                tm_err.clear();
                                all_sub_ok = submit_current_tm_ops(tm_opts, tm_err);
                            }
                        } else {
                            all_sub_ok = false;
                        }
                        ok = all_sub_ok;
                    }
                    return ok;
                };

                std::string tm_err;
                bool tm_ok = false;
                if (phase_k_up > 0u) {
                    // Phase-Split async pipeline (rs_ops = 2.0, zero duplicate gather/mid/rescale):
                    //   Stage 1: gather_f8 (ALL rows) + Up[0 .. phase_k_up) -> minimal exposed CPU compile
                    //   Mode 2 (2-stage default):
                    //     Stage 2: Up[phase_k_up .. n_eg) + fused_mid (ALL) + Down[0 .. n_eg) + down_rescale (ALL)
                    //   Mode 1 (3-stage A/B):
                    //     Stage 2: Up[phase_k_up .. n_eg) + fused_mid (ALL)
                    //     Stage 3: Down[0 .. n_eg) + down_rescale (ALL)
                    //   Three-stage kickoff (BANZ_DSV41_CM_KICKOFF_3STAGE=1): stage 1 holds Up[0 .. phase_head) and
                    //   Up[phase_head .. phase_k_up) runs as its own chain, compiled while stage 1 runs.
                    tm_ok = launch_built_range(0u, phase_head, TightMChainPhase::kGatherAndUpHead, tm_err);
                    const bool head_failed = !tm_ok;
                    if (tm_ok && phase_head < phase_k_up) {
                        build_tight_m_ops_range(phase_head, phase_k_up, TightMChainPhase::kUpOnly);
                        note_built_ops();
                        tm_ok = launch_built_range(phase_head, phase_k_up, TightMChainPhase::kUpOnly, tm_err);
                    }
                    if (head_failed && !dev.poisoned()) {
                        // Stage 1 failed before submitting anything -> fall back cleanly to kAll sub-chains.
                        tm_err.clear();
                        build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kAll);
                        tm_ok = launch_built_range(0u, n_eg, TightMChainPhase::kAll, tm_err);
                    } else if (tm_ok && phase_split_mode >= 2u) {
                        build_tight_m_ops_range(phase_k_up, n_eg, TightMChainPhase::kUpTailMidDownRescale);
                        note_built_ops();
                        tm_ok = launch_built_range(phase_k_up, n_eg, TightMChainPhase::kUpTailMidDownRescale, tm_err);
                    } else if (tm_ok) {
                        build_tight_m_ops_range(phase_k_up, n_eg, TightMChainPhase::kUpTailAndMid);
                        note_built_ops();
                        tm_ok = launch_built_range(phase_k_up, n_eg, TightMChainPhase::kUpTailAndMid, tm_err);
                        if (tm_ok) {
                            build_tight_m_ops_range(0u, n_eg, TightMChainPhase::kDownAndRescale);
                            note_built_ops();
                            tm_ok = launch_built_range(0u, n_eg, TightMChainPhase::kDownAndRescale, tm_err);
                        }
                    }
                } else {
                    tm_ok = launch_built_range(0u, first_end, TightMChainPhase::kAll, tm_err);
                    if (tm_ok && first_end < n_eg) {
                        // Kickoff [0, first_end) is now executing on GPU; build & compile tail [first_end, n_eg)
                        // on host CPU completely overlapped behind the kickoff GPU compute!
                        build_tight_m_ops_range(first_end, n_eg, TightMChainPhase::kAll);
                        note_built_ops();
                        tm_ok = launch_built_range(first_end, n_eg, TightMChainPhase::kAll, tm_err);
                    }
                }
                if (!tm_ok) {
                    if (err != nullptr) *err = tm_err.empty() ? "compact_moe: tight_m temp chain failed" : tm_err;
                    return false;
                }

                auto pt4 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt3;
                if (prof_on && rank == 0u) p_chain += pms(pt3, pt4);
                // The layer's chains are out: a structure asked for often enough gets its template while they run (its
                // own time, not in chain=; the [STATS] line of the templates tells it).
                if (use_ecb_patch) ecb_patch.prepare(dev);
                finish_layer_epilogue();
                return true;
            }

            if (mc != nullptr) {
                if (err != nullptr) {
                    *err = "compact_moe: multi-chunk Tight-M plan exceeded slab cap=" + std::to_string(lb.cap);
                }
                return false;
            }
            // Fail-closed fallback: total_packed_rows exceeded `lp.cap`; replay collected routed tokens
            // directly into the fixed-bucket `lp.chain` + `ovf_ops` buffers without double-routing EPLB.
            if (lp.cap < lp.n_local * lp.m_exp) {
                if (err != nullptr) {
                    *err = "compact_moe: small-row Tight-M plan exceeded arena cap=" + std::to_string(lp.cap);
                }
                return false;
            }
            if (h_bkt_tok.size() != lp.cap) h_bkt_tok.resize(lp.cap);
            if (h_bkt_w.size() != lp.cap) h_bkt_w.resize(lp.cap);
            if (h_counts.size() != lp.n_local) h_counts.resize(lp.n_local);
            std::memset(h_bkt_tok.data(), 0xFF, lp.cap * sizeof(int32_t));
            std::memset(h_bkt_w.data(), 0, lp.cap * sizeof(float));
            std::memset(h_counts.data(), 0, lp.n_local * sizeof(uint32_t));
            if (h_ovf_by_e.size() < n_slots) h_ovf_by_e.resize(n_slots);
            int32_t* const fb_tok_p  = h_bkt_tok.data();
            float*   const fb_w_p    = h_bkt_w.data();
            uint32_t* const fb_cnt_p = h_counts.data();
            for (size_t ri = 0u; ri < h_tm_routed_cnt; ++ri) {
                const TightMRoutedItem& it = r_dst[ri];
                if (it.local_slot < n_local) {
                    const uint32_t c = fb_cnt_p[it.local_slot]++;
                    if (c < m_exp) {
                        const uint32_t row = it.local_slot * m_exp + c;
                        fb_tok_p[row]      = it.tok;
                        fb_w_p[row]        = it.w;
                        slot_row_p[it.tk]  = static_cast<int32_t>(row);
                    } else {
                        h_ovf_by_e[it.local_slot].push_back({it.tk, it.tok, it.w});
                        any_ovf = true;
                    }
                } else if (it.local_slot < n_slots) {
                    h_ovf_by_e[it.local_slot].push_back({it.tk, it.tok, it.w});
                    any_ovf = true;
                }
            }
        } else {
            int32_t* const bkt_tok_p  = h_bkt_tok.data();
            float*   const bkt_w_p    = h_bkt_w.data();
            uint32_t* const counts_p  = h_counts.data();
            if (rep_slots != nullptr) {
                eplb_router.route_layer(
                    static_cast<uint32_t>(lid), rank, topk_ids_ptr, topk_w_ptr, eff_rows, top_k,
                    [&](uint32_t tk, uint32_t tok, uint32_t /*eid*/, uint32_t local_slot, float w) {
                        if (local_slot < n_local) {
                            const uint32_t c = counts_p[local_slot]++;
                            if (c < m_exp) {
                                const uint32_t row = local_slot * m_exp + c;
                                bkt_tok_p[row] = static_cast<int32_t>(tok);
                                bkt_w_p[row]   = w;
                                slot_row_p[tk] = static_cast<int32_t>(row);
                            } else {
                                h_ovf_by_e[local_slot].push_back({tk, static_cast<int32_t>(tok), w});
                                any_ovf = true;
                            }
                        } else if (local_slot < n_slots) {
                            h_ovf_by_e[local_slot].push_back({tk, static_cast<int32_t>(tok), w});
                            any_ovf = true;
                        }
                    });
            } else {
                for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
                    const size_t base_tk = size_t(tok) * top_k;
                    for (uint32_t k = 0u; k < top_k; ++k) {
                        const size_t tk = base_tk + k;
                        const int32_t eid = topk_ids_ptr[tk];
                        if (eid < 0) continue;
                        const uint32_t ueid = static_cast<uint32_t>(eid);
                        const uint32_t rem = pow2_world ? (ueid & w_mask) : (ueid % own.world);
                        if (rem != own.rank) continue;
                        const uint32_t l = pow2_world ? (ueid >> w_shift) : (ueid / own.world);
                        if (l >= n_local) continue;
                        const uint32_t c = counts_p[l]++;
                        const float w = topk_w_ptr[tk];
                        if (c < m_exp) {
                            const uint32_t row = l * m_exp + c;
                            bkt_tok_p[row] = static_cast<int32_t>(tok);
                            bkt_w_p[row]   = w;
                            slot_row_p[tk] = static_cast<int32_t>(row);
                        } else {
                            h_ovf_by_e[l].push_back({static_cast<uint32_t>(tk), static_cast<int32_t>(tok), w});
                            any_ovf = true;
                        }
                    }
                }
            }
        }

        int32_t* const bkt_tok_p = h_bkt_tok.data();
        float*   const bkt_w_p   = h_bkt_w.data();

        const size_t b_tok  = lp.cap * sizeof(int32_t);
        const size_t b_w    = lp.cap * sizeof(float);
        const size_t b_sr   = n_tk * sizeof(int32_t);
        const size_t off_w  = (b_tok + 63u) & ~size_t(63u);
        const size_t off_sr = (off_w + b_w + 63u) & ~size_t(63u);
        const bool can_async_h2d = (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                                    off_sr + b_sr <= dev.scratch_bytes());
        uint64_t h2d_tgt = 0u;
        bool slot_row_uploaded = false;
        if (can_async_h2d) {
            auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
            std::memcpy(sb, bkt_tok_p, b_tok);
            std::memcpy(sb + off_w, bkt_w_p, b_w);
            if (!any_ovf) {
                // Fast non-overflow path: upload bkt_tok + route_w + slot_row in ONE PDMA batch (1 wait instead of 2).
                std::memcpy(sb + off_sr, slot_row_p, b_sr);
                if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.bkt_tok_va, dev.scratch_dev_va(), b_tok,
                                           &h2d_tgt, err) ||
                    !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.route_w_va, dev.scratch_dev_va() + off_w, b_w,
                                           &h2d_tgt, err) ||
                    !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.slot_row_va, dev.scratch_dev_va() + off_sr, b_sr,
                                           &h2d_tgt, err)) {
                    return false;
                }
                slot_row_uploaded = true;
            } else {
                // Submit bkt_tok + route_w H2D early so they transfer in parallel with overflow/replica packing.
                if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.bkt_tok_va, dev.scratch_dev_va(), b_tok,
                                           &h2d_tgt, err) ||
                    !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.route_w_va, dev.scratch_dev_va() + off_w, b_w,
                                           &h2d_tgt, err)) {
                    for (auto& v : h_ovf_by_e) v.clear();
                    return false;
                }
            }
        }

        size_t n_ovf_used = 0u;
        uint32_t ovf_rows_tot = 0u;
        if (any_ovf) {
            uint32_t cursor = lp.cap;
            for (uint32_t l = 0u; l < n_slots; ++l) {
                auto& vec = h_ovf_by_e[l];
                if (vec.empty()) continue;
                for (size_t off = 0u; off < vec.size(); off += lp.m_exp) {
                    const size_t cnt = std::min<size_t>(lp.m_exp, vec.size() - off);
                    const uint32_t m_rows = (cnt <= 32u && pi.has_ovf32)
                                                ? 32u
                                                : ((cnt <= 64u && pi.has_ovf64)
                                                       ? 64u
                                                       : ((cnt <= 128u && pi.has_ovf128) ? 128u : lp.m_exp));
                    if (cursor + m_rows - lp.cap > lp.max_ovf) {
                        if (err != nullptr) *err = "compact_moe: overflow rows exceeded moe_rout tail";
                        for (auto& v : h_ovf_by_e) v.clear();
                        return false;
                    }
                    if (n_ovf_used >= h_ovf_chunks.size()) h_ovf_chunks.emplace_back();
                    OvfChunk& ch = h_ovf_chunks[n_ovf_used++];
                    ch.local_e  = l;
                    ch.row_base = cursor;
                    ch.m_rows   = m_rows;
                    ch.ovf_off  = ovf_rows_tot;
                    if (ch.tok.size() != m_rows) ch.tok.resize(m_rows);
                    if (ch.w.size() != m_rows) ch.w.resize(m_rows);
                    std::memset(ch.tok.data(), 0xFF, m_rows * sizeof(int32_t));
                    std::memset(ch.w.data(), 0, m_rows * sizeof(float));
                    for (size_t j = 0u; j < cnt; ++j) {
                        ch.tok[j] = vec[off + j].tok;
                        ch.w[j]   = vec[off + j].w;
                        slot_row_p[vec[off + j].tk] = static_cast<int32_t>(cursor + j);
                    }
                    cursor       += m_rows;
                    ovf_rows_tot += m_rows;
                }
                vec.clear();
            }
        }
        h_ovf_chunks.resize(n_ovf_used);

        auto pt2 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt1;
        if (prof_on && rank == 0u) p_route += pms(pt1, pt2);

        if (can_async_h2d) {
            if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, h2d_tgt, 5000.0, err)) {
                return false;
            }
        } else {
            if (!copy_h2d(dev, lp.bkt_tok_va, bkt_tok_p, b_tok, err)) return false;
            if (!copy_h2d(dev, lp.route_w_va, bkt_w_p, b_w, err)) return false;
            if (!copy_h2d(dev, lp.slot_row_va, slot_row_p, b_sr, err)) return false;
            slot_row_uploaded = true;
        }

        auto pt3 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt2;
        if (prof_on && rank == 0u) p_h2d += pms(pt2, pt3);

        // Launch main chain immediately once bkt_tok + route_w are in HBM:
        // - if no overflow: slot_row is already uploaded; moe_combine follows in-order with 0 host wait!
        // - if overflow: slot_row + ovf_tok + ovf_w H2D + ECB build all overlap with lp.chain on silicon!
        std::vector<::ge::ChainOpSpec> temp_ops;  // the main chain's ops when host_shared had no room to keep it
        if (!lp.chain.valid()) {
            if (!prepare_fixed_dual_layer_chain(dev, pi, lp, lid, err, &temp_ops)) return false;
        }
        bool main_chain_inflight = false;
        if (can_async_main) {
            if (!launch_main_chain(dev, lp, temp_ops, true, err)) return false;
            main_chain_inflight = !h_ovf_chunks.empty();
        } else {
            if (!slot_row_uploaded) {
                if (!copy_h2d(dev, lp.slot_row_va, slot_row_p, b_sr, err)) return false;
                slot_row_uploaded = true;
            }
            if (!launch_main_chain(dev, lp, temp_ops, false, err)) return false;
        }
        auto pt4 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt3;
        if (prof_on && rank == 0u) p_chain += pms(pt3, pt4);

        if (!h_ovf_chunks.empty()) {
            const ::ge::TpcKernelSlot* swiglu_slot = d.executor().tpc_registry().find(expert_kernel_names().swiglu);
            if (swiglu_slot == nullptr) {
                if (main_chain_inflight) { std::string we; (void)dev.wait_chain(&we, 5000.0); }
                if (err != nullptr) *err = "compact_moe: missing swiglu kernel for overflow";
                return false;
            }
            const uint64_t h_row_bytes   = uint64_t(lp.hidden) * 2ULL;
            const uint64_t up_row_bytes  = uint64_t(2u * lp.inter) * 2ULL;
            const uint64_t act_row_bytes = uint64_t(lp.inter) * 2ULL;
            const uint32_t n_ovf         = static_cast<uint32_t>(h_ovf_chunks.size());
            const uint32_t total_ovf     = ovf_rows_tot;

            // Fast zero-drain batched overflow/replica execution: dedicated ovf_tok_va/ovf_w_va are
            // disjoint from lp.chain's bkt_tok_va/route_w_va, so slot_row + ovf_tok + ovf_w H2D,
            // ECB compilation, and async submission all overlap with lp.chain with ZERO host chain wait!
            bool ran_batched_ovf = false;
            if (batch_ovf_on && total_ovf > 0u && total_ovf <= lp.cap) {
                for (uint32_t c = 0u; c < n_ovf; ++c) {
                    const OvfChunk& oc = h_ovf_chunks[c];
                    std::memcpy(h_bkt_tok.data() + oc.ovf_off, oc.tok.data(), oc.m_rows * sizeof(int32_t));
                    std::memcpy(h_bkt_w.data() + oc.ovf_off, oc.w.data(), oc.m_rows * sizeof(float));
                }

                // Combine slot_row + ovf_tok + ovf_w into ONE async PDMA batch overlapped with lp.chain!
                const size_t ob_tok = total_ovf * sizeof(int32_t);
                const size_t ob_w   = total_ovf * sizeof(float);
                const size_t off_ot = slot_row_uploaded ? 0u : ((b_sr + 63u) & ~size_t(63u));
                const size_t off_ow = (off_ot + ob_tok + 63u) & ~size_t(63u);
                const bool use_scr_ovf = dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                                         off_ow + ob_w <= dev.scratch_bytes();
                uint64_t ovf_h2d_tgt = 0u;
                if (use_scr_ovf) {
                    auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
                    if (!slot_row_uploaded) {
                        std::memcpy(sb, slot_row_p, b_sr);
                        if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.slot_row_va, dev.scratch_dev_va(),
                                                   b_sr, &ovf_h2d_tgt, err)) {
                            return false;
                        }
                        slot_row_uploaded = true;
                    }
                    std::memcpy(sb + off_ot, h_bkt_tok.data(), ob_tok);
                    std::memcpy(sb + off_ow, h_bkt_w.data(), ob_w);
                    if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.ovf_tok_va, dev.scratch_dev_va() + off_ot,
                                               ob_tok, &ovf_h2d_tgt, err) ||
                        !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.ovf_w_va,
                                               dev.scratch_dev_va() + off_ow, ob_w, &ovf_h2d_tgt, err)) {
                        return false;
                    }
                } else {
                    if (!slot_row_uploaded) {
                        if (!copy_h2d(dev, lp.slot_row_va, slot_row_p, b_sr, err)) return false;
                        slot_row_uploaded = true;
                    }
                    if (!copy_h2d(dev, lp.ovf_tok_va, h_bkt_tok.data(), ob_tok, err)) return false;
                    if (!copy_h2d(dev, lp.ovf_w_va, h_bkt_w.data(), ob_w, err)) return false;
                }

                static const bool ovf_pipe_on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_OVF_PIPE");

                auto build_ovf_ops_range = [&](uint32_t c_start, uint32_t c_limit) {
                    const uint32_t sub_n     = c_limit - c_start;
                    const uint32_t base_off  = h_ovf_chunks[c_start].ovf_off;
                    const uint32_t sub_rows  = (h_ovf_chunks[c_limit - 1u].ovf_off + h_ovf_chunks[c_limit - 1u].m_rows) - base_off;

                    h_ovf_ops.clear();
                    if (h_ovf_ops.capacity() < size_t(sub_n) * 8u + 4u) h_ovf_ops.reserve(size_t(sub_n) * 8u + 4u);
                    TurnRows r(h_ovf_ops);

                    struct OvfTile {
                        const std::vector<::ge::TpcLaunchParams>* expands      = nullptr;
                        const ::ge::MmeDescriptorTemplate*        tmpl         = nullptr;
                        uint64_t                                  bank_va      = 0ULL;
                        uint64_t                                  orig_bank_va = 0ULL;
                        uint32_t                                  c_idx        = 0u;
                        uint32_t                                  c_end        = 0u;
                        bool                                      is_up        = false;
                        bool                                      is_w3        = false;
                    };
                    auto emit_x = [&](const OvfTile& t, TilePipe lead, uint8_t bank) {
                        const auto& exps = *t.expands;
                        for (size_t j = 0u; j < exps.size(); ++j) {
                            r.tpc(remap_tpc_sram_dst(exps[j], t.orig_bank_va, t.bank_va), j == 0u ? lead : TilePipe::kExpandSibling,
                                  bank);
                        }
                    };
                    auto emit_t = [&](const OvfTile& t, TilePipe lead, uint8_t bank) {
                        for (uint32_t c = t.c_idx; c < t.c_end; ++c) {
                            const OvfChunk& oc = h_ovf_chunks[c];
                            const uint32_t loc_off = oc.ovf_off - base_off;
                            const ::ge::MmeDescriptorTemplate* tmpl =
                                t.is_up ? pi.ovf_up_tmpl(oc.m_rows) : pi.ovf_dn_tmpl(oc.m_rows);
                            const uint64_t a_va = t.is_up
                                ? (pi.use_fp8 ? (lp.x_f8_va + uint64_t(loc_off) * lp.hidden)
                                              : (lp.x_bkt_va + uint64_t(loc_off) * h_row_bytes))
                                : (pi.use_fp8 ? (lp.act_f8_va + uint64_t(loc_off) * lp.inter)
                                              : (lp.moe_act_va + uint64_t(loc_off) * act_row_bytes));
                            const uint64_t c_va = t.is_up
                                ? (lp.moe_gu_va + uint64_t(loc_off) * up_row_bytes +
                                   (t.is_w3 ? uint64_t(lp.inter) * 2ULL : 0ULL))
                                : (lp.moe_rout_va + uint64_t(oc.row_base) * h_row_bytes);
                            r.mme(*tmpl, a_va, t.bank_va, c_va, c == t.c_idx ? lead : TilePipe::kMmeSibling, bank);
                        }
                    };
                    auto emit_ovf_tiles = [&](const std::vector<OvfTile>& tiles) {
                        for (size_t s = 0u; s < tiles.size();) {
                            size_t e = s + 1u;
                            if (ovf_pipe_on && tiles[s].bank_va != 0ULL && !tiles[s].expands->empty()) {
                                while (e < tiles.size() && tiles[e].bank_va != 0ULL && !tiles[e].expands->empty() &&
                                       tiles[e].bank_va != tiles[e - 1u].bank_va) {
                                    ++e;
                                }
                            }
                            const size_t n = e - s;
                            if (n < 2u) {
                                emit_x(tiles[s], TilePipe::kOff, 0u);
                                emit_t(tiles[s], TilePipe::kOff, 0u);
                            } else {
                                auto bank_of = [](size_t i) noexcept -> uint8_t {
                                    return static_cast<uint8_t>((i & 1u) + 1u);
                                };
                                emit_x(tiles[s], TilePipe::kOff, bank_of(0u));
                                emit_x(tiles[s + 1u], TilePipe::kExpandLead, bank_of(1u));
                                for (size_t i = 0u; i < n; ++i) {
                                    emit_t(tiles[s + i],
                                           i + 1u == n ? TilePipe::kMmeLead : TilePipe::kMmeSibling,
                                           bank_of(i));
                                    if (i + 2u < n) {
                                        emit_x(tiles[s + i + 2u], TilePipe::kExpandLead, bank_of(i + 2u));
                                    }
                                }
                            }
                            s = e;
                        }
                    };

                    auto emit_ovf_rescales = [&](bool is_up) {
                        struct RsSpan {
                            uint32_t e_id;
                            uint32_t loc_off0;
                            uint32_t rb0;
                            uint32_t e_rows;
                        };
                        std::vector<RsSpan> spans;
                        spans.reserve(sub_n);
                        uint32_t ci = c_start;
                        while (ci < c_limit) {
                            const uint32_t e_id     = h_ovf_chunks[ci].local_e;
                            const uint32_t loc_off0 = h_ovf_chunks[ci].ovf_off - base_off;
                            const uint32_t rb0      = h_ovf_chunks[ci].row_base;
                            uint32_t e_rows = 0u;
                            uint32_t ce = ci;
                            while (ce < c_limit && h_ovf_chunks[ce].local_e == e_id) {
                                e_rows += h_ovf_chunks[ce].m_rows;
                                ++ce;
                            }
                            spans.push_back(RsSpan{e_id, loc_off0, rb0, e_rows});
                            ci = ce;
                        }
                        const uint32_t k_spans = static_cast<uint32_t>(spans.size());
                        if (k_spans == 0u) return;
                        const uint32_t n_tpc    = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 32u);
                        const uint32_t n_dim    = is_up ? (2u * lp.inter) : lp.hidden;
                        const uint32_t n_chunks = (n_dim + 127u) / 128u;
                        std::array<uint32_t, 32> tpc_load{};
                        uint32_t t_cursor = 0u;
                        for (uint32_t si = 0u; si < k_spans; ++si) {
                            const RsSpan& sp = spans[si];
                            const uint64_t io_va = is_up
                                ? (lp.moe_gu_va + uint64_t(sp.loc_off0) * up_row_bytes)
                                : (lp.moe_rout_va + uint64_t(sp.rb0) * h_row_bytes);
                            const uint64_t rs_va = (is_up ? lp.x_row_scale_va : lp.act_row_scale_va) +
                                                   uint64_t(sp.loc_off0) * sizeof(float);
                            uint64_t cs_va = 0ULL;
                            if (sp.e_id < lp.n_local) {
                                cs_va = is_up ? fp8_scales.up_scale_va(lid, sp.e_id)
                                              : fp8_scales.w2_scale_va(lid, sp.e_id);
                            } else {
                                const EplbLayerReplicaSlot& rs = (*rep_slots)[sp.e_id - lp.n_local];
                                cs_va = is_up ? rs.up_c_scale_va : rs.w2_c_scale_va;
                            }
                            ::ge::TpcLaunchParams p = make_f8_post_mme_rescale_params(
                                fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                                io_va, io_va, rs_va, cs_va, n_dim, sp.e_rows, false);
                            int32_t explicit_tpc = -1;
                            if (k_spans >= 2u && n_tpc >= 2u) {
                                if (k_spans <= n_tpc) {
                                    const uint32_t base  = n_tpc / k_spans;
                                    const uint32_t rem   = n_tpc % k_spans;
                                    const uint32_t t_cnt = base + (si < rem ? 1u : 0u);
                                    choose_tpc_2d_box(n_chunks, sp.e_rows, t_cnt, p.box_size[0], p.box_size[1]);
                                    explicit_tpc = static_cast<int32_t>(t_cursor);
                                    t_cursor += t_cnt;
                                } else {
                                    uint32_t best_t = 0u;
                                    for (uint32_t t = 1u; t < n_tpc; ++t) {
                                        if (tpc_load[t] < tpc_load[best_t]) best_t = t;
                                    }
                                    p.box_size[0] = n_chunks;
                                    p.box_size[1] = sp.e_rows;
                                    explicit_tpc  = static_cast<int32_t>(best_t);
                                    tpc_load[best_t] += sp.e_rows;
                                }
                            }
                            r.tpc(p, ::ge::ChainBarrierMode::kWaitMme, si > 0u, explicit_tpc);
                        }
                    };

                    const uint64_t sub_tok_va = lp.ovf_tok_va + uint64_t(base_off) * sizeof(int32_t);
                    const uint64_t sub_w_va   = lp.ovf_w_va + uint64_t(base_off) * sizeof(float);

                    // 1. Gather overflow/replica rows into dead `x_bkt_va` using disjoint `ovf_tok_va`.
                    r.tpc(make_gather_params(lp.ffn_in_q8_va, lp.rows, sub_tok_va, lp.x_bkt_va, lp.dummy_sc_va, lp.hidden, sub_rows));
                    if (pi.use_fp8) {
                        r.tpc(row_quant_params(lp.x_bkt_va, lp.x_f8_va, lp.x_row_scale_va, lp.dummy_sc_va, lp.hidden, sub_rows));
                    }

                    // 2. Up projections (w1, w3) grouped by consecutive chunks, ping-ponged across alternating SRAM banks.
                    std::vector<OvfTile> up_tiles;
                    up_tiles.reserve(size_t(sub_n) * 2u);
                    uint32_t c_idx = c_start;
                    while (c_idx < c_limit) {
                        const uint32_t e_id = h_ovf_chunks[c_idx].local_e;
                        uint32_t c_end = c_idx + 1u;
                        while (c_end < c_limit && h_ovf_chunks[c_end].local_e == e_id) ++c_end;
                        if (e_id < lp.n_local) {
                            const uint32_t t_w1 = e_id * 2u;
                            const uint32_t t_w3 = e_id * 2u + 1u;
                            up_tiles.push_back(OvfTile{&lp.up_expands[t_w1], &pi.tmpl_up, lp.up_bank_vas[t_w1],
                                                       lp.up_bank_vas[t_w1], c_idx, c_end, true, false});
                            up_tiles.push_back(OvfTile{&lp.up_expands[t_w3], &pi.tmpl_up, lp.up_bank_vas[t_w3],
                                                       lp.up_bank_vas[t_w3], c_idx, c_end, true, true});
                        } else {
                            const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                            up_tiles.push_back(OvfTile{&rs.w1_expands, &pi.tmpl_up, rs.up_w1_bank_va,
                                                       rs.up_w1_bank_va, c_idx, c_end, true, false});
                            up_tiles.push_back(OvfTile{&rs.w3_expands, &pi.tmpl_up, rs.up_w3_bank_va,
                                                       rs.up_w3_bank_va, c_idx, c_end, true, true});
                        }
                        c_idx = c_end;
                    }
                    emit_ovf_tiles(up_tiles);
                    if (pi.use_fp8) {
                        emit_ovf_rescales(/*is_up=*/true);
                    }

                    // 3. Single SwiGLU over all `sub_rows` using disjoint `sub_w_va`.
                    r.tpc(make_swiglu_params(*swiglu_slot, lp.moe_gu_va, sub_w_va, lp.moe_act_va, lp.inter, sub_rows));
                    if (pi.use_fp8) {
                        r.tpc(row_quant_params(lp.moe_act_va, lp.act_f8_va, lp.act_row_scale_va, lp.dummy_sc_va, lp.inter, sub_rows));
                    }

                    // 4. Down projections (w2) grouped by expert, strictly ping-ponged across alternating SRAM banks.
                    const uint64_t dn_b0 = !lp.down_bank_vas.empty() ? lp.down_bank_vas[0] : 0ULL;
                    const uint64_t dn_b1 = lp.down_bank_vas.size() > 1u ? lp.down_bank_vas[1] : 0ULL;
                    const bool can_ping_dn = (dn_b0 != 0ULL && dn_b1 != 0ULL && dn_b0 != dn_b1);
                    std::vector<OvfTile> dn_tiles;
                    dn_tiles.reserve(sub_n);
                    c_idx = c_start;
                    while (c_idx < c_limit) {
                        const uint32_t e_id = h_ovf_chunks[c_idx].local_e;
                        uint32_t c_end = c_idx + 1u;
                        while (c_end < c_limit && h_ovf_chunks[c_end].local_e == e_id) ++c_end;
                        const std::vector<::ge::TpcLaunchParams>* dn_exp = nullptr;
                        uint64_t orig_va = 0ULL;
                        if (e_id < lp.n_local) {
                            dn_exp  = &lp.down_expands[e_id];
                            orig_va = lp.down_bank_vas[e_id];
                        } else {
                            const EplbLayerReplicaSlot& rs = (*rep_slots)[e_id - lp.n_local];
                            dn_exp  = &rs.w2_expands;
                            orig_va = rs.dn_w2_bank_va;
                        }
                        const uint64_t want_va = (can_ping_dn && orig_va != 0ULL)
                                                     ? ((dn_tiles.size() & 1u) ? dn_b1 : dn_b0)
                                                     : orig_va;
                        dn_tiles.push_back(OvfTile{dn_exp, &pi.tmpl_down, want_va, orig_va,
                                                   c_idx, c_end, false, false});
                        c_idx = c_end;
                    }
                    emit_ovf_tiles(dn_tiles);
                    if (pi.use_fp8) {
                        emit_ovf_rescales(/*is_up=*/false);
                    }
                };

                build_ovf_ops_range(0u, n_ovf);

                // Wait only for the tiny slot_row + ovf_tok + ovf_w PDMA (never wait for lp.chain!),
                // always overlapping the wait with CPU ECB compilation via ScopedTempChainPdmaWait.
                const bool fast_ovf_compile = compact_moe_temp_ecb_fast_compile_on();
                auto ovf_opts = default_chain_opts();
                if (fast_ovf_compile) {
                    ovf_opts.enable_qman_delta_compaction = false;
                }
                std::string batch_err;
                bool ovf_ok = false;
                {
                    ScopedTempChainPdmaWait pdma_wait(
                        (use_scr_ovf && ovf_h2d_tgt != 0ULL) ? &dev : nullptr,
                        (use_scr_ovf && ovf_h2d_tgt != 0ULL) ? &ovf_h2d_tgt : nullptr,
                        5000.0);
                    ovf_ok = can_async_main
                                 ? dev.launch_temp_chain_async(h_ovf_ops, ovf_opts, &batch_err, 5000.0)
                                 : dev.launch_temp_chain_sync(h_ovf_ops, ovf_opts, &batch_err, 5000.0);
                }
                if (!ovf_ok && !dev.poisoned() && !ovf_opts.enable_qman_delta_compaction) {
                    ovf_opts.enable_qman_delta_compaction = true;
                    ovf_opts.enable_qman_compaction      = true;
                    batch_err.clear();
                    ScopedTempChainPdmaWait pdma_wait(
                        (use_scr_ovf && ovf_h2d_tgt != 0ULL) ? &dev : nullptr,
                        (use_scr_ovf && ovf_h2d_tgt != 0ULL) ? &ovf_h2d_tgt : nullptr,
                        5000.0);
                    ovf_ok = can_async_main
                                 ? dev.launch_temp_chain_async(h_ovf_ops, ovf_opts, &batch_err, 5000.0)
                                 : dev.launch_temp_chain_sync(h_ovf_ops, ovf_opts, &batch_err, 5000.0);
                }
                if (ovf_ok) {
                    ovf_chunks_run += n_ovf;
                    ran_batched_ovf = true;
                    main_chain_inflight = false;
                } else if (dev.poisoned()) {
                    if (err != nullptr) *err = batch_err;
                    return false;
                } else {
                    if (use_scr_ovf && ovf_h2d_tgt != 0ULL) {
                        if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, ovf_h2d_tgt, 5000.0, err)) {
                            return false;
                        }
                        ovf_h2d_tgt = 0ULL;
                    }
                    if (can_async_main && n_ovf > 1u) {
                        // Single temp-chain exceeded ECB half-ring: split into bounded async sub-chains
                        // on force-ordered compute0 with ZERO host wait_chain()!
                        constexpr uint32_t kMaxChunksPerSubChain = 8u;
                        bool all_sub_ok = true;
                        for (uint32_t cs = 0u; cs < n_ovf; cs += kMaxChunksPerSubChain) {
                            const uint32_t ce = std::min(n_ovf, cs + kMaxChunksPerSubChain);
                            build_ovf_ops_range(cs, ce);
                            batch_err.clear();
                            if (!dev.launch_temp_chain_async(h_ovf_ops, ovf_opts, &batch_err, 5000.0)) {
                                all_sub_ok = false;
                                if (dev.poisoned()) {
                                    if (err != nullptr) *err = batch_err;
                                    return false;
                                }
                                break;
                            }
                            ovf_chunks_run += (ce - cs);
                        }
                        if (all_sub_ok) {
                            ran_batched_ovf     = true;
                            main_chain_inflight = false;
                        }
                    }
                }
            }

            if (!ran_batched_ovf) {
                if (!slot_row_uploaded) {
                    if (!copy_h2d(dev, lp.slot_row_va, slot_row_p, b_sr, err)) return false;
                    slot_row_uploaded = true;
                }
                if (main_chain_inflight) {
                    if (!dev.wait_chain(err, 5000.0)) return false;
                    main_chain_inflight = false;
                }
                for (const OvfChunk& ch : h_ovf_chunks) {
                    const uint32_t mr = ch.m_rows > 0u ? ch.m_rows : lp.m_exp;
                    const ::ge::MmeDescriptorTemplate& up_t = *pi.ovf_up_tmpl(mr);
                    const ::ge::MmeDescriptorTemplate& dn_t = *pi.ovf_dn_tmpl(mr);
                    if (!copy_h2d(dev, lp.ovf_tok_va, ch.tok.data(), mr * sizeof(int32_t), err)) return false;
                    if (!copy_h2d(dev, lp.ovf_w_va, ch.w.data(), mr * sizeof(float), err)) return false;

                    const std::vector<::ge::TpcLaunchParams>* w1_exps = nullptr;
                    const std::vector<::ge::TpcLaunchParams>* w3_exps = nullptr;
                    const std::vector<::ge::TpcLaunchParams>* w2_exps = nullptr;
                    uint64_t w1_bank = 0ULL;
                    uint64_t w3_bank = 0ULL;
                    uint64_t w2_bank = 0ULL;
                    uint64_t up_cs   = 0ULL;
                    uint64_t dn_cs   = 0ULL;
                    if (ch.local_e < lp.n_local) {
                        const uint32_t t_w1 = ch.local_e * 2u;
                        const uint32_t t_w3 = ch.local_e * 2u + 1u;
                        w1_exps = &lp.up_expands[t_w1];
                        w3_exps = &lp.up_expands[t_w3];
                        w2_exps = &lp.down_expands[ch.local_e];
                        w1_bank = lp.up_bank_vas[t_w1];
                        w3_bank = lp.up_bank_vas[t_w3];
                        w2_bank = lp.down_bank_vas[ch.local_e];
                        if (pi.use_fp8) {
                            up_cs = fp8_scales.up_scale_va(lid, ch.local_e);
                            dn_cs = fp8_scales.w2_scale_va(lid, ch.local_e);
                        }
                    } else {
                        const EplbLayerReplicaSlot& rs = (*rep_slots)[ch.local_e - lp.n_local];
                        w1_exps = &rs.w1_expands;
                        w3_exps = &rs.w3_expands;
                        w2_exps = &rs.w2_expands;
                        w1_bank = rs.up_w1_bank_va;
                        w3_bank = rs.up_w3_bank_va;
                        w2_bank = rs.dn_w2_bank_va;
                        up_cs   = rs.up_c_scale_va;
                        dn_cs   = rs.w2_c_scale_va;
                    }

                    const auto gather_p = make_gather_params(lp.ffn_in_q8_va, lp.rows, lp.ovf_tok_va, lp.ovf_x_va,
                                                             lp.dummy_sc_va, lp.hidden, mr);
                    if (!dev.launch_tpc_sync(gather_p, nullptr, err)) return false;
                    const uint64_t up_a = pi.use_fp8 ? lp.ovf_x_f8_va : lp.ovf_x_va;
                    if (pi.use_fp8) {
                        const auto qx_p = make_bf16_to_f8_quant_params(
                            fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                            lp.ovf_x_va, lp.ovf_x_f8_va, lp.ovf_row_scale_va, lp.dummy_sc_va, lp.hidden, mr);
                        if (!dev.launch_tpc_sync(qx_p, nullptr, err)) return false;
                    }
                    for (const auto& ep : *w1_exps) {
                        if (!dev.launch_tpc_sync(ep, nullptr, err)) return false;
                    }
                    if (!dev.launch_mme_sync(up_t, up_a, w1_bank, lp.ovf_gu_va, nullptr, err)) {
                        return false;
                    }
                    for (const auto& ep : *w3_exps) {
                        if (!dev.launch_tpc_sync(ep, nullptr, err)) return false;
                    }
                    if (!dev.launch_mme_sync(up_t, up_a, w3_bank,
                                             lp.ovf_gu_va + uint64_t(lp.inter) * 2ULL, nullptr, err)) {
                        return false;
                    }
                    if (pi.use_fp8) {
                        const auto rsu_p = make_f8_post_mme_rescale_params(
                            fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                            lp.ovf_gu_va, lp.ovf_gu_va, lp.ovf_row_scale_va, up_cs, 2u * lp.inter, mr, false);
                        if (!dev.launch_tpc_sync(rsu_p, nullptr, err)) return false;
                    }
                    const auto swiglu_p = make_swiglu_params(*swiglu_slot, lp.ovf_gu_va, lp.ovf_w_va, lp.ovf_act_va,
                                                             lp.inter, mr);
                    if (!dev.launch_tpc_sync(swiglu_p, nullptr, err)) return false;
                    const uint64_t dn_a = pi.use_fp8 ? lp.ovf_act_f8_va : lp.ovf_act_va;
                    if (pi.use_fp8) {
                        const auto qa_p = make_bf16_to_f8_quant_params(
                            fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                            lp.ovf_act_va, lp.ovf_act_f8_va, lp.ovf_row_scale_va, lp.dummy_sc_va, lp.inter, mr);
                        if (!dev.launch_tpc_sync(qa_p, nullptr, err)) return false;
                    }
                    for (const auto& ep : *w2_exps) {
                        if (!dev.launch_tpc_sync(ep, nullptr, err)) return false;
                    }
                    const uint64_t out_va = lp.moe_rout_va + uint64_t(ch.row_base) * h_row_bytes;
                    if (!dev.launch_mme_sync(dn_t, dn_a, w2_bank, out_va, nullptr, err)) {
                        return false;
                    }
                    if (pi.use_fp8) {
                        const auto rsd_p = make_f8_post_mme_rescale_params(
                            fp8_scales.row_va, fp8_scales.row_hash, fp8_scales.row_small_vlm,
                            out_va, out_va, lp.ovf_row_scale_va, dn_cs, lp.hidden, mr, false);
                        if (!dev.launch_tpc_sync(rsd_p, nullptr, err)) return false;
                    }
                    ++ovf_chunks_run;
                }
            }
        }
        if (prof_on && rank == 0u) {
            auto pt5 = std::chrono::steady_clock::now();
            p_ovf += pms(pt4, pt5);
            p_ovf_n += h_ovf_chunks.size();
        }
        finish_layer_epilogue();
        return true;
    }
};

} // namespace banz::core::experts


