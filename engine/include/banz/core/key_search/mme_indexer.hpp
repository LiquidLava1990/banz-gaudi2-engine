// SPDX-License-Identifier: Apache-2.0
#pragma once
// Opt-in Exact BF16 Matrix-Engine DSA Indexer for large-row prefill chunks
// (`engine/include/banz/core/key_search/mme_indexer.hpp`).
// Controlled by BANZ_DSV41_MME_INDEXER=1 (default off).
// BANZ_CORE_IDX_SMALL_MATRIX=1 additionally admits plain scores below 64 rows.
//
// Replaces the TPC dot-product indexer kernel (`idx_score_bf16`) on prefill chunks
// (`rows >= 256`, both `use_cand == 0` and `use_cand == 1`) with a 0-ULP exact BF16 MME pipeline:
//   1. `idx_k_gather_bf16.o` (Mode 0): 24-TPC gather of compressed BF16 keys
//      `[128, K_tile]` from paged `keys_pool` via `block_tables` (and optional `cand`) into dual
//      ping-pong SRAM banks `k_tile[0..1]` (<= 512 KiB total).
//   2. Native Gaudi 2 BF16 MME GEMM:
//        `idx_q [R_tile * H, 128] (HBM) x k_tile [K_tile, 128]^T (SRAM) -> dots [K_tile, R_tile * H] (SRAM)`
//      Zero Q-copy, zero Q-quant, zero FP8 quantization error! Because `idx_q` and `keys` are
//      FP4 fake-quantized BF16, the MME's FP32 dot product + RHNE BF16 output matches
//      `idx_score_bf16.c` at 0 ULP.
//   3. `idx_mme_reduce_bf16.o` (<16 KiB, 0 B .rodata, 0 SFU LUTs):
//      24-TPC epilogue computing `relu -> * bf16(w * w_scale) -> bf16 -> ordered FP32 head sum ->
//      bf16 score` + `-inf` mask past each row's exact causal / candidate reach `nv`.
//   4. Causal upper-triangle skip (`BANZ_DSV41_MME_INDEXER_CAUSAL_SKIP=1`, default on):
//      for any `(R_tile, S_tile)` strictly past `max_reach(R_tile)`, skips the MME GEMM and emits
//      only the fast `-inf` fill pass.
//
// Total SRAM footprint inside `d.slots()[0]`: 4.5 MiB (M=1024) or 8.5 MiB (M=2048), strictly
// within the 46 MiB SRAM cap with zero HBM spill.

#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/core/chain/card_copy.hpp"
#include "banz/core/chain/kernel_text.hpp"
#include "banz/mme_job_range.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/step_executor.hpp"
#include "banz/core/chain/step_chain_opts.hpp"
#include "idx_cand_dense.hpp"
#include "idx_cand_check.hpp"
#include "idx_exec.hpp"
#include "idx_paths.hpp"
#include "idx_small_matrix.hpp"
#include "idx_prebuild.hpp"
#include "idx_runs.hpp"
#include "idx_windows_launch.hpp"
#include "key_tile.hpp"

#include "banz/core/scalar.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/attention/kv_page_fp4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::core::key_search {

inline constexpr uint32_t kMmeIndexerDim             = 128u;
inline constexpr uint32_t kMmeIndexerDefaultMinRows  = 256u;
inline constexpr uint32_t kMmeIndexerDefaultRTile    = 128u;
inline constexpr uint32_t kMmeIndexerDefaultSTile    = 1024u;
inline constexpr uint32_t kMmeIndexerMaxSTile        = 1024u;
inline constexpr uint32_t kMmeIndexerMaxM            = 2048u;
inline constexpr uint64_t kMmeIndexerMaxSramBytes    = 46ULL << 20u;

inline constexpr uint32_t kIdxKgModeGatherBf16       = 0u;
inline constexpr uint32_t kIdxKgModeCheckCand        = 1u;
inline constexpr uint32_t kIdxKgFlagUseCand          = 1u << 0;

inline constexpr uint32_t kIdxBf16FlagHeadOuter      = 1u << 0;
inline constexpr uint32_t kIdxBf16FlagDotsFp32       = 1u << 1;
inline constexpr uint32_t kIdxBf16FlagWFp32          = 1u << 2;
inline constexpr uint32_t kIdxBf16FlagPosIsNvalid    = 1u << 3;
inline constexpr uint32_t kIdxBf16FlagFillNegInf     = 1u << 4;
inline constexpr uint32_t kIdxBf16FlagAccumBf16      = 1u << 5;

// Prefer model-agnostic BANZ_CORE_KEY_SEARCH_* when set and non-empty; otherwise fall back to legacy name.
inline const char* key_search_env(const char* core_name, const char* legacy_name) noexcept {
    if (const char* v = std::getenv(core_name); v != nullptr && v[0] != '\0') return v;
    return std::getenv(legacy_name);
}

inline bool mme_indexer_on() noexcept {
    static const bool on = ::banz::core::sw::text_is_one(
        key_search_env("BANZ_CORE_KEY_SEARCH_MME_INDEXER", "BANZ_DSV41_MME_INDEXER"));
    return on;
}

inline uint32_t mme_indexer_min_rows() noexcept {
    static const uint32_t v = []() noexcept -> uint32_t {
        const auto n = ::banz::core::sw::text_number(
            key_search_env("BANZ_CORE_KEY_SEARCH_MIN_ROWS", "BANZ_DSV41_MME_INDEXER_MIN_ROWS"),
            ::banz::core::sw::Num::Loose);
        return n && *n >= 64ul && *n <= 4096ul ? static_cast<uint32_t>(*n) : kMmeIndexerDefaultMinRows;
    }();
    return v;
}

inline uint32_t mme_indexer_r_tile_override() noexcept {
    static const uint32_t v = []() noexcept -> uint32_t {
        const auto n = ::banz::core::sw::text_number(
            key_search_env("BANZ_CORE_KEY_SEARCH_R_TILE", "BANZ_DSV41_MME_INDEXER_R_TILE"),
            ::banz::core::sw::Num::Loose);
        if (n && (*n == 64ul || *n == 128ul || *n == 256ul)) return static_cast<uint32_t>(*n);
        return 0u;
    }();
    return v;
}

inline uint32_t mme_indexer_s_tile_cap() noexcept {
    static const uint32_t st = []() noexcept -> uint32_t {
        if (const char* v = key_search_env("BANZ_CORE_KEY_SEARCH_S_TILE", "BANZ_DSV41_MME_INDEXER_S_TILE");
            v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed == 128ul || parsed == 256ul || parsed == 512ul || parsed == 1024ul) {
                return static_cast<uint32_t>(parsed);
            }
        }
        return kMmeIndexerDefaultSTile;
    }();
    return st;
}

inline bool mme_indexer_causal_skip_on() noexcept {
    static const bool on = ::banz::core::sw::text_not_zero(
        key_search_env("BANZ_CORE_KEY_SEARCH_CAUSAL_SKIP", "BANZ_DSV41_MME_INDEXER_CAUSAL_SKIP"));
    return on;
}

inline bool mme_indexer_b2b_on() noexcept {
    static const bool on = ::banz::core::sw::text_not_zero(
        key_search_env("BANZ_CORE_KEY_SEARCH_B2B", "BANZ_DSV41_MME_INDEXER_B2B"));
    return on;
}

inline bool mme_indexer_cand_on() noexcept {
    static const bool on = ::banz::core::sw::text_not_zero(
        key_search_env("BANZ_CORE_KEY_SEARCH_CAND", "BANZ_DSV41_MME_INDEXER_CAND"));
    return on;
}

inline constexpr uint32_t kMmeIndexerCandProbeTpcs    = 24u;
inline constexpr uint32_t kMmeIndexerCandProbeRowInts = 64u;
inline constexpr uint64_t kMmeIndexerCandProbeBytes =
    uint64_t(kMmeIndexerCandProbeTpcs) * uint64_t(kMmeIndexerCandProbeRowInts) * sizeof(int32_t);

// ============================================================================
// 1. Pure-CPU 256B-Aligned SRAM Planner for BF16 MME Indexer
// ============================================================================

struct MmeIndexerSramRegion {
    const char* name  = "";
    uint64_t    addr  = 0ULL;
    uint64_t    bytes = 0ULL;
};

struct MmeIndexerSramPlan {
    bool     ready       = false;
    bool     dots_fp32   = false;
    uint32_t max_m       = 0u;
    uint32_t max_s       = 0u;
    uint64_t base        = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint64_t k_tile_va[2] = {0ULL, 0ULL}; // [128, max_s] BF16 per ping-pong bank
    uint64_t dots_va[2]   = {0ULL, 0ULL}; // [max_s, max_m] BF16 (or FP32) per ping-pong bank
    uint64_t dummy_va     = 0ULL;         // 256 B scratch placeholder

    static MmeIndexerSramPlan build(uint64_t sram_base,
                                    uint64_t sram_bytes,
                                    uint32_t want_max_m = kMmeIndexerMaxM,
                                    uint32_t want_max_s = kMmeIndexerMaxSTile,
                                    bool     want_dots_fp32 = false,
                                    uint64_t sram_cap = kMmeIndexerMaxSramBytes) noexcept {
        MmeIndexerSramPlan out{};
        if (sram_base == 0ULL || sram_bytes == 0ULL || want_max_m == 0u || want_max_s == 0u) return out;
        const uint64_t base_a  = ::banz::core::scalar::align_up_256(sram_base);
        const uint64_t win_end = sram_base + sram_bytes;
        if (base_a >= win_end) return out;
        const uint64_t cap_end = (sram_cap > 0ULL && base_a + sram_cap < win_end) ? (base_a + sram_cap) : win_end;

        const uint64_t dot_elem = want_dots_fp32 ? 4ULL : 2ULL;
        const uint32_t try_m[3] = {want_max_m, std::min(want_max_m, 1024u), std::min(want_max_m, 512u)};
        for (uint32_t m : try_m) {
            if (m == 0u) continue;
            const uint64_t k_b = ::banz::core::scalar::align_up_256(uint64_t(kMmeIndexerDim) * want_max_s * 2ULL);
            const uint64_t d_b = ::banz::core::scalar::align_up_256(uint64_t(m) * want_max_s * dot_elem);
            uint64_t cur = base_a;
            MmeIndexerSramPlan cand{};
            cand.dots_fp32    = want_dots_fp32;
            cand.max_m        = m;
            cand.max_s        = want_max_s;
            cand.base         = base_a;
            cand.k_tile_va[0] = cur; cur += k_b;
            cand.k_tile_va[1] = cur; cur += k_b;
            cand.dots_va[0]   = cur; cur += d_b;
            cand.dots_va[1]   = cur; cur += d_b;
            cand.dummy_va     = cur; cur += 256ULL;
            if (cur <= cap_end) {
                cand.total_bytes = cur - base_a;
                cand.ready       = true;
                return cand;
            }
        }
        return out;
    }

    // Key tiles of `wide` keys (key_tile.hpp) when all `max_m` matrix rows still fit, else today's plan.
    static MmeIndexerSramPlan build_wide(uint64_t base, uint64_t bytes, uint32_t max_m, uint32_t today_s,
                                         uint32_t wide) noexcept {
        if (wide > today_s) {
            const MmeIndexerSramPlan p = build(base, bytes, max_m, wide, false);
            if (p.validate() && p.max_m == max_m) return p;
        }
        return build(base, bytes, max_m, today_s, false);
    }

    std::vector<MmeIndexerSramRegion> regions() const {
        std::vector<MmeIndexerSramRegion> regs;
        if (!ready) return regs;
        const uint64_t k_b = ::banz::core::scalar::align_up_256(uint64_t(kMmeIndexerDim) * max_s * 2ULL);
        const uint64_t d_b = ::banz::core::scalar::align_up_256(uint64_t(max_m) * max_s * (dots_fp32 ? 4ULL : 2ULL));
        regs.push_back({"k_tile_0", k_tile_va[0], k_b});
        regs.push_back({"k_tile_1", k_tile_va[1], k_b});
        regs.push_back({"dots_0",   dots_va[0],   d_b});
        regs.push_back({"dots_1",   dots_va[1],   d_b});
        regs.push_back({"dummy",    dummy_va,     256ULL});
        return regs;
    }

    bool validate(uint64_t sram_cap = kMmeIndexerMaxSramBytes) const noexcept {
        if (!ready || total_bytes > sram_cap) return false;
        const auto regs = regions();
        for (size_t i = 0u; i < regs.size(); ++i) {
            if ((regs[i].addr & 255ULL) != 0ULL || regs[i].bytes == 0ULL) return false;
            if (regs[i].addr < base || regs[i].addr + regs[i].bytes > base + total_bytes) return false;
            for (size_t j = i + 1u; j < regs.size(); ++j) {
                const uint64_t a0 = regs[i].addr, a1 = a0 + regs[i].bytes;
                const uint64_t b0 = regs[j].addr, b1 = b0 + regs[j].bytes;
                if (a0 < b1 && b0 < a1) return false;
            }
        }
        return true;
    }
};

// ============================================================================
// 2. Native Gaudi 2 BF16 MME Template Compiler & Validator
// ============================================================================

inline bool compile_bf16_idx_mme_template(uint32_t m_tile,
                                          uint32_t s_tile,
                                          ::ge::MmeDescriptorTemplate& out,
                                          std::string* err = nullptr,
                                          bool dots_fp32 = false) {
    if (m_tile == 0u || s_tile == 0u || (s_tile % 128u) != 0u) {
        if (err != nullptr) *err = "mme_indexer: invalid m_tile or s_tile";
        return false;
    }
    ::ge::MmeShapeKey key{};
    key.m         = m_tile;
    key.k         = kMmeIndexerDim;
    key.n         = s_tile;
    key.dtype     = ::ge::MmeDType::BF16;
    key.trans_a   = 0u;
    key.trans_b   = 1u;
    key.out_dtype = dots_fp32 ? ::ge::MmeDType::FP32 : ::ge::MmeDType::BF16;
    key.batch     = 1u;

    ::ge::NativeMmeOptions opts{};
    opts.mem_a           = ::ge::MmeMemorySpace::HBM;  // Direct idx_q from HBM (zero Q copy!)
    opts.mem_b           = ::ge::MmeMemorySpace::SRAM; // Gathered k_tile in SRAM
    opts.mem_c           = ::ge::MmeMemorySpace::SRAM; // Output dots in SRAM
    opts.enable_sb_reuse = true;

    ::ge::NativeMmeCompileResult cr = ::ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!cr.ok || cr.tmpl.descs.empty()) {
        if (err != nullptr) *err = "mme_indexer: compile_gaudi2_mme_descriptor failed: " + cr.error;
        return false;
    }
    std::string verr;
    if (!::ge::validate_gaudi2_mme_desc(cr.tmpl, &verr)) {
        if (err != nullptr) *err = "mme_indexer: validate_gaudi2_mme_desc failed: " + verr;
        return false;
    }
    out = std::move(cr.tmpl);
    return true;
}

struct MmeIndexerTemplates {
    bool                        ready     = false;
    bool                        dots_fp32 = false;
    uint32_t                    m_tile    = 0u;
    ::ge::MmeDescriptorTemplate tmpl_4096{};  // wide key tiles only (key_tile.hpp), else empty
    ::ge::MmeDescriptorTemplate tmpl_2048{};
    ::ge::MmeDescriptorTemplate tmpl_1024{};
    ::ge::MmeDescriptorTemplate tmpl_512{};
    ::ge::MmeDescriptorTemplate tmpl_256{};
    ::ge::MmeDescriptorTemplate tmpl_128{};

    bool compile_all(uint32_t mt, bool use_fp32_dots = false, std::string* err = nullptr,
                     uint32_t max_s = kMmeIndexerMaxSTile) {
        ready     = false;
        dots_fp32 = use_fp32_dots;
        m_tile    = mt;
        if (!compile_bf16_idx_mme_template(mt, 1024u, tmpl_1024, err, use_fp32_dots) ||
            !compile_bf16_idx_mme_template(mt,  512u, tmpl_512,  err, use_fp32_dots) ||
            !compile_bf16_idx_mme_template(mt,  256u, tmpl_256,  err, use_fp32_dots) ||
            !compile_bf16_idx_mme_template(mt,  128u, tmpl_128,  err, use_fp32_dots)) {
            return false;
        }
        if ((max_s >= 2048u && !compile_bf16_idx_mme_template(mt, 2048u, tmpl_2048, err, use_fp32_dots)) ||
            (max_s >= 4096u && !compile_bf16_idx_mme_template(mt, 4096u, tmpl_4096, err, use_fp32_dots))) {
            return false;
        }
        ready = true;
        return true;
    }

    const ::ge::MmeDescriptorTemplate* for_s_tile(uint32_t st) const noexcept {
        if (!ready) return nullptr;
        switch (st) {
            case 128u:  return &tmpl_128;
            case 256u:  return &tmpl_256;
            case 512u:  return &tmpl_512;
            case 1024u: return &tmpl_1024;
            case 2048u: return tmpl_2048.descs.empty() ? nullptr : &tmpl_2048;
            case 4096u: return tmpl_4096.descs.empty() ? nullptr : &tmpl_4096;
            default:    return nullptr;
        }
    }
};

// ============================================================================
// 3. Pure-CPU Chain Builder (Ping-Pong Gather -> BF16 MME -> Exact Reduce)
// ============================================================================

struct MmeIndexerChainArgs {
    uint64_t kg_kernel_va    = 0ULL;
    uint64_t kg_kernel_hash  = 0ULL;
    bool     kg_small_vlm    = true;
    uint64_t red_kernel_va   = 0ULL;
    uint64_t red_kernel_hash = 0ULL;
    bool     red_small_vlm   = true;

    const MmeIndexerSramPlan*  sram  = nullptr;
    const MmeIndexerTemplates* tmpls = nullptr;

    uint64_t             q_va           = 0ULL; // idx_q BF16 [128, H, rows]
    ::ge::BlockTpcTensor w_t{};                 // idx_w BF16 [H, rows]
    ::ge::BlockTpcTensor positions_t{};         // positions I32 [rows]
    ::ge::BlockTpcTensor bt_t{};                // block_tables I32 [MB, R_bt]
    ::ge::BlockTpcTensor keys_t{};              // keys_pool BF16 [128, B, 1, N]
    ::ge::BlockTpcTensor cand_t{};              // cand I32 [MC, R_bt]
    uint64_t             scores_out_va  = 0ULL; // scores_out BF16 [s_act, rows]

    uint32_t rows           = 0u;
    uint32_t heads          = 8u;
    uint32_t r_tile         = kMmeIndexerDefaultRTile;
    uint32_t s_act          = 0u;
    uint32_t s_tile_cap     = kMmeIndexerDefaultSTile;
    uint32_t s_valid_max    = 0u; // Max compressed row index (< s_valid_max valid in k_gather)
    uint32_t ratio          = 2u;
    uint32_t use_cand       = 0u;
    uint32_t bt_row         = 0u;
    uint32_t w_scale_bits   = 0u;
    bool     w_is_f32       = false;
    bool     accum_bf16     = false;
    bool     causal_skip    = true;
    bool     use_b2b        = true;
    uint32_t num_tpcs       = 24u;

    // Optional per-R-tile max valid slot count (length == rows / r_tile). When provided and
    // causal_skip is true, any (r_tile_idx, s_start) with r_tile_max_reach[rt] <= s_start
    // skips MME GEMM completely and emits only a fast `-inf` fill pass.
    const uint32_t* r_tile_max_reach = nullptr;
    bool gather_per_tile = false;  // small mixed batches have a different block table per row tile
};

struct MmeIndexerChainStats {
    uint32_t total_ops             = 0u;
    uint32_t gather_ops            = 0u;
    uint32_t mme_ops               = 0u;
    uint32_t reduce_ops            = 0u;
    uint32_t neginf_fill_ops       = 0u;
    uint32_t skipped_causal_mmes   = 0u;
};

inline uint32_t mme_indexer_pick_s_step(uint32_t rem_s, uint32_t cap) noexcept {
    const uint32_t lim = std::min(rem_s, cap);
    if (lim >= 4096u) return 4096u;
    if (lim >= 2048u) return 2048u;
    if (lim >= 1024u) return 1024u;
    if (lim >= 512u)  return 512u;
    if (lim >= 256u)  return 256u;
    return 128u;
}

// 1. Gather of `s_step` keys from `s_start` on into bank `kb`, behind the matrix job that last read the bank.
inline ::ge::ChainOpSpec mme_indexer_gather_op(const MmeIndexerChainArgs& a, uint32_t s_start, uint32_t s_step, uint8_t kb,
                                               bool bank_was_read) {
    const uint32_t eff_tpcs = std::clamp(a.num_tpcs, 1u, 24u);
    const auto     dummy_t  = ::ge::make_tpc_tensor_2d(a.sram->dummy_va, ::ge::kTpcDtBf16, 1u, 1u);
    ::ge::ChainOpSpec gop{};
    gop.engine_group    = ::ge::kScalGroupTpc;
    gop.wait_before     = ::ge::ChainBarrierMode::kNone;
    gop.flags           = ::ge::kChainOpExplicitSobSlots;
    gop.signal_sob_slot = kb; // TPC SOB 0 or 1
    gop.wait_sob_mask   = bank_was_read ? 1u << (::ge::ChainSyncConfig::kNumTpcSobs + 2u + kb) : 0u;

    ::ge::TpcLaunchParams& p = gop.tpc;
    ::banz::core::chain::put_kernel(p, a.kg_kernel_va, a.kg_kernel_hash, a.kg_small_vlm);
    p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
    p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
    p.grid_size[0]            = s_step;
    p.box_size[0]             = std::max(1u, (s_step + eff_tpcs - 1u) / eff_tpcs);
    p.tensors = {
        a.keys_t,
        a.bt_t,
        a.use_cand ? a.cand_t : dummy_t,
        ::ge::make_tpc_tensor_2d(a.sram->k_tile_va[kb], ::ge::kTpcDtBf16, kMmeIndexerDim, s_step),
    };
    p.srfs = {kIdxKgModeGatherBf16, s_start, s_step, a.s_valid_max, a.bt_row, a.use_cand ? kIdxKgFlagUseCand : 0u};
    return gop;
}

inline bool build_mme_indexer_chain_ops(const MmeIndexerChainArgs& a,
                                        std::vector<::ge::ChainOpSpec>& ops_out,
                                        MmeIndexerChainStats* stats_out = nullptr,
                                        std::string* err = nullptr) {
    ops_out.clear();
    MmeIndexerChainStats st{};
    if (a.sram == nullptr || !a.sram->ready || a.tmpls == nullptr || !a.tmpls->ready) {
        if (err != nullptr) *err = "mme_indexer: SRAM plan or MME templates not ready";
        return false;
    }
    if (a.kg_kernel_va == 0ULL || a.red_kernel_va == 0ULL || a.q_va == 0ULL || a.scores_out_va == 0ULL) {
        if (err != nullptr) *err = "mme_indexer: missing kernel or tensor VA";
        return false;
    }
    if (a.rows == 0u || a.r_tile == 0u || (a.rows % a.r_tile) != 0u) {
        if (err != nullptr) *err = "mme_indexer: rows must be a positive multiple of r_tile";
        return false;
    }
    if (a.heads == 0u || a.heads > 32u || a.r_tile * a.heads != a.tmpls->m_tile || a.tmpls->m_tile > a.sram->max_m) {
        if (err != nullptr) *err = "mme_indexer: m_tile mismatch with templates or SRAM";
        return false;
    }
    if (a.s_act < 128u || (a.s_act % 128u) != 0u) {
        if (err != nullptr) *err = "mme_indexer: s_act must be a positive multiple of 128";
        return false;
    }

    const uint32_t n_rtiles    = a.rows / a.r_tile;
    if (a.gather_per_tile && (!a.causal_skip || !a.r_tile_max_reach || a.use_cand)) return false;
    const uint32_t s_cap       = std::min(a.s_tile_cap, a.sram->max_s);
    const uint32_t eff_tpcs    = std::clamp(a.num_tpcs, 1u, 24u);
    const uint32_t dot_elem_b  = a.tmpls->dots_fp32 ? 4u : 2u;
    const auto     scores_t    = ::ge::make_tpc_tensor_2d(a.scores_out_va, ::ge::kTpcDtBf16, a.s_act, a.rows);
    const auto     dummy_t     = ::ge::make_tpc_tensor_2d(a.sram->dummy_va, ::ge::kTpcDtBf16, 1u, 1u);

    // Explicit SOB slot assignment:
    //   TPC SOB 0..1 = k_tile[0..1] ready
    //   TPC SOB 2..3 = reduce done on dots[0..1] (safe for MME to overwrite dots[bank])
    //   MME SOB 0..1 = MME done writing dots[0..1] (safe for reduce to read dots[bank])
    //   MME SOB 2..3 = MME done reading k_tile[0..1] (safe for next gather to overwrite k_tile[bank])
    auto tpc_bit = [](uint8_t s) noexcept -> uint32_t { return 1u << s; };
    auto mme_bit = [](uint8_t s) noexcept -> uint32_t { return 1u << (::ge::ChainSyncConfig::kNumTpcSobs + s); };

    bool k_bank_used_by_mme[2] = {false, false};
    bool dots_bank_used_by_red[2] = {false, false};

    uint32_t s_tile_idx = 0u;
    uint32_t dots_seq   = 0u;
    bool     ahead      = false;  // wide key tiles: the next tile's keys are already queued

    auto push_gather = [&](const MmeIndexerChainArgs& src, uint32_t s0, uint32_t step, uint8_t bank) {
        ops_out.push_back(mme_indexer_gather_op(src, s0, step, bank, k_bank_used_by_mme[bank]));
        ++st.gather_ops;
        k_bank_used_by_mme[bank] = false;
    };
    // Row tiles whose reach passes `s0`: any at all (the last one is the longest only in a causal piece, so all are read).
    auto any_active = [&](uint32_t s0) {
        if (!a.causal_skip || a.r_tile_max_reach == nullptr) return true;
        return std::any_of(a.r_tile_max_reach, a.r_tile_max_reach + n_rtiles, [s0](uint32_t r) { return r > s0; });
    };

    for (uint32_t s_start = 0u; s_start < a.s_act;) {
        const uint32_t s_step = mme_indexer_pick_s_step(a.s_act - s_start, s_cap);
        const ::ge::MmeDescriptorTemplate* mme_t = a.tmpls->for_s_tile(s_step);
        if (mme_t == nullptr) {
            if (err != nullptr) *err = "mme_indexer: missing MME template for s_tile=" + std::to_string(s_step);
            return false;
        }

        // Check if any R-tile in this S-tile actually needs MME dot products.
        const bool any_active_rt = any_active(s_start);

        uint8_t kb                  = static_cast<uint8_t>(s_tile_idx & 1u);
        const bool    fetched_ahead = ahead;
        ahead                       = false;
        if (!a.gather_per_tile && any_active_rt && !fetched_ahead) {
            push_gather(a, s_start, s_step, kb);
        }

        // Determine last active R-tile in this S-tile so it signals MME SOB (2 + kb) freeing k_tile[kb].
        int32_t last_active_rt = -1;
        for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
            if (!a.causal_skip || a.r_tile_max_reach == nullptr || a.r_tile_max_reach[rt] > s_start) {
                last_active_rt = static_cast<int32_t>(rt);
            }
        }

        for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
            const uint32_t r_start = rt * a.r_tile;
            const bool skip_mme =
                (a.causal_skip && a.r_tile_max_reach != nullptr && a.r_tile_max_reach[rt] <= s_start);

            if (skip_mme) {
                ++st.skipped_causal_mmes;
                if (!a.accum_bf16) {
                    // Fast `-inf` fill pass without reading dots or idx_w!
                    ::ge::ChainOpSpec fop{};
                    fop.engine_group    = ::ge::kScalGroupTpc;
                    fop.wait_before     = ::ge::ChainBarrierMode::kNone;
                    fop.flags           = ::ge::kChainOpExplicitSobSlots;
                    fop.signal_sob_slot = 4u; // Neutral TPC SOB slot
                    fop.wait_sob_mask   = 0u;

                    ::ge::TpcLaunchParams& p = fop.tpc;
                    ::banz::core::chain::put_kernel(p, a.red_kernel_va, a.red_kernel_hash, a.red_small_vlm);
                    p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
                    p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
                    const uint32_t items      = a.r_tile * (s_step / 128u);
                    p.grid_size[0]            = items;
                    p.box_size[0]             = std::max(1u, (items + eff_tpcs - 1u) / eff_tpcs);
                    p.tensors                 = {dummy_t, dummy_t, a.positions_t, dummy_t, scores_t};
                    p.srfs = {
                        a.heads, r_start, a.r_tile, a.rows, s_start, s_step,
                        a.ratio, a.use_cand, a.w_scale_bits, kIdxBf16FlagFillNegInf,
                    };
                    ops_out.push_back(std::move(fop));
                    ++st.neginf_fill_ops;
                }
                continue;
            }

            const uint8_t db = static_cast<uint8_t>(dots_seq & 1u);
            if (a.gather_per_tile) {
                // The first row represents just this tile's chat. Limit gathers to
                // its own reach, even if a different chat has a longer history.
                MmeIndexerChainArgs src = a;
                src.bt_row = r_start;
                src.s_valid_max = a.r_tile_max_reach[rt];
                kb = db;
                push_gather(src, s_start, s_step, kb);
            }
            const uint64_t q_tile_va =
                a.q_va + uint64_t(r_start) * uint64_t(a.heads) * uint64_t(kMmeIndexerDim) * sizeof(uint16_t);
            const uint64_t a_bytes = uint64_t(a.tmpls->m_tile) * kMmeIndexerDim * 2ULL;
            const uint64_t b_bytes = uint64_t(s_step) * kMmeIndexerDim * 2ULL;
            const uint64_t c_bytes = uint64_t(a.tmpls->m_tile) * s_step * dot_elem_b;

            // 2. BF16 MME GEMM: A = idx_q_tile (HBM), B = k_tile[kb] (SRAM), C = dots[db] (SRAM).
            ::ge::ChainOpSpec mop{};
            mop.engine_group    = ::ge::kScalGroupMme;
            mop.wait_before     = ::ge::ChainBarrierMode::kNone;
            mop.flags           = ::ge::kChainOpExplicitSobSlots;
            // Signal MME SOB db (dots ready); if last R-tile using k_tile[kb], use MME SOB 2+kb too?
            // Note: each MME op signals ONE SOB slot; MME executes in-order, so waiting on MME SOB db
            // of the last R-tile proves k_tile[kb] is done! To keep slot tracking explicit & simple,
            // we signal db on interior tiles and signal (2 + kb) on the last tile (reduce waits on
            // the exact MME SOB slot signalled by its MME op!).
            const bool free_keys = a.gather_per_tile || static_cast<int32_t>(rt) == last_active_rt;
            const uint8_t mme_sig = free_keys ? static_cast<uint8_t>(2u + kb) : db;
            mop.signal_sob_slot = mme_sig;
            uint32_t mme_wait   = tpc_bit(kb); // Wait for k_tile[kb] gather
            if (dots_bank_used_by_red[db]) {
                mme_wait |= tpc_bit(static_cast<uint8_t>(2u + db)); // Wait for prior reduce on dots[db]
            }
            mop.wait_sob_mask = mme_wait;
            mop.mme_tmpl      = mme_t;
            mop.mme_addr_a    = q_tile_va;
            mop.mme_addr_b    = a.sram->k_tile_va[kb];
            mop.mme_addr_c    = a.sram->dots_va[db];
            if (a.use_b2b) {
                mop.mme_b2b_reads[0]        = {q_tile_va, q_tile_va + a_bytes};
                mop.mme_b2b_reads[1]        = {a.sram->k_tile_va[kb], a.sram->k_tile_va[kb] + b_bytes};
                mop.mme_b2b_read_count      = 2u;
                mop.mme_b2b_writes[0]       = {a.sram->dots_va[db], a.sram->dots_va[db] + c_bytes};
                mop.mme_b2b_write_count     = 1u;
                mop.mme_b2b_footprint_valid = true;
            }
            ops_out.push_back(std::move(mop));
            ++st.mme_ops;
            if (free_keys) {
                k_bank_used_by_mme[kb] = true;
            }

            // Wide key tiles: the next tile's keys go in front of this tile's last reduce, so they and the first
            // matrix job of that tile run beside it. The bank they fill was last read by the tile before this one.
            if (const uint32_t next = s_start + s_step; !a.gather_per_tile && s_cap > kMmeIndexerMaxSTile && next < a.s_act &&
                                                        static_cast<int32_t>(rt) == last_active_rt && any_active(next)) {
                push_gather(a, next, mme_indexer_pick_s_step(a.s_act - next, s_cap), static_cast<uint8_t>(kb ^ 1u));
                ahead = true;
            }

            // 3. Exact 0-ULP BF16 Epilogue Reduce (`idx_mme_reduce_bf16`).
            ::ge::ChainOpSpec rop{};
            rop.engine_group    = ::ge::kScalGroupTpc;
            rop.wait_before     = ::ge::ChainBarrierMode::kNone;
            rop.flags           = ::ge::kChainOpExplicitSobSlots;
            rop.signal_sob_slot = static_cast<uint8_t>(2u + db); // TPC SOB 2 or 3 (dots[db] free)
            rop.wait_sob_mask   = mme_bit(mme_sig);

            ::ge::TpcLaunchParams& rp = rop.tpc;
            ::banz::core::chain::put_kernel(rp, a.red_kernel_va, a.red_kernel_hash, a.red_small_vlm);
            rp.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
            rp.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
            const uint32_t items       = a.r_tile * (s_step / 128u);
            rp.grid_size[0]            = items;
            rp.box_size[0]             = std::max(1u, (items + eff_tpcs - 1u) / eff_tpcs);
            const auto dots_t = ::ge::make_tpc_tensor_2d(
                a.sram->dots_va[db],
                a.tmpls->dots_fp32 ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16,
                s_step, a.tmpls->m_tile);
            rp.tensors = {
                dots_t,
                a.w_t,
                a.positions_t,
                a.use_cand ? a.cand_t : dummy_t,
                scores_t,
            };
            uint32_t rflags = 0u;
            if (a.tmpls->dots_fp32) rflags |= kIdxBf16FlagDotsFp32;
            if (a.w_is_f32)         rflags |= kIdxBf16FlagWFp32;
            if (a.accum_bf16)       rflags |= kIdxBf16FlagAccumBf16;
            rp.srfs = {
                a.heads, r_start, a.r_tile, a.rows, s_start, s_step,
                a.ratio, a.use_cand, a.w_scale_bits, rflags,
            };
            ops_out.push_back(std::move(rop));
            ++st.reduce_ops;
            dots_bank_used_by_red[db] = true;
            ++dots_seq;
        }

        s_start += s_step;
        ++s_tile_idx;
    }

    st.total_ops = static_cast<uint32_t>(ops_out.size());
    if (stats_out != nullptr) *stats_out = st;
    return true;
}

// ============================================================================
// 4. Runtime Cache & CP4 / TP4 Drop-In Runner (`MmeIndexerCache`)
// ============================================================================

struct MmeIndexerLayerPlan {
    int32_t  layer_idx    = -1;
    uint32_t rows         = 0u;
    uint32_t heads_local  = 0u;
    uint32_t full_slots   = 0u;
    uint32_t ratio        = 2u;
    uint32_t use_cand     = 0u;
    uint32_t w_scale_bits = 0u;
    uint64_t q_va         = 0ULL;
    uint64_t scores_va    = 0ULL;

    ::ge::BlockTpcTensor w_t{};
    ::ge::BlockTpcTensor positions_t{};
    ::ge::BlockTpcTensor bt_t{};
    ::ge::BlockTpcTensor keys_t{};
    ::ge::BlockTpcTensor cand_t{};
};

struct MmeIndexerPlanIndex {
    bool                attempted   = false;
    bool                usable      = false;
    uint32_t            rows        = 0u;
    uint32_t            heads_local = 0u;
    uint32_t            r_tile      = kMmeIndexerDefaultRTile;
    uint32_t            s_tile_cap  = kMmeIndexerDefaultSTile;
    uint64_t            epoch       = 0ULL;
    MmeIndexerTemplates tmpls{};
    std::unordered_map<int32_t, MmeIndexerLayerPlan> layers;
    std::array<uint8_t, 128>                         layer_mask{};
    bool                                            small = false;

    bool covers_layer(int32_t lid) const noexcept {
        return usable && lid >= 0 && static_cast<size_t>(lid) < layer_mask.size() &&
               layer_mask[static_cast<size_t>(lid)] != 0u;
    }
};

// The kernels the cache runs, by name, and what the key pages hold.
struct MmeIndexerKernels {
    ::banz::core::KernelFile gather{};       // stored index keys to BF16 key tiles
    ::banz::core::KernelFile reduce{};       // the heads' products to one score a slot
    ::banz::core::KernelFile cand_gather{};  // the keys of the chosen blocks
    bool code_pages = false;                  // the stored keys are 4 bit codes with scales, not BF16 rows
};

// Rows a block of the bound key pool `t`, read as the loaded gather reads it: 4 bit pages U8 [256, lines, 1, pages]
// (`code_pages`) or BF16 rows [128, rows, 1, blocks]. 0: the gather would leave its tile unwritten, so the layer must
// keep the score kernel.
inline uint32_t mme_indexer_key_rows(const ::ge::BlockTpcTensor& t, bool code_pages) noexcept {
    if (!code_pages) return t.dim_0_size == kMmeIndexerDim ? t.dim_1_size : 0u;
    return t.dim_0_size == ::banz::core::attention::kKvqLine && (t.tensor_config & 0xFu) == ::ge::kTpcDtUint8
               ? ::banz::core::attention::kvq_key_rows(t.dim_1_size) : 0u;
}

struct MmeIndexerCache {
    MmeIndexerKernels names{};

    MmeIndexerCache() = default;
    explicit MmeIndexerCache(const MmeIndexerKernels& kernels) : names(kernels) {}

    ::banz::core::KernelText     k_kgather{};
    ::banz::core::KernelText     k_reduce{};
    bool               kg_borrowed  = false;
    bool               red_borrowed = false;
    uint64_t           kg_va = 0ULL, kg_hash = 0ULL;
    uint64_t           red_va = 0ULL, red_hash = 0ULL;
    bool               kg_sv = true, red_sv = true;
    bool               kernels_tried = false;
    bool               logged_active = false;
    bool               logged_cand   = false;
    // BANZ_DSV41_IDX_CAND_DENSE (idx_cand_dense.hpp): gather kernel, dense score scratch, one-time lines.
    ::banz::core::KernelText     k_cgather{};
    bool               cg_borrowed = false, cg_sv = true;
    uint64_t           cg_va = 0ULL, cg_hash = 0ULL;
    ::ge::HbmAlloc     dense_hbm{};
    bool               logged_cand_fallback = false, logged_cand_dense = false;
    MmeIndexerSramPlan sram{};
    ::ge::HbmAlloc     cand_probe_hbm{};
    uint32_t           cand_probe_tag = 1u;
    struct CandProbeCacheEntry {
        bool     ok      = false;
        uint32_t ref_row = 0u;
    };
    std::unordered_map<uint64_t, CandProbeCacheEntry> step_cand_probe;

    std::unordered_map<uint64_t, MmeIndexerPlanIndex> plans;

    // BANZ_DSV41_IDX_PREBUILD: chains built ahead this step and the card they were prepared on.
    IdxPrebuildStore<::ge::PreparedChain> prebuilt;
    ::ge::DirectScalCard*                 prebuilt_dev    = nullptr;
    bool                                  logged_prebuild = false;
    bool                                  logged_runs     = false;  // the idx_runs line said

    void begin_step() {
        step_cand_probe.clear();
        release_prebuilt();
    }

    // Frees last step's chains after the card finished the ones it ran; a failed wait keeps them and says so.
    void release_prebuilt() {
        if (prebuilt_dev == nullptr) return;
        ::ge::DirectScalCard& dev = *prebuilt_dev;
        std::string err;
        if (!prebuilt.release([&dev, &err]() { return dev.wait_chain(&err, 5000.0); },
                              [&dev](::ge::PreparedChain& ch) { dev.free_prepared_chain(ch); })) {
            std::fprintf(stderr, "[ERROR] dsv41 idx_prebuild: card wait before freeing %zu prebuilt chains failed (%s); "
                                 "chains kept\n", prebuilt.entries.size(), err.c_str());
        }
    }

    // One-time rank 0 line: a chain could not be built ahead (that layer runs today's way).
    void note_prebuild(int32_t lid, uint32_t rank, const char* what, const std::string& why) {
        if (rank != 0u || logged_prebuild) return;
        logged_prebuild = true;
        std::fprintf(stderr, "[INFO] dsv41 idx_prebuild: L%d %s%s%s\n", lid, what, why.empty() ? "" : ": ",
                     why.c_str());
    }

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
        return uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
    }

    static ::ge::ChainBuildOptions chain_opts() noexcept {
        ::ge::ChainBuildOptions opts = ::banz::core::chain::step_chain_opts();
        opts.in_chain_sob_reset            = true;
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_qman_compaction        = true;
        if (mme_indexer_b2b_on()) {
            opts.enable_mme_hw_autosignal = true;
            opts.enable_mme_b2b_no_eb     = true;
        }
        opts.min_hbm_slab_free_bytes = 110ULL * 1024ULL * 1024ULL;
        return opts;
    }

    template <class Driver>
    bool load_one(::ge::DirectScalCard& dev, Driver& d, const std::string& elfs_dir, const ::banz::core::KernelFile& from,
                  ::banz::core::KernelText& dst, bool& borrowed, uint64_t& va, uint64_t& hash, bool& sv,
                  std::string* err) {
        return ::banz::core::borrow_or_load_kernel(
            d.executor().tpc_registry(), dev, {from.name, from.file, elfs_dir, ::banz::core::SlotRule::kKnown},
            ::banz::core::PartKernel<::banz::core::KernelText>{dst, borrowed, {va, hash, sv}}, "mme_indexer: ", err);
    }

    template <class Driver>
    bool ensure_resources(::ge::DirectScalCard& dev, Driver& d, const std::string& elfs_dir, std::string* err) {
        if (kg_va != 0ULL && red_va != 0ULL && sram.ready) return true;
        if (kernels_tried) return false;
        kernels_tried = true;

        if (!load_one(dev, d, elfs_dir, names.gather, k_kgather, kg_borrowed, kg_va, kg_hash, kg_sv, err) ||
            !load_one(dev, d, elfs_dir, names.reduce, k_reduce, red_borrowed, red_va, red_hash, red_sv, err)) {
            return false;
        }
        if (cand_dense::on()) {
            std::string cerr;  // a missing gather ELF leaves cg_va 0: the fallback line names it
            if (!load_one(dev, d, elfs_dir, names.cand_gather, k_cgather,
                          cg_borrowed, cg_va, cg_hash, cg_sv, &cerr)) {
                cg_va = 0ULL;
            }
        }
        const uint64_t sram_base = d.slots()[0];
        const auto     sram_win  = dev.query_sram_window();
        if (sram_base == 0ULL || !sram_win.has_value() || sram_base < sram_win->base) {
            if (err != nullptr) *err = "mme_indexer: invalid SRAM window";
            return false;
        }
        const uint64_t avail = (sram_win->base + sram_win->bytes) - sram_base;
        sram = MmeIndexerSramPlan::build_wide(sram_base, avail, kMmeIndexerMaxM, mme_indexer_s_tile_cap(),
                                              ::banz::core::key_search::key_tile());
        if (!sram.validate()) {
            if (err != nullptr) *err = "mme_indexer: SRAM plan does not fit budget";
            return false;
        }
        return true;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        plans.clear();
        step_cand_probe.clear();
        if (dev.is_open()) {
            if (!kg_borrowed && k_kgather.text_alloc.valid()) dev.free_hbm(k_kgather.text_alloc);
            if (!red_borrowed && k_reduce.text_alloc.valid()) dev.free_hbm(k_reduce.text_alloc);
            if (cand_probe_hbm.valid()) dev.free_hbm(cand_probe_hbm);
            if (!cg_borrowed && k_cgather.text_alloc.valid()) dev.free_hbm(k_cgather.text_alloc);
            if (dense_hbm.valid()) dev.free_hbm(dense_hbm);
            if (check_hbm.valid()) dev.free_hbm(check_hbm);
        }
        k_kgather = k_reduce = k_cgather = {};
        cand_probe_hbm = dense_hbm = check_hbm = {};
        check_track.reset();
        kg_va = red_va = kg_hash = red_hash = cg_va = cg_hash = 0ULL;
        kg_borrowed = red_borrowed = cg_borrowed = false;
        sram = {};
        kernels_tried = false;
        logged_active = false;
        logged_cand   = false;
        logged_cand_fallback = logged_cand_dense = false;
    }

    template <class Driver>
    MmeIndexerPlanIndex* plan_for(::ge::DirectScalCard& dev, Driver& d, uint64_t arena,
                                  const LiveStepBuffers& bufs, const std::string& elfs_dir,
                                  small_matrix::Step step = {}) {
        if (!dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb) return nullptr;
        uint32_t rows = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.op_name == "idx_score") { rows = op.rows; break; }
        }
        const bool small = rows < mme_indexer_min_rows();
        const auto shape = small_matrix::layout(small && small_matrix::on(), rows, step);
        if (small && !shape.tile) return nullptr;

        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(rows));
        if (small) key = mix(key, shape.tile);

        const uint64_t cur_epoch = dev.kernel_epoch();
        MmeIndexerPlanIndex& pi  = plans[key];
        if (pi.attempted && pi.epoch == cur_epoch) return pi.usable ? &pi : nullptr;
        pi = MmeIndexerPlanIndex{};
        pi.attempted = true;
        pi.epoch     = cur_epoch;
        pi.rows      = rows;
        pi.small     = small;

        std::string warn_err;
        if (!ensure_resources(dev, d, elfs_dir, &warn_err)) return nullptr;

        const auto& spec = d.graph().spec();
        uint64_t win_base = 0u;
        uint64_t win_bytes = 0u;
        bool     has_win = false;
        if (small) {
            const auto window = dev.query_sram_window();
            if (!window) return nullptr;
            has_win   = true;
            win_base  = window->base;
            win_bytes = window->bytes;
        }
        uint32_t common_h = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= pi.layer_mask.size()) continue;
            if (op.op_name != "idx_score") continue;
            if (!spec.is_index_source_layer(static_cast<uint32_t>(op.layer_idx))) continue;

            ::ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va = kg_va;
            if (!bufs.tpc_params_cb(op, p, &warn_err)) continue;
            if (p.tensors.size() < 7u || p.srfs.size() < 3u) continue;
            const uint32_t h_local = p.tensors[0].dim_1_size;
            if (p.tensors[0].dim_0_size != kMmeIndexerDim || h_local == 0u || h_local > 32u) continue;
            if (mme_indexer_key_rows(p.tensors[4], names.code_pages) == 0u) continue;
            if (small) {
                const auto& t = p.tensors;
                const uint64_t q = tensor_va(t[0]);
                const uint32_t slots = t[6].dim_0_size;
                // The plain BF16 chain assumes packed Q and scores. Candidate layers
                // retain the original TPC path, including their own list handling.
                if (op.rows != rows || p.srfs[0] == 0 || p.srfs[1] != 0 ||
                    !small_matrix::dense_q(t[0], kMmeIndexerDim, rows) ||
                    !has_win || !q || (q >= win_base && q - win_base < win_bytes) ||
                    !tensor_va(t[1]) || !tensor_va(t[2]) || !tensor_va(t[3]) ||
                    !tensor_va(t[4]) || !tensor_va(t[6]) ||
                    idx_exec_dtype(t[0]) != ::ge::kTpcDtBf16 || idx_exec_dtype(t[1]) != ::ge::kTpcDtBf16 ||
                    idx_exec_dtype(t[2]) != ::ge::kTpcDtInt32 || idx_exec_dtype(t[3]) != ::ge::kTpcDtInt32 ||
                    idx_exec_dtype(t[6]) != ::ge::kTpcDtBf16 ||
                    t[1].dim_0_size != h_local || t[1].dim_1_size < rows || t[2].dim_0_size < rows ||
                    !t[3].dim_0_size || !t[3].dim_1_size || !t[4].dim_1_size || !t[4].dim_3_size ||
                    (!names.code_pages && (idx_exec_dtype(t[4]) != ::ge::kTpcDtBf16 ||
                                           t[4].dim_0_size != kMmeIndexerDim)) ||
                    !slots || slots % 128u || t[6].dim_1_size < rows || t[6].dim_1_stride != slots) continue;
            }
            if (common_h == 0u) common_h = h_local;
            else if (common_h != h_local) continue;

            MmeIndexerLayerPlan lp{};
            lp.layer_idx    = op.layer_idx;
            lp.rows         = rows;
            lp.heads_local  = h_local;
            lp.full_slots   = p.tensors[6].dim_0_size;
            lp.ratio        = std::max(1u, p.srfs[0]);
            lp.use_cand     = p.srfs[1];
            lp.w_scale_bits = p.srfs[2];
            lp.q_va         = tensor_va(p.tensors[0]);
            lp.scores_va    = tensor_va(p.tensors[6]);
            lp.w_t          = p.tensors[1];
            lp.positions_t  = p.tensors[2];
            lp.bt_t         = p.tensors[3];
            lp.keys_t       = p.tensors[4];
            lp.cand_t       = p.tensors[5];
            pi.layer_mask[static_cast<size_t>(op.layer_idx)] = 1u;
            pi.layers.emplace(op.layer_idx, lp);
        }
        if (pi.layers.empty() || common_h == 0u) return nullptr;

        uint32_t rt = small ? shape.tile : mme_indexer_r_tile_override();
        if (rt == 0u) {
            rt = (rows >= 512u && 256u * common_h <= sram.max_m) ? 256u
                 : ((128u * common_h <= sram.max_m) ? 128u : 64u);
        }
        while (rt > 64u && (rows % rt) != 0u) rt >>= 1u;
        if ((rows % rt) != 0u || rt * common_h > sram.max_m) return nullptr;

        if (!pi.tmpls.compile_all(rt * common_h, false, &warn_err, sram.max_s)) return nullptr;
        pi.heads_local = common_h;
        pi.r_tile      = rt;
        pi.s_tile_cap  = sram.max_s;  // the plan's own cap: mme_indexer_s_tile_cap(), or the wide tile that fitted
        pi.usable      = true;
        return &pi;
    }

    // Pure-CPU uniform block-table verifier + per-r_tile causal reach calculator for standard
    // non-CP4 prefill. Returns false fail-closed on multi-sequence batches (`row_slots` mismatch).
    // When `use_cand != 0`, `out_s_valid_max` stays unclamped to `eff_s_act` because candidate block
    // indices address compressed KV positions up to `max_comp` (which can exceed `eff_s_act`).
    static bool verify_uniform_bt_and_reach(uint32_t bt_rows,
                                            uint32_t rows,
                                            uint32_t r_tile,
                                            uint32_t r_real,
                                            uint32_t ratio,
                                            uint32_t eff_s_act,
                                            const int32_t* row_slots,
                                            size_t row_slots_count,
                                            const int32_t* positions,
                                            size_t positions_count,
                                            std::vector<uint32_t>& out_max_reach,
                                            uint32_t& out_s_valid_max,
                                            uint32_t use_cand = 0u) {
        out_max_reach.clear();
        out_s_valid_max = 0u;
        if (rows == 0u || r_tile == 0u || (rows % r_tile) != 0u || r_real == 0u ||
            r_real > rows || ratio == 0u || eff_s_act == 0u) {
            return false;
        }
        if (bt_rows > 1u) {
            if (row_slots == nullptr || row_slots_count < r_real) return false;
            const int32_t s0 = row_slots[0];
            if (s0 < 0) return false;
            for (uint32_t r = 1u; r < r_real; ++r) {
                if (row_slots[r] != s0) return false;
            }
        }
        const uint32_t n_rtiles = rows / r_tile;
        out_max_reach.assign(n_rtiles, 0u);
        if (positions != nullptr && positions_count >= r_real) {
            uint32_t max_comp = 0u;
            for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
                const uint32_t r_beg = rt * r_tile;
                const uint32_t r_end = std::min(r_real, r_beg + r_tile);
                uint32_t rt_max = 0u;
                for (uint32_t r = r_beg; r < r_end; ++r) {
                    const int32_t pv = positions[r];
                    if (pv < 0) continue;
                    const uint32_t reach = (static_cast<uint32_t>(pv) + 1u) / ratio;
                    if (reach > rt_max) rt_max = reach;
                }
                if (rt_max > max_comp) max_comp = rt_max;
                out_max_reach[rt] = (use_cand != 0u) ? eff_s_act : std::min(rt_max, eff_s_act);
            }
            out_s_valid_max = (use_cand != 0u) ? max_comp : std::min(max_comp, eff_s_act);
        } else {
            for (uint32_t rt = 0u; rt < n_rtiles; ++rt) {
                out_max_reach[rt] = (rt * r_tile < r_real) ? eff_s_act : 0u;
            }
            out_s_valid_max = (use_cand != 0u) ? 0x7FFFFFFFu : eff_s_act;
        }
        return true;
    }

    // Pure-CPU verifier for the 6 KiB `IDX_KG_MODE_CHECK_CAND` 24-TPC status output (`[64, 24]` I32).
    static bool verify_cand_probe_results(const int32_t* probe_buf,
                                          uint32_t expected_tag,
                                          uint32_t expected_ref_row,
                                          uint32_t expected_mc) noexcept {
        if (probe_buf == nullptr || expected_tag == 0u || expected_mc == 0u) return false;
        for (uint32_t tid = 0u; tid < kMmeIndexerCandProbeTpcs; ++tid) {
            const int32_t* row = probe_buf + size_t(tid) * kMmeIndexerCandProbeRowInts;
            if (row[0] != static_cast<int32_t>(expected_tag) ||
                row[1] != 1 ||
                row[2] != static_cast<int32_t>(expected_ref_row) ||
                row[3] != static_cast<int32_t>(expected_mc)) {
                return false;
            }
        }
        return true;
    }

    // On-device 24-TPC prefix-uniform `cand[]` check using `IDX_KG_MODE_CHECK_CAND` (6 KiB D2H,
    // cached per step across L24/28/32/36 which share the identical read-only `cand_va` from L20).
    bool verify_cand_prefix_on_device(::ge::DirectScalCard& dev,
                                      const MmeIndexerLayerPlan& lp,
                                      uint32_t eff_s_act,
                                      uint32_t r_real,
                                      uint32_t& out_ref_row) {
        out_ref_row = 0u;
        const uint32_t mc_full = lp.cand_t.dim_0_size;
        const uint32_t c_rows  = lp.cand_t.dim_1_size;
        const uint64_t cand_va = tensor_va(lp.cand_t);
        if (mc_full == 0u || cand_va == 0ULL || r_real == 0u || r_real > c_rows) return false;
        const uint32_t mc_check = std::min<uint32_t>(mc_full, eff_s_act >> 3u);
        if (mc_check == 0u) return false;
        if (c_rows == 1u) {
            out_ref_row = 0u;
            return true;
        }

        uint64_t pkey = 14695981039346656037ULL;
        pkey = mix(pkey, cand_va);
        pkey = mix(pkey, mc_full);
        pkey = mix(pkey, r_real);
        pkey = mix(pkey, mc_check);
        if (const auto pit = step_cand_probe.find(pkey); pit != step_cand_probe.end()) {
            if (!pit->second.ok) return false;
            out_ref_row = pit->second.ref_row;
            return true;
        }

        if (dev.scratch_host_ptr() == nullptr || dev.scratch_dev_va() == 0ULL ||
            static_cast<uint64_t>(dev.scratch_bytes()) < kMmeIndexerCandProbeBytes) {
            step_cand_probe.emplace(pkey, CandProbeCacheEntry{false, 0u});
            return false;
        }
        if (!cand_probe_hbm.valid()) {
            std::string aerr;
            cand_probe_hbm = dev.alloc_hbm(kMmeIndexerCandProbeBytes, &aerr);
            if (!cand_probe_hbm.valid()) {
                step_cand_probe.emplace(pkey, CandProbeCacheEntry{false, 0u});
                return false;
            }
        }

        const uint32_t tag = (++cand_probe_tag == 0u) ? (++cand_probe_tag) : cand_probe_tag;
        ::ge::TpcLaunchParams p{};
        ::banz::core::chain::put_kernel(p, kg_va, kg_hash, kg_sv);
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        p.grid_size[0]            = kMmeIndexerCandProbeTpcs;
        p.box_size[0]             = 1u;
        const auto dummy_t        = ::ge::make_tpc_tensor_2d(sram.dummy_va, ::ge::kTpcDtInt32, 1u, 1u);
        const auto probe_t        = ::ge::make_tpc_tensor_2d(cand_probe_hbm.dev_va, ::ge::kTpcDtInt32,
                                                             kMmeIndexerCandProbeRowInts, kMmeIndexerCandProbeTpcs);
        p.tensors = {lp.positions_t, dummy_t, lp.cand_t, probe_t};
        p.srfs    = {kIdxKgModeCheckCand, mc_check, r_real, tag, 0u, 0u};

        std::string perr;
        if (!dev.launch_tpc_sync(p, nullptr, &perr) ||
            !dev.memcpy_d2h(dev.scratch_dev_va(), cand_probe_hbm.dev_va, kMmeIndexerCandProbeBytes, nullptr, &perr)) {
            step_cand_probe.emplace(pkey, CandProbeCacheEntry{false, 0u});
            return false;
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const auto* buf = static_cast<const int32_t*>(dev.scratch_host_ptr());
        const uint32_t expected_ref = r_real - 1u;
        const bool ok = verify_cand_probe_results(buf, tag, expected_ref, mc_check);
        step_cand_probe.emplace(pkey, CandProbeCacheEntry{ok, ok ? expected_ref : 0u});
        if (!ok) return false;
        out_ref_row = expected_ref;
        return true;
    }

    // Chain arguments of one layer's MME indexer pass writing BF16 scores [s_act, rows] at `scores_va`.
    MmeIndexerChainArgs layer_chain_args(const MmeIndexerPlanIndex& pi, const MmeIndexerLayerPlan& lp, uint32_t s_act,
                                         uint32_t s_valid_max, uint32_t use_cand, uint32_t bt_row,
                                         uint64_t scores_va, const std::vector<uint32_t>& max_reach) const {
        MmeIndexerChainArgs args{};
        args.kg_kernel_va     = kg_va;
        args.kg_kernel_hash   = kg_hash;
        args.kg_small_vlm     = kg_sv;
        args.red_kernel_va    = red_va;
        args.red_kernel_hash  = red_hash;
        args.red_small_vlm    = red_sv;
        args.sram             = &sram;
        args.tmpls            = &pi.tmpls;
        args.q_va             = lp.q_va;
        args.w_t              = lp.w_t;
        args.positions_t      = lp.positions_t;
        args.bt_t             = lp.bt_t;
        args.keys_t           = lp.keys_t;
        args.cand_t           = lp.cand_t;
        args.scores_out_va    = scores_va;
        args.rows             = lp.rows;
        args.heads            = lp.heads_local;
        args.r_tile           = pi.r_tile;
        args.s_act            = s_act;
        args.s_tile_cap       = pi.s_tile_cap;
        args.s_valid_max      = s_valid_max;
        args.ratio            = lp.ratio;
        args.use_cand         = use_cand;
        args.bt_row           = bt_row;
        args.w_scale_bits     = lp.w_scale_bits;
        args.causal_skip      = (use_cand == 0u) && mme_indexer_causal_skip_on();
        args.use_b2b          = mme_indexer_b2b_on();
        args.r_tile_max_reach = (use_cand == 0u) ? max_reach.data() : nullptr;
        return args;
    }

    // One-time rank 0 lines: the TPC fallback taken (and why), and the dense candidate path active.
    void note_cand_path(int32_t lid, uint32_t rank, const char* why, uint32_t s_d, uint32_t eff_s_act) {
        if (rank != 0u) return;
        if (why != nullptr && !logged_cand_fallback) {
            logged_cand_fallback = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 mme_indexer: candidate lists differ across rows on L%d (s_act=%u); "
                         "TPC idx_score_bf16 fallback: %s\n", lid, eff_s_act, why);
        } else if (why == nullptr && !logged_cand_dense) {
            logged_cand_dense = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 mme_indexer: candidate lists differ across rows on L%d (s_act=%u); dense "
                         "candidate path active (BANZ_DSV41_IDX_CAND_DENSE=1, dense slots=%u, scratch=%.1f MiB)\n",
                         lid, eff_s_act, s_d, double(dense_hbm.bytes) / 1048576.0);
        }
    }

    // Why the dense candidate path cannot run (nullptr when it can); `s_d` gets the dense slot count.
    const char* cand_dense_refusal(const MmeIndexerLayerPlan& lp, const int32_t* positions, size_t positions_count,
                                   uint32_t r_real, uint32_t& s_d) const {
        s_d = 0u;
        if (!cand_dense::on()) return "BANZ_DSV41_IDX_CAND_DENSE is off";
        if (cg_va == 0ULL) return "the candidate gather kernel is not loaded";
        if (lp.ratio != 1u) return "candidate layer ratio is not 1";
        if (positions == nullptr || positions_count < r_real) return "no host positions";
        int32_t max_pos = -1;
        for (uint32_t r = 0u; r < r_real; ++r) max_pos = std::max(max_pos, positions[r]);
        if (max_pos < 0) return "no live row";
        s_d = ((static_cast<uint32_t>(max_pos) + 1u + 127u) / 128u) * 128u;
        return nullptr;
    }

    ::ge::HbmAlloc        check_hbm{};      // BANZ_DSV41_IDX_CAND_DENSE_CHECK: the dense path's scores
    cand_check::Tracker   check_track{};    // the layer whose fallback the check waits for

    bool ensure_dense_scratch(::ge::DirectScalCard& dev, uint64_t bytes, uint32_t rank) {
        if (dense_hbm.valid() && dense_hbm.bytes >= bytes) return true;
        if (dense_hbm.valid()) dev.free_hbm(dense_hbm);
        std::string aerr;
        dense_hbm = dev.alloc_hbm(bytes, &aerr);
        if (!dense_hbm.valid()) cand_dense::no_room().add(rank);
        return dense_hbm.valid();
    }

    // The gather op: dense [s_d, rows] -> the layer's candidate scores [eff_s_act, rows], after every reduce op.
    ::ge::ChainOpSpec cand_gather_op(const MmeIndexerLayerPlan& lp, uint32_t s_d, uint32_t eff_s_act,
                                     uint64_t out_va) const {
        const uint32_t blk = mme_indexer_key_rows(lp.keys_t, names.code_pages);
        const uint32_t st = eff_s_act / 128u, d1 = std::min(lp.rows, 24u), d0 = std::max(1u, 24u / d1);
        ::ge::ChainOpSpec op{};
        op.engine_group = ::ge::kScalGroupTpc;
        op.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
        op.signal_after = true;
        ::ge::TpcLaunchParams& p = op.tpc;
        ::banz::core::chain::put_kernel(p, cg_va, cg_hash, cg_sv);
        p.tensors = {::ge::make_tpc_tensor_2d(dense_hbm.dev_va, ::ge::kTpcDtBf16, s_d, lp.rows), lp.positions_t,
                     lp.cand_t, ::ge::make_tpc_tensor_2d(out_va, ::ge::kTpcDtBf16, eff_s_act, lp.rows)};
        p.srfs = {lp.bt_t.dim_0_size * blk};
        p.grid_size[0] = st;
        p.grid_size[1] = lp.rows;
        p.grid_size[2] = 1u;
        p.box_size[0]  = std::max(1u, (st + d0 - 1u) / d0);
        p.box_size[1]  = std::max(1u, (lp.rows + d1 - 1u) / d1);
        p.box_size[2]  = 1u;
        return op;
    }

    // BANZ_DSV41_IDX_PATHS: the chats of this step at the counted layer (the graph's first candidate layer) on rank 0, else 0 (nothing is counted).
    static uint32_t paths_chats(int32_t lid, uint32_t rank, const int32_t* row_slots, size_t row_slots_count,
                                const int32_t* positions, size_t positions_count) {
        if (lid != idx_paths::layer() || rank != 0u || !idx_paths::on()) return 0u;
        return idx_paths::chats_in_step(row_slots, row_slots_count, positions, positions_count,
                                        static_cast<uint32_t>(row_slots_count));
    }

    static void note_path(int32_t lid, uint32_t rank, idx_paths::Path p, const std::string& why, uint32_t chats) {
        if (chats != 0u && lid == idx_paths::layer() && rank == 0u) idx_paths::say(p, why, chats);
    }

    // Candidate lists differ across rows (from 16,384 positions on): dense MME score of the whole history into a
    // scratch, then each row's candidate slots gathered into the layer's scores (idx_cand_dense.hpp).
    // False keeps today's TPC idx_score_bf16 fallback.
    bool run_cand_dense(::ge::DirectScalCard& dev, const MmeIndexerPlanIndex& pi, const MmeIndexerLayerPlan& lp,
                        int32_t lid, uint32_t eff_s_act, uint32_t r_real, const int32_t* row_slots,
                        size_t row_slots_count, const int32_t* positions, size_t positions_count, uint32_t rank,
                        std::string* err, bool async_launch, uint32_t path_chats) {
        uint32_t s_d = 0u, max_comp = 0u;
        std::vector<uint32_t> max_reach;
        const char* why = cand_dense_refusal(lp, positions, positions_count, r_real, s_d);
        if (why == nullptr && !verify_uniform_bt_and_reach(lp.bt_t.dim_1_size, lp.rows, pi.r_tile, r_real, 1u, s_d,
                                                           row_slots, row_slots_count, positions, positions_count,
                                                           max_reach, max_comp, 0u)) {
            why = "block tables differ across rows";
        }
        if (why == nullptr && !ensure_dense_scratch(dev, uint64_t(s_d) * lp.rows * sizeof(uint16_t), rank)) {
            why = "no HBM for the dense scratch";
        }
        note_cand_path(lid, rank, why, s_d, eff_s_act);
        if (why != nullptr) {
            if (cand_check::on()) say_check(check_track.refuse(lid, eff_s_act, why), rank);
            note_path(lid, rank, idx_paths::Path::kSlow, std::string("dense refused: ") + why, path_chats);
            return false;
        }
        const MmeIndexerChainArgs args =
            layer_chain_args(pi, lp, s_d, max_comp, 0u, 0u, dense_hbm.dev_va, max_reach);
        std::vector<::ge::ChainOpSpec> ops;
        if (!build_mme_indexer_chain_ops(args, ops, nullptr, err)) return false;
        if (cand_check::on()) {
            note_path(lid, rank, idx_paths::Path::kSlow, "dense check mode, today's score kept", path_chats);
            return run_cand_check(dev, ops, lp, lid, s_d, eff_s_act, rank, err);
        }
        ops.push_back(cand_gather_op(lp, s_d, eff_s_act, lp.scores_va));
        const auto opts = chain_opts();
        const bool ok   = async_launch ? dev.launch_temp_chain_async(ops, opts, err, 5000.0)
                                       : dev.launch_temp_chain_sync(ops, opts, err, 5000.0);
        if (ok) note_path(lid, rank, idx_paths::Path::kMatrixDense, "", path_chats);
        return ok;
    }

    // BANZ_DSV41_IDX_CAND_DENSE_CHECK: the dense chain gathers into its own scratch and runs to the end, then
    // false keeps today's TPC fallback, which writes the layer's scores; finish_cand_check compares the two.
    bool run_cand_check(::ge::DirectScalCard& dev, std::vector<::ge::ChainOpSpec>& ops,
                        const MmeIndexerLayerPlan& lp, int32_t lid, uint32_t s_d, uint32_t eff_s_act,
                        uint32_t rank, std::string* err) {
        const uint64_t bytes = uint64_t(eff_s_act) * lp.rows * sizeof(uint16_t);
        if (!check_hbm.valid() || check_hbm.bytes < bytes) {
            if (check_hbm.valid()) dev.free_hbm(check_hbm);
            check_hbm = dev.alloc_hbm(bytes, nullptr);
        }
        if (!check_hbm.valid()) {
            if (err != nullptr) *err = "cand_check: no HBM for the " + std::to_string(bytes) + " byte scratch (unset BANZ_DSV41_IDX_CAND_DENSE_CHECK)";
            return false;
        }
        ops.push_back(cand_gather_op(lp, s_d, eff_s_act, check_hbm.dev_va));
        if (!dev.wait_chain(err, 5000.0) || !dev.launch_temp_chain_sync(ops, chain_opts(), err, 5000.0)) return false;
        const uint64_t pos_va = (uint64_t(lp.positions_t.base_addr_high) << 32) | lp.positions_t.base_addr_low;
        // mc: the candidate tensor's MC, sized from the same payload cand the binder passes as the select's mc.
        say_check(check_track.arm(cand_check::Pending{lid, s_d, eff_s_act, lp.rows, lp.scores_va, 0u, pos_va,
                                                      cand_check::Reach{lp.ratio, lp.use_cand, lp.cand_t.dim_0_size}}),
                  rank);
        return false;
    }

    // After the TPC fallback of layer `lid` (s_act positions): both score sets read back and compared, every rank
    // says its lines (layer_lines: the compare, and on a difference both searches' picks). A fallback past 16K of a
    // checked layer with no entry is said as not compared. Every fallback launch kind goes to the compute stream
    // that wait_chain waits on (sync ones have ended already), so the read sees the fallback's bytes. Never changes
    // a byte the step reads.
    bool finish_cand_check(::ge::DirectScalCard& dev, int32_t lid, uint32_t s_act, bool past, uint32_t rank,
                           std::string* err) {
        if (!check_track.waiting(lid)) {
            if (cand_check::on()) say_check(check_track.missing(lid, s_act, past), rank);
            return true;
        }
        const cand_check::Pending p = check_track.take();
        const size_t n = size_t(p.s_act) * p.rows;
        std::vector<uint16_t> want(n), got(n);
        std::vector<int32_t> pos(p.rows, 0);
        if (!dev.wait_chain(err, 5000.0) || !read_bf16(dev, p.scores_va, want, err) ||
            !read_bf16(dev, check_hbm.dev_va, got, err) ||
            (p.positions_va != 0ULL && !read_back(dev, p.positions_va, pos, err))) {
            return false;
        }
        cand_check::PickReport rep;
        for (const std::string& line : cand_check::layer_lines(lid, p.step, p.s_d, p.s_act, p.rows, want.data(),
                                                               got.data(), p.positions_va ? pos.data() : nullptr,
                                                               p.reach, cand_check::dsa_topk(), &rep)) {
            say_check(line, rank);
        }
        cand_check::dump_picks(lid, p.step, rank, rep);
        return true;
    }

    // The other matrix index path took layer `lid`: a waiting entry is said as not compared.
    void drop_cand_check(int32_t lid, uint32_t rank, const char* why) { say_check(check_track.drop(lid, why), rank); }

    // BANZ_DSV41_IDX_PREBUILD: the counters of chains built ahead and used, at a step end that moved them.
    void say_prebuild(uint32_t rank) {
        const std::string line = prebuilt.step_line(rank);
        if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
    }

    // The end of a step: an entry still waiting is said as not compared; the step count moves on.
    void end_cand_check_step(uint32_t rank) {
        if (cand_check::on()) say_check(check_track.end_step(), rank);
    }

    static void say_check(const std::string& line, uint32_t rank) {
        if (!line.empty()) std::fprintf(stderr, "%s\n", cand_check::rank_line(line, rank).c_str());
    }

    static bool read_bf16(::ge::DirectScalCard& dev, uint64_t va, std::vector<uint16_t>& out, std::string* err) {
        return read_back(dev, va, out, err);
    }

    template <class T>
    static bool read_back(::ge::DirectScalCard& dev, uint64_t va, std::vector<T>& out, std::string* err) {
        const uint64_t bytes = uint64_t(out.size()) * sizeof(T);
        const uint64_t hv    = dev.map_host(out.data(), bytes, err);
        if (hv == 0ULL) return false;
        const bool ok = dev.memcpy_d2h(hv, va, bytes, nullptr, err);
        dev.unmap_host(hv);
        return ok;
    }

    // The layer plan for one run with its slot and row counts; nullptr when the MME indexer cannot run it.
    const MmeIndexerLayerPlan* layer_for_run(const MmeIndexerPlanIndex& pi, int32_t lid, uint32_t s_act,
                                             uint32_t active_rows, uint32_t& eff_s_act, uint32_t& r_real) const {
        if (!pi.covers_layer(lid)) return nullptr;
        const auto lit = pi.layers.find(lid);
        if (lit == pi.layers.end()) return nullptr;
        const MmeIndexerLayerPlan& lp = lit->second;
        if (lp.scores_va == 0ULL) return nullptr;
        eff_s_act = (s_act == 0u) ? lp.full_slots : std::min(s_act, lp.full_slots);
        r_real    = (active_rows == 0u) ? lp.rows : std::min(active_rows, lp.rows);
        if (eff_s_act < 128u || (eff_s_act % 128u) != 0u || r_real == 0u) return nullptr;
        return &lp;
    }

    // BANZ_DSV41_IDX_PREBUILD: builds and prepares the dense chain `run_layer` builds for these inputs and keeps it
    // for this step. False (nothing kept) on a candidate layer, inputs the MME indexer refuses, or no chain room.
    bool prebuild_layer(::ge::DirectScalCard& dev, const MmeIndexerPlanIndex& pi, int32_t lid, uint32_t s_act,
                        uint32_t active_rows, const int32_t* row_slots, size_t row_slots_count,
                        const int32_t* positions, size_t positions_count, uint32_t rank) {
        uint32_t eff_s_act = 0u, r_real = 0u;
        const MmeIndexerLayerPlan* lp = layer_for_run(pi, lid, s_act, active_rows, eff_s_act, r_real);
        if (pi.small || lp == nullptr || lp->use_cand != 0u || prebuilt.has(lid)) return false;
        std::vector<uint32_t> max_reach;
        uint32_t max_comp = 0u;
        if (!verify_uniform_bt_and_reach(lp->bt_t.dim_1_size, lp->rows, pi.r_tile, r_real, lp->ratio, eff_s_act,
                                         row_slots, row_slots_count, positions, positions_count, max_reach,
                                         max_comp, 0u)) {
            return false;
        }
        const MmeIndexerChainArgs args =
            layer_chain_args(pi, *lp, eff_s_act, max_comp, 0u, 0u, lp->scores_va, max_reach);
        std::vector<::ge::ChainOpSpec> ops;
        std::string err;
        ::ge::PreparedChain ch{};
        if (!build_mme_indexer_chain_ops(args, ops, nullptr, &err) || !dev.prepare_chain(ops, ch, chain_opts(), &err)) {
            note_prebuild(lid, rank, "chain not built ahead, runs today's way", err);
            return false;
        }
        prebuilt_dev = &dev;
        prebuilt.put(IdxPrebuildKey{lid, eff_s_act, r_real, row_slots, row_slots_count, positions, positions_count},
                     std::move(ch));
        return true;
    }

    // Standard non-CP4 prefill runner (replaces TPC `idx_score` in `launch_active_idx_op` when
    // `BANZ_DSV41_MME_INDEXER=1` across all 8 sparse indexer layers: L2/8/14/20 dense +
    // L24/28/32/36 candidate-pruned when prefix-uniform `cand[]` verifies cleanly on device).
    // `slow_out` (idx_runs::on() only, else untouched): a step with rows of several chats is scored in whole
    // tile windows of one chat (run_windows_layer); true then leaves in `slow_out` the row ranges the caller still
    // scores with the slow TPC score (empty: none).
    bool run_layer(::ge::DirectScalCard& dev,
                   const MmeIndexerPlanIndex& pi,
                   int32_t lid,
                   uint32_t s_act,
                   uint32_t active_rows,
                   const int32_t* row_slots,
                   size_t row_slots_count,
                   const int32_t* positions,
                   size_t positions_count,
                   uint32_t rank,
                   std::string* err,
                   bool async_launch = false,
                   std::vector<::banz::core::key_search::RowRun>* slow_out = nullptr) {
        uint32_t eff_s_act = 0u, r_real = 0u;
        const MmeIndexerLayerPlan* lpp = layer_for_run(pi, lid, s_act, active_rows, eff_s_act, r_real);
        const uint32_t path_chats = paths_chats(lid, rank, row_slots, row_slots_count, positions, positions_count);
        if (lpp == nullptr) {
            note_path(lid, rank, idx_paths::Path::kSlow, "no layer plan", path_chats);
            return false;
        }
        const MmeIndexerLayerPlan& lp = *lpp;
        if (pi.small) {
            const small_matrix::Step step{positions, positions_count, row_slots, row_slots_count};
            const auto shape = small_matrix::layout(small_matrix::on(), lp.rows, step);
            const uint32_t block = mme_indexer_key_rows(lp.keys_t, names.code_pages);
            std::vector<uint32_t> reach;
            if (lp.use_cand || active_rows > lp.rows || s_act > lp.full_slots || block % 8u ||
                !small_matrix::valid_run(shape, pi.r_tile, r_real, lp.bt_t.dim_1_size, eff_s_act, lp.full_slots) ||
                !small_matrix::reaches(shape, step, lp.rows, lp.ratio, eff_s_act,
                                       uint64_t(block) * lp.bt_t.dim_0_size, reach)) {
                note_path(lid, rank, idx_paths::Path::kSlow, "small matrix rows or bounds refused", path_chats);
                return false;
            }
            const uint32_t max_comp = *std::max_element(reach.begin(), reach.end());
            auto args = layer_chain_args(pi, lp, eff_s_act, max_comp, 0u, 0u, lp.scores_va, reach);
            args.causal_skip = true;  // mandatory fill on all padding tiles, even with causal skip disabled
            args.gather_per_tile = shape.mixed;
            return launch_layer_chain(dev, pi, lp, args, lid, r_real, rank, err, async_launch, path_chats);
        }
        if (lp.use_cand == 0u && async_launch && dev.has_async_chain()) {
            const IdxPrebuildKey key{lid, eff_s_act, r_real, row_slots, row_slots_count, positions, positions_count};
            if (const ::ge::PreparedChain* ch = prebuilt.take(key)) {
                const bool ok = dev.launch_chain_async(*ch, err);
                if (ok) note_path(lid, rank, idx_paths::Path::kMatrixPlain, "", path_chats);
                return ok;
            }
        }
        return run_plan(dev, pi, lp, lid, eff_s_act, r_real, row_slots, row_slots_count, positions, positions_count,
                        rank, err, async_launch, path_chats, s_act == eff_s_act ? slow_out : nullptr);
    }

    // One layer plan (the step's, or one window's moved by window_layer) on its rows: checks, then the candidate
    // paths or the chain. `path_chats` 0 counts nothing (a window; the windows count once for the step).
    bool run_plan(::ge::DirectScalCard& dev, const MmeIndexerPlanIndex& pi, const MmeIndexerLayerPlan& lp, int32_t lid,
                  uint32_t eff_s_act, uint32_t r_real, const int32_t* row_slots, size_t row_slots_count,
                  const int32_t* positions, size_t positions_count, uint32_t rank, std::string* err, bool async_launch,
                  uint32_t path_chats, std::vector<::banz::core::key_search::RowRun>* slow_out) {
        std::vector<uint32_t> max_reach;
        uint32_t max_comp = 0u;
        if (!verify_uniform_bt_and_reach(lp.bt_t.dim_1_size, lp.rows, pi.r_tile, r_real, lp.ratio,
                                         eff_s_act, row_slots, row_slots_count, positions, positions_count,
                                         max_reach, max_comp, lp.use_cand)) {
            if (slow_out != nullptr && idx_runs::on() &&
                run_windows_layer(dev, pi, lp, lid, eff_s_act, r_real,
                                  StepRows{row_slots, row_slots_count, positions, positions_count}, rank, err,
                                  async_launch, path_chats, *slow_out)) {
                return true;
            }
            const bool several = path_chats > 1u;
            note_path(lid, rank, idx_paths::Path::kSlow, several ? "rows of several chats" : "rows or reach refused",
                      path_chats);
            return false;
        }

        uint32_t bt_row = 0u;
        if (lp.use_cand != 0u) {
            if (!mme_indexer_cand_on()) {
                note_path(lid, rank, idx_paths::Path::kSlow, "candidate path off", path_chats);
                return false;
            }
            if (!verify_cand_prefix_on_device(dev, lp, eff_s_act, r_real, bt_row)) {
                return run_cand_dense(dev, pi, lp, lid, eff_s_act, r_real, row_slots, row_slots_count, positions,
                                      positions_count, rank, err, async_launch, path_chats);
            }
            if (!logged_cand && rank == 0u) {
                logged_cand = true;
                std::fprintf(stderr,
                             "[INFO] dsv41 mme_indexer: use_cand=1 prefix-uniform active on L%d "
                             "(ref_row=%u, mc=%u, s_act=%u, s_valid_max=%u)\n",
                             lid, bt_row, std::min<uint32_t>(lp.cand_t.dim_0_size, eff_s_act >> 3u),
                             eff_s_act, max_comp);
            }
        }
        const MmeIndexerChainArgs args =
            layer_chain_args(pi, lp, eff_s_act, max_comp, lp.use_cand, bt_row, lp.scores_va, max_reach);
        return launch_layer_chain(dev, pi, lp, args, lid, r_real, rank, err, async_launch, path_chats);
    }

    bool launch_layer_chain(::ge::DirectScalCard& dev, const MmeIndexerPlanIndex& pi, const MmeIndexerLayerPlan& lp,
                            const MmeIndexerChainArgs& args, int32_t lid, uint32_t r_real, uint32_t rank,
                            std::string* err, bool async_launch, uint32_t path_chats) {
        std::vector<::ge::ChainOpSpec> ops;
        // A pre-submit refusal leaves the caller free to launch the original
        // score. A device error after submission must still propagate.
        if (!build_mme_indexer_chain_ops(args, ops, nullptr, pi.small ? nullptr : err)) {
            if (pi.small) note_path(lid, rank, idx_paths::Path::kSlow, "small matrix chain refused", path_chats);
            return false;
        }
        if (!logged_active && rank == 0u) {
            logged_active = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 mme_indexer: enabled (rows=%u, active=%u, layers=%zu, r_tile=%u, s_tile=%u, "
                         "s_act=%u, use_cand_en=%u, exact_bf16=1)\n",
                         lp.rows, r_real, pi.layers.size(), pi.r_tile, pi.s_tile_cap, args.s_act,
                         mme_indexer_cand_on() ? 1u : 0u);
            namespace ks = ::banz::core::key_search;
            const std::string wide = ks::key_tile_line(ks::key_tile(), pi.s_tile_cap, lp.rows, sram.total_bytes);
            if (!wide.empty()) std::fprintf(stderr, "[INFO] %s\n", wide.c_str());
        }
        const auto opts = chain_opts();
        const bool ok   = async_launch ? dev.launch_temp_chain_async(ops, opts, err, 5000.0)
                                       : dev.launch_temp_chain_sync(ops, opts, err, 5000.0);
        if (ok) {
            if (pi.small && rank == 0u) {
                static const bool logged = (std::fprintf(stderr,
                    "[INFO] idx_small_matrix: L%d rows=%u live=%u tile=%u slots=%u\n",
                    lid, lp.rows, r_real, pi.r_tile, args.s_act), true);
                (void)logged;
            }
            note_path(lid, rank, lp.use_cand != 0u ? idx_paths::Path::kMatrixPrefix : idx_paths::Path::kMatrixPlain, "",
                      path_chats);
        }
        return ok;
    }

    // A step's per-row slot and position tables (host copies).
    struct StepRows {
        const int32_t* slots       = nullptr;
        size_t         slots_count = 0u;
        const int32_t* pos         = nullptr;
        size_t         pos_count   = 0u;
    };

    // idx_runs::on(): the step's runs of one chat in whole tile windows (run_windows.hpp), each window the layer
    // plan moved to its rows (idx_windows_launch.hpp) on run_plan's own paths; a run under one tile, or a window its
    // checks refuse, stays in `slow` alone. False (today's slow score for the whole step) when the plan refuses the
    // step or no window ran; a launch error sets `err`.
    bool run_windows_layer(::ge::DirectScalCard& dev, const MmeIndexerPlanIndex& pi, const MmeIndexerLayerPlan& lp,
                           int32_t lid, uint32_t eff_s_act, uint32_t r_real, const StepRows& in, uint32_t rank,
                           std::string* err, bool async_launch, uint32_t path_chats,
                           std::vector<::banz::core::key_search::RowRun>& slow) {
        namespace ks = ::banz::core::key_search;
        if (in.slots == nullptr || in.slots_count < r_real || (in.pos != nullptr && in.pos_count < r_real)) return false;
        ks::WindowPlan plan = ks::plan_windows(in.slots, r_real, in.pos, in.pos == nullptr ? 0u : r_real, r_real,
                                               pi.r_tile, lp.rows);
        if (!plan.ok || !windows_ready(dev, lp, in.pos, r_real, rank)) return false;
        bool ran_any = false;
        for (const ks::RowWindow& w : plan.windows) {
            MmeIndexerLayerPlan wlp{};
            std::string         werr;
            const int32_t*      wpos = in.pos == nullptr ? nullptr : in.pos + w.r0;
            const bool          ran  = ks::window_layer(lp, eff_s_act, w.r0, w.rows, wlp) &&
                             run_plan(dev, pi, wlp, lid, eff_s_act, w.rows, in.slots + w.r0, w.rows, wpos,
                                      wpos == nullptr ? 0u : w.rows, rank, &werr, async_launch, 0u, nullptr);
            if (!werr.empty()) {
                if (err != nullptr) *err = std::move(werr);
                return false;
            }
            ran_any = ran_any || ran;
            if (!ran) plan.slow.push_back(w);
        }
        if (!ran_any) return false;
        say_runs_on(rank);
        slow = ks::merge_ranges(std::move(plan.slow));
        note_path(lid, rank, idx_paths::Path::kMatrixWindows, "", path_chats);
        return true;
    }

    // Candidate layers: the dense scratch at the whole step's size before the first window, so no window frees the
    // scratch an earlier window's chain still reads. The dense check mode keeps today's way (no windows).
    bool windows_ready(::ge::DirectScalCard& dev, const MmeIndexerLayerPlan& lp, const int32_t* positions,
                       uint32_t r_real, uint32_t rank) {
        if (lp.use_cand == 0u) return true;
        if (cand_check::on()) return false;
        uint32_t s_d = 0u;
        if (cand_dense_refusal(lp, positions, positions == nullptr ? 0u : r_real, r_real, s_d) != nullptr) return true;
        return ensure_dense_scratch(dev, uint64_t(s_d) * lp.rows * sizeof(uint16_t), rank);
    }

    void say_runs_on(uint32_t rank) {
        if (logged_runs || rank != 0u) return;
        logged_runs = true;
        std::fprintf(stderr, "[INFO] key index idx_runs: on (key index of steps with rows of several chats in whole tile "
                             "windows of one chat, short runs alone on the slow score, rank 0)\n");
    }

};

// The CompactMoE route-wait hook of one backbone step (BANZ_DSV41_IDX_PREBUILD): at the first route wait of a layer,
// the next dense indexer layer's chain is built ahead; one try a layer, so a refused one is not retried.
template <class Indexer, class Dev>
inline std::function<void(int32_t)> make_idx_prebuild_hook(Indexer& mmc, Dev& dev,
                                                           const MmeIndexerPlanIndex& pi,
                                                           const std::array<uint32_t, 128>& active_slots,
                                                           uint32_t active_rows, const int32_t* row_slots,
                                                           size_t row_slots_count, const int32_t* positions,
                                                           size_t positions_count, uint32_t rank) {
    std::vector<int32_t> dense;
    for (const auto& [l, lp] : pi.layers) {
        if (lp.use_cand == 0u && l >= 0 && static_cast<size_t>(l) < active_slots.size()) dense.push_back(l);
    }
    std::sort(dense.begin(), dense.end());
    return [&mmc, &dev, &pi, active_slots, active_rows, row_slots, row_slots_count, positions, positions_count, rank,
            dense, tried = std::vector<int32_t>{}, last_lid = int32_t{-1}](int32_t lid) mutable {
        if (lid == last_lid) return;
        last_lid = lid;
        const int32_t l = next_prebuild_layer(dense, lid, [&tried](int32_t x) {
            return std::find(tried.begin(), tried.end(), x) != tried.end();
        });
        if (l < 0) return;
        tried.push_back(l);
        (void)mmc.prebuild_layer(dev, pi, l, active_slots[static_cast<size_t>(l)], active_rows, row_slots,
                                 row_slots_count, positions, positions_count, rank);
    };
}

// ============================================================================
// 5. Pure-CPU Reference Evaluators for 0-ULP Parity Proof
// ============================================================================

namespace mme_indexer_ref {

inline uint16_t f32_to_bf16_rhne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t ab = u & 0x7FFFFFFFu;
    if (ab > 0x7F800000u) return static_cast<uint16_t>((u | 0x00400000u) >> 16u);
    if (ab == 0x7F800000u) return static_cast<uint16_t>(u >> 16u);
    const uint32_t r = u + 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(r >> 16u);
}

using ::banz::core::scalar::bf16_to_f32;

inline float bf16_round_f32(float x) noexcept {
    return bf16_to_f32(f32_to_bf16_rhne(x));
}

// Exact reference matching `kernels/src/idx_score_bf16.c`.
inline void idx_score_bf16_cpu_ref(const uint16_t* q_bf16,      // [R, H, 128]
                                   const uint16_t* w_bf16,      // [R, H]
                                   const int32_t*  positions,   // [R]
                                   const int32_t*  block_tables,// [R, MB]
                                   const uint16_t* keys_pool,   // [N, B, 128]
                                   const int32_t*  cand,        // [R, MC] (nullable if use_cand==0)
                                   uint16_t*       scores_out,  // [R, S]
                                   uint32_t R, uint32_t H, uint32_t S,
                                   uint32_t B, uint32_t MB, uint32_t MC,
                                   uint32_t ratio, bool use_cand, float w_scale) {
    constexpr uint16_t kNegInfBf16 = 0xFF80u;
    for (uint32_t r = 0u; r < R; ++r) {
        const int32_t pos = positions[r];
        if (pos < 0) continue;
        const uint32_t C = static_cast<uint32_t>(pos + 1) / ratio;
        std::vector<float> weff(H);
        for (uint32_t h = 0u; h < H; ++h) {
            weff[h] = bf16_round_f32(bf16_to_f32(w_bf16[r * H + h]) * w_scale);
        }
        for (uint32_t t = 0u; t < S / 128u; ++t) {
            // Compute per-tile valid slot prefix `nv` matching `idx_tile_groups`.
            uint32_t nv = 0u;
            std::array<int32_t, 16> g_blk{}, g_row{};
            for (uint32_t g = 0u; g < 16u; ++g) {
                int32_t ci = -1;
                if (!use_cand) {
                    ci = static_cast<int32_t>(128u * t + 8u * g);
                } else {
                    const uint32_t cg = 16u * t + g;
                    if (cg < MC) {
                        const int32_t cb = cand[r * MC + cg];
                        ci = (cb < 0) ? -1 : 8 * cb;
                    }
                }
                const bool ok = (ci >= 0 && static_cast<uint32_t>(ci) < C &&
                                 static_cast<uint32_t>(ci) / B < MB);
                g_blk[g] = ok ? block_tables[r * MB + (static_cast<uint32_t>(ci) / B)] : 0;
                g_row[g] = ok ? static_cast<int32_t>(static_cast<uint32_t>(ci) % B) : 0;
                if (ok) {
                    const uint32_t rem = C - static_cast<uint32_t>(ci);
                    nv += (rem < 8u) ? rem : 8u;
                }
            }
            for (uint32_t s_loc = 0u; s_loc < 128u; ++s_loc) {
                const uint32_t s_glob = 128u * t + s_loc;
                if (s_loc >= nv) {
                    scores_out[r * S + s_glob] = kNegInfBf16;
                    continue;
                }
                const uint32_t g   = s_loc >> 3u;
                const uint32_t off = s_loc & 7u;
                const uint16_t* kptr = keys_pool + (static_cast<size_t>(g_blk[g]) * B +
                                                    static_cast<size_t>(g_row[g] + off)) * 128u;
                float acc = 0.0f;
                for (uint32_t h = 0u; h < H; ++h) {
                    const uint16_t* qptr = q_bf16 + (static_cast<size_t>(r) * H + h) * 128u;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        dot += bf16_to_f32(qptr[d]) * bf16_to_f32(kptr[d]);
                    }
                    const float d_bf = bf16_round_f32(dot);
                    const float relu = (d_bf > 0.0f) ? d_bf : 0.0f;
                    const float term = bf16_round_f32(relu * weff[h]);
                    acc += term;
                }
                scores_out[r * S + s_glob] = f32_to_bf16_rhne(acc);
            }
        }
    }
}

// Exact reference simulating our BF16 MME Indexer pipeline:
//   gather_k_bf16 -> BF16 MME GEMM (FP32 accum -> BF16 RHNE) -> idx_mme_reduce_bf16.
inline void mme_indexer_bf16_cpu_ref(const uint16_t* q_bf16,
                                     const uint16_t* w_bf16,
                                     const int32_t*  positions,
                                     const int32_t*  block_tables,
                                     const uint16_t* keys_pool,
                                     const int32_t*  cand,
                                     uint16_t*       scores_out,
                                     uint32_t R, uint32_t H, uint32_t S,
                                     uint32_t B, uint32_t N_blks, uint32_t MB, uint32_t MC,
                                     uint32_t ratio, bool use_cand, float w_scale,
                                     uint32_t r_tile, uint32_t s_tile, uint32_t bt_row) {
    constexpr uint16_t kNegInfBf16 = 0xFF80u;
    uint32_t s_valid_max = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        if (positions[r] >= 0) {
            const uint32_t C = static_cast<uint32_t>(positions[r] + 1) / ratio;
            if (C > s_valid_max) s_valid_max = C;
        }
    }
    std::vector<uint16_t> k_sram(size_t(s_tile) * 128u, 0u);
    std::vector<uint16_t> dots_sram(size_t(r_tile) * H * s_tile, 0u);

    for (uint32_t s_start = 0u; s_start < S; s_start += s_tile) {
        const uint32_t s_step = std::min(s_tile, S - s_start);
        // Step 1: `idx_k_gather_bf16` (Mode 0).
        std::fill(k_sram.begin(), k_sram.end(), uint16_t{0u});
        for (uint32_t j = 0u; j < s_step; ++j) {
            const uint32_t s = s_start + j;
            int32_t ci = static_cast<int32_t>(s);
            if (use_cand) {
                const uint32_t g = s >> 3u;
                if (g >= MC) {
                    ci = -1;
                } else {
                    const int32_t cb = cand[bt_row * MC + g];
                    ci = (cb < 0) ? -1 : (cb * 8 + static_cast<int32_t>(s & 7u));
                }
            }
            if (ci >= 0 && static_cast<uint32_t>(ci) < s_valid_max) {
                const uint32_t lb = static_cast<uint32_t>(ci) / B;
                const uint32_t bo = static_cast<uint32_t>(ci) % B;
                if (lb < MB) {
                    const int32_t pb = block_tables[bt_row * MB + lb];
                    if (pb >= 0 && static_cast<uint32_t>(pb) < N_blks) {
                        const uint16_t* src = keys_pool + (size_t(pb) * B + bo) * 128u;
                        std::memcpy(k_sram.data() + size_t(j) * 128u, src, 128u * sizeof(uint16_t));
                    }
                }
            }
        }

        // Step 2 + 3: per R-tile BF16 MME GEMM -> `idx_mme_reduce_bf16`.
        for (uint32_t r_start = 0u; r_start < R; r_start += r_tile) {
            const uint32_t r_step = std::min(r_tile, R - r_start);
            // MME GEMM [r_step * H, 128] x [s_step, 128]^T -> BF16 [r_step * H, s_step]
            for (uint32_t rl = 0u; rl < r_step; ++rl) {
                const uint32_t r = r_start + rl;
                for (uint32_t h = 0u; h < H; ++h) {
                    const uint16_t* qptr = q_bf16 + (size_t(r) * H + h) * 128u;
                    for (uint32_t j = 0u; j < s_step; ++j) {
                        const uint16_t* kptr = k_sram.data() + size_t(j) * 128u;
                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            dot += bf16_to_f32(qptr[d]) * bf16_to_f32(kptr[d]);
                        }
                        dots_sram[(size_t(rl) * H + h) * s_step + j] = f32_to_bf16_rhne(dot);
                    }
                }
            }
            // Epilogue `idx_mme_reduce_bf16`.
            for (uint32_t rl = 0u; rl < r_step; ++rl) {
                const uint32_t r = r_start + rl;
                const int32_t pv = positions[r];
                if (pv < 0) continue;
                const uint32_t C = static_cast<uint32_t>(pv + 1) / ratio;
                uint32_t row_valid_s = C;
                if (use_cand) {
                    row_valid_s = s_start;
                    const uint32_t cg_lo  = s_start >> 3u;
                    const uint32_t cg_end = (s_start + s_step) >> 3u;
                    const uint32_t hi_lim = std::min(MC, cg_end);
                    for (uint32_t cg = cg_lo; cg < hi_lim; ++cg) {
                        const int32_t cb = cand[r * MC + cg];
                        if (cb < 0 || static_cast<uint32_t>(cb * 8) >= C) break;
                        const uint32_t rem = C - static_cast<uint32_t>(cb * 8);
                        row_valid_s = (cg << 3u) + ((rem < 8u) ? rem : 8u);
                    }
                }
                std::vector<float> weff(H);
                for (uint32_t h = 0u; h < H; ++h) {
                    weff[h] = bf16_round_f32(bf16_to_f32(w_bf16[r * H + h]) * w_scale);
                }
                for (uint32_t j = 0u; j < s_step; ++j) {
                    const uint32_t s_glob = s_start + j;
                    if (s_glob >= row_valid_s) {
                        scores_out[r * S + s_glob] = kNegInfBf16;
                        continue;
                    }
                    float acc = 0.0f;
                    for (uint32_t h = 0u; h < H; ++h) {
                        const float d = bf16_to_f32(dots_sram[(size_t(rl) * H + h) * s_step + j]);
                        const float r_val = (d > 0.0f) ? d : 0.0f;
                        acc += bf16_round_f32(r_val * weff[h]);
                    }
                    scores_out[r * S + s_glob] = f32_to_bf16_rhne(acc);
                }
            }
        }
    }
}

} // namespace mme_indexer_ref

} // namespace banz::core::key_search
