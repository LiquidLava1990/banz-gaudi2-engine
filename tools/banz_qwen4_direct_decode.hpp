// SPDX-License-Identifier: Apache-2.0
#pragma once
// Native Unbroken-Chain Direct-SCAL Decode Engine for Qwen4-35B-A3B (Single-Card DP3, TP=1)
// (`tools/banz_qwen4_direct_decode.hpp`).
//
// Controls (opt-in; default OFF so existing serving & parity paths remain untouched):
//   - BANZ_QWEN4_DIRECT_DECODE          : Master opt-in ("0" default, "1" enables direct decode).
//   - BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS : Max decode row bucket eligible for direct decode
//                                         (default 32; clamped to [1 .. 32]).
//
// MME buckets: {1, 2, 4, 5, 6, 8, 16, 24, 32}. Stateful kernels use only the live prefix.
//
// Architecture (100% Real Qwen4-35B-A3B Hybrid GDN + SparseGQA + mHC + PLE + MoE):
//   1. ZERO Host Syncs Per Step (`host_breaks == 0` across all 40 layers + final LM head!):
//      - Because Qwen4-35B-A3B runs single-card DP3 (zero RoCE / zero cross-card collectives),
//        the entire forward pass — Embedding + 4-stream mHC repeat/norm + all 40 hybrid layers
//        (30 Gated DeltaNet recurrent layers + 10 SparseGQA full-attention layers + Layer-1 PLE
//        dilated conv1d/gate + 40 SwiGLU MoE FFNs + 80 HyperConnection blocks) + final HC pre-mix
//        + LM Head (`2048 -> 248320`) — compiles into ONE unbroken Hardware-SOB `PreparedChain`
//        with explicit 24-SOB dependencies (`kChainOpExplicitSobSlots`) and ZERO host breaks.
//   2. Pre-Compiled PCIe-Mapped Host-ECB Patched In-Place (`< 15 us` CPU prep for all 40 layers):
//      - Dynamic per-step inputs (`token_ids_va`, `ple_emb_va`, `positions_va`, `seq_lens_va`,
//        `slot_ids_va`, `gdn_cache_idx_va`, `gdn_has_init_va`, `logits_dst_va`, per-layer GDN
//        conv1d ping-pong VAs, and scalar SRFs `kv_pos`, `seq_len`, `ring_offset`, `ple_has_init`,
//        `gdn_conv_init`, `qsa_k_sparse`) are stamped with layer-aware sentinels during one-time
//        bucket init and patched in-place directly inside PCIe-mapped `host_shared` memory with
//        zero chain recompilation and zero PDMA ECB staging copies.
//   3. The live arena starts above persistent SRAM and streams expert weights from HBM.
//   4. Verification uses exact sequence-major blocks, with separate token and state strides.
//      Unsupported requests decline before submission. Execution errors must never be replayed.

#include "banz/core/chain/patch_tags.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/core/scalar.hpp"
#include "banz/core/chain/chain_backend.hpp"
#include "banz/core/chain/chain_engine.hpp"
#include "banz/core/chain/chain_ops.hpp"
#include "banz/core/chain/chain_queue.hpp"
#include "banz/core/chain/chain_stage.hpp"
#include "banz/core/chain/ecb_scan.hpp"
#include "banz/core/chain/host_ecb_arena.hpp"
#include "banz/core/chain/patch_apply.hpp"
#include "banz/core/chain/patched_chain.hpp"
#include "banz/core/chain/sram_arena.hpp"
#include "banz/core/chain/step_rows.hpp"
#include "banz/core/chain/synthetic_ecb.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/direct/bank.hpp"
#include "banz/core/chain_route.hpp"
#include "banz_qwen4_layers.hpp"
#include "banz_qwen4_planned_front.hpp"
#include "banz/core/part_launch.hpp"
#include "banz/decode_contract.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/qsa_pick_dump.hpp"
#include "banz/qwen4_gdn_w2_batched.hpp"
#include "banz/qwen4_idx_rule.hpp"
#include "banz/qwen4_slot_table.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace banz::qwen4 {

// ============================================================================
// 1. Constants, Env Controls & Real Qwen4-35B-A3B Topology
// ============================================================================

inline constexpr uint32_t kQwen4DirectNumLayers         = kLayerMix.size();
inline constexpr uint32_t kQwen4DirectPleLayerIdx       = 1u;
inline constexpr uint32_t kQwen4DirectMinRows           = 1u;
inline constexpr uint32_t kQwen4DirectDefaultMaxRows    = 32u;
inline constexpr uint32_t kQwen4DirectMaxRowsCap        = 32u;
inline constexpr uint32_t kQwen4DirectDefaultTpcCores   = 24u;
inline constexpr uint64_t kQwen4DirectSramAlignBytes    = 256ULL;
inline constexpr uint64_t kQwen4DirectSramReservedBot   = 256ULL * 1024ULL;        // 256 KiB SCAL guard
inline constexpr uint64_t kQwen4DirectMaxSramBytes      = 47ULL * 1024ULL * 1024ULL; // 47 MiB strict cap
inline constexpr uint64_t kQwen4DirectG2TotalSramBytes  = 50329600ULL;             // Live Gaudi 2 usable SRAM
inline constexpr uint32_t kQwen4DirectInvalidOffset     = 0xFFFFFFFFu;
inline constexpr uint16_t kQwen4DirectGlobalPatchLayer  = 0x3Fu;                   // 63 = global/non-layer tag

inline constexpr std::array<uint32_t, 10> kQwen4DirectSupportedBuckets = {
    1u, 2u, 4u, 5u, 6u, 8u, 12u, 16u, 24u, 32u
};

// Shared ABI constants for `banz_qwen4_spec_accept_i32.o` (versioned INT32 control/result blocks).
inline constexpr uint32_t kQwen4FusedSpecAbiVersion   = 2u;
inline constexpr uint32_t kQwen4FusedSpecMaxBlk       = 8u;
inline constexpr uint32_t kQwen4FusedSpecMaxBlkV2     = 16u;
inline constexpr uint32_t kQwen4FusedSpecCtrlWords    = 28u;
inline constexpr uint32_t kQwen4FusedSpecCtrlWordsV2  = 44u;
inline constexpr uint32_t kQwen4FusedSpecOutWords     = 16u;
inline constexpr uint32_t kQwen4FusedSpecCowOutWords  = 4u;

// A 4-row block is allowed only when the caller opts in (`BANZ_QWEN4_FUSED_NARROW=1`).
inline constexpr uint32_t kQwen4FusedSpecNarrowBlk = 4u;
inline constexpr bool is_qwen4_fused_spec_blk(uint32_t blk, bool narrow = false) noexcept {
    return blk == 8u || blk == 12u || blk == 16u || (narrow && blk == kQwen4FusedSpecNarrowBlk);
}
inline constexpr uint32_t kQwen4FusedSpecFlagEos     = 1u << 0u;
inline constexpr uint32_t kQwen4FusedSpecFlagBudget  = 1u << 1u;
inline constexpr int32_t  kQwen4FusedSpecStopNone    = 0;
inline constexpr int32_t  kQwen4FusedSpecStopEos     = 1;
inline constexpr int32_t  kQwen4FusedSpecStopBudget  = 2;
inline constexpr int32_t  kQwen4FusedSpecStopInvalid = 3;

inline constexpr uint64_t q4_align_up(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : ((v + align - 1ULL) & ~(align - 1ULL));
}

inline constexpr uint32_t q4_ceil_div(uint32_t a, uint32_t b) noexcept {
    return ::banz::core::scalar::ceil_div_or_0(a, b);
}

inline uint32_t q4_f32_bits(float v) noexcept { return ::banz::core::scalar::f32_bits(v); }

// Opt-in toggle: `BANZ_QWEN4_DIRECT_DECODE=1` (default OFF = "0").
inline bool qwen4_direct_decode_on() noexcept {
    return ::banz::core::sw::is_one("BANZ_QWEN4_DIRECT_DECODE");
}

// Max decode row bucket (`BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS`, default 32; clamped to [1..32]).
inline uint32_t qwen4_direct_decode_max_rows() noexcept {
    return ::banz::core::sw::clamped<uint32_t>("BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS", kQwen4DirectMinRows, kQwen4DirectMaxRowsCap,
                                               kQwen4DirectDefaultMaxRows, ::banz::core::sw::Num::Digit);
}

inline constexpr bool is_qwen4_direct_bucket(uint32_t rows,
                                             uint32_t max_rows = kQwen4DirectDefaultMaxRows) noexcept {
    if (rows == 0u || rows > max_rows) return false;
    for (uint32_t b : kQwen4DirectSupportedBuckets) {
        if (b == rows) return true;
    }
    return false;
}

// The bridge coalesces input lines. Keep short tails on the per-slot path
// until packed continuation state has been validated against serial prefill.
inline bool serial_prefill_tail(bool enabled, size_t length, size_t offset, size_t limit) {
    return enabled && offset < length && length - offset <= std::clamp<size_t>(limit, 8, 1024);
}

// BANZ_QWEN4_STEP_ROUTE: the graph spec the core chain route (banz/core/chain_route.hpp) plans over
// (Qwen4DirectConfig::step_route_spec);
// unset or empty: no route, every chain built as before.
inline std::string qwen4_step_route_env() {
    const char* v = std::getenv("BANZ_QWEN4_STEP_ROUTE");
    return v != nullptr ? std::string(v) : std::string();
}

struct Qwen4DirectConfig {
    bool     enabled                 = false;
    uint32_t max_rows                = kQwen4DirectDefaultMaxRows;
    bool     use_hc_pre_mix_t1_fp8   = true;  // R=1 24-TPC FP8 HC pre-mix when weights+kernel present
    bool     use_qsa_sparse_idx      = false; // Optional in-chain 4-mode QSA sparse indexer for long ctx
    bool     use_fused_qsa_qkv       = true;  // Use contiguous [9216, 2048] Q+K+V MME when present
    bool     int4_kv_swizzled        = true;  // Pre-swizzled split-halves symmetric g256 INT4 KV
    bool     use_host_ecb            = true;  // Patch PCIe-mapped Host-ECB in place (< 15 us)
    double   chain_timeout_ms        = 5000.0;
    bool use_hc_pre_mix_t8 = false;  // Different reduction order changed greedy output in the card 4 trial.
    bool dedup_moe = true;
    bool async_d2 = true;
    bool p3_grp_moe = false;         // Opt-in Phase 3 SLM-grouped MoE C2 kernels (`BANZ_QWEN4_P3_GRP_MOE=1`)
    uint32_t p3_grp_moe_max_grp = 4u; // 4 (`grp_c2_fp8`) or 2 (`grp2_c2_fp8`) via `BANZ_QWEN4_P3_GRP_MOE_MAX_GRP`
    bool p3_gdn_tile4_cow = false;   // Opt-in Phase 3 Tile4 GDN with CoW+SPLIT_HV (`BANZ_QWEN4_P3_GDN_TILE4_COW=1`)
    bool fused_spec = false;         // Opt-in 1-doorbell fused verify+accept+commit+5L-DF2 (`BANZ_QWEN4_DD_FUSED_SPEC=1`)
    bool fused_spec_narrow = false;  // Also allow the 4-row fused block (`BANZ_QWEN4_FUSED_NARROW=1`)
    // Step 8: the graph spec of the Qwen4 step route (each bucket's chain through StepExecutor), empty for none.
    std::string step_route_spec = qwen4_step_route_env();
    // The graph spec the MoE front is planned from (banz_qwen4_planned_front.hpp); empty: the hand written launches.
    std::string     planned_moe_front_spec = qwen4_planned_moe_front_env();
    Qwen4FrontJobs* moe_front_jobs         = nullptr;  // the bucket's planned jobs, set while its chain is built
    // Q1 All-FP8 Dense MME path (set from runner when `dense_fp8_loaded && levers.dense_fp8_mme`):
    bool dense_fp8_mme         = false;
    bool dense_fp8_per_channel = false;
    // Q2 Op-Diet Rows 1..5 (master `BANZ_QWEN4_DD_OP_DIET=1|0x1f|0x7f|0xff`, or per-row flags):
    bool op_diet_row1      = false; // bit0: Fused embed + repeat4 + Layer-0 norm (-2 ops)
    bool op_diet_row2      = false; // bit1: Fused QSA Q/K norm+RoPE + KV INT4 scatter + folded SplitKV gate (-40 ops)
    bool op_diet_row3      = false; // bit2: Fused MLP router top-8 + shared SwiGLU [+ mixed FP8 quant] (-80 / -40 ops)
    bool op_diet_row4      = false; // bit3: Packed 512-col DF2 context K/V projection (-5 ops)
    bool op_diet_row5      = false; // bit4: Joined PLE K/V + dual input norms + fuse_add+L1 norm (-3 ops)
    // Wave-2A Op-Diet + GDN upgrades (bits 5..7 of `BANZ_QWEN4_DD_OP_DIET` or dedicated env vars):
    bool op_diet_df2_w2    = false; // bit5: DF2 draft packed QKV (-10 MME) + 2D split top-k (-20 TPC) + L4 fused norm+f8 (-1 TPC)
    bool op_diet_short_qsa = false; // bit6: Short-ctx (kv<=1024) 1-pass gated QSA skipping Mode-1 LSE (-10 TPC ops)
    bool op_diet_hc_tap    = false; // bit7: Fused tap dual-store in hc_mean_tap (-5 TPC ops)
    bool gdn_tile4_w2      = true;  // Hoisted tile_k/tile_q K<=8 GDN megakernel (`BANZ_QWEN4_DD_GDN_W2=0|1`, default 1)
    bool gdn_w2_batched    = false; // [speed4 engine] BANZ_QWEN4_GDN_W2_BATCHED=1: batched verify uses w2 when each chat has <= 8 rows
    bool gdn_split_v2      = false; // Opt-in 64-block SPLIT_V2 GDN + hc_pre_fused normsig (`BANZ_QWEN4_DD_GDN_SPLIT_V2=1`)
    // Q3 Balanced TPC MoE Down (`reg2_t8`) + MME B2B EB=0 elision with exact VA footprints:
    bool reg2_down     = false; // `BANZ_QWEN4_DD_REG2_DOWN=1` (0-ULP register-only 2-token reuse down)
    bool mme_b2b_no_eb = false; // `BANZ_QWEN4_DD_MME_B2B_NO_EB=1` (multi-predecessor WAR-checked EB=0)
    // Wave-2B/3 Rescaled-FP8 MME MoE (`kWaveMmeOp9`) inside DirectDecode unbroken chain (`BANZ_QWEN4_DD_OP9_MOE=1`):
    bool     op9_moe            = false;
    uint32_t op9_moe_min_rows   = 16u;  // `BANZ_QWEN4_DD_OP9_MIN_ROWS` (default 16; override 8/12 for A/B)
    bool     op9_fused_epilogue = true; // `BANZ_QWEN4_DD_OP9_FUSED_EPI` (Wave-3: -79 TPC ops via op9_epilogue)

    static Qwen4DirectConfig from_env() noexcept {
        Qwen4DirectConfig c{};
        c.enabled  = qwen4_direct_decode_on();
        c.max_rows = qwen4_direct_decode_max_rows();
        const auto flag = [](const char* value, bool fallback) {
            if (!value || !value[0]) return fallback;
            if (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 ||
                std::strcmp(value, "false") == 0) return false;
            if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0 ||
                std::strcmp(value, "true") == 0) return true;
            return fallback;
        };
        c.use_hc_pre_mix_t8 = flag(std::getenv("BANZ_QWEN4_DD_PREMIX_T8"), false);
        c.dedup_moe = flag(std::getenv("BANZ_QWEN4_DD_DEDUP_MOE"), true);
        c.async_d2 = flag(std::getenv("BANZ_QWEN4_DD_ASYNC_D2"), true);
        c.p3_grp_moe = flag(std::getenv("BANZ_QWEN4_P3_GRP_MOE"), false);
        if (const char* mg = std::getenv("BANZ_QWEN4_P3_GRP_MOE_MAX_GRP"); mg && mg[0] == '2' && mg[1] == '\0') {
            c.p3_grp_moe_max_grp = 2u;
        }
        c.p3_gdn_tile4_cow = flag(std::getenv("BANZ_QWEN4_P3_GDN_TILE4_COW"), false);
        c.fused_spec = flag(std::getenv("BANZ_QWEN4_DD_FUSED_SPEC"), false);
        // The width choice by kept tokens (`BANZ_QWEN4_WIDTH_ADAPT=1`) needs the 4-row block too.
        c.fused_spec_narrow = c.fused_spec && (flag(std::getenv("BANZ_QWEN4_FUSED_NARROW"), false) ||
                                               flag(std::getenv("BANZ_QWEN4_WIDTH_ADAPT"), false));
        // Support decimal (`1`, `31`, `255`), hex (`0x1f`, `0x7f`, `0xff`), or `all`!
        // `1` enables Wave-1 rows 1..5 (`0x1f`); `2` or `all` enables Wave-1 + Wave-2A (`0xff`).
        uint32_t diet_mask = 0u;
        if (const char* dv = std::getenv("BANZ_QWEN4_DD_OP_DIET"); dv && dv[0]) {
            if (std::strcmp(dv, "all") == 0 || std::strcmp(dv, "2") == 0) {
                diet_mask = 0xFFu;
            } else if (std::strcmp(dv, "1") == 0 || std::strcmp(dv, "on") == 0 || std::strcmp(dv, "true") == 0) {
                diet_mask = 0x1Fu;
            } else {
                char* endp = nullptr;
                const unsigned long parsed = std::strtoul(dv, &endp, 0);
                if (endp && endp != dv) diet_mask = static_cast<uint32_t>(parsed);
            }
        }
        c.op_diet_row1      = flag(std::getenv("BANZ_QWEN4_DD_ROW1"),      (diet_mask & 0x01u) != 0u);
        c.op_diet_row2      = flag(std::getenv("BANZ_QWEN4_DD_ROW2"),      (diet_mask & 0x02u) != 0u);
        c.op_diet_row3      = flag(std::getenv("BANZ_QWEN4_DD_ROW3"),      (diet_mask & 0x04u) != 0u);
        c.op_diet_row4      = flag(std::getenv("BANZ_QWEN4_DD_ROW4"),      (diet_mask & 0x08u) != 0u);
        c.op_diet_row5      = flag(std::getenv("BANZ_QWEN4_DD_ROW5"),      (diet_mask & 0x10u) != 0u);
        c.op_diet_df2_w2    = flag(std::getenv("BANZ_QWEN4_DD_DF2_W2"),    (diet_mask & 0x20u) != 0u);
        c.op_diet_short_qsa = flag(std::getenv("BANZ_QWEN4_DD_SHORT_QSA"), (diet_mask & 0x40u) != 0u);
        c.op_diet_hc_tap    = flag(std::getenv("BANZ_QWEN4_DD_HC_TAP"),    (diet_mask & 0x80u) != 0u);
        c.gdn_tile4_w2      = flag(std::getenv("BANZ_QWEN4_DD_GDN_W2"),    true);
        c.gdn_w2_batched    = flag(std::getenv(kGdnW2BatchedEnv), false);
        c.gdn_split_v2      = flag(std::getenv("BANZ_QWEN4_DD_GDN_SPLIT_V2"), false);
        c.reg2_down     = flag(std::getenv("BANZ_QWEN4_DD_REG2_DOWN"), false);
        c.mme_b2b_no_eb = flag(std::getenv("BANZ_QWEN4_DD_MME_B2B_NO_EB"), false);
        c.op9_moe       = flag(std::getenv("BANZ_QWEN4_DD_OP9_MOE"), false);
        c.op9_fused_epilogue = flag(std::getenv("BANZ_QWEN4_DD_OP9_FUSED_EPI"), true);
        if (const char* mr = std::getenv("BANZ_QWEN4_DD_OP9_MIN_ROWS"); mr && mr[0] >= '0' && mr[0] <= '9') {
            char* ep = nullptr;
            const unsigned long parsed = std::strtoul(mr, &ep, 10);
            if (ep != mr && *ep == '\0' && parsed >= 1ul && parsed <= kQwen4DirectMaxRowsCap) {
                c.op9_moe_min_rows = static_cast<uint32_t>(parsed);
            }
        }
        return c;
    }
};

// Authoritative Qwen4-35B-A3B dimensions (single-card DP3 TP=1, matching `models/qwen4_35b_a3b.json`).
struct Qwen4DirectDims {
    uint32_t num_layers           = kQwen4DirectNumLayers;
    uint32_t hidden_size          = 2048u;
    uint32_t hc_mult              = 4u;
    uint32_t hidden4              = 8192u;   // hc_mult * hidden_size
    uint32_t hc_lowrank           = 256u;
    uint32_t vocab_size           = 248320u;
    uint32_t max_seq              = 524288u;
    uint32_t max_batch            = kQwen4DirectMaxRowsCap;

    // Recurrent Gated DeltaNet (GDN) dimensions (30 layers)
    uint32_t gdn_qk_heads         = 16u;
    uint32_t gdn_v_heads          = 32u;
    uint32_t gdn_head_dim         = 128u;
    uint32_t gdn_val_head_dim     = 128u;
    uint32_t gdn_conv_kernel      = 4u;
    uint32_t gdn_qkv_dim          = 8192u;   // 16*128 + 16*128 + 32*128
    uint32_t gdn_qkvz_dim         = 12288u;  // qkv_dim + 32*128
    uint32_t gdn_ab_dim           = 64u;     // 2 * 32
    uint32_t gdn_out_dim          = 4096u;   // 32 * 128
    uint32_t gdn_ssm_total_slots  = 0u;      // 0 -> max_batch (override with gdn_total_ssm_slots() when CoW active)
    uint32_t cow_stride = 0u;
    uint32_t conv_cow_slots = 0u;
    uint32_t gdn_conv_total_slots = 0u;      // 0 -> max_batch (override with conv pool slots when O(1) CoW active)

    // Sparse GQA (QSA) full-attention dimensions (10 layers)
    uint32_t qsa_q_heads          = 16u;
    uint32_t qsa_kv_heads         = 2u;
    uint32_t qsa_head_dim         = 256u;
    uint32_t qsa_rotary_dim       = 64u;
    uint32_t qsa_qg_dim           = 8192u;   // 16 * 256 * 2 (interleaved [Q_h, gate_h])
    uint32_t qsa_q_dim            = 4096u;   // 16 * 256
    uint32_t qsa_kv_dim           = 512u;    // 2 * 256
    uint32_t qsa_idx_heads        = 4u;
    uint32_t qsa_idx_kv_heads     = 1u;
    uint32_t qsa_idx_head_dim     = 128u;
    uint32_t qsa_idx_qk_dim       = 640u;    // (4 + 1) * 128
    uint32_t qsa_idx_kpool        = 4u;
    uint32_t qsa_idx_topk         = 2048u;
    uint32_t qsa_idx_tail_pools   = 16u;
    uint32_t qsa_idx_work_rows    = 0u;      // 0 -> max_batch (override with idx_arena.max_work_rows for verify)
    bool     qsa_idx_rule         = false;   // BANZ_QWEN4_IDX_RULE: index keys, queries and picks by the model's rule
    bool     kv_row_table         = false;   // BANZ_QWEN4_BDF2_LONG=<n>any: checked steps of several chats may sit in any slots
    uint64_t qsa_idx_dump_va      = 0ULL;    // BANZ_QSA_PICK_DUMP: keeps each QSA layer's projection and pick table of a step
    uint32_t qsa_idx_ring_lanes() const noexcept { return qsa_idx_rule ? idx_rule::kRing : qsa_idx_kpool; }
    uint32_t qsa_idx_table_width() const noexcept { return qsa_idx_rule ? idx_rule::table_width(qsa_idx_topk) : qsa_idx_topk; }

    // Layer-1 PLE / Engram dimensions
    uint32_t ple_layer_idx        = kQwen4DirectPleLayerIdx;
    uint32_t ple_conv_kernel      = 4u;
    uint32_t ple_conv_slots       = 9u;      // d=3 dilated causal conv1d ring

    // MoE FFN dimensions (all 40 layers)
    uint32_t moe_num_experts      = 256u;
    uint32_t moe_topk             = 8u;
    uint32_t moe_inter            = 512u;
    uint32_t shared_inter         = 512u;

    // Scalar numerical constants
    float    rms_norm_eps         = 1.0e-6f;
    float    gemma_w_off          = 1.0f;    // Qwen4 GemmaRMSNorm (gamma + 1.0f)
    float    hc_silu_scale        = 0.25f;
    float    hc_mean_scale        = 0.25f;
    float    hc_inj_scale         = 0.25f;
    float    qsa_softmax_scale    = 0.0625f; // 1 / sqrt(256)
    float    gdn_q_scale          = 0.08838834764831845f; // 1 / sqrt(128)
    float    swiglu_limit         = 0.0f;    // Unclamped SwiGLU on Qwen4
    float    routed_scale         = 1.0f;

    constexpr uint64_t moe_w13_expert_bytes() const noexcept {
        return static_cast<uint64_t>(2u * moe_inter) * static_cast<uint64_t>(hidden_size); // 2.0 MiB
    }
    constexpr uint64_t moe_w2_expert_bytes() const noexcept {
        return static_cast<uint64_t>(hidden_size) * static_cast<uint64_t>(moe_inter);      // 1.0 MiB
    }
    constexpr uint64_t gdn_state_slot_bytes() const noexcept {
        return static_cast<uint64_t>(gdn_head_dim) * static_cast<uint64_t>(gdn_val_head_dim) *
               static_cast<uint64_t>(gdn_v_heads) * sizeof(float);                         // 2.0 MiB
    }
};

// The rows of one decode step the engine builds a chain for, by the rule its request gate (can_handle_request) always
// had: 1 to max_rows rows (and the 32 row cap), a whole number of chats of tokens_per_sequence. A step that drafts
// (tokens_per_sequence above 1) takes its exact width, chats x tokens a chat, which the runner builds on demand (12,
// 20, 24 and 28 rows at 4 tokens); a plain step (one token a chat) takes a bucket of the prewarm list, the padded
// width the runner picks (is_qwen4_direct_bucket). The chat limit counts the real chats of the step, its live rows
// (`active_rows`) over the tokens a chat, at most max_batch: not the rows of a bucket, since the engine builds every
// bucket of the prewarm list at init (active_rows 0: no chat writes in it yet) and pads fewer chats into it.
inline bool is_qwen4_decode_width(uint32_t rows, uint32_t tokens_per_sequence, uint32_t active_rows,
                                  const Qwen4DirectConfig& cfg, const Qwen4DirectDims& dims) noexcept {
    if (rows == 0u || rows > cfg.max_rows || rows > kQwen4DirectMaxRowsCap || tokens_per_sequence == 0u ||
        rows % tokens_per_sequence != 0u) {
        return false;
    }
    const bool chats_fit = active_rows / tokens_per_sequence <= dims.max_batch && tokens_per_sequence <= dims.max_seq &&
                           uint64_t(dims.max_batch) * dims.max_seq <= uint64_t(std::numeric_limits<int32_t>::max());
    return chats_fit && (tokens_per_sequence > 1u || is_qwen4_direct_bucket(rows, cfg.max_rows));
}

// Qwen4-35B-A3B exact hybrid layer schedule (`models/qwen4_35b_a3b.json`).
struct Qwen4Topology {
    static constexpr bool is_ple_layer(uint32_t layer) noexcept {
        return layer == kQwen4DirectPleLayerIdx; // Layer 1
    }
    static constexpr bool can_fuse_next_norm(uint32_t layer) noexcept {
        // At layer 0, Layer-1 PLE modifies `h` before Layer-1 `attn_hc.hc_norm`.
        return (layer + 1u) != kQwen4DirectPleLayerIdx;
    }
    // Optimal 24-TPC split count for `banz_qwen4_splitkv_int4_bf16` (`H_kv = 2`).
    static constexpr uint32_t choose_splitkv_splits(uint32_t rows) noexcept {
        if (rows <= 1u) return 12u; // 2 * 12 * 1 = 24 TPCs
        if (rows <= 2u) return 6u;  // 2 * 6 * 2  = 24 TPCs
        return rows <= 8u ? 3u : 1u;
    }
};

// TPC tensor descriptors: the core set (banz/core/chain/tpc_tensor.hpp); 3d keeps the fixed last dim encoding until this
// chain's hash reference is refreshed with the one form.
using ::banz::core::chain::tpc_tensor_1d;
using ::banz::core::chain::tpc_tensor_2d;
using ::banz::core::chain::tpc_tensor_2d_strided;
using ::banz::core::chain::tpc_tensor_3d_fixed_last;

// ============================================================================
// 3. Strictly Validated <= 47 MiB Gaudi 2 SRAM Residency Layout
// ============================================================================

using ::banz::core::SramArenaBuilder;
using ::banz::core::SramRegion;

// Complete pairwise non-overlapping Qwen4-35B-A3B SRAM residency layout for decode bucket R:
//   - Core 4-stream mHC residual + norm + FP8 + HC scratch (~0.18 MiB @ R=1, ~2.15 MiB @ R=32)
//   - GDN recurrent scratch + double-buffered active state tiles (~4.14 MiB @ R=1, ~6.50 MiB @ R=32)
//   - QSA SparseGQA attention + Split-KV + sparse indexer tiles (~0.25 MiB @ R=1, ~1.96 MiB @ R=32)
//   - Layer-1 PLE dilated conv1d/gate scratch (~0.10 MiB @ R=1, ~2.63 MiB @ R=32)
//   - MoE activations + double-buffered 4-expert weight staging banks (24.0 MiB + ~1.56 MiB @ R=32)
//   - Grand total: ~28.8 MiB @ R=1, ~38.8 MiB @ R=32 (strictly <= 47.0 MiB across ALL buckets!).
struct Qwen4DirectSramLayout {
    static constexpr uint32_t kMoeBankExperts = 4u; // 4 experts/bank: w13=8 MiB x2, w2=4 MiB x2

    uint64_t base          = 0ULL;
    uint64_t total_bytes   = 0ULL;
    uint32_t rows          = 0u;
    uint32_t qsa_splits    = 1u;

    // 4-stream mHC residual & norm activations
    uint64_t h_res          = 0ULL; // [4*H, R] BF16
    uint64_t h_norm         = 0ULL; // [4*H, R] BF16
    uint64_t h_norm_f8      = 0ULL; // [4*H, R] FP8_143 (Q1 dense FP8 w_down input)
    uint64_t h_norm_sc      = 0ULL; // [R]      FP32
    uint64_t hc_dn          = 0ULL; // [256, R] BF16
    uint64_t hc_dn_f8       = 0ULL; // [256, R] FP8_143
    uint64_t hc_dn_sc       = 0ULL; // [R]      FP32
    uint64_t hc_up          = 0ULL; // [4*H, R] BF16
    uint64_t hc_inj         = 0ULL; // [4, R]   BF16
    uint64_t hc_part_dn     = 0ULL; // [256, 24] FP32 (R=1 24-TPC FP8 HC pre-mix)
    uint64_t hc_part_inj    = 0ULL; // [4, 24]   FP32
    uint64_t mixed          = 0ULL; // [H, R]   BF16
    uint64_t mixed_f8       = 0ULL; // [H, R]   FP8_143
    uint64_t mixed_sc       = 0ULL; // [R]      FP32
    uint64_t sub_out        = 0ULL; // [H, R]   BF16
    uint64_t mega_ss_part   = 0ULL; // [32, R]  FP32
    uint64_t mega_amax_part = 0ULL; // [32, R]  FP32

    // GDN recurrent scratch + double-buffered active state tiles
    uint64_t gdn_qkvz       = 0ULL; // [12288, R] BF16
    uint64_t gdn_ab         = 0ULL; // [64, R]    BF16
    uint64_t gdn_out        = 0ULL; // [4096, R]  BF16
    uint64_t gdn_out_f8     = 0ULL; // [4096, R]  FP8_143 (Q1 dense FP8 gdn_out / qsa_o input)
    uint64_t gdn_out_sc     = 0ULL; // [R]        FP32
    uint64_t gdn_conv_ping  = 0ULL; // [8192, 3, R] BF16
    uint64_t gdn_state_tile[2] = {0ULL, 0ULL}; // 2 x [128, 128, 32] FP32 (2 x 2.0 MiB)

    // QSA / GQA full-attention scratch
    uint64_t qsa_qg         = 0ULL; // [8192, R] BF16 (interleaved Q + sigmoid gate)
    uint64_t qsa_q          = 0ULL; // [4096, R] BF16 (normed + RoPE Q)
    uint64_t qsa_k          = 0ULL; // [512, R]  BF16
    uint64_t qsa_v          = 0ULL; // [512, R]  BF16
    uint64_t qsa_attn_out   = 0ULL; // [4096, R] BF16
    uint64_t qsa_out_part   = 0ULL; // [256, S, 16, R] FP32
    uint64_t qsa_m_part     = 0ULL; // [S, 16, R] FP32
    uint64_t qsa_l_part     = 0ULL; // [S, 16, R] FP32
    uint64_t qsa_idx_qk     = 0ULL; // [640, R]  BF16
    uint64_t qsa_idx_q_norm = 0ULL; // [128, 4, R] BF16
    uint64_t qsa_idx_table  = 0ULL; // [2048 or, by the model's rule, 2112, R] INT32
    uint64_t qsa_idx_seen   = 0ULL; // [R] INT32, only by the model's rule

    // Layer-1 PLE scratch
    uint64_t ple_k          = 0ULL; // [8192, R] BF16
    uint64_t ple_v          = 0ULL; // [2048, R] BF16
    uint64_t ple_qn         = 0ULL; // [8192, R] BF16
    uint64_t ple_gv         = 0ULL; // [8192, R] BF16
    uint64_t ple_gvn        = 0ULL; // [8192, R] BF16
    uint64_t ple_conv       = 0ULL; // [8192, R] BF16

    // MoE FFN activation scratch + double-buffered weight staging tiles
    uint64_t router_logits  = 0ULL; // [256, R] BF16
    uint64_t topk_ids       = 0ULL; // [8, R]   INT32
    uint64_t topk_weights   = 0ULL; // [8, R]   FP32
    uint64_t expert_hist    = 0ULL; // [256]    INT32
    uint64_t sh_gu_out      = 0ULL; // [1024, R] BF16
    uint64_t sh_act_bf16    = 0ULL; // [512, R]  BF16 (feeds BF16 mb.sh_down MME)
    uint64_t sh_act_f8      = 0ULL; // [512, R]  FP8_143 (Q1 dense FP8 sh_down input)
    uint64_t sh_act_sc      = 0ULL; // [R]       FP32
    uint64_t sh_out         = 0ULL; // [2048, R] BF16
    uint64_t routed_mid_f8[2] = {0ULL, 0ULL}; // 2 x [512, 8*R] FP8_143
    uint64_t routed_mid_sc[2] = {0ULL, 0ULL}; // 2 x [8*R]      FP32
    uint64_t routed_mid_f32   = 0ULL;         // [512, 8*R]     FP32 (Wave-4 half-tile dedup GU -> Down)
    uint64_t routed_mid_hmax  = 0ULL;         // [2, 8*R]       FP32 (Wave-4 per-half-tile absmax)
    uint64_t routed_dn_out  = 0ULL; // [2048, 8*R] BF16 (per-route down output)
    uint64_t moe_w13_bank[2] = {0ULL, 0ULL}; // 2 x (4 * 2 MiB = 8 MiB) FP8_143
    uint64_t moe_w2_bank[2]  = {0ULL, 0ULL}; // 2 x (4 * 1 MiB = 4 MiB) FP8_143

    std::vector<SramRegion> regions;

    bool validate(std::string* err = nullptr) const {
        if (rows == 0u || total_bytes == 0ULL || total_bytes > kQwen4DirectMaxSramBytes) {
            if (err != nullptr) *err = "Qwen4DirectSramLayout empty or exceeds 47 MiB cap";
            return false;
        }
        if ((base & (kQwen4DirectSramAlignBytes - 1ULL)) != 0ULL) {
            if (err != nullptr) *err = "Qwen4DirectSramLayout base is not 256B-aligned";
            return false;
        }
        for (size_t i = 0u; i < regions.size(); ++i) {
            const SramRegion& a = regions[i];
            if (a.bytes == 0ULL || (a.addr & (kQwen4DirectSramAlignBytes - 1ULL)) != 0ULL) {
                if (err != nullptr) *err = std::string("Unaligned/empty region: ") + a.name;
                return false;
            }
            if (a.addr < base || a.addr + a.bytes > base + total_bytes) {
                if (err != nullptr) *err = std::string("Region out of bounds: ") + a.name;
                return false;
            }
            for (size_t j = i + 1u; j < regions.size(); ++j) {
                const SramRegion& b = regions[j];
                if (a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes) {
                    if (err != nullptr) {
                        *err = std::string("Overlapping regions: ") + a.name + " vs " + b.name;
                    }
                    return false;
                }
            }
        }
        return true;
    }

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t rows,
                      const Qwen4DirectDims& d,
                      Qwen4DirectSramLayout& out,
                      std::string* err = nullptr,
                      uint64_t first_free = 0ULL,
                      bool reserve_staging = true) {
        if (rows == 0u || rows > kQwen4DirectMaxRowsCap) {
            if (err != nullptr) *err = "Qwen4DirectSramLayout invalid row bucket";
            return false;
        }
        if (sram_total_bytes <= kQwen4DirectSramReservedBot) {
            if (err != nullptr) *err = "SRAM window too small for bottom guard";
            return false;
        }
        const uint64_t offset = std::max<uint64_t>(kQwen4DirectSramReservedBot,
            first_free > sram_base ? first_free - sram_base : 0ULL);
        if (offset >= sram_total_bytes || (offset & (kQwen4DirectSramAlignBytes - 1u))) {
            if (err) *err = "Invalid scratch start after persistent SRAM allocations";
            return false;
        }
        const uint64_t usable_base = sram_base + offset;
        const uint64_t budget = std::min<uint64_t>(sram_total_bytes - offset, kQwen4DirectMaxSramBytes);
        SramArenaBuilder ab(usable_base, budget);

        const uint64_t R     = static_cast<uint64_t>(rows);
        const uint64_t S     = static_cast<uint64_t>(Qwen4Topology::choose_splitkv_splits(rows));
        const uint64_t routes = R * static_cast<uint64_t>(d.moe_topk);

        Qwen4DirectSramLayout s{};
        s.base       = ab.base();
        s.rows       = rows;
        s.qsa_splits = static_cast<uint32_t>(S);

        // 1. Core 4-stream mHC residual & norm activations
        s.h_res          = ab.alloc("h_res", R * d.hidden4 * 2ULL);
        s.h_norm         = ab.alloc("h_norm", R * d.hidden4 * 2ULL);
        s.h_norm_f8      = ab.alloc("h_norm_f8", R * d.hidden4 * 1ULL);
        s.h_norm_sc      = ab.alloc("h_norm_sc", R * 4ULL);
        s.hc_dn          = ab.alloc("hc_dn", R * (d.hc_lowrank + d.hc_mult) * 2ULL);
        s.hc_dn_f8       = ab.alloc("hc_dn_f8", R * d.hc_lowrank * 1ULL);
        s.hc_dn_sc       = ab.alloc("hc_dn_sc", R * 4ULL);
        s.hc_up          = ab.alloc("hc_up", R * d.hidden4 * 2ULL);
        s.hc_inj         = ab.alloc("hc_inj", R * d.hc_mult * 2ULL);
        s.hc_part_dn     = ab.alloc("hc_part_dn", static_cast<uint64_t>(d.hc_lowrank) * 24ULL * 4ULL);
        s.hc_part_inj    = ab.alloc("hc_part_inj", static_cast<uint64_t>(d.hc_mult) * 24ULL * 4ULL);
        s.mixed          = ab.alloc("mixed", R * d.hidden_size * 2ULL);
        s.mixed_f8       = ab.alloc("mixed_f8", R * d.hidden_size * 1ULL);
        s.mixed_sc       = ab.alloc("mixed_sc", R * 4ULL);
        s.sub_out        = ab.alloc("sub_out", R * d.hidden_size * 2ULL);
        s.mega_ss_part   = ab.alloc("mega_ss_part", R * 32ULL * 4ULL);
        s.mega_amax_part = ab.alloc("mega_amax_part", R * 32ULL * 4ULL);

        // 2. GDN recurrent scratch + double-buffered active state tiles
        s.gdn_qkvz          = ab.alloc("gdn_qkvz", R * (d.gdn_qkvz_dim + d.gdn_ab_dim) * 2ULL);
        s.gdn_ab            = ab.alloc("gdn_ab", R * d.gdn_ab_dim * 2ULL);
        s.gdn_out           = ab.alloc("gdn_out", R * d.gdn_out_dim * 2ULL);
        s.gdn_out_f8        = ab.alloc("gdn_out_f8", R * d.gdn_out_dim * 1ULL);
        s.gdn_out_sc        = ab.alloc("gdn_out_sc", R * 4ULL);
        if (reserve_staging) {
            s.gdn_conv_ping     = ab.alloc("gdn_conv_ping", R * d.gdn_qkv_dim * 3ULL * 2ULL);
            s.gdn_state_tile[0] = ab.alloc("gdn_state_tile_0", d.gdn_state_slot_bytes());
            s.gdn_state_tile[1] = ab.alloc("gdn_state_tile_1", d.gdn_state_slot_bytes());
        }

        // 3. QSA / GQA full-attention scratch
        s.qsa_qg         = ab.alloc("qsa_qg", R * d.qsa_qg_dim * 2ULL);
        s.qsa_q          = ab.alloc("qsa_q", R * d.qsa_q_dim * 2ULL);
        s.qsa_k          = ab.alloc("qsa_k", R * d.qsa_kv_dim * 2ULL);
        s.qsa_v          = ab.alloc("qsa_v", R * d.qsa_kv_dim * 2ULL);
        s.qsa_attn_out   = ab.alloc("qsa_attn_out", R * d.qsa_q_dim * 2ULL);
        s.qsa_out_part   = ab.alloc("qsa_out_part", R * d.qsa_q_heads * S * d.qsa_head_dim * 4ULL);
        s.qsa_m_part     = ab.alloc("qsa_m_part", R * d.qsa_q_heads * S * 4ULL);
        s.qsa_l_part     = ab.alloc("qsa_l_part", R * d.qsa_q_heads * S * 4ULL);
        s.qsa_idx_qk     = ab.alloc("qsa_idx_qk", R * d.qsa_idx_qk_dim * 2ULL);
        s.qsa_idx_q_norm = ab.alloc("qsa_idx_q_norm", R * d.qsa_idx_heads * d.qsa_idx_head_dim * 2ULL);
        s.qsa_idx_table  = ab.alloc("qsa_idx_table", R * d.qsa_idx_table_width() * 4ULL);
        if (d.qsa_idx_rule) s.qsa_idx_seen = ab.alloc("qsa_idx_seen", R * 4ULL);

        // 4. Layer-1 PLE scratch
        s.ple_k    = ab.alloc("ple_k", R * d.hidden4 * 2ULL);
        s.ple_v    = ab.alloc("ple_v", R * d.hidden_size * 2ULL);
        s.ple_qn   = ab.alloc("ple_qn", R * d.hidden4 * 2ULL);
        s.ple_gv   = ab.alloc("ple_gv", R * d.hidden4 * 2ULL);
        s.ple_gvn  = ab.alloc("ple_gvn", R * d.hidden4 * 2ULL);
        s.ple_conv = ab.alloc("ple_conv", R * d.hidden4 * 2ULL);

        // 5. MoE activation scratch + double-buffered weight staging banks
        s.router_logits    = ab.alloc("router_logits", R * d.moe_num_experts * 2ULL);
        s.topk_ids         = ab.alloc("topk_ids", routes * 4ULL);
        s.topk_weights     = ab.alloc("topk_weights", routes * 4ULL);
        s.expert_hist      = ab.alloc("expert_hist", static_cast<uint64_t>(d.moe_num_experts) * 4ULL);
        s.sh_gu_out        = ab.alloc("sh_gu_out", R * (2ULL * d.shared_inter) * 2ULL);
        s.sh_act_bf16      = ab.alloc("sh_act_bf16", R * d.shared_inter * 2ULL);
        s.sh_act_f8        = ab.alloc("sh_act_f8", R * d.shared_inter * 1ULL);
        s.sh_act_sc        = ab.alloc("sh_act_sc", R * 4ULL);
        s.sh_out           = ab.alloc("sh_out", R * d.hidden_size * 2ULL);
        s.routed_mid_f8[0] = ab.alloc("routed_mid_f8_0", routes * d.moe_inter * 1ULL);
        s.routed_mid_f8[1] = ab.alloc("routed_mid_f8_1", routes * d.moe_inter * 1ULL);
        s.routed_mid_sc[0] = ab.alloc("routed_mid_sc_0", routes * 4ULL);
        s.routed_mid_sc[1] = ab.alloc("routed_mid_sc_1", routes * 4ULL);
        s.routed_mid_f32   = ab.alloc("routed_mid_f32",  routes * d.moe_inter * 4ULL);
        s.routed_mid_hmax  = ab.alloc("routed_mid_hmax", routes * std::max<uint64_t>(1ULL, d.moe_inter / 256u) * 4ULL);
        s.routed_dn_out    = ab.alloc("routed_dn_out", routes * d.hidden_size * 2ULL);

        // Linear experts read HBM directly. Only staged weights need these banks.
        if (reserve_staging) {
            const uint64_t w13_bank_bytes = static_cast<uint64_t>(kMoeBankExperts) * d.moe_w13_expert_bytes();
            const uint64_t w2_bank_bytes  = static_cast<uint64_t>(kMoeBankExperts) * d.moe_w2_expert_bytes();
            s.moe_w13_bank[0]  = ab.alloc("moe_w13_bank_0", w13_bank_bytes);
            s.moe_w13_bank[1]  = ab.alloc("moe_w13_bank_1", w13_bank_bytes);
            s.moe_w2_bank[0]   = ab.alloc("moe_w2_bank_0", w2_bank_bytes);
            s.moe_w2_bank[1]   = ab.alloc("moe_w2_bank_1", w2_bank_bytes);
        }

        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        if (!s.validate(err)) return false;
        out = std::move(s);
        return true;
    }
};

// ============================================================================
// 4. Lightweight Layer-Aware Host-ECB VA & SRF Binary Patcher (< 15 us / 40L)
// ============================================================================

enum class Qwen4PatchTag : uint16_t {
    kNone            = 0u,
    // Global per-step dynamic VA tags
    kTokenIdsAddr    = 1u,
    kPleEmbAddr      = 2u,
    kPositionsAddr   = 3u,
    kSeqLensAddr     = 4u,
    kSlotIdsAddr     = 5u,
    kGdnCacheIdxAddr = 6u,
    kGdnHasInitAddr  = 7u,
    kLogitsDstAddr   = 8u,
    // Per-layer dynamic VA tags (layer_idx in [0..39])
    kGdnConvInAddr   = 9u,
    kGdnConvOutAddr  = 10u,
    kQsaKCacheAddr   = 11u,
    kQsaKScaleAddr   = 12u,
    kQsaVCacheAddr   = 13u,
    kQsaVScaleAddr   = 14u,
    // Scalar SRF dynamic per-step tags
    kKvPosSrf        = 15u,
    kSeqLenSrf       = 16u,
    kRingOffsetSrf   = 17u,
    kPleHasInitSrf   = 18u,
    kGdnConvInitSrf  = 19u,
    kQsaKSparseSrf   = 20u,
    kPleStateAddr    = 21u,
    kConvTableAddr   = 22u,
    kQsaIdxKRingAddr = 23u,
    kQsaIdxKPoolAddr = 24u,
    kKvRowsAddr      = 25u,  // absolute KV row of every token (dims.kv_row_table)
    kCount           = 26u,
};

inline constexpr uint64_t kQ4EcbSentinelVaBase   = 0x0000A40000000000ULL;
inline constexpr uint64_t kQ4EcbSentinelMaxDelta = 0x0000000004000000ULL; // +/- 64 MiB MME addend window
inline constexpr uint32_t kQ4EcbSentinelSrfBase  = 0x5A400000u;

inline constexpr uint64_t make_q4_sentinel_va(Qwen4PatchTag tag,
                                              uint16_t layer_idx = kQwen4DirectGlobalPatchLayer) noexcept {
    return kQ4EcbSentinelVaBase |
           (static_cast<uint64_t>(static_cast<uint16_t>(tag) & 0x1Fu) << 36u) |
           (static_cast<uint64_t>(layer_idx & 0x3Fu) << 28u);
}

inline constexpr uint32_t make_q4_sentinel_srf(Qwen4PatchTag tag,
                                               uint16_t layer_idx = kQwen4DirectGlobalPatchLayer) noexcept {
    return kQ4EcbSentinelSrfBase |
           (static_cast<uint32_t>(static_cast<uint16_t>(tag) & 0xFFu) << 8u) |
           static_cast<uint32_t>(layer_idx & 0xFFu);
}

struct Qwen4PatchSite {
    Qwen4PatchTag tag       = Qwen4PatchTag::kNone;
    uint16_t      layer_idx = kQwen4DirectGlobalPatchLayer;
    uint32_t      offset_lo = kQwen4DirectInvalidOffset;
    uint32_t      offset_hi = kQwen4DirectInvalidOffset;
    int64_t       addend    = 0LL; // Preserves per-engine MME delta_a/b/c
    bool          is_srf    = false;
};

// The step's values by tag (core) and those a layer has for itself.
struct Qwen4PatchValues : ::banz::core::TagPatchValues<Qwen4PatchTag> {
    static constexpr size_t kLayers = kQwen4DirectNumLayers;

    // Compact per-layer override tables for ping-pong GDN conv1d & per-layer KV cache slots.
    std::array<uint64_t, kLayers> gdn_conv_in{};
    std::array<uint64_t, kLayers> gdn_conv_out{};
    std::array<uint64_t, kLayers> qsa_k_cache{};
    std::array<uint64_t, kLayers> qsa_k_scale{};
    std::array<uint64_t, kLayers> qsa_v_cache{};
    std::array<uint64_t, kLayers> qsa_v_scale{};
    std::array<uint64_t, kLayers> qsa_idx_k_ring{};
    std::array<uint64_t, kLayers> qsa_idx_k_pool{};
    bool has_gdn_conv_in  = false;
    bool has_gdn_conv_out = false;
    bool has_qsa_kv       = false;
    bool has_qsa_idx_kv   = false;

    bool operator==(const Qwen4PatchValues&) const = default;

    void set_gdn_conv(uint32_t layer, uint64_t in_va, uint64_t out_va) noexcept {
        if (layer < kLayers) {
            gdn_conv_in[layer]  = in_va;
            gdn_conv_out[layer] = out_va;
            has_gdn_conv_in     = true;
            has_gdn_conv_out    = true;
        }
    }
    void set_qsa_kv(uint32_t layer, uint64_t k_va, uint64_t ks_va, uint64_t v_va, uint64_t vs_va) noexcept {
        if (layer < kLayers) {
            qsa_k_cache[layer] = k_va;
            qsa_k_scale[layer] = ks_va;
            qsa_v_cache[layer] = v_va;
            qsa_v_scale[layer] = vs_va;
            has_qsa_kv         = true;
        }
    }
    void set_qsa_idx_kv(uint32_t layer, uint64_t ring_va, uint64_t pool_va) noexcept {
        if (layer < kLayers) {
            qsa_idx_k_ring[layer] = ring_va;
            qsa_idx_k_pool[layer] = pool_va;
            has_qsa_idx_kv        = true;
        }
    }

    // The layer table of `tag` (null for a tag without one); `held`: this step set it.
    const uint64_t* layer_table(Qwen4PatchTag tag, bool& held) const noexcept {
        using T = Qwen4PatchTag;
        switch (tag) {
            case T::kGdnConvInAddr:   held = has_gdn_conv_in;  return gdn_conv_in.data();
            case T::kGdnConvOutAddr:  held = has_gdn_conv_out; return gdn_conv_out.data();
            case T::kQsaKCacheAddr:   held = has_qsa_kv;       return qsa_k_cache.data();
            case T::kQsaKScaleAddr:   held = has_qsa_kv;       return qsa_k_scale.data();
            case T::kQsaVCacheAddr:   held = has_qsa_kv;       return qsa_v_cache.data();
            case T::kQsaVScaleAddr:   held = has_qsa_kv;       return qsa_v_scale.data();
            case T::kQsaIdxKRingAddr: held = has_qsa_idx_kv;   return qsa_idx_k_ring.data();
            case T::kQsaIdxKPoolAddr: held = has_qsa_idx_kv;   return qsa_idx_k_pool.data();
            default:                  return nullptr;
        }
    }
};

// This chain's value of a patch site: a per-layer value where the layer has one, else the global tag value.
struct Qwen4PatchPick {
    const Qwen4PatchValues& v;

    ::banz::core::PatchPick va(const Qwen4PatchSite& s, uint64_t& out) const noexcept {
        bool            held  = false;
        const uint64_t* table = s.layer_idx < Qwen4PatchValues::kLayers ? v.layer_table(s.tag, held) : nullptr;
        if (table == nullptr) return ::banz::core::pick_tag_va(v, s, out);
        if (!held || table[s.layer_idx] == 0ULL) return ::banz::core::PatchPick::kSkip;
        out = table[s.layer_idx];
        return ::banz::core::PatchPick::kWrite;
    }
    ::banz::core::PatchPick srf(const Qwen4PatchSite& s, uint32_t& out) const noexcept {
        return ::banz::core::pick_tag_srf(v, s, out);
    }
};

using Qwen4PatchTable = ::banz::core::PatchTable<Qwen4PatchSite, Qwen4PatchValues, Qwen4PatchPick>;

namespace detail_ecb {

using ::banz::core::chain_scan::is_mme_base_lo_reg;
using ::banz::core::chain_scan::is_tpc_srf_reg;
using ::banz::core::chain_scan::is_tpc_tensor_lo_reg;
using ::banz::core::chain_scan::kRegTpcSrf0;
using ::banz::core::chain_scan::kRegTpcSrfEnd;

inline bool match_va_sentinel(uint64_t observed,
                              Qwen4PatchTag& out_tag,
                              uint16_t& out_layer,
                              int64_t& out_addend) noexcept {
    // Quick prefix reject: sentinel upper 16 bits are 0x0000A4xx.
    if ((observed >> 41u) != (kQ4EcbSentinelVaBase >> 41u)) return false;
    // Round to nearest 256 MiB slot to recover (tag, layer) even with negative MME delta!
    const uint64_t rounded = (observed + 0x08000000ULL) & ~0x0FFFFFFFULL;
    if ((rounded & 0xFFFFFE0000000000ULL) != kQ4EcbSentinelVaBase) return false;
    const uint16_t raw_tag   = static_cast<uint16_t>((rounded >> 36u) & 0x1Fu);
    const uint16_t raw_layer = static_cast<uint16_t>((rounded >> 28u) & 0x3Fu);
    if (raw_tag == 0u || raw_tag >= static_cast<uint16_t>(Qwen4PatchTag::kCount)) return false;
    if (raw_layer >= kQwen4DirectNumLayers && raw_layer != kQwen4DirectGlobalPatchLayer) return false;
    const auto     tag  = static_cast<Qwen4PatchTag>(raw_tag);
    const uint64_t sent = make_q4_sentinel_va(tag, raw_layer);
    const int64_t  diff = static_cast<int64_t>(observed) - static_cast<int64_t>(sent);
    if (diff < -static_cast<int64_t>(kQ4EcbSentinelMaxDelta) ||
        diff > static_cast<int64_t>(kQ4EcbSentinelMaxDelta)) {
        return false;
    }
    out_tag    = tag;
    out_layer  = raw_layer;
    out_addend = diff;
    return true;
}

inline bool match_srf_sentinel(uint32_t observed,
                               Qwen4PatchTag& out_tag,
                               uint16_t& out_layer) noexcept {
    if ((observed & 0xFFFF0000u) != kQ4EcbSentinelSrfBase) return false;
    const uint16_t raw_tag   = static_cast<uint16_t>((observed >> 8u) & 0xFFu);
    const uint16_t raw_layer = static_cast<uint16_t>(observed & 0xFFu);
    if (raw_tag == 0u || raw_tag >= static_cast<uint16_t>(Qwen4PatchTag::kCount)) return false;
    if (raw_layer >= kQwen4DirectNumLayers && raw_layer != kQwen4DirectGlobalPatchLayer) return false;
    out_tag   = static_cast<Qwen4PatchTag>(raw_tag);
    out_layer = raw_layer;
    return true;
}

// The sentinel codec of this step chain for the core image scanner (banz/core/chain/ecb_scan.hpp).
struct SentinelCodec {
    using Site = Qwen4PatchSite;
    bool srf(uint32_t word, uint32_t off, Site& out) const noexcept {
        Qwen4PatchTag tag   = Qwen4PatchTag::kNone;
        uint16_t      layer = kQwen4DirectGlobalPatchLayer;
        if (!match_srf_sentinel(word, tag, layer)) return false;
        out = Site{tag, layer, off, kQwen4DirectInvalidOffset, 0LL, true};
        return true;
    }
    bool va(uint64_t va, uint32_t off_lo, uint32_t off_hi, Site& out) const noexcept {
        Qwen4PatchTag tag    = Qwen4PatchTag::kNone;
        uint16_t      layer  = kQwen4DirectGlobalPatchLayer;
        int64_t       addend = 0LL;
        if (!match_va_sentinel(va, tag, layer, addend)) return false;
        out = Site{tag, layer, off_lo, off_hi, addend, false};
        return true;
    }
};

inline bool scan_qman_payload_block(const uint8_t* img, size_t img_size, uint32_t base_off, uint32_t payload_bytes,
                                    bool is_mme, std::vector<Qwen4PatchSite>& out_sites, std::string* err = nullptr) {
    return ::banz::core::scan_qman_payload_block(img, img_size, base_off, payload_bytes, is_mme, SentinelCodec{},
                                                 out_sites, err);
}

inline bool scan_ecb_image_for_patches(const std::vector<uint8_t>& img, uint16_t stat_chunks, uint16_t eng_off_chunks,
                                       uint32_t num_engines, bool single_static, bool is_mme,
                                       std::vector<Qwen4PatchSite>& out_sites, std::string* err = nullptr) {
    (void)single_static;
    return ::banz::core::scan_ecb_image_for_patches(img, stat_chunks, eng_off_chunks, num_engines, is_mme,
                                                    SentinelCodec{}, out_sites, err);
}

// Standalone header-only Gaudi 2 Static+Dynamic ECB builder for offline CPU tests.
inline bool build_synthetic_chain_ecb(const std::vector<::ge::ChainOpSpec>& ops, ::ge::CompiledChainImages& out,
                                      std::string* err = nullptr) {
    ::banz::core::SyntheticEcbOptions o{};
    o.wave_op9 = true;
    return ::banz::core::build_synthetic_chain_ecb(ops, out, o, err);
}

} // namespace detail_ecb

// A prepared chain of this step chain: the core patched host chain with delta patches
// (banz/core/chain/patched_chain.hpp) and its op counts.
struct PatchedHostEcbChain : ::banz::core::PatchedHostChain<Qwen4PatchTable, Qwen4PatchValues, true> {
    uint32_t wave_op9_count         = 0u;
    uint32_t verify_op_count        = 0u;
    uint32_t accept_commit_op_count = 0u;
    uint32_t draft_op_count         = 0u;
    bool     fused_spec             = false;
};

using ::banz::core::HostEcbArena;
using ::banz::core::HostEcbSlice;

// ============================================================================
// 5. Runtime Bindings: Kernels, Weights, MME Templates & Step Request/Stats
// ============================================================================

using Qwen4KernelEntry = ::banz::core::direct::DirectDecodeKernelEntry;

struct Qwen4KernelBank {
    Qwen4KernelEntry embedding_lookup;
    Qwen4KernelEntry hc_ops;
    Qwen4KernelEntry mega_post_f8;
    Qwen4KernelEntry gdn_mega_24tpc;
    Qwen4KernelEntry megafused_norm_rope_f8;
    Qwen4KernelEntry kv_quant_idx;
    Qwen4KernelEntry splitkv_int4;
    Qwen4KernelEntry sigmoid_mul;
    Qwen4KernelEntry ple_gate;
    Qwen4KernelEntry ple_conv1d_d3;
    Qwen4KernelEntry router_topk_fast;
    Qwen4KernelEntry slim_swiglu_f8;
    Qwen4KernelEntry swiglu_bf16;        // BF16 SwiGLU (`banz_swiglu_bf16.o`) for BF16 sh_down MME
    Qwen4KernelEntry prmoe_gu_swiglu_fp8;
    Qwen4KernelEntry prmoe_f8mac_fast;
    // Optional fast-path kernels
    Qwen4KernelEntry hc_pre_mix_t1_fp8;
    Qwen4KernelEntry hc_pre_mix_t8, paired_down, dedup_t8;
    Qwen4KernelEntry hc_post_norm, moe_epilogue, hc_act, hc_mean;
    Qwen4KernelEntry qsa_sparse_idx;
    Qwen4KernelEntry qsa_idx_rule, qsa_idx_pick;  // banz_qwen4_idx_rule_bf16.o, banz_qwen4_idx_rule_pick_f32.o
    // Opt-in Phase 3 TPC kernels
    Qwen4KernelEntry prmoe_gu_grp_c2;   // banz_prmoe_f8mac_gu_swiglu_grp_c2_fp8.o (MAX_GRP=4, flags=0x1820, grid {24,1,1})
    Qwen4KernelEntry prmoe_gu_grp2_c2;  // banz_prmoe_f8mac_gu_swiglu_grp2_c2_fp8.o (MAX_GRP=2, flags=0x1820, grid {24,1,1})
    Qwen4KernelEntry prmoe_dn_grp_c2;   // banz_prmoe_f8mac_grp_c2.o (SLM-sorted grouped down R<=256, flags=0x320, grid {8,3,1})
    Qwen4KernelEntry gdn_tile4_cow;     // banz_gdn_tile4_cow.o (Tile4 GDN with CoW + SPLIT_HV)
    // Opt-in 1-SCAL-doorbell fused verify+accept+commit+5L-DF2 kernels
    Qwen4KernelEntry spec_accept_i32;   // banz_qwen4_spec_accept_i32.o (1-TPC greedy accept + CoW + DF2 meta)
    Qwen4KernelEntry ple_commit_bf16;   // banz_qwen4_ple_commit_bf16.o (device-acc PLE 9-row state commit)
    // Q1 Dense-FP8 + Q2 Op-Diet (Rows 1-5) + Q3 MoE kernels
    Qwen4KernelEntry moe_mme_ops;         // banz_moe_mme_ops_bf16.o (Mode 2 dense FP8 post-scale)
    Qwen4KernelEntry hc_silu_f8;          // banz_qwen4_hc_silu_f8_bf16.o (w_down scale + silu + FP8 quant)
    Qwen4KernelEntry hc_gmean_f8sc;       // banz_qwen4_hc_gmean_f8sc_bf16.o (w_up scale + gmean + optional tap)
    Qwen4KernelEntry swiglu_f8quant_full; // banz_swiglu_f8quant_bf16.o (supports width > 4096, e.g. h_norm=8192)
    Qwen4KernelEntry embed_rep4_norm;     // banz_qwen4_embed_rep4_norm_bf16.o (Row 1, -2 ops)
    Qwen4KernelEntry qsa_prep_kv;         // banz_qwen4_qsa_prep_kv_bf16.o (Row 2a, -30 ops)
    Qwen4KernelEntry splitkv_int4_gated;  // banz_qwen4_splitkv_int4_gated_bf16.o (Row 2b, -10 ops)
    Qwen4KernelEntry moe_prep;            // banz_qwen4_moe_prep_bf16.o (Row 3, -80 / -40 ops)
    Qwen4KernelEntry ple_fuse;            // banz_qwen4_ple_fuse_bf16.o (Row 5b+5c, -2 ops)
    Qwen4KernelEntry reg2_t8;             // banz_prmoe_f8mac_reg2_t8.o (Q3 0-ULP register-only 2-token reuse down)
    // Wave-2A TPC kernels
    Qwen4KernelEntry hc_mean_tap;         // banz_qwen4_hc_mean_tap_bf16.o (fused hc_mean + tap dual-store, -5 ops)
    Qwen4KernelEntry gdn_tile4_cow_w2;    // banz_qwen4_gdn_tile4_cow_w2.o (hoisted tile_k/tile_q K<=8 GDN)
    Qwen4KernelEntry hc_pre_fused;        // qwen4_hc_pre_fused_bf16.o (mode=1 GDN norm+sig for SPLIT_V2)

    bool core_complete(bool has_head_norm = false) const noexcept {
        return embedding_lookup.valid() && hc_ops.valid() && mega_post_f8.valid() &&
               gdn_mega_24tpc.valid() && (has_head_norm || megafused_norm_rope_f8.valid()) && kv_quant_idx.valid() &&
               splitkv_int4.valid() && sigmoid_mul.valid() && ple_gate.valid() &&
               ple_conv1d_d3.valid() && router_topk_fast.valid() && slim_swiglu_f8.valid() &&
               prmoe_gu_swiglu_fp8.valid() && prmoe_f8mac_fast.valid();
    }
};

struct Qwen4MmeBank : ::banz::core::direct::MmeBankChecks {
    // HyperConnection BF16 MME templates
    ::ge::MmeDescriptorTemplate hc_w_down{};     // [R, 8192] x [8192, 256]
    ::ge::MmeDescriptorTemplate hc_w_up{};       // [R, 256]  x [256, 8192]
    ::ge::MmeDescriptorTemplate hc_w_inj{};      // [R, 8192] x [8192, 4]

    // Layer-1 PLE BF16 MME templates
    ::ge::MmeDescriptorTemplate ple_key{};       // [R, 2048] x [2048, 8192]
    ::ge::MmeDescriptorTemplate ple_val{};       // [R, 2048] x [2048, 2048]

    // Recurrent GDN MME templates
    ::ge::MmeDescriptorTemplate gdn_qkvz{};      // [R, 2048] x [2048, 12288]
    ::ge::MmeDescriptorTemplate gdn_ab{};        // [R, 2048] x [2048, 64]
    ::ge::MmeDescriptorTemplate gdn_out{};       // [R, 4096] x [4096, 2048]

    // Sparse GQA (QSA) MME templates (strictly BF16)
    ::ge::MmeDescriptorTemplate qsa_q{};         // [R, 2048] x [2048, 8192]
    ::ge::MmeDescriptorTemplate qsa_kv{};        // [R, 2048] x [2048, 512]
    ::ge::MmeDescriptorTemplate qsa_o{};         // [R, 4096] x [4096, 2048]
    ::ge::MmeDescriptorTemplate qsa_qkv_fused{}; // Optional [R, 2048] x [2048, 9216]
    ::ge::MmeDescriptorTemplate qsa_idx_qk{};    // Optional [R, 2048] x [2048, 640]

    // MoE Router + Shared Expert MME templates
    ::ge::MmeDescriptorTemplate router{};        // [R, 2048] x [2048, 256]
    ::ge::MmeDescriptorTemplate sh_gate_up{};    // [R, 2048] x [2048, 1024]
    ::ge::MmeDescriptorTemplate sh_down{};       // [R, 512]  x [512, 2048]

    ::ge::MmeDescriptorTemplate gdn_qkvz_ab{}, router_shared{}, hc_down_inj{}, tap_projection{};
    ::ge::MmeDescriptorTemplate ple_kv{}; // Row 5a joined BF16 PLE K+V [R, 2048] x [2048, 10240]

    // Q1 All-FP8 Dense MME templates (`FP8_143` inputs -> BF16 outputs + per-N-block-128 post-scale)
    ::ge::MmeDescriptorTemplate hc_w_down_f8{};   // [R, 8192] x [8192, 256]
    ::ge::MmeDescriptorTemplate hc_w_up_f8{};     // [R, 256]  x [256, 8192]
    ::ge::MmeDescriptorTemplate ple_key_f8{};     // [R, 2048] x [2048, 8192]
    ::ge::MmeDescriptorTemplate ple_val_f8{};     // [R, 2048] x [2048, 2048]
    ::ge::MmeDescriptorTemplate ple_kv_f8{};      // [R, 2048] x [2048, 10240]
    ::ge::MmeDescriptorTemplate gdn_qkvz_f8{};    // [R, 2048] x [2048, 12288]
    ::ge::MmeDescriptorTemplate gdn_out_f8{};     // [R, 4096] x [4096, 2048]
    ::ge::MmeDescriptorTemplate qsa_q_f8{};       // [R, 2048] x [2048, 8192]
    ::ge::MmeDescriptorTemplate qsa_kv_f8{};      // [R, 2048] x [2048, 512]
    ::ge::MmeDescriptorTemplate qsa_qkv_f8{};     // [R, 2048] x [2048, 9216]
    ::ge::MmeDescriptorTemplate qsa_o_f8{};       // [R, 4096] x [4096, 2048]
    ::ge::MmeDescriptorTemplate sh_gate_up_f8{};  // [R, 2048] x [2048, 1024]
    ::ge::MmeDescriptorTemplate sh_down_f8{};     // [R, 512]  x [512, 2048]

    // Final LM Head MME templates
    ::ge::MmeDescriptorTemplate lm_head{};       // BF16    [R, 2048] x [2048, 248320]
    ::ge::MmeDescriptorTemplate lm_head_f8{};    // Optional FP8_143 [R, 2048] x [2048, 248320]

    bool dense_fp8_ready() const noexcept {
        const bool ple_ok = tmpl_ready(ple_kv_f8) || (tmpl_ready(ple_key_f8) && tmpl_ready(ple_val_f8));
        const bool qsa_ok = tmpl_ready(qsa_qkv_f8) || (tmpl_ready(qsa_q_f8) && tmpl_ready(qsa_kv_f8));
        return tmpl_ready(hc_w_down_f8) && tmpl_ready(hc_w_up_f8) && ple_ok &&
               tmpl_ready(gdn_qkvz_f8) && tmpl_ready(gdn_out_f8) &&
               qsa_ok && tmpl_ready(qsa_o_f8) &&
               tmpl_ready(sh_gate_up_f8) && tmpl_ready(sh_down_f8);
    }

    bool core_ready(bool dense_fp8 = false) const noexcept {
        const bool lm_ok = tmpl_ready(lm_head) || (dense_fp8 && tmpl_ready(lm_head_f8));
        const bool bf16_always = tmpl_ready(hc_w_inj) && tmpl_ready(gdn_ab) &&
                                 tmpl_ready(router) && lm_ok;
        if (dense_fp8) return bf16_always && dense_fp8_ready();
        return bf16_always && tmpl_ready(lm_head) &&
               tmpl_ready(hc_w_down) && tmpl_ready(hc_w_up) &&
               tmpl_ready(ple_key) && tmpl_ready(ple_val) &&
               tmpl_ready(gdn_qkvz) && tmpl_ready(gdn_out) &&
               tmpl_ready(qsa_q) && tmpl_ready(qsa_kv) && tmpl_ready(qsa_o) &&
               tmpl_ready(sh_gate_up) && tmpl_ready(sh_down);
    }
};

struct Qwen4HcWeights {
    uint64_t hc_norm       = 0ULL; // BF16 [8192]
    uint64_t w_down        = 0ULL; // BF16 [256, 8192]
    uint64_t w_up          = 0ULL; // BF16 [8192, 256]
    uint64_t w_inj         = 0ULL; // BF16 [4, 8192]
    // Optional R=1 24-TPC FP8 pre-mix weights
    uint64_t w_down_f8     = 0ULL; // U8   [256, 8192]
    uint64_t w_down_f8_sc  = 0ULL; // FP32 [2, 1]
    uint64_t w_up_f8_i4    = 0ULL; // U8   [256, 256, 32]
    uint64_t w_up_f8_sc    = 0ULL; // FP32 [64, 1]
    uint64_t w_inj_kfast   = 0ULL; // BF16 [8192, 4]

    uint64_t w_up_t = 0;
    // Q1 Dense-FP8 1D per-N-block-128 / per-channel F32 scale VAs
    uint64_t w_down_sc = 0ULL;
    uint64_t w_up_sc   = 0ULL;

    bool valid(bool need_inj = true) const noexcept {
        return hc_norm != 0ULL && w_down != 0ULL && w_up != 0ULL && (!need_inj || w_inj != 0ULL);
    }
    bool has_t1_fp8(bool need_inj = true) const noexcept {
        return w_down_f8 != 0ULL && w_down_f8_sc != 0ULL &&
               w_up_f8_i4 != 0ULL && w_up_f8_sc != 0ULL &&
               (!need_inj || w_inj_kfast != 0ULL);
    }
};

struct Qwen4PleWeights {
    uint64_t key_proj   = 0ULL; // BF16 or FP8 [8192, 2048]
    uint64_t value_proj = 0ULL; // BF16 or FP8 [2048, 2048]
    uint64_t kv_fused   = 0ULL; // Optional contiguous [10240, 2048] (Row 5a / Q1)
    uint64_t key_sc     = 0ULL; // Q1 Dense-FP8 F32 scale
    uint64_t val_sc     = 0ULL; // Q1 Dense-FP8 F32 scale
    uint64_t kv_sc      = 0ULL; // Q1 Dense-FP8 fused F32 scale
    uint64_t norm_key   = 0ULL; // BF16 [8192]
    uint64_t norm_query = 0ULL; // BF16 [8192]
    uint64_t norm_conv  = 0ULL; // BF16 [8192]
    uint64_t conv_t     = 0ULL; // BF16 [8192, 4]

    bool valid() const noexcept {
        return key_proj != 0ULL && value_proj != 0ULL && norm_key != 0ULL &&
               norm_query != 0ULL && norm_conv != 0ULL && conv_t != 0ULL;
    }
};

struct Qwen4LayerWeights {
    uint64_t conv_cow_va = 0;
    Qwen4HcWeights attn_hc{};
    Qwen4HcWeights mlp_hc{};
    bool           is_qsa = false;

    // Recurrent GDN weights + persistent per-layer state bases (30 layers)
    uint64_t gdn_qkvz_ab_va       = 0ULL;
    uint64_t gdn_qkvz_va          = 0ULL; // BF16 [12288, 2048]
    uint64_t gdn_ab_va            = 0ULL; // BF16 [64, 2048]
    uint64_t gdn_conv_w_va        = 0ULL; // BF16 [8192, 4]
    uint64_t gdn_a_log_va         = 0ULL; // FP32 [32]
    uint64_t gdn_dt_bias_va       = 0ULL; // FP32 [32]
    uint64_t gdn_norm_va          = 0ULL; // BF16 [128] (plain weight, w_off = 0.0f)
    uint64_t gdn_out_va           = 0ULL; // BF16 [2048, 4096]
    uint64_t gdn_conv_state_a_va  = 0ULL; // BF16 [8192, 3, max_batch] ping-pong bank A
    uint64_t gdn_conv_state_b_va  = 0ULL; // BF16 [8192, 3, max_batch] ping-pong bank B (may alias A)
    uint64_t gdn_ssm_state_va     = 0ULL; // FP32 [128, 128, 32, max_slots]

    // Sparse GQA (QSA) weights + persistent INT4 KV cache bases (10 layers)
    uint64_t qsa_q_va             = 0ULL; // BF16 [8192, 2048]
    uint64_t qsa_k_va             = 0ULL; // BF16 [512, 2048]
    uint64_t qsa_v_va             = 0ULL; // BF16 [512, 2048]
    uint64_t qsa_qkv_fused_va     = 0ULL; // Optional BF16 [9216, 2048]
    uint64_t qsa_q_norm_va        = 0ULL; // BF16 [256] (+1 Gemma)
    uint64_t qsa_k_norm_va        = 0ULL; // BF16 [256] (+1 Gemma)
    uint64_t qsa_o_va             = 0ULL; // BF16 [2048, 4096]
    uint64_t qsa_k_int4_va        = 0ULL; // U8   [256, max_seq * max_batch]
    uint64_t qsa_k_scale_va       = 0ULL; // FP32 [2, max_seq * max_batch]
    uint64_t qsa_v_int4_va        = 0ULL; // U8   [256, max_seq * max_batch]
    uint64_t qsa_v_scale_va       = 0ULL; // FP32 [2, max_seq * max_batch]
    // Optional on-device QSA sparse indexer weights + pools
    uint64_t qsa_idx_qk_proj_va   = 0ULL; // BF16 [640, 2048]
    uint64_t qsa_idx_q_ln_va      = 0ULL; // BF16 [128]
    uint64_t qsa_idx_k_ln_va      = 0ULL; // BF16 [128]
    uint64_t qsa_idx_k_ring_va    = 0ULL; // BF16 [128, 4, max_batch]
    uint64_t qsa_idx_k_pool_va    = 0ULL; // BF16 [128, max_pools, max_batch]

    // MoE FFN weights (all 40 layers)
    uint64_t router_w_va          = 0ULL; // BF16 [256, 2048]
    uint64_t sh_gate_up_va        = 0ULL; // BF16 [1024, 2048]
    uint64_t sh_down_va           = 0ULL; // BF16 [2048, 512]
    uint64_t sh_expert_gate_va    = 0ULL; // BF16 [2048, 1]
    uint64_t w_gate_up_f8_va      = 0ULL; // U8   [1024, 2048, 256] native FP8_143
    uint64_t s_gate_up_f32_va     = 0ULL; // FP32 [8, 16, 256]
    uint64_t w_down_f8_va         = 0ULL; // U8   [2048, 512, 256]  native FP8_143
    uint64_t s_down_f32_va        = 0ULL; // FP32 [16, 4, 256]
    // Q1 Dense-FP8 1D F32 scale VAs for dense projections in allfp8 packs
    uint64_t gdn_qkvz_sc          = 0ULL;
    uint64_t gdn_out_sc           = 0ULL;
    uint64_t qsa_q_sc             = 0ULL;
    uint64_t qsa_k_sc             = 0ULL;
    uint64_t qsa_v_sc             = 0ULL;
    uint64_t qsa_qkv_sc           = 0ULL;
    uint64_t qsa_o_sc             = 0ULL;
    uint64_t sh_gate_up_sc        = 0ULL;
    uint64_t sh_down_sc           = 0ULL;

    bool valid(uint32_t layer_id) const noexcept {
        if (!attn_hc.valid(true) || !mlp_hc.valid(true)) return false;
        if (is_qsa != is_qsa_layer(layer_id)) return false;
        if (is_qsa) {
            if (qsa_q_va == 0ULL || qsa_k_va == 0ULL || qsa_v_va == 0ULL ||
                qsa_q_norm_va == 0ULL || qsa_k_norm_va == 0ULL || qsa_o_va == 0ULL ||
                qsa_k_int4_va == 0ULL || qsa_k_scale_va == 0ULL ||
                qsa_v_int4_va == 0ULL || qsa_v_scale_va == 0ULL) {
                return false;
            }
        } else {
            if (gdn_qkvz_va == 0ULL || gdn_ab_va == 0ULL || gdn_conv_w_va == 0ULL ||
                gdn_a_log_va == 0ULL || gdn_dt_bias_va == 0ULL || gdn_norm_va == 0ULL ||
                gdn_out_va == 0ULL || gdn_conv_state_a_va == 0ULL || gdn_ssm_state_va == 0ULL) {
                return false;
            }
        }
        return router_w_va != 0ULL && sh_gate_up_va != 0ULL && sh_down_va != 0ULL &&
               sh_expert_gate_va != 0ULL && w_gate_up_f8_va != 0ULL && s_gate_up_f32_va != 0ULL &&
               w_down_f8_va != 0ULL && s_down_f32_va != 0ULL;
    }
};

// The chain's 24 signal slots, round robin, spanning verify, accept, commit, and draft.
using Qwen4SobTracker = ::banz::core::chain::SlotRing;

struct Qwen4ChainSectionCounts {
    uint32_t verify_ops        = 0u;
    uint32_t accept_commit_ops = 0u;
    uint32_t draft_ops         = 0u;
};

// Wave-2B/3 per-bucket `kWaveMmeOp9` Rescaled-FP8 MME MoE session injected by the runner.
// Keeps all WaveOp9OwnedArena/spec ownership cleanly encapsulated inside `Qwen4DirectBucketState`.
struct Qwen4DirectOp9EpilogueInfo {
    uint64_t sh_gate_w_va   = 0ULL;
    uint64_t next_gamma_va  = 0ULL;
    uint32_t wait_sh_done   = 0u;
    uint32_t wait_mlp_inj   = 0u;
    bool     fuse_next_norm = true;
    bool     combined_inj   = false;
};

struct Qwen4DirectOp9Session {
    bool is_dedup       = true;
    bool fused_epilogue = false; // Wave-3: `emit_layer` fuses dn_scale_scatter + sh_gate + hc_post + norm (-79 ops)
    std::function<uint64_t(uint32_t /*layer_idx*/)> layer_topk_ids_va;
    std::function<uint32_t(uint32_t /*layer_idx*/,
                           std::vector<::ge::ChainOpSpec>& /*ops*/,
                           Qwen4SobTracker& /*sob*/,
                           uint32_t /*wait_routed_in*/,
                           const Qwen4DirectSramLayout& /*S*/,
                           const Qwen4DirectOp9EpilogueInfo& /*epi*/)> emit_layer;
    std::function<bool(std::string* /*err*/)> upload_after_compile;
    std::shared_ptr<void> owner;

    bool valid() const noexcept { return static_cast<bool>(emit_layer); }
};

struct Qwen4WorkspaceVas {
    uint64_t ple_save_va = 0;
    uint64_t tap_va = 0;
    uint64_t tap_weight = 0, tap_projected = 0, tap_normalized = 0;
    struct ContextLayer {
        uint64_t key       = 0ULL;
        uint64_t value     = 0ULL;
        uint64_t key_out   = 0ULL;
        uint64_t value_out = 0ULL;
        uint64_t kv_packed = 0ULL; // Row 4 optional contiguous [512, 2048] BF16 [K; V]
        uint64_t kv_out    = 0ULL; // Row 4 optional [512, R] BF16 output slab
    };
    std::array<ContextLayer, 5> context{};
    std::function<::ge::TpcLaunchParams(uint32_t)> context_norm;
    std::function<std::vector<::ge::TpcLaunchParams>(uint32_t, uint32_t, bool)> context_store;
    std::function<std::vector<::ge::TpcLaunchParams>(uint32_t, uint32_t, bool, bool)> context_store_ex;
    std::function<std::vector<::ge::TpcLaunchParams>(uint32_t, uint32_t, bool /*packed_kv*/)> context_store_per_slot;
    uint64_t conv_table_va = 0;
    uint64_t ssm_table_va = 0;
    std::function<::ge::TpcLaunchParams(uint32_t)> greedy_sampler;
    std::function<::ge::TpcLaunchParams(uint32_t)> lm_head_fp8_post_scale;
    std::function<::ge::TpcLaunchParams(uint32_t)> sampled_penalties;
    std::function<::ge::TpcLaunchParams(uint32_t)> row_sampler;
    std::function<bool(uint32_t, ::ge::TpcLaunchParams& /*scan*/, ::ge::TpcLaunchParams& /*merge*/)> row_top64;
    std::function<::ge::TpcLaunchParams(uint32_t)> cand_sampler; // row sampler over the 64 candidates
    uint64_t row_cand_ids_va = 0ULL;                             // INT32 [64, rows] merged candidate ids
    std::function<::ge::TpcLaunchParams(uint64_t, uint32_t, uint32_t, uint64_t,
                                       uint64_t, uint32_t, uint32_t, uint64_t)> head_norm;
    // Opt-in 1-SCAL-doorbell fused verify+accept+PLE-commit+5L-DFlash2 draft workspace VAs & emitter:
    uint64_t samp_tok_va           = 0ULL; // INT32 [max_batch] verify sampler output
    uint64_t fused_spec_ctrl_va    = 0ULL; // INT32 [28..44] host-staged accept control block
    uint64_t fused_spec_out_va     = 0ULL; // INT32 [16] compact versioned accept output
    uint64_t fused_spec_cow_out_va = 0ULL; // INT32 [4]  device CoW indirection slot pointers
    uint64_t df2_meta_va           = 0ULL; // INT32 [4, 8] DF2 attention seq_meta
    uint64_t df2_blk_pos_va        = 0ULL; // INT32 [8]  DF2 block positions
    uint64_t df2_blk_ids_va        = 0ULL; // INT32 [8]  DF2 block token IDs
    uint64_t df2_bonus_va          = 0ULL; // INT32 [1]  DF2 anchor token
    uint64_t df2_cur_pos_va        = 0ULL; // INT32 [1]  DF2 anchor position
    uint64_t df2_next_ids_va       = 0ULL; // INT32 [8]  DF2 drafted next block IDs
    std::function<bool(std::vector<::ge::ChainOpSpec>&,
                       Qwen4SobTracker&,
                       uint32_t /*wait_accept_mask*/,
                       uint32_t /*wait_ple_mask*/,
                       uint32_t /*blk_rows*/)> fused_df2_draft_emitter;
    std::function<bool(std::vector<::ge::ChainOpSpec>&,
                       Qwen4SobTracker&,
                       uint32_t /*wait_accept_mask*/,
                       uint32_t /*wait_ple_mask*/,
                       uint32_t /*blk_rows*/,
                       bool /*per_slot_df2_ring*/)> fused_df2_draft_emitter_ex;
    // Wave-2B opt-in `kWaveMmeOp9` Rescaled-FP8 MME MoE session factory (per bucket rows):
    using Op9SessionFactory = std::function<bool(uint32_t /*rows*/,
                                                 Qwen4DirectOp9Session& /*out*/,
                                                 std::string* /*err*/)>;
    Op9SessionFactory create_op9_session;

    // Global model weights outside per-layer array
    uint64_t embed_tokens_va      = 0ULL; // BF16 [2048, 248320]
    uint64_t lm_head_w_va         = 0ULL; // BF16 [248320, 2048]
    uint64_t lm_head_w_f8_va      = 0ULL; // Optional FP8_143 [248320, 2048]
    uint64_t lm_head_x_sc_va      = 0ULL; // Optional FP32 [max_rows] dynamic x_scale dst for host readback
    Qwen4HcWeights  final_hc{};
    Qwen4PleWeights ple_w{};

    // Persistent HBM metadata & state buffers
    uint64_t rope_table_va        = 0ULL; // FP32  [128, max_seq]
    uint64_t ple_conv_state_va    = 0ULL; // BF16  [8192, 9, max_batch]
    uint64_t token_ids_va         = 0ULL; // INT32 [max_batch]
    uint64_t ple_emb_va           = 0ULL; // BF16  [2048, max_batch] (host-prefetched before step)
    uint64_t positions_va         = 0ULL; // INT32 [max_batch]
    uint64_t seq_lens_va          = 0ULL; // INT32 [max_batch]
    uint64_t slot_ids_va          = 0ULL; // INT32 [max_batch]
    uint64_t gdn_query_start_va   = 0ULL; // INT32 [max_batch + 1] constant {0, 1, ..., R}
    uint64_t gdn_cache_idx_va     = 0ULL; // INT32 [max_batch]
    uint64_t gdn_has_init_va      = 0ULL; // INT32 [max_batch]
    uint64_t gdn_cow_dummy_va     = 0ULL; // INT32 [max_batch] (-1 sentinel)
    uint64_t route_tok_const_va   = 0ULL; // INT32 [8 * max_batch] constant {0x8, 1x8, ...}
    uint64_t logits_dst_va        = 0ULL; // BF16  [248320, max_batch]
    uint64_t dummy_va             = 0ULL; // 256B zero scratch for unused optional tensor slots
    uint64_t zero_i32_va          = 0ULL; // INT32 [max_rows] zero vector for moe_mme_ops Mode 2 post-scale
    // Optional on-device QSA sparse indexer work buffers
    uint64_t qsa_idx_scores_va    = 0ULL; // BF16  [max_pools, max_batch]
    uint64_t qsa_idx_gt_bits_va   = 0ULL; // U32   [max_words, max_batch]
    uint64_t qsa_idx_eq_bits_va   = 0ULL; // U32   [max_words, max_batch]
    uint64_t qsa_idx_tau_meta_va  = 0ULL; // INT32 [4, max_batch]

    bool valid() const noexcept {
        return embed_tokens_va != 0ULL && lm_head_w_va != 0ULL &&
               final_hc.valid(/*need_inj=*/false) && ple_w.valid() &&
               rope_table_va != 0ULL && ple_conv_state_va != 0ULL &&
               token_ids_va != 0ULL && ple_emb_va != 0ULL &&
               positions_va != 0ULL && seq_lens_va != 0ULL && slot_ids_va != 0ULL &&
               gdn_query_start_va != 0ULL && gdn_cache_idx_va != 0ULL &&
               gdn_has_init_va != 0ULL && gdn_cow_dummy_va != 0ULL &&
               route_tok_const_va != 0ULL && logits_dst_va != 0ULL && dummy_va != 0ULL;
    }
};

inline constexpr bool read_fp8_scales(bool fp8_head, bool direct) noexcept {
    return fp8_head && !direct;
}

inline constexpr bool verify_needs_sparse_index(bool enabled, uint32_t end, uint32_t budget) noexcept {
    return enabled && end > budget;
}

// A hole cannot be removed without remapping every state tensor. Only trim a suffix.
inline constexpr uint32_t live_prefix_rows(uint32_t rows, uint64_t dummy_mask) noexcept {
    if (!rows || rows > kQwen4DirectMaxRowsCap || (dummy_mask >> rows)) return 0;
    while (rows && (dummy_mask & (1ULL << (rows - 1u)))) --rows;
    return (dummy_mask & ((1ULL << rows) - 1u)) ? 0u : rows;
}

// Dynamic per-step metadata passed into `Qwen4DirectDecodeEngine::try_step(...)`.
struct Qwen4StepRequest {
    uint32_t tokens_per_sequence = 1u;
    uint32_t first_slot = 0u;
    uint32_t conv_slot = ~0u;
    bool unified_conv = false;
    bool capture_taps = false;
    bool ingest_taps = false;
    bool index_only = false;
    bool greedy = false;
    bool fused_spec = false;
    bool short_qsa = false; // Wave-2A: 1-pass gated QSA when R in [4..8], dense, seq_len <= 1024 (-10 TPC ops)
    bool row_sampled = false;       // On-card per-row sampling inside fused speculative chain
    bool sampled_penalties = false; // In-chain per-row penalty masking before row_sampled
    bool row_top64 = false;         // Draw from on-card Top-64 candidates (top_k 1..63)
    bool df2_ring_per_slot = false; // Non-zero DF2 ring slot scatter (batched_dflash2_serve + slot > 0)

    slot_table::Bank bank{};        // Several chats outside slots 0 to B-1 read their convolution states from here
    uint64_t kv_rows_va = 0ULL;     // INT32 [rows], needed by several chats with dims.kv_row_table

    uint32_t conv_index() const noexcept { return conv_slot == ~0u ? first_slot : conv_slot; }

    uint32_t chain_key() const noexcept {
        return bucket_rows | ((tokens_per_sequence - 1u) << 8u) |
               (uint32_t(row_top64) << 14u) |
               (uint32_t(df2_ring_per_slot) << 15u) |
               (uint32_t(unified_conv) << 16u) | (uint32_t(capture_taps) << 17u) |
               (uint32_t(greedy) << 18u) | (uint32_t(index_only) << 19u) |
               ((active_rows && active_rows != bucket_rows ? active_rows : 0u) << 20u) |
               (uint32_t(ingest_taps) << 26u) |
               (uint32_t(is_spec_verify && qsa_k_sparse != 0u) << 27u) |
               (uint32_t(fused_spec) << 28u) |
               (uint32_t(short_qsa) << 29u) |
               (uint32_t(row_sampled) << 30u) |
               (uint32_t(sampled_penalties) << 31u);
    }

    uint32_t bucket_rows            = 0u;
    uint32_t active_rows            = 0u;
    uint32_t kv_pos                 = 0u;
    uint32_t seq_len                = 0u;
    uint32_t ring_offset            = 0u;    // Slot stride / ring offset (0 uses dims_.max_seq)
    uint32_t gdn_conv_parity        = 0u;    // Select the active input bank for in-place updates
    uint32_t qsa_k_sparse           = 0u;    // 0 = dense INT4 split-KV; >0 = sparse topk budget
    bool     has_initial_state      = true;  // True when kv_pos > 0 (loads PLE/GDN conv history)
    // Fail-closed decline flags for unsupported modes (returns false with empty err):
    bool     is_spec_verify         = false;
    bool     has_steering           = false;
    bool     has_dummy_slots        = false;  // Legacy callers cannot describe a safe suffix.
    uint64_t dummy_slot_mask        = 0ULL;
    bool     use_fwht_kv            = false;
    bool     requires_host_sparse   = false;
    // Optional per-step dynamic VA overrides (0 keeps workspace default):
    uint64_t token_ids_va           = 0ULL;
    uint64_t ple_emb_va             = 0ULL;
    uint64_t positions_va           = 0ULL;
    uint64_t seq_lens_va            = 0ULL;
    uint64_t slot_ids_va            = 0ULL;
    uint64_t gdn_cache_idx_va       = 0ULL;
    uint64_t gdn_has_init_va        = 0ULL;
    uint64_t logits_dst_va          = 0ULL;
};

struct Qwen4StepStats {
    uint32_t layers_executed     = 0u;
    uint64_t hidden_va = 0ULL;
    uint64_t topk_ids_va = 0ULL;
    bool first_launch = false;
    uint32_t gdn_layers_executed = 0u;
    uint32_t qsa_layers_executed = 0u;
    uint32_t chains_submitted    = 0u; // Strictly 1 for unbroken 40-layer chain!
    uint32_t host_breaks         = 0u; // Strictly 0 across all 40 layers + LM head!
    uint32_t op_count               = 0u;
    uint32_t tpc_op_count           = 0u;
    uint32_t mme_op_count           = 0u;
    uint32_t wave_op9_count         = 0u;
    uint32_t verify_op_count        = 0u;
    uint32_t accept_commit_op_count = 0u;
    uint32_t draft_op_count         = 0u;
    bool     fused_spec             = false;
    uint64_t total_patches          = 0ULL;
    double   patch_us               = 0.0;
    double   step_us                = 0.0;
};

// ============================================================================
// 6. Unbroken 40-Layer Direct-SCAL Chain Builder (`build_full_decode_chain_ops`)
// ============================================================================

namespace detail_dag {

using SobTracker = Qwen4SobTracker;

// ---- The decode step as rows of the core part (banz/core/chain/step_rows.hpp) ----
//
// Each launch below is a row: kernel, tensors, words, spread and the rows it runs after. Slots (round robin), waits,
// grids and the matrix footprints are the core part's.
using rw = ::banz::core::chain::RowTensors<true>;
using ::banz::core::chain::kRowNextSlot;
using ::banz::core::chain::kRowQuiet;
using ::banz::core::chain::RowGrid;
using ::banz::core::chain::RowPlace;
using ::banz::core::chain::RowWords;
using ::banz::core::chain::StepRows;

inline constexpr RowPlace kLargeVlm{.large_vlm = true};

// What the rows of a step read.
struct StepAt {
    uint32_t                     rows;
    const Qwen4DirectDims&       d;
    const Qwen4DirectConfig&     cfg;
    const Qwen4DirectSramLayout& S;
    const Qwen4KernelBank&       kb;
    const Qwen4MmeBank&          mb;
    const Qwen4WorkspaceVas&     ws;
    const Qwen4StepRequest&      plan;
    bool                         f8;      // the dense projections run in FP8
    uint32_t                     tokens;  // a sequence
    uint32_t                     batch;
    bool                         verify;

    ::ge::BlockTpcTensor none(uint32_t n = 128u) const noexcept { return rw::bf16(ws.dummy_va, n); }  // a tensor the kernel leaves unread
    ::ge::BlockTpcTensor h4(uint64_t va) const noexcept { return rw::bf16(va, d.hidden4, rows); }
    ::ge::BlockTpcTensor h1(uint64_t va) const noexcept { return rw::bf16(va, d.hidden_size, rows); }
};

inline uint32_t quant_with(StepRows& r, const StepAt& a, const Qwen4KernelEntry& k, uint64_t in_va, uint64_t f8_va, uint64_t sc_va,
                           uint32_t width, uint32_t after, const RowPlace& at = {}) {
    return r.tpc(k, {rw::bf16(in_va, width, a.rows), a.none(), rw::u8(f8_va, width, a.rows), rw::fp32(sc_va, a.rows)},
                 {2u /*QuantOnly*/, 0u, 0u, 0u, a.rows}, RowGrid::over(a.rows), after, at);
}
inline uint32_t quant_row(StepRows& r, const StepAt& a, uint64_t in_va, uint64_t f8_va, uint64_t sc_va, uint32_t width, uint32_t after) {
    return quant_with(r, a, width <= 4096u && a.kb.slim_swiglu_f8.valid() ? a.kb.slim_swiglu_f8 : a.kb.swiglu_f8quant_full, in_va, f8_va,
                      sc_va, width, after, kLargeVlm);
}

// The scales of an FP8 projection put on its `width` outputs in place.
inline uint32_t post_scale_row(StepRows& r, const StepAt& a, uint64_t out_va, uint64_t w_scale_va, uint64_t x_scale_va, uint32_t width,
                               uint32_t after) {
    const bool per_channel = a.cfg.dense_fp8_per_channel;
    RowGrid    g           = RowGrid::each(width / 128u, a.rows);
    if (g.size[0] * a.rows > kQwen4DirectDefaultTpcCores) {
        g.box[0] = std::max(1u, q4_ceil_div(g.size[0], kQwen4DirectDefaultTpcCores));
        const uint32_t wide = std::max(1u, q4_ceil_div(g.size[0], g.box[0]));
        g.box[1] = std::max(1u, q4_ceil_div(a.rows, std::max(1u, kQwen4DirectDefaultTpcCores / wide)));
    }
    return r.tpc(a.kb.moe_mme_ops,
                 {rw::bf16(out_va, width, a.rows, 1u), rw::fp32(w_scale_va, per_channel ? width : width / 128u, 1u, 1u),
                  rw::i32(a.ws.zero_i32_va, a.rows), rw::fp32(x_scale_va, a.rows), rw::bf16(out_va, width, a.rows), a.none(16u)},
                 {2u /*mode=2 post_scale*/, width, a.rows, 1u /*num_kb*/, per_channel ? 2u : 0u, 0u}, g, after, kLargeVlm);
}

// GemmaRMSNorm of the 4 streams, a stream a unit.
inline uint32_t norm4_row(StepRows& r, const StepAt& a, uint64_t in_va, uint32_t in_step, uint64_t gamma_va, uint64_t out_va, uint32_t after) {
    return r.tpc(a.kb.hc_ops, {rw::bf16.step(in_va, a.d.hidden4, a.rows, in_step), rw::bf16(gamma_va, a.d.hidden4), a.none(), a.h4(out_va)},
                 {7u /*grouped_rmsnorm_1p*/, a.d.hidden_size, a.d.rms_norm_eps}, RowGrid::rows_of(a.d.hc_mult, a.rows, 6u), after);
}

// ---- HyperConnection Pre-Mix (`h_norm -> mixed` [+ `hc_inj`]) ----

struct MixAt {
    const Qwen4HcWeights& hc;
    bool                  inj   = true;  // also the 4 injection weights
    uint32_t              after = 0u;
    uint64_t              tap   = 0ULL;  // also copy `mixed` there where the form can
};
struct MixReady {
    uint32_t mixed  = 0u;
    uint32_t inj    = 0u;
    bool     tapped = false;
};

inline bool use_tiled_mix(uint32_t rows, const Qwen4DirectConfig& cfg, const Qwen4KernelBank& kb,
                          const Qwen4HcWeights& hc) {
    return !cfg.dense_fp8_mme && rows >= 2 && cfg.use_hc_pre_mix_t8 && kb.hc_pre_mix_t8.valid() && hc.w_up_t;
}

inline bool combined_injection(const Qwen4HcWeights& hc, const Qwen4DirectDims& d,
                               const Qwen4MmeBank& mb, uint32_t rows, bool dense_fp8 = false) {
    return !dense_fp8 && rows >= 2 && hc.w_inj == hc.w_down + 2ULL * d.hidden4 * d.hc_lowrank &&
           Qwen4MmeBank::tmpl_ready(mb.hc_down_inj);
}

inline ::ge::BlockTpcTensor tap_tensor(const StepAt& a, uint64_t tap) noexcept {
    return tap ? rw::bf16.step(tap, a.d.hidden_size, a.rows, 5u * a.d.hidden_size) : a.none(16u);
}

inline uint32_t mix_act_row(StepRows& r, const StepAt& a, uint32_t in_step, uint64_t out_va, uint32_t after) {
    const uint32_t low = a.d.hc_lowrank;
    return r.tpc(a.kb.hc_act.valid() ? a.kb.hc_act : a.kb.hc_ops,
                 {rw::bf16.step(a.S.hc_dn, low, a.rows, in_step), a.none(), a.none(), rw::bf16(out_va, low, a.rows)},
                 {0u /*silu_scale*/, 1u /*split_k*/, a.d.hc_silu_scale}, RowGrid::rows_of(q4_ceil_div(low, 128u), a.rows, 12u), after);
}

inline uint32_t mix_mean_row(StepRows& r, const StepAt& a, uint64_t tap, uint32_t after) {
    return r.tpc(tap ? a.kb.hc_mean_tap : a.kb.hc_mean.valid() ? a.kb.hc_mean : a.kb.hc_ops,
                 {a.h4(a.S.hc_up), a.h4(a.S.h_norm), tap ? tap_tensor(a, tap) : a.none(), a.h1(a.S.mixed)},
                 {tap ? 9u /*hc_gated_mean4 + write_tap*/ : 1u /*hc_gated_mean4*/, a.d.hidden_size, a.d.hc_mean_scale},
                 RowGrid::units(a.d.hidden_size / 128u, a.rows), after);
}

// All FP8: quant, down (its scale and the activation in one launch where the kernel is loaded), up, gated mean.
inline MixReady mix_rows_f8(StepRows& r, const StepAt& a, const MixAt& m) {
    const auto&    d   = a.d;
    const auto&    S   = a.S;
    const auto&    hc  = m.hc;
    const uint32_t low = d.hc_lowrank;
    const bool     per_channel = a.cfg.dense_fp8_per_channel;
    MixReady       out{};
    if (m.inj) out.inj = r.mme(a.mb.hc_w_inj, S.h_norm, hc.w_inj, S.hc_inj, m.after);
    const uint32_t codes = quant_row(r, a, S.h_norm, S.h_norm_f8, S.h_norm_sc, d.hidden4, m.after);
    uint32_t       down  = r.mme(a.mb.hc_w_down_f8, S.h_norm_f8, hc.w_down, S.hc_dn, codes);
    if (!per_channel && a.kb.hc_silu_f8.valid()) {
        down = r.tpc(a.kb.hc_silu_f8, {rw::bf16(S.hc_dn, low, a.rows), rw::fp32(hc.w_down_sc, low / 128u), rw::fp32(S.h_norm_sc, a.rows),
                                       rw::u8(S.hc_dn_f8, low, a.rows), rw::fp32(S.hc_dn_sc, a.rows)},
                     {low, d.hc_silu_scale}, RowGrid::rows_of(1u, a.rows, kQwen4DirectDefaultTpcCores), down);
    } else {
        down = post_scale_row(r, a, S.hc_dn, hc.w_down_sc, S.h_norm_sc, low, down);
        down = quant_row(r, a, S.hc_dn, S.hc_dn_f8, S.hc_dn_sc, low, mix_act_row(r, a, low, S.hc_dn, down));
    }
    const uint32_t up = r.mme(a.mb.hc_w_up_f8, S.hc_dn_f8, hc.w_up, S.hc_up, down);
    if (!a.kb.hc_gmean_f8sc.valid()) {
        out.mixed = mix_mean_row(r, a, 0ULL, post_scale_row(r, a, S.hc_up, hc.w_up_sc, S.hc_dn_sc, d.hidden4, up));
        return out;
    }
    out.mixed = r.tpc(a.kb.hc_gmean_f8sc,
                      {a.h4(S.hc_up), a.h4(S.h_norm), rw::fp32(hc.w_up_sc, per_channel ? d.hidden4 : d.hidden4 / 128u),
                       rw::fp32(S.hc_dn_sc, a.rows), a.h1(S.mixed), tap_tensor(a, m.tap)},
                      {d.hidden_size, (m.tap ? 1u : 0u) | (per_channel ? 2u : 0u), d.hc_mean_scale},
                      RowGrid::units(d.hidden_size / 128u, a.rows), up);
    out.tapped = m.tap != 0ULL;
    return out;
}

// One row in two vector launches over all 24 engines, FP8 weights: partial sums, then the mix from them.
inline MixReady mix_rows_t1(StepRows& r, const StepAt& a, const MixAt& m) {
    constexpr uint32_t kSplits = 24u;
    const auto&    d   = a.d;
    const auto&    S   = a.S;
    const uint32_t inj = m.inj ? 4u /*COMPUTE_INJ*/ : 0u;
    const std::vector<::ge::BlockTpcTensor> t = {
        rw::bf16(S.h_norm, d.hidden4, 1u), rw::u8(m.hc.w_down_f8, d.hc_lowrank, d.hidden4), rw::fp32(m.hc.w_down_f8_sc, d.hc_lowrank / 128u, 1u),
        rw::bf16(m.inj ? m.hc.w_inj_kfast : a.ws.dummy_va, d.hidden4, d.hc_mult),
        rw::u8(m.hc.w_up_f8_i4, 256u, d.hc_lowrank, d.hidden_size / 64u), rw::fp32(m.hc.w_up_f8_sc, d.hidden4 / 128u, 1u),
        rw::fp32(S.hc_part_dn, d.hc_lowrank, kSplits), rw::fp32(S.hc_part_inj, d.hc_mult, kSplits), rw::bf16(S.hc_dn, d.hc_lowrank, 1u),
        rw::bf16(S.hc_inj, d.hc_mult, 1u), rw::bf16(S.mixed, d.hidden_size, 1u), rw::bf16(a.ws.dummy_va, d.hidden_size, 1u)};
    const auto pass = [&](uint32_t mode, uint32_t flags, const RowGrid& g, uint32_t after) {
        return r.tpc(a.kb.hc_pre_mix_t1_fp8, t, {mode, d.hidden_size, d.hc_lowrank, kSplits, flags, d.hc_silu_scale, d.hc_mean_scale}, g,
                     after, kLargeVlm);
    };
    const uint32_t parts = pass(0u, inj, RowGrid::over(kSplits), m.after);
    const uint32_t mixed = pass(1u, 1u /*FROM_PARTIALS*/ | 2u /*WUP_INTERLEAVED4*/ | inj, RowGrid::each(d.hidden_size / 64u), parts);
    return {mixed, m.inj ? mixed : 0u, false};
}

// BF16: down (with the injection columns behind it where the weights lie side by side), activation, up, gated mean; the
// tiled form runs all behind `down` in one vector launch.
inline MixReady mix_rows_bf16(StepRows& r, const StepAt& a, const MixAt& m) {
    const auto&    d        = a.d;
    const auto&    S        = a.S;
    const bool     combined = m.inj && combined_injection(m.hc, d, a.mb, a.rows, a.cfg.dense_fp8_mme);
    const uint32_t step     = d.hc_lowrank + (combined ? d.hc_mult : 0u);
    MixReady       out{};
    const uint32_t down = r.mme(combined ? a.mb.hc_down_inj : a.mb.hc_w_down, S.h_norm, m.hc.w_down, S.hc_dn, m.after);
    if (m.inj && !combined) out.inj = r.mme(a.mb.hc_w_inj, S.h_norm, m.hc.w_inj, S.hc_inj, m.after);
    if (use_tiled_mix(a.rows, a.cfg, a.kb, m.hc)) {
        const uint32_t units = d.hidden_size / 128u;
        out.mixed  = r.tpc(a.kb.hc_pre_mix_t8, {rw::bf16.step(S.hc_dn, d.hc_lowrank, a.rows, step), rw::bf16(m.hc.w_up_t, d.hidden4, d.hc_lowrank),
                                                a.h4(S.h_norm), a.h1(S.mixed), tap_tensor(a, m.tap)},
                           {d.hidden_size, d.hc_lowrank, a.rows, m.tap ? 1u : 0u, d.hc_silu_scale, d.hc_mean_scale},
                           {{units, a.rows, 1u}, {1u, std::min(8u, a.rows), 1u}}, down, kLargeVlm);
        out.tapped = m.tap != 0ULL;
        return out;
    }
    // Preserve the injection columns while compacting the activated low-rank rows.
    const uint64_t activated = combined ? S.mixed : S.hc_dn;
    const uint32_t up = r.mme(a.mb.hc_w_up, activated, m.hc.w_up, S.hc_up, mix_act_row(r, a, step, activated, down));
    out.tapped = m.tap != 0ULL && a.cfg.op_diet_hc_tap && a.kb.hc_mean_tap.valid();
    out.mixed  = mix_mean_row(r, a, out.tapped ? m.tap : 0ULL, up);
    return out;
}

inline MixReady mix_rows(StepRows& r, const StepAt& a, const MixAt& m) {
    if (a.f8 && m.hc.w_down_sc != 0ULL && m.hc.w_up_sc != 0ULL && Qwen4MmeBank::tmpl_ready(a.mb.hc_w_down_f8) &&
        Qwen4MmeBank::tmpl_ready(a.mb.hc_w_up_f8)) {
        return mix_rows_f8(r, a, m);
    }
    if (!a.cfg.dense_fp8_mme && a.rows == 1u && a.cfg.use_hc_pre_mix_t1_fp8 && a.kb.hc_pre_mix_t1_fp8.valid() && m.hc.has_t1_fp8(m.inj)) {
        return mix_rows_t1(r, a, m);
    }
    return mix_rows_bf16(r, a, m);
}

// ---- The block's end: injection into the 4 streams [+ the next block's grouped norm] ----

struct PostAt {
    bool     shared    = false;  // add the gated shared expert (`gate_va`) first
    uint64_t gate_va   = 0ULL;
    uint64_t gamma_va  = 0ULL;   // the next block's norm weight
    bool     norm      = true;   // also compute that norm
    bool     combined  = false;  // the injection weights lie behind the low-rank rows
    bool     per_route = false;  // the routed experts' outputs still lie one a route
};

// `banz_qwen4_mega_post_f8_bf16` Mode 0 (streams + partial sums) and Mode 1 (reduce + norm), 24 parts a row.
inline uint32_t post_mega_rows(StepRows& r, const StepAt& a, const PostAt& p, const ::ge::BlockTpcTensor& inj, uint32_t after) {
    constexpr uint32_t kParts = 24u; // 6 TPCs/stream -> saturates all 24 TPCs at R=1..32
    const auto&    d     = a.d;
    const auto&    S     = a.S;
    const uint64_t none  = a.ws.dummy_va;
    const uint32_t shared = p.shared ? 1u : 0u;
    const std::vector<::ge::BlockTpcTensor> t = {
        a.h4(S.h_res), a.h1(S.sub_out), a.h1(p.shared ? S.sh_out : none), a.h1(p.shared ? S.mixed : none),
        rw::bf16(p.shared ? p.gate_va : none, d.hidden_size, 1u), inj, rw::bf16(p.gamma_va, d.hidden4), a.h4(S.h_res), a.h4(S.h_norm),
        rw::u8(none, 16u), rw::fp32(none, 16u), rw::fp32(S.mega_ss_part, kParts, a.rows), rw::fp32(S.mega_amax_part, kParts, a.rows)};
    const auto pass = [&](uint32_t mode, uint32_t flags, uint32_t wait) {
        return r.tpc(a.kb.mega_post_f8, t, {mode, d.hidden_size, kParts, flags, d.hc_inj_scale, d.rms_norm_eps, d.gemma_w_off},
                     RowGrid::rows_of(kParts, a.rows, 1u), wait);
    };
    const uint32_t streams = pass(0u, shared | (p.norm ? 0u : 32u /*SKIP_STATS*/), after);
    return p.norm ? pass(1u, shared | 4u /*EMIT_BF16*/, streams) : streams;
}

inline uint32_t post_rows(StepRows& r, const StepAt& a, const PostAt& p, uint32_t after) {
    const auto& d = a.d;
    const auto& S = a.S;
    const auto  inj   = p.combined ? rw::bf16.step(S.hc_dn + d.hc_lowrank * 2ULL, d.hc_mult, a.rows, d.hc_lowrank + d.hc_mult)
                                   : rw::bf16(S.hc_inj, d.hc_mult, a.rows);
    const auto  gamma = rw::bf16(p.gamma_va, d.hidden4);
    const RowGrid g   = RowGrid::rows_of(4u, a.rows, 6u);
    if (!p.shared && p.norm && a.kb.hc_post_norm.valid()) {
        return r.tpc(a.kb.hc_post_norm, {a.h4(S.h_res), a.h1(S.sub_out), inj, gamma, a.h4(S.h_res), a.h4(S.h_norm)},
                     {d.hidden_size, d.hc_inj_scale, d.rms_norm_eps, d.gemma_w_off}, g, after);
    }
    if (p.per_route) {
        return r.tpc(a.kb.moe_epilogue,
                     {rw::bf16(S.routed_dn_out, d.hidden_size, d.moe_topk, a.rows), rw::fp32(S.topk_weights, d.moe_topk, a.rows),
                      a.h1(S.mixed), rw::bf16(p.gate_va, d.hidden_size, 1u), a.h1(S.sh_out), a.h4(S.h_res), inj,
                      p.norm ? gamma : a.none(16u), a.h4(S.h_res), p.norm ? a.h4(S.h_norm) : a.none(16u)},
                     {0u, d.hidden_size, d.moe_topk, p.norm, d.hc_inj_scale, d.rms_norm_eps}, g, after);
    }
    return post_mega_rows(r, a, p, inj, after);
}

// Debug (BANZ_QSA_PICK_DUMP): every QSA layer's projection and pick table get card memory of their own, so the host can read them.
inline Qwen4DirectSramLayout idx_dump_layout(Qwen4DirectSramLayout S, const Qwen4DirectDims& d, uint32_t layer) {
    if (d.qsa_idx_dump_va == 0ULL) return S;
    const uint64_t at = d.qsa_idx_dump_va + uint64_t(layer / 4u) * QsaPickDump::kStepLayerBytes;
    S.qsa_idx_qk    = at;
    S.qsa_idx_table = at + QsaPickDump::kStepTableAt;
    return S;
}

// One QSA layer's index step by the model's rule.
struct IdxRuleSite {
    const Qwen4LayerWeights& lw;
    uint64_t ring_va, keys_va, pos_va, slots_va;
    uint32_t slot_cap, rows;
    bool     pick;  // false: only the group keys are kept up to date
};

// Tensors of the two pick launches; the live kernel's mode 3 reads the same buffers in its own order (idx_rule_table_row).
inline std::vector<::ge::BlockTpcTensor> idx_rule_pick_tensors(const Qwen4DirectDims& d, const Qwen4DirectSramLayout& S,
                                                               const Qwen4WorkspaceVas& ws, const IdxRuleSite& at) {
    const uint32_t groups = d.max_seq / d.qsa_idx_kpool, lines = idx_rule::score_width(d.max_seq);
    return {tpc_tensor_3d_fixed_last(S.qsa_idx_q_norm, ::ge::kTpcDtBf16, d.qsa_idx_head_dim, d.qsa_idx_heads, at.rows),
            tpc_tensor_3d_fixed_last(at.keys_va, ::ge::kTpcDtBf16, d.qsa_idx_head_dim, groups, at.slot_cap),
            tpc_tensor_1d(at.pos_va, ::ge::kTpcDtInt32, at.rows),
            tpc_tensor_1d(at.slots_va, ::ge::kTpcDtInt32, at.rows),
            tpc_tensor_2d(ws.qsa_idx_scores_va, ::ge::kTpcDtFp32, lines, at.rows),
            tpc_tensor_2d(ws.qsa_idx_gt_bits_va, ::ge::kTpcDtUint32, lines / 32u, at.rows),
            tpc_tensor_2d(ws.qsa_idx_eq_bits_va, ::ge::kTpcDtUint32, lines / 32u, at.rows),
            tpc_tensor_2d(ws.qsa_idx_tau_meta_va, ::ge::kTpcDtInt32, 4u, at.rows),
            tpc_tensor_2d(S.qsa_idx_table, ::ge::kTpcDtInt32, d.qsa_idx_table_width(), at.rows),
            tpc_tensor_1d(S.qsa_idx_seen, ::ge::kTpcDtInt32, at.rows)};
}

inline uint32_t idx_rule_table_row(StepRows& r, const StepAt& a, const Qwen4DirectSramLayout& S, const IdxRuleSite& at,
                                   const std::vector<::ge::BlockTpcTensor>& t, uint32_t after) {
    const auto& d    = a.d;
    const auto  ln   = rw::bf16(at.lw.qsa_idx_q_ln_va, d.qsa_idx_head_dim);
    const auto  ring = rw::bf16(at.ring_va, d.qsa_idx_head_dim, idx_rule::kRing, at.slot_cap);
    return r.tpc(a.kb.qsa_sparse_idx,
                 {rw::bf16(S.qsa_idx_qk, d.qsa_idx_qk_dim, at.rows), ln, ln, t[0], ring, t[1], t[9], t[3], t[4], t[5], t[6], t[7], t[8]},
                 {3u, at.rows, 1u, d.qsa_idx_topk, 0u /*no group is forced*/, 1u, d.rms_norm_eps, d.gemma_w_off,
                  1.0f / static_cast<float>(d.qsa_idx_head_dim)},
                 RowGrid::over(at.rows), after);
}

// Keys (and queries) of the step's rows, then scores, threshold and the pick table. Returns what the attention waits for.
inline uint32_t idx_rule_rows(StepRows& r, const StepAt& a, const Qwen4DirectSramLayout& S, const IdxRuleSite& at, uint32_t after) {
    const auto&    d    = a.d;
    const auto     pick = idx_rule_pick_tensors(d, S, a.ws, at);
    const uint32_t keys = r.tpc(a.kb.qsa_idx_rule,
        {rw::bf16(S.qsa_idx_qk, d.qsa_idx_qk_dim, at.rows), rw::bf16(at.lw.qsa_idx_q_ln_va, d.qsa_idx_head_dim),
         rw::bf16(at.lw.qsa_idx_k_ln_va, d.qsa_idx_head_dim), rw::fp32(a.ws.rope_table_va, 128u, d.max_seq), pick[0],
         rw::bf16(at.ring_va, d.qsa_idx_head_dim, idx_rule::kRing, at.slot_cap), pick[1], pick[2], pick[3]},
        {at.rows, 0u, idx_rule::step_flags(at.pick), d.rms_norm_eps}, RowGrid::over(at.rows), after);
    if (!at.pick) return keys;
    const uint32_t splits = std::max(1u, kQwen4DirectDefaultTpcCores / std::min(at.rows, 24u));
    const uint32_t score  = r.tpc(a.kb.qsa_idx_pick, pick, {0u, at.rows, splits, d.qsa_idx_topk}, RowGrid::each(splits, at.rows), keys);
    const uint32_t mark   = r.tpc(a.kb.qsa_idx_pick, pick, {1u, at.rows, splits, d.qsa_idx_topk}, RowGrid::over(at.rows), score);
    return idx_rule_table_row(r, a, S, at, pick, mark);
}

// The fused spec stage 2 launch: the pinned 1-TPC on-card accept, CoW slot selector and DF2 metadata writer.
inline ::ge::TpcLaunchParams fused_spec_accept_launch(const Qwen4KernelEntry& k, const Qwen4DirectDims& d,
                                                      const Qwen4WorkspaceVas& ws, uint64_t tok_ids_va,
                                                      uint32_t tokens, bool row_top64) {
    const uint32_t ctrl_words =
        (tokens > kQwen4FusedSpecMaxBlk) ? kQwen4FusedSpecCtrlWordsV2 : kQwen4FusedSpecCtrlWords;
    return ::banz::core::chain::tpc_op_3d(
               ::banz::core::chain::row_kernel(k),
               {tpc_tensor_1d(tok_ids_va, ::ge::kTpcDtInt32, tokens),
                tpc_tensor_1d(ws.samp_tok_va, ::ge::kTpcDtInt32, tokens),
                tpc_tensor_1d(ws.fused_spec_ctrl_va, ::ge::kTpcDtInt32, ctrl_words),
                tpc_tensor_1d(ws.fused_spec_out_va, ::ge::kTpcDtInt32, kQwen4FusedSpecOutWords),
                tpc_tensor_2d(ws.df2_meta_va, ::ge::kTpcDtInt32, 4u, tokens),
                tpc_tensor_1d(ws.df2_blk_pos_va, ::ge::kTpcDtInt32, tokens),
                tpc_tensor_1d(ws.df2_blk_ids_va, ::ge::kTpcDtInt32, tokens),
                tpc_tensor_1d(ws.df2_bonus_va, ::ge::kTpcDtInt32, 1u),
                tpc_tensor_1d(ws.df2_cur_pos_va, ::ge::kTpcDtInt32, 1u),
                tpc_tensor_1d(ws.fused_spec_cow_out_va, ::ge::kTpcDtInt32, kQwen4FusedSpecCowOutWords),
                row_top64 ? tpc_tensor_2d(ws.row_cand_ids_va, ::ge::kTpcDtInt32, 64u, tokens)
                          : tpc_tensor_1d(ws.dummy_va, ::ge::kTpcDtInt32, 16u)},
               {d.vocab_size, uint32_t(row_top64)}, {1u, 1u, 1u}, {1u, 1u, 1u}, 0u, -1)
        .tpc;
}

// The fused spec stage 3 launch: the on-card layer 1 PLE 9-row state commit reading `acc` from `accept_out[1]`.
inline ::ge::TpcLaunchParams fused_spec_ple_commit_launch(const Qwen4KernelEntry& k, const Qwen4DirectDims& d,
                                                          const Qwen4WorkspaceVas& ws, uint64_t ple_state_va,
                                                          uint32_t ple_init_srf, uint32_t tokens) {
    const uint32_t ple_tiles = d.hidden4 / 128u;
    const uint32_t ple_box0  = std::max(1u, q4_ceil_div(ple_tiles, kQwen4DirectDefaultTpcCores));
    return ::banz::core::chain::tpc_op_3d(
               ::banz::core::chain::row_kernel(k),
               {tpc_tensor_3d_fixed_last(ws.ple_save_va, ::ge::kTpcDtBf16, d.hidden4, tokens, 1u),
                tpc_tensor_3d_fixed_last(ple_state_va, ::ge::kTpcDtBf16, d.hidden4, d.ple_conv_slots, 1u),
                tpc_tensor_1d(ws.fused_spec_out_va, ::ge::kTpcDtInt32, kQwen4FusedSpecOutWords)},
               {ple_init_srf, tokens, 1u /*acc_index*/}, {ple_tiles, 1u, 1u}, {ple_box0, 1u, 1u}, 0u, -1)
        .tpc;
}

inline uint64_t step_va(Qwen4PatchTag tag) noexcept { return make_q4_sentinel_va(tag); }
inline uint64_t layer_va(Qwen4PatchTag tag, uint32_t li) noexcept { return make_q4_sentinel_va(tag, static_cast<uint16_t>(li)); }

// Token ids to the first block's normed streams.
inline uint32_t embed_rows(StepRows& r, const StepAt& a, uint64_t gamma_va) {
    const auto&    d   = a.d;
    const auto     table = rw::bf16(a.ws.embed_tokens_va, d.hidden_size, d.vocab_size);
    const auto     ids   = rw::i32(step_va(Qwen4PatchTag::kTokenIdsAddr), a.rows);
    if (a.cfg.op_diet_row1 && a.kb.embed_rep4_norm.valid()) {
        return r.tpc(a.kb.embed_rep4_norm, {table, ids, rw::bf16(gamma_va, d.hidden4), a.h4(a.S.h_res), a.h4(a.S.h_norm)},
                     {d.hidden_size, a.rows, d.rms_norm_eps, d.gemma_w_off}, RowGrid::rows_of(d.hc_mult, a.rows, 6u), 0u);
    }
    const uint32_t parts = a.verify ? 2u : 4u;
    const uint32_t embed = r.tpc(a.kb.embedding_lookup, {table, ids, a.h1(a.S.mixed)}, {a.rows, parts, 1u /*clamp_oob*/, 1.0f},
                                 RowGrid::over(a.rows * parts), 0u);
    const uint32_t rep4  = r.tpc(a.kb.hc_ops, {a.h1(a.S.mixed), a.none(), a.none(), a.h4(a.S.h_res)}, {3u /*repeat4*/, d.hc_mult, 1.0f},
                                 RowGrid::units(d.hidden_size / 128u, a.rows), embed);
    return norm4_row(r, a, a.S.h_res, d.hidden4, gamma_va, a.S.h_norm, rep4);
}

// ---- Layer 1 PLE / Engram injection, before that layer's attention norm ----

// The embedding's key and value projections: where they lie and what the rows behind them wait for.
struct PleKv {
    uint64_t k_va = 0ULL, v_va = 0ULL;
    uint32_t k_step = 0u, v_step = 0u;
    uint32_t k = 0u, v = 0u;
};

inline PleKv ple_project_rows(StepRows& r, const StepAt& a, uint32_t after) {
    const auto&    d = a.d;
    const auto&    S = a.S;
    const auto&    w = a.ws.ple_w;
    const uint64_t emb   = step_va(Qwen4PatchTag::kPleEmbAddr);
    const uint32_t width = d.hidden4 + d.hidden_size; // 10240
    const PleKv    joined{S.gdn_qkvz, S.gdn_qkvz + uint64_t(d.hidden4) * 2ULL, width, width};
    PleKv          out{S.ple_k, S.ple_v, d.hidden4, d.hidden_size};
    const auto     ready = [](const ::ge::MmeDescriptorTemplate& t) { return Qwen4MmeBank::tmpl_ready(t); };
    if (a.f8 && w.kv_fused != 0ULL && w.kv_sc != 0ULL && ready(a.mb.ple_kv_f8)) {
        const uint32_t codes = quant_row(r, a, emb, S.mixed_f8, S.mixed_sc, d.hidden_size, after);
        out   = joined;
        out.k = out.v = post_scale_row(r, a, S.gdn_qkvz, w.kv_sc, S.mixed_sc, width,
                                       r.mme(a.mb.ple_kv_f8, S.mixed_f8, w.kv_fused, S.gdn_qkvz, codes));
    } else if (a.f8 && w.key_sc != 0ULL && w.val_sc != 0ULL && ready(a.mb.ple_key_f8) && ready(a.mb.ple_val_f8)) {
        const uint32_t codes = quant_row(r, a, emb, S.mixed_f8, S.mixed_sc, d.hidden_size, after);
        const uint32_t key   = r.mme(a.mb.ple_key_f8, S.mixed_f8, w.key_proj, S.ple_k, codes);
        const uint32_t value = r.mme(a.mb.ple_val_f8, S.mixed_f8, w.value_proj, S.ple_v, codes);
        out.k = post_scale_row(r, a, S.ple_k, w.key_sc, S.mixed_sc, d.hidden4, key);
        out.v = post_scale_row(r, a, S.ple_v, w.val_sc, S.mixed_sc, d.hidden_size, value);
    } else if (!a.f8 && a.cfg.op_diet_row5 && w.kv_fused != 0ULL && ready(a.mb.ple_kv)) {
        out   = joined;
        out.k = out.v = r.mme(a.mb.ple_kv, emb, w.kv_fused, S.gdn_qkvz, after);
    } else {
        out.k = r.mme(a.mb.ple_key, emb, w.key_proj, S.ple_k, after);
        out.v = r.mme(a.mb.ple_val, emb, w.value_proj, S.ple_v, after);
    }
    return out;
}

// The gated value through the causal convolution over the last tokens; returns the convolution's bit.
inline uint32_t ple_gate_conv_rows(StepRows& r, const StepAt& a, const PleKv& kv, uint32_t after) {
    const auto&    d      = a.d;
    const auto&    S      = a.S;
    const uint64_t normed = a.verify ? a.ws.ple_save_va : S.ple_gvn;
    const uint32_t gate   = r.tpc(a.kb.ple_gate,
        {a.h4(S.ple_k), a.h4(S.ple_qn), rw::bf16.step(kv.v_va, d.hidden_size, a.rows, kv.v_step), a.none(), a.h4(S.ple_gv)},
        {0u /*signed_sqrt_gate*/, d.hidden_size, 1.0f / std::sqrt(static_cast<float>(d.hidden_size)), d.rms_norm_eps},
        RowGrid::each(d.hc_mult, a.rows), after | kv.v);
    const uint32_t norm = norm4_row(r, a, S.ple_gv, d.hidden4, a.ws.ple_w.norm_conv, normed, gate);
    return r.tpc(a.kb.ple_conv1d_d3,
        {rw::bf16(normed, d.hidden4, a.tokens, a.batch), rw::bf16(a.ws.ple_w.conv_t, d.hidden4, d.ple_conv_kernel),
         rw::bf16(step_va(Qwen4PatchTag::kPleStateAddr), d.hidden4, d.ple_conv_slots, a.batch), rw::bf16(S.ple_conv, d.hidden4, a.tokens, a.batch)},
        ::banz::decode::CausalConv{make_q4_sentinel_srf(Qwen4PatchTag::kPleHasInitSrf), a.tokens, a.verify ? -1 : 0}.srfs(),
        RowGrid::units(d.hidden4 / 128u, a.batch), norm);
}

inline uint32_t ple_rows(StepRows& r, const StepAt& a, uint64_t next_gamma_va, uint32_t after) {
    const auto& d     = a.d;
    const auto& S     = a.S;
    const auto& w     = a.ws.ple_w;
    const bool  fused = a.cfg.op_diet_row5 && a.kb.ple_fuse.valid();
    const PleKv kv    = ple_project_rows(r, a, after);
    uint32_t    norms = 0u;
    if (fused) {  // both norms in one launch
        norms = r.tpc(a.kb.ple_fuse, {rw::bf16.step(kv.k_va, d.hidden4, a.rows, kv.k_step), a.h4(S.h_res), rw::bf16(w.norm_key, d.hidden4),
                                      rw::bf16(w.norm_query, d.hidden4), a.h4(S.ple_k), a.h4(S.ple_qn)},
                      {0u /*mode=0 dual_norm_kq*/, d.hidden_size, d.rms_norm_eps, d.gemma_w_off},
                      RowGrid::rows_of(2u * d.hc_mult, a.rows, 3u), kv.k | after);
    } else {
        norms = norm4_row(r, a, kv.k_va, kv.k_step, w.norm_key, S.ple_k, kv.k);
        norms |= norm4_row(r, a, S.h_res, d.hidden4, w.norm_query, S.ple_qn, after);
    }
    const uint32_t conv = ple_gate_conv_rows(r, a, kv, norms);
    if (fused) {  // the add and the block's norm in one launch
        return r.tpc(a.kb.ple_fuse, {a.h4(S.ple_gv), a.h4(S.ple_conv), a.h4(S.h_res), rw::bf16(next_gamma_va, d.hidden4), a.h4(S.h_res), a.h4(S.h_norm)},
                     {1u /*mode=1 fuse_add_l1_norm*/, d.hidden_size, d.rms_norm_eps, d.gemma_w_off},
                     RowGrid::rows_of(d.hc_mult, a.rows, 6u), conv);
    }
    const uint32_t add = r.tpc(a.kb.ple_gate, {a.h4(S.ple_gv), a.h4(S.ple_conv), a.h4(S.h_res), a.none(), a.h4(S.h_res)},
                               {1u /*fuse_add*/, 1u, 1.0f, d.rms_norm_eps}, RowGrid::units(d.hidden4 / 128u, a.rows), conv);
    return norm4_row(r, a, S.h_res, d.hidden4, next_gamma_va, S.h_norm, add);
}

// ---- Token mixer, recurrent (GDN): qkvz || ab -> 24-engine kernel -> out ----

struct GdnIn {
    bool     packed = false;  // ab lies behind qkvz in each row
    uint32_t step   = 0u;     // of a qkvz row
    uint32_t ready  = 0u;
};

inline GdnIn gdn_project_rows(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, bool f8, uint32_t after) {
    const auto& d = a.d;
    const auto& S = a.S;
    GdnIn       in{};
    in.packed = !f8 && lw.gdn_qkvz_ab_va && Qwen4MmeBank::tmpl_ready(a.mb.gdn_qkvz_ab);
    in.step   = d.gdn_qkvz_dim + (in.packed ? d.gdn_ab_dim : 0u);
    if (f8) {
        const uint32_t codes = quant_row(r, a, S.mixed, S.mixed_f8, S.mixed_sc, d.hidden_size, after);
        in.ready = r.mme(a.mb.gdn_ab, S.mixed, lw.gdn_ab_va, S.gdn_ab, after);
        in.ready |= post_scale_row(r, a, S.gdn_qkvz, lw.gdn_qkvz_sc, S.mixed_sc, d.gdn_qkvz_dim,
                                   r.mme(a.mb.gdn_qkvz_f8, S.mixed_f8, lw.gdn_qkvz_va, S.gdn_qkvz, codes));
        return in;
    }
    in.ready = r.mme(in.packed ? a.mb.gdn_qkvz_ab : a.mb.gdn_qkvz, S.mixed, in.packed ? lw.gdn_qkvz_ab_va : lw.gdn_qkvz_va, S.gdn_qkvz, after);
    if (!in.packed) in.ready |= r.mme(a.mb.gdn_ab, S.mixed, lw.gdn_ab_va, S.gdn_ab, after);
    return in;
}

inline const Qwen4KernelEntry& gdn_kernel(const StepAt& a) noexcept {
    const auto& c = a.cfg;
    if (c.p3_gdn_tile4_cow && c.gdn_tile4_w2 && a.kb.gdn_tile4_cow_w2.valid() && a.verify &&
        (a.rows <= 8u || (c.gdn_w2_batched && gdn_w2_batched_fits(a.tokens)))) {
        return a.kb.gdn_tile4_cow_w2;
    }
    return c.p3_gdn_tile4_cow && a.kb.gdn_tile4_cow.valid() ? a.kb.gdn_tile4_cow : a.kb.gdn_mega_24tpc;
}

inline uint32_t gdn_core_row(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, uint32_t li, const GdnIn& in, bool halves) {
    const auto&    d     = a.d;
    const auto&    S     = a.S;
    const uint32_t B     = a.batch;
    const uint32_t flags = a.verify ? (halves ? 27u /*SILU|GATING|SPLIT_HV|SPLIT_V2*/ : 15u) : 7u;
    const uint64_t cow   = a.plan.unified_conv ? lw.gdn_conv_state_a_va : lw.conv_cow_va;
    const auto     table = [&](uint64_t va) { return a.verify ? rw::i32(va, d.cow_stride, B) : rw::i32(a.ws.dummy_va, 1u, 1u); };
    return r.tpc(gdn_kernel(a),
        {rw::bf16.step(S.gdn_qkvz, d.gdn_qkvz_dim, a.rows, in.step), rw::bf16(lw.gdn_conv_w_va, d.gdn_qkv_dim, d.gdn_conv_kernel),
         rw::bf16(layer_va(Qwen4PatchTag::kGdnConvInAddr, li), d.gdn_qkv_dim, 3u, B),
         a.verify ? rw::bf16(cow, d.gdn_qkv_dim, 3u, a.plan.unified_conv ? d.gdn_conv_total_slots : d.conv_cow_slots)
                  : rw::bf16(a.ws.dummy_va, 128u, 3u, 1u),
         table(step_va(Qwen4PatchTag::kConvTableAddr)),
         rw::bf16.step(in.packed ? S.gdn_qkvz + 2ULL * d.gdn_qkvz_dim : S.gdn_ab, d.gdn_ab_dim, a.rows, in.packed ? in.step : d.gdn_ab_dim),
         rw::fp32(lw.gdn_a_log_va, d.gdn_v_heads), rw::fp32(lw.gdn_dt_bias_va, d.gdn_v_heads),
         rw::fp32(lw.gdn_ssm_state_va, d.gdn_head_dim, d.gdn_val_head_dim, d.gdn_v_heads,
                  d.gdn_ssm_total_slots ? d.gdn_ssm_total_slots : d.max_batch),
         table(a.ws.ssm_table_va), rw::bf16(lw.gdn_norm_va, d.gdn_val_head_dim), rw::bf16(S.gdn_out, d.gdn_out_dim, a.rows),
         rw::i32(a.ws.gdn_query_start_va, B + 1u), rw::i32(step_va(Qwen4PatchTag::kGdnCacheIdxAddr), B),
         rw::i32(step_va(Qwen4PatchTag::kGdnHasInitAddr), B)},
        ::banz::decode::Recurrent{B, d.gdn_qk_heads, d.gdn_v_heads, q4_f32_bits(d.gdn_q_scale), a.verify ? 1u : 0u, -1,
                                  q4_f32_bits(d.rms_norm_eps), 0u, flags}.srfs(),
        RowGrid::each(halves ? 2u : 1u, a.verify ? d.gdn_v_heads : d.gdn_qk_heads, B), in.ready);
}

// Norm and gate of the split form, as a launch of its own.
inline uint32_t gdn_norm_gate_row(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, const GdnIn& in, uint32_t after) {
    const auto&    d     = a.d;
    const uint32_t cells = std::max(1u, q4_ceil_div(d.gdn_v_heads * a.rows, kQwen4DirectDefaultTpcCores));
    const uint32_t box0  = std::min(d.gdn_v_heads, cells);
    const auto     out   = rw::bf16(a.S.gdn_out, d.gdn_out_dim, a.rows);
    const auto     no    = a.none();
    return r.tpc(a.kb.hc_pre_fused,
                 {out, rw::bf16(lw.gdn_norm_va, d.gdn_val_head_dim),
                  rw::bf16.step(a.S.gdn_qkvz + 2ULL * d.gdn_qkv_dim, d.gdn_out_dim, a.rows, in.step), no, no, no, no, no, out, no},
                 {1u /*mode=1 gdn_norm_sig*/, d.gdn_v_heads, 0u, 0u, 0.0f, d.rms_norm_eps},
                 {{d.gdn_v_heads, a.rows, 1u}, {box0, std::max(1u, q4_ceil_div(cells, box0)), 1u}}, after);
}

// The mixer's output projection to `sub_out`, in FP8 when `scale_va` is given.
inline uint32_t mixer_out_rows(StepRows& r, const StepAt& a, const ::ge::MmeDescriptorTemplate& t, uint64_t in_va, uint32_t width,
                               uint64_t w_va, uint64_t scale_va, uint32_t after) {
    const auto& S = a.S;
    if (scale_va == 0ULL) return r.mme(t, in_va, w_va, S.sub_out, after);
    const uint32_t codes = quant_row(r, a, in_va, S.gdn_out_f8, S.gdn_out_sc, width, after);
    return post_scale_row(r, a, S.sub_out, scale_va, S.gdn_out_sc, a.d.hidden_size, r.mme(t, S.gdn_out_f8, w_va, S.sub_out, codes));
}

inline uint32_t gdn_rows(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, uint32_t li, uint32_t after) {
    const bool f8 = a.f8 && lw.gdn_qkvz_sc != 0ULL && lw.gdn_out_sc != 0ULL && Qwen4MmeBank::tmpl_ready(a.mb.gdn_qkvz_f8) &&
                    Qwen4MmeBank::tmpl_ready(a.mb.gdn_out_f8);
    const bool  halves = a.cfg.gdn_split_v2 && a.verify && a.batch == 1u && a.kb.hc_pre_fused.valid();
    const GdnIn in     = gdn_project_rows(r, a, lw, f8, after);
    uint32_t    ready  = gdn_core_row(r, a, lw, li, in, halves);
    if (halves) ready = gdn_norm_gate_row(r, a, lw, in, ready);
    return mixer_out_rows(r, a, f8 ? a.mb.gdn_out_f8 : a.mb.gdn_out, a.S.gdn_out, a.d.gdn_out_dim, lw.gdn_out_va, f8 ? lw.gdn_out_sc : 0ULL,
                          ready);
}

// ---- Token mixer, sparse attention (QSA) ----

// A layer's queries (with their gates), keys and values: where they lie, their row steps, what readers wait for.
struct QsaIn {
    uint64_t q_va = 0ULL, k_va = 0ULL, v_va = 0ULL;
    uint32_t q_step = 0u, kv_step = 0u;
    uint32_t q = 0u, k = 0u, v = 0u;
};

inline QsaIn qsa_project_rows(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, uint32_t after) {
    const auto&    d     = a.d;
    const auto&    S     = a.S;
    const uint32_t width = d.qsa_qg_dim + 2u * d.qsa_kv_dim; // 9216
    const uint64_t k_at  = S.gdn_qkvz + uint64_t(d.qsa_qg_dim) * 2ULL;
    const QsaIn    fused{S.gdn_qkvz, k_at, k_at + uint64_t(d.qsa_kv_dim) * 2ULL, width, width};
    const auto     ready = [](const ::ge::MmeDescriptorTemplate& t) { return Qwen4MmeBank::tmpl_ready(t); };
    const auto     quant = [&] { return quant_row(r, a, S.mixed, S.mixed_f8, S.mixed_sc, d.hidden_size, after); };
    QsaIn          out{S.qsa_qg, S.qsa_k, S.qsa_v, d.qsa_qg_dim, d.qsa_kv_dim};
    const auto     three = [&](const ::ge::MmeDescriptorTemplate& q, const ::ge::MmeDescriptorTemplate& kv, uint64_t x_va, uint32_t wait) {
        out.q = r.mme(q, x_va, lw.qsa_q_va, S.qsa_qg, wait);
        out.k = r.mme(kv, x_va, lw.qsa_k_va, S.qsa_k, wait);
        out.v = r.mme(kv, x_va, lw.qsa_v_va, S.qsa_v, wait);
    };
    if (a.f8 && a.cfg.use_fused_qsa_qkv && lw.qsa_qkv_fused_va != 0ULL && lw.qsa_qkv_sc != 0ULL && ready(a.mb.qsa_qkv_f8)) {
        const uint32_t made = r.mme(a.mb.qsa_qkv_f8, S.mixed_f8, lw.qsa_qkv_fused_va, S.gdn_qkvz, quant());
        out   = fused;
        out.q = out.k = out.v = post_scale_row(r, a, S.gdn_qkvz, lw.qsa_qkv_sc, S.mixed_sc, width, made);
        return out;
    }
    if (a.f8 && lw.qsa_q_sc != 0ULL && lw.qsa_k_sc != 0ULL && lw.qsa_v_sc != 0ULL && ready(a.mb.qsa_q_f8) && ready(a.mb.qsa_kv_f8)) {
        three(a.mb.qsa_q_f8, a.mb.qsa_kv_f8, S.mixed_f8, quant());
        out.q = post_scale_row(r, a, S.qsa_qg, lw.qsa_q_sc, S.mixed_sc, d.qsa_qg_dim, out.q);
        out.k = post_scale_row(r, a, S.qsa_k, lw.qsa_k_sc, S.mixed_sc, d.qsa_kv_dim, out.k);
        out.v = post_scale_row(r, a, S.qsa_v, lw.qsa_v_sc, S.mixed_sc, d.qsa_kv_dim, out.v);
        return out;
    }
    const bool joined = lw.qsa_qkv_fused_va == lw.qsa_q_va && lw.qsa_k_va == lw.qsa_q_va + 2ULL * d.qsa_qg_dim * d.hidden_size &&
                        lw.qsa_v_va == lw.qsa_k_va + 2ULL * d.qsa_kv_dim * d.hidden_size;
    if (!a.f8 && a.cfg.use_fused_qsa_qkv && (a.rows == 1u || joined) && lw.qsa_qkv_fused_va && ready(a.mb.qsa_qkv_fused)) {
        out   = fused;
        out.q = out.k = out.v = r.mme(a.mb.qsa_qkv_fused, S.mixed, lw.qsa_qkv_fused_va, S.gdn_qkvz, after);
        return out;
    }
    three(a.mb.qsa_q, a.mb.qsa_kv, S.mixed, after);
    return out;
}

// The layer's INT4 key and value store.
struct KvStore {
    uint64_t k = 0ULL, k_scale = 0ULL, v = 0ULL, v_scale = 0ULL;
    uint32_t rows     = 0u;     // it holds
    bool     by_table = false;  // the step's rows go where a row table says, not at their positions
};

inline KvStore kv_store(const StepAt& a, uint32_t li) noexcept {
    const bool table = a.d.kv_row_table && a.verify && a.batch > 1u;
    return {layer_va(Qwen4PatchTag::kQsaKCacheAddr, li), layer_va(Qwen4PatchTag::kQsaKScaleAddr, li),
            layer_va(Qwen4PatchTag::kQsaVCacheAddr, li), layer_va(Qwen4PatchTag::kQsaVScaleAddr, li),
            a.d.max_seq * (table ? a.d.max_batch : a.batch), table};
}

// Norm and RoPE of one projection's heads.
inline uint32_t head_norm_row(StepRows& r, const StepAt& a, uint64_t in_va, uint32_t head_step, uint32_t row_step, uint64_t gamma_va,
                              uint64_t out_va, uint32_t heads, uint32_t after) {
    const auto&    d   = a.d;
    const uint64_t pos = step_va(Qwen4PatchTag::kPositionsAddr);
    if (a.ws.head_norm) return r.launch(a.ws.head_norm(in_va, head_step, row_step, gamma_va, out_va, heads, a.rows, pos), after);
    return r.tpc(a.kb.megafused_norm_rope_f8,
                 {rw::bf16.step(in_va, d.qsa_head_dim, heads, head_step, a.rows, row_step), rw::i32(pos, a.rows), rw::bf16(gamma_va, d.qsa_head_dim),
                  rw::fp32(a.ws.rope_table_va, 128u, d.max_seq), rw::bf16(out_va, d.qsa_head_dim, heads, a.rows), a.none(), a.none(), a.none()},
                 {1u, 7u /*norm, rotary, linear output*/, 0u, d.qsa_rotary_dim, d.rms_norm_eps, d.gemma_w_off},
                 {{heads, a.rows, 1u}, {1u, std::max(1u, q4_ceil_div(heads * a.rows, 24u)), 1u}}, after);
}

// Queries and keys normed and turned, keys and values stored in INT4: one launch over 18 owners, or four.
inline uint32_t qsa_store_rows(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, const QsaIn& in, const KvStore& kv) {
    const auto&    d   = a.d;
    const auto&    S   = a.S;
    const uint32_t R   = a.rows, half = d.qsa_kv_dim / 2u, heads = d.qsa_kv_heads;
    const uint64_t pos = step_va(Qwen4PatchTag::kPositionsAddr);
    const auto     k4 = rw::u8(kv.k, half, kv.rows), k4s = rw::fp32(kv.k_scale, heads, kv.rows);
    const auto     v4 = rw::u8(kv.v, half, kv.rows), v4s = rw::fp32(kv.v_scale, heads, kv.rows);
    const auto     values = rw::bf16.step(in.v_va, d.qsa_kv_dim, R, in.kv_step);
    const ::banz::decode::Block     block{a.batch, a.tokens};
    const ::banz::decode::KvScatter scatter{heads, R, kv.rows, kv.by_table ? 0u : block.slot_stride(make_q4_sentinel_srf(Qwen4PatchTag::kRingOffsetSrf)),
                                            kv.by_table ? 1u : a.tokens, a.cfg.int4_kv_swizzled};
    if (a.cfg.op_diet_row2 && a.kb.qsa_prep_kv.valid() && heads == 2u && !kv.by_table) {
        constexpr uint32_t kCores = kQwen4DirectDefaultTpcCores;
        const auto     sc = scatter.srfs(); // {num_tiles, +-rows, total_kv_rows, slot_stride, tokens}
        RowGrid        g  = RowGrid::each(d.qsa_q_heads + 2u, R);
        const uint32_t owners = g.size[0];
        if (owners * R > kCores) {
            g.box[0] = std::min(owners, std::max(1u, q4_ceil_div(owners, std::max(1u, kCores / R))));
            g.box[1] = std::max(1u, q4_ceil_div(R, std::max(1u, kCores / std::max(1u, q4_ceil_div(owners, g.box[0])))));
        }
        return r.tpc(a.kb.qsa_prep_kv,
            {rw::bf16.step(in.q_va, d.qsa_head_dim, d.qsa_q_heads, 2u * d.qsa_head_dim, R, in.q_step),
             rw::bf16.step(in.k_va, d.qsa_head_dim, heads, d.qsa_head_dim, R, in.kv_step), values, rw::bf16(lw.qsa_q_norm_va, d.qsa_head_dim),
             rw::bf16(lw.qsa_k_norm_va, d.qsa_head_dim), rw::i32(pos, R), rw::fp32(a.ws.rope_table_va, 128u, d.max_seq),
             rw::bf16(S.qsa_q, d.qsa_head_dim, d.qsa_q_heads, R), k4, k4s, v4, v4s},
            {d.qsa_q_heads, sc[1], sc[2], sc[3], sc[4], d.rms_norm_eps, d.gemma_w_off, 0u}, g, in.q | in.k | in.v);
    }
    const uint32_t q = head_norm_row(r, a, in.q_va, 2u * d.qsa_head_dim, in.q_step, lw.qsa_q_norm_va, S.qsa_q, d.qsa_q_heads, in.q);
    const uint32_t k = head_norm_row(r, a, in.k_va, d.qsa_head_dim, in.kv_step, lw.qsa_k_norm_va, S.qsa_k, heads, in.k);
    const auto     at = rw::i32(kv.by_table ? step_va(Qwen4PatchTag::kKvRowsAddr) : pos, R);
    const RowGrid  g{{heads, R, 1u}, {heads, std::max(1u, q4_ceil_div(R, 24u)), 1u}};
    const uint32_t stored = r.tpc(a.kb.kv_quant_idx, {rw::bf16(S.qsa_k, d.qsa_kv_dim, R), at, k4, k4s}, scatter.srfs(), g, k);
    return q | stored | r.tpc(a.kb.kv_quant_idx, {values, at, v4, v4s}, scatter.srfs(), g, in.v);
}

// On-card sparse index: this step's group keys, then (not for `index_only`) scores, threshold and the pick table.
inline uint32_t idx_mode_rows(StepRows& r, const StepAt& a, const Qwen4DirectSramLayout& S, const IdxRuleSite& at, uint32_t after) {
    const auto&    d     = a.d;
    const uint32_t H     = d.qsa_idx_head_dim, pools = q4_ceil_div(d.max_seq, d.qsa_idx_kpool), words = q4_ceil_div(pools, 32u);
    const auto     pass  = [&](uint32_t mode, uint64_t pos_or_len_va, uint32_t splits, uint32_t flags, const RowGrid& g, uint32_t wait) {
        return r.tpc(a.kb.qsa_sparse_idx,
            {rw::bf16(S.qsa_idx_qk, d.qsa_idx_qk_dim, a.rows), rw::bf16(at.lw.qsa_idx_q_ln_va, H), rw::bf16(at.lw.qsa_idx_k_ln_va, H),
             rw::bf16(S.qsa_idx_q_norm, H, d.qsa_idx_heads, a.rows), rw::bf16(at.ring_va, H, d.qsa_idx_kpool, at.slot_cap),
             rw::bf16(at.keys_va, H, pools, at.slot_cap), rw::i32(pos_or_len_va, a.rows), rw::i32(at.slots_va, a.rows),
             rw::bf16(a.ws.qsa_idx_scores_va, pools, a.rows), rw::u32(a.ws.qsa_idx_gt_bits_va, words, a.rows),
             rw::u32(a.ws.qsa_idx_eq_bits_va, words, a.rows), rw::i32(a.ws.qsa_idx_tau_meta_va, 4u, a.rows),
             rw::i32(S.qsa_idx_table, d.qsa_idx_topk, a.rows)},
            {mode, a.rows, splits, d.qsa_idx_topk, d.qsa_idx_tail_pools, flags, d.rms_norm_eps, d.gemma_w_off, 1.0f / static_cast<float>(H)},
            g, wait);
    };
    // Verify at B == 1 updates consecutive tokens of one sequence: PREFILL_CHUNK, so each TPC owns a distinct
    // 4-token pool with zero k_ring/k_pool write races.
    const uint32_t flags  = 1u /*USE_SLOT_IDS*/ | (a.verify ? 2u /*PREFILL_CHUNK*/ | (at.pick ? 0u : 4u /*SKIP_Q_NORM*/) : 0u);
    const uint32_t keys   = pass(0u, at.pos_va, 1u, flags, RowGrid::over(a.verify ? q4_ceil_div(a.rows, d.qsa_idx_kpool) + 1u : a.rows), after);
    if (!at.pick) return keys;
    const uint64_t len    = step_va(Qwen4PatchTag::kSeqLensAddr);
    const uint32_t splits = std::max(1u, kQwen4DirectDefaultTpcCores / std::min(a.rows, 24u));
    const uint32_t score  = pass(1u, len, splits, 1u, RowGrid::each(splits, a.rows), keys);
    const uint32_t mark   = pass(2u, len, 1u, 1u, RowGrid::over(a.rows), score);
    return pass(3u, len, 1u, 1u, RowGrid::over(a.rows), mark);
}

// The layer's index step where it runs on the card (decode, and verify where the pick can run); 0 where it does not.
inline uint32_t qsa_index_rows(StepRows& r, const StepAt& a, const Qwen4DirectSramLayout& S, const Qwen4LayerWeights& lw, uint32_t li,
                               uint32_t after) {
    const auto& d  = a.d;
    const auto& ws = a.ws;
    const bool  wanted = a.cfg.use_qsa_sparse_idx &&
                         (!a.verify || ((a.batch == 1u || d.qsa_idx_rule) && (a.plan.index_only || a.plan.qsa_k_sparse != 0u)));
    if (!wanted || !a.kb.qsa_sparse_idx.valid() || !Qwen4MmeBank::tmpl_ready(a.mb.qsa_idx_qk) || lw.qsa_idx_qk_proj_va == 0ULL ||
        ws.qsa_idx_scores_va == 0ULL || ws.qsa_idx_gt_bits_va == 0ULL || ws.qsa_idx_eq_bits_va == 0ULL || ws.qsa_idx_tau_meta_va == 0ULL) {
        return 0u;
    }
    const uint32_t    qk = r.mme(a.mb.qsa_idx_qk, S.mixed, lw.qsa_idx_qk_proj_va, S.qsa_idx_qk, after);
    const IdxRuleSite at{lw, a.verify ? layer_va(Qwen4PatchTag::kQsaIdxKRingAddr, li) : lw.qsa_idx_k_ring_va,
                         a.verify ? layer_va(Qwen4PatchTag::kQsaIdxKPoolAddr, li) : lw.qsa_idx_k_pool_va,
                         step_va(Qwen4PatchTag::kPositionsAddr), step_va(Qwen4PatchTag::kSlotIdsAddr),
                         (a.verify && a.batch == 1u) ? 1u : d.max_batch, a.rows, !a.plan.index_only};
    return d.qsa_idx_rule ? idx_rule_rows(r, a, S, at, qk) : idx_mode_rows(r, a, S, at, qk);
}

// Decode attention over the INT4 store, split over the engines and folded, and the per-head output gate (in the same
// launch where that kernel is loaded).
inline uint32_t qsa_attn_rows(StepRows& r, const StepAt& a, uint64_t picks_va, const QsaIn& in, const KvStore& kv, uint32_t after) {
    const auto&    d     = a.d;
    const auto&    S     = a.S;
    const uint32_t R = a.rows, HD = d.qsa_head_dim, Q = d.qsa_q_heads, KV = d.qsa_kv_heads;
    const bool     gated  = (a.cfg.op_diet_row2 || a.cfg.op_diet_short_qsa) && a.kb.splitkv_int4_gated.valid();
    const uint32_t splits = (a.plan.short_qsa && gated) ? 1u : S.qsa_splits;
    const uint32_t flags  = (a.cfg.int4_kv_swizzled ? 1u : 0u) | (R > 1u ? 4u : 0u) | (gated ? 16u /*Q4SKV_FLAG_FUSE_GATE*/ : 0u);
    const auto     gates  = rw::bf16.step(in.q_va, d.qsa_qg_dim, R, in.q_step);
    std::vector<::ge::BlockTpcTensor> t = {
        rw::bf16(S.qsa_q, HD, Q, R), rw::u8(kv.k, HD / 2u, KV, kv.rows), rw::fp32(kv.k_scale, KV, kv.rows), rw::u8(kv.v, HD / 2u, KV, kv.rows),
        rw::fp32(kv.v_scale, KV, kv.rows), rw::i32(step_va(Qwen4PatchTag::kSlotIdsAddr), R), rw::i32(step_va(Qwen4PatchTag::kSeqLensAddr), R),
        rw::i32(picks_va, d.qsa_idx_table_width(), R), rw::bf16(S.qsa_attn_out, HD, Q, R), rw::fp32(S.qsa_out_part, HD, splits, Q, R),
        rw::fp32(S.qsa_m_part, splits, Q, R), rw::fp32(S.qsa_l_part, splits, Q, R)};
    if (gated) t.push_back(gates);
    const auto pass = [&](uint32_t mode, const RowGrid& g, uint32_t wait) {
        return r.tpc(gated ? a.kb.splitkv_int4_gated : a.kb.splitkv_int4, t,
                     {d.qsa_softmax_scale, mode, splits, Q / KV, make_q4_sentinel_srf(Qwen4PatchTag::kRingOffsetSrf),
                      make_q4_sentinel_srf(Qwen4PatchTag::kQsaKSparseSrf), flags}, g, wait);
    };
    uint32_t ready = pass(0u, RowGrid::each(KV, splits, R), after);
    if (splits > 1u) ready = pass(1u /*LSE finalize*/, RowGrid::each(Q, 1u, R), ready);
    if (gated) return ready;
    const auto out = rw::bf16(S.qsa_attn_out, d.qsa_q_dim, R);
    return r.tpc(a.kb.sigmoid_mul, {out, gates, out}, {2u /*gate_mode=interleaved_per_head*/, HD}, RowGrid::units(d.qsa_q_dim / 128u, R), ready);
}

inline uint32_t qsa_rows(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, uint32_t li, uint32_t after) {
    const Qwen4DirectSramLayout idx = idx_dump_layout(a.S, a.d, li);
    const KvStore  kv    = kv_store(a, li);
    const QsaIn    in    = qsa_project_rows(r, a, lw, after);
    uint32_t       ready = qsa_store_rows(r, a, lw, in, kv);
    ready |= qsa_index_rows(r, a, idx, lw, li, after);
    ready = qsa_attn_rows(r, a, idx.qsa_idx_table, in, kv, ready);
    const bool f8 = a.f8 && lw.qsa_o_sc != 0ULL && Qwen4MmeBank::tmpl_ready(a.mb.qsa_o_f8);
    return mixer_out_rows(r, a, f8 ? a.mb.qsa_o_f8 : a.mb.qsa_o, a.S.qsa_attn_out, a.d.qsa_q_dim, lw.qsa_o_va, f8 ? lw.qsa_o_sc : 0ULL, ready);
}

// ---- MoE: router, shared expert and the FP8 input of the routed experts ----

// Where one layer's MoE front reads and writes, and the slot bits it waits for and hands on.
struct MoeFrontAt {
    uint64_t logits   = 0ULL;
    uint64_t shared   = 0ULL;
    uint64_t topk_ids = 0ULL;
    uint32_t wait_in  = 0u;
    uint32_t wait_routed_in = 0u;  // out: the FP8 input and the picks
    uint32_t wait_sh_done   = 0u;  // out: the shared expert
};

// The planned front of one layer (Qwen4DirectConfig::moe_front_jobs) in place of its hand written launches.
inline bool emit_planned_moe_front(std::vector<::ge::ChainOpSpec>& ops, SobTracker& sob, Qwen4FrontJobs& jobs, bool joint,
                                   const Qwen4DirectSramLayout& S, const Qwen4KernelBank& kb, const Qwen4MmeBank& mb,
                                   const Qwen4LayerWeights& lw, const Qwen4WorkspaceVas& ws, MoeFrontAt& at) {
    const std::map<std::string, uint64_t, std::less<>> buffers = {
        {"ffn_in", S.mixed},          {"router_logits", at.logits},       {"router_shared", at.logits},
        {"shared_gu", at.shared},     {"shared_act", S.sh_act_bf16},      {"shared_out", S.sh_out},
        {"ffn_in_f8", S.mixed_f8},    {"ffn_in_scale", S.mixed_sc},       {"topk_ids", at.topk_ids},
        {"topk_weights", S.topk_weights}, {"expert_hist", S.expert_hist}};
    ::banz::core::chain::JobPorts p;
    p.buffer = [&](std::string_view b) {
        const auto it = buffers.find(b);
        return it != buffers.end() ? it->second : 0ULL;
    };
    p.weight = [&](std::string_view op, std::string_view param) {
        if (param != "B") return ws.dummy_va;  // the unread bias and FP8 weight of the two vector launches
        return op == "shared_gate_up" ? lw.sh_gate_up_va : op == "shared_down" ? lw.sh_down_va : lw.router_w_va;
    };
    p.gemm = [&](std::string_view op) {
        return op == "router_shared_up" ? &mb.router_shared : op == "router_scores" ? &mb.router
             : op == "shared_gate_up"   ? &mb.sh_gate_up    : &mb.sh_down;
    };
    p.kernel = [&](std::string_view k) {
        return ::banz::core::chain::row_kernel(k == ::ge::kMoeFrontPickKernel    ? kb.router_topk_fast
                             : k == ::ge::kMoeFrontQuantKernel ? kb.slim_swiglu_f8
                                                               : kb.swiglu_bf16);
    };
    p.slot             = [&](bool mme) { return mme ? sob.alloc_mme() : sob.alloc_tpc(); };
    p.ready            = {{"ffn_in", at.wait_in}};
    p.sentinel_va_base = kQ4EcbSentinelVaBase;
    ::banz::core::chain::JobWaits        made;
    std::string                          why;
    const ::banz::core::chain::PlannedJob& job = joint ? *jobs.joined : *jobs.split;
    if (!job.emit(p, ops, made, &why)) {
        std::fprintf(stderr, "[PLANNED_JOB] refused: %s\n", why.c_str());
        return false;
    }
    jobs.launches += job.launches();
    at.wait_routed_in = made.at("ffn_in_f8") | made.at("topk_ids");
    at.wait_sh_done   = made.at("shared_out");
    return true;
}

// The router's softmax over all experts to the top 8 and their weights.
inline uint32_t router_topk_row(StepRows& r, const StepAt& a, const MoeFrontAt& at, uint32_t step, uint32_t after) {
    const auto& d = a.d;
    return r.tpc(a.kb.router_topk_fast,
                 {rw::bf16.step(at.logits, d.moe_num_experts, a.rows, step), rw::fp32(a.ws.dummy_va, d.moe_num_experts),
                  rw::i32(at.topk_ids, d.moe_topk, a.rows), rw::fp32(a.S.topk_weights, d.moe_topk, a.rows), rw::i32(a.S.expert_hist, d.moe_num_experts)},
                 {d.moe_topk, 0u /*softmax*/, 1u /*renorm*/, 0u /*no bias*/, d.routed_scale, 0u /*parallel topk*/, 0u, 0u}, RowGrid::over(a.rows),
                 after);
}

inline bool moe_prep_fits(const StepAt& a) noexcept {
    return a.cfg.op_diet_row3 && a.kb.moe_prep.valid() && a.d.moe_num_experts == 256u && a.d.moe_topk == 8u;
}

// Router top 8 and the shared expert's SwiGLU in one launch; with BF16 dense also the FP8 input of the routed experts.
inline uint32_t moe_prep_row(StepRows& r, const StepAt& a, const MoeFrontAt& at, bool f8, uint32_t step, uint32_t after) {
    const auto&    d = a.d;
    const auto&    S = a.S;
    const uint32_t R = a.rows, I = d.shared_inter, jobs = f8 ? 2u : 3u;
    const auto     no = a.none();
    return r.tpc(a.kb.moe_prep,
                 {rw::bf16.step(at.logits, d.moe_num_experts, R, step), rw::bf16.step(at.shared, 2u * I, R, step),
                  f8 ? no : a.h1(S.mixed), rw::i32(at.topk_ids, d.moe_topk, R), rw::fp32(S.topk_weights, d.moe_topk, R),
                  f8 ? no : rw::bf16(S.sh_act_bf16, I, R), f8 ? rw::u8(S.sh_act_f8, I, R) : no, f8 ? rw::fp32(S.sh_act_sc, R) : no,
                  f8 ? no : rw::u8(S.mixed_f8, d.hidden_size, R), f8 ? no : rw::fp32(S.mixed_sc, R)},
                 {d.hidden_size, I, R, f8 ? 3u /*SH_F8 | SKIP_QUANT*/ : 0u, d.routed_scale},
                 {{jobs, R, 1u}, {1u, std::max(1u, q4_ceil_div(jobs * R, kQwen4DirectDefaultTpcCores)), 1u}}, after, kLargeVlm);
}

// FP8 dense: `mixed` is quantized once, for the shared expert and the routed ones.
inline void moe_front_rows_f8(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, MoeFrontAt& at) {
    const auto&    d      = a.d;
    const auto&    S      = a.S;
    const uint32_t I      = d.shared_inter;
    const uint32_t scores = r.mme(a.mb.router, S.mixed, lw.router_w_va, at.logits, at.wait_in);
    const uint32_t codes  = quant_row(r, a, S.mixed, S.mixed_f8, S.mixed_sc, d.hidden_size, at.wait_in);
    const uint32_t up     = post_scale_row(r, a, at.shared, lw.sh_gate_up_sc, S.mixed_sc, 2u * I,
                                           r.mme(a.mb.sh_gate_up_f8, S.mixed_f8, lw.sh_gate_up_va, at.shared, codes));
    at.topk_ids = S.topk_ids;
    uint32_t picks = 0u, act = 0u;
    if (moe_prep_fits(a)) {
        picks = act = moe_prep_row(r, a, at, true, 0u, scores | up);
    } else {
        picks = router_topk_row(r, a, at, 0u, scores);
        act   = r.tpc(a.kb.slim_swiglu_f8, {rw::bf16(at.shared, 2u * I, a.rows), a.none(), rw::u8(S.sh_act_f8, I, a.rows), rw::fp32(S.sh_act_sc, a.rows)},
                      {0u /*SwiGLU->FP8*/, d.swiglu_limit, 1.0f, 0.0f, a.rows}, RowGrid::over(a.rows), up, kLargeVlm);
    }
    at.wait_routed_in = codes | picks;
    at.wait_sh_done   = post_scale_row(r, a, S.sh_out, lw.sh_down_sc, S.sh_act_sc, d.hidden_size,
                                       r.mme(a.mb.sh_down_f8, S.sh_act_f8, lw.sh_down_va, S.sh_out, act));
}

// BF16 dense. `joint`: router and shared up weights lie side by side, one matrix launch does both.
inline void moe_front_rows_bf16(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, bool joint, MoeFrontAt& at) {
    const auto&    d      = a.d;
    const auto&    S      = a.S;
    const uint32_t I      = d.shared_inter, step = joint ? d.moe_num_experts + 2u * I : 0u;
    const uint32_t scores = r.mme(joint ? a.mb.router_shared : a.mb.router, S.mixed, lw.router_w_va, at.logits, at.wait_in);
    const uint32_t up     = joint ? scores : r.mme(a.mb.sh_gate_up, S.mixed, lw.sh_gate_up_va, at.shared, at.wait_in);
    uint32_t       act    = 0u;
    if (moe_prep_fits(a)) {
        act = at.wait_routed_in = moe_prep_row(r, a, at, false, step, scores | up);
    } else {
        // The quant overlaps the router and shared up launches.
        at.wait_routed_in = quant_with(r, a, a.kb.slim_swiglu_f8, S.mixed, S.mixed_f8, S.mixed_sc, d.hidden_size, at.wait_in);
        at.wait_routed_in |= router_topk_row(r, a, at, step, scores);
        const uint32_t units = std::max(1u, I / 128u); // 4
        act = r.tpc(a.kb.swiglu_bf16, {rw::bf16.step(at.shared, 2u * I, a.rows, step), rw::bf16(S.sh_act_bf16, I, a.rows)}, {1.0f, 0.0f, 0.0f, 0u},
                    RowGrid::rows_of(units, a.rows, kQwen4DirectDefaultTpcCores / units), up);
    }
    at.wait_sh_done = r.mme(a.mb.sh_down, S.sh_act_bf16, lw.sh_down_va, S.sh_out, act);
}

// ---- Routed experts ----

struct Routed {
    uint32_t ready     = 0u;
    bool     per_route = false;  // the outputs still lie one a route: the block's end adds them up
};

// The weights both projections read: one FP8 matrix and one scale grid an expert.
inline ::ge::BlockTpcTensor expert_w(const StepAt& a, uint64_t va, uint32_t out, uint32_t in) noexcept { return rw::u8(va, out, in, a.d.moe_num_experts); }
inline ::ge::BlockTpcTensor expert_s(const StepAt& a, uint64_t va, uint32_t out, uint32_t in) noexcept {
    return rw::fp32(va, out / 128u, in / 128u, a.d.moe_num_experts);
}

// The routes' outputs, weighted, added up a row (a launch of its own where the block's end cannot).
inline uint32_t route_sum_row(StepRows& r, const StepAt& a, uint32_t after) {
    const auto& d = a.d;
    return r.tpc(a.kb.hc_ops, {rw::bf16(a.S.routed_dn_out, d.hidden_size, d.moe_topk, a.rows), rw::fp32(a.S.topk_weights, d.moe_topk, a.rows), a.none(), a.h1(a.S.sub_out)},
                 {6u /*moe_weighted_sum*/, d.moe_topk, 1.0f}, RowGrid::units(d.hidden_size / 128u, a.rows), after);
}

// Up projection with SwiGLU, a route a row; `mid` is what it writes.
inline uint32_t routed_up_row(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, const Qwen4KernelEntry& k, uint32_t flags,
                              uint32_t items, const ::ge::BlockTpcTensor& mid, const ::ge::BlockTpcTensor& mid_scale, uint32_t after) {
    const auto&    d = a.d;
    const uint32_t n = a.rows * d.moe_topk;
    return r.tpc(k, {rw::u8(a.S.mixed_f8, d.hidden_size, a.rows), expert_w(a, lw.w_gate_up_f8_va, 2u * d.moe_inter, d.hidden_size),
                     expert_s(a, lw.s_gate_up_f32_va, 2u * d.moe_inter, d.hidden_size), rw::i32(a.S.topk_ids, n), rw::i32(a.ws.route_tok_const_va, n),
                     rw::fp32(a.S.mixed_sc, a.rows), mid, mid_scale},
                 {n, flags, 1.0f, 1u /*use_dyn_xscale*/, d.swiglu_limit}, RowGrid::over(items), after, kLargeVlm);
}

// Which kernel runs the down projection, and how it splits the work.
struct DownForm {
    const Qwen4KernelEntry* kernel     = nullptr;
    bool                    chunked    = false;  // at most 128 routes a launch
    bool                    paired     = false;  // 512 columns an engine
    bool                    workers    = false;  // the kernel shares the routes out itself
    bool                    accumulate = false;  // adds the weighted routes into `sub_out`
};

inline DownForm down_form(const StepAt& a) noexcept {
    const auto&    d  = a.d;
    const auto&    kb = a.kb;
    const uint32_t n  = a.rows * d.moe_topk;
    const bool     shape = d.hidden_size == 2048u && d.moe_inter == 512u;
    // Opt-in Phase 3 SLM-sorted grouped down handles R<=256 in 1 launch (grid {8,3,1}, flags=0x320).
    if (a.cfg.p3_grp_moe && kb.prmoe_dn_grp_c2.valid() && a.rows >= 2u && n <= 256u && d.moe_num_experts <= 512u) {
        return {&kb.prmoe_dn_grp_c2, false, false, true, false};
    }
    // Q3 opt-in 0-ULP register-only 2-token reuse down (`reg2_t8`) handles R<=128 (grid {8,3,1}, flags=0x320).
    if (a.cfg.reg2_down && kb.reg2_t8.valid() && a.rows >= 2u && n <= 128u && shape) return {&kb.reg2_t8, false, false, true, false};
    if (a.rows >= 16u && a.cfg.dedup_moe && kb.dedup_t8.valid()) return {&kb.dedup_t8, true, false, true, false};
    if (a.rows >= 2u && kb.paired_down.valid() && shape) return {&kb.paired_down, false, true, false, false};
    return {&kb.prmoe_f8mac_fast, false, false, false, a.rows <= 16u};
}

inline uint32_t routed_down_row(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, const DownForm& f, uint32_t bank,
                                uint32_t offset, uint32_t count, uint32_t after) {
    const auto&    d       = a.d;
    const auto&    S       = a.S;
    const uint32_t columns = d.hidden_size / (f.paired ? 512u : 256u);
    const uint32_t workers = std::max(1u, kQwen4DirectDefaultTpcCores / columns);
    const uint64_t out_va  = f.accumulate ? S.sub_out : S.routed_dn_out + 2ULL * offset * d.hidden_size;
    return r.tpc(*f.kernel,
                 {rw::u8(S.routed_mid_f8[bank] + uint64_t(offset) * d.moe_inter, d.moe_inter, count),
                  expert_w(a, lw.w_down_f8_va, d.hidden_size, d.moe_inter), expert_s(a, lw.s_down_f32_va, d.hidden_size, d.moe_inter),
                  rw::i32(S.topk_ids + offset * 4ULL, count), rw::i32(a.ws.route_tok_const_va + offset * 4ULL, count),
                  rw::fp32(S.topk_weights + offset * 4ULL, count), rw::bf16(out_va, d.hidden_size, f.accumulate ? a.rows : count),
                  rw::fp32(S.routed_mid_sc[bank] + offset * 4ULL, count)},
                 {count, a.rows, 1u, f.accumulate, f.accumulate, f.workers ? (0x20u | (workers << 8u)) : 0u, 1.0f, 1u},
                 {{columns, f.workers ? workers : f.accumulate ? 1u : count, 1u},
                  {1u, f.workers || f.accumulate ? 1u : q4_ceil_div(count, workers), 1u}}, after, kLargeVlm);
}

inline Routed routed_rows(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, uint32_t li, uint32_t after) {
    const auto&    d  = a.d;
    const auto&    kb = a.kb;
    const uint32_t n  = a.rows * d.moe_topk;
    const bool     few = a.rows >= 2u && n <= 256u && d.moe_num_experts <= 512u;
    const uint32_t bank = li & 1u;
    const auto&    two  = kb.prmoe_gu_grp2_c2;
    const auto&    grp  = (a.cfg.p3_grp_moe_max_grp == 2u && two.valid()) || !kb.prmoe_gu_grp_c2.valid() ? two : kb.prmoe_gu_grp_c2;
    const bool     grouped = a.cfg.p3_grp_moe && grp.valid() && few && d.moe_inter <= 1024u;
    const uint32_t up = routed_up_row(r, a, lw, grouped ? grp : kb.prmoe_gu_swiglu_fp8, grouped ? (0x20u | (kQwen4DirectDefaultTpcCores << 8u)) : 0u,
                                      grouped ? kQwen4DirectDefaultTpcCores : n, rw::u8(a.S.routed_mid_f8[bank], d.moe_inter, n),
                                      rw::fp32(a.S.routed_mid_sc[bank], n), after);
    const DownForm f = down_form(a);
    Routed         out{};
    for (uint32_t offset = 0u; offset < n;) {
        const uint32_t count = f.chunked ? std::min(128u, n - offset) : n;
        out.ready |= routed_down_row(r, a, lw, f, bank, offset, count, up);
        offset += count;
    }
    out.per_route = !f.accumulate && kb.moe_epilogue.valid();
    if (!f.accumulate && !out.per_route) out.ready = route_sum_row(r, a, out.ready);
    return out;
}

// One layer's MoE from its mixed input to the end of the block; 0 when a part of it was refused.
inline uint32_t moe_rows(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, uint32_t li, uint64_t next_gamma_va, const MixReady& mix,
                         const Qwen4DirectOp9Session* op9) {
    const auto& d = a.d;
    const auto& S = a.S;
    const bool  f8 = a.f8 && lw.sh_gate_up_sc != 0ULL && lw.sh_down_sc != 0ULL && Qwen4MmeBank::tmpl_ready(a.mb.sh_gate_up_f8) &&
                    Qwen4MmeBank::tmpl_ready(a.mb.sh_down_f8);
    const bool  joint = !f8 && lw.sh_gate_up_va == lw.router_w_va + 2ULL * d.hidden_size * d.moe_num_experts &&
                       Qwen4MmeBank::tmpl_ready(a.mb.router_shared);
    const bool  waves = op9 != nullptr && op9->valid() && !f8;
    MoeFrontAt  at{joint ? S.gdn_qkvz : S.router_logits, joint ? S.gdn_qkvz + 2ULL * d.moe_num_experts : S.sh_gu_out,
                  waves && !op9->is_dedup && op9->layer_topk_ids_va ? op9->layer_topk_ids_va(li) : S.topk_ids, mix.mixed};
    if (f8) {
        moe_front_rows_f8(r, a, lw, at);
    } else if (a.cfg.moe_front_jobs != nullptr) {
        if (!emit_planned_moe_front(r.ops(), r.ring(), *a.cfg.moe_front_jobs, joint, S, a.kb, a.mb, lw, a.ws, at)) return 0u;
    } else {
        moe_front_rows_bf16(r, a, lw, joint, at);
    }
    PostAt post{true, lw.sh_expert_gate_va, next_gamma_va, Qwen4Topology::can_fuse_next_norm(li),
                combined_injection(lw.mlp_hc, d, a.mb, a.rows, a.f8), false};
    Routed routed{};
    if (waves) {
        const Qwen4DirectOp9EpilogueInfo epi{post.gate_va, next_gamma_va, at.wait_sh_done, mix.inj, post.norm, post.combined};
        routed.ready = op9->emit_layer(li, r.ops(), r.ring(), at.wait_routed_in, S, epi);
        if (routed.ready == 0u || op9->fused_epilogue) return routed.ready;
    } else {
        routed = routed_rows(r, a, lw, li, at.wait_routed_in);
    }
    post.per_route = routed.per_route;
    return post_rows(r, a, post, routed.ready | at.wait_sh_done | mix.inj);
}

// ---- Drafter context: the fifth tap completes its input. Everything behind it uses scratch of its own ----
inline bool context_rows(StepRows& r, const StepAt& a, uint32_t& ready) {
    const auto&    ws   = a.ws;
    const uint32_t norm = r.launch(ws.context_norm(a.rows), r.mme(a.mb.tap_projection, ws.tap_va, ws.tap_weight, ws.tap_projected, ready));
    uint32_t       last = 0u, before = 0u;  // the last two layers' stores; a matrix pair is consumed before its slots come round
    for (uint32_t i = 0u; i < ws.context.size(); ++i) {
        const auto&    c      = ws.context[i];
        const uint32_t after  = before != 0u ? before : norm;
        const bool     packed = a.cfg.op_diet_row4 && c.kv_packed != 0ULL && c.kv_out != 0ULL && Qwen4MmeBank::tmpl_ready(a.mb.qsa_kv) &&
                                static_cast<bool>(ws.context_store_ex);
        uint32_t       wait   = packed ? r.mme(a.mb.qsa_kv, ws.tap_normalized, c.kv_packed, c.kv_out, after)
                                       : r.mme(a.mb.router, ws.tap_normalized, c.key, c.key_out, after);
        if (!packed) wait |= r.mme(a.mb.router, ws.tap_normalized, c.value, c.value_out, after);
        auto stores = (a.plan.df2_ring_per_slot && ws.context_store_per_slot) ? ws.context_store_per_slot(i, a.rows, packed)
                      : packed ? ws.context_store_ex(i, a.rows, a.batch == 1u, true) : ws.context_store(i, a.rows, a.batch == 1u);
        if (stores.empty() || stores.size() > 4u) return false;
        wait |= last;
        for (auto& store : stores) wait = r.launch(std::move(store), wait);
        before = std::exchange(last, wait);
    }
    if (last != 0u) ready = last;
    return true;
}

// ---- The step's end: logits, sampler, and the fused accept, commit and draft ----

// A launch the workspace binds, with the refusal check of the parts; `ready` in and out.
inline bool bound_row(StepRows& r, ::ge::TpcLaunchParams p, uint32_t& ready, const RowPlace& at = {}) {
    if (core::part_launch::refusal(p) != nullptr) return false;
    ready = r.launch(std::move(p), ready, at);
    return true;
}

inline uint32_t lm_head_rows(StepRows& r, const StepAt& a, bool f8, int32_t slot, uint32_t after) {
    const auto&    ws     = a.ws;
    const auto&    S      = a.S;
    const uint64_t logits = step_va(Qwen4PatchTag::kLogitsDstAddr);
    if (!f8) return r.mme(a.mb.lm_head, S.mixed, ws.lm_head_w_va, logits, after, slot);
    const uint32_t codes = quant_with(r, a, a.kb.slim_swiglu_f8, S.mixed, S.mixed_f8, ws.lm_head_x_sc_va != 0ULL ? ws.lm_head_x_sc_va : S.mixed_sc,
                                      a.d.hidden_size, after);
    return r.mme(a.mb.lm_head_f8, S.mixed_f8, ws.lm_head_w_f8_va, logits, codes, slot);
}

// Sampled rows: FP8 logits' scales, penalties a row, the top 64 of each row, then the sampler at `last`.
inline bool sampled_rows(StepRows& r, const StepAt& a, bool f8, uint32_t& ready, const RowPlace& last) {
    const auto& ws = a.ws;
    if (f8) {
        if (!ws.lm_head_fp8_post_scale) return false;
        ::ge::TpcLaunchParams scale = ws.lm_head_fp8_post_scale(a.rows);
        if (!scale.kernel_text_hbm_va) return false;
        ready = r.launch(std::move(scale), ready);
    }
    if (a.plan.sampled_penalties && (!ws.sampled_penalties || !bound_row(r, ws.sampled_penalties(a.rows), ready))) return false;
    if (!a.plan.row_top64) return ws.row_sampler && bound_row(r, ws.row_sampler(a.rows), ready, last);
    ::ge::TpcLaunchParams scan{}, merge{};
    if (!ws.row_top64 || !ws.cand_sampler || !ws.row_cand_ids_va || !ws.row_top64(a.rows, scan, merge)) return false;
    return bound_row(r, std::move(scan), ready) && bound_row(r, std::move(merge), ready) && bound_row(r, ws.cand_sampler(a.rows), ready, last);
}

inline bool fused_spec_ready(const StepAt& a) noexcept {
    const auto& ws = a.ws;
    return a.kb.spec_accept_i32.valid() && a.kb.ple_commit_bf16.valid() && (ws.fused_df2_draft_emitter || ws.fused_df2_draft_emitter_ex) &&
           ws.samp_tok_va && ws.fused_spec_ctrl_va && ws.fused_spec_out_va && ws.fused_spec_cow_out_va && ws.df2_meta_va && ws.df2_blk_pos_va &&
           ws.df2_blk_ids_va && ws.df2_bonus_va && ws.df2_cur_pos_va && ws.df2_next_ids_va && a.batch == 1u &&
           is_qwen4_fused_spec_blk(a.tokens, a.cfg.fused_spec_narrow);
}

// On-card accept (pinned to one engine), the PLE state commit that reads its count, and the next draft.
inline bool fused_spec_rows(StepRows& r, const StepAt& a, uint32_t sampled, Qwen4ChainSectionCounts* counts) {
    const auto&  ws    = a.ws;
    const size_t first = r.ops().size();
    if (!fused_spec_ready(a)) return false;
    uint32_t accept = sampled;
    if (!bound_row(r, fused_spec_accept_launch(a.kb.spec_accept_i32, a.d, ws, step_va(Qwen4PatchTag::kTokenIdsAddr), a.tokens, a.plan.row_top64),
                   accept, {.start = 0})) {
        return false;
    }
    uint32_t commit = accept;
    if (!bound_row(r, fused_spec_ple_commit_launch(a.kb.ple_commit_bf16, a.d, ws, step_va(Qwen4PatchTag::kPleStateAddr),
                                                   make_q4_sentinel_srf(Qwen4PatchTag::kPleHasInitSrf), a.tokens), commit)) {
        return false;
    }
    const size_t draft = r.ops().size();
    const bool   ok    = ws.fused_df2_draft_emitter_ex ? ws.fused_df2_draft_emitter_ex(r.ops(), r.ring(), accept, commit, a.tokens, a.plan.df2_ring_per_slot)
                                                       : ws.fused_df2_draft_emitter(r.ops(), r.ring(), accept, commit, a.tokens);
    if (counts != nullptr) {
        counts->accept_commit_ops = static_cast<uint32_t>(draft - first);
        counts->draft_ops         = static_cast<uint32_t>(r.ops().size() - draft);
    }
    return ok;
}

inline bool tail_rows(StepRows& r, const StepAt& a, uint32_t after, Qwen4ChainSectionCounts* counts) {
    const bool f8      = a.ws.lm_head_w_f8_va != 0ULL && a.kb.slim_swiglu_f8.valid() && Qwen4MmeBank::tmpl_ready(a.mb.lm_head_f8);
    const bool sampler = a.plan.greedy || a.plan.row_sampled;
    uint32_t   ready   = lm_head_rows(r, a, f8, sampler ? kRowNextSlot : kRowQuiet, after);
    if (sampler) {
        // The sampler's slot is taken ahead of the rows before it.
        const RowPlace last{.slot = a.plan.fused_spec ? r.ring().alloc_tpc() : kRowQuiet};
        if (a.plan.greedy) {
            ::ge::TpcLaunchParams p = a.ws.greedy_sampler(a.rows);
            if (p.srfs.size() != 11u || !bound_row(r, std::move(p), ready, last)) return false;
        } else if (!sampled_rows(r, a, f8, ready, last)) {
            return false;
        }
    }
    if (counts != nullptr) counts->verify_ops = static_cast<uint32_t>(r.ops().size());
    return !sampler || !a.plan.fused_spec || fused_spec_rows(r, a, ready, counts);
}

// One layer: attention mix [+ tap], token mixer, its end; then the MoE's mix, the MoE and its end; 0 when refused.
inline uint32_t layer_rows(StepRows& r, const StepAt& a, const Qwen4LayerWeights& lw, uint32_t li, uint64_t next_gamma_va, uint32_t after,
                           const Qwen4DirectOp9Session* op9) {
    const auto&    d   = a.d;
    const uint64_t tap = a.plan.capture_taps && li >= 20u && li <= 36u && li % 4u == 0u
                             ? a.ws.tap_va + uint64_t((li - 20u) / 4u) * d.hidden_size * 2u : 0ULL;
    MixReady mix = mix_rows(r, a, {lw.attn_hc, true, after, tap});
    if (tap && !mix.tapped) {
        const uint32_t copied = r.tpc(a.kb.hc_ops, {a.h1(a.S.mixed), a.none(), a.none(), tap_tensor(a, tap)}, {3u, 1u, 1.0f},
                                      RowGrid::each(d.hidden_size / 128u, a.rows), mix.mixed,
                                      {.slot = a.plan.ingest_taps && li == 36u ? kRowNextSlot : kRowQuiet});
        if (copied != 0u) mix.mixed = copied;
    }
    const uint32_t mixer = lw.is_qsa ? qsa_rows(r, a, lw, li, mix.mixed) : gdn_rows(r, a, lw, li, mix.mixed);
    const uint32_t mid   = post_rows(r, a, {false, a.ws.dummy_va, lw.mlp_hc.hc_norm, true, combined_injection(lw.attn_hc, d, a.mb, a.rows, a.f8), false},
                                     mixer | mix.inj);
    return moe_rows(r, a, lw, li, next_gamma_va, mix_rows(r, a, {lw.mlp_hc, true, mid}), op9);
}

// Builds ONE complete unbroken `ChainOpSpec` DAG spanning ALL 40 Qwen4-35B-A3B layers + Layer-1 PLE + Final HC Pre-Mix +
// LM Head [+ sampler, accept, commit, draft]. Empty when a part of the step cannot run as asked.
inline std::vector<::ge::ChainOpSpec> build_full_decode_chain_ops(uint32_t rows,
                                                                  const Qwen4DirectDims& d,
                                                                  const Qwen4DirectConfig& cfg,
                                                                  const Qwen4DirectSramLayout& S,
                                                                  const Qwen4KernelBank& kb,
                                                                  const Qwen4MmeBank& mb,
                                                                  const std::vector<Qwen4LayerWeights>& layers,
                                                                  const Qwen4WorkspaceVas& ws,
                                                                  const Qwen4StepRequest& plan = {},
                                                                  Qwen4ChainSectionCounts* sec_counts = nullptr,
                                                                  const Qwen4DirectOp9Session* op9_sess = nullptr) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(static_cast<size_t>(d.num_layers) * 24u + 32u);
    SobTracker   sob{};
    StepRows     r(ops, sob, kQ4EcbSentinelVaBase);
    const bool   f8 = cfg.dense_fp8_mme && kb.moe_mme_ops.valid() && kb.swiglu_f8quant_full.valid() && ws.zero_i32_va != 0ULL;
    const StepAt a{rows, d, cfg, S, kb, mb, ws, plan, f8, plan.tokens_per_sequence, rows / plan.tokens_per_sequence, plan.is_spec_verify};

    uint32_t ready = embed_rows(r, a, layers[0].attn_hc.hc_norm);
    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        if (Qwen4Topology::is_ple_layer(li)) ready = ple_rows(r, a, layers[li].attn_hc.hc_norm, ready);
        ready = layer_rows(r, a, layers[li], li, li + 1u < d.num_layers ? layers[li + 1u].attn_hc.hc_norm : ws.final_hc.hc_norm, ready, op9_sess);
        if (ready == 0u || (plan.ingest_taps && li == 36u && !context_rows(r, a, ready))) return {};
    }
    const MixReady last = mix_rows(r, a, {ws.final_hc, false, ready});
    if (!tail_rows(r, a, last.mixed, sec_counts)) return {};
    return ops;
}

} // namespace detail_dag

// ============================================================================
// 7. DirectScalCard Backend Adapter & Unbroken-Chain `Qwen4DirectDecodeEngine`
// ============================================================================

struct Qwen4DirectBackend : ::banz::core::chain::ChainBackend {
    // The card side (facts, compile, launch, wait, ordered async) is the core ChainBackend.
    uint64_t first_free = 0ULL;

    // Template binder for real `ge::DirectScalCard` (zero link dependency when unused in CPU tests).
    template <typename CardT>
    static Qwen4DirectBackend from_direct_scal_card(CardT& card) {
        Qwen4DirectBackend b{};
        ::banz::core::chain::bind_direct_scal_card(card, b);
        return b;
    }

    // Standalone CPU backend for offline unit & parity tests (emits genuine Gaudi 2 QMAN/ECB images).
    static Qwen4DirectBackend make_cpu_mock(LaunchSyncFn on_launch_sync = {}) {
        Qwen4DirectBackend b{};
        b.use_scal_host_ecb = false;
        b.compile_fn        = [](const std::vector<::ge::ChainOpSpec>& ops,
                          const ::ge::ChainBuildOptions& opts,
                          ::ge::CompiledChainImages& out,
                          std::string* err) -> bool {
            if (!detail_ecb::build_synthetic_chain_ecb(ops, out, err)) return false;
            out.in_chain_sob_reset = opts.in_chain_sob_reset;
            return true;
        };
        b.launch_sync_fn = on_launch_sync
                               ? std::move(on_launch_sync)
                               : LaunchSyncFn{[](const ::ge::PreparedChain&, double, std::string*) { return true; }};
        b.launch_async_fn = [ls = b.launch_sync_fn](const ::ge::PreparedChain& ch, std::string* err) {
            return ls(ch, 5000.0, err);
        };
        b.wait_chain_fn = [](double, std::string*) { return true; };
        return b;
    }
};

struct Qwen4DirectBucketState {
    uint32_t              rows = 0u;
    Qwen4DirectSramLayout sram{};
    PatchedHostEcbChain   full_chain{}; // ONE unbroken 40-layer + LM-head chain (`host_breaks == 0`!)
    bool                  ready = false;
    bool                  launched = false;
    PatchedHostEcbChain alternate{};
    Qwen4PatchValues prediction{};
    bool predicted = false;
    bool next_alternate = false;
    bool attempted_clone = false;
    bool uses_op9_moe = false;
    std::shared_ptr<void> op9_owner;
};

} // namespace banz::qwen4

#include "../engine/parts/qwen4/decode_part.hpp"

namespace banz::qwen4 {

// What the core's chain step engine (banz/core/chain/chain_engine.hpp) holds for this one: a bucket is a chain key.
struct Qwen4DirectChains {
    using State     = Qwen4DirectBucketState;
    using Templates = Qwen4MmeBank;
    using Backend   = Qwen4DirectBackend;
    using Chain     = PatchedHostEcbChain;
    using Codec     = detail_ecb::SentinelCodec;
};

class Qwen4DirectDecodeEngine final : public ::banz::core::chain::ChainEngine<Qwen4DirectChains> {
public:
    Qwen4DirectDecodeEngine() = default;
    ~Qwen4DirectDecodeEngine() { clear(); }

    // Initializes the engine and pre-compiles ONE unbroken 40-layer Direct-SCAL chain per bucket
    // in `buckets_to_prepare`. Fails closed cleanly on any missing weight, kernel, MME template,
    // topology mismatch, or SRAM overflow.
    bool init(const Qwen4DirectConfig& cfg,
              const Qwen4DirectDims& dims,
              const Qwen4DirectBackend& backend,
              const Qwen4KernelBank& kernels,
              const std::unordered_map<uint32_t, Qwen4MmeBank>& mme_banks_by_bucket,
              const std::vector<Qwen4LayerWeights>& layers,
              const Qwen4WorkspaceVas& ws,
              const std::vector<uint32_t>& buckets_to_prepare,
              std::string* err = nullptr) {
        clear();
        cfg_     = cfg;
        dims_    = dims;
        backend_ = backend;
        kernels_ = kernels;
        layers_  = layers;
        ws_      = ws;

        if (!cfg_.enabled) {
            return true; // Disabled by env -> stay inactive, fail-closed decline in try_step()
        }
        if (!inputs_ok(err) || !make_step_route(err)) return false;
        if (!cfg_.planned_moe_front_spec.empty() && !make_planned_front(err)) {
            return false;
        }
        std::vector<uint32_t> valid_buckets;
        for (uint32_t r : buckets_to_prepare) {
            if (!is_qwen4_direct_bucket(r, cfg_.max_rows)) continue;
            if (std::find(valid_buckets.begin(), valid_buckets.end(), r) == valid_buckets.end()) {
                valid_buckets.push_back(r);
            }
        }
        if (valid_buckets.empty()) {
            return ::banz::core::chain::refusal(err)("Qwen4DirectDecodeEngine no eligible decode buckets to prepare");
        }
        // About 4 MiB a bucket: slabs of 32 MiB up to 768 MiB inside the 1024 MiB of host_shared.
        constexpr ::banz::core::chain::ChainArenaRoom kRoom{32u * 1024u * 1024u, 768u * 1024u * 1024u, 0x00007F0000000000ULL,
                                                            0x41000000u};
        if (!open_arena(kRoom, /*budget=*/nullptr, err)) return false;

        mme_banks_ = mme_banks_by_bucket;
        const auto usable  = [this](const Qwen4MmeBank& mb) { return mb.core_ready(cfg_.dense_fp8_mme); };
        const auto prepare = [this](uint32_t r, const Qwen4MmeBank& mb, std::string* e) { return prepare_bucket(r, mb, e); };
        return prepare_buckets(valid_buckets, "Qwen4DirectDecodeEngine missing MME templates for bucket R=", usable, prepare, err);
    }

    void clear() noexcept override {
        if (queue_.pending()) (void)wait_steps(nullptr);
        step_route_.reset();
        planned_front_.reset();
        queue_.reset();
        drop_buckets();
    }

    bool ready() const noexcept { return initialized_ && cfg_.enabled; }
    // Launches the planned MoE front put into the chains built so far; 0 without planned_moe_front_spec.
    uint64_t planned_launches() const noexcept { return planned_front_ != nullptr ? planned_front_->launches() : 0u; }

    bool supports_index(uint32_t rows) const noexcept {
        const uint32_t work_cap = dims_.qsa_idx_work_rows ? dims_.qsa_idx_work_rows : dims_.max_batch;
        if (!cfg_.use_qsa_sparse_idx || !kernels_.qsa_sparse_idx.valid() || rows == 0u || rows > work_cap ||
            !ws_.qsa_idx_scores_va || !ws_.qsa_idx_gt_bits_va || !ws_.qsa_idx_eq_bits_va ||
            !ws_.qsa_idx_tau_meta_va) return false;
        if (dims_.qsa_idx_rule && (!kernels_.qsa_idx_rule.valid() || !kernels_.qsa_idx_pick.valid())) return false;
        const auto bank = mme_banks_.find(rows);
        return bank != mme_banks_.end() && Qwen4MmeBank::tmpl_ready(bank->second.qsa_idx_qk) &&
               std::all_of(layers_.begin(), layers_.end(), [](const auto& l) {
                   return !l.is_qsa || (l.qsa_idx_qk_proj_va && l.qsa_idx_q_ln_va && l.qsa_idx_k_ln_va &&
                                        l.qsa_idx_k_ring_va && l.qsa_idx_k_pool_va);
               });
    }

    bool uses_lm_head_fp8(uint32_t rows) const noexcept {
        if (!ready() || ws_.lm_head_w_f8_va == 0ULL || !kernels_.slim_swiglu_f8.valid()) return false;
        const auto bank = mme_banks_.find(rows);
        return bank != mme_banks_.end() && Qwen4MmeBank::tmpl_ready(bank->second.lm_head_f8);
    }

    bool uses_gdn_tile4_cow() const noexcept {
        return ready() && cfg_.p3_gdn_tile4_cow && kernels_.gdn_tile4_cow.valid();
    }

    bool uses_p3_grp_moe() const noexcept {
        return ready() && cfg_.p3_grp_moe &&
               (kernels_.prmoe_gu_grp_c2.valid() || kernels_.prmoe_gu_grp2_c2.valid() ||
                kernels_.prmoe_dn_grp_c2.valid());
    }

    bool uses_dense_fp8() const noexcept {
        return ready() && cfg_.dense_fp8_mme && kernels_.moe_mme_ops.valid() &&
               kernels_.swiglu_f8quant_full.valid() && ws_.zero_i32_va != 0ULL;
    }

    bool uses_reg2_down() const noexcept {
        return ready() && cfg_.reg2_down && kernels_.reg2_t8.valid();
    }

    bool uses_mme_b2b_no_eb() const noexcept {
        return ready() && cfg_.mme_b2b_no_eb;
    }

    uint32_t op_diet_mask() const noexcept {
        return (uint32_t(cfg_.op_diet_row1 && kernels_.embed_rep4_norm.valid()) << 0u) |
               (uint32_t(cfg_.op_diet_row2 && (kernels_.qsa_prep_kv.valid() || kernels_.splitkv_int4_gated.valid())) << 1u) |
               (uint32_t(cfg_.op_diet_row3 && kernels_.moe_prep.valid()) << 2u) |
               (uint32_t(cfg_.op_diet_row4 && ws_.context[0].kv_packed != 0ULL) << 3u) |
               (uint32_t(cfg_.op_diet_row5 && kernels_.ple_fuse.valid()) << 4u) |
               (uint32_t(cfg_.op_diet_df2_w2) << 5u) |
               (uint32_t(cfg_.op_diet_short_qsa && kernels_.splitkv_int4_gated.valid()) << 6u) |
               (uint32_t(cfg_.op_diet_hc_tap && kernels_.hc_mean_tap.valid()) << 7u);
    }

    bool uses_gdn_tile4_w2() const noexcept {
        return ready() && cfg_.p3_gdn_tile4_cow && cfg_.gdn_tile4_w2 && kernels_.gdn_tile4_cow_w2.valid();
    }
    bool uses_gdn_split_v2() const noexcept {
        return ready() && cfg_.gdn_split_v2 && kernels_.hc_pre_fused.valid();
    }
    bool uses_op9_moe() const noexcept {
        return ready() && cfg_.op9_moe && !cfg_.dense_fp8_mme && static_cast<bool>(ws_.create_op9_session);
    }

    bool fused_spec_enabled() const noexcept { return ready() && cfg_.fused_spec; }
    bool fused_spec_narrow() const noexcept { return fused_spec_enabled() && cfg_.fused_spec_narrow; }

    bool supports_fused_spec(uint32_t rows) const noexcept {
        return ready() && cfg_.fused_spec && is_qwen4_fused_spec_blk(rows, cfg_.fused_spec_narrow) &&
               supports_ingest(rows) &&
               kernels_.spec_accept_i32.valid() && kernels_.ple_commit_bf16.valid() &&
               (static_cast<bool>(ws_.fused_df2_draft_emitter) ||
                static_cast<bool>(ws_.fused_df2_draft_emitter_ex)) &&
               ws_.samp_tok_va != 0ULL && ws_.fused_spec_ctrl_va != 0ULL &&
               ws_.fused_spec_out_va != 0ULL && ws_.fused_spec_cow_out_va != 0ULL &&
               ws_.df2_meta_va != 0ULL && ws_.df2_blk_pos_va != 0ULL &&
               ws_.df2_blk_ids_va != 0ULL && ws_.df2_bonus_va != 0ULL &&
               ws_.df2_cur_pos_va != 0ULL && ws_.df2_next_ids_va != 0ULL;
    }

    bool supports_fused_spec_sampled(uint32_t rows,
                                     bool with_penalties = false,
                                     bool with_top64 = false) const noexcept {
        return supports_fused_spec(rows) &&
               static_cast<bool>(ws_.row_sampler) &&
               (!uses_lm_head_fp8(rows) || static_cast<bool>(ws_.lm_head_fp8_post_scale)) &&
               (!with_penalties || static_cast<bool>(ws_.sampled_penalties)) &&
               (!with_top64 || (static_cast<bool>(ws_.row_top64) &&
                                static_cast<bool>(ws_.cand_sampler) &&
                                ws_.row_cand_ids_va != 0ULL));
    }

    bool supports_bucket(uint32_t rows) const noexcept {
        return ready() && is_qwen4_direct_bucket(rows, cfg_.max_rows) &&
               (buckets_.find(rows) != buckets_.end() || mme_banks_.find(rows) != mme_banks_.end());
    }

    uint32_t decode_bucket(uint32_t rows) const noexcept {
        for (auto width : kQwen4DirectSupportedBuckets) {
            if (width >= rows && width <= dims_.max_batch && supports_bucket(width)) return width;
        }
        return 0u;
    }

    bool supports_ingest(uint32_t rows) const noexcept {
        const auto it = mme_banks_.find(rows);
        return ready() && it != mme_banks_.end() && Qwen4MmeBank::tmpl_ready(it->second.tap_projection) &&
               ws_.context_norm && ws_.context_store && ws_.tap_weight && ws_.tap_projected && ws_.tap_normalized &&
               std::all_of(ws_.context.begin(), ws_.context.end(), [](const auto& c) {
                   return c.key && c.value && c.key_out && c.value_out;
               });
    }

    bool can_handle_request(const Qwen4StepRequest& req) const noexcept {
        if (req.ingest_taps && (!req.capture_taps || !supports_ingest(req.bucket_rows))) return false;
        if (!ready()) return false;
        if (req.has_steering || req.has_dummy_slots || req.use_fwht_kv || req.requires_host_sparse ||
            !req.active_rows || req.active_rows != live_prefix_rows(req.bucket_rows, req.dummy_slot_mask) ||
            (req.dummy_slot_mask && (req.is_spec_verify || req.first_slot || req.conv_index())) ||
            !req.tokens_per_sequence ||
            req.bucket_rows > cfg_.max_rows || req.bucket_rows > kQwen4DirectMaxRowsCap ||
            req.is_spec_verify != (req.tokens_per_sequence > 1u)) return false;
        const ::banz::decode::Block block{req.bucket_rows / req.tokens_per_sequence, req.tokens_per_sequence};
        if (!block.fits(req.bucket_rows, dims_.max_batch, dims_.max_seq) ||
            req.first_slot > dims_.max_batch - block.sequences ||
            (block.sequences > 1u && (req.first_slot || req.conv_index())) ||
            (req.bank.in_use() && (!dims_.kv_row_table || !req.is_spec_verify || block.sequences < 2u ||
                                   block.sequences > slot_table::kMostChats || !req.bank.ple_va || !req.bank.conv_table_va)) ||
            (dims_.kv_row_table && req.is_spec_verify && block.sequences > 1u && !req.kv_rows_va) ||
            req.conv_index() >= (dims_.gdn_conv_total_slots ? dims_.gdn_conv_total_slots : dims_.max_batch) ||
            req.seq_len > dims_.max_seq || req.seq_len < block.tokens || req.kv_pos >= req.seq_len ||
            (req.ring_offset && req.seq_len > req.ring_offset) || req.ring_offset > dims_.max_seq || (req.first_slot && req.ring_offset && req.ring_offset != dims_.max_seq) ||
            (req.greedy && (!ws_.greedy_sampler || (req.logits_dst_va && req.logits_dst_va != ws_.logits_dst_va))))
            return false;
        if (req.index_only && (req.qsa_k_sparse || !supports_index(req.bucket_rows) ||
                               (req.is_spec_verify && block.sequences != 1u && !dims_.qsa_idx_rule)))
            return false;
        if (req.qsa_k_sparse && (req.qsa_k_sparse != dims_.qsa_idx_topk || !supports_index(req.bucket_rows)))
            return false;
        if (!req.is_spec_verify) {
            return !req.fused_spec && !req.row_sampled && !req.sampled_penalties && !req.row_top64 &&
                   !req.df2_ring_per_slot && !req.capture_taps && !req.unified_conv &&
                   supports_bucket(req.bucket_rows);
        }
        if (req.row_sampled && !req.fused_spec) return false;
        if (req.sampled_penalties && !req.row_sampled) return false;
        if (req.row_top64 && (!req.row_sampled || !ws_.row_top64 || !ws_.cand_sampler || !ws_.row_cand_ids_va)) {
            return false;
        }
        if (req.df2_ring_per_slot && (!req.fused_spec || !ws_.fused_df2_draft_emitter_ex || !ws_.context_store_per_slot)) {
            return false;
        }
        if (req.fused_spec) {
            const bool sampler_mode_ok =
                (req.greedy && !req.row_sampled && !req.sampled_penalties && !req.row_top64 &&
                 supports_fused_spec(req.bucket_rows)) ||
                (!req.greedy && req.row_sampled &&
                 (!req.logits_dst_va || req.logits_dst_va == ws_.logits_dst_va) &&
                 supports_fused_spec_sampled(req.bucket_rows, req.sampled_penalties, req.row_top64));
            if (!sampler_mode_ok || !req.capture_taps || !req.ingest_taps || !req.unified_conv ||
                block.sequences != 1u || !is_qwen4_fused_spec_blk(block.tokens, cfg_.fused_spec_narrow) ||
                req.bucket_rows != block.tokens || req.active_rows != block.tokens) {
                return false;
            }
        }
        if (block.tokens > 16u || block.tokens > dims_.cow_stride || !ws_.ple_save_va || !ws_.conv_table_va ||
            !ws_.ssm_table_va || !req.slot_ids_va ||
            (req.qsa_k_sparse && block.sequences != 1u && !dims_.qsa_idx_rule) ||
            (req.capture_taps && !ws_.tap_va) ||
            (req.unified_conv && (block.sequences != 1u || dims_.gdn_conv_total_slots <= dims_.max_batch)))
            return false;
        if (!req.unified_conv && (!dims_.conv_cow_slots ||
            std::any_of(layers_.begin(), layers_.end(), [](const auto& l) { return !l.is_qsa && !l.conv_cow_va; })))
            return false;
        const auto bank = mme_banks_.find(req.bucket_rows);
        return bank != mme_banks_.end() && bank->second.core_ready(cfg_.dense_fp8_mme);
    }

    // Fail-closed eligibility gate + full 40-layer unbroken-chain execution (`host_breaks == 0`!).
    // Returns `false` with empty `err` when declining (caller falls back cleanly to legacy runner).
    // Returns `false` with non-empty `err` ONLY on a real Host-ECB patch or hardware launch fault.
    bool wait_steps(std::string* err = nullptr) {
        if (err) err->clear();
        if (!queue_.pending()) return !queue_.faulted();
        if (!queue_.wait_all(backend_, cfg_.chain_timeout_ms, err)) {
            queue_.fault();
            if (err && err->empty()) *err = "Direct completion failed after submission";
            return false;
        }
        return !queue_.faulted();
    }

    // For independent, already staged inputs only. Callers must preserve all
    // buffers until wait_steps and use disjoint output regions for queued steps.
    // No chat may be seated while a queued step is in flight (wait_steps first): the cross slot copy of shared
    // beginnings (BANZ_PREFIX_STOPS restore) runs in the seat and relies on no step touching its target slot.
    bool enqueue_step(const Qwen4StepRequest& req, Qwen4StepStats* stats, std::string* err) {
        return submit_step(req, stats, err, true);
    }

    bool try_step(const Qwen4StepRequest& req, Qwen4StepStats* stats = nullptr, std::string* err = nullptr) {
        return submit_step(req, stats, err, false);
    }

    // Builds and stages the chain for `req` without launching it, so a later width switch
    // finds it ready. Never rewinds the arena (that would drop chains in flight).
    bool prepare_request(const Qwen4StepRequest& req, std::string* err = nullptr) {
        if (err) err->clear();
        if (queue_.faulted() || !can_handle_request(req)) {
            if (err) *err = queue_.faulted() ? "Direct queue faulted" : "Request shape not supported";
            return false;
        }
        return ensure_bucket(effective_request(req), /*allow_rewind=*/false, err);
    }

    bool has_prepared_request(const Qwen4StepRequest& req) const {
        return buckets_.find(effective_request(req).chain_key()) != buckets_.end();
    }

private:
    // What init was handed, checked before anything is built.
    bool inputs_ok(std::string* err) const {
        const auto fail = ::banz::core::chain::refusal(err);
        if (dims_.num_layers != kQwen4DirectNumLayers || layers_.size() != dims_.num_layers) {
            return fail("Qwen4DirectDecodeEngine requires exactly 40 layers");
        }
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            if (!layers_[li].valid(li)) return fail("Qwen4DirectDecodeEngine invalid weights or topology at layer " + std::to_string(li));
        }
        if (!kernels_.core_complete(bool(ws_.head_norm)) || (backend_.use_scal_host_ecb && !kernels_.swiglu_bf16.valid())) {
            return fail("Qwen4DirectDecodeEngine missing required decode TPC kernel ELF VA");
        }
        if (!ws_.valid()) return fail("Qwen4DirectDecodeEngine missing required workspace or model weight VA");
        if (backend_.compile_fn && backend_.launch_sync_fn) return true;
        return fail("Qwen4DirectDecodeEngine backend callbacks incomplete");
    }

    Qwen4StepRequest effective_request(const Qwen4StepRequest& req) const noexcept {
        Qwen4StepRequest eff_req = req;
        if (cfg_.op_diet_short_qsa && kernels_.splitkv_int4_gated.valid() &&
            eff_req.bucket_rows >= 4u && eff_req.bucket_rows <= 8u &&
            eff_req.qsa_k_sparse == 0u && eff_req.seq_len <= 1024u) {
            eff_req.short_qsa = true;
        }
        return eff_req;
    }

    bool ensure_bucket(const Qwen4StepRequest& eff_req, bool allow_rewind, std::string* err) {
        if (buckets_.find(eff_req.chain_key()) != buckets_.end()) return true;
        const auto bank = mme_banks_.find(eff_req.bucket_rows);
        if (bank == mme_banks_.end()) {
            if (err) *err = "No MME bank for " + std::to_string(eff_req.bucket_rows) + " rows";
            return false;
        }
        std::string prep_err;
        if (prepare_bucket(eff_req.bucket_rows, bank->second, &prep_err, eff_req)) return true;
        const bool arena_full = prep_err.find("HostEcbArena exhausted") != std::string::npos;
        if (allow_rewind && arena_full && !buckets_.empty() && wait_steps(err)) {
            buckets_.clear();
            host_ecb_.rewind_slabs();
            prep_err.clear();
            if (prepare_bucket(eff_req.bucket_rows, bank->second, &prep_err, eff_req)) return true;
            if (err) *err = prep_err.empty() ? "Block chain preparation failed" : prep_err;
            return false;
        }
        if (err && err->empty()) *err = prep_err.empty() ? "Block chain preparation failed" : prep_err;
        return false;
    }

    bool submit_step(const Qwen4StepRequest& req,
                     Qwen4StepStats* out_stats, std::string* err, bool defer) {
        if (err) err->clear();
        if (!queue_.may_submit(kQwen4DirectMaxQueued, defer)) {
            if (err) *err = queue_.faulted() ? "Direct queue faulted" : "Drain outstanding Direct steps first";
            return false;
        }
        if (!can_handle_request(req)) {
            if (queue_.pending() && err) *err = "Drain outstanding Direct steps before fallback";
            return false; // Clean decline -> legacy Qwen4 runner fallback
        }
        const Qwen4StepRequest eff_req = effective_request(req);
        const auto key = eff_req.chain_key();
        if (!ensure_bucket(eff_req, /*allow_rewind=*/true, err)) return false;
        Qwen4DirectBucketState& bs = *buckets_.at(key);

        using clk = std::chrono::steady_clock;
        const auto t_step0 = clk::now();

        const bool async = cfg_.async_d2 && backend_.ordered_async && backend_.launch_async_fn &&
                           backend_.wait_chain_fn && bs.full_chain.prepared.in_chain_sob_reset;
        if (async && !bs.attempted_clone) {
            bs.attempted_clone = true;
            clone_image(bs);
        }
        const bool double_buffered = async && bs.alternate.valid;
        if (queue_.pending() && !double_buffered) {
            if (err) *err = "Second Host-ECB image unavailable";
            return false;
        }
        auto& image = bs.next_alternate ? bs.alternate : bs.full_chain;
        const auto t_pat0 = clk::now();
        const Qwen4PatchValues pv = build_step_patch_values(req);
        size_t n_patches = 0u;
        const bool reuse = bs.predicted && pv == bs.prediction;
        bs.predicted = false;
        if (!reuse && !image.patch(pv, &n_patches)) {
            if (err != nullptr) *err = "Qwen4DirectDecodeEngine Host-ECB in-place patch failed";
            return false;
        }
        const double patch_us = std::chrono::duration<double, std::micro>(clk::now() - t_pat0).count();

        std::atomic_thread_fence(std::memory_order_release);
        if (double_buffered) {
            if (!queue_.launch_async(backend_, image.prepared, err)) {
                queue_.fault();
                if (err && err->empty()) *err = "Direct asynchronous launch failed";
                return false;
            }
            bs.next_alternate = !bs.next_alternate;
            if (!defer) {
                // Only the descriptors are predicted. Acceptance, positions and
                // slot changes must match exactly before the next launch.
                if (!req.fused_spec) {
                    auto next = req;
                    if (next.seq_len <= dims_.max_seq - next.tokens_per_sequence) {
                        next.kv_pos += next.tokens_per_sequence;
                        next.seq_len += next.tokens_per_sequence;
                        next.has_initial_state = true;
                        bs.prediction = build_step_patch_values(next);
                        auto& spare = bs.next_alternate ? bs.alternate : bs.full_chain;
                        bs.predicted = spare.patch(bs.prediction);
                    }
                }
                if (!wait_steps(err)) return false;
            }
        } else if (!queue_.launch_sync(backend_, image.prepared, cfg_.chain_timeout_ms, err)) {
            if (err && err->empty()) *err = "Block launch failed after submission";
            return false;
        }

        if (out_stats != nullptr) {
            Qwen4StepStats st{};
            st.hidden_va           = bs.sram.h_res;
            st.topk_ids_va         = bs.sram.topk_ids;
            st.first_launch        = !bs.launched;
            st.layers_executed     = dims_.num_layers;
            st.gdn_layers_executed = kGdnLayers;
            st.qsa_layers_executed = kQsaLayers;
            st.chains_submitted    = 1u;
            st.host_breaks         = 0u;
            st.op_count               = bs.full_chain.op_count;
            st.tpc_op_count           = bs.full_chain.tpc_op_count;
            st.mme_op_count           = bs.full_chain.mme_op_count;
            st.wave_op9_count         = bs.full_chain.wave_op9_count;
            st.verify_op_count        = bs.full_chain.verify_op_count;
            st.accept_commit_op_count = bs.full_chain.accept_commit_op_count;
            st.draft_op_count         = bs.full_chain.draft_op_count;
            st.fused_spec             = bs.full_chain.fused_spec;
            st.total_patches       = n_patches;
            st.patch_us            = patch_us;
            st.step_us             = std::chrono::duration<double, std::micro>(clk::now() - t_step0).count();
            *out_stats             = st;
        }
        bs.launched = true;
        return true;
    }

    // Builds the exact patch value bundle for `req` (exposed for parity testing & inspection).
public:
    Qwen4PatchValues build_step_patch_values(const Qwen4StepRequest& req) const noexcept {
        Qwen4PatchValues pv{};
        pv.set_va(Qwen4PatchTag::kTokenIdsAddr, req.token_ids_va != 0ULL ? req.token_ids_va : ws_.token_ids_va);
        pv.set_va(Qwen4PatchTag::kPleEmbAddr, req.ple_emb_va != 0ULL ? req.ple_emb_va : ws_.ple_emb_va);
        pv.set_va(Qwen4PatchTag::kPositionsAddr, req.positions_va != 0ULL ? req.positions_va : ws_.positions_va);
        pv.set_va(Qwen4PatchTag::kSeqLensAddr, req.seq_lens_va != 0ULL ? req.seq_lens_va : ws_.seq_lens_va);
        pv.set_va(Qwen4PatchTag::kSlotIdsAddr, req.slot_ids_va != 0ULL ? req.slot_ids_va : ws_.slot_ids_va);
        pv.set_va(Qwen4PatchTag::kGdnCacheIdxAddr,
                  req.gdn_cache_idx_va != 0ULL ? req.gdn_cache_idx_va : ws_.gdn_cache_idx_va);
        pv.set_va(Qwen4PatchTag::kGdnHasInitAddr,
                  req.gdn_has_init_va != 0ULL ? req.gdn_has_init_va : ws_.gdn_has_init_va);
        pv.set_va(Qwen4PatchTag::kLogitsDstAddr,
                  req.logits_dst_va != 0ULL ? req.logits_dst_va : ws_.logits_dst_va);

        const uint32_t eff_ring = (req.ring_offset != 0u) ? req.ring_offset : dims_.max_seq;
        const uint32_t has_init = (req.has_initial_state && req.kv_pos > 0u) ? 1u : 0u;
        pv.set_srf(Qwen4PatchTag::kKvPosSrf, req.kv_pos);
        pv.set_srf(Qwen4PatchTag::kSeqLenSrf, req.seq_len);
        pv.set_srf(Qwen4PatchTag::kRingOffsetSrf, eff_ring);
        pv.set_srf(Qwen4PatchTag::kPleHasInitSrf, has_init);
        pv.set_srf(Qwen4PatchTag::kGdnConvInitSrf, has_init);
        pv.set_srf(Qwen4PatchTag::kQsaKSparseSrf, req.qsa_k_sparse ? dims_.qsa_idx_table_width() : 0u);

        const uint64_t slot = req.first_slot;
        pv.set_va(Qwen4PatchTag::kPleStateAddr, ws_.ple_conv_state_va +
                  slot * dims_.ple_conv_slots * dims_.hidden4 * sizeof(uint16_t));
        if (req.is_spec_verify)
            pv.set_va(Qwen4PatchTag::kConvTableAddr, ws_.conv_table_va + slot * dims_.cow_stride * sizeof(int32_t));
        if (req.kv_rows_va) pv.set_va(Qwen4PatchTag::kKvRowsAddr, req.kv_rows_va);
        if (req.bank.in_use()) {
            pv.set_va(Qwen4PatchTag::kPleStateAddr, req.bank.ple_va);
            pv.set_va(Qwen4PatchTag::kConvTableAddr, req.bank.conv_table_va);
        }
        uint64_t bank_conv_va = req.bank.conv_va;
        const uint64_t conv_offset = uint64_t(req.conv_index()) * (dims_.gdn_conv_kernel - 1u) *
                                     dims_.gdn_qkv_dim * sizeof(uint16_t);
        const uint64_t packed = slot * eff_ring * (dims_.qsa_kv_dim / 2u);
        const uint64_t scales = slot * eff_ring * dims_.qsa_kv_heads * sizeof(float);
        const bool flip = (req.gdn_conv_parity & 1u) != 0u;
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            const Qwen4LayerWeights& lw = layers_[li];
            if (!lw.is_qsa) {
                const uint64_t a = lw.gdn_conv_state_a_va;
                const uint64_t b = (lw.gdn_conv_state_b_va != 0ULL) ? lw.gdn_conv_state_b_va : a;
                pv.set_gdn_conv(li, req.bank.in_use() ? bank_conv_va : (flip ? b : a) + conv_offset, (flip ? a : b) + conv_offset);
                bank_conv_va += req.bank.conv_layer_stride;
            } else {
                pv.set_qsa_kv(li, lw.qsa_k_int4_va + packed, lw.qsa_k_scale_va + scales,
                              lw.qsa_v_int4_va + packed, lw.qsa_v_scale_va + scales);
                if (req.is_spec_verify && lw.qsa_idx_k_ring_va != 0ULL && lw.qsa_idx_k_pool_va != 0ULL) {
                    const uint64_t max_pools = q4_ceil_div(dims_.max_seq, dims_.qsa_idx_kpool);
                    const uint64_t ring_off  = slot * dims_.qsa_idx_ring_lanes() * dims_.qsa_idx_head_dim * sizeof(uint16_t);
                    const uint64_t pool_off  = slot * max_pools * dims_.qsa_idx_head_dim * sizeof(uint16_t);
                    pv.set_qsa_idx_kv(li, lw.qsa_idx_k_ring_va + ring_off, lw.qsa_idx_k_pool_va + pool_off);
                }
            }
        }
        return pv;
    }

private:
    void clone_image(Qwen4DirectBucketState& bs) {
        const auto& src = bs.full_chain;
        const size_t split = q4_align_up(src.tpc_bytes(), ::ge::kEcbChunkBytes);
        auto mem = host_ecb_.alloc(split + src.mme_bytes());
        if (!mem.valid()) return; // Keep the original synchronous image usable.
        auto& dst = bs.alternate;
        dst = src;
        dst.tpc_host_ptr = mem.host_ptr;
        dst.mme_host_ptr = mem.host_ptr + split;
        std::memcpy(dst.tpc_host_ptr, src.tpc_host_ptr, src.tpc_bytes());
        std::memcpy(dst.mme_host_ptr, src.mme_host_ptr, src.mme_bytes());
        dst.prepared.tpc_exec_dev_va = mem.dev_va;
        dst.prepared.tpc_dyn_core_addr = mem.core_addr;
        dst.prepared.mme_exec_dev_va = mem.dev_va + split;
        dst.prepared.mme_dyn_core_addr = mem.core_addr + static_cast<uint32_t>(split);
    }

    // Up to two steps queued on the card (double buffered images); a fault closes the queue until clear().
    static constexpr uint32_t kQwen4DirectMaxQueued = 2u;
    ::banz::core::chain::ChainQueue queue_{};

    // The core chain route (banz/core/chain_route.hpp) of step_route_spec, on this engine's one card.
    bool make_step_route(std::string* err) {
        ::banz::core::ChainRouteSetup setup;
        setup.spec_path = cfg_.step_route_spec;
        setup.part_name = "qwen4.step";
        setup.max_rows  = cfg_.max_rows;
        return open_route(std::move(setup), err);
    }

    // The planned MoE front of planned_moe_front_spec. It plans the BF16 form with its launches apart, so a config of
    // another form is refused instead of quietly built by hand.
    bool make_planned_front(std::string* err) {
        const char* other = cfg_.dense_fp8_mme  ? "the dense FP8 matrix form (dense_fp8_mme)"
                            : cfg_.op_diet_row3 ? "the fused row 3 launch (BANZ_QWEN4_DD_ROW3 or the op diet)"
                                                : nullptr;
        if (other != nullptr) {
            if (err != nullptr) *err = std::string("BANZ_QWEN4_PLANNED_MOE_FRONT does not plan ") + other;
            return false;
        }
        planned_front_ = std::make_unique<Qwen4PlannedFront>();
        return planned_front_->load(cfg_.planned_moe_front_spec,
                                    {dims_.hidden_size, dims_.moe_num_experts, dims_.moe_topk, dims_.shared_inter,
                                     dims_.routed_scale}, err);
    }

    // The bucket's chain from `part` at the step's own width (a step the part refuses stops with its reason), staged
    // here; with the route its final ops and build options go through StepExecutor as a whole step first.
    bool build_and_stage(::banz::parts::qwen4::Qwen4DecodePart& part, const Qwen4StepRequest& plan,
                         PatchedHostEcbChain& out, std::string* err) {
        std::vector<::ge::ChainOpSpec> ops;
        if (!part.build(::banz::parts::qwen4::decode_shape(plan, ::banz::core::CardLayout{}), ops, err)) return false;
        const auto stage = [this, &out](const std::vector<::ge::ChainOpSpec>& o, const ::ge::ChainBuildOptions& b,
                                        std::string* e) {
            ::ge::CompiledChainImages compiled{};
            return backend_.compile_fn(o, b, compiled, e) && stage_compiled(compiled, {}, out, e);
        };
        return through_route(ops, chain_build_options(), stage, err) && out.valid;
    }

    // The build options of every Qwen4 decode chain, through the route or not.
    ::ge::ChainBuildOptions chain_build_options() const noexcept {
        ::banz::core::chain::StepChainChoices choice{};  // cold entry: the first op on each TPC after prefill
        choice.mme_b2b_no_eb = cfg_.mme_b2b_no_eb;
        return ::banz::core::chain::step_chain_options(choice);
    }

    bool prepare_bucket(uint32_t rows, const Qwen4MmeBank& mme_bank, std::string* err,
                        Qwen4StepRequest plan = {}) {
        plan.bucket_rows = rows;
        auto bs  = std::make_unique<Qwen4DirectBucketState>();
        bs->rows = rows;

        if (!Qwen4DirectSramLayout::build(backend_.sram_base, backend_.sram_bytes, rows, dims_,
                                          bs->sram, err, backend_.first_free, false)) {
            return false;
        }
        auto config = cfg_;
        config.use_qsa_sparse_idx =
            (!plan.is_spec_verify || plan.index_only || plan.qsa_k_sparse != 0u) && supports_index(rows);
        // Dense MME descriptors and scratch retain their padded extent. All TPC launches,
        // including KV scatter, index history, PLE convolution and recurrent state, stop
        // at the live prefix. No dummy row can commit state or participate in routing.
        const uint32_t eff_rows = plan.active_rows ? plan.active_rows : rows;
        Qwen4DirectOp9Session op9_sess{};
        const Qwen4DirectOp9Session* op9_ptr = nullptr;
        if (config.op9_moe && !config.dense_fp8_mme &&
            eff_rows >= config.op9_moe_min_rows && static_cast<bool>(ws_.create_op9_session)) {
            std::string op9_err;
            if (ws_.create_op9_session(eff_rows, op9_sess, &op9_err) && op9_sess.valid()) {
                op9_ptr = &op9_sess;
            } else {
                std::fprintf(stderr,
                             "[WARN] [QWEN4-DIRECT] op9_moe unavailable for rows=%u (fallback to TPC MoE): %s\n",
                             eff_rows, op9_err.c_str());
            }
        }
        if (planned_front_ != nullptr) {
            config.moe_front_jobs = planned_front_->at(eff_rows, err);
            if (config.moe_front_jobs == nullptr) return false;
        }
        Qwen4ChainSectionCounts sec_counts{};
        ::banz::parts::qwen4::Qwen4DecodePart part({&dims_, &config, &bs->sram, &ws_}, {&kernels_, &mme_bank, &layers_});
        part.bind_step({&plan, op9_ptr, &sec_counts});
        if (!build_and_stage(part, plan, bs->full_chain, err)) {
            return false;
        }
        if (op9_ptr != nullptr && op9_sess.upload_after_compile) {
            if (!op9_sess.upload_after_compile(err)) {
                return false;
            }
        }
        bs->op9_owner                         = std::move(op9_sess.owner);
        bs->uses_op9_moe                      = (bs->full_chain.wave_op9_count == 2u * dims_.num_layers);
        bs->full_chain.verify_op_count        = sec_counts.verify_ops;
        bs->full_chain.accept_commit_op_count = sec_counts.accept_commit_ops;
        bs->full_chain.draft_op_count         = sec_counts.draft_ops;
        bs->full_chain.fused_spec             = plan.fused_spec;
        keep_bucket(plan.chain_key(), std::move(bs));
        return true;
    }

    Qwen4DirectConfig                                                         cfg_{};
    Qwen4DirectDims                                                           dims_{};
    Qwen4KernelBank                                                           kernels_{};
    std::vector<Qwen4LayerWeights>                                            layers_;
    Qwen4WorkspaceVas                                                         ws_{};
    std::unique_ptr<Qwen4PlannedFront>                                        planned_front_;
};

} // namespace banz::qwen4
