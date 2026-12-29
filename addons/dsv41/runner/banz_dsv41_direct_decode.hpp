// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1 1214 for the direct decode engine: its kernels, switches, layers and numbers. The engine itself, its rows,
// images and waits: banz/core/direct/ (step_engine.hpp).
//
// Controls (opt-in; default OFF so existing serving & parity paths are untouched):
//   - BANZ_DSV41_DIRECT_DECODE          : Master opt-in ("0" default, "1" enables direct decode).
//   - BANZ_DSV41_DIRECT_DECODE_MAX_ROWS : Max padded row bucket eligible for direct decode
//                                         (default 96; clamped to [6 .. 96]).
//   - BANZ_DSV41_DIRECT_DECODE_AR_DRAIN : "1" restores the host drain ahead of every RoCE AllReduce
//                                         (default "0": the collective fences itself behind in-flight chains).
//
// Supported row buckets: {6, 8, 12, 16, 24, 48, 64, 72, 96} (bounded by BANZ_DSV41_DIRECT_DECODE_MAX_ROWS).

#include "banz/core/direct/direct_decode_glue.hpp"
#include "banz/core/direct/step_engine.hpp"
#include "banz/core/fanout_barrier.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/dsv41_kv_quant.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz::dsv41 {

// The rows of the step, its layouts, patch marks and banks are the core's (banz/core/direct/).
using namespace ::banz::core::direct;
namespace detail_dag {
using namespace ::banz::core::direct::launches;
}
namespace detail_ecb {
using namespace ::banz::core::direct::image_marks;
}

// ============================================================================
// 1. Constants, Env Controls & Model Topology
// ============================================================================

inline constexpr uint32_t kDirectDecodeWorldSize          = 4u;
inline constexpr uint32_t kDirectDecodeNumLayers          = 40u;
inline constexpr uint32_t kDirectDecodeDefaultMaxRows     = 96u;
inline constexpr uint32_t kDirectDecodeMinRows            = 6u;
inline constexpr uint32_t kDirectDecodeMaxRowsCap         = 96u;
inline constexpr uint32_t kDirectDecodeMaxAttnOpsStandard = 17u;
inline constexpr uint64_t kDirectDecodeG2TotalSramBytes   = 50329600ULL;            // Live Gaudi 2 usable SRAM

inline constexpr std::array<uint32_t, 9> kDirectDecodeSupportedBuckets = {
    6u, 8u, 12u, 16u, 24u, 48u, 64u, 72u, 96u
};

// Real decode TPC kernel symbols (verified present in `kernels/src/` & `tpc_elfs/`).
struct DirectDecodeKernelNames {
    // 6 fused <32 KiB decode ELFs
    static constexpr const char* kHcFusedFp8       = "banz_dsv4_dec_hc_fused_fp8";
    static constexpr const char* kAttnGlueBf16     = "banz_dsv4_dec_attn_glue_bf16";
    static constexpr const char* kDqPcieSendBf16   = "banz_dsv4_dec_dq_pcie_send_bf16";
    static constexpr const char* kMlaPvOqBf16      = "banz_dsv4_dec_mla_pv_oq_bf16";
    static constexpr const char* kRouteRmwI32      = "banz_dsv4_dec_route_rmw_i32";
    static constexpr const char* kRmw2OpF8         = "banz_dsv4_dec_rmw_2op_f8";
    // 4 resident core ELFs
    static constexpr const char* kBf16ToF8Row      = "banz_dsv4_bf16_to_f8_row";
    static constexpr const char* kHcSinkhornF32    = "mhc_sinkhorn_f32";
    static constexpr const char* kSharedMidF8      = "banz_dsv4_shared_mid_f8";
    static constexpr const char* kRouterF32        = "banz_dsv4_router_f32";
    // 3 optional auxiliary ELFs (KV-source compression, Engram & live paged-attention O-quant)
    static constexpr const char* kCsaPoolF32       = "banz_dsv41_csa_pool_f32";
    static constexpr const char* kKvWriteBf16      = "banz_dsv41_kv_write_bf16";
    static constexpr const char* kEngramGateBf16   = "banz_dsv4_engram_gate_bf16";
    static constexpr const char* kKvPrepFusedBf16  = "banz_dsv4_kv_prep_fused_bf16";
    // 3 optional floor-cut ELFs (the StepExecutor's collapse kernel and its on-card Vector-MoE pair)
    static constexpr const char* kHcNormQ32Bf16       = "banz_dsv4_hc_norm_q32_bf16";
    static constexpr const char* kMoeActivePlanI32    = "banz_dsv4_moe_active_plan_i32";
    static constexpr const char* kVmoeF8              = "banz_dsv4_mxfp4_vmoe_f8";
    // 3 optional batched MME paged-attention ELFs beside kv_gather_kernel's (`BANZ_DSV41_DD_MME_ATTN=1`, rows in {6,8,24,48,64,72,96})
    static constexpr const char* kMmePrefillFlashSink = "banz_mme_prefill_flash_sink_bf16";
    static constexpr const char* kDdKvKeylist         = "banz_dsv4_dd_kv_keylist";
    // Optional fused adjacent-serial TPC kernels (`BANZ_DSV41_FUSED_TPC_OPS=1`)
    static constexpr const char* kHcStageQ32Bf16      = "banz_dsv4_dec_hc_stage_q32_bf16";
    static constexpr const char* kDqSinkhornBf16      = "banz_dsv4_dec_dq_sinkhorn_bf16";
    // Drop-in builds of kHcStageQ32Bf16, same bits (`BANZ_DSV41_DD_HC_STAGE_FAST=1|2`)
    static constexpr const char* kHcStageQ32FastBf16   = "banz_hc_stage_q32_fast_bf16";
    static constexpr const char* kHcStageQ32FastPfBf16 = "banz_hc_stage_q32_fast_pf_bf16";
};

// BANZ_DSV41_DD_HC_STAGE_FAST: unset or 0 = the live hc_stage_q32 ELF; 1 = its fast build (norm weight batched to
// VLM, norm and FP8 loops 4 tiles at a time); 2 = the fast build plus L0 prefetch. Any other value gives 0 and says
// why in `why`.
inline constexpr StageBuilds kHcStageBuilds{
    "BANZ_DSV41_DD_HC_STAGE_FAST", "dsv41", "hc_stage_q32",
    {DirectDecodeKernelNames::kHcStageQ32Bf16, DirectDecodeKernelNames::kHcStageQ32FastBf16, DirectDecodeKernelNames::kHcStageQ32FastPfBf16}};

inline uint32_t dd_parse_hc_stage_fast(const char* raw, std::string* why) { return parse_stage_build(kHcStageBuilds, raw, why); }

inline const char* dd_hc_stage_kernel_name(uint32_t mode) noexcept { return kHcStageBuilds.files[mode <= 2u ? mode : 0u]; }

// Opt-in toggle: `BANZ_DSV41_DIRECT_DECODE=1` (default OFF = 0).
inline bool direct_decode_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_DIRECT_DECODE"); }

// Maximum row bucket handled by direct decode (`BANZ_DSV41_DIRECT_DECODE_MAX_ROWS`, default 96).
inline uint32_t direct_decode_max_rows() noexcept {
    return ::banz::core::sw::clamped<uint32_t>("BANZ_DSV41_DIRECT_DECODE_MAX_ROWS", kDirectDecodeMinRows,
                                               kDirectDecodeMaxRowsCap, kDirectDecodeDefaultMaxRows, ::banz::core::sw::Num::Digit);
}

inline constexpr bool is_direct_decode_bucket(uint32_t rows,
                                              uint32_t max_rows = kDirectDecodeDefaultMaxRows) noexcept {
    return in_buckets(kDirectDecodeSupportedBuckets, rows, max_rows);
}

// Opt-out toggle (`BANZ_DSV41_DIRECT_DECODE_AR_DRAIN=1`): drain every in-flight chain on the host before a
// RoCE AllReduce, as the engine did before the collective's own pre-doorbell ordering was relied on.
inline bool direct_decode_ar_drain_on() noexcept {
    return ::banz::core::sw::is_one("BANZ_DSV41_DIRECT_DECODE_AR_DRAIN");
}

inline bool dd_env_flag(const char* name, bool fallback) noexcept { return env_flag(name, fallback); }

inline constexpr const char* kEnvDdMmeAttn         = "BANZ_DSV41_DD_MME_ATTN";
inline constexpr const char* kDdMmeAttnKeylistElf  = "banz_dsv4_dd_kv_keylist.o";
inline constexpr const char* kDdMmeAttnMergeElf    = "banz_mme_prefill_flash_sink_bf16.o";
inline constexpr const char* kEnvDd4OpMoe         = "BANZ_DSV41_DD_4OP_MOE";

// Opt-in ("0" default): supported Direct Decode row buckets run their paged attention through the MME.
inline bool dd_mme_attn_on() noexcept {
    return dd_env_flag(kEnvDdMmeAttn, false);
}

// Opt-in ("0" default): rows >= 24 build their routed MoE chunks with the double-buffered `w13` schedule.
inline bool dd_4op_moe_on() noexcept { return dd_env_flag(kEnvDd4OpMoe, false); }

// The spin-then-park fan-out barrier (the crew's 4-rank decode / verify / MTP hand-off) is the core one
// (banz/core/fanout_barrier.hpp); the spin budget switch stays here.
using ::banz::core::FanoutBarrier;
using ::banz::core::fanout_cpu_relax;
using ::banz::core::fanout_spin_until;
using ::banz::core::fanout_spin_us_parse;
using ::banz::core::kFanoutPauseBurst;
using ::banz::core::kFanoutSpinDefaultUs;
using ::banz::core::kFanoutSpinMaxUs;

// `BANZ_DSV41_FANOUT_SPIN_US` (default 200, at most 5000; 0 parks at once, the behaviour before the spin).
inline uint32_t fanout_spin_us() noexcept {
    return fanout_spin_us_parse(std::getenv("BANZ_DSV41_FANOUT_SPIN_US"));
}

// The switches of the step (the rows' own ones are core::direct::ChainSwitches).
struct DirectDecodeConfig : ::banz::core::direct::DirectDecodeSwitches {
    DirectDecodeConfig() {
        max_rows                = kDirectDecodeDefaultMaxRows;
        single_chain_max_layers = kDirectDecodeNumLayers;
    }

    static constexpr DirectSwitchNames kNames{
        .shared_rank0_only       = "BANZ_DSV41_DD_SHARED_R0_ONLY",
        .attn_compact            = "BANZ_DSV41_DD_ATTN_COMPACT",
        .inline_vmoe             = "BANZ_DSV41_DD_VMOE",
        .rmw_double_buf          = "BANZ_DSV41_DD_4OP_MOE",
        .batched_mme_attn        = "BANZ_DSV41_DD_MME_ATTN",
        .ep4_pingpong            = "BANZ_DSV41_DD_EP4_PINGPONG",
        .async_ordered_hooks     = "BANZ_DSV41_DD_ASYNC_HOOKS",
        .disjoint_tpc_cores      = "BANZ_DSV41_DD_DISJOINT_TPC_CORES",
        .smart_cache_inv         = "BANZ_DSV41_DD_SMART_CACHE_INV",
        .fused_tpc_ops           = "BANZ_DSV41_FUSED_TPC_OPS",
        .fused_sinkhorn          = "BANZ_DSV41_FUSED_SINKHORN",
        .late_shared             = "BANZ_DSV41_DD_LATE_SHARED",
        .single_chain_ar         = "BANZ_DSV41_DD_SINGLE_CHAIN_AR",
        .single_chain_r0_taps    = "BANZ_DSV41_DD_SINGLE_CHAIN_R0_TAPS",
        .step_route              = "BANZ_DSV41_STEP_ROUTE",
        .single_chain_max_layers = "BANZ_DSV41_DD_SINGLE_CHAIN_MAX_LAYERS"};

    static DirectDecodeConfig from_env() noexcept {
        DirectDecodeConfig c{};
        c.enabled              = direct_decode_on();
        c.max_rows             = direct_decode_max_rows();
        c.drain_before_roce_ar = direct_decode_ar_drain_on();
        read_direct_switches(kNames, kDirectDecodeNumLayers, c);
        return c;
    }
};

// Whether a single-chain plan staged now carries the DSpark target-tap hooks (segment splits after the attention
// all-reduce of L37, L38, L39).
inline bool dd_single_chain_plans_target_taps(bool sink_bound, bool rank0_tap_expected,
                                              const DirectDecodeSwitches& cfg) noexcept {
    return plans_target_taps(sink_bound, rank0_tap_expected, cfg);
}

// DeepSeek V4.1 1214 layer topology helpers.
struct DirectDecodeTopology {
    static constexpr bool is_engram_layer(uint32_t layer) noexcept {
        return layer == 1u || layer == 14u;
    }
    static constexpr bool is_target_tap_layer(uint32_t layer) noexcept {
        return layer == 37u || layer == 38u || layer == 39u;
    }
    static constexpr bool is_kv_source(uint32_t layer) noexcept {
        return layer == 2u || layer == 8u || layer == 14u || layer == 20u;
    }
    static constexpr bool is_index_source(uint32_t layer) noexcept {
        return layer == 2u || layer == 8u || layer == 14u || layer == 20u ||
               layer == 24u || layer == 28u || layer == 32u || layer == 36u;
    }
    static constexpr uint32_t compress_ratio(uint32_t layer) noexcept {
        if (layer < 2u) return 0u;
        if (layer < 20u) return 2u;
        return 1u;
    }
    static constexpr bool can_fuse_post_ffn(uint32_t layer) noexcept {
        return layer >= 2u && !is_engram_layer(layer);
    }
    // The same facts as the core's rows read them.
    static constexpr ::banz::core::direct::LayerKinds kinds() noexcept {
        ::banz::core::direct::LayerKinds k{};
        for (uint32_t l = 0u; l < kDirectDecodeNumLayers; ++l) {
            const uint64_t bit = 1ULL << l;
            if (compress_ratio(l) > 0u) k.compressed |= bit;
            if (compress_ratio(l) == 2u) k.by_two |= bit;
            if (is_kv_source(l)) k.kv_source |= bit;
            if (can_fuse_post_ffn(l)) k.head_fused |= bit;
            if (is_engram_layer(l)) k.starts_chain |= bit;
            if (is_index_source(l)) k.index_source |= bit;
            if (is_target_tap_layer(l)) k.tapped |= bit;
        }
        return k;
    }
};

// DeepSeek V4.1 1214 authoritative dimensions (TP4 / EP4).
struct DirectDecodeDims : ::banz::core::direct::Dims {
    constexpr DirectDecodeDims() noexcept
        : Dims{
              .num_layers         = kDirectDecodeNumLayers,
              .hidden_size        = 5120u,
              .hc_mult            = 4u,
              .world_size         = kDirectDecodeWorldSize,
              .num_local_heads    = 16u,
              .head_dim           = 512u,
              .q_lora_rank        = 1280u,
              .kv_lora_rank       = 512u,
              .qa_kv_dim          = 1792u,  // q_lora_rank + kv_lora_rank
              .qb_dim             = 8192u,  // num_local_heads * head_dim
              .idx_q_dim          = 1024u,
              .idx_head_dim       = 128u,
              .o_local_groups     = 2u,
              .o_group_in         = 4096u,  // 8 heads * 512
              .o_lora_rank        = 1024u,
              .wob_in             = 2048u,  // o_local_groups * o_lora_rank
              .shared_inter       = 2304u,  // Full shared expert intermediate (gate+up = 4608)
              .moe_inter          = 2304u,  // Routed expert I = 2304, the whole expert (11.25 MiB FP8 per matrix)
              .num_routed_experts = 384u,
              .local_experts      = 96u,  // 384 / 4: the experts of one route set
              .moe_tp_sharded     = false,
              .topk               = 6u,  // DeepSeek V4.1 1214 num_experts_per_tok = 6
              .rope_dim           = 64u,
              .kv_ring            = 128u,
              .kv_slots           = 1u,
              .window_buf_cap     = 256u,  // MME window tile width (BF16)
              .comp_tile_w        = 512u,  // MME compressed tile width (BF16)
              .max_rope_seq       = 131072u,
              .rms_norm_eps       = 1.0e-20f,
              .hc_rms_eps         = 1.0e-20f,
              .hc_pre_eps         = 1.0e-6f,
              .hc_sinkhorn_eps    = 1.0e-6f,
              .hc_post_mult       = 2.0f,
              .hc_sinkhorn_iters  = 20u,
              .softmax_scale      = 0.044194173824159216f,  // 1 / sqrt(512)
              .swiglu_limit       = 10.0f,
              .gate_temp          = 1.0f,
              .route_scale        = 1.5f,
              // 16 query heads a card on 4 cards over the 512 wide latent, a 128 key softmax tile; the session sets them
              // from the model's spec and card count (mme_attn_shape_from_spec).
              .mme_attn           = {16u, 512u, 128u, true},
              .layers             = DirectDecodeTopology::kinds()} {}
};

// ============================================================================
// 6. Runtime Bindings: Kernels, Layer Weights, MME Templates & Dynamic Step Args
// ============================================================================
template <typename LoadKern>
inline const char* load_hc_stage_kernel(LoadKern& load_kern, DirectDecodeKernelEntry& dst, bool log) {
    return load_stage_build(kHcStageBuilds, load_kern, dst, log);
}

template <typename LoadKern>
inline bool load_slot_list_kernels(LoadKern& load_kern, DirectDecodeKernelBank& kb) {
    return load_slot_lists(DirectDecodeKernelNames::kDdKvKeylist, load_kern, kb);
}

} // namespace banz::dsv41
#include "banz_dsv41_ep4_pingpong.hpp"
namespace banz::dsv41 {

// ============================================================================
// 8. The engine (banz/core/direct/step_engine.hpp) with DeepSeek's facts
// ============================================================================

struct DirectDecodeModel {
    static constexpr uint32_t kWorld           = kDirectDecodeWorldSize;
    static constexpr uint32_t kPingPongMaxRows = kEp4PingPongMaxRows;
    using PingPong = DirectDecodeEp4PingPongBinding;

    static constexpr bool is_bucket(uint32_t rows, uint32_t max_rows) noexcept { return is_direct_decode_bucket(rows, max_rows); }
    // Why the pack's experts are not the ones the ping pong kernels are made for, else nullptr.
    static const char* ping_pong_blocker(const Dims& d) noexcept {
        return d.moe_tp_sharded || d.rank_moe_inter() != kEp4PingPongInter || d.rank_experts() != kEp4PingPongLocalExperts ||
                       d.hidden_size != kEp4PingPongHidden
                   ? "requires EP4 MoE pack (I_rank=2304, E_local=96, H=5120)"
                   : nullptr;
    }
    static const PingPong& ping_pong_layer(const PingPong& b, uint32_t li, PingPong& scratch) { return pingpong_layer_binding(b, li, scratch); }
    template <typename... A>
    static std::vector<::ge::ChainOpSpec> ping_pong_ops(A&&... a) { return detail_dag::build_ffn_pingpong_ops(std::forward<A>(a)...); }

    // What the route kernel may publish for a route set.
    static constexpr ::banz::core::chain::CountedLimits kRouteLimits{
        "DirectDecodeEngine route_rmw_i32", "ELF predates the 2-tier route (rebuild banz_dsv4_dec_route_rmw_i32)",
        kDirectDecodeRouteAbiTwoTier, kDirectDecodeMaxM8Slots, kDirectDecodeMaxM32Slots};

    // Its names in the engine's messages.
    static constexpr const char* kRoutePart         = "dsv41.direct_chain";
    static constexpr const char* kInlineSwitch      = "BANZ_DSV41_DD_VMOE";
    static constexpr const char* kPingPongSwitch    = "BANZ_DSV41_DD_EP4_PINGPONG";
    static constexpr const char* kWholeStepSwitch   = "BANZ_DSV41_DD_SINGLE_CHAIN_AR";
    static constexpr const char* kFusedOpsSwitch    = "BANZ_DSV41_FUSED_TPC_OPS";
    static constexpr const char* kInlineKernels     = "banz_dsv4_moe_active_plan_i32 / banz_dsv4_mxfp4_vmoe_f8";
    static constexpr const char* kKeyListKernel     = "banz_dsv4_dd_kv_keylist";
    static constexpr const char* kKvPrepKernel      = "banz_dsv4_kv_prep_fused_bf16";
    static constexpr const char* kExpertsKernel     = "banz_dsv4_dec_rmw_2op_f8";
    static constexpr const char* kNormKernel        = "banz_dsv4_hc_norm_q32_bf16";
    static constexpr const char* kShardedRepackTool = "addons/dsv41/pack/banz_dsv41_repack_tp4_moe.py";
};

using DirectDecodeEngine      = ::banz::core::direct::StepEngine<DirectDecodeModel>;
using DirectDecodeBucketState = DirectDecodeEngine::State;

} // namespace banz::dsv41
