// SPDX-License-Identifier: Apache-2.0
#pragma once
// Boot-Time Tight Power-of-Two Per-Channel Dense FP8_143 Weight Converter & MME Driver
// for DeepSeek V4.1 1214 (`addons/dsv41/runner/banz_dsv41_dense_fp8.hpp`).
//
// Controls (all default OFF unless BANZ_DSV41_DENSE_FP8=1 so the BF16 baseline stays 100% bit-exact):
//   - BANZ_DSV41_DENSE_FP8=1         : Replaces `BANZ_DSV41_CACHE_DENSE_BF16=1`'s 5.49 GiB/rank
//                                      BF16 dense weight expansion with boot-time native
//                                      per-channel PoT `FP8_143` `[K, N]` weights (2.74 GiB/rank)
//                                      + FP32 `c_scale[N]` (4.02 MiB/rank) via
//                                      `banz_dsv4_mxfp8_to_f8_pc.o` (Mode 0 for single-K-piece
//                                      projections, Mode 1 + Mode 2 for multi-K-piece projections
//                                      such as `dsv4_shared_down`) and dispatches native
//                                      865-TFLOPS `FP8_143 -> BF16` MME GEMMs with dynamic
//                                      per-row quant/rescale (`banz_dsv4_bf16_to_f8_row.o`).
//   - BANZ_DSV41_DENSE_FP8_INPLACE=1 : Opt-in in-place conversion for 256B-aligned single-piece
//                                      projections (`mla_q_b_proj`, `attn_o_b_proj`, `engram_wkv`,
//                                      `idx_wq_b`, `mtp_main_proj`), reducing new HBM allocation
//                                      (mutates their uploaded `WeightAddrs::sources` buffers
//                                      in-place with strict `orig_va` deduplication).
//   - BANZ_DSV41_DENSE_FP8_MTP=0|1   : Default ON (`1`) when `BANZ_DSV41_DENSE_FP8=1`; also
//                                      converts DSpark/MTP stage projections (`L40..L42`) and
//                                      `L40.mtp_main_proj` (`[5120, 15360]`) to native FP8_143.
//                                      Set to `0` to disable MTP dense FP8 for A/B comparison.
//   - BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT=0|1 :
//                                      Default ON (`1`) when `BANZ_DSV41_DENSE_FP8=1` (auto-OFF
//                                      under `BANZ_STEP_FAMILY_TIMING=1` and batch-diff trace).
//                                      Eliminates redundant per-row input-quant TPC launches +
//                                      barriers/step by fusing FP8_143 + FP32 row_scale emission
//                                      directly into:
//                                        (a) `attn_oa_act_quant` -> `attn_o_b_proj` (-40; dual-plane
//                                            `fp8_fake_quant_b32_bf16` scale_fmt=24, or Mode 3 fallback)
//                                        (b) `mhc_pre_attn_collapse` -> `mla_qkv_a_proj` (-40; flags|8)
//                                        (c) `mhc_pre_ffn_collapse` -> `dsv4_shared_up` (flags|8,
//                                            fail-closed when BF16 `ffn_in_q8` readers exist)
//                                        (d) `mla_q_norm` -> `mla_q_b_proj` + `idx_wq_b` (-48; flags|8)
//   - BANZ_DSV41_DENSE_FP8_FUSE_QB_ROPE=0|1 :
//                                      Default ON (`1`) when `BANZ_DSV41_DENSE_FP8=1` (auto-OFF
//                                      under `BANZ_STEP_FAMILY_TIMING=1` and batch-diff trace).
//                                      Fuses `mla_q_b_proj`'s post-MME rescale into the following
//                                      `attn_causal_paged/rope_tail_bf16` or
//                                      `attn_mla_dsa_sparse/rope_tail_bf16` (`grouped | 2`), saving
//                                      -40 TPC launches, -40 barriers, and -1.28 GiB HBM on b=2048.
//   - BANZ_DSV41_DENSE_FP8_FUSE_SHDOWN_COMBINE=0|1 :
//                                      Default ON (`1`) when `BANZ_DSV41_DENSE_FP8=1` (auto-OFF
//                                      under `BANZ_STEP_FAMILY_TIMING=1` and batch-diff trace).
//                                      Fuses `dsv4_shared_down`'s post-MME rescale into the following
//                                      `moe_combine_shared` (`mode |= 32`, reusing unread T0/T1 as
//                                      `sh_row_scale` / `sh_col_scale`), saving -40 TPC launches,
//                                      -40 barriers, and -800 MiB HBM on b=2048 (-38.4 MiB on b=96).
//   - BANZ_DSV41_DENSE_FP8_ATTN_OA=0|1 :
//                                      Opt-in default OFF (`0`) so champion defaults keep lossless
//                                      BF16 on `attn_o_a_proj` for peak MTP acceptance. Set `1` to
//                                      convert BF16 grouped `attn_o_a_proj` (`40+3` layers x 2 groups
//                                      x `[1024, 4096]`, 640 MiB/step backbone) in-place (0 MiB net
//                                      new weight HBM!) to native per-channel `FP8_143` at boot and
//                                      fuse input quant into `banz_dsv4_kv_prep_fused_bf16` Mode 3
//                                      (40/40 layers, -40 launches & barriers).
//
// Covered dense op families (9 families, 250 Backbone + 19 MTP GEMMs on TP4):
//   1. `mla_qkv_a_proj`   (40+3x [1792, 5120], 2 row-pieces, Mode 0)    : 376.25 MiB FP8
//   2. `mla_q_b_proj`     (40+3x [8192, 1280], 1 piece, Mode 0)         : 430.00 MiB FP8
//   3. `attn_o_b_proj`    (40+3x [5120, 2048], 1 piece, Mode 0)         : 430.00 MiB FP8
//   4. `dsv4_shared_up`   (40+3x [4608, 5120], 8 row-pieces, Mode 0)    : 967.50 MiB FP8
//   5. `dsv4_shared_down` (40+3x [5120, 2304], 4 K-pieces, Mode 1 + 2)  : 483.75 MiB FP8
//   6. `engram_wkv`       ( 2x   [25600, 6144], 1 piece, Mode 0)        : 300.00 MiB FP8
//   7. `idx_wq_b`         ( 8x   [1024, 1280], 1 piece, Mode 0)         :  10.00 MiB FP8
//   8. `mtp_main_proj`    ( 1x   [5120, 15360], 1 piece, Mode 0)        :  75.00 MiB FP8
//   9. `attn_o_a_proj`    (40+3x 2g x [1024, 4096], BF16 -> FP8 boot)   : 344.00 MiB FP8

#include "banz/core/ffn/dense_fp8_cache.hpp"
#include "banz/core/switch_text.hpp"
#include "banz_dsv41_fp8_mme.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kDsv41DenseFp8ConvKernelFile = "banz_dsv4_mxfp8_to_f8_pc.o";
inline constexpr const char* kDsv41DenseFp8ConvKernelName = "banz_dsv4_mxfp8_to_f8_pc";
inline constexpr const char* kDsv41DenseFp8KvpKernelFile  = "banz_dsv4_kv_prep_fused_bf16.o";
inline constexpr const char* kDsv41DenseFp8KvpKernelName  = "banz_dsv4_kv_prep_fused_bf16";
inline constexpr const char* kDsv41CombineKernelName      = "banz_dsv4_moe_combine_f32";
// Default minimum row count for inline `expand_fn` chain fusion; rows < threshold use lean `replace_fn`
// per-op PreparedChains so small decode/MTP buckets avoid 200 MiB `chain_slab_` bloat/spill.
inline constexpr uint32_t    kDenseFp8InlineMinRowsDefault = 64u;

inline bool dense_fp8_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_DENSE_FP8"); }

inline bool dense_fp8_inplace_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_DENSE_FP8_INPLACE"); }

inline bool dense_fp8_mtp_on() noexcept {
    if (!dense_fp8_on()) return false;
    return ::banz::core::sw::not_zero("BANZ_DSV41_DENSE_FP8_MTP");
}

inline bool dense_fp8_skip_in_quant_only_on() noexcept {
    return ::banz::core::ffn::dense_fp8_fusion_on(dense_fp8_on(), "BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT");
}

// Fewest plan rows on which skip_in_quant paths (a) oa, (b) mhc_pre and (d) q_norm may run. Default 1 keeps today's
// plans. 2 keeps the one row plan on plain input quant: on the card those paths gave garbage at rows=1 only
// (speed4 onerow lane, 12-22), while qb_rope and shdown_combine stayed on and were correct.
inline uint32_t dense_fp8_skip_in_quant_min_rows() noexcept {
    static constexpr const char* kName = "BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT_MIN_ROWS";
    static const uint32_t min_rows = ::banz::core::ffn::skip_quant_min_rows_from(std::getenv(kName), kName, "dsv41");
    return min_rows;
}

inline bool dense_fp8_fuse_qb_rope_on() noexcept {
    return ::banz::core::ffn::dense_fp8_fusion_on(dense_fp8_on(), "BANZ_DSV41_DENSE_FP8_FUSE_QB_ROPE");
}

inline bool dense_fp8_fuse_shdown_combine_on() noexcept {
    return ::banz::core::ffn::dense_fp8_fusion_on(dense_fp8_on(), "BANZ_DSV41_DENSE_FP8_FUSE_SHDOWN_COMBINE");
}

inline bool dense_fp8_attn_oa_on() noexcept {
    if (!dense_fp8_on()) return false;
    return ::banz::core::sw::is_one("BANZ_DSV41_DENSE_FP8_ATTN_OA");
}

inline bool dense_fp8_skip_in_quant_on() noexcept {
    return dense_fp8_skip_in_quant_only_on() || dense_fp8_fuse_qb_rope_on() ||
           dense_fp8_fuse_shdown_combine_on();
}

inline uint32_t dense_fp8_inline_min_rows() noexcept {
    return ::banz::core::ffn::inline_min_rows_from(std::getenv("BANZ_DSV41_DENSE_FP8_INLINE_MIN_ROWS"),
                                                   kDenseFp8InlineMinRowsDefault);
}

inline bool should_inline_expand(uint32_t rows) noexcept {
    return rows >= dense_fp8_inline_min_rows();
}

inline bool is_dense_fp8_op_name(std::string_view op) noexcept {
    return op == "dsv4_shared_up" || op == "dsv4_shared_down" || op == "mla_qkv_a_proj" ||
           op == "mla_q_b_proj" || op == "attn_o_b_proj" || op == "engram_wkv" ||
           op == "idx_wq_b" || op == "mtp_main_proj";
}

inline bool is_dense_fp8_op_key(std::string_view key) noexcept {
    return is_dense_fp8_op_name(::banz::core::ffn::op_of_key(key));
}

// The core's dense FP8 GEMMs (banz/core/ffn/) under this model's names.
using ::banz::core::ffn::SourceVas;
using ::banz::core::ffn::align_up_64_u32;
using ::banz::core::ffn::has_source;
using ::banz::core::ffn::kDenseFp8DualMmeMinRows;
using ::banz::core::ffn::make_bf16_q32_to_f8_params;
using ::banz::core::ffn::skip_in_quant_paths_for_rows;

// Inputs that outlive the next GEMM's quant (core::ffn::FusedScratch): `mla_q_b_proj` (scales read by `rope_tail_bf16`),
// `dsv4_shared_up` (written by the collapse, read behind the gate and the routed experts) and the scales
// `moe_combine_shared` reads.
inline constexpr ::banz::core::ffn::OwnScratchRule kDenseOwnScratch[] = {{"mla_q_b_proj", 1280u}, {"dsv4_shared_up"}, {}};

inline constexpr ::banz::core::ffn::DenseFp8Form kDenseFp8Form{
    {kDsv41DenseFp8ConvKernelName, kDsv41DenseFp8ConvKernelFile},
    {kDsv41Bf16ToF8KernelName, kDsv41Bf16ToF8KernelFile},
    kDenseOwnScratch,
    "dsv41 dense_fp8"};

// "layers.<n>.rest" -> "mtp.<stage>.rest"
inline std::string mtp_source_name(const std::string& name, uint32_t stage) {
    static constexpr std::string_view kLayers = "layers.";
    if (name.rfind(kLayers.data(), 0u, kLayers.size()) != 0u) return name;
    const size_t dot = name.find('.', kLayers.size());
    return dot == std::string::npos ? name : "mtp." + std::to_string(stage) + name.substr(dot);
}

inline constexpr const char* kMtpStageOps[] = {"mla_qkv_a_proj", "mla_q_b_proj", "attn_o_b_proj", "dsv4_shared_up",
                                               "dsv4_shared_down"};

// One Backbone GEMM of each stage op, for its split over the cards.
inline std::unordered_map<std::string, GemmSource> mtp_stage_forms(const ::ge::LayerGraph& backbone) {
    std::unordered_map<std::string, GemmSource> forms;
    for (const GemmSource& g : gemm_sources(backbone)) {
        const size_t dot = g.key.find('.');
        if (g.expand != Expand::Fp8Block32 || g.n <= 0 || g.k <= 0 || g.pieces.empty() || dot == std::string::npos) continue;
        const std::string op = g.key.substr(dot + 1u);
        for (const char* want : kMtpStageOps) {
            if (op == want) forms.emplace(op, g);
        }
        if (forms.size() == std::size(kMtpStageOps)) break;
    }
    return forms;
}

// Derives DSpark/MTP stage dense FP8 sources (`L40..L42` + `L40.mtp_main_proj`) directly from
// the Backbone graph's per-TP shapes and uploaded `sources` map (thread-safe, zero recompile).
inline std::vector<GemmSource> collect_mtp_sources_from_backbone(const ::ge::LayerGraph& backbone,
                                                                 const SourceVas& sources) {
    std::vector<GemmSource> out;
    const std::string mp_w = "mtp.0.main_proj.weight", mp_s = "mtp.0.main_proj.scale";
    if (backbone.options().dspark_graph != ::ge::DsparkGraph::Backbone) return out;
    if (!has_source(sources, mp_w) || !has_source(sources, mp_s)) return out;
    const uint32_t base = mtp_backbone_layers(backbone);
    const int64_t  h    = static_cast<int64_t>(backbone.spec().hidden_size);
    const int64_t  k    = h * static_cast<int64_t>(mtp::kDefaultMtpTapCount);
    if (h > 0 && k > 0) {
        out.push_back({"L" + std::to_string(base) + ".mtp_main_proj", Expand::Fp8Block32, h, k,
                       {BPiece{mp_w, mp_s, 0, 0, h, k}}});
    }
    const auto forms = mtp_stage_forms(backbone);
    for (uint32_t stage = 0u; stage < mtp::kDefaultMtpStages; ++stage) {
        for (const char* op : kMtpStageOps) {
            const auto it = forms.find(op);
            if (it == forms.end()) continue;
            GemmSource mg = it->second;
            mg.key        = ::banz::core::ffn::dense_op_key(int32_t(base + stage), op);
            bool all_present = true;
            for (BPiece& p : mg.pieces) {
                p.weight    = mtp_source_name(p.weight, stage);
                p.scale     = mtp_source_name(p.scale, stage);
                all_present = all_present && has_source(sources, p.weight) && has_source(sources, p.scale);
            }
            if (all_present) out.push_back(std::move(mg));
        }
    }
    return out;
}

// BF16 `attn_o_a_proj` of every Backbone layer; the draft stages keep BF16, so that drafts are accepted as before.
inline std::vector<::banz::core::ffn::Bf16Gemm> attn_oa_gemms(const ::ge::LayerGraph& graph, const SourceVas& op_vas) {
    std::vector<::banz::core::ffn::Bf16Gemm> out;
    if (graph.options().dspark_graph != ::ge::DsparkGraph::Backbone) return out;
    for (const ::ge::LayerPlan& lp : graph.layers()) {
        for (const ::ge::LayerOpNode& node : lp.ops) {
            const auto* mp = node.name == "attn_o_a_proj" ? std::get_if<::ge::OpMmeGemmPayload>(&node.payload) : nullptr;
            if (mp == nullptr || mp->shape.dtype != ::ge::MmeDType::BF16 ||
                mp->shape.out_dtype != ::ge::MmeDType::BF16 || mp->shape.trans_a != 0u || mp->shape.trans_b != 1u) {
                continue;
            }
            const std::string key = ::banz::core::ffn::dense_op_key(int32_t(lp.logical_layer_id), "attn_o_a_proj");
            const auto        it  = op_vas.find(key);
            if (it == op_vas.end()) continue;
            out.push_back({key, it->second, std::max<uint32_t>(1u, mp->shape.batch), mp->shape.n, mp->shape.k});
        }
    }
    return out;
}

// This model's words for the core's cache (banz/core/ffn/dense_fp8_cache.hpp).
struct DenseFp8Model {
    using Driver = RankDriver;
    using Addrs  = WeightAddrs;
    using Kernel = RoceFp32Kernel;

    static constexpr const ::banz::core::ffn::DenseFp8Form& kForm = kDenseFp8Form;
    static constexpr ::banz::core::ffn::DenseFusionNames    kNames{
        .quants            = {"attn_oa_act_quant", "mtp_tap_act_quant"},
        .rope_quant        = {"attn_o_rope_inverse", "attn_o_act_quant", "attn_o_a_proj"},
        .attn_norm         = "mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16",
        .ffn_norm          = "mhc_pre_ffn_collapse/banz_dsv4_hc_norm_q32_bf16",
        .query_norms       = {"mla_q_norm", "mtp_main_norm"},
        .query_gemm        = "mla_q_b_proj",
        .ropes             = {"attn_causal_paged/rope_tail_bf16", "attn_mla_dsa_sparse/rope_tail_bf16"},
        .down_gemm         = "dsv4_shared_down",
        .down_reader       = "moe_combine_shared",
        .norm_kernel       = "banz_dsv4_hc_norm_q32_bf16",
        .fake_quant_kernel = "fp8_fake_quant_b32_bf16",
        .rope_kernel       = "rope_tail_bf16",
        .reader_kernel     = kDsv41CombineKernelName,
        .rope_quant_kernel = kDsv41DenseFp8KvpKernelName,
        .rope_quant_file   = kDsv41DenseFp8KvpKernelFile,
        .tag               = "dsv41 dense_fp8"};

    static ::banz::core::ffn::DenseFusionSwitches switches() noexcept {
        return {dense_fp8_skip_in_quant_only_on(), dense_fp8_skip_in_quant_min_rows(), dense_fp8_fuse_qb_rope_on(),
                dense_fp8_fuse_shdown_combine_on(), dense_fp8_attn_oa_on()};
    }
    static bool in_place() noexcept { return dense_fp8_inplace_on(); }

    // Every Fp8Block32 dense op family of the graph; with BANZ_DSV41_DENSE_FP8_MTP the uploaded draft stages' too.
    template <class Cache>
    static bool stored(const Cache& cache, const RankDriver& d, const WeightAddrs& addrs,
                       std::vector<::banz::core::ffn::StoredGemm>& out, std::string* err) {
        std::vector<GemmSource> srcs = gemm_sources(d.graph());
        if (dense_fp8_mtp_on()) {
            for (GemmSource& g : collect_mtp_sources_from_backbone(d.graph(), addrs.sources)) srcs.push_back(std::move(g));
        }
        for (const GemmSource& g : srcs) {
            if (g.expand != Expand::Fp8Block32 || !is_dense_fp8_op_key(g.key)) continue;
            if (!cache.add_stored(g, addrs.sources, out, err)) return false;
        }
        return true;
    }
    static std::vector<::banz::core::ffn::Bf16Gemm> bf16(const RankDriver& d, const WeightAddrs& addrs) {
        return attn_oa_gemms(d.graph(), addrs.op_weight_vas);
    }

    // MtpCommit and MtpDraft reuse norms and taps over several stages: they keep plain dense FP8, so drafts are accepted
    // as before.
    static bool fuses_graph(const RankDriver& d) noexcept {
        return d.graph().options().dspark_graph == ::ge::DsparkGraph::Backbone;
    }
    static bool sum_may_own_reader(const RankDriver& d, uint32_t rows) noexcept {
        return d.graph().world_size() == 4u && roce_direct_rx_may_own(rows);
    }
};

using DenseFp8Cache = ::banz::core::ffn::DenseFp8CacheOf<DenseFp8Model>;

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::DenseFp8Cache;
using ::banz::dsv41::dense_fp8_on;
using ::banz::dsv41::dense_fp8_skip_in_quant_on;
using ::banz::dsv41::kDenseFp8DualMmeMinRows;
using ::banz::dsv41::should_inline_expand;
} // namespace banz::dsv41_weights
