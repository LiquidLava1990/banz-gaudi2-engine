// SPDX-License-Identifier: Apache-2.0
#pragma once
// Boot-Time BF16 MME + Multi-TPC Mean-Square Driver for DeepSeek V4.1 mHC Mixes
// (`addons/dsv41/runner/banz_dsv41_hc_mixes_mme.hpp`).
//
// Controls (default OFF so the exact FP32 TPC baseline stays bit-exact when unset):
//   - BANZ_DSV41_HC_MIXES_MME=1          : Replaces `mhc_pre_attn_collapse/banz_dsv4_hc_mixes_f32`
//                                          and `mhc_pre_ffn_collapse/banz_dsv4_hc_mixes_f32` on
//                                          prefill chunks (`rows >= min_rows`) with:
//                                            1. Native Gaudi 2 MME BF16 -> FP32 GEMM:
//                                                 `fn_bf16 [M=24, W=20480] @ x^T [W=20480, T] -> mixes [24, T]`
//                                               Writing directly in token-fastest `mixes_t [T, 24]` layout
//                                               expected by `mhc_sinkhorn_f32` (zero transpose kernel, zero
//                                               scratch HBM buffer!).
//                                            2. Existing 24-TPC `mhc_ms_bf16.o` (multi-TPC per-token mode,
//                                               0 SRFs, compensated 0-ULP FP32 sum) for `ms[T]` when
//                                               `flags & 1 != 0`.
//   - BANZ_DSV41_HC_MIXES_MME_MIN_ROWS=N : Minimum launch row bucket (default 5; accepts 1..4096)
//                                          to dispatch on MME instead of the FP32 TPC kernel.
//   - BANZ_DSV41_HC_MIXES_INLINE=0|1     : Inline-expand into enclosing StepExecutor PreparedChain
//                                          via `expand_op_into_chain` when `rows >= inline_min_rows`
//                                          (default 1; set 0 to force standalone `run_op` fallback).
//   - BANZ_DSV41_HC_MIXES_INLINE_MIN_ROWS=N : Minimum row bucket for inline chain expansion
//                                             (default 1; accepts 1..4096 so decode buckets b=1..24
//                                             also stay inline with zero chain breaks).
//   - BANZ_DSV41_HC_MIXES_OVERLAP=0|1    : Run MME `fn_bf16 @ x^T` and TPC `mhc_ms_bf16` concurrently
//                                          in the same barrier group (`kChainOpSameGroupAsPrev`) and
//                                          emit the immediately following Sinkhorn consumer with
//                                          `kWaitAll` (default 1; set 0 for serial `kWaitMme`).
//   - BANZ_DSV41_HC_MIXES_FUSE_SINKHORN=0|1 : Fuse `mhc_sinkhorn_f32` directly into the following
//                                          `banz_dsv4_hc_norm_q32_bf16` (`flags |= 16`, 12 tensors,
//                                          7 SRFs), eliminating 80 Sinkhorn TPC launches + 80 GPU
//                                          barriers per forward step across all buckets while
//                                          preserving W15B MME+TPC overlap and dense_fp8 skip-quant
//                                          (`flags | 8`) (default 1; set 0 for standalone Sinkhorn).
//   - BANZ_DSV41_HC_MIXES_FUSE_MS_POST=0|1 : Upgrade the immediately preceding `mhc_ms_post_bf16`
//                                          producer of `r0`'s `x` stream (`mhc_post_mixer_scatter`
//                                          and non-Engram `mhc_post_ffn_scatter`, `rows >= 1`) to
//                                          `mode=3` (P6-15 fused `ms_out[t]` accumulation), omitting
//                                          `mhc_ms_bf16` completely so `r0` emits ONLY the BF16 MME
//                                          GEMM and `r2` (`hc_norm`) waits on `kWaitMme` (zero TPC
//                                          wait barrier, -77 launches & -6.16 GiB HBM reads on 2K;
//                                          default 1, set 0 to disable).
//
//   - BANZ_CORE_LATE_MIX=0|1              : (default 0; core/chain/late_side.hpp) the norm starts beside the mixing GEMM,
//                                          whose result it never reads, and the Sinkhorn leaves the norm: the
//                                          standalone `mhc_sinkhorn_f32` runs behind the next matrix job (attention
//                                          stage: `mla_qkv_a_proj`; FFN stage: the router GEMM), before the next TPC
//                                          op. Same bytes (kernels/tests/hc_norm_split), same launches plus one a
//                                          stage. Only stages of the form P6-15 with the Sinkhorn fused take it.
//
// HBM footprint (DeepSeek V4.1 1214: 40 layers x 2 stages = 80 weights, M=24, W=20480):
//   - 80 * 24 * 20480 * 2 B = 78,643,200 B (75.00 MiB) + 400 KiB disjoint mixes/ms scratch tail
//     in one contiguous 256B-aligned slab (75.39 MiB total).
//   - The weights, the matrix job, the kept chains, the stages' plan and the step's hooks are the core's
//     (banz/core/residual/stream_mix.hpp, mix_stages.hpp).
//   - Zero new TPC ELF (reuses resident `mhc_ms_bf16.o` and `banz_dsv4_hc_norm_q32_bf16.o`).

#include "banz/core/chain/late_side.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/residual/mix_stages.hpp"
#include "banz/core/residual/stream_mix.hpp"
#include "banz/core/switch_text.hpp"

#include "banz_dsv41_fp8_mme.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_weights.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/step_executor.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kDsv41MhcMsKernelFile        = "mhc_ms_bf16.o";
inline constexpr const char* kDsv41MhcMsKernelName        = "mhc_ms_bf16";
inline constexpr const char* kDsv41MhcPostKernelName      = "mhc_ms_post_bf16";
inline constexpr const char* kDsv41MhcSinkhornKernelName  = "mhc_sinkhorn_f32";
inline constexpr const char* kDsv41HcMixesTpcKernelName   = "banz_dsv4_hc_mixes_f32";
inline constexpr const char* kDsv41HcNormKernelName       = "banz_dsv4_hc_norm_q32_bf16";
inline constexpr const char* kHcMixesPreAttnOpName        = "mhc_pre_attn_collapse/banz_dsv4_hc_mixes_f32";
inline constexpr const char* kHcMixesPreFfnOpName         = "mhc_pre_ffn_collapse/banz_dsv4_hc_mixes_f32";
inline constexpr const char* kHcSinkhornPreAttnOpName     = "mhc_pre_attn_collapse/mhc_sinkhorn_f32";
inline constexpr const char* kHcSinkhornPreFfnOpName      = "mhc_pre_ffn_collapse/mhc_sinkhorn_f32";
inline constexpr const char* kHcNormPreAttnOpName         = "mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16";
inline constexpr const char* kHcNormPreFfnOpName          = "mhc_pre_ffn_collapse/banz_dsv4_hc_norm_q32_bf16";
inline constexpr const char* kHcPostMixerOpName           = "mhc_post_mixer_scatter/mhc_ms_post_bf16";
inline constexpr const char* kHcPostAttnOpName            = "mhc_post_attn_scatter/mhc_ms_post_bf16";
inline constexpr const char* kHcPostFfnOpName             = "mhc_post_ffn_scatter/mhc_ms_post_bf16";
inline constexpr uint32_t    kHcMixesDefaultMinRows       = 5u;
inline constexpr uint32_t    kHcMixesInlineMinRowsDefault = 1u;
using ::banz::core::residual::kMeanSquareInScatterMinRows;
inline constexpr uint32_t    kHcMixesMaxMinRows           = 4096u;

inline bool hc_mixes_mme_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_HC_MIXES_MME"); }

inline uint32_t hc_mixes_mme_min_rows() noexcept {
    return ::banz::core::sw::in_range<uint32_t>("BANZ_DSV41_HC_MIXES_MME_MIN_ROWS", 1ul, kHcMixesMaxMinRows,
                                                kHcMixesDefaultMinRows);
}

inline bool hc_mixes_inline_on() noexcept { return ::banz::core::sw::not_zero("BANZ_DSV41_HC_MIXES_INLINE"); }

inline uint32_t hc_mixes_inline_min_rows() noexcept {
    return ::banz::core::sw::in_range<uint32_t>("BANZ_DSV41_HC_MIXES_INLINE_MIN_ROWS", 1ul, kHcMixesMaxMinRows,
                                                kHcMixesInlineMinRowsDefault);
}

inline bool hc_mixes_overlap_on() noexcept { return ::banz::core::sw::not_zero("BANZ_DSV41_HC_MIXES_OVERLAP"); }

inline bool hc_mixes_fuse_sinkhorn_on() noexcept {
    return ::banz::core::sw::not_zero("BANZ_DSV41_HC_MIXES_FUSE_SINKHORN");
}

inline bool hc_mixes_fuse_ms_post_on() noexcept {
    return ::banz::core::sw::not_zero("BANZ_DSV41_HC_MIXES_FUSE_MS_POST");
}

inline bool hc_mixes_step_family_timing_on() noexcept { return ::banz::core::sw::is_one("BANZ_STEP_FAMILY_TIMING"); }

inline bool is_hc_mixes_op_name(std::string_view op_name) noexcept {
    return op_name == kHcMixesPreAttnOpName || op_name == kHcMixesPreFfnOpName;
}

inline bool is_mhc_post_scatter_op_name(std::string_view op_name) noexcept {
    return op_name == kHcPostMixerOpName || op_name == kHcPostAttnOpName || op_name == kHcPostFfnOpName;
}

inline bool is_matching_hc_sinkhorn_op(std::string_view mixes_op, std::string_view next_op) noexcept {
    return (mixes_op == kHcMixesPreAttnOpName && next_op == kHcSinkhornPreAttnOpName) ||
           (mixes_op == kHcMixesPreFfnOpName && next_op == kHcSinkhornPreFfnOpName);
}

inline bool is_matching_hc_norm_op(std::string_view sink_op, std::string_view norm_op) noexcept {
    return (sink_op == kHcSinkhornPreAttnOpName && norm_op == kHcNormPreAttnOpName) ||
           (sink_op == kHcSinkhornPreFfnOpName && norm_op == kHcNormPreFfnOpName);
}

// Builds the `WeightAddrs::params` key `"L<layer>.mhc_pre_<stage>_collapse|fn"` for a layer and op name.
// Accepts either full `"mhc_pre_<stage>_collapse/banz_dsv4_hc_mixes_f32"` or prefix `"mhc_pre_<stage>_collapse"`.
inline std::string hc_mixes_param_key(int32_t layer_idx, std::string_view op_name) {
    if (layer_idx < 0) return {};
    const size_t slash = op_name.find('/');
    const std::string_view base = (slash == std::string_view::npos) ? op_name : op_name.substr(0u, slash);
    if (base != "mhc_pre_attn_collapse" && base != "mhc_pre_ffn_collapse") {
        return {};
    }
    std::string out = "L";
    out += std::to_string(layer_idx);
    out.push_back('.');
    out.append(base.data(), base.size());
    out += "|fn";
    return out;
}

// The core's mixing part (banz/core/residual/stream_mix.hpp) under this model's names.
inline constexpr ::banz::core::residual::StreamMixForm kHcMixesForm{
    {kDsv41MhcMsKernelName, kDsv41MhcMsKernelFile}, kDsv41MhcSinkhornKernelName, is_hc_mixes_op_name, hc_mixes_param_key};

inline constexpr ::banz::core::residual::MixStageForm kHcMixesStages{"dsv41 hc_mixes_mme", is_matching_hc_sinkhorn_op,
                                                                      is_matching_hc_norm_op, is_mhc_post_scatter_op_name};

// Per-rank BF16 `hc_fn` weights and matrix jobs and the plan that fuses the ops around them (the core's MixStages) with
// this model's sources, kernels and switches: the Sinkhorn goes into `banz_dsv4_hc_norm_q32_bf16`, the mean squares into
// the `mhc_ms_post_bf16` scatter before.
struct HcMixesMmeCache : ::banz::core::residual::MixStages {
    HcMixesMmeCache() : MixStages(kHcMixesForm, kHcMixesStages) {}

    // Boot-time FP32 -> BF16 RHNE conversion of all `mhc_pre_attn_collapse|fn` and
    // `mhc_pre_ffn_collapse|fn` weights in `addrs.params` into one contiguous HBM slab.
    bool init(::ge::DirectScalCard& dev, RankDriver& driver, const WeightAddrs& addrs, const std::string& elfs_dir,
              uint32_t rank, std::string* err = nullptr) {
        if (ready && epoch == dev.kernel_epoch()) return true;
        clear_weights_and_chains(dev);
        const auto& reg = driver.registry();
        hc_norm         = ::banz::core::card_kernel(reg, kDsv41HcNormKernelName);
        hc_mixes_tpc    = ::banz::core::card_kernel(reg, kDsv41HcMixesTpcKernelName);
        mhc_post        = ::banz::core::card_kernel(reg, kDsv41MhcPostKernelName);
        if (!ensure_kernels(dev, reg, elfs_dir, err)) return false;

        const auto&    spec  = driver.graph().spec();
        const uint32_t hc    = spec.residual.hc_mult > 0u ? spec.residual.hc_mult : 4u;
        const uint32_t width = hc * spec.hidden_size, mixes = (2u + hc) * hc;
        if (width == 0u || (width % 64u) != 0u || mixes == 0u || (mixes % 2u) != 0u) {
            if (err != nullptr) {
                *err = "hc_mixes_mme: unsupported model dims (hc_mult=" + std::to_string(hc) +
                       ", hidden=" + std::to_string(spec.hidden_size) + ")";
            }
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!init_weights(dev, mix_sources(driver, addrs), mixes, width, rank, err)) return false;
        if (rank == 0u && num_weights > 0u) log_init(t0);
        return true;
    }

    static std::vector<::banz::core::residual::MixSource> mix_sources(RankDriver& driver, const WeightAddrs& addrs) {
        std::vector<::banz::core::residual::MixSource> out;
        std::unordered_set<std::string>                seen;
        const auto add = [&](const std::string& key, uint64_t va) {
            if (va != 0ULL && seen.insert(key).second) out.push_back({key, va});
        };
        for (const ::ge::LayerPlan& lp : driver.graph().layers()) {
            for (const char* op : {kHcMixesPreAttnOpName, kHcMixesPreFfnOpName}) {
                const auto it = addrs.params.find(hc_mixes_param_key(int32_t(lp.logical_layer_id), op));
                if (it != addrs.params.end()) add(it->first, it->second);
            }
        }
        // Catch any additional matching param slots not covered by logical_layer_id scan.
        for (const auto& [key, va] : addrs.params) {
            if (key.ends_with(".mhc_pre_attn_collapse|fn") || key.ends_with(".mhc_pre_ffn_collapse|fn")) add(key, va);
        }
        return out;
    }

    void log_init(std::chrono::steady_clock::time_point t0) const {
        const double ms_took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        constexpr double kMiB = double(1ULL << 20u);
        std::fprintf(stderr,
                     "[INFO] dsv41 hc_mixes_mme: converted %zu hc_fn weights [%u, %u] FP32 (%.2f MiB) -> "
                     "BF16 (%.2f MiB HBM, min_rows=%u, inline=%u[>=%u], overlap=%u[sink=%u], "
                     "fuse_sink=%u[norm=%u], fuse_ms_post=%u[post=%u,>=%u], init=%.1f ms)\n",
                     num_weights, model_mixes, model_width, double(src_f32_bytes) / kMiB, double(weight_alloc_bytes) / kMiB,
                     hc_mixes_mme_min_rows(), hc_mixes_inline_on() ? 1u : 0u, hc_mixes_inline_min_rows(),
                     hc_mixes_overlap_on() ? 1u : 0u, sinkhorn.loaded() ? 1u : 0u, hc_mixes_fuse_sinkhorn_on() ? 1u : 0u,
                     hc_norm.loaded() ? 1u : 0u, hc_mixes_fuse_ms_post_on() ? 1u : 0u, mhc_post.loaded() ? 1u : 0u,
                     kMeanSquareInScatterMinRows, ms_took);
    }

    Wants wants(const ::ge::DirectScalCard& dev, uint32_t rows, uint32_t min_rows) const {
        const bool chained = !hc_mixes_step_family_timing_on() && dev.has_qman_chain_sync();
        Wants      w;
        w.fuse_sinkhorn = hc_mixes_fuse_sinkhorn_on() && chained && hc_norm.loaded();
        w.fuse_ms_post  = hc_mixes_fuse_ms_post_on() && !hc_mixes_step_family_timing_on() && mhc_post.loaded() &&
                         rows >= kMeanSquareInScatterMinRows;
        w.in_chain        = hc_mixes_inline_on();
        w.overlap         = hc_mixes_overlap_on() && chained && (sinkhorn.loaded() || w.fuse_sinkhorn);
        w.late            = ::banz::core::chain::late_mix_on() && w.fuse_sinkhorn && w.fuse_ms_post && sinkhorn.loaded();
        w.min_rows        = min_rows;
        w.inline_min_rows = hc_mixes_inline_min_rows();
        return w;
    }

    // Before a step's launches: the backbone's stages only, a drafter's graph keeps its ops.
    void install_hooks(::ge::DirectScalCard& dev, const RankDriver& d, uint64_t arena, LiveStepBuffers& bufs,
                       StepOpHooks& saved_hooks, bool& wrapped_hooks, uint32_t min_rows = hc_mixes_mme_min_rows()) {
        const bool backbone = d.graph().options().dspark_graph == ::ge::DsparkGraph::Backbone;
        hang_stages(dev, d, arena, bufs, saved_hooks, wrapped_hooks,
                    [&] { return backbone ? std::optional<Wants>(wants(dev, d.rows(), min_rows)) : std::nullopt; });
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::HcMixesMmeCache;
using ::banz::dsv41::hc_mixes_mme_min_rows;
using ::banz::dsv41::hc_mixes_mme_on;
using ::banz::dsv41::kHcMixesPreAttnOpName;
using ::banz::dsv41::kHcMixesPreFfnOpName;
} // namespace banz::dsv41_weights
