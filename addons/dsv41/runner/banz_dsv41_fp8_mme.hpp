// SPDX-License-Identifier: Apache-2.0
#pragma once
// Native Per-Channel Power-of-Two FP8_143 CompactMoE MME + Dual-MME helper for DeepSeek V4.1 1214.
//
// Controls (both default OFF so the BF16 baseline stays 100% bit-exact when unset):
//   - BANZ_DSV41_FP8_MME=1  : Enables native 865-TFLOPS FP8_143 MME GEMMs for routed MoE experts
//                             using boot-time PoT per-channel scales (`c_code` u8 + `c_scale` FP32)
//                             from `banz_dsv4_mxfp4_unpack_sram_f8_pc.o` and dynamic per-row
//                             BF16 <-> FP8_143 quant/rescale from `banz_dsv4_bf16_to_f8_row.o`.
//   - BANZ_DSV41_DUAL_MME=1 : Enables `NativeMmeOptions::single_engine_independent` Dual-MME
//                             dispatch (MME Pair 0 || MME Pair 1 on independent even/odd tiles)
//                             when `batch == 1` and `N >= 64 && N % 64 == 0` (0 B extra HBM; works
//                             for both BF16 and FP8 MME, including TP4-sharded `inter = 576`).

#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/chain/row_quant_params.hpp"
#include "banz/core/ffn/fp8_mme_plan.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/core/exchange_fp32_sum.hpp"
#include "banz_dsv41_cm_slut_lu.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/core/experts/unpack_params.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kDsv41Fp8UnpackKernelFile        = "banz_dsv4_mxfp4_unpack_sram_f8_pc.o";
inline constexpr const char* kDsv41Fp8UnpackKernelName        = "banz_dsv4_mxfp4_unpack_sram_f8_pc";
inline constexpr const char* kDsv41Fp8UnpackFastKernelFile    = "banz_dsv4_mxfp4_unpack_sram_f8_fast.o";
inline constexpr const char* kDsv41Fp8UnpackFastKernelName    = "banz_dsv4_mxfp4_unpack_sram_f8_fast";
inline constexpr const char* kDsv41Fp8UnpackFastSwzKernelFile = "banz_dsv4_mxfp4_unpack_sram_f8_fast_swz.o";
inline constexpr const char* kDsv41Fp8UnpackFastSwzKernelName = "banz_dsv4_mxfp4_unpack_sram_f8_fast_swz";
inline constexpr const char* kDsv41Bf16ToF8KernelFile         = "banz_dsv4_bf16_to_f8_row.o";
inline constexpr const char* kDsv41Bf16ToF8KernelName         = "banz_dsv4_bf16_to_f8_row";

// Whether the RoCE sum of a 4 card step may receive straight into the op behind it (Direct-RX), so that no other part
// may take that op: the switches ask for it, and the prompt sized sum (its own path, no Direct-RX) does not cover `rows`.
inline bool roce_direct_rx_may_own(uint32_t rows) noexcept {
    using namespace ::banz::core;
    if (!sw::is_one("BANZ_DSV41_ROCE_FP32") || !sw::is_one("BANZ_DSV41_ROCE_KSOB") ||
        !sw::not_zero("BANZ_DSV41_ROCE_FUSED_REDUCE")) {
        return false;
    }
    return !sw::not_zero("BANZ_DSV41_PREFILL_AR_BF16") ||
           rows < sw::in_range("BANZ_DSV41_PREFILL_AR_BF16_MIN_ROWS", 1ul, ~0ul, 128u);
}

// Opt-in 5-VPU-op linear MXFP4 -> FP8_143 SRAM unpack (`BANZ_DSV41_A2_SRAM_UNPACK=1`, default OFF).
// Keeps backbone routed weights in native linear `.bnzw` nibble layout (0 extra HBM, skips backbone
// boot SWZ-0x100 swizzle) and routes ep4_pingpong, CompactMoE and EPLB through
// the 5-op hardware `SW_UNPCK_4_TO_8` + `mul.f8_143` + `convert.f32->f8_143` unpackers.
inline bool a2_sram_unpack_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_A2_SRAM_UNPACK"); }

// Opt-in 6.5-VPU-op SWZ-0x100 256B `SW_L0CS` streaming unpack (`BANZ_DSV41_FAST5_SWZ=1`, default OFF).
// Keeps standard SWZ-0x100 weights across backbone + MTP (100% compatible with vmoe_f8, RMW, HotFp8,
// EPLB) while replacing 8.5-9.5-op shift/clamp math with hardware FP8 mul+convert.
inline bool fast5_swz_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_FAST5_SWZ"); }

inline constexpr const char* kDsv41Fp8UnpackSlutKernelFile = "banz_dsv4_mxfp4_unpack_sram_f8_slut.o";
inline constexpr const char* kDsv41Fp8UnpackSlutKernelName = "banz_dsv4_mxfp4_unpack_sram_f8_slut";

// Opt-in scaled-LUT CompactMoE unpack (`BANZ_DSV41_CM_UNPACK_SLUT=1`, default OFF; acts only where the fast
// SWZ unpack is chosen). Same ABI, modes and output bytes as `..._fast_swz` (TPC simulator: 12 cases in exact
// and both hash numerics modes); 26% fewer bundles on a W13 expert and 34% on a W2 pair. If its .o does not
// load, the fast SWZ kernel loads instead.
inline bool parse_cm_unpack_slut(const char* v) noexcept { return ::banz::core::sw::text_is_one(v); }

inline bool cm_unpack_slut_on() noexcept {
    static const bool on = parse_cm_unpack_slut(std::getenv("BANZ_DSV41_CM_UNPACK_SLUT"));
    return on;
}

// Opt-in vector read of the column scale code in the scaled-LUT unpack (`BANZ_DSV41_CM_UNPACK_CCV=1`, default OFF;
// acts only where BANZ_DSV41_CM_UNPACK_SLUT picks the slut kernel, never under BANZ_DSV41_CM_SLUT_LU). Its ELF is
// the slut source with the live flags plus SLUT_CC_VEC=1 (banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv.c, .text 609d01e1,
// the unpack of ds3e's kernel folder): same ABI, same output bytes. Only "1" turns it on, as for the slut switch.
// If its ELF does not load, the slut ELF loads instead, then the fast SWZ one.
inline constexpr const char* kDsv41Fp8UnpackCcvKernelFile = "banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv.o";
inline constexpr const char* kDsv41Fp8UnpackCcvKernelName = "banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv";
inline constexpr const char* kCmUnpackCcvEnv              = "BANZ_DSV41_CM_UNPACK_CCV";

inline bool cm_unpack_ccv_on() noexcept {
    static const bool on = parse_cm_unpack_slut(std::getenv(kCmUnpackCcvEnv));
    return on;
}

// The choice itself, for any model: banz/core/ffn/fp8_mme_plan.hpp.
using Fp8UnpackKernelChoice = ::banz::core::ffn::UnpackKernelChoice;
using ::banz::core::ffn::same_unpack_file;

inline constexpr ::banz::core::ffn::UnpackBuilds kFp8UnpackBuilds{
    {kDsv41Fp8UnpackKernelName, kDsv41Fp8UnpackKernelFile},
    {kDsv41Fp8UnpackFastKernelName, kDsv41Fp8UnpackFastKernelFile},
    {kDsv41Fp8UnpackFastSwzKernelName, kDsv41Fp8UnpackFastSwzKernelFile},
    {kDsv41Fp8UnpackSlutKernelName, kDsv41Fp8UnpackSlutKernelFile},
    {kDsv41Fp8UnpackCcvKernelName, kDsv41Fp8UnpackCcvKernelFile},
    {kCmSlutLuUnpackName, kCmSlutLuUnpackFile}};

inline constexpr Fp8UnpackKernelChoice with_unpack_ccv(Fp8UnpackKernelChoice choice, bool ccv) noexcept {
    return ::banz::core::ffn::with_code_vector(kFp8UnpackBuilds, choice, ccv);
}

// One start line once an unpack table runs the vector code read ELF (card logs show the switch took effect).
inline void note_unpack_ccv_once() noexcept {
    static std::atomic<bool> said{false};
    if (said.exchange(true)) return;
    std::fprintf(stderr, "[INFO] dsv41 %s: CompactMoE unpack runs %s\n", kCmUnpackCcvEnv, kDsv41Fp8UnpackCcvKernelFile);
}

// `slut` is `cm_unpack_slut_on()` (false gives today's kernel in every case).
inline constexpr Fp8UnpackKernelChoice choose_fp8_unpack_kernel(bool fast_linear, bool fast_swz, bool slut) noexcept {
    return ::banz::core::ffn::choose_unpack(kFp8UnpackBuilds, fast_linear, fast_swz, slut);
}

// Optional split toggle (`BANZ_DSV41_FAST5_SWZ_EP4_ONLY=1`, default OFF): when paired with
// `BANZ_DSV41_FAST5_SWZ=1`, routes `ep4_pingpong` through `deq_ep4_fast_swz_f8.o` while keeping
// `CompactMoE` / `mtp_compact_moe` on stock `unpack_sram_f8_pc.o` for clean per-subsystem A/B.
inline bool fast5_swz_ep4_only_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_FAST5_SWZ_EP4_ONLY"); }

// Opt-in scaled-LUT SWZ-0x100 EP4 ping-pong unpack (`BANZ_DSV41_DEQ_SLUT`, default 0 = OFF; acts only under
// `BANZ_DSV41_FAST5_SWZ=1`). "1" = deq_ep4_slut_f8 (full 256 B stores), "2" = deq_ep4_slut_half_f8 (128 B
// half stores). Both write the same SRAM bytes as deq_ep4_fast_swz_f8 (TPC simulator proof, speed4 kernels
// lane); any other value keeps fast_swz.
inline int deq_slut_mode() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DEQ_SLUT");
    if (v == nullptr) return 0;
    if (std::strcmp(v, "1") == 0) return 1;
    if (std::strcmp(v, "2") == 0) return 2;
    return 0;
}

inline bool fp8_moe_mme_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_DSV41_FP8_MME");
    return on;
}

inline bool dual_mme_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_DSV41_DUAL_MME");
    return on;
}

using ::banz::core::ffn::choose_tpc_2d_box;
using ::banz::core::ffn::compile_fp8_mme_template;
using ::banz::core::ffn::dual_mme_shape_eligible;
using ::banz::core::ffn::make_f8_post_mme_rescale_batched_params;
using ::banz::core::ffn::make_f8_post_mme_rescale_params;
using ::banz::core::ffn::split_dual_mme_template;

using ::banz::core::chain::tpc_tensor_va;
// Compile either a BF16 or FP8_143 CompactMoE MME template (optionally `single_engine_independent`).
inline std::optional<::ge::MmeDescriptorTemplate> compile_compact_mme_template(const ::ge::MmeShapeKey& key, bool fp8_mode,
                                                                               bool single_engine_independent = false,
                                                                               std::string* err = nullptr) {
    return ::banz::core::ffn::compile_sram_expert_template(key, fp8_mode, single_engine_independent, err);
}

using ::banz::core::experts::fp8_chan_k_ok;
using ::banz::core::experts::fp8_chan_scan_tiles_k;
using ::banz::core::experts::make_fp8_chan_scale_params;
using ::banz::core::experts::make_fp8_unpack_sram_params;
using ::banz::core::experts::make_fp8_unpack_sram_dual_w13_params;

// Mode 0 (`banz_dsv4_bf16_to_f8_row.o`): dynamic per-row BF16 `[K, T]` -> `FP8_143` `[K, T]` + `row_scale[T]`.
using ::banz::core::chain::make_bf16_to_f8_quant_params;
// Who reads a MoeChanScaleTable's kernels: BANZ_DSV41_CM_SLUT_LU leaves the tables that read only scales as they are (it
// turned Direct Decode off on the cards, 12-23).
using ::banz::core::ffn::ChanScaleReader;

// The routed experts' column scales with DeepSeek's two kernels: the FP4 unpack and the row quant, as the switches pick them.
struct MoeChanScaleModel {
    using Driver = RankDriver;
    static constexpr auto&                 kUnpack = kFp8UnpackBuilds;
    static constexpr Fp8UnpackKernelChoice kRow{kDsv41Bf16ToF8KernelName, kDsv41Bf16ToF8KernelFile};
    static constexpr Fp8UnpackKernelChoice kPermutedRow{kCmSlutLuRowName, kCmSlutLuRowFile};
    static constexpr const char*           kWho      = "fp8_moe_mme";
    static constexpr const char*           kLogName  = "dsv41 fp8_moe_mme";
    static constexpr const char*           kTag      = "dsv41";
    static constexpr const char*           kWarnPart = "cm_unpack_slut";
    static inline const std::string        kPermutedNeeds = std::string(kCmSlutLuEnv) + "=1 needs the SWZ unpack slot (BANZ_DSV41_FAST5_SWZ=1)";

    static bool lut_on() noexcept { return cm_unpack_slut_on(); }
    static bool code_vector_on() noexcept { return cm_unpack_ccv_on(); }
    static bool permuted_on() noexcept { return cm_slut_lu_on(); }
    static void note_code_vector() noexcept { note_unpack_ccv_once(); }
};
using MoeChanScaleTable = ::banz::core::ffn::ChanScaleTableOf<MoeChanScaleModel>;

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::MoeChanScaleTable;
using ::banz::dsv41::a2_sram_unpack_on;
using ::banz::dsv41::choose_tpc_2d_box;
using ::banz::dsv41::compile_compact_mme_template;
using ::banz::dsv41::compile_fp8_mme_template;
using ::banz::dsv41::dual_mme_on;
using ::banz::dsv41::dual_mme_shape_eligible;
using ::banz::dsv41::fast5_swz_on;
using ::banz::dsv41::fp8_moe_mme_on;
using ::banz::dsv41::kDsv41Bf16ToF8KernelFile;
using ::banz::dsv41::kDsv41Bf16ToF8KernelName;
using ::banz::dsv41::kDsv41Fp8UnpackFastKernelFile;
using ::banz::dsv41::kDsv41Fp8UnpackFastKernelName;
using ::banz::dsv41::kDsv41Fp8UnpackFastSwzKernelFile;
using ::banz::dsv41::kDsv41Fp8UnpackFastSwzKernelName;
using ::banz::dsv41::kDsv41Fp8UnpackKernelFile;
using ::banz::dsv41::kDsv41Fp8UnpackKernelName;
using ::banz::dsv41::make_bf16_to_f8_quant_params;
using ::banz::dsv41::make_f8_post_mme_rescale_params;
using ::banz::dsv41::make_fp8_chan_scale_params;
using ::banz::dsv41::make_fp8_unpack_sram_params;
using ::banz::dsv41::split_dual_mme_template;
using ::banz::dsv41::tpc_tensor_va;
} // namespace banz::dsv41_weights
