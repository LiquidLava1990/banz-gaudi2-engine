// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1's sizes, switches and kernel names for the core's expert ping pong chain
// (banz/core/direct/pingpong_rows.hpp): EP4 packs (whole experts, 96 a rank, I = 2304, H = 5120) at up to 6 rows with
// BANZ_DSV41_DD_EP4_PINGPONG=1. Two banks of 22.50 MiB in SRAM behind the attention's rows: up stages take 1 expert a bank
// (5120 x 4608), down stages 2 (2 x 2304 x 5120).

#include "banz/core/switch_text.hpp"
#include "banz/core/ab_switch.hpp"
#include "banz/core/direct/pingpong_counts.hpp"
#include "banz/core/direct/pingpong_rows.hpp"
#include "banz/core/experts/ep_pingpong_runner.hpp"

#include <cstdint>
#include <cstdlib>

namespace banz::dsv41 {

// The stage counts of the chain (banz/core/direct/pingpong_counts.hpp). BANZ_DSV41_STAGE_COUNTS=1: the pack launch loads
// the second build of its kernel. BANZ_DSV41_STAGE_COUNTS_CHECK=1 also reads the rows back after every primary tier step
// and checks them ([COUNTS] lines). Off: the same launches as without.
inline constexpr const char* kPackQmanCounts = "banz_dsv4_ep4_sram_pack_qman_counts";

inline bool ep4_stage_counts_wanted() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_STAGE_COUNTS"); }
inline bool ep4_stage_counts_check_wanted() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_STAGE_COUNTS_CHECK"); }

// EP4 DSv4.1: H=5120, I=2304, E_local=96, E=384, R<=6.
struct Ep4PingPongSizes {
    static constexpr uint32_t kHidden = 5120u, kInter = 2304u, kLocalExperts = 96u, kWorld = 4u, kTopk = 6u, kMaxRows = 6u;
};

// The sizes of this chain for the core's bank pair and workspace (banz/core/experts/ep_pingpong_runner.hpp).
struct Ep4PingPongShape : ::banz::core::experts::EpPingPongShape<Ep4PingPongSizes> {
    static constexpr const char* name   = "ep4_pingpong";
    static constexpr const char* kNeeds = "requires EP4 I=2304, E_local=96, H=5120, R<=6";
    static uint32_t              configured_ksram() noexcept;
    static bool                  slim_on() noexcept;
};

inline constexpr uint32_t kEp4PingPongMaxRows        = Ep4PingPongShape::kMaxRows;
inline constexpr uint32_t kEp4PingPongHidden         = Ep4PingPongShape::kHidden;
inline constexpr uint32_t kEp4PingPongInter          = Ep4PingPongShape::kInter;
inline constexpr uint32_t kEp4PingPongLocalExperts   = Ep4PingPongShape::kLocalExperts;
inline constexpr uint32_t kEp4PingPongWorldSize      = Ep4PingPongShape::kWorld;
inline constexpr uint32_t kEp4PingPongTopk           = Ep4PingPongShape::kTopk;
inline constexpr uint32_t kEp4PingPongMinKSram       = Ep4PingPongShape::kMinKSram;
inline constexpr uint32_t kEp4PingPongDefaultKSram   = Ep4PingPongShape::kDefaultKSram;
inline constexpr uint32_t kEp4PingPongMaxKSram       = Ep4PingPongShape::kKSram;
inline constexpr uint32_t kEp4PingPongMCap           = Ep4PingPongShape::kMCap;
inline constexpr uint32_t kEp4PingPongW13Batch       = Ep4PingPongShape::kW13Batch;      // 1 expert/bank = 22.50 MiB
inline constexpr uint32_t kEp4PingPongMaxW13Stages   = Ep4PingPongShape::kMaxW13Stages;
inline constexpr uint32_t kEp4PingPongW2Batch        = Ep4PingPongShape::kW2Batch;       // 2 experts/bank = 22.50 MiB
inline constexpr uint32_t kEp4PingPongMaxW2Stages    = Ep4PingPongShape::kMaxW2Stages;
inline constexpr uint32_t kEp4PingPongQmanSlotsPerSt = Ep4PingPongShape::kQmanSlots;
inline constexpr uint32_t kEp4PingPongSwigluWaveA    = Ep4PingPongShape::kSwigluWaveA;
inline constexpr uint32_t kEp4PingPongSwigluWaveB    = Ep4PingPongShape::kSwigluWaveB;
inline constexpr uint32_t kEp4PingPongCfgU32Count    = Ep4PingPongShape::kCfgWords;
inline constexpr uint64_t kEp4PingPongW13ExpBytes    = Ep4PingPongShape::kW13ExpBytes;   // 23,592,960 B (22.50 MiB)
inline constexpr uint64_t kEp4PingPongW2ExpBytes     = Ep4PingPongShape::kW2ExpBytes;    // 11,796,480 B (11.25 MiB)
inline constexpr uint64_t kEp4PingPongBankBytes      = Ep4PingPongShape::kBankBytes;
inline constexpr uint64_t kEp4PingPongQmanCapBytes   = Ep4PingPongShape::kQmanBytes;

using Ep4PingPongSramLayout      = ::banz::core::chain::PingPongSram<Ep4PingPongShape>;
using Ep4PingPongWorkspaceVas    = ::banz::core::chain::PingPongWorkspace<Ep4PingPongShape>;
using Ep4PingPongWorkspaceLayout = ::banz::core::chain::PingPongWorkspaceLayout<Ep4PingPongShape>;

// `BANZ_DSV41_DD_EP4_PP_KSRAM` (even integer in [8..36]); defaults to 18, or 36 (overflow-free for R<=6, topk=6) when
// `BANZ_DSV41_A2_SRAM_UNPACK=1` keeps weights linear.
inline banz::core::ab::Fixed g_ksram_turns{
    "BANZ_DSV41_DD_EP4_PP_KSRAM", "the expert program and the whole step chain are built for one size at the start, and "
                                  "the second size kept for overflows runs outside that chain"};
inline uint32_t ep4_pingpong_configured_ksram() noexcept {
    return ::banz::core::experts::pingpong_slots<Ep4PingPongShape>(std::getenv("BANZ_DSV41_DD_EP4_PP_KSRAM"),
                                                                   ::banz::core::sw::is_one("BANZ_DSV41_A2_SRAM_UNPACK"));
}

// `BANZ_DSV41_DD_EP4_PP_FALLBACK_KSRAM` (0 = disabled; even integer in [primary+2..36]): the wider tier of a rare routing
// spike, before StepExecutor.
inline uint32_t ep4_pingpong_fallback_ksram(uint32_t primary_ksram) noexcept {
    return ::banz::core::experts::pingpong_fallback_slots<Ep4PingPongShape>(
        std::getenv("BANZ_DSV41_DD_EP4_PP_FALLBACK_KSRAM"), primary_ksram,
        ::banz::core::sw::is_one("BANZ_DSV41_A2_SRAM_UNPACK"));
}

// Opt-in slim QMAN stages (`BANZ_DSV41_DD_EP4_PP_SLIM_QMAN=1`, default OFF):
// stage 0 of W13 and stage 0 of W2 emit the full 736B static MME descriptor WREG_BULK;
// follow-on stages omit the redundant 736B register reload (2.4x smaller QMAN stages).
inline bool ep4_pingpong_slim_qman_on() noexcept { return ::banz::core::sw::is_one("BANZ_DSV41_DD_EP4_PP_SLIM_QMAN"); }

inline uint32_t Ep4PingPongShape::configured_ksram() noexcept { return ep4_pingpong_configured_ksram(); }
inline bool     Ep4PingPongShape::slim_on() noexcept { return ep4_pingpong_slim_qman_on(); }

// ============================================================================
// EP4 Ping-Pong Kernel Names, Compiled Entries & 4D Weight Windows
// ============================================================================

struct Ep4PingPongKernelNames {
    static constexpr const char* kPackQman        = "banz_dsv4_ep4_sram_pack_qman";
    static constexpr const char* kDeqBatchedF8    = "banz_dsv4_mxfp4_deq_ep4_batched_f8";
    static constexpr const char* kDeqFastF8       = "banz_dsv4_mxfp4_deq_ep4_fast_f8";
    static constexpr const char* kDeqFastSwzF8    = "banz_dsv4_mxfp4_deq_ep4_fast_swz_f8";
    static constexpr const char* kDeqSlutF8       = "banz_dsv4_mxfp4_deq_ep4_slut_f8";
    static constexpr const char* kDeqSlutHalfF8   = "banz_dsv4_mxfp4_deq_ep4_slut_half_f8";
    static constexpr const char* kSramSwigluF8    = "banz_dsv4_ep4_sram_swiglu_f8";
    static constexpr const char* kMmeReduceF8     = "banz_dsv4_ep4_mxfp4_mme_reduce_f8";
    static constexpr const char* kReduceSinkhorn  = "banz_dsv4_ep4_reduce_sinkhorn_f8";
};

// SWZ-0x100 EP4 unpack kernel for a `BANZ_DSV41_DEQ_SLUT` mode (deq_slut_mode()): 1 and 2 pick the
// scaled-LUT kernels, anything else the live fast_swz kernel.
inline const char* ep4_swz_deq_kernel(const int slut_mode) noexcept {
    if (slut_mode == 1) return Ep4PingPongKernelNames::kDeqSlutF8;
    if (slut_mode == 2) return Ep4PingPongKernelNames::kDeqSlutHalfF8;
    return Ep4PingPongKernelNames::kDeqFastSwzF8;
}

using Ep4PingPongKernels             = ::banz::core::direct::PingPongKernels;
using Ep4PingPongQmanPlan            = ::banz::core::direct::PingPongStagePlan<Ep4PingPongShape>;
using DirectDecodeEp4PingPongBinding = ::banz::core::direct::PingPongBinding<Ep4PingPongShape>;

} // namespace banz::dsv41
