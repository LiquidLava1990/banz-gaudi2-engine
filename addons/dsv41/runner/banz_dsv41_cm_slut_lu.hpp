// CompactMoE unpack with the nibble split in the load unit (`BANZ_DSV41_CM_SLUT_LU`, default off). Not bit-exact
// with live: the MME sums each 256 tile in another order (FP32 differs, BF16 output flips about 0.07 per million
// values, 1 ulp; speed4 engine lane RESULT section 20), so the long quality gate decides.
//
// The SLUT_LU unpack (banz_dsv4_mxfp4_unpack_sram_f8_slut_lu.o) writes every expert matrix K PERMUTED inside each
// 256 tile: lane 2j holds k = j, lane 2j + 1 holds k = j + 128 (cm_slut_lu_lane_of). The MME sums over K, so the
// activation it pairs with must sit in the same order. Every CompactMoE FP8 activation writer has a K-permuted build
// that does it with one convert without SW_LINEAR (same order, fewer instructions):
//   writer                                   live ELF                         K-permuted ELF
//   gather + row quant (mode 7, mode 0|2)    banz_moe_mme_ops_bf16            banz_moe_mme_ops_kperm_bf16
//   fused mid (mode 6), clamped SwiGLU (3)   banz_moe_mme_ops_bf16            banz_moe_mme_ops_kperm_bf16
//   fused mid bodies (CM_MID_AHEAD 1, 2)     banz_dsv41_cm_mid_{ahead,inline}_bf16  ..._{ahead,inline}_kperm_bf16
//   row quant (unfused gather and mid)       banz_dsv4_bf16_to_f8_row         banz_dsv4_bf16_to_f8_row_kperm
// Readers of the permuted buffers: the CompactMoE up MME (x_f8 against W1 and W3) and down MME (act_f8 against W2),
// cold from SRAM banks, hot from the HBM FP8 slots (HotExpertFp8Cache fills them with the same unpack launches,
// push_unpack_to_hbm), for every row bucket, Tight-M plan, pair unpack and overflow chunk, in both the backbone
// CompactMoE and the drafter's (mtp_compact_moe). Nothing else reads them: the shared expert, VMoE (1 to 8 rows),
// the EP4 ping-pong and the dense prefill paths have their own kernels and buffers and stay in natural order. Direct
// Decode and the drafter's direct path take only channel scales from their own tables (ChanScaleReader::kScalesOnly)
// and keep today's kernels; a Direct Decode decline under the switch refuses the start (dd_decline_refusal below).
// Paths that would mix orders are refused while the switch is on (cm_slut_lu_conflict): an external hot bank
// (VMoE's natural-order slots), EPLB replicas, RMW3OP, linear nibbles (mode 2),
// the A2 unpackers. A geometry the unpack has no hot path for (K not 20 or 9 whole tiles, the 576 TP4 tail) and any
// weight launch that is not hot (partial K box, mode 2) refuse the plan as CompactMoE builds it (slut_lu_admit, once
// per plan): its rows run without SLUT_LU, counted, the first refusal logged. The ELF itself writes FP8 NaN for such
// a launch, never natural-order bytes.
#pragma once
// The rules of the two K orders, for any model: banz/core/experts/k_order.hpp. The switch texts: banz/core/switch_needs.hpp.

#include "banz/core/experts/k_order.hpp"
#include "banz/core/experts/mid_body.hpp"
#include "banz/core/switch_needs.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>

namespace banz::dsv41 {

using ::banz::core::experts::CmMidBody;  // the fused mid body pick lives in the core expert loop
using ::banz::core::experts::CmSlutLuLoaded;
using ::banz::core::experts::cm_slut_lu_geometry_ok;
using ::banz::core::experts::cm_slut_lu_launch_ok;

inline constexpr const char* kCmSlutLuEnv        = "BANZ_DSV41_CM_SLUT_LU";
inline constexpr const char* kCmSlutLuUnpackFile = "banz_dsv4_mxfp4_unpack_sram_f8_slut_lu.o";
inline constexpr const char* kCmSlutLuUnpackName = "banz_dsv4_mxfp4_unpack_sram_f8_slut_lu";
inline constexpr const char* kCmSlutLuGatherFile = "banz_moe_mme_ops_kperm_bf16.o";
inline constexpr const char* kCmSlutLuRowFile    = "banz_dsv4_bf16_to_f8_row_kperm.o";
inline constexpr const char* kCmSlutLuRowName    = "banz_dsv4_bf16_to_f8_row_kperm";

inline bool parse_cm_slut_lu(const char* v, bool& on, std::string& err) {
    return ::banz::core::sw::parse_zero_one(kCmSlutLuEnv, v, on, err);
}

inline bool cm_slut_lu_on() noexcept {
    static const bool on = [] {
        bool        v = false;
        std::string ign;
        return parse_cm_slut_lu(std::getenv(kCmSlutLuEnv), v, ign) && v;
    }();
    return on;
}

inline bool cm_elf_kperm(const std::string& elf) { return ::banz::core::experts::elf_is_k_permuted(elf); }

inline std::string cm_k_order_mismatch(const std::string& who, bool weights_kperm, bool rows_kperm) {
    return ::banz::core::experts::k_order_mismatch(kCmSlutLuEnv, who, weights_kperm, rows_kperm);
}

inline constexpr uint32_t cm_slut_lu_lane_of(uint32_t k) noexcept { return ::banz::core::experts::k_permuted_lane_of(k); }

// K-permuted twin of a fused mid body ELF; nullptr for the live body (it runs on the gather ELF, already K-permuted).
inline constexpr const char* cm_slut_lu_mid_file(CmMidBody body) noexcept {
    switch (body) {
        case CmMidBody::kAhead: return "banz_dsv41_cm_mid_ahead_kperm_bf16.o";
        case CmMidBody::kInline: return "banz_dsv41_cm_mid_inline_kperm_bf16.o";
        case CmMidBody::kLive: break;
    }
    return nullptr;
}

// The first setting that would put a natural-order reader or writer beside the permuted buffers, as a refusal
// message; empty when the switch is off or nothing conflicts.
inline std::string cm_slut_lu_conflict(::banz::core::sw::EnvGet get) {
    using ::banz::core::sw::SwitchNote;
    static constexpr SwitchNote kNeeds[] = {
        {"BANZ_DSV41_FAST5_SWZ", "its unpack slot"},
        {"BANZ_DSV41_SWZ_WEIGHTS", "linear nibbles unpack in mode 2, natural order"},
    };
    static constexpr SwitchNote kRefused[] = {
        {"BANZ_DSV41_FAST5_SWZ_EP4_ONLY", "keeps CompactMoE on the natural-order unpack_sram_f8_pc"},
        {"BANZ_DSV41_A2_SRAM_UNPACK", "swaps in the A2 unpackers (natural order)"},
        {"BANZ_DSV41_COMPACT_MOE_RMW3OP", "is not checked for the K order"},
        {"BANZ_DSV41_VMOE_HOT_FP8_MIB", "lets CompactMoE read VMoE's natural-order hot slots"},
    };
    return ::banz::core::sw::switch_conflict(get, kCmSlutLuEnv, kNeeds, kRefused);
}

inline std::string cm_slut_lu_conflict_from_env() { return cm_slut_lu_conflict(&::banz::core::sw::from_getenv); }

inline std::string cm_slut_lu_mixed(const CmSlutLuLoaded& s, const std::string& who) {
    return ::banz::core::experts::permuted_set_mixed(
        {kCmSlutLuEnv, kCmSlutLuUnpackFile, kCmSlutLuRowFile, kCmSlutLuGatherFile}, s, who);
}

// Switches that must keep Direct Decode on (`dd_decline_refusal`). Direct Decode runs 1 chat at about twice the speed
// of its StepExecutor fallback: 6 rows took 23.7 ms a step on ds3e and 47.8 on ds3e_lu on the cards (12-23), where
// BANZ_DSV41_CM_SLUT_LU=1 made Direct Decode decline with only a warning. With one of these switches set, a decline
// after Direct Decode's layout gate (4 ranks, device open, rank set up) refuses the start, naming the switch and the
// reason, instead of the silent fallback.
inline constexpr const char* kDdKeepSwitches[] = {kCmSlutLuEnv};

// The start refusal for a Direct Decode decline (`why`) while a switch of kDdKeepSwitches is set (not unset, empty or
// "0"); empty when none is.
inline std::string dd_decline_refusal(::banz::core::sw::EnvGet get, const std::string& why) {
    return ::banz::core::sw::decline_refusal(get, kDdKeepSwitches, "direct decode", why);
}

inline std::string dd_decline_refusal_from_env(const std::string& why) {
    return dd_decline_refusal(&::banz::core::sw::from_getenv, why);
}

}  // namespace banz::dsv41
