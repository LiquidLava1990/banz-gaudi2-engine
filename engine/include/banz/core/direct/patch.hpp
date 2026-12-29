// SPDX-License-Identifier: Apache-2.0
#pragma once
// The values of a direct decode chain that change by step or layer, and the marks its compiled image is searched for.

#include "banz/core/chain/ecb_scan.hpp"
#include "banz/core/chain/patch_apply.hpp"
#include "banz/core/chain/patch_tags.hpp"
#include "banz/core/chain/patched_chain.hpp"
#include "banz/core/chain/synthetic_ecb.hpp"
#include "banz/core/direct/dims.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::direct {

enum class EcbPatchTag : uint16_t {
    kNone                = 0u,
    // Attention dynamic per-step tags
    kWinKvAddr           = 1u,
    kCompKvAddr          = 2u,
    kCompKvStateAddr     = 3u,
    kKvPosSrf            = 5u,
    kSeqLenSrf           = 6u,
    // RMW-MoE per-layer dynamic tags
    kFp4Pk13Addr         = 8u,
    kFp4St13Addr         = 9u,
    kFp4Cc13Addr         = 10u,
    kFp4Cs13Addr         = 11u,
    kFp4Pk2Addr          = 12u,
    kFp4St2Addr          = 13u,
    kFp4Cc2Addr          = 14u,
    kFp4Cs2Addr          = 15u,
    kSharedDownScaleAddr = 16u,
    kRmwMetaAddr         = 17u,
    kRmwWeightAddr       = 18u,
    kFinDstAddr          = 19u,
    kFinRowsSrf          = 20u,
    // Batched MME paged attention per-step key-list & mask bases (group offsets kept in addend)
    kDdAttnGatherPbAddr  = 21u,
    kDdAttnGatherSlAddr  = 22u,
    kDdAttnMaskAddr      = 23u,
    kPerExpertFp4        = 24u, // Per-slot non-contiguous .bnzw FP4 VA (exp_slot + exp_kind)
    kCount               = 25u,
};

using PerExpertFp4Kind = ::banz::core::ExpertWeightKind;

// Addresses: 256 MiB apart, found within 64 MiB (the MME delta of an engine); expert weights: 16 MiB, within 4 MiB.
inline constexpr ::banz::core::PatchMarks kEcbMarks{{0x0000D57400000000ULL, 0x10000000ULL, 0x4000000ULL},
                                                    0x5E710000u,
                                                    {0x0000D57800000000ULL, 0x1000000ULL, 0x400000ULL},
                                                    kDirectDecodeMaxExactKSmall};

inline constexpr uint64_t make_ecb_sentinel_va(EcbPatchTag tag) noexcept { return kEcbMarks.va(tag); }
inline constexpr uint32_t make_ecb_sentinel_srf(EcbPatchTag tag) noexcept { return kEcbMarks.srf(tag); }
inline constexpr uint64_t make_per_expert_sentinel_va(uint32_t slot, PerExpertFp4Kind kind) noexcept {
    return kEcbMarks.weight_va(slot, kind);
}

using EcbPatchSite   = ::banz::core::SlotPatchSite<EcbPatchTag>;
using EcbPatchValues = ::banz::core::SlotPatchValues<EcbPatchTag, EcbPatchTag::kPerExpertFp4, kDirectDecodeMaxExactKSmall>;

// This chain's value of a patch site: the tag table, or an expert slot's weight address.
using EcbPatchPick = ::banz::core::TagSlotPick<EcbPatchValues, EcbPatchTag::kPerExpertFp4>;

using EcbPatchTable = ::banz::core::PatchTable<EcbPatchSite, EcbPatchValues, EcbPatchPick>;

namespace image_marks {

using ::banz::core::chain_scan::is_mme_base_lo_reg;
using ::banz::core::chain_scan::is_tpc_srf_reg;
using ::banz::core::chain_scan::is_tpc_tensor_lo_reg;
using ::banz::core::chain_scan::kRegTpcSrf0;
using ::banz::core::chain_scan::kRegTpcSrfEnd;

// The patch codec of this chain for the core image scanner (banz/core/chain/ecb_scan.hpp).
using EcbSentinelCodec = ::banz::core::MarkCodec<EcbPatchSite, EcbPatchTag, EcbPatchTag::kPerExpertFp4, kEcbMarks>;

inline bool scan_qman_payload_block(const uint8_t* img, size_t img_size, uint32_t base_off, uint32_t payload_bytes,
                                    bool is_mme, std::vector<EcbPatchSite>& out_sites, std::string* err = nullptr) {
    return ::banz::core::scan_qman_payload_block(img, img_size, base_off, payload_bytes, is_mme, EcbSentinelCodec{},
                                                 out_sites, err);
}

inline bool scan_ecb_image_for_patches(const std::vector<uint8_t>& img, uint16_t stat_chunks, uint16_t eng_off_chunks,
                                       uint32_t num_engines, bool single_static, bool is_mme,
                                       std::vector<EcbPatchSite>& out_sites, std::string* err = nullptr,
                                       bool has_dyn_hbm_qman = false) {
    (void)single_static;
    return ::banz::core::scan_ecb_image_for_patches(img, stat_chunks, eng_off_chunks, num_engines, is_mme,
                                                    EcbSentinelCodec{}, out_sites, err, has_dyn_hbm_qman);
}

// Standalone header-only Gaudi 2 Static+Dynamic ECB builder for unit/parity tests (emits genuine
// EngCmdListSize + EngCmdStaticDescV2 + QMAN WREG_BULK TPC/MME descriptor payloads).
inline bool build_synthetic_chain_ecb(const std::vector<::ge::ChainOpSpec>& ops, ::ge::CompiledChainImages& out,
                                      std::string* err = nullptr, uint64_t mme_rw_qman_hbm_va = 0ULL,
                                      uint64_t tpc_rw_qman_hbm_va = 0ULL) {
    ::banz::core::SyntheticEcbOptions o{};
    o.mme_rw_qman_hbm_va = mme_rw_qman_hbm_va;
    o.tpc_rw_qman_hbm_va = tpc_rw_qman_hbm_va;
    return ::banz::core::build_synthetic_chain_ecb(ops, out, o, err);
}

} // namespace image_marks

using PatchedHostEcbChain = ::banz::core::PatchedHostChain<EcbPatchTable, EcbPatchValues>;

} // namespace banz::core::direct
