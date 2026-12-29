// SPDX-License-Identifier: Apache-2.0
#pragma once
// The shape of an expert ping pong chain (banz/core/direct/pingpong_rows.hpp) for a pack of whole experts, worked out from
// the model's sizes, and the slot counts a start picks. Two banks in SRAM behind the attention's rows: an up stage takes
// one expert a bank (hidden x 2 inter), a down stage two (inter x hidden), the same bytes.
// `Sizes` names kHidden, kInter, kLocalExperts, kWorld, kTopk, kMaxRows. Header only, no switch.
#include "banz/core/direct/pingpong_rows.hpp"
#include "banz/core/direct/sram.hpp"

#include <array>
#include <cstdint>

namespace banz::core::experts {

template <class Sizes>
struct EpPingPongShape {
    static constexpr uint32_t kHidden       = Sizes::kHidden;
    static constexpr uint32_t kInter        = Sizes::kInter;
    static constexpr uint32_t kLocalExperts = Sizes::kLocalExperts;
    static constexpr uint32_t kWorld        = Sizes::kWorld;
    static constexpr uint32_t kTopk         = Sizes::kTopk;
    static constexpr uint32_t kMaxRows      = Sizes::kMaxRows;

    static constexpr uint32_t kMinKSram     = 8u;   // the fewest slots, even
    static constexpr uint32_t kDefaultKSram = 18u;  // 18 up and 9 down stages: 27 (81 KiB of queue)
    static constexpr uint32_t kKSram        = 36u;  // the most: 54 stages, 162 KiB
    static constexpr uint32_t kMCap         = 8u;
    static constexpr uint32_t kW13Batch     = 1u;
    static constexpr uint32_t kW2Batch      = 2u;
    static constexpr uint32_t kMaxW13Stages = kKSram / kW13Batch;
    static constexpr uint32_t kMaxW2Stages  = kKSram / kW2Batch;
    static constexpr uint32_t kQmanSlots    = 4u;   // 4 x 64 B: one whole vector store
    static constexpr uint32_t kW13Slots = kQmanSlots, kW2Slots = kQmanSlots;
    static constexpr uint32_t kSwigluWaveA  = 24u;  // slots 0..23 at the most slots
    static constexpr uint32_t kSwigluWaveB  = 12u;  // slots 24..35
    static constexpr uint32_t kCfgWords     = 256u;
    static constexpr uint64_t kW13ExpBytes  = uint64_t(kHidden) * (2ULL * kInter);
    static constexpr uint64_t kW2ExpBytes   = uint64_t(kInter) * kHidden;
    static constexpr uint64_t kBankBytes    = kW13Batch * kW13ExpBytes;
    static constexpr uint64_t kQmanBytes    = 196608ULL;  // 192 KiB
    static constexpr bool     kOverflowFlag = true;
    static constexpr uint64_t kSramBottom   = ::banz::core::direct::kDirectDecodeSramReservedBottom;
    static constexpr uint64_t kSramAlign    = ::banz::core::direct::kDirectDecodeSramAlignBytes;
    static constexpr uint64_t kSramMax      = ::banz::core::direct::kDirectDecodeMaxSramBytes;
    // The pack kernels' words (banz/core/chain/pingpong_plan.hpp); unused slots of a stage stay NOP.
    static constexpr std::array<uint32_t, 2> kW13Word{0u, 36u}, kW2Word{72u, 90u};
    static constexpr uint32_t                kAddrWord = 108u, kEarlyWord = 197u;
    static constexpr uint32_t                kAbsentWord = 140u, kAbsentEnd = 196u;

    static_assert(kW13Batch * kW13ExpBytes == kW2Batch * kW2ExpBytes, "an up and a down bank hold the same bytes");
    static_assert(kMaxW13Stages * kW13Batch == kKSram && kMaxW2Stages * kW2Batch == kKSram, "the stages tile the most slots");
    static_assert(kSwigluWaveA + kSwigluWaveB == kKSram, "the two SwiGLU waves cover the most slots");
};

// The chain's slots out of the switch's text: an even number the shape allows, else the default. `linear`: the stored
// weights are linear nibbles, which only this chain reads, so it gets the slots that never overflow.
template <class Shape>
uint32_t pingpong_slots(const char* raw, bool linear) noexcept {
    return ::banz::core::direct::pingpong_ksram_from_text<Shape>(raw, linear ? Shape::kKSram : Shape::kDefaultKSram);
}

// The wider tier a step that overflowed `primary` slots reruns on, 0: none. Linear weights always have the widest one:
// the experts' other loop cannot read them.
template <class Shape>
uint32_t pingpong_fallback_slots(const char* raw, uint32_t primary, bool linear) noexcept {
    if (linear) return primary < Shape::kKSram ? Shape::kKSram : 0u;
    return ::banz::core::direct::pingpong_fallback_ksram_from_text<Shape>(raw, primary);
}

}  // namespace banz::core::experts
