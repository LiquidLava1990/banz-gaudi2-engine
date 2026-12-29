// The Qwen4 runner's chat memory as it allocates it at start (the state arena in banz_qwen4_runner.cpp): the INT4 KV
// of the 10 QSA layers and the recurrent state of the 30 GDN layers. test_qwen4_kv_bytes checks the KV against
// models/qwen4_35b_a3b.json (banz/core/kv_token_bytes.hpp); the core KV pool copy sizes its pages with it.
#pragma once

#include "banz/core/kv_token_bytes.hpp"
#include "banz_qwen4_layers.hpp"

#include <cstdint>

namespace banz_qwen4_p3::kv_arena {

using banz::qwen4::kGdnLayers;
using banz::qwen4::kQsaLayers;
inline constexpr uint32_t kKvHeads    = 2u;
inline constexpr uint64_t kQuantBytes = 256u;  // K or V a token: 2 heads x 256 dims, 4 bits a value
inline constexpr uint64_t kScaleBytes = 8u;    // K or V scales a token: one FP32 scale a head
inline constexpr uint64_t kAlign      = 256u;  // every arena buffer starts on this boundary
inline constexpr uint64_t kConvBytes  = 8192ull * 3ull * 2ull;          // one GDN conv row, BF16
inline constexpr uint64_t kSsmBytes   = 128ull * 128ull * 32ull * 4ull;  // one GDN state slot, FP32

inline banz::core::KvTokenBytes token_bytes() noexcept { return {kQsaLayers, kKvHeads, kQuantBytes, kScaleBytes}; }

// A chat's recurrent state outside the KV pages: one conv row and one state slot in every GDN layer.
inline constexpr uint64_t slot_fixed_bytes() noexcept { return kGdnLayers * (kConvBytes + kSsmBytes); }

}  // namespace banz_qwen4_p3::kv_arena
