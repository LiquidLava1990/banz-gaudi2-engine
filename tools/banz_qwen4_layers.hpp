// The Qwen4 layer mix, once for both runners, the weight load and the direct step: three layers of linear attention with a
// recurrent state, then one of attention over picked rows, ten times; experts in every layer. test_qwen4_kv_bytes holds
// it against models/qwen4_35b_a3b.json.
#pragma once

#include "banz/core/layer_list.hpp"

#include <array>
#include <cstdint>

namespace banz::qwen4 {

inline constexpr core::LayerKind kStateLayer{core::Mixing::kState, core::Feeding::kExperts};
inline constexpr core::LayerKind kAttentionLayer{core::Mixing::kSparse, core::Feeding::kExperts};
inline constexpr std::array      kLayerPattern{kStateLayer, kStateLayer, kStateLayer, kAttentionLayer};
inline constexpr core::LayerList kLayerMix = core::LayerList::repeating(kLayerPattern, 40u);
inline constexpr uint32_t        kGdnLayers = kLayerMix.count(core::Mixing::kState);
inline constexpr uint32_t        kQsaLayers = kLayerMix.count(core::Mixing::kSparse);

constexpr bool is_qsa_layer(uint32_t layer) noexcept { return kLayerMix.is(layer, core::Mixing::kSparse); }

}  // namespace banz::qwen4
