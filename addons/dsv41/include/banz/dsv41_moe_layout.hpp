#pragma once

// The DeepSeek V4.1 names of the routed expert pack layouts (banz/core/experts/pack_layout.hpp). A 1214 pack is EP as
// B4 packs it, or TP-sharded by banz_dsv41_repack_tp4_moe.py. The MTP block's experts stay EP in both.

#include "banz/core/experts/pack_layout.hpp"

namespace banz::dsv41 {

using ::banz::core::experts::kContigW13Suffix;
using ::banz::core::experts::kEpLocalExperts;
using ::banz::core::experts::kMoeScaleGroup;
using ::banz::core::experts::kTpShardedExperts;
using ::banz::core::experts::moe_layout_from_w1_shape;
using ::banz::core::experts::MoeModelDims;
using ::banz::core::experts::MoePackLayout;
using ::banz::core::experts::MoeRankShard;
using ::banz::core::experts::parse_moe_layout;
using ::banz::core::experts::swizzle_k_ok;

} // namespace banz::dsv41
