// SPDX-License-Identifier: Apache-2.0
// The activation routes of the row decoder lowering (ModelGraphSpec::step_lowering "row_decoder", layer_graph.cpp
// add_row_attention): which buffer each launch of a dense, grouped attention decoder reads and writes. Model free:
// norms after the mixer and the FFN, the head norms, the output gate and layers without rope come from the spec.
//
// The hidden stream is one step wide buffer, "step.h", updated in place: a norm before a mixer or an FFN first adds
// the output of the part before it. So "step.h" holds the stream after layer L once layer L + 1's pre_mixer_norm ran
// (the final norm for the last layer), which is where a compare run reads it.
#pragma once

#include "banz/activation_plan.hpp"
#include "banz/layer_graph.hpp"

namespace banz::core::decoder {

inline constexpr const char* kStream    = "step.h";
inline constexpr const char* kFinal     = "step.final";
inline constexpr const char* kLogits    = "step.logits";
inline constexpr const char* kTokenIds  = "step.token_ids";
inline constexpr const char* kPositions = "step.positions";

act::RouteTable decoder_routes(const ge::ModelGraphSpec& spec);

}  // namespace banz::core::decoder
