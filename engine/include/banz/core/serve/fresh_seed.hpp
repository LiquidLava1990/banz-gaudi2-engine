// SPDX-License-Identifier: Apache-2.0
// A sampled chat without a client seed gets a fresh seed when the core Inbox queues it (the rule of a model's own
// loop: host_row.hpp generate_unseeded_nonce). The seed stays on the request, so a rerun of a failed step draws the
// same tokens, while two equal prompts without a seed draw apart. has_seed stays false: the client did not choose it.
#pragma once

#include "banz/core/sampling/host_row.hpp"
#include "banz/core/serve/request.hpp"

#include <cmath>

namespace banz::core::serve {

inline void give_fresh_seed(Sampling& s) noexcept {
    if (s.has_seed || !std::isfinite(s.temperature) || !(s.temperature > 0.0f)) return;
    s.seed = ::banz::rows::generate_unseeded_nonce();
}

}  // namespace banz::core::serve
