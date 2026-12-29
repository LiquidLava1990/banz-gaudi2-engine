// Final logits softcap: logits become cap x tanh(logit / cap) before the pick and the sampler (spec
// architecture.final_logit_softcap; 0, below 0 or not finite = off, a bit exact no op). tanh keeps the order, so a
// greedy pick never changes and a greedy step may skip it; sampled rows and log probabilities need it. The host
// reference here and the arguments of the batched sampler kernel (kernels/src/batched_sampler_penalty_bf16.c: use,
// cap, inverse cap) come from one place. Model free.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace banz::core {

struct LogitSoftcap {
    float  cap = 0.0f;   // 0 = off
    double inv = 0.0;    // 1 / cap, 0 when off

    bool on() const noexcept { return cap > 0.0f; }
};

struct SoftcapKernelArgs {
    int32_t use_softcap   = 0;
    float   final_softcap = 0.0f;
    double  inv_softcap   = 0.0;
};

inline LogitSoftcap logit_softcap_from(double cap) noexcept {
    if (!(cap > 0.0) || !std::isfinite(cap)) return LogitSoftcap{};
    const float c = static_cast<float>(cap);
    if (!std::isfinite(c) || !(c > 0.0f)) return LogitSoftcap{};  // past FP32 (1e300) or under its smallest value
    return LogitSoftcap{c, 1.0 / cap};
}

// The FP32 form every place that judges a serve row uses, so the draft, the check and the draw see the same logits:
// the host top 64 (topk64.hpp score_candidates, Sampling::final_softcap through serve::topk_params), the full row host
// draw (host_row.hpp), the drafts' rows (spec_verify.cpp shape_dist) and the card sampler's operands. x times
// FP32(1 / cap), tanh, times cap, in that order; callers apply it only when softcap_on(cap). The loop stamps the
// spec's cap on each seated chat (serve::BatchLoop::set_final_softcap); a client cannot set it.
inline bool  softcap_on(float cap) noexcept { return std::isfinite(cap) && cap > 0.0f; }
inline float softcap_inverse(float cap) noexcept { return softcap_on(cap) ? 1.0f / cap : 0.0f; }
inline float softcap_fp32(float x, float cap, float inv_cap) noexcept { return cap * std::tanh(x * inv_cap); }

inline float logit_softcap(float x, const LogitSoftcap& c) noexcept {
    if (!c.on()) return x;
    return static_cast<float>(static_cast<double>(c.cap) * std::tanh(static_cast<double>(x) * c.inv));
}

inline void logit_softcap_row(float* row, size_t n, const LogitSoftcap& c) noexcept {
    if (row == nullptr || !c.on()) return;
    for (size_t i = 0u; i < n; ++i) row[i] = logit_softcap(row[i], c);
}

// First index of the largest value, 0 for an empty row.
inline size_t argmax_row(const float* row, size_t n) noexcept {
    size_t best = 0u;
    for (size_t i = 1u; i < n; ++i) {
        if (row[i] > row[best]) best = i;
    }
    return best;
}

// tanh is strictly increasing, so the cap never moves a greedy pick (ties stay ties).
constexpr bool softcap_changes_greedy_pick() noexcept { return false; }

inline SoftcapKernelArgs softcap_kernel_args(const LogitSoftcap& c) noexcept {
    if (!c.on()) return SoftcapKernelArgs{};
    return SoftcapKernelArgs{1, c.cap, c.inv};
}

}  // namespace banz::core
