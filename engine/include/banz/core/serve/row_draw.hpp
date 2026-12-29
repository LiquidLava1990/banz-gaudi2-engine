// SPDX-License-Identifier: Apache-2.0
// The full row host sampler (banz/core/sampling/host_row.hpp) as a serve loop draw (ModelFacts::draw): a request's
// settings, its vocabulary mask, the penalties of the tokens its chat holds (prompt and reply) and the step seed give
// the token, its probability and log probability. A model whose own loop draws with this sampler sets it, so the core
// loop's texts equal its own; the loop's default draw (top 64 over the row) stays for the others.
#pragma once

#include "banz/core/sampling/host_row.hpp"
#include "banz/core/sampling/penalty.hpp"
#include "banz/core/serve/model_facts.hpp"
#include "banz/core/serve/request.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace banz::core::serve {

inline ::banz::rows::SamplingParams row_settings(const Sampling& s) {
    ::banz::rows::SamplingParams sp;
    sp.temperature   = s.temperature;
    sp.top_k         = s.top_k;
    sp.top_p         = s.top_p;
    sp.min_p         = s.min_p;
    sp.rep_penalty   = s.repetition_penalty;
    sp.pres_penalty  = s.presence_penalty;
    sp.freq_penalty  = s.frequency_penalty;
    sp.seed          = s.seed;
    sp.has_seed      = s.has_seed;
    sp.seed_explicit = s.seed_explicit;
    sp.final_softcap = s.final_softcap;
    return sp;
}

inline ::banz::rows::VocabBitmaskPayload row_mask(const VocabMask& m) {
    ::banz::rows::VocabBitmaskPayload p;
    p.mode        = m.mode;
    p.active_cols = m.active_cols;
    p.mask_words  = m.mask_words;
    p.mask_tail   = m.mask_tail;
    p.words       = m.words;
    return p;
}

// Draw `step` (the chat's tokens sent before it) of `req` from one row of logits; `held` is every token the chat
// holds (prompt and sent), counted for the penalties; `logit_scale` the row's scale (an FP8 head's BF16 row comes
// unscaled), applied by the sampler to each BF16 value in FP32, as the model's own loop does.
inline Drawn row_draw_bf16(const Request& req, std::span<const uint16_t> row, std::span<const int32_t> held,
                           uint64_t step, float logit_scale) {
    const ::banz::rows::SamplingParams sp = row_settings(req.sampling);
    std::vector<int32_t>               counts;
    if (sp.has_penalties()) {
        counts.assign(row.size(), 0);
        for (const int32_t t : held) {
            if (t >= 0 && size_t(t) < counts.size()) ++counts[size_t(t)];
        }
    }
    const ::banz::rows::VocabBitmaskPayload mask = row_mask(req.vocab_bitmask);
    const ::banz::rows::HostSampleResult    r    = ::banz::rows::host_sample_bf16_logits(
        row.data(), uint32_t(row.size()), sp, counts.empty() ? nullptr : &counts,
        req.vocab_bitmask.present ? &mask : nullptr, step, logit_scale);
    if (r.tok < 0 || r.score_nan) return Drawn{};
    return Drawn{r.tok, r.prob, r.logprob};
}
inline Drawn row_draw(const Request& req, const std::vector<float>& logits, std::span<const int32_t> held,
                      uint64_t step, float logit_scale) {
    if (logits.empty()) return Drawn{};
    std::vector<uint16_t> row(logits.size());
    for (size_t i = 0u; i < logits.size(); ++i) row[i] = ::banz_penalty::f32_to_bf16_rne(logits[i]);
    return row_draw_bf16(req, row, held, step, logit_scale);
}

}  // namespace banz::core::serve
