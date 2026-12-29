// SPDX-License-Identifier: Apache-2.0
// The rows of one Qwen4 forward that chats' settings draw (banz/core/serve/model_facts.hpp RowAsk), by the runner's
// routes in its order: the card's row sampler (row_sampler, plain steps and a lone chat's verify), the card's 64 best
// candidates of each row (device_topk_sample: every row of the call must be one they represent exactly), else the whole
// BF16 row and the host sampler with the row's scale. A row with penalties goes to the loop as logits: it holds the
// chat's tokens. The host buffers stay between steps (no page faults on 496 KiB rows).
#pragma once

#include "banz/core/sampling/row_sampler.hpp"
#include "banz/core/serve/model_facts.hpp"
#include "banz/core/serve/row_draw.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace banz_qwen4_core_serve {

// A BF16 row as floats (exact; an FP8 head's scale goes to the draw apart, BatchStepper::logit_scale).
inline void bf16_row(const uint16_t* row, size_t n, std::vector<float>& out) {
    out.resize(n);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t bits = uint32_t(row[i]) << 16u;
        std::memcpy(&out[i], &bits, sizeof(float));
    }
}

template <class Eng>
class RowDraws {
public:
    static constexpr uint32_t kTop = ::banz::rows::kTop64;
    struct Want {
        uint32_t                    row = 0u;       // the forward's output row
        banz::core::serve::RowAsk*  ask = nullptr;  // null: the loop wants the row itself (an answer format)
    };

    RowDraws(Eng& e, size_t vocab) : e_(e), vocab_(vocab) {}

    // The host's rows of a forward of `rows` output rows; `sampler`: the call takes the card's row sampler, `top`: the
    // card's 64 best candidates.
    void plan(uint32_t rows, std::vector<Want> wants, bool sampler, bool top) {
        wants_ = std::move(wants);
        vals_.clear();
        ids_.clear();
        top_  = top && any() && e_.levers.device_topk_sample && e_.has_topk64 && all_top64(rows);
        card_ = sampler && any() && card_job(rows);
    }
    bool                       any() const noexcept { return !wants_.empty(); }
    const std::vector<Want>&   wants() const noexcept { return wants_; }
    std::vector<uint16_t>*     logits() noexcept { return any() ? &rows_ : nullptr; }
    std::vector<uint16_t>*     top_vals() noexcept { return top_ ? &vals_ : nullptr; }
    std::vector<int32_t>*      top_ids() noexcept { return top_ ? &ids_ : nullptr; }
    ::banz::rows::RowJob*      job() noexcept { return card_ ? &job_ : nullptr; }
    bool                       on_card() const noexcept { return card_ && job_.done; }

    // The answer of one wanted row after the forward: its draw in the ask, or its logits in `out`; false: the card gave
    // no such row.
    bool answer(const Want& w, float scale, std::vector<float>& out) {
        if (w.ask != nullptr && drawn_on_card(w)) return true;
        const std::span<const uint16_t> all(rows_);
        if ((size_t(w.row) + 1u) * vocab_ > all.size()) return false;
        const auto row = all.subspan(size_t(w.row) * vocab_, vocab_);
        if (w.ask != nullptr && !settings(w).has_penalties()) {
            w.ask->drawn = banz::core::serve::row_draw_bf16(*w.ask->req, row, {}, w.ask->step, scale);
        } else {
            bf16_row(row.data(), vocab_, out);
        }
        return true;
    }

private:
    static ::banz::rows::SamplingParams settings(const Want& w) {
        return banz::core::serve::row_settings(w.ask->req->sampling);
    }
    static bool masked(const Want& w) { return w.ask->req->vocab_bitmask.present; }

    bool all_top64(uint32_t rows) const {
        return rows <= 32u && std::all_of(wants_.begin(), wants_.end(), [this](const Want& w) {
                   return w.ask != nullptr && Eng::top64_exact_eligible(settings(w), masked(w), e_.levers.lm_head_fp8);
               });
    }
    // The row sampler's job: the drawn rows' words, greedy words elsewhere; false: the host draws.
    bool card_job(uint32_t rows) {
        const uint32_t bucket = e_.effective_m_bucket(rows);
        bool ok = e_.row_sampler_ready() && (bucket == 0u || !e_.use_lm_head_fp8_for(bucket, uint32_t(vocab_))) &&
                  ::banz::rows::begin_job(job_, rows);
        for (size_t i = 0u; ok && i < wants_.size(); ++i) {
            const Want& w = wants_[i];
            ok = w.ask != nullptr && w.row < rows;
            if (!ok) break;
            const auto sp = settings(w);
            ok = ::banz::rows::row_takes_card(sp.do_sample(), sp.has_penalties(), masked(w), false);
            job_.words[w.row] = ::banz::rows::pack_row(::banz::rows::row_setting_from(sp), w.ask->step, 0u);
        }
        e_.row_stats.host_steps += ok ? 0u : 1u;
        return ok;
    }
    bool drawn_on_card(const Want& w) {
        ::banz::rows::HostSampleResult r;
        const size_t at = size_t(w.row) * kTop, end = at + kTop;
        if (on_card()) {
            r = ::banz::rows::card_result<::banz::rows::HostSampleResult>(job_, w.row);
        } else if (top_ && vals_.size() >= end && ids_.size() >= end) {
            r = e_.draw_top64_row(e_.s_logits, w.row, vals_.data() + at, ids_.data() + at, settings(w), w.ask->step);
        } else {
            return false;
        }
        w.ask->drawn = r.score_nan ? banz::core::serve::Drawn{-1, 0.0, 0.0}
                                   : banz::core::serve::Drawn{r.tok, r.prob, r.logprob};
        return true;
    }

    Eng&                  e_;
    size_t                vocab_;
    std::vector<Want>     wants_;
    std::vector<uint16_t> rows_, vals_;
    std::vector<int32_t>  ids_;
    ::banz::rows::RowJob  job_;
    bool                  top_ = false, card_ = false;
};

}  // namespace banz_qwen4_core_serve
