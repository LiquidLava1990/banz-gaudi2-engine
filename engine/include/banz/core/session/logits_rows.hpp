// SPDX-License-Identifier: Apache-2.0
// A step's logits on one rank, its shard of the vocabulary: the best word and the best 64 of a row, the launch rows
// that are read back at all, the row slices a cut down head runs, and the read of the one row plan. No model: `R` is
// the caller's rank, read by its field names (card, driver, arena, tap_wb).
#pragma once

#include "banz/activation_plan.hpp"
#include "banz/core/sampling/fast_logits.hpp"
#include "banz/core/session/host_card.hpp"
#include "banz/core/session/launch_rows.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

struct RankTopkCand {
    float   val = -std::numeric_limits<float>::infinity();
    int32_t id  = -1;
};

// Per-rank partial top-64 over one vocab shard (lowest local ID on ties, matches std::max_element + best_ids).
struct RankTopkRow {
    static constexpr uint32_t    kMaxK = 64u;
    std::array<RankTopkCand, 64> cands{};
    uint32_t                     count        = 0u;
    uint32_t                     shard_elems  = 0u;
    bool                         first_is_nan = false;
};

inline RankTopkRow scan_topk64_shard(const float* p, size_t n) noexcept {
    return banz::core::fast_logits::scan_topk64_row_fast<RankTopkRow>(p, n);
}

// Per-rank partial greedy argmax over one vocab shard (lowest local ID on ties, fail-closed on NaN/+inf).
struct RankArgmax {
    float    best_val      = -std::numeric_limits<float>::infinity();
    int32_t  best_local_id = -1;
    bool     any_nan       = false;
    uint32_t shard_elems   = 0u;
};

inline RankArgmax scan_argmax_shard(const float* p, size_t n) noexcept {
    return banz::core::fast_logits::scan_argmax_row_fast<RankArgmax>(p, n);
}

struct LmHeadHint {
    bool                                   active = false; // false: always run full planned epilogue
    std::vector<std::pair<size_t, size_t>> runs;           // ascending {first_row, count} needing logits/greedy/topk
};

struct SlimLmHeadKey {
    uint32_t m = 0u;
    uint32_t k = 0u;
    uint32_t n = 0u;

    bool operator==(const SlimLmHeadKey& o) const noexcept {
        return m == o.m && k == o.k && n == o.n;
    }
};

struct SlimLmHeadKeyHash {
    size_t operator()(const SlimLmHeadKey& x) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = (h ^ uint64_t(x.m)) * 1099511628211ULL;
        h = (h ^ uint64_t(x.k)) * 1099511628211ULL;
        h = (h ^ uint64_t(x.n)) * 1099511628211ULL;
        return static_cast<size_t>(h);
    }
};

struct SlimLmHeadSlice {
    uint32_t first_row = 0u;
    uint32_t rows      = 0u;
};

// Selects slim `lm_head_sram_shortlist` row slice(s) for large buckets where only a small subset of rows
// need logits (e.g. final prefill chunk last row or mixed decode + chunked-prefill piggyback).
// Returns empty when full in-chain `lm_head` should run (decode batches, prompt logprobs, or invalid runs).
inline std::vector<SlimLmHeadSlice> plan_slim_lm_head_slices(
    uint32_t bucket_rows,
    const std::vector<std::pair<size_t, size_t>>& runs) {
    if (bucket_rows < 64u || runs.empty()) return {};
    size_t total_wanted = 0u;
    size_t prev_end     = 0u;
    for (size_t i = 0u; i < runs.size(); ++i) {
        const size_t first = runs[i].first;
        const size_t count = runs[i].second;
        if (count == 0u || first > bucket_rows || count > bucket_rows - first) return {};
        if (i > 0u && first < prev_end) return {};
        prev_end = first + count;
        total_wanted += count;
    }
    const size_t span_first = runs.front().first;
    const size_t span_rows  = prev_end - span_first;
    if (span_rows > 0u && span_rows * 4u <= bucket_rows) {
        return {SlimLmHeadSlice{static_cast<uint32_t>(span_first), static_cast<uint32_t>(span_rows)}};
    }
    if (bucket_rows >= 128u && runs.size() <= 4u && total_wanted > 0u && total_wanted * 4u <= bucket_rows) {
        std::vector<SlimLmHeadSlice> out;
        out.reserve(runs.size());
        for (const auto& [first, count] : runs) {
            out.push_back(SlimLmHeadSlice{static_cast<uint32_t>(first), static_cast<uint32_t>(count)});
        }
        return out;
    }
    return {};
}

// The rank's FP32 logits shard of the last step (vocab ids rank x shard size up).
template <class R>
inline bool read_logits(R& r, std::vector<float>& logits, std::string& err) {
    auto& dev = r.card.dev();
    if (const act::PlannedBuffer* buf = r.driver.activation_plan().find("step.logits");
        buf != nullptr && (buf->bytes % 4u) == 0u && r.tap_wb.ensure(dev) && buf->bytes <= r.tap_wb.bytes) {
        if (!dev.memcpy_d2h(r.tap_wb.dev_va, r.arena + buf->offset, buf->bytes, nullptr, &err)) {
            return (err = "step.logits read back: " + err, false);
        }
        logits.resize(static_cast<size_t>(buf->bytes / 4u));
        std::memcpy(logits.data(), r.tap_wb.host, static_cast<size_t>(buf->bytes));
        return true;
    }
    Bytes raw;
    if (!read_buffer(r.card, r.driver.activation_plan(), r.arena, "step.logits", raw, err)) return false;
    logits.resize(raw.size() / 4u);
    std::memcpy(logits.data(), raw.data(), logits.size() * 4u);
    return true;
}

// Launch row j's logits in a step.logits buffer of `bytes` over `rows` launch rows (row major: a vocab shard a row):
// its byte offset and length; false when the buffer does not split into rows of whole FP32 values.
inline bool logit_row(uint64_t bytes, uint32_t rows, uint32_t j, uint64_t& off, uint64_t& len) {
    if (rows == 0u || j >= rows || bytes % (uint64_t(rows) * 4u) != 0u) return false;
    len = bytes / rows;
    off = len * j;
    return true;
}

// The runs of consecutive launch rows that want logits or greedy argmax: {first launch row, rows}; rows without
// either (a prefill chunk's earlier rows) are never read back.
inline std::vector<std::pair<size_t, size_t>> logit_runs(const BatchRow* rows, const Launch& l,
                                                         bool include_greedy = false, bool include_topk = false) {
    std::vector<std::pair<size_t, size_t>> runs;
    for (size_t j = 0; j < l.at.size(); ++j) {
        const BatchRow& w = rows[l.at[j]];
        if (!w.want_logits && !(include_greedy && w.want_greedy) && !(include_topk && w.want_topk)) continue;
        if (!runs.empty() && runs.back().first + runs.back().second == j) {
            ++runs.back().second;
        } else {
            runs.emplace_back(j, 1u);
        }
    }
    return runs;
}

// Each wanted row's logits shard (and/or local argmax / top-64 when requested), a run of wanted launch rows in one
// copy; every other row's cleared.
template <class R, class Bucket>
inline bool read_batch_logits(R& r, const Bucket& b, const BatchRow* rows, const Launch& l,
                              std::vector<std::vector<float>>& out, std::string& err,
                              std::vector<RankArgmax>* argmax_out = nullptr,
                              std::vector<RankTopkRow>* topk_out = nullptr) {
    return banz::core::fast_logits::read_batch_logits_fast(r, b, rows, l, out, err, argmax_out, topk_out);
}

// The one row plan's logits after a step: this shard's best word and best 64 as asked, scanned where the read lands
// (the tap staging, else the card's scratch); the whole shard when it is wanted or neither place holds it.
template <class R>
inline bool read_row_logits(R& r, const BatchRow& w, std::vector<float>& logits, std::string& err,
                            RankArgmax* argmax_out, RankTopkRow* topk_out) {
    const bool best = w.want_greedy && argmax_out != nullptr, top = w.want_topk && topk_out != nullptr;
    const auto scan = [&](const float* row, size_t n) {
        if (best) *argmax_out = scan_argmax_shard(row, n);
        if (top) *topk_out = scan_topk64_shard(row, n);
    };
    auto&                     dev = r.card.dev();
    const act::PlannedBuffer* buf = r.driver.activation_plan().find("step.logits");
    if (!w.want_logits && buf != nullptr && (buf->bytes % 4u) == 0u) {
        uint64_t    to   = 0u;
        const void* host = nullptr;
        if (r.tap_wb.ensure(dev) && buf->bytes <= r.tap_wb.bytes) {
            to = r.tap_wb.dev_va, host = r.tap_wb.host;
        } else if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                   buf->bytes <= dev.scratch_bytes()) {
            to = dev.scratch_dev_va(), host = dev.scratch_host_ptr();
        }
        if (host != nullptr) {
            if (!dev.memcpy_d2h(to, r.arena + buf->offset, buf->bytes, nullptr, &err)) {
                return (err = "step.logits read back: " + err, false);
            }
            scan(static_cast<const float*>(host), static_cast<size_t>(buf->bytes / 4u));
            logits.clear();
            return true;
        }
    }
    if (!read_logits(r, logits, err)) return false;
    scan(logits.data(), logits.size());
    if (!w.want_logits) logits.clear();
    return true;
}

}  // namespace banz::core::session
