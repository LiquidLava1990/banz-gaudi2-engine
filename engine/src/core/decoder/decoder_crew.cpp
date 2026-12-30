// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/decoder_crew.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <utility>

namespace banz::core::decoder {

bool DecoderCrew::start(uint32_t world, const Open& open, std::function<void()> abort, std::string* err) {
    if (crew_ != nullptr || world == 0u) {
        if (err != nullptr) *err = "decoder crew: start runs once, with at least one rank";
        return false;
    }
    ranks_.resize(world);
    parts_.resize(world);
    crew_ = std::make_unique<crew::RankCrew<const Job*>>(crew::CrewForm{world, 0u, /*stay=*/true, /*place=*/false},
                                                         std::move(abort));
    return crew_->start([this, &open](uint32_t rank) {  // `open` is asked before serve() lets start() return
        std::string why;
        const bool  ok = open_rank(rank, open, why);
        crew_->serve(rank, ok, why, [rank](const Job* job, std::string& e) { return (*job)(rank, &e); });
        ranks_[rank] = {};
    }, err);
}

bool DecoderCrew::open_rank(uint32_t rank, const Open& open, std::string& err) {
    if (!open(rank, ranks_[rank], &err)) return false;
    if (!ranks_[rank].free_bytes) err = "it does not say how much card memory is free";
    return static_cast<bool>(ranks_[rank].free_bytes);
}

bool DecoderCrew::step_rank(uint32_t rank, std::span<const StepRow> rows, uint32_t logit_rows, const ReadBack& read, std::string* err) {
    CrewRank& r = ranks_[rank];
    if (!r.model->step(rows, logit_rows, *r.port, r.sum, watch_for<StepWatch>(read.watch, r.put), err)) return false;
    parts_[rank].resize(logit_rows);
    for (uint32_t row = 0u; row < logit_rows; ++row) {
        if (read.full[row] == 0u) parts_[rank][row].clear();
        else if (!r.model->logits(row, parts_[rank][row], err)) return false;
    }
    return !read.peaks || r.model->peaks(logit_rows, peaks_[rank], err);
}

bool DecoderCrew::step(std::span<const StepRow> rows, uint32_t logit_rows, std::vector<std::vector<float>>& logits,
                       std::string* err) {
    return run_step(rows, logit_rows, {std::vector<uint8_t>(logit_rows, 1u), false}, logits, err);
}

bool DecoderCrew::step_watched(std::span<const StepRow> rows, uint32_t logit_rows, std::vector<std::vector<float>>& logits,
                               const WatchMaker<StepWatch>& make, std::string* err) {
    if (!make) return step(rows, logit_rows, logits, err);
    if (!every_rank_puts(std::span<const CrewRank>(ranks_), err)) return false;
    return run_step(rows, logit_rows, {std::vector<uint8_t>(logit_rows, 1u), false, &make}, logits, err);
}

bool DecoderCrew::step_picked(std::span<const StepRow> rows, uint32_t logit_rows, std::span<const uint8_t> full,
                              std::vector<std::vector<float>>& logits, std::vector<int32_t>& picks, std::string* err) {
    if (full.size() != logit_rows) {
        if (err != nullptr) *err = "decoder crew: a mark for every row with logits";
        return false;
    }
    peaks_.resize(ranks_.size());
    if (!run_step(rows, logit_rows, {full, true}, logits, err)) return false;
    picks.assign(logit_rows, -1);
    std::vector<RowPeak> row(peaks_.size());
    for (uint32_t r = 0u; r < logit_rows; ++r) {
        for (size_t k = 0u; k < row.size(); ++k) row[k] = peaks_[k][r];
        picks[r] = picked(row);
    }
    return true;
}

bool DecoderCrew::step_picked_watched(std::span<const StepRow> rows, uint32_t logit_rows, std::span<const uint8_t> full,
                                      std::vector<std::vector<float>>& logits, std::vector<int32_t>& picks,
                                      const WatchMaker<StepWatch>& make, std::string* err) {
    if (!make) return step_picked(rows, logit_rows, full, logits, picks, err);
    if (!every_rank_puts(std::span<const CrewRank>(ranks_), err)) return false;
    if (full.size() != logit_rows) {
        if (err != nullptr) *err = "decoder crew: a mark for every row with logits";
        return false;
    }
    peaks_.resize(ranks_.size());
    if (!run_step(rows, logit_rows, {full, true, &make}, logits, err)) return false;
    picks.assign(logit_rows, -1);
    std::vector<RowPeak> row(peaks_.size());
    for (uint32_t r = 0u; r < logit_rows; ++r) {
        for (size_t k = 0u; k < row.size(); ++k) row[k] = peaks_[k][r];
        picks[r] = picked(row);
    }
    return true;
}

bool DecoderCrew::run_step(std::span<const StepRow> rows, uint32_t logit_rows, const ReadBack& read,
                           std::vector<std::vector<float>>& logits, std::string* err) {
    if (crew_ == nullptr) {
        if (err != nullptr) *err = "decoder crew: a step before start";
        return false;
    }
    const Job job = [&](uint32_t rank, std::string* e) { return step_rank(rank, rows, logit_rows, read, e); };
    if (!all(job, err)) return false;
    logits.assign(logit_rows, {});
    for (uint32_t row = 0u; row < logit_rows; ++row) join_row(row, logits[row]);
    return true;
}

// The parts of logits row `row` of every rank, side by side, in one allocation: no regrowth and copy a rank at TP > 1.
void DecoderCrew::join_row(uint32_t row, std::vector<float>& out) const {
    size_t whole = 0u;
    for (const auto& part : parts_) whole += part[row].size();
    if (whole == 0u) return;
    out.reserve(whole);
    for (const auto& part : parts_) out.insert(out.end(), part[row].begin(), part[row].end());
}

bool DecoderCrew::draft(std::span<const DraftSeat> seats, uint32_t depth, std::vector<std::vector<int32_t>>& out,
                        std::string* err) {
    if (crew_ == nullptr) {
        if (err != nullptr) *err = "decoder crew: a draft before start";
        return false;
    }
    std::vector<std::vector<std::vector<int32_t>>> of(ranks_.size());
    const Job job = [&](uint32_t rank, std::string* e) {
        CrewRank& r = ranks_[rank];
        return r.model->draft(seats, depth, *r.port, of[rank], e);
    };
    if (!all(job, err)) return false;
    out = std::move(of[0]);
    return true;
}

bool DecoderCrew::spec_tree_card() const noexcept {
    if (ranks_.empty() || ranks_[0].model == nullptr || ranks_[0].model->drafter() == nullptr) return false;
    return ranks_[0].model->drafter()->spec_tree_card();
}

bool DecoderCrew::verify_trees_card(std::span<const spec_tree::wire::Packet> packets,
                                    std::vector<spec_tree::wire::Result>& out, std::string* err) {
    if (crew_ == nullptr) {
        if (err != nullptr) *err = "decoder crew: a tree verify before start";
        return false;
    }
    std::vector<spec_tree::wire::Result> got;
    const Job job = [&](uint32_t rank, std::string* e) {
        if (rank != 0u) return true;
        CrewRank& r = ranks_[rank];
        return r.model->verify_trees_card(packets, *r.port, got, e);
    };
    if (!all(job, err)) return false;
    out = std::move(got);
    return true;
}

bool DecoderCrew::warm(const std::vector<WarmStep>& steps, std::string* err) {
    if (crew_ == nullptr || steps.empty()) return true;
    const auto            t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> ready(ranks_.size(), 0u);
    const Job job = [&](uint32_t rank, std::string* e) {
        CrewRank& r    = ranks_[rank];
        bool      fits = true;
        for (const WarmStep& s : steps) {
            if (!r.model->prepare(s.rows, s.logit_rows, *r.port, fits, e)) return false;
            if (!fits) break;
            ++ready[rank];
        }
        return true;
    };
    if (!all(job, err)) return false;
    std::fprintf(stderr, "[INFO] decoder warm: %u of %zu steps have their chains, built in %.2f s\n", ready[0], steps.size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

uint64_t DecoderCrew::free_bytes() const {
    uint64_t least = std::numeric_limits<uint64_t>::max();
    for (const CrewRank& r : ranks_) least = std::min(least, r.free_bytes ? r.free_bytes() : 0u);
    return ranks_.empty() ? 0u : least;
}

void DecoderCrew::stop() {
    if (crew_ != nullptr) crew_->stop();
}

}  // namespace banz::core::decoder
