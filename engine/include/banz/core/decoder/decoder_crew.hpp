// SPDX-License-Identifier: Apache-2.0
// The steps of a row decoder on all its ranks at once, over the core's rank crew (core/crew/rank_crew.hpp). Model free.
#pragma once

#include "banz/core/crew/rank_crew.hpp"
#include "banz/core/decoder/decoder_rank.hpp"
#include "banz/core/decoder/decoder_warm.hpp"
#include "banz/core/decoder/watched_step.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include <utility>

namespace banz::core::decoder {

// What a rank's thread made of its card: the loaded model, the way to the card, and at more than one rank the sum.
struct CrewRank {
    DecoderRank* model = nullptr;
    LaunchPort*  port  = nullptr;
    SumOverRanks sum{};
    std::function<uint64_t()> free_bytes{};  // the memory its card has left; a rank without it does not start
    CardPut put{};  // host bytes to its card; only a watched step needs it (step_watched)
    std::shared_ptr<void> owned{};  // let go of on the rank's own thread when the crew stops
};

class DecoderCrew {
public:
    // Opens rank `rank` on its own thread.
    using Open = std::function<bool(uint32_t rank, CrewRank& out, std::string* err)>;

    DecoderCrew() = default;
    ~DecoderCrew() { stop(); }
    DecoderCrew(const DecoderCrew&)            = delete;
    DecoderCrew& operator=(const DecoderCrew&) = delete;

    // Starts `world` threads and opens every rank; `abort` releases ranks that wait in a sum. Runs once.
    bool start(uint32_t world, const Open& open, std::function<void()> abort, std::string* err);
    // One step on every rank; `logits` gets the whole vocabulary of each of the first `logit_rows` rows. After a
    // failure the ranks no longer agree on their rings: every later step is refused.
    bool step(std::span<const StepRow> rows, uint32_t logit_rows, std::vector<std::vector<float>>& logits,
              std::string* err);
    // The same step for rows whose greedy token the cards find (card_pick.hpp): `picks` gets it for each of the first
    // `logit_rows` rows, -1 where a row is not finite, and `logits` only the rows `full` marks (one entry a logits row).
    bool step_picked(std::span<const StepRow> rows, uint32_t logit_rows, std::span<const uint8_t> full,
                     std::vector<std::vector<float>>& logits, std::vector<int32_t>& picks, std::string* err);
    // The same step with a watch on every rank: `make` builds each rank's watch from that rank's card writer
    // (CrewRank::put), on the rank's own thread. An empty `make` is step(). Refused before any rank launches when a
    // rank has no writer, so every rank's rings stay as they were.
    bool step_watched(std::span<const StepRow> rows, uint32_t logit_rows, std::vector<std::vector<float>>& logits,
                      const WatchMaker<StepWatch>& make, std::string* err);
    // The same watched step with on-card greedy picks (step_picked + watch on every rank, e.g. picture splicing).
    bool step_picked_watched(std::span<const StepRow> rows, uint32_t logit_rows, std::span<const uint8_t> full,
                             std::vector<std::vector<float>>& logits, std::vector<int32_t>& picks,
                             const WatchMaker<StepWatch>& make, std::string* err);
    // Builds the chains of `steps` on every rank until one finds no more room; nothing is launched. Before the first step.
    bool warm(const std::vector<WarmStep>& steps, std::string* err);
    // `depth` drafts after each seat's last token, from the ranks' block drafter (DecoderRank::draft).
    bool draft(std::span<const DraftSeat> seats, uint32_t depth, std::vector<std::vector<int32_t>>& out, std::string* err);
    // BANZ_CORE_SPEC_TREE_ONCARD: whether rank 0 has the on-card tree verify kernel and buffers placed.
    bool spec_tree_card() const noexcept;
    // Runs on-card tree verification on rank 0's owning thread.
    bool verify_trees_card(std::span<const spec_tree::wire::Packet> packets,
                           std::vector<spec_tree::wire::Result>& out, std::string* err);
    // The size a step of `rows` rows with logits and a draft for `seats` chats run at (DecoderRank), the same on every rank.
    uint32_t run_rows(uint32_t rows) const noexcept { return ranks_.front().model->run_rows(rows); }
    uint32_t run_seats(uint32_t seats) const noexcept { return ranks_.front().model->run_seats(seats); }
    // Between steps only.
    uint32_t laid_rows(std::span<const uint32_t> rows) { return ranks_.front().model->laid_rows(rows); }
    // The memory left on the fullest card. Between steps only.
    uint64_t free_bytes() const;
    // Caller excludes decoder work. A refused picture is a request error,
    // not a failed decoder collective. Only the owner touches the card.
    template<class F>
    bool on_rank_zero(F&& f, std::string* err) {
        if (!crew_ || ranks_.empty()) {
            if (err) *err = "rank zero is unavailable";
            return false;
        }
        bool ok = false;
        std::string why;
        if (!all([&](uint32_t rank, std::string*) {
                if (rank == 0) ok = f(ranks_.front(), &why);
                return true;
            }, err)) return false;
        if (!ok && err) *err = std::move(why);
        return ok;
    }
    // Ends the threads. Nothing else may run.
    void stop();

private:
    using Job = std::function<bool(uint32_t rank, std::string* err)>;

    bool all(const Job& job, std::string* err) { return crew_->run(&job, err); }
    bool open_rank(uint32_t rank, const Open& open, std::string& err);
    // What the ranks read back: the logits of the rows `full` marks, and the peaks of every logits row or none.
    struct ReadBack {
        std::span<const uint8_t> full{};
        bool                     peaks = false;
        const WatchMaker<StepWatch>* watch = nullptr;  // the watch a rank steps with; null: the plain step
    };
    bool run_step(std::span<const StepRow> rows, uint32_t logit_rows, const ReadBack& read,
                  std::vector<std::vector<float>>& logits, std::string* err);
    bool step_rank(uint32_t rank, std::span<const StepRow> rows, uint32_t logit_rows, const ReadBack& read, std::string* err);
    void join_row(uint32_t row, std::vector<float>& out) const;

    std::vector<CrewRank>                        ranks_;
    std::vector<std::vector<std::vector<float>>> parts_;  // [rank][logit row][this rank's part of the vocabulary]
    std::vector<std::vector<RowPeak>>            peaks_;  // [rank][logit row]
    std::unique_ptr<crew::RankCrew<const Job*>>  crew_;  // from start() on
};

}  // namespace banz::core::decoder
