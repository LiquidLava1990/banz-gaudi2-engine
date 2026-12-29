// SPDX-License-Identifier: Apache-2.0
// A row decoder's step on the step player's bench (core/player/play.hpp): one rank with its weights and chats loaded once,
// one real step of it recorded, its launches made into chains again and again with one thing changed. One card. Model free.
//
// The base is the engine's own step: take() runs the step the way a serving rank does, then as the bench's base, and refuses
// the step when the two leave different bytes. A variant's chains lie in an arena of their own, given back at the next one.
#pragma once

#include "banz/core/decoder/step_former.hpp"
#include "banz/core/player/play.hpp"

#include <memory>
#include <string>
#include <vector>

namespace banz::core::decoder {

class StepBench : public StepFormer {
public:
    // Two links of the same card, each with its own arena; the rank must have a link too. All outlive no card.
    StepBench(DecoderRank& rank, LaunchPort& port, std::unique_ptr<ChainLink> base, std::unique_ptr<ChainLink> trial);

    // Learns the boxes of a step without a run: how far the automatic list may double one.
    bool survey(std::span<const StepRow> rows, uint32_t logit_rows, std::string* err);
    // Runs the step as the engine does and as the base, and keeps what it leaves. `results` false: a card that computes
    // nothing (a dry play), so the two are not compared.
    bool take(std::span<const StepRow> rows, uint32_t logit_rows, std::string* err, bool results = true);

    const player::Facts&   facts() const noexcept { return facts_; }
    // What a chain bench asks for beside kernels(): which tensors each of them writes.
    KernelWrites           written() const { return rank_.kernel_writes(); }
    const player::Outputs& base() const noexcept { return want_; }
    // The form built last as a file (core/player/step_file.hpp). False: it was not built by the rules, or a launch has no name.
    bool                  file_text(std::string& out, std::string* err);
    // Runs today's step launch by launch and keeps how long each kind takes, us, less what the shortest one of its engine takes.
    bool                  measure(uint32_t rounds, std::string* err);
    const player::Prices& prices() const noexcept { return prices_; }
    void                  prices(player::Prices p) { prices_ = std::move(p); }  // of this step, measured before
    // Today's step as a plan, for the longest path; its matrix jobs stand until the next one.
    bool                  today(player::StepPlan& out, std::string* err);
    // Today's launches, one line each with their group and class, for a person. False: an address without a name.
    bool show(std::string& out, std::string* err);
    player::Bench          bench();
    const StepChains&      base_chains() const noexcept { return base_.chains; }

    bool build(const player::Variant& v, std::string& illegal, std::string* err);
    bool run(bool trial, double& ms, std::string* err);
    bool dirty(std::string* err);
    bool outputs(player::Outputs& out, std::string* err);

private:
    struct Side {
        std::unique_ptr<ChainLink> link;
        StepChains                 chains;
    };
    bool      find_step(std::span<const StepRow> rows, uint32_t logit_rows, std::string* err);
    void      learn(const StepRecorder& rec);
    bool      chains_of(const Asked& a, const Places& moved, StepRecorder& rec, std::string& illegal);
    std::string unchanged(const player::Variant& v, const player::LaunchEdit& edit, const StepRecorder& rec) const;
    bool      base_holds(const player::Outputs& engine, bool results, std::string* err);

    LaunchPort&                      port_;
    Side                             base_, trial_;
    std::vector<StepRow>             asked_, rows_;  // as given, and as they run (filled up with copies)
    uint32_t                         logit_rows_ = 0u;
    player::LargestBoxes             largest_;
    player::Facts                    facts_;
    player::Outputs                  want_;
    std::unique_ptr<StepRecorder>    made_, shown_;  // what recorded built_ and today's plan: their matrix jobs live there
    std::vector<player::Facts::Work> works_;
    Places                           moved_;    // of the form built last
    std::string                      record_;   // how it was recorded
    std::string                      says_;
};

}  // namespace banz::core::decoder
