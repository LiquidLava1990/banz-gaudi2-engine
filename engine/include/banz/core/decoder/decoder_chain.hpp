// SPDX-License-Identifier: Apache-2.0
// A row decoder's step as core step list chains (core/chain/step_list*.hpp): the launches and sums of one step size are
// recorded once from the executor's own dispatch, compiled into chains with the card to card sums inside them, and
// each step then is a submit a chain and one host wait. Nothing is lowered twice: what a chain launches is what the
// step would launch one by one. Off unless a rank is given a link. Model free.
#pragma once

#include "banz/core/chain/step_list_run.hpp"
#include "banz/core/decoder/decoder_joins.hpp"
#include "banz/core/decoder/decoder_matrix_attn.hpp"
#include "banz/launch_port.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace banz::core::decoder {

// What a rank needs to run its steps as chains; the caller binds it to a card (bind_direct_scal_card,
// bind_sum_chain_card) or, in a host test, to simulated parts.
struct ChainLink {
    chain::StepListMode         mode = chain::StepListMode::kOff;
    chain::ChainBackend         backend{};
    chain::SumChainCard         card{};    // unused at one rank
    chain::SumChainReduceKernel reduce{};  // unused at one rank
    HostEcbArena                arena;     // holds the images of the step sizes in use
    chain::ChainQueue           queue;
    uint32_t                    sums_per_chain = 0u;  // 0: as many as the ring and the credits allow
    double                      timeout_ms     = 5000.0;
    // Whether every rank says yes; asked once a step size. Unset: this rank alone decides.
    std::function<bool(bool mine)> all_agree;
};

// Which tensors of a kernel's launches are written, by the kernel's address; a kernel that is not here is unknown.
using KernelWrites = std::map<uint64_t, std::vector<bool>>;

// BANZ_CORE_DECODER_STEP_LEVELS=1: launches of a step that share no memory run side by side (core/chain/step_levels.hpp),
// off by default. The launches and their results stay the same.
bool step_levels_asked() noexcept;

// How a step is recorded, beside its launches; the defaults record what the executor launches, one after the other.
struct RecordHow {
    MatrixCut    cut{};     // decoder_joins.hpp
    bool         levels = false;
    KernelWrites writes{};  // read with levels only
    // Asked for every launch before it is kept, and may change it; false leaves it out (core/player). Unset: none.
    std::function<bool(ge::ChainOpSpec& op)> edit{};
};

// A port that launches nothing and keeps what it is asked to launch, in order, with the sums between.
class StepRecorder final : public LaunchPort {
public:
    explicit StepRecorder(const LaunchPort& card, RecordHow how = {}) : card_(card), how_(std::move(how)) { pieces_.emplace_back(); }

    struct Sum {
        uint64_t va = 0u, values = 0u;
    };
    bool sum(uint64_t va, uint64_t values, std::string* err);  // the form of SumOverRanks

    // Launches whose matrix templates outlive the build; those of a group stay side by side.
    void keep_groups(const LaunchGroups& groups);

    const std::vector<Sum>& sums() const noexcept { return sums_; }
    uint32_t                pieces() const noexcept { return cut_pieces_; }  // launches of cut matrix products
    uint32_t                groups() const noexcept;                         // of all pieces
    const std::vector<chain::StepListPiece>& recorded() const noexcept { return pieces_; }  // before take
    // The step as pieces, each sum at the point of its buffer in `points`. False: more than two buffers are summed.
    bool take(std::vector<chain::StepListPiece>& pieces, std::vector<uint64_t>& points, std::string* err);

    bool               is_open() const noexcept override { return card_.is_open(); }
    bool               poisoned() const noexcept override { return card_.poisoned(); }
    void               set_abort(ge::AbortCoordinator*, uint64_t) noexcept override {}
    uint64_t           kernel_epoch() const noexcept override { return card_.kernel_epoch(); }
    bool               has_qman_chain_sync() const noexcept override { return false; }
    ge::TpcBinningInfo tpc_binning() const noexcept override { return card_.tpc_binning(); }
    uint32_t           chain_num_tpc() const noexcept override { return card_.chain_num_tpc(); }
    bool prepare_chain(const std::vector<ge::ChainOpSpec>&, ge::PreparedChain&, const ge::ChainBuildOptions&,
                       std::string* err) override { return no(err); }
    bool launch_chain_sync(const ge::PreparedChain&, ge::LaunchTimingUs*, std::string* err) override { return no(err); }
    void free_prepared_chain(ge::PreparedChain&) noexcept override {}
    std::shared_ptr<ge::ChainHome> chain_home() const noexcept override { return nullptr; }
    bool has_async_chain() const noexcept override { return false; }
    bool launch_chain_async(const ge::PreparedChain&, std::string* err) override { return no(err); }
    bool wait_chain(std::string*) override { return true; }
    bool prepare_tpc_launch(const ge::TpcLaunchParams&, ge::PreparedLaunch&, std::string* err, bool) override {
        return no(err);
    }
    bool prepare_mme_launch(const ge::MmeDescriptorTemplate&, uint64_t, uint64_t, uint64_t, ge::PreparedLaunch&,
                            std::string* err) override { return no(err); }
    bool launch_prepared_sync(const ge::PreparedLaunch&, ge::LaunchTimingUs*, std::string* err, uint64_t) override {
        return no(err);
    }
    void free_prepared_launch(ge::PreparedLaunch&) noexcept override {}
    bool launch_tpc_sync(const ge::TpcLaunchParams& params, ge::LaunchTimingUs*, std::string* err) override;
    bool launch_mme_sync(const ge::MmeDescriptorTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c,
                         ge::LaunchTimingUs*, std::string* err) override;
    bool memcpy_h2d(uint64_t, uint64_t, uint64_t, double*, std::string* err) override { return no(err); }

private:
    static bool no(std::string* err);
    void        keep(ge::ChainOpSpec op);
    chain::StepListOp listed(const ge::ChainOpSpec& op) const;
    bool        keep_cut(const ge::MmeShapeKey& key, uint64_t a, uint64_t b, uint64_t c, std::string* err);
    const ge::MmeDescriptorTemplate* cut_template(const ge::MmeShapeKey& key, std::string* err);

    const LaunchPort&                      card_;
    std::vector<chain::StepListPiece>      pieces_;
    std::vector<Sum>                       sums_;
    std::deque<ge::MmeDescriptorTemplate>  templates_;  // the ops point into it
    const RecordHow                        how_;
    std::map<ge::MmeShapeKey, const ge::MmeDescriptorTemplate*> cut_templates_;  // in templates_, one a shape
    uint32_t                               cut_pieces_ = 0u;
};

// How a recorded step becomes chains; the defaults are those of a serving step.
struct ChainForm {
    chain::StepListOrder order  = chain::StepListOrder::kBarrier;  // taken instead of the link's when `own_order`
    bool                 own_order = false;
    uint32_t             submit = 0u;     // launches a submit holds; 0: the usual number
    bool                 whole  = false;  // whole packets even with BANZ_CHAIN_DELTA_COMPACTION
    bool                 b2b    = false;  // no barrier between matrix jobs of disjoint memory
    bool                 rotate = true;   // single boxes of a group on different cores
    // Lays the recorded pieces into chains of at most so many launches itself (core/player/step_rules.hpp). Unset: the
    // core's step list does.
    std::function<bool(const std::vector<chain::StepListPiece>& pieces, uint32_t launches, std::vector<chain::StepListChain>& out, std::string* err)> lay{};
};

// The chains of one step size.
class StepChains {
public:
    // Compiles and stages what `rec` recorded. `rows` is the step's row count, `world` the ranks.
    bool build(StepRecorder& rec, ChainLink& link, uint32_t world, uint32_t rows, std::string* err, const ChainForm& form = {});
    // Forgets the chains and gives their images in card memory back; those in the arena go with the arena.
    void drop(const ChainLink& link) noexcept;
    // One step: a submit a chain, then one wait. A failure aborts the ranks' collective.
    bool run(ChainLink& link, std::string* err);

    uint32_t chains() const noexcept { return static_cast<uint32_t>(staged_.size()); }
    uint32_t launches() const noexcept { return launches_; }
    uint32_t sums() const noexcept { return sums_; }
    uint32_t groups() const noexcept { return groups_; }  // each waits for all launches before it (barrier order)

private:
    uint32_t                           groups_ = 0u;
    std::vector<chain::StepListStaged> staged_;
    uint32_t                           launches_ = 0u, sums_ = 0u;
};

}  // namespace banz::core::decoder
