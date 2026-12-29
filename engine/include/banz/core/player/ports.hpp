// SPDX-License-Identifier: Apache-2.0
// Two ports of the step player (core, any model). HoldingPort stands between an engine and its card and keeps the launch
// list of every chain the engine prepares, so that each can be played alone (chain_bench.hpp). IdlePort is no card: chains
// are compiled by the engine's own compiler, a launch does nothing and leaves nothing.
#pragma once

#include "banz/launch_port.hpp"

#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace banz::core::player {

// A chain as its engine asked for it. The launches point into `templates`: one object, never copied.
struct HeldChain {
    HeldChain() = default;
    HeldChain(const HeldChain&)            = delete;
    HeldChain& operator=(const HeldChain&) = delete;

    std::vector<ge::ChainOpSpec>          ops;
    std::deque<ge::MmeDescriptorTemplate> templates;
    ge::ChainBuildOptions                 opts{};
    uint32_t                              times = 1u;  // chains of the same form the engine prepared
    std::string                           refused;     // why it cannot be played alone, empty when it can
};

class HoldingPort final : public LaunchPort {
public:
    explicit HoldingPort(LaunchPort& card) : card_(card) {}

    // The chains by form (kernels, grids, boxes, matrix shapes), in the order they first came.
    const std::vector<std::unique_ptr<HeldChain>>& chains() const noexcept { return chains_; }
    uint32_t singles() const noexcept { return singles_; }  // launches asked for outside a chain

    bool               is_open() const noexcept override { return card_.is_open(); }
    bool               poisoned() const noexcept override { return card_.poisoned(); }
    void               set_abort(ge::AbortCoordinator* c, uint64_t epoch) noexcept override { card_.set_abort(c, epoch); }
    uint64_t           kernel_epoch() const noexcept override { return card_.kernel_epoch(); }
    bool               has_qman_chain_sync() const noexcept override { return card_.has_qman_chain_sync(); }
    ge::TpcBinningInfo tpc_binning() const noexcept override { return card_.tpc_binning(); }
    uint32_t           chain_num_tpc() const noexcept override { return card_.chain_num_tpc(); }
    core::ChainPoolBudget*         chain_pool_budget() const noexcept override { return card_.chain_pool_budget(); }
    std::shared_ptr<ge::ChainHome> chain_home() const noexcept override { return card_.chain_home(); }

    bool prepare_chain(const std::vector<ge::ChainOpSpec>& ops, ge::PreparedChain& out, const ge::ChainBuildOptions& opts,
                       std::string* err) override {
        hold(ops, opts);
        return card_.prepare_chain(ops, out, opts, err);
    }
    bool launch_temp_chain_sync(const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& opts,
                                std::string* err) override {
        hold(ops, opts);
        return card_.launch_temp_chain_sync(ops, opts, err);
    }
    bool launch_chain_sync(const ge::PreparedChain& c, ge::LaunchTimingUs* t, std::string* err) override {
        return card_.launch_chain_sync(c, t, err);
    }
    void free_prepared_chain(ge::PreparedChain& c) noexcept override { card_.free_prepared_chain(c); }
    bool has_async_chain() const noexcept override { return card_.has_async_chain(); }
    bool launch_chain_async(const ge::PreparedChain& c, std::string* err) override { return card_.launch_chain_async(c, err); }
    bool wait_chain(std::string* err) override { return card_.wait_chain(err); }

    bool prepare_tpc_launch(const ge::TpcLaunchParams& p, ge::PreparedLaunch& out, std::string* err, bool icache) override {
        return card_.prepare_tpc_launch(p, out, err, icache);
    }
    bool prepare_mme_launch(const ge::MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c, ge::PreparedLaunch& out,
                            std::string* err) override {
        return card_.prepare_mme_launch(t, a, b, c, out, err);
    }
    bool launch_prepared_sync(const ge::PreparedLaunch& l, ge::LaunchTimingUs* t, std::string* err, uint64_t hash) override {
        return ++singles_, card_.launch_prepared_sync(l, t, err, hash);
    }
    void free_prepared_launch(ge::PreparedLaunch& l) noexcept override { card_.free_prepared_launch(l); }
    bool launch_tpc_sync(const ge::TpcLaunchParams& p, ge::LaunchTimingUs* t, std::string* err) override {
        return ++singles_, card_.launch_tpc_sync(p, t, err);
    }
    bool launch_mme_sync(const ge::MmeDescriptorTemplate& m, uint64_t a, uint64_t b, uint64_t c, ge::LaunchTimingUs* t,
                         std::string* err) override {
        return ++singles_, card_.launch_mme_sync(m, a, b, c, t, err);
    }
    bool memcpy_h2d(uint64_t dst, uint64_t src, uint64_t bytes, double* us, std::string* err) override {
        return card_.memcpy_h2d(dst, src, bytes, us, err);
    }

private:
    void hold(const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& opts);

    LaunchPort&                             card_;
    std::vector<std::unique_ptr<HeldChain>> chains_;
    std::map<std::string, HeldChain*>       forms_;
    uint32_t                                singles_ = 0u;
};

class IdlePort final : public LaunchPort {
public:
    static ge::ChainSyncConfig sync();  // the sync objects a chain is compiled for with no card

    bool               is_open() const noexcept override { return true; }
    bool               poisoned() const noexcept override { return false; }
    void               set_abort(ge::AbortCoordinator*, uint64_t) noexcept override {}
    uint64_t           kernel_epoch() const noexcept override { return 1u; }
    bool               has_qman_chain_sync() const noexcept override { return true; }
    ge::TpcBinningInfo tpc_binning() const noexcept override { return ge::TpcBinningInfo{}; }
    uint32_t           chain_num_tpc() const noexcept override { return 24u; }
    std::shared_ptr<ge::ChainHome> chain_home() const noexcept override { return home_; }

    bool prepare_chain(const std::vector<ge::ChainOpSpec>& ops, ge::PreparedChain& out, const ge::ChainBuildOptions& opts,
                       std::string* err) override;
    bool launch_chain_sync(const ge::PreparedChain&, ge::LaunchTimingUs*, std::string*) override { return true; }
    void free_prepared_chain(ge::PreparedChain& c) noexcept override { c = ge::PreparedChain{}; }
    bool has_async_chain() const noexcept override { return false; }
    bool launch_chain_async(const ge::PreparedChain&, std::string*) override { return true; }
    bool wait_chain(std::string*) override { return true; }
    bool prepare_tpc_launch(const ge::TpcLaunchParams&, ge::PreparedLaunch& out, std::string*, bool) override { return image(out); }
    bool prepare_mme_launch(const ge::MmeDescriptorTemplate&, uint64_t, uint64_t, uint64_t, ge::PreparedLaunch& out,
                            std::string*) override { return image(out); }
    bool launch_prepared_sync(const ge::PreparedLaunch&, ge::LaunchTimingUs*, std::string*, uint64_t) override { return true; }
    void free_prepared_launch(ge::PreparedLaunch& l) noexcept override { l = ge::PreparedLaunch{}; }
    bool launch_tpc_sync(const ge::TpcLaunchParams&, ge::LaunchTimingUs*, std::string*) override { return true; }
    bool launch_mme_sync(const ge::MmeDescriptorTemplate&, uint64_t, uint64_t, uint64_t, ge::LaunchTimingUs*, std::string*) override {
        return true;
    }
    bool memcpy_h2d(uint64_t, uint64_t, uint64_t, double*, std::string*) override { return true; }

private:
    struct Home final : ge::ChainHome {
        void free_chain(ge::PreparedChain& c) noexcept override { c = ge::PreparedChain{}; }
    };
    bool image(ge::PreparedLaunch& out);

    std::shared_ptr<Home> home_ = std::make_shared<Home>();
    uint64_t              next_ = 1ull << 38u;
};

}  // namespace banz::core::player
