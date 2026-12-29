// A chain an engine builds itself, run through StepExecutor (core, any model). The engine hands over its final op
// list and build options at the one place it compiles a chain; ChainRoute holds them in a whole step part
// (PartClaim::whole_step, ChainPart::chain_options), StepExecutor plans the step over a graph from the spec, takes the
// part's ops as the whole step, signs and prepares the chain, and the route's port compiles it with the engine's own
// compile (ChainStageFn) and checks the chain handed over at launch is the one it compiled. The engine still patches
// and launches its image. The graph is a vessel planned on the engine's rank and card count: the rank's chain comes
// from its engine. The route says on stderr that it is on (spec, model, cards) and, once a bucket's chains are built,
// how many went through it, so a card log proves the route ran.
// Header only.
#pragma once

#include "banz/core/parts_registry.hpp"
#include "banz/launch_port.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core {

// Compiles `ops` with `opts` into the engine's own image.
using ChainStageFn =
    std::function<bool(const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions& opts, std::string* err)>;

inline bool chain_route_fail(std::string* err, std::string why) {
    if (err != nullptr) *err = std::move(why);
    return false;
}

// The whole step part: the op list and build options the engine hands over for the chain being built.
class HeldChainPart final : public ChainPart {
public:
    HeldChainPart(std::string name, uint32_t max_rows) : name_(std::move(name)), max_rows_(max_rows) {}

    void hold(const std::vector<::ge::ChainOpSpec>* ops, const ::ge::ChainBuildOptions* opts) noexcept {
        ops_  = ops;
        opts_ = opts;
    }

    std::string_view name() const override { return name_; }
    PartBounds       bounds() const override {
        PartBounds b{};
        b.max_rows           = max_rows_;  // every layout: the held ops are the rank's own
        b.exact_vs_reference = true;
        return b;
    }
    Refusal refuse(const StepShape&) const override {
        if (ops_ == nullptr || opts_ == nullptr) return {name_ + ": no chain held"};
        return ops_->empty() ? Refusal{name_ + ": the held chain has no ops"} : Refusal{};
    }
    bool build(const StepShape&, std::vector<::ge::ChainOpSpec>& out, std::string* err) override {
        if (ops_ == nullptr) return chain_route_fail(err, name_ + ": no chain held");
        out.insert(out.end(), ops_->begin(), ops_->end());
        return true;
    }
    bool chain_options(::ge::ChainBuildOptions& opts) const override {
        if (opts_ == nullptr) return false;
        opts = *opts_;
        return true;
    }

private:
    std::string                           name_;
    uint32_t                              max_rows_ = 0u;
    const std::vector<::ge::ChainOpSpec>* ops_      = nullptr;
    const ::ge::ChainBuildOptions*        opts_     = nullptr;
};

// The route's port: prepare_chain compiles through the stage function and marks the chain, launch_chain_sync takes
// back that chain. A step through the route is the part's one chain, so every other launch is refused.
class ChainStagePort final : public LaunchPort {
public:
    explicit ChainStagePort(uint32_t num_tpc) : num_tpc_(num_tpc) {}

    void     set_stage(const ChainStageFn* stage) noexcept { stage_ = stage; staged_ = 0u; }
    uint64_t prepares() const noexcept { return prepares_; }
    uint64_t handoffs() const noexcept { return handoffs_; }
    const ::ge::ChainBuildOptions& last_options() const noexcept { return last_options_; }

    bool                 is_open() const noexcept override { return true; }
    bool                 poisoned() const noexcept override { return false; }
    void                 set_abort(::ge::AbortCoordinator*, uint64_t) noexcept override {}
    uint64_t             kernel_epoch() const noexcept override { return 1u; }
    bool                 has_qman_chain_sync() const noexcept override { return true; }
    ::ge::TpcBinningInfo tpc_binning() const noexcept override { return ::ge::TpcBinningInfo{}; }
    uint32_t             chain_num_tpc() const noexcept override { return num_tpc_; }

    bool prepare_chain(const std::vector<::ge::ChainOpSpec>& ops, ::ge::PreparedChain& out,
                       const ::ge::ChainBuildOptions& opts, std::string* err) override {
        if (stage_ == nullptr || !*stage_) return chain_route_fail(err, "ChainStagePort: no stage to compile into");
        if (!(*stage_)(ops, opts, err)) return false;
        ++prepares_;
        staged_            = kMark + prepares_;
        out                = ::ge::PreparedChain{};
        out.tpc_exec_dev_va = staged_;
        out.mme_exec_dev_va = staged_;
        last_options_      = opts;
        return true;
    }
    bool launch_chain_sync(const ::ge::PreparedChain& chain, ::ge::LaunchTimingUs*, std::string* err) override {
        if (staged_ == 0u || chain.tpc_exec_dev_va != staged_ || chain.mme_exec_dev_va != staged_) {
            return chain_route_fail(err, "ChainStagePort: the chain handed over is not the one compiled for it");
        }
        ++handoffs_;
        return true;
    }
    void free_prepared_chain(::ge::PreparedChain& chain) noexcept override { chain = ::ge::PreparedChain{}; }
    // Its chains are markers of the engine's own image, with nothing of a card's to give back: their home only clears
    // them, one home for every stage port, so a kept marker never goes back through this port.
    std::shared_ptr<::ge::ChainHome> chain_home() const noexcept override {
        static const std::shared_ptr<::ge::ChainHome> home = std::make_shared<MarkerHome>();
        return home;
    }
    bool has_async_chain() const noexcept override { return false; }
    bool launch_chain_async(const ::ge::PreparedChain&, std::string* err) override {
        return refused("launch_chain_async", err);
    }
    bool wait_chain(std::string*) override { return true; }

    bool prepare_tpc_launch(const ::ge::TpcLaunchParams&, ::ge::PreparedLaunch&, std::string* err, bool) override {
        return refused("prepare_tpc_launch", err);
    }
    bool prepare_mme_launch(const ::ge::MmeDescriptorTemplate&, uint64_t, uint64_t, uint64_t, ::ge::PreparedLaunch&,
                            std::string* err) override {
        return refused("prepare_mme_launch", err);
    }
    bool launch_prepared_sync(const ::ge::PreparedLaunch&, ::ge::LaunchTimingUs*, std::string* err,
                              uint64_t) override {
        return refused("launch_prepared_sync", err);
    }
    void free_prepared_launch(::ge::PreparedLaunch& launch) noexcept override { launch = ::ge::PreparedLaunch{}; }
    bool launch_tpc_sync(const ::ge::TpcLaunchParams&, ::ge::LaunchTimingUs*, std::string* err) override {
        return refused("launch_tpc_sync", err);
    }
    bool launch_mme_sync(const ::ge::MmeDescriptorTemplate&, uint64_t, uint64_t, uint64_t, ::ge::LaunchTimingUs*,
                         std::string* err) override {
        return refused("launch_mme_sync", err);
    }
    bool memcpy_h2d(uint64_t, uint64_t, uint64_t, double*, std::string* err) override {
        return refused("memcpy_h2d", err);
    }

private:
    static constexpr uint64_t kMark = 0x00C4A1F000000000ull;  // marks chains this port compiled

    struct MarkerHome final : ::ge::ChainHome {
        void free_chain(::ge::PreparedChain& chain) noexcept override { chain = ::ge::PreparedChain{}; }
    };

    static bool refused(const char* call, std::string* err) {
        return chain_route_fail(err, std::string("ChainStagePort: ") + call +
                                         " is not part of a held chain step (the step is the part's one chain)");
    }

    uint32_t                 num_tpc_  = 0u;
    const ChainStageFn*      stage_    = nullptr;
    uint64_t                 staged_   = 0u;
    uint64_t                 prepares_ = 0u;
    uint64_t                 handoffs_ = 0u;
    ::ge::ChainBuildOptions  last_options_{};
};

// What a route needs: the graph spec StepExecutor plans over, the engine's card count and rank (the spec's supported
// layouts), the part's name, the engine's largest bucket and its TPC count.
struct ChainRouteSetup {
    std::string spec_path;
    std::string part_name;
    uint32_t    world     = 1u;
    uint32_t    rank      = 0u;
    uint32_t    max_rows  = 0u;
    uint32_t    num_tpc   = 0u;
    uint64_t    sram_base = 0u;
};

class ChainRoute {
public:
    // The route over `setup`, nullptr with the reason (naming the spec) when the graph or the part do not take.
    static std::unique_ptr<ChainRoute> make(const ChainRouteSetup& setup, std::string* err) {
        std::unique_ptr<ChainRoute> route(new ChainRoute(setup));
        std::string                 why;
        if (setup.max_rows == 0u) {
            why = "max_rows is 0";
        } else if (route->compile_graph(setup, &why) && route->start_executor(setup, &why)) {
            std::fprintf(stderr, "[STEP_ROUTE] on: spec %s, model %s, cards %u, rank %u, part %s\n",
                         setup.spec_path.c_str(), route->model_id_.c_str(), setup.world, setup.rank,
                         setup.part_name.c_str());
            return route;
        }
        chain_route_fail(err, "chain route (" + setup.spec_path + "): " + why);
        return nullptr;
    }

    ChainRoute(const ChainRoute&)            = delete;
    ChainRoute& operator=(const ChainRoute&) = delete;

    // `ops` with `opts` through StepExecutor as one whole step, compiled by `stage`: false with the reason when the
    // step fails or does not hand back exactly the one chain.
    bool build(const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions& opts,
               const ChainStageFn& stage, std::string* err) {
        exec_->clear_prepared_cache();  // the engine keeps its image: every build prepares anew
        part_.hold(&ops, &opts);
        port_.set_stage(&stage);
        const uint64_t      before = port_.handoffs();
        const StepExecTrace t      = exec_->execute_live_step(request(), buffers());
        port_.set_stage(nullptr);
        part_.hold(nullptr, nullptr);
        if (!t.ok) {
            return chain_route_fail(err, "chain route: " + (t.errors.empty() ? std::string("step failed")
                                                                             : t.errors.front()));
        }
        if (const uint64_t handed = port_.handoffs() - before; handed != 1u) {
            return chain_route_fail(err, "chain route: the step handed over " + std::to_string(handed) +
                                             " chains, not the one held chain");
        }
        return true;
    }

    // The engine built every chain of the bucket of `rows` rows (its first step): one line with how many chains went
    // through the route since the last bucket.
    void bucket_built(uint32_t rows) {
        const uint64_t built = port_.prepares() - counted_;
        counted_             = port_.prepares();
        std::fprintf(stderr, "[STEP_ROUTE] bucket %u rows: %llu chains built through the route\n", rows,
                     static_cast<unsigned long long>(built));
    }

    uint64_t                       prepares() const noexcept { return port_.prepares(); }
    uint64_t                       handoffs() const noexcept { return port_.handoffs(); }
    const ::ge::ChainBuildOptions& last_options() const noexcept { return port_.last_options(); }

private:
    explicit ChainRoute(const ChainRouteSetup& setup)
        : sram_(setup.sram_base), part_(setup.part_name, setup.max_rows), port_(setup.num_tpc),
          max_rows_(setup.max_rows) {}

    bool compile_graph(const ChainRouteSetup& setup, std::string* why) {
        ::ge::ModelGraphSpec spec{};
        if (!::ge::ModelGraphSpec::load_file(setup.spec_path, spec, why)) return false;
        model_id_ = spec.model_id;
        ::ge::CompileOptions opts = ::ge::CompileOptions::for_cpu_dry_run(setup.world, setup.rank);
        opts.mode                 = ::ge::TurboMode::Tier1Synthetic2Layer;
        opts.batch_rows           = setup.max_rows;
        opts.plan_only            = true;  // every launch is the held chain's own
        ::ge::CompileVerificationReport rep{};
        if (!::ge::LayerGraph::compile(spec, opts, graph_, &rep) || !rep.ok) {
            return chain_route_fail(why, "graph compile: " +
                                             (rep.errors.empty() ? std::string("refused") : rep.errors.front()));
        }
        return true;
    }

    bool start_executor(const ChainRouteSetup& setup, std::string* why) {
        StepExecConfig cfg{};
        cfg.world_size            = setup.world;
        cfg.rank                  = setup.rank;
        cfg.use_prepared_launches = true;
        exec_ = std::make_unique<StepExecutor>(graph_, mme_, tpc_, sram_, cfg);
        exec_->set_launch_port(&port_);
        exec_->set_chained_launches(true);
        PartsSelection sel;
        sel.family = "chain_route";
        sel.layout = LayoutKey{LayoutKind::kTensor, setup.world};
        PartClaim whole;
        whole.whole_step = true;
        sel.parts        = {{std::string(part_.name()), &part_, whole}};
        return exec_->install_parts(sel, why);
    }

    StepRequest request() {
        StepRequest req{};
        req.step_id             = ++step_id_;
        req.decode_rows         = max_rows_;
        req.max_concurrent_seqs = 1u;
        return req;
    }

    // The whole plan is the part's: no record reads a buffer, but the pre-flight wants the activation VAs set.
    static LiveStepBuffers buffers() {
        LiveStepBuffers b{};
        b.act_in_va  = kHeldVa;
        b.act_out_va = kHeldVa;
        return b;
    }

    static constexpr uint64_t kHeldVa = 0x0000000000001000ull;

    ::ge::LayerGraph              graph_;
    ::ge::MmeDescriptorCache      mme_;
    ::ge::TpcKernelRegistry       tpc_;
    ::ge::SramArena               sram_;
    HeldChainPart                 part_;
    ChainStagePort                port_;
    uint32_t                      max_rows_ = 0u;
    std::unique_ptr<StepExecutor> exec_;
    uint64_t                      step_id_  = 0u;
    uint64_t                      counted_  = 0u;  // chains prepared up to the last bucket line
    std::string                   model_id_;       // the spec's model_id, for the start line
};

}  // namespace banz::core
