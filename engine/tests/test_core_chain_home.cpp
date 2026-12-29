// CTest core_chain_home: a kept chain goes back to a home, never through a raw pointer to the port that prepared it
// (core round 14b, after the chain home of 14a). Usage: test_core_chain_home <repo root>.
//   The route's stage port (core/chain_route.hpp) hands out a home. Its chains are markers of the engine's own image,
//       so the home only clears them and needs no port: it still clears one after the port is gone.
//   A route's kept chain dropped after its port is gone touches nothing: in a child process the stage port is
//       destroyed and its bytes overwritten before the executor drops the chain it kept; a call through the old port
//       pointer would crash the child.
#include "banz/core/chain_route.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint32_t kRows = 8u;
constexpr uint32_t kTpc  = 24u;

// A marker chain as the stage port hands one out.
ge::PreparedChain marker_chain() {
    ge::PreparedChain ch{};
    ch.op_count        = 1u;
    ch.tpc_exec_dev_va = 0x00C4A1F000000001ull;
    ch.mme_exec_dev_va = ch.tpc_exec_dev_va;
    ch.tpc_image_bytes = 256u;
    return ch;
}

// How a child process ended, for a check line.
std::string child_end(bool waited, int status) {
    if (!waited) return "no child";
    if (WIFSIGNALED(status)) return "signal " + std::to_string(WTERMSIG(status));
    return "exit " + std::to_string(WEXITSTATUS(status));
}

// The route's executor as ChainRoute builds it (the spec's graph on the CPU, the held whole step part), over a stage
// port the caller owns, so a test can end the port first.
struct RouteRig {
    ge::LayerGraph                      graph;
    ge::MmeDescriptorCache              mme;
    ge::TpcKernelRegistry               tpc;
    ge::SramArena                       sram{0u};
    banz::core::HeldChainPart           part{"chain_home.held", kRows};
    std::unique_ptr<banz::StepExecutor> exec;
    std::string                         err;

    bool start(const std::string& spec_path, banz::LaunchPort& port) {
        ge::ModelGraphSpec spec{};
        if (!ge::ModelGraphSpec::load_file(spec_path, spec, &err)) return false;
        ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(1u, 0u);
        opts.mode               = ge::TurboMode::Tier1Synthetic2Layer;
        opts.batch_rows         = kRows;
        opts.plan_only          = true;  // every launch is the held chain's own, as in core/chain_route.hpp
        ge::CompileVerificationReport rep{};
        if (!ge::LayerGraph::compile(spec, opts, graph, &rep) || !rep.ok) {
            err = "graph compile refused";
            return false;
        }
        banz::StepExecConfig cfg{};
        cfg.use_prepared_launches = true;
        exec = std::make_unique<banz::StepExecutor>(graph, mme, tpc, sram, cfg);
        exec->set_launch_port(&port);
        exec->set_chained_launches(true);
        banz::core::PartsSelection sel;
        sel.family = "chain_route";
        sel.layout = banz::core::LayoutKey{banz::core::LayoutKind::kTensor, 1u};
        banz::core::PartClaim whole;
        whole.whole_step = true;
        sel.parts        = {{std::string(part.name()), &part, whole}};
        return exec->install_parts(sel, &err);
    }

    // One held step of a one op chain staged through `port`, as ChainRoute::build runs it: the executor keeps the
    // marker chain the port handed over.
    bool held_step(banz::core::ChainStagePort& port) {
        ge::ChainOpSpec op{};
        op.tpc.kernel_text_hbm_va = 0x2000u;
        const std::vector<ge::ChainOpSpec> ops(1u, op);
        const ge::ChainBuildOptions        opts{};
        const banz::core::ChainStageFn     stage = [](const std::vector<ge::ChainOpSpec>&,
                                                  const ge::ChainBuildOptions&, std::string*) { return true; };
        part.hold(&ops, &opts);
        port.set_stage(&stage);
        banz::StepRequest req{};
        req.step_id             = 1u;
        req.decode_rows         = kRows;
        req.max_concurrent_seqs = 1u;
        banz::LiveStepBuffers bufs{};
        bufs.act_in_va            = 0x1000u;
        bufs.act_out_va           = 0x1000u;
        const banz::StepExecTrace t = exec->execute_live_step(req, bufs);
        port.set_stage(nullptr);
        part.hold(nullptr, nullptr);
        if (!t.ok) err = t.errors.empty() ? std::string("step failed") : t.errors.front();
        return t.ok && port.handoffs() == 1u;
    }
};

// The route's stage port hands out a home that clears its marker chains, and still does once the port is gone.
void check_stage_port_home() {
    std::shared_ptr<ge::ChainHome> home;
    {
        banz::core::ChainStagePort port(kTpc);
        home = port.chain_home();
    }
    ge::PreparedChain ch = marker_chain();
    if (home != nullptr) home->free_chain(ch);
    check(home != nullptr && !ch.valid() && ch.tpc_exec_dev_va == 0u,
          "the route's stage port hands out a home that clears its marker chains with the port gone");
}

// The child of check_route_chain_port_gone: 0 when the executor dropped its kept chain with the port gone, 3 or 4
// when the route did not keep one.
int route_child(const std::string& spec_path) {
    alignas(banz::core::ChainStagePort) unsigned char room[sizeof(banz::core::ChainStagePort)];
    auto*    port = new (room) banz::core::ChainStagePort(kTpc);
    RouteRig rig;
    if (!rig.start(spec_path, *port) || !rig.held_step(*port)) {
        std::fprintf(stderr, "route child: %s\n", rig.err.c_str());
        return 3;
    }
    if (rig.exec->kept_chain_count() != 1u) return 4;
    port->~ChainStagePort();
    std::memset(room, 0xA5, sizeof(room));
    rig.exec.reset();
    return 0;
}

// A route's kept chain dropped after its port is gone: the port is destroyed and its bytes overwritten, then the
// executor drops the chain (a call through the old port pointer crashes the child). Forked before any executor exists
// here; then the same route with the port in place, so the child's scene is known to keep a chain.
void check_route_chain_port_gone(const std::string& spec_path) {
    std::fflush(stdout);
    std::fflush(stderr);
    const pid_t pid = ::fork();
    if (pid == 0) ::_exit(route_child(spec_path));
    int        status = 0;
    const bool waited = pid > 0 && ::waitpid(pid, &status, 0) == pid;
    check(waited && WIFEXITED(status) && WEXITSTATUS(status) == 0,
          "a route's kept chain dropped after its port is gone touches nothing (" + child_end(waited, status) + ")");
    banz::core::ChainStagePort port(kTpc);
    RouteRig                   rig;
    const bool kept = rig.start(spec_path, port) && rig.held_step(port) && rig.exec->kept_chain_count() == 1u;
    check(kept, "a held route step keeps its one marker chain (" + rig.err + ")");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_core_chain_home <repo root>\n");
        return 2;
    }
    const std::string spec_path = std::string(argv[1]) + "/models/qwen4_35b_a3b.json";
    check_stage_port_home();
    check_route_chain_port_gone(spec_path);
    std::printf("test_core_chain_home: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
