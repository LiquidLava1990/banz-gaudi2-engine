// Step 8 (core/WP3_RESULT.md:147): the Qwen4 8 row writing step through StepExecutor. With a step_route_spec the
// engine hands each bucket's chain (WP4's decode part at the step's own width, and the Qwen4 build options) to the
// core chain route (engine/include/banz/core/chain_route.hpp), whose whole step part stands in for the plan, and
// stages the chain it prepares.
// Host only, on the CPU mock backend with the synthetic banks of the direct decode test:
//   Off by default: no spec, no route (BANZ_QWEN4_STEP_ROUTE unset).
//   Byte equal: the 8 row steps (8 chats at a short and a long context, one chat drafting 8 fused) stage the same
//       TPC and MME images through the route as without it, every chain the route prepares handed to the engine.
//   Refusal: a spec that does not load stops init naming it.
//   Both switches on (BANZ_QWEN4_STEP_ROUTE and BANZ_CHAIN_POOL_BUDGET=1): the route's own chains are markers of its
//       stage port, which carries no chain pool budget and allocates nothing in host_shared (the image is staged in
//       the engine's Host-ECB arena, whose slabs the card's budget reads from SCAL), and the steps stage the same
//       bytes as with both off.
//   Said: the route names its spec, model and cards when it starts, and once a bucket's chains are built (its first
//       step) how many went through it, so a card log proves the route ran.
// The 76 case reference (test_qwen4_parts_chain_hash) runs again in CTest with the route on (BANZ_QWEN4_STEP_ROUTE).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define main qwen4_direct_decode_test_main
#include "test_qwen4_direct_decode.cpp"
#undef main
#pragma GCC diagnostic pop

#include "banz/core/chain_route.hpp"

#include <cstdio>
#include <functional>
#include <type_traits>
#include <utility>

#include <unistd.h>

namespace {

// One route for every model: the Qwen4 engine runs its chains through the core chain route, as DeepSeek's direct
// decode does (engine/include/banz/core/chain_route.hpp); no route of its own.
static_assert(std::is_same_v<decltype(std::declval<const Qwen4DirectDecodeEngine&>().step_route()),
                             const banz::core::ChainRoute*>,
              "the Qwen4 step route is the core chain route");

struct Staged {
    bool                 ok = false;
    std::string          error;
    std::vector<uint8_t> tpc;
    std::vector<uint8_t> mme;
    uint32_t             ops      = 0u;
    bool                 routed   = false;
    uint64_t             prepares = 0u;
    uint64_t             handoffs = 0u;
    ge::ChainBuildOptions options{};  // what the route staged with (the CPU mock's images do not show them)
};

// The Qwen4 chain options (compile_and_stage_chain) that StepExecutor's own never set.
bool qwen4_options(const ge::ChainBuildOptions& o) {
    return o.use_tpc_auto_signal && o.enable_shadow_preload && o.omit_mme_qman_delay && o.in_chain_sob_reset &&
           o.enable_tpc_shadow_preload_fix && o.enable_mme_hw_autosignal && o.enable_qman_compaction &&
           !o.enable_qman_delta_compaction;
}

struct RouteCase {
    std::string                                                   name;
    uint32_t                                                      bucket = 8u;
    bool                                                          fused  = false;
    std::function<Qwen4StepRequest(const SyntheticFusedSpecFixture&)> make;
};

Qwen4DirectConfig route_config(bool fused, const std::string& spec) {
    Qwen4DirectConfig cfg{};
    cfg.enabled               = true;
    cfg.max_rows              = 16u;
    cfg.use_hc_pre_mix_t1_fp8 = true;
    cfg.use_qsa_sparse_idx    = true;
    cfg.fused_spec            = fused;
    cfg.step_route_spec       = spec;
    return cfg;
}

// 8 chats, one token each, at `context`.
Qwen4StepRequest eight_chats(const SyntheticFusedSpecFixture& fx, uint32_t context) {
    Qwen4StepRequest req{};
    req.bucket_rows         = 8u;
    req.active_rows         = 8u;
    req.tokens_per_sequence = 1u;
    req.seq_len             = context;
    req.kv_pos              = context - 1u;
    req.has_initial_state   = true;
    req.slot_ids_va         = fx.ws.slot_ids_va;
    req.qsa_k_sparse        = context > 2048u ? fx.dims.qsa_idx_topk : 0u;
    return req;
}

std::vector<RouteCase> eight_row_cases() {
    return {{"plain c8 ctx512", 8u, false, [](const SyntheticFusedSpecFixture& fx) { return eight_chats(fx, 512u); }},
            {"plain c8 ctx40000", 8u, false,
             [](const SyntheticFusedSpecFixture& fx) { return eight_chats(fx, 40000u); }},
            {"fused c1x8 slot3 ctx40000", 8u, true, [](const SyntheticFusedSpecFixture& fx) {
                 return fx.make_fused_req(8u, 3u, 40000u, fx.dims.qsa_idx_topk, true, false, false, true);
             }}};
}

void copy_images(const Qwen4DirectDecodeEngine& engine, const Qwen4StepRequest& req, Staged& out) {
    const Qwen4DirectBucketState* bs = engine.bucket_state(req.chain_key());
    if (bs == nullptr || !bs->full_chain.valid) {
        out.error = "no staged chain";
        return;
    }
    const PatchedHostEcbChain& ch = bs->full_chain;
    out.tpc.assign(ch.tpc_host_ptr, ch.tpc_host_ptr + ch.tpc_bytes());
    out.mme.assign(ch.mme_host_ptr, ch.mme_host_ptr + ch.mme_bytes());
    out.ops = ch.op_count;
    out.ok  = true;
}

// One engine for the case (a fresh arena, as at a runner start), one step, the images it staged.
Staged stage(const SyntheticFusedSpecFixture& fx, const RouteCase& c, const std::string& spec) {
    Staged                                     out;
    std::unordered_map<uint32_t, Qwen4MmeBank> banks{{c.bucket, fx.make_mme(c.bucket, false)}};
    const Qwen4DirectBackend                   backend = Qwen4DirectBackend::make_cpu_mock();
    Qwen4DirectDecodeEngine                    engine;
    if (!engine.init(route_config(c.fused, spec), fx.dims, backend, fx.kb, banks, fx.layers, fx.ws, {c.bucket},
                     &out.error)) {
        return out;
    }
    const Qwen4StepRequest req = c.make(fx);
    if (!engine.try_step(req, nullptr, &out.error)) {
        return out;
    }
    copy_images(engine, req, out);
    if (const auto* route = engine.step_route(); route != nullptr) {
        out.routed   = true;
        out.prepares = route->prepares();
        out.handoffs = route->handoffs();
        out.options  = route->last_options();
    }
    return out;
}

void check_off_by_default(const SyntheticFusedSpecFixture& fx) {
    CHECK(std::getenv("BANZ_QWEN4_STEP_ROUTE") != nullptr || Qwen4DirectConfig{}.step_route_spec.empty(),
          "with BANZ_QWEN4_STEP_ROUTE unset the config asks for no route");
    const Staged off = stage(fx, eight_row_cases().front(), "");
    CHECK(off.ok && !off.routed, ("no spec, no route: " + off.error).c_str());
}

void check_bytes_equal(const SyntheticFusedSpecFixture& fx, const std::string& spec) {
    for (const RouteCase& c : eight_row_cases()) {
        const Staged off = stage(fx, c, "");
        const Staged on  = stage(fx, c, spec);
        CHECK(off.ok && on.ok, (c.name + " stages with the route off and on: " + off.error + on.error).c_str());
        CHECK(on.routed && on.prepares >= 1u && on.prepares == on.handoffs,
              (c.name + ": every chain the route prepares is handed to the engine").c_str());
        CHECK(qwen4_options(on.options), (c.name + ": the chain compiles with the Qwen4 build options").c_str());
        CHECK(!on.tpc.empty() && on.tpc == off.tpc && on.mme == off.mme && on.ops == off.ops,
              (c.name + ": the route stages the same TPC and MME image bytes").c_str());
    }
}

// Both switches on: the route's chains hold no host_shared bytes of their own, and the images are unchanged.
void check_with_chain_pool_budget(const SyntheticFusedSpecFixture& fx, const std::string& spec) {
    banz::core::ChainStagePort port(24u);
    ge::PreparedChain                chain{};
    chain.tpc_exec_dev_va = 1u;
    port.free_prepared_chain(chain);
    CHECK(port.chain_pool_budget() == nullptr && chain.tpc_exec_dev_va == 0u,
          "the route's stage port carries no chain pool budget and frees no pool memory (its chains are markers)");
    ::setenv("BANZ_CHAIN_POOL_BUDGET", "1", 1);
    for (const RouteCase& c : eight_row_cases()) {
        const Staged off = stage(fx, c, "");
        const Staged on  = stage(fx, c, spec);
        CHECK(off.ok && on.ok && on.routed && on.prepares == on.handoffs && !on.tpc.empty() && on.tpc == off.tpc &&
                  on.mme == off.mme && on.ops == off.ops,
              (c.name + ": with the chain pool budget on, the route stages the same bytes: " + off.error + on.error)
                  .c_str());
    }
    ::unsetenv("BANZ_CHAIN_POOL_BUDGET");
}

void check_bad_spec(const SyntheticFusedSpecFixture& fx) {
    const std::string missing = "/nonexistent/qwen4_step_route.json";
    const Staged      bad     = stage(fx, eight_row_cases().front(), missing);
    CHECK(!bad.ok && bad.error.find(missing) != std::string::npos,
          ("a spec that does not load stops init naming it: " + bad.error).c_str());
}

// What `fn` wrote to stderr.
std::string stderr_of(const std::function<void()>& fn) {
    std::fflush(stderr);
    FILE*     tmp   = std::tmpfile();
    const int saved = ::dup(2);
    if (tmp == nullptr || saved < 0) return "no stderr capture";
    ::dup2(::fileno(tmp), 2);
    fn();
    std::fflush(stderr);
    ::dup2(saved, 2);
    ::close(saved);
    std::rewind(tmp);
    std::string out;
    char        buf[4096];
    for (size_t n = 0u; (n = std::fread(buf, 1u, sizeof(buf), tmp)) > 0u;) out.append(buf, n);
    std::fclose(tmp);
    return out;
}

void check_route_lines(const SyntheticFusedSpecFixture& fx, const std::string& spec) {
    Staged            on;
    const std::string said  = stderr_of([&] { on = stage(fx, eight_row_cases().front(), spec); });
    const std::string start = "[STEP_ROUTE] on: spec " + spec + ", model qwen4-35b-a3b, cards 1, rank 0";
    CHECK(on.ok && on.routed, ("the route stages: " + on.error).c_str());
    CHECK(said.find(start) != std::string::npos, ("the route names its spec, model and cards at start: " + said).c_str());
    CHECK(said.find("[STEP_ROUTE] bucket 8 rows: 1 chains built through the route") != std::string::npos,
          ("the route says how many chains the bucket's first step built: " + said).c_str());
    const std::string off = stderr_of([&] { (void)stage(fx, eight_row_cases().front(), ""); });
    CHECK(off.find("[STEP_ROUTE]") == std::string::npos, ("no route, no route line: " + off).c_str());
}

// RUN_TEST for checks that take arguments: one pass when `fn` adds no failure (CHECK returns at the first).
void run(const char* name, const std::function<void()>& fn) {
    const int before = g_failed;
    fn();
    if (g_failed == before) {
        ++g_passed;
        std::printf("PASS: %s\n", name);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_qwen4_step_route REPO_ROOT\n");
        return 2;
    }
    const std::string               spec = std::string(argv[1]) + "/models/qwen4_35b_a3b.json";
    const SyntheticFusedSpecFixture fx(false);
    run("off by default", [&] { check_off_by_default(fx); });
    run("8 row steps byte equal through the route", [&] { check_bytes_equal(fx, spec); });
    run("a bad spec stops init", [&] { check_bad_spec(fx); });
    run("both switches on: route chains outside the pool, same bytes", [&] { check_with_chain_pool_budget(fx, spec); });
    run("the route says it is on and what each bucket built", [&] { check_route_lines(fx, spec); });
    std::printf("\ntest_qwen4_step_route: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 && g_passed == 5 ? 0 : 1;
}
