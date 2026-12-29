// SPDX-License-Identifier: Apache-2.0
// CTest kv_card_budget: the chat memory of the compile HBM estimate (ge::CompileOptions::kv_card_bytes). Unset (0) it
// counts every sequence's whole room exactly as before; above 0 it counts those bytes, what a serve really maps on
// one card (a shared pool plus each slot's own rows), and nothing else of the estimate moves. ge::kv_mapped_fits
// judges the chat memory a card really took against the same estimate. Every spec given, every TP it lists. Then the
// DeepSeek V4.1 case that refused 262,144 tokens a chat with 16 places over the shared pool (RELEASE5_RESULT.md 4).
// Use: test_kv_card_budget REPO SPEC_JSON...
#include "banz/dsv41_driver.hpp"
#include "banz/layer_graph.hpp"
#include "banz_dsv41_serve.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace ck = banz::dsv41::core_kv;
namespace dw = banz::dsv41;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

constexpr uint64_t kMiB          = 1024ull * 1024ull;
constexpr uint32_t kLongChat     = 262144u;
constexpr uint64_t kOddPoolBytes = 3ull * 1024ull * kMiB + 12345ull;  // not 256 B aligned on purpose

struct Compiled {
    bool                    ok = false;
    ge::HbmBudgetBreakdown  hbm{};
    std::vector<std::string> errors;
};

Compiled compile(const ge::ModelGraphSpec& spec, const ge::CompileOptions& opts) {
    Compiled                      c;
    ge::LayerGraph                graph;
    ge::CompileVerificationReport rep;
    c.ok     = ge::LayerGraph::compile(spec, opts, graph, &rep) && rep.ok;
    c.hbm    = rep.hbm;
    c.errors = rep.errors;
    return c;
}

bool same_hbm(const ge::HbmBudgetBreakdown& a, const ge::HbmBudgetBreakdown& b) {
    return a.weights_bytes == b.weights_bytes && a.kv_cache_bytes == b.kv_cache_bytes &&
           a.recurrent_cow_bytes == b.recurrent_cow_bytes && a.activations_bytes == b.activations_bytes &&
           a.workspaces_bytes == b.workspaces_bytes && a.total_hbm_bytes == b.total_hbm_bytes &&
           a.budget_limit_bytes == b.budget_limit_bytes && a.fits_in_hbm == b.fits_in_hbm;
}

// Off (0) is the estimate of before; a pool's bytes replace the KV term alone.
void check_one(const ge::ModelGraphSpec& spec, uint32_t tp) {
    const std::string  w    = spec.model_id + " tp" + std::to_string(tp);
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(tp, 0u);
    opts.context_len        = kLongChat;
    const Compiled before   = compile(spec, opts);
    opts.kv_card_bytes      = 0u;
    const Compiled off      = compile(spec, opts);
    check(same_hbm(before.hbm, off.hbm) && before.errors == off.errors, w + ": 0 is the estimate of before");
    opts.kv_card_bytes   = kOddPoolBytes;
    const Compiled pool  = compile(spec, opts);
    const uint64_t kv    = (kOddPoolBytes + 255u) / 256u * 256u;
    const uint64_t total = before.hbm.total_hbm_bytes - before.hbm.kv_cache_bytes + kv;
    check(pool.hbm.kv_cache_bytes == kv, w + ": the pool's bytes are the KV term, 256 B aligned");
    check(pool.hbm.weights_bytes == before.hbm.weights_bytes &&
              pool.hbm.recurrent_cow_bytes == before.hbm.recurrent_cow_bytes &&
              pool.hbm.activations_bytes == before.hbm.activations_bytes &&
              pool.hbm.workspaces_bytes == before.hbm.workspaces_bytes,
          w + ": nothing else of the estimate moves");
    check(pool.hbm.total_hbm_bytes == total && pool.hbm.fits_in_hbm == (total <= pool.hbm.budget_limit_bytes),
          w + ": the total and its verdict follow");
}

void check_specs(const std::vector<std::string>& paths) {
    for (const std::string& path : paths) {
        ge::ModelGraphSpec spec{};
        std::string        err;
        check(ge::ModelGraphSpec::load_file(path, spec, &err), path + ": " + err);
        for (const uint32_t tp : {1u, 2u, 4u, 8u}) {
            const bool listed = spec.sharding.supported_tp.empty() ? tp == spec.sharding.default_tp : spec.supports_tp(tp);
            if (listed) check_one(spec, tp);
        }
    }
}

// The pool's card bytes as the runner plans them (BANZ_CORE_KV_POOL=1, BANZ_DSV41_KV_POOL_TOKENS=`tokens`).
uint64_t pool_card_bytes(uint32_t world, uint32_t slots, const char* tokens) {
    ck::PoolPlan plan{};
    std::string  err;
    check(ck::plan_pool("1", ck::kPoolTokensEnv, tokens, world, slots, kLongChat, ck::shape(), plan, err), "pool plan: " + err);
    return plan.card_bytes;
}

dw::DriverOptions long_chat(const std::string& repo, uint32_t world, uint64_t kv_card_bytes) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    const std::string  path = repo + "/models/deepseek_v4_1_flash_1214.json";
    check(ge::ModelGraphSpec::load_file(path, spec, &err), path + ": " + err);
    dw::DriverOptions o;
    o.spec_path       = path;
    o.world           = world;
    o.rank            = 0u;
    o.context_len     = kLongChat;
    o.indexer_on_card = true;
    o.kv_card_bytes   = kv_card_bytes;
    for (uint32_t l = 0u; l < spec.num_hidden_layers; ++l) o.layers.push_back(l);
    return o;
}

bool driver_fits(const dw::DriverOptions& o, ge::HbmBudgetBreakdown& hbm, std::string& err) {
    dw::RankDriver d;
    const bool     ok = d.compile(o, &err);
    hbm               = d.graph().verification().hbm;
    return ok;
}

// The 16 places of RELEASE5_RESULT.md section 4: refused at 262,144 a chat while the estimate counts 8 whole rooms,
// passed once it counts the shared pool the runner maps, at the owner's floor and at 2,097,152 tokens.
void check_long_chats(const std::string& repo) {
    ge::HbmBudgetBreakdown hbm{};
    std::string            err;
    check(!driver_fits(long_chat(repo, 4u, 0u), hbm, err) && err.find("Estimated HBM footprint") != std::string::npos,
          "four cards, 262,144 a chat, whole rooms counted: refused as before (" + err + ")");
    for (const char* tokens : {"1638400", "2097152"}) {
        const uint64_t bytes = pool_card_bytes(4u, 16u, tokens);
        err.clear();
        const bool ok = driver_fits(long_chat(repo, 4u, bytes), hbm, err);
        check(ok && hbm.kv_cache_bytes == bytes, std::string("four cards, 16 places over ") + tokens + " tokens: " + err);
        std::printf("four cards, 16 places, pool %s tokens: KV %llu MiB, total %llu of %llu MiB\n", tokens,
                    static_cast<unsigned long long>(hbm.kv_cache_bytes / kMiB),
                    static_cast<unsigned long long>(hbm.total_hbm_bytes / kMiB),
                    static_cast<unsigned long long>(hbm.budget_limit_bytes / kMiB));
    }
}

// What a card really took, against the estimate that counted `kv_cache_bytes` for it.
void check_mapped() {
    ge::HbmBudgetBreakdown hbm{};
    hbm.kv_cache_bytes     = 6000u * kMiB;
    hbm.total_hbm_bytes    = 90000u * kMiB;
    hbm.budget_limit_bytes = 96256u * kMiB;
    std::string err;
    check(ge::kv_mapped_fits(hbm, 6000u * kMiB, &err) && err.empty(), "mapped as counted fits");
    check(ge::kv_mapped_fits(hbm, 6200u * kMiB, &err), "mapped above the count but inside the budget fits");
    check(ge::kv_mapped_fits(hbm, (6000u + 6256u) * kMiB, &err), "mapped up to the budget's last byte fits");
    check(!ge::kv_mapped_fits(hbm, (6000u + 6256u) * kMiB + 1u, &err) && err.find("12256 MiB") != std::string::npos &&
              err.find("6000 MiB") != std::string::npos,
          "one byte over the budget refused, naming mapped and counted: " + err);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: test_kv_card_budget REPO SPEC_JSON...\n");
        return 2;
    }
    check_specs(std::vector<std::string>(argv + 2, argv + argc));
    check_long_chats(argv[1]);
    check_mapped();
    std::printf("%s: kv card budget (%d checks)\n", g_fails == 0 ? "PASS" : "FAILED", g_checks);
    return g_fails == 0 ? 0 : 1;
}
