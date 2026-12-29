// Step 9: DeepSeek's fused KV prep overlay (addons/dsv41/runner/banz_dsv41_kv_prep_fused.hpp, KvPrepFusedCache::install_hooks) as
// a registered per record part (engine/parts/dsv41/kv_prep_part.hpp). Host only, CPU recording port, chain sync:
//   On each rank of 4 (EP4), a 6 row step over the KV prep and attention output records of layers 0 and 1, with one
//   fused plan of that rank (layer 0: the KV triple fused at its norm, the output pair at its inverse RoPE; layer 1:
//   the output pair only, its KV triple on the general path), gives the same port bytes with the hand hook and with
//   the part, and differs from neither installed. The port logs each chain's build options as raw bytes, so equal
//   bytes are equal options; the part sets none of its own. Planted faults: the part bound to another rank's plan,
//   and a hand hook whose waits ignore the group before them, both change the bytes.
//   Off by default: no part installed gives the bytes of the plain step.
// register_part is a fake here until the parts folder's body (WP3) is in the library.
#include "banz/core/parts_registry.hpp"
#include "banz/core/step_parts.hpp"
#include "banz/step_executor.hpp"
#include "banz_dsv41_kv_prep_fused.hpp"
#include "dsv41/kv_prep_part.hpp"
#include "dsv41_step_window.hpp"
#include "recording_port.hpp"

#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace core = banz::core;
namespace dw   = banz::dsv41;
namespace kvp  = banz::parts::dsv41;

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint64_t        kArenaVa = 0x0000004000000000ull;
constexpr uint32_t        kRows    = 6u;
constexpr uint32_t        kWorld   = 4u;
constexpr core::LayoutKey kEp4{core::LayoutKind::kExpert, kWorld};

}  // namespace

void banz::core::register_part(std::string_view, std::unique_ptr<ChainPart> part) {
    static std::vector<std::unique_ptr<ChainPart>> parts;
    parts.push_back(std::move(part));
}

namespace {

std::string base_name(const banz::OpDispatchRecord& rec) {
    return rec.op_name.substr(0u, rec.op_name.find('/'));
}

// The action the test plan gives `rec`: layer 0 fuses the KV triple at its norm and the output pair at its inverse
// RoPE; layer 1 fuses the output pair only.
dw::KvPrepActionKind planned_kind(const banz::OpDispatchRecord& rec) {
    const std::string b  = base_name(rec);
    const bool        l0 = rec.layer_idx == 0;
    if (b == dw::kKvPrepNormOpName) return l0 ? dw::KvPrepActionKind::kLaunch : dw::KvPrepActionKind::kNone;
    if (b == dw::kKvPrepRopeOpName || b == dw::kKvPrepQuantOpName) {
        return l0 ? dw::KvPrepActionKind::kAbsorb : dw::KvPrepActionKind::kNone;
    }
    if (b == dw::kAttnORopeInvOpName) return dw::KvPrepActionKind::kLaunch;
    if (b == dw::kAttnOQuantOpName) return dw::KvPrepActionKind::kAbsorb;
    return dw::KvPrepActionKind::kNone;
}

// A fused plan of `rank` over the window's records: each emit carries a launch marked with its rank and record.
dw::KvPrepFusedPlanIndex test_plan(const banz::StepExecTrace& t, uint32_t rank) {
    dw::KvPrepFusedPlanIndex pi;
    pi.attempted = true;
    pi.usable    = true;
    for (const auto& rec : t.ops) {
        const dw::KvPrepActionKind kind = planned_kind(rec);
        if (kind == dw::KvPrepActionKind::kNone) continue;
        if (pi.actions.size() <= rec.dispatch_idx) pi.actions.resize(rec.dispatch_idx + 1u);
        dw::KvPrepAction& a = pi.actions[rec.dispatch_idx];
        a.kind              = kind;
        a.layer_idx         = rec.layer_idx;
        a.name_hash         = core::part_ops::hash_text(rec.op_name);
        a.sig               = (static_cast<uint64_t>(rank) << 32u) | rec.dispatch_idx;
        a.params.kernel_text_hbm_va = 0x0000001A00000000ull + (static_cast<uint64_t>(rank) << 24u);
        a.params.srfs               = {rank, rec.dispatch_idx};
    }
    return pi;
}

bool kv_window(const std::string& repo, uint32_t rank, dw::RankDriver& d, std::string& err) {
    banz::testing::StepWindow w;
    w.op_names    = kvp::KvPrepFusedPart::op_names();
    w.rows        = kRows;
    w.rank        = rank;
    w.step_inputs = {"L0.qkv_a", "L1.qkv_a", "L0.attn_pre", "L1.attn_pre", "L0.attn_o", "L1.attn_o"};
    w.external    = [](const banz::OpDispatchRecord& rec, const ge::LayerOpNode&, banz::binders::OpBindInput&,
                    banz::binders::TensorTable& t, std::string*) {
        if (rec.tpc_kernel_name == "rope_tail_bf16") {  // a RoPE table as test_dsv41_tile_records.cpp gives it
            t.view("table", banz::binders::tensor_2d(0x0000007000000000ull, ge::kTpcDtFp32, 64u, 4096u));
        }
        return true;
    };
    return banz::testing::plan_step_window(repo, w, d, err);
}

struct Run {
    bool        ok = false;
    std::string error;
    std::string bytes;
    size_t      chains = 0u;
};

// One step of the window on `rank` with `setup` (given the driver, the buffers and the rank's plan).
using Setup = std::function<bool(dw::RankDriver&, banz::LiveStepBuffers&, const dw::KvPrepFusedPlanIndex&)>;
Run run(const std::string& repo, uint32_t rank, const Setup& setup) {
    Run            r;
    dw::RankDriver d;
    if (!kv_window(repo, rank, d, r.error)) return r;
    const dw::KvPrepFusedPlanIndex pi = test_plan(d.trace(), rank);
    banz::testing::RecordingPort   port;
    port.chain_sync = true;
    d.executor().set_launch_port(&port);
    d.executor().set_chained_launches(true);
    banz::LiveStepBuffers b = d.buffers(kArenaVa);
    if (!setup(d, b, pi)) {
        r.error = "setup refused";
        return r;
    }
    const banz::StepExecTrace t = d.executor().execute_live_step(d.request(), b);
    r.ok                        = t.ok;
    r.error                     = t.errors.empty() ? std::string() : t.errors.front();
    r.bytes                     = port.log.bytes();
    for (const std::string& n : port.log.names()) r.chains += n == "prepare_chain" ? 1u : 0u;
    d.executor().set_launch_port(nullptr);
    return r;
}

bool hand(dw::RankDriver&, banz::LiveStepBuffers& b, const dw::KvPrepFusedPlanIndex& pi) {
    static const dw::KvPrepFusedCache cache;
    banz::StepOpHooks                 saved;
    bool                              wrapped = false;
    cache.install_hooks(b, pi, saved, wrapped);
    return wrapped;
}

// The part bound to `plan` for `rank` and installed on the driver's executor.
bool install(kvp::KvPrepFusedPart& part, dw::RankDriver& d, uint32_t rank, const dw::KvPrepFusedPlanIndex* plan) {
    part.bind(rank, plan);
    core::PartsSelection s;
    s.family = "dsv41_test";
    s.layout = kEp4;
    s.parts  = {{std::string(part.name()), &part, part.claim(rank)}};
    std::string err;
    const bool  ok = d.executor().install_parts(s, &err);
    if (!ok) std::fprintf(stderr, "install: %s\n", err.c_str());
    return ok;
}

void check_rank(const std::string& repo, kvp::KvPrepFusedPart& part, uint32_t rank) {
    const std::string who  = "rank " + std::to_string(rank) + ": ";
    const Run         off  = run(repo, rank, [](auto&, auto&, const auto&) { return true; });
    const Run         by   = run(repo, rank, hand);
    const Run         on   = run(repo, rank, [&](dw::RankDriver& d, banz::LiveStepBuffers&, const auto& pi) {
        return install(part, d, rank, &pi);
    });
    check(off.ok && by.ok && on.ok, who + "the three steps run: " + off.error + by.error + on.error);
    check(on.chains > 0u && !on.bytes.empty() && on.bytes == by.bytes, who + "the part gives the hand hook's bytes");
    check(on.bytes != off.bytes, who + "the part's fused ops are in the step");
    dw::KvPrepFusedPlanIndex other;
    const Run wrong = run(repo, rank, [&](dw::RankDriver& d, banz::LiveStepBuffers&, const auto&) {
        dw::RankDriver o;
        std::string    err;
        other = kv_window(repo, (rank + 1u) % kWorld, o, err) ? test_plan(o.trace(), (rank + 1u) % kWorld)
                                                            : dw::KvPrepFusedPlanIndex{};
        return install(part, d, rank, &other);
    });
    check(wrong.ok && wrong.bytes != by.bytes, who + "the part bound to another rank's plan is seen");
}

void check_part(const std::string& repo) {
    kvp::KvPrepFusedPart part;
    ge::ChainBuildOptions probe{};
    check(!part.chain_options(probe), "the KV prep part keeps the executor's chain build options");
    for (uint32_t rank = 0u; rank < kWorld; ++rank) check_rank(repo, part, rank);
    const Run by_hand  = run(repo, 0u, hand);
    const Run no_waits = run(repo, 0u, [](dw::RankDriver& d, banz::LiveStepBuffers& b, const auto& pi) {
        if (!hand(d, b, pi)) return false;
        b.op_hooks.expand_fn = [fn = b.op_hooks.expand_fn](const banz::OpDispatchRecord& rec, uint8_t,
                                                           std::vector<ge::MmeDescriptorTemplate>& tm,
                                                           std::vector<ge::ChainOpSpec>& ops, uint64_t& sig,
                                                           uint8_t& last, std::string* e) {
            return fn(rec, 0xFFu, tm, ops, sig, last, e);
        };
        return true;
    });
    check(no_waits.ok && no_waits.bytes != by_hand.bytes, "waits that ignore the group before them are seen");
    part.bind(0u, nullptr);
    check(!part.refuse(core::StepShape{}).empty(), "a rank with no plan bound is refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_dsv41_kv_prep_part REPO_ROOT\n");
        return 2;
    }
    check_part(argv[1]);
    std::printf("test_dsv41_kv_prep_part: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
