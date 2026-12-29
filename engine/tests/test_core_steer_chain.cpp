// The core steer ops in a real step chain (StepOpHooks::lead_pred/lead_fn, engine/src/step_executor.cpp, and
// banz/core/steer/steer_hook.hpp wrap_hooks), on the CPU recording port over a 2 layer window of the DeepSeek graph
// (the test window every executor test uses; the core code itself names no model). Checked: off (no plan) gives the
// port the same bytes as hooks never touched; on, layer 0 steered puts one steer launch (its kernel, 5 tensors, grid
// of rows) into the chain right before layer 1's first record and changes the bytes; two rules give two launches; a
// lead record the hooks skip, or a step without chains, fails before any launch naming the record.
#include "banz/core/steer/steer_hook.hpp"
#include "banz/dsv41_driver.hpp"
#include "dsv41_step_window.hpp"
#include "recording_port.hpp"

#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace dw = banz::dsv41;
namespace st = banz::core::steer;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

constexpr uint64_t kArenaVa = 0x0000004000000000ull;
constexpr uint64_t kSteerVa = 0x0000007700000000ull;
const std::vector<std::string> kOps = {"dsv4_moe_gate", "moe_route", "moe_slots", "dsv4_moe_up", "moe_act", "dsv4_moe_down"};

bool window(const std::string& repo, dw::RankDriver& d, std::string& err) {
    banz::testing::StepWindow w;
    w.op_names    = kOps;
    w.rows        = 4u;
    w.step_inputs = {"L0.ffn_in", "L0.ffn_in_q8", "L1.ffn_in", "L1.ffn_in_q8"};
    return banz::testing::plan_step_window(repo, w, d, err);
}

struct Run {
    bool                  ok = false;
    std::string           error, bytes;
    std::vector<uint32_t> grids;
    std::vector<size_t>   tensors;
};

using Setup = std::function<bool(dw::RankDriver&, banz::LiveStepBuffers&, std::string&)>;

Run step(const std::string& repo, const Setup& setup, bool chains = true) {
    Run r;
    dw::RankDriver d;
    if (!window(repo, d, r.error)) return r;
    banz::testing::RecordingPort port;
    port.chain_sync = true;
    d.executor().set_launch_port(&port);
    d.executor().set_chained_launches(chains);
    banz::LiveStepBuffers b = d.buffers(kArenaVa);
    if (!setup(d, b, r.error)) return r;
    const banz::StepExecTrace t = d.executor().execute_live_step(d.request(), b);
    r.ok = t.ok;
    if (!t.errors.empty()) r.error = t.errors.front();
    r.bytes = port.log.bytes();
    r.grids = port.tpc_grids;
    r.tensors = port.tpc_tensor_counts;
    d.executor().set_launch_port(nullptr);
    return r;
}

std::string settings(const std::string& rules, uint32_t hidden) {
    std::mt19937 g(5u);
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::string v = "[";
    for (uint32_t i = 0; i < hidden; ++i) v += (i ? "," : "") + std::to_string(n(g));
    return R"({"format": "banz-patch-1", "vectors": {"d": {"values": )" + v + R"(], "normalize": true}}, "dynamic_rules": [)" + rules + "]}";
}

const char* kOne = R"({"id": "a", "layers": "0", "op": "project_out", "vector": "d", "strength": 1.0, "preserve_norm": true})";
const char* kTwo = R"({"id": "a", "layers": "0", "op": "project_out", "vector": "d", "strength": 1.0, "preserve_norm": true}, {"id": "b", "layers": "0", "op": "add", "vector": "d", "strength": 0.25})";

constexpr uint32_t kHidden = 4096u;

// The wrap over the step's plan; `rules` empty = off (no plan).
Setup wrap(const char* rules, std::function<void(banz::StepOpHooks&)> extra = {}) {
    return [rules, extra](dw::RankDriver& d, banz::LiveStepBuffers& b, std::string& err) {
        std::shared_ptr<const st::Plan> plan;
        if (rules != nullptr) {
            plan = st::Plan::from_text(settings(rules, kHidden), "steer.json", st::ModelShape{kHidden, 2u, 1u, 64u}, {}, &err);
            if (!plan) return false;
        }
        const banz::StepExecTrace p = d.executor().compile_step_plan(d.request());
        st::StepInputs in;
        in.kernel = banz::core::part_launch::KernelRef{st::kKernelName, kSteerVa, false, 0u};
        in.tables = st::CardTables{0x0000007800000000ull, 0x0000007800100000ull, 0x0000007800200000ull, 0x0000007800300000ull};
        in.rows = st::StepRows{0x0000007900000000ull, 4u};
        in.num_tpcs = 24u;
        banz::StepOpHooks out;
        if (!st::wrap_hooks(plan, p.ops, in, b.op_hooks, out, &err)) return false;
        b.op_hooks = out;
        if (extra) extra(b.op_hooks);
        return true;
    };
}

size_t steer_launches(const Run& r, uint32_t rows) {
    size_t n = 0;
    for (size_t i = 0; i < r.grids.size(); ++i) n += r.grids[i] == rows && r.tensors[i] == 5u ? 1u : 0u;
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : ".";
    const Run plain = step(repo, [](dw::RankDriver&, banz::LiveStepBuffers&, std::string&) { return true; });
    check(plain.ok, "plain step runs: " + plain.error);
    const Run off = step(repo, wrap(nullptr));
    check(off.ok && off.bytes == plain.bytes, "off: the port gets the same bytes as a step whose hooks were never touched");
    const Run on = step(repo, wrap(kOne));
    check(on.ok, "on: the step runs with the steer ops " + on.error);
    check(on.bytes != plain.bytes, "on: the port bytes change");
    check(steer_launches(on, 4u) == steer_launches(plain, 4u) + 1u, "on: one more TPC launch of 5 tensors over 4 rows (the steer op)");
    check(on.bytes.find(std::string(reinterpret_cast<const char*>(&kSteerVa), 8u)) != std::string::npos,
          "on: the steer kernel's address reaches the port in a chain op");
    const Run two = step(repo, wrap(kTwo));
    check(two.ok && steer_launches(two, 4u) == steer_launches(plain, 4u) + 2u, "two rules on the layer: two steer launches");
    const Run again = step(repo, wrap(kOne));
    check(again.bytes == on.bytes, "on twice: the same bytes (the steer ops are a function of the plan and inputs)");
    const Run skipped = step(repo, wrap(kOne, [](banz::StepOpHooks& h) {
        h.skip = [](const banz::OpDispatchRecord& r) { return r.layer_idx == 1 && r.op_name.rfind("dsv4_moe_gate", 0) == 0; };
    }));
    check(!skipped.ok && skipped.error.find("cannot join a chain: the hooks skip it") != std::string::npos,
          "a steer point the hooks skip fails the step naming it: " + skipped.error);
    const Run lone = step(repo, wrap(kOne), false);
    check(!lone.ok && lone.error.find("chains are off") != std::string::npos, "a step without chains fails naming the steer point: " + lone.error);
    std::printf("core_steer_chain: %d checks, %d failures\n", g_pass + g_fail, g_fail);
    return g_fail == 0 ? 0 : 1;
}
