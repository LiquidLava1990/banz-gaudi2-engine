// A job of a step planned from the spec alone (banz/core/chain/planned_job.hpp): the graph names its launches, the step
// executor orders them, the activation plan and the binder rules fill them, and the waits come from what each launch
// reads and writes. Host only, no card.
//   Waits: read after write, write after read, write after write, an unknown footprint; two readers wait side by side.
//   MoE front (router scores, expert pick, shared expert, input quant) from a one card spec: order, waits, outputs,
//       the joined router and shared GEMM; a missing buffer, weight, kernel or template and a wrong template refused.
//   A second model: the same planner over the spec and route table of another lowering, no line written for it.
#include "banz/core/chain/moe_front_job.hpp"
#include "banz/core/chain/planned_job.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

namespace chain = banz::core::chain;

int g_passed = 0;
int g_failed = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_passed : ++g_failed;
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

void check_launch_waits() {
    const chain::LaunchTouch writer{{}, {{0x100u, 0x200u}}, true, 1u};
    const chain::LaunchTouch reader{{{0x300u, 0x400u}}, {}, true, 2u};
    const std::vector<chain::LaunchTouch> before{writer, reader};
    check(chain::wait_mask(before, {{0x1F0u, 0x210u}}, {}, true) == 1u, "read after write waits for the writer");
    check(chain::wait_mask(before, {}, {{0x300u, 0x301u}}, true) == 2u, "write after read waits for the reader");
    check(chain::wait_mask(before, {}, {{0x100u, 0x101u}}, true) == 1u, "write after write waits for the writer");
    check(chain::wait_mask(before, {{0x300u, 0x400u}}, {}, true) == 0u, "two readers run side by side");
    check(chain::wait_mask(before, {{0x200u, 0x300u}}, {}, true) == 0u, "touching ranges do not conflict");
    check(chain::wait_mask(before, {}, {}, false) == 3u, "an unknown footprint waits for everything");
}

// A made up card: every buffer and weight has its own 16 MiB, every kernel its own text address.
struct Bench {
    std::map<std::string, uint64_t>                    va;
    std::map<std::string, ge::MmeDescriptorTemplate>   gemms;
    std::string                                        hide;  // this name has no address
    int32_t                                            tpc = 0, mme = 0;

    uint64_t address(const std::string& name) {
        if (name == hide) return 0u;
        const auto it = va.emplace(name, 0x0000100000000000ull + (va.size() + 1u) * 0x1000000ull).first;
        return it->second;
    }
    void gemm(const std::string& op, uint32_t m, uint32_t k, uint32_t n, ge::MmeDType out = ge::MmeDType::BF16) {
        ge::MmeDescriptorTemplate t{};
        t.key.m         = m;
        t.key.k         = k;
        t.key.n         = n;
        t.key.out_dtype = out;
        t.key.trans_b   = 1u;  // the weights are stored output first, as every engine's templates read them
        gemms[op]       = t;
    }
    chain::JobPorts ports(std::map<std::string, uint32_t, std::less<>> ready) {
        chain::JobPorts p;
        p.buffer = [this](std::string_view b) { return address(std::string(b)); };
        p.weight = [this](std::string_view op, std::string_view param) {
            return address(std::string(op) + "." + std::string(param));
        };
        p.gemm = [this](std::string_view op) -> const ge::MmeDescriptorTemplate* {
            const auto it = gemms.find(std::string(op));
            return it == gemms.end() ? nullptr : &it->second;
        };
        p.kernel = [this](std::string_view k) { return chain::TpcKernelRef{address(std::string(k)), 7u, false, -1}; };
        p.slot   = [this](bool m) { return m ? mme++ : tpc++; };
        p.ready  = std::move(ready);
        return p;
    }
};

struct Built {
    bool                                      ok = false;
    std::string                               err;
    std::vector<ge::ChainOpSpec>              ops;
    std::map<std::string, uint32_t, std::less<>> made;
};

Built emit(const chain::PlannedJob& job, Bench& b, const std::map<std::string, uint32_t, std::less<>>& ready) {
    Built out;
    out.ok = job.emit(b.ports(ready), out.ops, out.made, &out.err);
    return out;
}

bool load(const std::string& path, ge::ModelGraphSpec& spec) {
    std::string err;
    const bool  ok = ge::ModelGraphSpec::load_file(path, spec, &err);
    check(ok, path + ": " + err);
    return ok;
}

std::unique_ptr<chain::PlannedJob> moe_front(const ge::ModelGraphSpec& spec, uint32_t rows, bool joined) {
    chain::JobSpec js;
    std::string    err;
    check(chain::moe_front_job(spec, rows, joined, js, &err), "moe front job: " + err);
    auto job = chain::PlannedJob::make(spec, js, &err);
    check(job != nullptr, "moe front plan: " + err);
    return job;
}

constexpr uint32_t kIn = 1u << 5u;  // the slot bit the job's input is ready behind

void check_moe_front(const ge::ModelGraphSpec& spec) {
    const uint32_t H = spec.hidden_size, E = spec.ffn.moe.n_routed_experts, S = spec.ffn.moe.shared_intermediate_size;
    const auto     job = moe_front(spec, 8u, false);
    if (job == nullptr) return;
    Bench b;
    b.gemm("router_scores", 8u, H, E);
    b.gemm("shared_gate_up", 8u, H, 2u * S);
    b.gemm("shared_down", 8u, S, H);
    const Built r = emit(*job, b, {{"ffn_in", kIn}});
    check(r.ok && r.ops.size() == 6u, "six launches: " + r.err);
    if (r.ops.size() != 6u) return;
    const uint32_t want[6] = {kIn, kIn, kIn, chain::mme_sob_bit(0u), chain::mme_sob_bit(1u), chain::tpc_sob_bit(2u)};
    for (size_t i = 0u; i < 6u; ++i) {
        check(r.ops[i].wait_sob_mask == want[i], "wait of launch " + std::to_string(i));
    }
    check(r.made.at("ffn_in_f8") == chain::tpc_sob_bit(0u), "the quantised input is ready behind its launch");
    check(r.made.at("topk_ids") == chain::tpc_sob_bit(1u), "the picks are ready behind the top k");
    check(r.made.at("shared_out") == chain::mme_sob_bit(2u), "the shared expert is ready behind its down GEMM");
}

void check_joined(const ge::ModelGraphSpec& spec) {
    const uint32_t H = spec.hidden_size, E = spec.ffn.moe.n_routed_experts, S = spec.ffn.moe.shared_intermediate_size;
    const auto     job = moe_front(spec, 4u, true);
    if (job == nullptr) return;
    Bench b;
    b.gemm("router_shared_up", 8u, H, E + 2u * S);  // a padded bucket: 8 rows for 4 live ones
    b.gemm("shared_down", 8u, S, H);
    const Built r = emit(*job, b, {{"ffn_in", kIn}});
    check(r.ok && r.ops.size() == 5u, "five launches with one joined GEMM: " + r.err);
    if (r.ops.size() != 5u) return;
    check(r.ops[2].wait_sob_mask == chain::mme_sob_bit(0u) && r.ops[3].wait_sob_mask == chain::mme_sob_bit(0u),
          "the top k and the shared SwiGLU both wait for the joined GEMM");
    check(r.ops[3].tpc.tensors[0].dim_1_stride == E + 2u * S, "the SwiGLU reads its columns of the joined rows");
}

void check_refusals(const ge::ModelGraphSpec& spec) {
    const uint32_t H = spec.hidden_size, E = spec.ffn.moe.n_routed_experts, S = spec.ffn.moe.shared_intermediate_size;
    const auto     job = moe_front(spec, 8u, false);
    if (job == nullptr) return;
    const auto refused = [&](const std::string& hide, uint32_t rows, uint32_t experts, const std::string& names) {
        Bench b;
        b.hide = hide;
        b.gemm("router_scores", rows, H, experts);
        b.gemm("shared_gate_up", 8u, H, 2u * S);
        b.gemm("shared_down", 8u, S, H);
        const Built r = emit(*job, b, {{"ffn_in", kIn}});
        check(!r.ok && r.ops.empty() && r.err.find(names) != std::string::npos,
              "refused naming " + names + ", got: " + r.err);
    };
    refused("topk_ids", 8u, E, "topk_ids");
    refused("router_scores.B", 8u, E, "router_scores");
    refused("swiglu_bf16", 8u, E, "swiglu_bf16");
    refused("", 8u, E + 1u, "router_scores");
    refused("", 4u, E, "router_scores");
    Bench turned;
    turned.gemm("router_scores", 8u, H, E);
    turned.gemms["router_scores"].key.trans_b = 0u;
    const Built t = emit(*job, turned, {{"ffn_in", kIn}});
    check(!t.ok && t.err.find("transposed 01") != std::string::npos, "a template of the other weight order, got: " + t.err);
    Bench       b;
    const Built r = emit(*job, b, {});
    check(!r.ok && r.err.find("ffn_in") != std::string::npos, "an input without a wait is refused, got: " + r.err);
}

// The other lowering's router and shared expert, from its own graph and route table.
void check_second_model(const ge::ModelGraphSpec& spec) {
    const uint32_t H = spec.hidden_size, E = spec.ffn.moe.n_routed_experts;
    const uint32_t S = spec.ffn.moe.shared_intermediate_size > 0u ? spec.ffn.moe.shared_intermediate_size
                                                                  : spec.ffn.moe.moe_intermediate_size;
    chain::JobSpec js;
    js.name   = "moe_front";
    js.rows   = 6u;
    js.cards  = spec.sharding.default_tp;  // this spec has no one card form
    js.ops    = {"dsv4_moe_gate", "moe_route", "dsv4_shared_up", "moe_shared_act", "dsv4_shared_down"};
    js.routes = banz::act::dsv41_routes();
    js.entry  = {"ffn_in", "ffn_in_q8"};
    std::string err;
    const auto  job = chain::PlannedJob::make(spec, js, &err);
    check(job != nullptr, "second model: " + err);
    if (job == nullptr) return;
    Bench b;
    b.gemm("dsv4_moe_gate", 6u, H, E, ge::MmeDType::FP32);
    b.gemm("dsv4_shared_up", 6u, H, 2u * S);
    b.gemm("dsv4_shared_down", 6u, S, H);
    const Built r = emit(*job, b, {{"ffn_in", 1u << 3u}, {"ffn_in_q8", 1u << 4u}, {"step.is_image", 0u}});
    check(r.ok && r.ops.size() == 5u, "second model: five launches: " + r.err);
    if (r.ops.size() != 5u) return;
    const uint32_t want[5] = {1u << 3u, chain::mme_sob_bit(0u), 1u << 4u,
                              chain::mme_sob_bit(1u) | chain::tpc_sob_bit(0u),  // its route also binds the router's weights
                              chain::tpc_sob_bit(1u)};
    for (size_t i = 0u; i < 5u; ++i) check(r.ops[i].wait_sob_mask == want[i], "second model: wait " + std::to_string(i));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("usage: test_core_planned_job REPO_ROOT\n");
        return 2;
    }
    const std::string  models = std::string(argv[1]) + "/models/";
    ge::ModelGraphSpec one, two;
    check_launch_waits();
    if (load(models + "qwen4_35b_a3b.json", one)) {
        check_moe_front(one);
        check_joined(one);
        check_refusals(one);
    }
    if (load(models + "deepseek_v4_1_flash_1214.json", two)) check_second_model(two);
    std::printf("test_core_planned_job: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
