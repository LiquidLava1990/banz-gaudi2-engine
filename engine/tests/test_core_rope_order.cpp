// SPDX-License-Identifier: Apache-2.0
// The rope order rule (engine/include/banz/core/attention/rope_order.hpp) alone and through the graph compile of every
// shipped spec: a model whose order the rope kernel does not turn is refused by its key, never planned in silence.
//
// usage: test_core_rope_order <models dir>
#include "banz/core/attention/rope_order.hpp"
#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_failed = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

using banz::core::RopeOrderInput;

RopeOrderInput whole_head(bool neighbours) {
    RopeOrderInput in;
    in.rotates = in.known = in.lays_out = true;
    in.neighbours                       = neighbours;
    in.head_dim                         = 128u;
    return in;
}

void expect(const RopeOrderInput& in, const std::string& refusal, bool pair_rows, const std::string& what) {
    banz::core::RopeOrderPlan plan;
    std::string               err;
    const bool                ok = banz::core::make_rope_order(in, plan, err);
    if (refusal.empty()) return check(ok && plan.pair_rows == pair_rows, what + ": " + err);
    check(!ok && !plan.pair_rows && err.find(refusal) != std::string::npos, what + " is refused: " + err);
}

void rule() {
    expect(whole_head(true), "", false, "neighbours stay as stored");
    expect(whole_head(false), "", true, "halves of a head of 128 are laid out in pairs");
    RopeOrderInput in = whole_head(false);
    in.lays_out       = false;
    expect(in, "weight loader", false, "halves without a loader that lays them out");
    in = whole_head(false), in.head_weight = true;
    expect(in, "head norm with a weight", false, "halves under a weighted head norm");
    in = whole_head(false), in.head_dim = 256u;
    expect(in, "heads of 128 only", false, "halves of a head of 256");
    in = whole_head(false), in.turned = 64u;
    expect(in, "rotary_dim", false, "halves of a part of a head");
    in = whole_head(true), in.turned = 64u;
    expect(in, "rotary_dim", false, "neighbours of a part of a head");
    in.own_part = true;
    expect(in, "", false, "neighbours of a latent row's rope part");
    in.neighbours = false;
    expect(in, "latent row", false, "halves of a latent row's rope part");
    in = whole_head(true), in.known = false;
    expect(in, "is missing", false, "a rope without an order");
    in.rotates = false;
    expect(in, "", false, "no rope, no order needed");
}

struct Outcome {
    bool                     parsed = false, ok = false;
    std::vector<std::string> errors;
    bool names(const std::string& text) const {
        return std::any_of(errors.begin(), errors.end(),
                           [&](const std::string& e) { return e.find(text) != std::string::npos; });
    }
};

Outcome compile(const std::string& text, bool plan_only) {
    Outcome            o;
    ge::ModelGraphSpec spec{};
    std::string        err;
    o.parsed = ge::ModelGraphSpec::parse_json(text, spec, &err);
    if (!o.parsed) return o;
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(spec.sharding.default_tp, 0u);
    opts.plan_only          = plan_only;
    ge::LayerGraph                graph;
    ge::CompileVerificationReport rep;
    o.ok     = ge::LayerGraph::compile(spec, opts, graph, &rep) && rep.ok;
    o.errors = rep.errors;
    return o;
}

std::string read(const std::filesystem::path& p) {
    std::ifstream in(p);
    return {std::istreambuf_iterator<char>(in), {}};
}

std::string without_order(std::string text) {
    for (const char* v : {"\"interleaved\": true", "\"interleaved\": false"}) {
        const size_t at = text.find(v);
        if (at != std::string::npos) text.replace(at, std::string(v).size(), "\"note\": 0");
    }
    return text;
}

struct Shipped { const char* file; const char* refusal; };  // refusal: what the error names, null where it compiles

constexpr Shipped kShipped[] = {{"deepseek_v4_1_flash_1214.json", nullptr},
                                {"deepseek_v4_engram.json", nullptr},
                                {"ernie55_flash.json", nullptr},
                                {"glm53_flash.json", nullptr},
                                {"mimo_v26_flash.json", "rope.interleaved false"},
                                {"qwen_engram.json", "rope.interleaved false"},
                                {"diffusion_gemma.json", "heads of 128 only, not 256"},
                                {"minimax_m3.json", "rope.rotary_dim: 64 of 128"},
                                {"qwen4_35b_a3b.json", "rope.rotary_dim: 64 of 256"}};

void shipped(const std::filesystem::path& models) {
    size_t files = 0u;
    for (const auto& f : std::filesystem::directory_iterator(models)) {
        files += f.path().extension() == ".json" && f.path().filename() != "schema.json" ? 1u : 0u;
    }
    check(files == std::size(kShipped), "every shipped spec has its verdict here");
    for (const Shipped& s : kShipped) {
        const std::string name = s.file, text = read(models / s.file);
        const Outcome     o = compile(text, false);
        check(o.parsed, name + " parses");
        if (s.refusal == nullptr) check(o.ok, name + " compiles");
        else check(!o.ok && o.errors.size() == 1u && o.names(s.refusal), name + " is refused by its rope alone");
        check(compile(text, true).ok, name + " compiles for a caller that launches none of its kernels");
        if (name == "glm53_flash.json") continue;  // no rope
        const Outcome bare = compile(without_order(text), false);
        check(bare.parsed && !bare.ok && bare.names("rope.interleaved is missing"), name + " without the key is refused");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return std::fprintf(stderr, "usage: test_core_rope_order <models dir>\n"), 2;
    rule();
    shipped(argv[1]);
    std::printf("test_core_rope_order: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
