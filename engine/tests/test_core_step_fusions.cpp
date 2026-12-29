// The launch fusions of a layer with norms before and after each block (banz/core/step_fusions.hpp): off by default and
// then the same graph; on, five vector launches a layer beside the KV conversions, every weight still bound to its own
// tensor, the launch arguments of the three fused kernels, bad switch values and shapes refused by name, and models of
// another shape left as they are.
// Use: test_core_step_fusions <data dir> <models dir>
#include "banz/bnzw_loader.hpp"
#include "banz/core/step_fusions.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/mme_cache.hpp"
#include "banz/step_executor.hpp"
#include "spec_text_util.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace spec_text;
namespace gb = banz::binders;

constexpr const char* kNorms = "banz_norm_add_norm_bf16";
constexpr const char* kHeads = "banz_head_norm_rope_bf16";
constexpr const char* kGated = "mla_dsa_attn_decode_gated_bf16";

struct Compiled {
    bool                          ok = false;
    std::string                   err;
    ge::ModelGraphSpec            spec{};
    ge::LayerGraph                graph{};
    ge::CompileVerificationReport rep{};
};

void compile_text(const std::string& text, uint32_t tp, const std::string& fuse, Compiled& c) {
    if (!ge::ModelGraphSpec::parse_json(text, c.spec, &c.err)) return;
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(tp, 0u);
    opts.fuse_launches      = fuse;
    opts.plan_only          = true;  // the fusions, on a lowering whose loader lays no rope rows out
    c.ok                    = ge::LayerGraph::compile(c.spec, opts, c.graph, &c.rep);
    for (const auto& e : c.rep.errors) c.err += e + "; ";
}

std::string replaced(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    return at == std::string::npos ? std::string() : text.substr(0, at) + to + text.substr(at + from.size());
}

// Every op of the graph with its kernels and cost, one line each.
std::string listing(const ge::LayerGraph& g) {
    std::string out;
    const auto  add = [&](const std::vector<ge::LayerOpNode>& ops) {
        for (const auto& op : ops) {
            out += std::to_string(op.node_id) + " " + std::to_string(op.layer_id) + " " + op.name + " " +
                   std::to_string(op.hbm_bytes) + " " + std::to_string(op.est_us);
            for (const auto& k : op.referenced_kernels()) out += " " + k;
            out += "\n";
        }
    };
    add(g.prologue_ops());
    for (const auto& lp : g.layers()) add(lp.ops);
    add(g.epilogue_ops());
    return out;
}

const ge::LayerOpNode* find_op(const std::vector<ge::LayerOpNode>& ops, const std::string& name) {
    for (const auto& op : ops) {
        if (op.name == name) return &op;
    }
    return nullptr;
}

struct Launches {
    uint32_t vector = 0u, kv = 0u, norms = 0u, heads = 0u, gated = 0u;
};

// The vector launches of one layer in the step the executor would run.
Launches step_launches(const Compiled& c, uint32_t tp, int32_t layer) {
    banz::MmeCache        mme_cache{};
    ge::TpcKernelRegistry tpc_reg{};
    ge::SramArena         sram(0x0000001000000000ULL);
    banz::StepExecConfig  cfg{};
    cfg.world_size = tp;
    banz::StepExecutor exec(c.graph, mme_cache, tpc_reg, sram, cfg);
    banz::StepRequest  req{};
    req.decode_rows = 1u;
    Launches n;
    for (const auto& op : exec.compile_step_plan(req).ops) {
        if (op.layer_idx != layer || op.op_kind != banz::StepOpKind::TPC) continue;
        const std::string& k = op.tpc_kernel_name;
        (k.find("int4_kv") != std::string::npos ? n.kv : n.vector) += 1u;
        n.norms += k == kNorms ? 1u : 0u;
        n.heads += k == kHeads ? 1u : 0u;
        n.gated += k == kGated ? 1u : 0u;
    }
    return n;
}

void test_counts(const std::string& text, uint32_t tp) {
    Compiled off, on;
    compile_text(text, tp, "0", off);
    compile_text(text, tp, "1", on);
    const std::string at = " (TP" + std::to_string(tp) + ")";
    check(off.ok && on.ok, "compiles off and on" + at + ": " + off.err + on.err);
    if (!off.ok || !on.ok) return;
    for (const int32_t layer : {1, 3, 7}) {  // 3 and 7 turn no head
        const bool        turns = layer == 1;
        const Launches    a = step_launches(off, tp, layer), b = step_launches(on, tp, layer);
        const std::string what = "layer " + std::to_string(layer) + at + ": " + std::to_string(a.vector) + " to " +
                                 std::to_string(b.vector) + " vector launches, " + std::to_string(b.kv) + " KV launches";
        check(a.vector == (turns ? 9u : 8u) && b.vector == 5u && a.kv == b.kv, what);
        check(a.norms + a.heads + a.gated == 0u && b.norms == 2u && b.heads == (turns ? 1u : 0u) && b.gated == 1u,
              "the fused kernels of " + what);
    }
    const ge::LayerOpNode* last = find_op(on.graph.epilogue_ops(), "final_norm");
    check(last != nullptr && std::get<ge::OpNormPayload>(last->payload).kernel_name == kNorms,
          "the final norm takes the last layer's post norm" + at);
    const ge::LayerOpNode* first = find_op(on.graph.layers()[0].ops, "pre_mixer_norm");
    check(first != nullptr && std::get<ge::OpNormPayload>(first->payload).kernel_name == "rms_norm_bf16",
          "the first layer's norm has nothing before it" + at);
}

void test_switch(const std::string& text) {
    Compiled unset, off, by_env, norms, heads, gate, bad;
    unsetenv("BANZ_CORE_FUSE_LAUNCHES");
    compile_text(text, 1u, "", unset);
    compile_text(text, 1u, "0", off);
    check(unset.ok && listing(unset.graph) == listing(off.graph) && listing(off.graph).find(kNorms) == std::string::npos,
          "without the switch the graph is as before");
    setenv("BANZ_CORE_FUSE_LAUNCHES", "norms,gate", 1);
    compile_text(text, 1u, "", by_env);
    unsetenv("BANZ_CORE_FUSE_LAUNCHES");
    const Launches e = step_launches(by_env, 1u, 1);
    check(by_env.ok && e.norms == 2u && e.heads == 0u && e.gated == 1u && e.vector == 6u, "the environment picks parts");
    compile_text(text, 1u, "norms", norms);
    compile_text(text, 1u, "heads", heads);
    compile_text(text, 1u, "gate", gate);
    check(step_launches(norms, 1u, 1).vector == 7u && step_launches(heads, 1u, 1).vector == 8u &&
              step_launches(gate, 1u, 1).vector == 8u,
          "each part alone: norms save 2, heads 1, the gate 1");
    Compiled all, quant;
    compile_text(text, 1u, "1", all);
    compile_text(text, 1u, "quant", quant);
    check(all.ok && listing(all.graph).find("banz_row_quant_cut_bf16") == std::string::npos, "quant is not in 1");
    check(quant.ok && listing(quant.graph) == listing(off.graph), "quant leaves a graph without row quants as it was");
    banz::core::StepFusions act;
    std::string             why;
    check(banz::core::step_fusions_from("act", act, &why) && act.act && act.quant && !act.norms, "act brings the cut quants with it");
    check(banz::core::step_fusions_from("1", act, &why) && !act.act && !act.quant, "act is not in 1");
    compile_text(text, 1u, "norms,gates", bad);
    check(!bad.ok && any_error_names(bad.rep.errors, "gates"), "an unknown part is refused by its name");
}

// A shape a fused kernel does not take keeps its own launches.
void test_shapes(const std::string& text) {
    struct Edit {
        const char *from, *to, *kernel, *what;
    };
    for (const Edit& e : {Edit{"\"hidden_size\": 1024", "\"hidden_size\": 8192", kNorms, "a stream wider than the core keeps"},
                          Edit{"\"rotary_dim\": 128", "\"rotary_dim\": 64", kHeads, "a rope over half a head"},
                          Edit{"\"per_head_no_weight\"", "\"per_head\"", kHeads, "head norms with a weight"},
                          Edit{"\"attention_output_gate\": true", "\"attention_output_gate\": false", kGated, "no gate"}}) {
        Compiled          off, on;
        const std::string edited = replaced(text, e.from, e.to);
        compile_text(edited, 1u, "0", off);
        compile_text(edited, 1u, "1", on);
        check(!edited.empty() && off.ok == on.ok && listing(on.graph).find(e.kernel) == std::string::npos,
              std::string("not fused: ") + e.what + " " + on.err);
    }
}

void test_other_models(const std::string& models) {
    uint32_t same = 0u, fused = 0u;
    for (const auto& entry : std::filesystem::directory_iterator(models)) {
        if (entry.path().extension() != ".json" || entry.path().stem() == "schema") continue;
        const std::string text = read_text(entry.path().string());
        Compiled          off, on;
        compile_text(text, 0u, "0", off);
        compile_text(text, 0u, "1", on);
        const bool around = off.spec.norm.placement == "pre_and_post" && off.spec.residual.kind != "mHC";
        const bool equal  = listing(off.graph) == listing(on.graph) && off.ok == on.ok;
        (equal ? same : fused) += 1u;
        check(equal || around, "only a model with norms around its blocks changes: " + entry.path().stem().string());
    }
    std::printf("shipped specs: %u the same with the switch on, %u fused\n", same, fused);
    check(same >= 5u, "the other shipped models compile to the same graph with the switch on");
}

void test_weights(const std::string& text) {
    Compiled c;
    compile_text(text, 1u, "1", c);
    if (!c.ok) return check(false, "weights: compiles " + c.err);
    ge::BnzwWeightMap map;
    const auto        layer = [](uint32_t l, const char* n) { return "model.layers." + std::to_string(l) + "." + n; };
    for (uint32_t l = 0u; l < 8u; ++l) {
        for (const char* n : {"input_layernorm.weight", "post_attention_layernorm.weight",
                              "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight"}) {
            map.by_name[layer(l, n)] = ge::BnzwTensorView{0x1000ull, 2048ull, ge::BnzwDType::BF16, {1024}};
        }
    }
    map.by_name["model.norm.weight"] = ge::BnzwTensorView{0x1000ull, 2048ull, ge::BnzwDType::BF16, {1024}};
    c.graph.bind_weights(map, nullptr);
    const auto bound = [&](const std::vector<ge::LayerOpNode>& ops, const char* op, const char* slot) {
        const ge::LayerOpNode* n = find_op(ops, op);
        const auto*            b = n ? c.graph.weight_bindings().find(n->node_id, slot) : nullptr;
        return b ? b->tensor_name : std::string();
    };
    const auto& two = c.graph.layers()[2].ops;
    check(bound(two, "pre_mixer_norm", "post_weight") == layer(1u, "post_feedforward_layernorm.weight") &&
              bound(two, "pre_mixer_norm", "weight") == layer(2u, "input_layernorm.weight"),
          "weights: the norm before the mixer takes the layer before's post FFN norm and its own");
    check(bound(two, "pre_ffn_norm", "post_weight") == layer(2u, "post_attention_layernorm.weight") &&
              bound(two, "pre_ffn_norm", "weight") == layer(2u, "pre_feedforward_layernorm.weight"),
          "weights: the norm before the FFN takes its own layer's post attention norm");
    check(bound(c.graph.epilogue_ops(), "final_norm", "post_weight") == layer(7u, "post_feedforward_layernorm.weight") &&
              bound(c.graph.epilogue_ops(), "final_norm", "weight") == "model.norm.weight",
          "weights: the final norm takes the last layer's post FFN norm");
}

bool bind_launch(const ge::LayerOpNode* node, const char* kernel, const gb::TensorTable& t, uint32_t rows,
                 ge::TpcLaunchParams& p, std::string& err) {
    gb::OpBindInput in;
    in.node = node, in.kernel = kernel, in.rows = rows, in.seqs = rows, in.tensors = &t;
    return gb::bind_op(in, gb::KernelImage{0x5000000000ull, 0xabcdull, false}, p, &err);
}

gb::TensorTable addresses(std::initializer_list<const char*> names) {
    gb::TensorTable t;
    uint64_t        at = 0x10000000ull;
    for (const char* n : names) t.va(n, at += 0x1000000ull);
    return t;
}

void test_norm_launch(const Compiled& c) {
    const auto t = addresses({"x", "residual", "post_gamma", "gamma", "residual_out", "norm_out"});
    ge::TpcLaunchParams p;
    std::string         err;
    bool ok = bind_launch(find_op(c.graph.layers()[1].ops, "pre_ffn_norm"), kNorms, t, 3u, p, err);
    check(ok && p.srfs == std::vector<uint32_t>{gb::f2u(1e-8f), gb::f2u(1.0f), gb::f2u(1e-5f), gb::f2u(1.0f)},
          "norms: both eps and both offsets " + err);
    check(ok && p.tensors.size() == 6u && p.tensors[0].dim_0_size == 1024u && p.tensors[0].dim_1_size == 3u &&
              p.tensors[2].dim_0_size == 1024u && p.grid_size[0] == 3u,
          "norms: width and rows");
    ok = bind_launch(find_op(c.graph.epilogue_ops(), "final_norm"), kNorms, t, 1u, p, err);
    check(ok && p.srfs[1] == gb::f2u(1.0f) && p.srfs[3] == gb::f2u(0.0f), "norms: the final norm keeps its own offset");
}

void test_head_launch(const Compiled& c) {
    const ge::LayerOpNode* n = find_op(c.graph.layers()[1].ops, "attn_causal_paged");
    auto t = addresses({"q", "k", "positions", "q_out", "k_out"});
    t.view("table", gb::tensor_2d(0xb000000ull, ge::kTpcDtFp32, 128u, 4096u));
    ge::TpcLaunchParams p;
    std::string         err;
    bool ok = bind_launch(n, kHeads, t, 3u, p, err);
    check(ok && p.tensors.size() == 6u && p.tensors[0].dim_1_size == 8u && p.tensors[1].dim_1_size == 2u &&
              p.tensors[0].dim_2_size == 3u && p.srfs == std::vector<uint32_t>{gb::f2u(1e-5f), 1u, 0u} &&
              p.grid_size[0] == 10u && p.grid_size[1] == 3u,
          "heads: 8 query and 2 key heads of 3 rows, turned " + err);
    const auto ring = gb::tensor_4d(0xc000000ull, ge::kTpcDtBf16, 256u, 2176u, 1u, 4u);
    t.va("v", 0xe000000ull).va("row_slots", 0xf000000ull);
    t.view("k_ring", ring).view("v_ring", ring);
    ok = bind_launch(n, kHeads, t, 3u, p, err);
    check(ok && p.tensors.size() == 10u && p.srfs[2] == 1u, "heads: both rings given, both are written " + err);
    t.view("k_ring", gb::tensor_4d(0xc000000ull, ge::kTpcDtBf16, 128u, 2176u, 1u, 4u));
    check(!bind_launch(n, kHeads, t, 3u, p, err) && err.find("k_ring") != std::string::npos, "heads: a ring too narrow is refused");
    t.view("k_ring", ring).view("q", gb::tensor_3d(0x1000000ull, ge::kTpcDtBf16, 64u, 16u, 3u));
    check(!bind_launch(n, kHeads, t, 3u, p, err) && err.find("'q'") != std::string::npos, "heads: rows of 64 are refused");
}

void test_gate_launch(const Compiled& c) {
    const ge::LayerOpNode* n = find_op(c.graph.layers()[1].ops, "attn_causal_paged");
    auto t = addresses({"q", "seq_meta", "mask_or_indices", "out", "out_lse", "gate"});
    t.view("k_cache", gb::tensor_4d(0x6000000ull, ge::kTpcDtBf16, 128u, 128u, 2u, 4u));
    t.view("v_cache", gb::tensor_4d(0x7000000ull, ge::kTpcDtBf16, 128u, 128u, 2u, 4u));
    t.view("block_tables", gb::tensor_2d(0x8000000ull, ge::kTpcDtInt32, 4u, 3u));
    ge::TpcLaunchParams p;
    std::string         err;
    const bool ok = bind_launch(n, kGated, t, 3u, p, err);
    check(ok && p.tensors.size() == 9u && p.tensors[8].dim_0_size == 128u && p.tensors[8].dim_1_size == 8u &&
              p.tensors[8].dim_2_size == 3u && p.srfs[5] == 0u,
          "gate: one value a query value, after out_lse " + err);
    t.view("gate", gb::tensor_3d(0x9000000ull, ge::kTpcDtBf16, 64u, 8u, 3u));
    check(!bind_launch(n, kGated, t, 3u, p, err) && err.find("gate") != std::string::npos, "gate: a narrow gate is refused");
    t.va("gate", 0x9000000ull);
    t.i32("emit_unnormalized", 1);
    t.view("out", gb::tensor_3d(0x4000000ull, ge::kTpcDtFp32, 128u, 8u, 3u));
    check(!bind_launch(n, kGated, t, 3u, p, err), "gate: the split form is refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const std::string text = read_text(std::string(argv[1]) + "/dense_gated_form.json");
    test_counts(text, 1u);
    test_counts(text, 4u);
    test_switch(text);
    test_shapes(text);
    test_other_models(argv[2]);
    test_weights(text);
    Compiled c;
    compile_text(text, 1u, "1", c);
    check(c.ok, "launches: compiles " + c.err);
    if (c.ok) {
        test_norm_launch(c);
        test_head_launch(c);
        test_gate_launch(c);
    }
    std::printf("SUMMARY core_step_fusions: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
