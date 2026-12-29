// The forms of a dense, gated model with norms around both blocks, from the spec to the launch arguments: weightless q
// and k norms with a query factor, the weightless embedding norm, norms before and after each block with their own eps
// and weight offset, the output gate, and every value the engine cannot build refused by its key.
// Use: test_core_norm_forms <data dir> <models dir>
#include "banz/bnzw_loader.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"
#include "banz/mme_cache.hpp"
#include "banz/step_executor.hpp"
#include "spec_text_util.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace spec_text;
namespace gb = banz::binders;

struct Compiled {
    bool                          ok = false;
    std::string                   err;
    ge::ModelGraphSpec            spec{};
    ge::LayerGraph                graph{};
    ge::CompileVerificationReport rep{};
};

void compile_text(const std::string& text, uint32_t tp, Compiled& c) {
    if (!ge::ModelGraphSpec::parse_json(text, c.spec, &c.err)) return;
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(tp, 0u);
    opts.strict_spec        = true;
    opts.plan_only          = true;  // the forms, on a lowering whose loader lays no rope rows out
    c.ok                    = ge::LayerGraph::compile(c.spec, opts, c.graph, &c.rep);
    for (const auto& e : c.rep.errors) c.err += e + "; ";
}

std::string replaced(const std::string& text, const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    return at == std::string::npos ? std::string() : text.substr(0, at) + to + text.substr(at + from.size());
}

const ge::LayerOpNode* find_op(const std::vector<ge::LayerOpNode>& ops, const std::string& name) {
    for (const auto& op : ops) {
        if (op.name == name) return &op;
    }
    return nullptr;
}

// The launch of `node` with every tensor at a made up address.
bool bind(const ge::LayerOpNode& node, const char* kernel, uint32_t rows, ge::TpcLaunchParams& p, std::string& err) {
    gb::TensorTable t;
    uint64_t        at = 0x10000000ull;
    for (const char* n : {"x", "gamma", "norm_out", "residual", "residual_out", "attn", "gate", "out"}) {
        t.va(n, at += 0x1000000ull);
    }
    gb::OpBindInput in;
    in.node = &node, in.kernel = kernel, in.rows = rows, in.seqs = rows, in.tensors = &t;
    return gb::bind_op(in, gb::KernelImage{0x5000000000ull, 0xabcdull, false}, p, &err);
}

// One norm: its kernel, width, rows a token, eps and weight offset, as the launch carries them.
struct WantNorm {
    const char* op;
    bool        add;
    uint32_t    width, rows_a_token;
    float       eps, offset;
};

void check_norm(const std::vector<ge::LayerOpNode>& ops, const WantNorm& w, const std::string& at) {
    const ge::LayerOpNode* n = find_op(ops, w.op);
    const std::string      what = std::string(w.op) + at;
    check(n != nullptr, what + " is in the graph");
    if (n == nullptr) return;
    ge::TpcLaunchParams p;
    std::string         err;
    const bool ok = bind(*n, w.add ? "residual_add_rms_norm_bf16" : "rms_norm_bf16", 3u, p, err);
    check(ok && p.srfs == std::vector<uint32_t>{gb::f2u(w.eps), gb::f2u(w.offset)}, what + ": eps and offset " + err);
    check(ok && p.tensors[0].dim_0_size == w.width && p.tensors[0].dim_1_size == 3u * w.rows_a_token &&
              p.grid_size[0] == 3u * w.rows_a_token,
          what + ": width and rows");
}

void test_forms(const std::string& text, uint32_t tp) {
    Compiled c;
    compile_text(text, tp, c);
    const std::string at = " (TP" + std::to_string(tp) + ")";
    check(c.ok && c.spec.unhandled_keys.empty(), "the form compiles strict" + at + ": " + c.err);
    if (!c.ok) return;
    const uint32_t heads = 8u / tp + (tp == 1u ? 2u : 1u);
    check_norm(c.graph.prologue_ops(), {"embedding_norm", false, 1024u, 1u, 1e-5f, 0.0f}, at);
    const auto& ops = c.graph.layers()[1].ops;
    check_norm(ops, {"pre_mixer_norm", true, 1024u, 1u, 1e-5f, 1.0f}, at);
    check_norm(ops, {"attn_qk_norm", false, 128u, heads, 1e-5f, 0.0f}, at);
    check_norm(ops, {"post_attn_norm", false, 1024u, 1u, 1e-8f, 1.0f}, at);
    check_norm(ops, {"pre_ffn_norm", true, 1024u, 1u, 1e-5f, 1.0f}, at);
    check_norm(ops, {"post_ffn_norm", false, 1024u, 1u, 1e-8f, 1.0f}, at);
    // The last FFN output is still to be added to the stream, so the final norm adds it; its weight has no offset.
    check_norm(c.graph.epilogue_ops(), {"final_norm", true, 1024u, 1u, 1e-5f, 0.0f}, at);
    uint32_t gemms = 0u;
    for (const auto& op : ops) gemms += op.kind == ge::LayerOpKind::OpMmeGemm ? 1u : 0u;
    check(gemms == 4u, "4 matrix launches a layer" + at);
}

// The query factor rides in the score scale, the gate is one launch over every query value, the rope turns all 128.
void test_attention(const std::string& text) {
    Compiled c;
    compile_text(text, 1u, c);
    if (!c.ok) return check(false, "attention: compiles " + c.err);
    const ge::LayerOpNode* n = find_op(c.graph.layers()[1].ops, "attn_causal_paged");
    if (n == nullptr) return check(false, "attention node");
    ge::TpcLaunchParams p;
    std::string         err;
    check(bind(*n, "sigmoid_mul_bf16", 3u, p, err) && p.tensors[0].dim_0_size == 1024u &&
              p.tensors[1].dim_0_size == 1024u && p.srfs[0] == 0u,
          "the gate multiplies all 8 x 128 query values from its own tensor " + err);
    gb::TensorTable t;
    t.va("q", 0x1000000ull).va("seq_meta", 0x2000000ull).va("mask_or_indices", 0x3000000ull);
    t.va("out", 0x4000000ull).va("out_lse", 0x5000000ull);
    t.view("k_cache", gb::tensor_4d(0x6000000ull, ge::kTpcDtBf16, 128u, 128u, 2u, 4u));
    t.view("v_cache", gb::tensor_4d(0x7000000ull, ge::kTpcDtBf16, 128u, 128u, 2u, 4u));
    t.view("block_tables", gb::tensor_2d(0x8000000ull, ge::kTpcDtInt32, 4u, 1u));
    gb::OpBindInput in;
    in.node = n, in.kernel = "mla_dsa_attn_decode_bf16", in.tensors = &t;
    const bool ok = gb::bind_op(in, gb::KernelImage{0x5000000000ull, 0xabcdull, false}, p, &err);
    check(ok && p.srfs[0] == gb::f2u(3.87f / std::sqrt(128.0f)), "scores scale by 3.87 / sqrt(128) " + err);
    const auto      rows = gb::tensor_4d(0x9000000ull, ge::kTpcDtBf16, 128u, 8u, 1u, 1u);
    gb::TensorTable r;
    r.view("input", rows).view("output", rows).va("positions", 0xa000000ull);
    r.view("table", gb::tensor_2d(0xb000000ull, ge::kTpcDtFp32, 128u, 4096u));
    in.kernel = "rope_tail_bf16", in.tensors = &r;
    const bool rok = gb::bind_op(in, gb::KernelImage{0x5000000000ull, 0xabcdull, false}, p, &err);
    check(rok && p.srfs.size() == 3u && p.srfs[2] == 128u, "the query rope turns all 128 values of a head " + err);
}

// The step plan launches the embedding norm once and the four layer norms and the q and k norm once a layer.
void test_step_plan(const std::string& text) {
    Compiled c;
    compile_text(text, 1u, c);
    if (!c.ok) return check(false, "step plan: compiles " + c.err);
    banz::MmeCache         mme_cache{};
    ge::TpcKernelRegistry  tpc_reg{};
    ge::SramArena          sram(0x0000001000000000ULL);
    banz::StepExecConfig   cfg{};
    cfg.world_size = 1u;
    banz::StepExecutor exec(c.graph, mme_cache, tpc_reg, sram, cfg);
    banz::StepRequest  req{};
    req.decode_rows = 1u;
    uint32_t embed = 0u, layer = 0u;
    for (const auto& op : exec.compile_step_plan(req).ops) {
        embed += op.op_name == "embedding_norm" ? 1u : 0u;
        layer += op.layer_idx == 1 && op.op_name.find("_norm") != std::string::npos ? 1u : 0u;
    }
    check(embed == 1u && layer == 5u, "step plan: 1 embedding norm, 5 norm launches a layer");
}

void test_weights(const std::string& text) {
    Compiled c;
    compile_text(text, 1u, c);
    if (!c.ok) return check(false, "weights: compiles " + c.err);
    std::vector<std::string> missing;
    c.graph.bind_weights(ge::BnzwWeightMap{}, &missing);
    const std::string l = "model.layers.1.";
    for (const char* n : {"input_layernorm.weight", "post_attention_layernorm.weight",
                          "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
                          "self_attn.gate_proj.weight"}) {
        check(has(missing, l + n), std::string("weights: a layer asks for ") + n);
    }
    check(!has(missing, l + "self_attn.q_norm.weight") && !has(missing, l + "self_attn.k_norm.weight"),
          "weights: a weightless q and k norm asks for no tensor");
    ge::BnzwWeightMap map;
    for (const std::string& n : {l + "post_attention_layernorm.weight", l + "pre_feedforward_layernorm.weight"}) {
        map.by_name[n] = ge::BnzwTensorView{0x1000ull, 2048ull, ge::BnzwDType::BF16, {1024}};
    }
    c.graph.bind_weights(map, nullptr);
    for (const auto& b : c.graph.weight_bindings().bindings) {
        if (b.op_name == "pre_ffn_norm") {
            check(b.tensor_name == l + "pre_feedforward_layernorm.weight",
                  "weights: the norm before the FFN takes its own tensor, not the one after the attention");
        }
    }
}

void refused(const std::string& text, const std::string& from, const std::string& to, const std::string& key) {
    Compiled          c;
    const std::string edited = replaced(text, from, to);
    compile_text(edited, 1u, c);
    check(!edited.empty() && !c.ok && any_error_names(c.rep.errors, key), "refused by key: " + key + " <- " + to);
}

void test_refusals(const std::string& text, const std::string& models) {
    refused(text, "\"weight_offset\": 1.0", "\"weight_offset\": 0.5", "dimensions.norm.weight_offset");
    refused(text, "\"final_weight_offset\": 0.0", "\"final_weight_offset\": 2", "dimensions.norm.final_weight_offset");
    refused(text, "\"post_eps\": 1e-08", "\"post_eps\": -1", "dimensions.norm.post_eps");
    refused(text, "\"pre_and_post\"", "\"pre\"", "dimensions.norm.post_eps");
    refused(text, "\"qk_norm_eps\": 1e-05", "\"qk_norm_eps\": -1", "dimensions.norm.qk_norm_eps");
    refused(text, "\"per_head_no_weight\"", "\"per_row\"", "dimensions.norm.qk_norm_type");
    refused(text, "\"rms_no_weight\"", "\"layer_norm\"", "dimensions.norm.embedding_norm");
    refused(text, "\"query_scale\": 3.87", "\"query_scale\": 0", "dimensions.attention.query_scale");
    refused(text, "\"output_gate_type\": \"sigmoid\"", "\"output_gate_type\": \"tanh\"",
            "dimensions.attention.output_gate_type");
    refused(text, "\"final_logit_multiplier\": 0.19611613513818404", "\"final_logit_multiplier\": 0",
            "architecture.final_logit_multiplier");
    refused(insert_after_brace(text, "", "\"runner_levers\": {\"x\": true},"), "\"schema_version\": 1",
            "\"schema_version\": 1", "runner_levers");
    // An MLA model does not run these forms; asking for one is an error there, not a silent drop.
    const std::string mla = read_text(models + "/deepseek_v4_1_flash_1214.json");
    refused(mla, "\"norm\": {", "\"norm\": {\"embedding_norm\": {\"kind\": \"rms_no_weight\", \"eps\": 1e-5},",
            "dimensions.norm.embedding_norm");
    refused(mla, "\"attention\": {", "\"attention\": {\"query_scale\": 2.0,", "dimensions.attention.query_scale");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const std::string text = read_text(std::string(argv[1]) + "/dense_gated_form.json");
    test_forms(text, 1u);
    test_forms(text, 4u);
    test_attention(text);
    test_step_plan(text);
    test_weights(text);
    test_refusals(text, argv[2]);
    std::printf("SUMMARY core_norm_forms: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
