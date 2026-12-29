// SPDX-License-Identifier: Apache-2.0
// The compiler's use of the per layer position plan (engine/include/banz/core/attention/layer_position_plan.hpp, its
// own test engine/tests/test_core_layer_position_plan.cpp; museglim S5): dimensions.attention.layer_rope_theta read, a
// global layer (theta 0) compiled without rotation, a window layer with its own theta and its window, refusals by key,
// and today's specs compiled as before. Takes the models folder.
#include "banz/layer_graph.hpp"
#include "spec_text_util.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace spec_text;

const char* const kRopeTail = "rope_tail_bf16";
const char* const kListKey  = "dimensions.attention.layer_rope_theta";

struct Compiled {
    bool                          ok = false;
    std::string                   err;
    ge::ModelGraphSpec            spec{};
    ge::LayerGraph                graph{};
    ge::CompileVerificationReport rep{};
};

Compiled compile_text(const std::string& text, uint32_t tp) {
    Compiled c;
    if (text.empty() || !ge::ModelGraphSpec::parse_json(text, c.spec, &c.err)) return c;
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(tp, 0u);
    opts.plan_only          = true;  // positions, not the rope order (engine/tests/test_core_rope_order.cpp)
    c.ok                    = ge::LayerGraph::compile(c.spec, opts, c.graph, &c.rep);
    return c;
}

const ge::OpAttentionPayload* attention_of_layer(const ge::LayerGraph& g, uint32_t layer) {
    for (const auto& lp : g.layers()) {
        if (lp.logical_layer_id != layer) continue;
        for (const auto& op : lp.ops) {
            if (const auto* ap = std::get_if<ge::OpAttentionPayload>(&op.payload)) return ap;
        }
    }
    return nullptr;
}

bool unread(const ge::ModelGraphSpec& spec, const std::string& prefix) {
    return std::any_of(spec.unhandled_keys.begin(), spec.unhandled_keys.end(),
                       [&](const std::string& k) { return k.rfind(prefix, 0) == 0; });
}

// One value a layer: 10000 on the window layers, 0 on the global ones (layers 5, 11, ..., 41 of 42).
std::string listed_thetas() {
    std::string out = "\"layer_rope_theta\": [";
    for (uint32_t l = 0u; l < 42u; ++l) out += std::string(l ? ", " : "") + ((l % 6u == 5u) ? "0.0" : "10000.0");
    return out + "], ";
}

// The windowed spec with global layers as it is today: every layer rotates with rope.theta, window layers read 1024.
void test_compile_unchanged(const std::string& base) {
    const Compiled c = compile_text(base, 2u);
    const ge::OpAttentionPayload* w = attention_of_layer(c.graph, 0u);
    const ge::OpAttentionPayload* g = attention_of_layer(c.graph, 5u);
    check(c.ok && w != nullptr && g != nullptr, "windowed spec compiles at TP2: " + c.err);
    if (w == nullptr || g == nullptr) return;
    check(w->has_rope && w->rope_table.theta == 1000000.0 && w->sliding_window == 1024u,
          "no list: window layer 0 rotates with rope.theta 1e6 and reads its window 1024");
    check(g->has_rope && g->rope_table.theta == 1000000.0 && g->sliding_window == 0u,
          "no list: global layer 5 rotates with rope.theta 1e6 and reads every key");
}

void test_compile_listed(const std::string& base) {
    for (const uint32_t tp : {1u, 2u}) {
        const Compiled c = compile_text(insert_after_brace(base, "\"attention\": {", listed_thetas()), tp);
        const ge::OpAttentionPayload* w = attention_of_layer(c.graph, 0u);
        const ge::OpAttentionPayload* g = attention_of_layer(c.graph, 5u);
        const std::string at = " (TP" + std::to_string(tp) + ")";
        check(c.ok && w != nullptr && g != nullptr, "windowed spec with a theta a layer compiles" + at + ": " + c.err);
        check(!unread(c.spec, kListKey) && c.spec.attention.layer_rope_theta.size() == 42u,
              "the parser reads dimensions.attention.layer_rope_theta (42 values)" + at);
        if (w == nullptr || g == nullptr) continue;
        check(w->has_rope && w->rope_table.theta == 10000.0 && w->sliding_window == 1024u,
              "list: window layer 0 rotates with its own theta 10000 and reads its window 1024" + at);
        check(!g->has_rope && !has(g->kernels, kRopeTail) && g->sliding_window == 0u,
              "list: global layer 5 (theta 0) compiles without rotation and reads every key" + at);
    }
}

void test_compile_refused(const std::string& base) {
    const std::string anchor = "\"attention\": {";
    const Compiled shorter = compile_text(insert_after_brace(base, anchor, "\"layer_rope_theta\": [10000.0, 0.0], "), 2u);
    check(!shorter.ok && any_error_names(shorter.rep.errors, std::string(kListKey) + ": position plan: "
                                                             "layer_rope_theta has 2 values for 42 layers"),
          "a list of 2 values for 42 layers is refused by key");
    std::string text = insert_after_brace(base, anchor, "\"layer_rope_theta\": \"10000\", ");
    const Compiled not_list = compile_text(text, 2u);
    check(!not_list.ok && any_error_names(not_list.rep.errors, kListKey), "a theta list that is not a list is refused");
    std::string off = insert_after_brace(base, anchor, listed_thetas());
    const size_t at = off.find("\"enabled\": true", off.find("\"rope\": {"));
    if (at != std::string::npos) off.replace(at, 15, "\"enabled\": false");
    const Compiled rope_off = compile_text(off, 2u);
    check(at != std::string::npos && !rope_off.ok &&
              any_error_names(rope_off.rep.errors, std::string(kListKey) + " rotates layers but rope.enabled is false"),
          "a rotating list with rope off is refused by key");
}

// A layer without rotation is refused on an MLA spec (its latent row rope ops rotate always).
void test_mla_refused(const std::string& models_dir) {
    std::string thetas = "\"layer_rope_theta\": [";
    Compiled    ds     = compile_text(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), 4u);
    for (uint32_t l = 0u; l < ds.spec.num_hidden_layers; ++l) thetas += std::string(l ? ", " : "") + (l ? "10000.0" : "0.0");
    thetas += "], ";
    const Compiled c = compile_text(
        insert_after_brace(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), "\"attention\": {", thetas), 4u);
    check(!c.ok && any_error_names(c.rep.errors, "a layer without rotation (0) is built for plain attention only"),
          "DeepSeek 1214 with a theta 0 layer is refused by key");
}

// A q and k norm form the graph does not know is refused by key, not built as another form.
void test_unknown_qk_norm_refused(const std::string& base) {
    std::string text = base;
    const size_t at  = text.find("\"qk_norm_type\": \"per_head\"");
    if (at != std::string::npos) text.replace(at, 26, "\"qk_norm_type\": \"per_row\"");
    const Compiled c = compile_text(text, 2u);
    check(at != std::string::npos && !c.ok &&
              any_error_names(c.rep.errors, "dimensions.norm.qk_norm_type per_row is not built"),
          "an unknown qk_norm_type is refused by key");
}

// Today's two live specs give no list: every attention layer keeps its class theta and its rope.
void test_live_specs_unchanged(const std::string& models_dir) {
    const Compiled ds = compile_text(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), 4u);
    const ge::OpAttentionPayload* w = attention_of_layer(ds.graph, 0u);
    const ge::OpAttentionPayload* s = attention_of_layer(ds.graph, 2u);
    check(ds.ok && ds.spec.attention.layer_rope_theta.empty() && w != nullptr && s != nullptr &&
              w->rope_table.theta == 10000.0 && s->rope_table.theta == 160000.0 && w->has_rope && s->has_rope,
          "DeepSeek 1214: no list, window layer theta 10000, compressed layer theta 160000, both rotate");
    const Compiled q = compile_text(read_text(models_dir + "/qwen4_35b_a3b.json"), 4u);
    check(q.ok && q.spec.attention.layer_rope_theta.empty(), "Qwen4: no list, compiles as before: " + q.err);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string models_dir = argc > 1 ? argv[1] : "models";
    const std::string base       = read_text(models_dir + "/diffusion_gemma.json");
    test_compile_unchanged(base);
    test_compile_listed(base);
    test_compile_refused(base);
    test_mla_refused(models_dir);
    test_unknown_qk_norm_refused(base);
    test_live_specs_unchanged(models_dir);
    std::printf("SUMMARY layer_position_plan: %d failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
