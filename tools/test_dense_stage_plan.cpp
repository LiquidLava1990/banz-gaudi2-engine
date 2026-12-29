// CTest core_dense_stage_plan: the dense FFN stage and the attention output gate of one layer on one card, from the
// spec numbers only (any model). The four matrix jobs (QKV with its gate columns, O, gate and up, down), the gate form
// (per element as today's layer graph and sigmoid_mul_bf16 take it, or one value a head), KV heads split or copied when
// there are fewer than cards, whole FP8 weight blocks a card, and the two sums a layer at TP above 1. No card.
#include "banz/core/ffn/dense_stage_plan.hpp"

#include <cstdio>
#include <string>

namespace {

using banz::core::ffn::DenseStagePlan;
using banz::core::ffn::OutputGate;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

// A dense, windowed, gated form: hidden 6656, FFN 19968, 32 query and 2 KV heads of 128, one gate value a head.
::ge::ModelGraphSpec form(const char* gate_type) {
    ::ge::ModelGraphSpec s{};
    s.hidden_size                         = 6656u;
    s.num_hidden_layers                   = 52u;
    s.attention.num_attention_heads       = 32u;
    s.attention.num_key_value_heads       = 2u;
    s.attention.head_dim                  = 128u;
    s.attention.attention_output_gate     = gate_type != nullptr;
    s.attention.output_gate_type          = gate_type != nullptr ? gate_type : "";
    s.ffn.dense_intermediate_size         = 19968u;
    s.ffn.activation                      = "swiglu";
    return s;
}

void check_gate_form() {
    namespace ff = banz::core::ffn;
    std::string err;
    check(ff::output_gate_form(form(nullptr).attention, err) == OutputGate::kNone && err.empty(), "no gate");
    check(ff::output_gate_form(form("sigmoid").attention, err) == OutputGate::kPerElement, "sigmoid: per element");
    check(ff::output_gate_form(form("SIGMOID").attention, err) == OutputGate::kPerElement, "case as layer graph");
    check(ff::output_gate_form(form("sigmoid_head").attention, err) == OutputGate::kPerHead, "sigmoid_head: a head");
    ::ge::AttentionSpec odd = form("tanh").attention;
    check(ff::output_gate_form(odd, err) == OutputGate::kUnknown && err.find("tanh") != std::string::npos,
          "unknown gate type refused with its name");
    check(ff::gate_cols(OutputGate::kPerHead, 8u, 128u) == 8u, "per head: a column a head");
    check(ff::gate_cols(OutputGate::kPerElement, 8u, 128u) == 1024u, "per element: heads x head width");
    check(ff::gate_cols(OutputGate::kNone, 8u, 128u) == 0u, "no gate: no columns");
}

void check_one_card() {
    namespace ff = banz::core::ffn;
    const DenseStagePlan p = ff::dense_stage_plan(form("sigmoid_head"), 1u, 128u);
    check(p.valid, "TP1 valid: " + p.why);
    check(p.q_heads_card == 32u && p.kv_heads_card == 2u && p.kv_copies == 1u, "TP1 heads");
    check(p.gate == OutputGate::kPerHead && p.gate_cols_card == 32u, "TP1 gate columns");
    check(p.qkv.k == 6656u && p.qkv.n == (32u + 4u) * 128u + 32u, "TP1 QKV job with the gate columns fused");
    check(p.o.k == 4096u && p.o.n == 6656u, "TP1 O job");
    check(p.gate_up.k == 6656u && p.gate_up.n == 2u * 19968u, "TP1 gate and up job");
    check(p.down.k == 19968u && p.down.n == 6656u, "TP1 down job");
    check(p.blocks_whole, "TP1 whole 128 blocks");
    check(p.sums_per_layer == 0u && p.sum_bytes(8u) == 0u, "TP1 no sums");
    const uint64_t want = 6656ull * 4640u + 4096ull * 6656u + 6656ull * 39936u + 19968ull * 6656u;
    check(p.weight_params_card() == want, "TP1 weights a layer: " + std::to_string(p.weight_params_card()));
    // The per element gate matches today's layer graph rule (nq_local x 2 + 2 nk_local) x head (layer_graph.cpp).
    const DenseStagePlan e = ff::dense_stage_plan(form("sigmoid"), 1u, 128u);
    check(e.valid && e.qkv.n == (32u * 2u + 2u * 2u) * 128u, "TP1 per element gate as the layer graph counts it");
}

void check_four_and_eight_cards() {
    namespace ff = banz::core::ffn;
    const DenseStagePlan p = ff::dense_stage_plan(form("sigmoid_head"), 4u, 128u);
    check(p.valid, "TP4 valid: " + p.why);
    check(p.q_heads_card == 8u && p.kv_heads_card == 1u && p.kv_copies == 2u, "TP4: one KV head a card, 2 copies");
    check(p.qkv.n == (8u + 2u) * 128u + 8u && p.o.k == 1024u, "TP4 QKV and O");
    check(p.gate_up.n == 2u * 4992u && p.down.k == 4992u, "TP4 FFN columns a card");
    check(p.blocks_whole, "TP4: 4992 = 39 blocks of 128");
    check(p.sums_per_layer == 2u && p.sum_bytes(1u) == 13312u && p.sum_bytes(8u) == 106496u, "TP4 sums");
    const DenseStagePlan q = ff::dense_stage_plan(form("sigmoid_head"), 8u, 128u);
    check(q.valid && q.kv_copies == 4u && q.down.k == 2496u, "TP8 heads and columns");
    check(!q.blocks_whole && q.why.find("2496") != std::string::npos, "TP8: 2496 cuts a 128 block, said");
    check(ff::dense_stage_plan(form("sigmoid_head"), 8u, 64u).blocks_whole, "TP8 with 64 blocks: whole");
    check(ff::dense_stage_plan(form("sigmoid_head"), 2u, 128u).valid, "TP2 valid");
}

void check_refusals() {
    namespace ff = banz::core::ffn;
    check(!ff::dense_stage_plan(form("sigmoid_head"), 3u, 128u).valid, "TP3: 32 heads do not split");
    check(!ff::dense_stage_plan(form("sigmoid_head"), 0u, 128u).valid, "TP0 refused");
    ::ge::ModelGraphSpec none = form(nullptr);
    none.ffn.dense_intermediate_size = 0u;
    const DenseStagePlan n = ff::dense_stage_plan(none, 1u, 128u);
    check(!n.valid && n.why.find("dense") != std::string::npos, "no dense FFN refused with the reason");
    ::ge::ModelGraphSpec gelu = form(nullptr);
    gelu.ffn.activation = "gelu";
    check(!ff::dense_stage_plan(gelu, 1u, 128u).valid, "an activation other than swiglu refused");
    check(!ff::dense_stage_plan(form("tanh"), 1u, 128u).valid, "unknown gate refused");
    ::ge::ModelGraphSpec kv3 = form(nullptr);
    kv3.attention.num_key_value_heads = 3u;
    check(!ff::dense_stage_plan(kv3, 4u, 128u).valid, "3 KV heads on 4 cards refused");
}

}  // namespace

int main() {
    check_gate_form();
    check_one_card();
    check_four_and_eight_cards();
    check_refusals();
    std::printf("core_dense_stage_plan: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
