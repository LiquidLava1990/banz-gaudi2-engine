// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/decoder_routes.hpp"

#include <functional>
#include <string>
#include <vector>

namespace banz::core::decoder {
namespace {

using act::OpRoute;
using act::ParamRoute;
using act::Role;
using Routes = std::vector<OpRoute>;

ParamRoute in(const char* param, const std::string& buffer) { return {param, buffer, Role::In}; }
ParamRoute out(const char* param, const std::string& buffer) { return {param, buffer, Role::Out}; }
ParamRoute step_in(const char* param, const char* buffer) { return {param, buffer, Role::StepIn}; }
ParamRoute weight(const char* param) { return {param, "", Role::Weight}; }
ParamRoute ext(const char* param) { return {param, "", Role::External}; }

// The routes that differ with the weights: BF16 GEMMs read and write BF16 rows; FP8 GEMMs read the FP8 rows and row
// scales a row quant made of `a` ("<a>8", "<a>_sc") and give FP32 the scale pass turns into `c`.
class GemmRoutes {
public:
    GemmRoutes(Routes& t, bool fp8) : t_(t), fp8_(fp8) {}

    void gemm(const std::string& op, const std::string& a, const std::string& c) {
        t_.push_back({op, "", {in("A", fp8_ ? a + "8" : a), out("C", fp8_ ? c + "32" : c)}});
        if (!fp8_) return;
        t_.push_back({op + "_scale", ge::kBlockScaleKernel,
                      {in("in", c + "32"), weight("weight_scales"), in("row_scales", a + "_sc"), out("out", c)}});
    }
    // `rows` made ready as the input `a` of gemm().
    void quant(const std::string& op, const std::string& rows, const std::string& a) {
        if (!fp8_) return;
        t_.push_back({op, ge::kRowQuantKernel,
                      {in("t_in", rows), in("t_weight", rows), out("t_out_f8", a + "8"), out("t_scales", a + "_sc")}});
        t_.push_back({op, ge::kRowQuantPlainKernel, {in("t_in", rows), out("t_codes", a + "8"), out("t_scales", a + "_sc")}});
        // Cut over the cores (step_fusions.hpp): the peaks' pass names the codes and scales, the next one writes them.
        for (const bool peaks : {true, false}) {
            const std::string at = a + "_peaks";
            t_.push_back({peaks ? op + "_peaks" : op, ge::kRowQuantCutKernel,
                          {in("t_in", rows), peaks ? out("t_peaks", at) : in("t_peaks", at), out("t_codes", a + "8"),
                           out("t_scales", a + "_sc")}});
        }
    }

private:
    Routes& t_;
    bool    fp8_;
};

OpRoute norm(const std::string& op, const std::string& x, const std::string& to) {
    return {op, "rms_norm_bf16", {in("x", x), weight("gamma"), out("norm_out", to)}};
}

// The stream plus `x`, kept in place, and its norm into `to`.
OpRoute add_norm(const std::string& op, const std::string& x, const std::string& to) {
    return {op, "residual_add_rms_norm_bf16",
            {in("x", x), in("residual", kStream), weight("gamma"), out("norm_out", to), out("residual_out", kStream)}};
}

// The norm after a part, the add and the next norm as one launch (banz/core/step_fusions.hpp): `x` is the part's output.
OpRoute norm_add_norm(const std::string& op, const std::string& x, const std::string& to) {
    return {op, ge::kNormAddNormKernel,
            {in("x", x), in("residual", kStream), weight("post_gamma"), weight("gamma"), out("norm_out", to),
             out("residual_out", kStream)}};
}

void add_heads(Routes& t, const std::string& tag, const std::string& rows) {
    t.push_back(norm(tag + "_norm", rows, rows));
    t.push_back({tag + "_rope", "rope_tail_bf16",
                 {in("input", rows), step_in("positions", kPositions), ext("table"), out("output", rows)}});
}

OpRoute ring_write(const std::string& op, const std::string& rows) {
    return {op, ge::kRingWriteKernel,
            {in("src", rows), ext("at"), ext("dst")}};
}

// One of the two passes of the ring attention; the pass over the keys leaves `out` to the one that joins the splits.
OpRoute ring_pass(const std::string& node, const std::function<ParamRoute(const char*, const std::string&)>& split) {
    return {node + "/" + ge::kRingAttnKernel, ge::kRingAttnKernel,
            {in("q", "q"), ext("k"), ext("v"), ext("table"), ext("meta"), split("part", "attn_part"),
             split("stat", "attn_stat"), out("out", "attn_o")}};
}

void add_attention(Routes& t, GemmRoutes& g) {
    g.quant("attn_in_quant", "attn_in", "attn_in");
    g.gemm("attn_q_proj", "attn_in", "q");
    g.gemm("attn_k_proj", "attn_in", "k");
    g.gemm("attn_v_proj", "attn_in", "v");
    g.gemm("attn_gate_proj", "attn_in", "gate");
    add_heads(t, "attn_q", "q");
    add_heads(t, "attn_k", "k");
    t.push_back(ring_write("attn_k_write", "k"));
    t.push_back(ring_write("attn_v_write", "v"));
    t.push_back(ring_pass("attn_causal_paged", out));
    t.push_back(ring_pass("attn_merge", in));
    t.push_back({"attn_merge/sigmoid_mul_bf16", "sigmoid_mul_bf16",
                 {in("attn", "attn_o"), in("gate", "gate"), out("out", "attn_o")}});
    g.quant("attn_o_quant", "attn_o", "attn_o");
    g.gemm("attn_o_proj", "attn_o", "attn_out");
    t.push_back({"mixer_allreduce", "", {{"X", "attn_out", Role::InOut}}});
}

void add_ffn(Routes& t, GemmRoutes& g) {
    g.quant("ffn_in_quant", "ffn_in", "ffn_in");
    g.gemm("ffn_dense_gate_up", "ffn_in", "ffn_gu");
    g.quant("ffn_act_quant", "ffn_gu", "ffn_act");  // SwiGLU, then FP8
    t.push_back({"ffn_dense_gate_up/swiglu_bf16", "swiglu_bf16", {in("gate_up", "ffn_gu"), out("output", "ffn_act")}});
    g.gemm("ffn_dense_down", "ffn_act", "ffn_out");
    t.push_back({"ffn_allreduce", "", {{"X", "ffn_out", Role::InOut}}});
}

}  // namespace

act::RouteTable decoder_routes(const ge::ModelGraphSpec& spec) {
    const bool        post = spec.norm.placement == "pre_and_post";
    const std::string attn = post ? "attn_add" : "attn_out", ffn = post ? "ffn_add" : "ffn_out";
    act::RouteTable   table;
    Routes&           t = table.ops;
    GemmRoutes        g(t, ge::select_mme_dtype(spec.hf_quantization) == ge::MmeDType::FP8_143);
    t.push_back({"embedding_lookup/hc0", "embedding_lookup_bf16",
                 {weight("emb_table"), step_in("token_ids", kTokenIds), out("out", kStream)}});
    t.push_back(norm("embedding_norm", kStream, kStream));
    t.push_back(norm("pre_mixer_norm", kStream, "attn_in"));  // the first layer: nothing to add yet
    t.push_back(add_norm("pre_mixer_norm", "prev." + ffn, "attn_in"));
    add_attention(t, g);
    t.push_back(norm("post_attn_norm", "attn_out", attn));
    t.push_back(add_norm("pre_ffn_norm", attn, "ffn_in"));
    add_ffn(t, g);
    t.push_back(norm("post_ffn_norm", "ffn_out", ffn));
    t.push_back(add_norm("final_norm", "last." + ffn, kFinal));
    t.push_back(norm_add_norm("pre_mixer_norm", "prev.ffn_out", "attn_in"));
    t.push_back(norm_add_norm("pre_ffn_norm", "attn_out", "ffn_in"));
    t.push_back(norm_add_norm("final_norm", "last.ffn_out", kFinal));
    g.quant("lm_head_quant", kFinal, kFinal);
    g.gemm("lm_head", kFinal, kLogits);
    return table;
}

}  // namespace banz::core::decoder
