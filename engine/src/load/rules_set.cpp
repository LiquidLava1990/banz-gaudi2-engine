// The rule sets and the spec adapter (banz/load/rules_set.hpp).
#include "banz/load/rules_set.hpp"

#include "banz/layer_graph.hpp"

namespace banz::load {

LoadSpec load_spec_of(const ge::ModelGraphSpec& spec) {
    LoadSpec out;
    out.model_id         = spec.model_id;
    out.supported_tp     = spec.sharding.supported_tp;
    out.ep_mode          = spec.sharding.ep_mode;
    out.layers           = spec.num_hidden_layers;
    out.hidden           = spec.hidden_size;
    out.experts          = spec.ffn.moe.n_routed_experts;
    out.expert_inter     = spec.ffn.moe.moe_intermediate_size;
    out.recurrent_layers = spec.layer_schedule.recurrent_layers;
    out.column_parallel  = spec.sharding.column_parallel;
    out.row_parallel     = spec.sharding.row_parallel;
    out.replicated       = spec.sharding.replicated;
    out.host_ram_only    = spec.sharding.host_ram_only;
    return out;
}

LoadRules rules_qwen4() {
    const std::string lp = "model.language_model.layers.{L}.";
    const std::string ex = lp + "mlp.experts.{E}.";
    LoadRules         r;
    r.dense_skip.prefixes = {"mtp."};
    r.dense_skip.contains = {".mlp.experts."};
    r.dense_skip.suffixes = {".dense_fp8_scale"};
    r.experts = {ex + "gate_proj.weight",           ex + "up_proj.weight",           ex + "down_proj.weight",
                 ex + "gate_proj.weight_scale_inv", ex + "up_proj.weight_scale_inv", ex + "down_proj.weight_scale_inv",
                 lp + "mlp.experts.c2_gate_up_scale", lp + "mlp.experts.c2_down_scale"};
    r.prep_once      = {{"model.language_model.layers.1.ple.conv1d.weight", PrepKind::ConvT}};
    r.prep_recurrent = {{lp + "linear_attn.conv1d.weight", PrepKind::ConvT},
                        {lp + "linear_attn.A_log", PrepKind::F32Vec, true},
                        {lp + "linear_attn.dt_bias", PrepKind::F32Vec, true}};
    const std::string ple = "model.language_model.layers.1.ple.";
    r.dense_first         = {ple + "key_proj.weight", ple + "value_proj.weight"};
    for (const char* t : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "linear_attn.in_proj_qkv",
                          "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "mlp.gate",
                          "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
                          "attn_hyper_connection.input_mix_weight_down", "attn_hyper_connection.block_inject_weight",
                          "mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.block_inject_weight"}) {
        r.dense_first.push_back(lp + t + ".weight");
    }
    const std::string mixer = "model.language_model.hyper_connection_mixer.";
    r.pairs.per_layer_up    = {lp + "attn_hyper_connection.input_mix_weight_up.weight",
                               lp + "mlp_hyper_connection.input_mix_weight_up.weight"};
    r.pairs.per_layer_down  = {lp + "attn_hyper_connection.input_mix_weight_down.weight",
                               lp + "mlp_hyper_connection.input_mix_weight_down.weight"};
    r.pairs.final_up        = {mixer + "input_mix_weight_up.weight"};
    r.pairs.final_down      = {mixer + "input_mix_weight_down.weight"};
    r.lm_head               = "lm_head.weight";
    r.rope_row_bytes        = 128u * 4u;
    r.host_table_files      = {"engram_host_table.bin"};
    return r;
}

LoadRules rules_draft_layer() {
    const std::string lp = "mtp.layers.{L}.";
    const std::string ex = lp + "mlp.experts.{E}.";
    const std::string sh = lp + "mlp.shared_expert.";
    LoadRules         r;
    r.own_prefixes        = {"mtp."};
    r.window_layers       = {0u};
    r.dense_skip.contains = {".mlp.experts."};
    r.experts = {ex + "gate_proj.weight",           ex + "up_proj.weight",           ex + "down_proj.weight",
                 ex + "gate_proj.weight_scale_inv", ex + "up_proj.weight_scale_inv", ex + "down_proj.weight_scale_inv", "", ""};
    r.joins   = {{sh + "gate_up_proj.weight", sh + "gate_proj.weight", sh + "up_proj.weight"}};
    return r;
}

LoadRules rules_dsv41() {
    LoadRules r;
    r.own_prefixes     = {"layers.{L}.", "embed.weight", "norm.weight", "head.weight"};
    r.foreign_prefixes = {"layers.{L}.ffn.shared_experts."};
    r.host_table_files = {"engram_host_table.bin", "engram_hash_tables.bin"};
    return r;
}

} // namespace banz::load
