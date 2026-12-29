// What the record of a Qwen4 weight load names (--load-record <file>): every address and flag the loader sets on a runner.
// The recording card itself is the core's (banz/load/load_record.hpp).
#pragma once

#include "banz/load/load_record.hpp"

#include <cstdint>
#include <string>

namespace banz::qwen4 {

using load::LoadRecorder;

// Every address and flag load_weights_transposed sets on the engine, by name.
template <class Hc>
void record_hc(LoadRecorder& r, const std::string& p, const Hc& h) {
    r.bind(p + "hc_norm", h.hc_norm);
    r.bind(p + "w_down", h.w_down);
    r.bind(p + "w_up", h.w_up);
    r.bind(p + "w_up_T", h.w_up_T);
    if constexpr (requires { h.w_down_s2; }) r.bind(p + "w_down_s2", h.w_down_s2);
    r.bind(p + "w_inj", h.w_inj);
    if constexpr (requires { h.w_down_f8; }) {
        r.bind(p + "w_down_f8", h.w_down_f8);
        r.bind(p + "w_down_f8_sc", h.w_down_f8_sc);
        r.bind(p + "w_up_f8_i4", h.w_up_f8_i4);
        r.bind(p + "w_up_f8_sc", h.w_up_f8_sc);
        r.bind(p + "w_inj_kfast", h.w_inj_kfast);
    }
}

template <class Lw>
void record_layer(LoadRecorder& r, const std::string& p, const Lw& w) {
    const std::pair<const char*, uint64_t> named[] = {
        {"gdn_qkvz", w.gdn_qkvz}, {"gdn_ab", w.gdn_ab}, {"gdn_conv_t", w.gdn_conv_t}, {"gdn_a_log_f32", w.gdn_a_log_f32},
        {"gdn_dt_bias_f32", w.gdn_dt_bias_f32}, {"gdn_norm", w.gdn_norm}, {"gdn_out", w.gdn_out}, {"qsa_q", w.qsa_q},
        {"qsa_k", w.qsa_k}, {"qsa_v", w.qsa_v}, {"qsa_q_norm", w.qsa_q_norm},
        {"qsa_k_norm", w.qsa_k_norm}, {"qsa_o", w.qsa_o}, {"idx_qk_proj", w.indexer.index_qk_proj},
        {"idx_q_layernorm", w.indexer.q_layernorm}, {"idx_k_layernorm", w.indexer.k_layernorm}, {"router_w", w.router_w},
        {"sh_gate_up", w.sh_gate_up}, {"sh_down", w.sh_down}, {"sh_expert_gate", w.sh_expert_gate},
        {"w_gate_up_T", w.w_gate_up_T}, {"s_gate_up_T", w.s_gate_up_T}, {"w_down_T", w.w_down_T}, {"s_down_T", w.s_down_T}};
    for (const auto& [n, v] : named) r.bind(p + n, v);
    record_hc(r, p + "attn_hc.", w.attn_hc);
    record_hc(r, p + "mlp_hc.", w.mlp_hc);
}

template <class Engine>
void record_bindings(LoadRecorder& r, const Engine& e, uint32_t layers) {
    for (uint32_t l = 0; l < layers; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        record_layer(r, p, e.layers[l]);
        r.bind(p + "c2_s_gate_up", e.c2_s_gate_up[l]);
        r.bind(p + "c2_s_down", e.c2_s_down[l]);
    }
    record_hc(r, "final_hc.", e.final_hc);
    const std::pair<const char*, uint64_t> named[] = {
        {"embed_w", e.embed_w}, {"lm_head_w", e.lm_head_w}, {"rope_table_va", e.rope_table_va},
        {"lm_head_w_f8", e.lm_head_w_f8}, {"ple.key_proj", e.ple_w.key_proj}, {"ple.value_proj", e.ple_w.value_proj},
        {"ple.kv_fused", e.ple_w.kv_fused}, {"ple.norm_key", e.ple_w.norm_key}, {"ple.norm_query", e.ple_w.norm_query},
        {"ple.norm_conv", e.ple_w.norm_conv}, {"ple.conv_t", e.ple_w.conv_t}};
    for (const auto& [n, v] : named) r.bind(n, v);
    char sc[32];
    std::snprintf(sc, sizeof sc, "%a", static_cast<double>(e.lm_head_w_f8_scale));
    r.note("lm_head_w_f8_scale", sc);
    const std::pair<const char*, bool> flags[] = {
        {"pack_is_nfast", e.pack_is_nfast}, {"c2_rescaled", e.c2_rescaled}, {"loaded_c2_pack", e.loaded_c2_pack},
        {"has_lm_head_f8", e.has_lm_head_f8}, {"hc_wdown_s2_ready", e.hc_wdown_s2_ready},
        {"hc_t1_fp8_ready", e.hc_t1_fp8_ready},
        {"has_mtp_weights", e.has_mtp_weights}, {"rescale_exp15", e.rescale_exp15}};
    for (const auto& [n, v] : flags) r.note(n, v ? "1" : "0");
}

// The addresses the on demand draft layer load binds.
template <class Dense, class Lw>
void record_mtp(LoadRecorder& r, const Dense& d, const Lw& layer) {
    const std::pair<const char*, uint64_t> named[] = {
        {"pre_fc_norm_embedding", d.pre_fc_norm_embedding}, {"pre_fc_norm_hidden", d.pre_fc_norm_hidden},
        {"fc_embedding", d.fc_embedding}, {"fc_hidden", d.fc_hidden}, {"mixer_hc_norm", d.mixer_hc_norm},
        {"mixer_w_down", d.mixer_w_down}, {"mixer_w_up", d.mixer_w_up}};
    for (const auto& [n, v] : named) r.bind(std::string("mtp.") + n, v);
    record_layer(r, "mtp.L0.", layer);
}

// Every address and flag the 2 and 4 card runner's loader sets on one rank.
template <class Rank>
void record_tp_bindings(LoadRecorder& r, const Rank& e, uint32_t layers) {
    for (uint32_t l = 0; l < layers; ++l) record_layer(r, "L" + std::to_string(l) + ".", e.layers[l]);
    record_hc(r, "final_hc.", e.final_hc);
    const std::pair<const char*, uint64_t> named[] = {
        {"embed_w", e.embed_w}, {"lm_head_w", e.lm_head_w}, {"rope_table_va", e.rope_table_va},
        {"lm_head_fp8_w", e.lm_head_fp8_w}, {"ple.key_proj", e.ple_w.key_proj}, {"ple.value_proj", e.ple_w.value_proj},
        {"ple.norm_key", e.ple_w.norm_key}, {"ple.norm_query", e.ple_w.norm_query}, {"ple.norm_conv", e.ple_w.norm_conv},
        {"ple.conv_t", e.ple_w.conv_t}};
    for (const auto& [n, v] : named) r.bind(n, v);
    char sc[32];
    std::snprintf(sc, sizeof sc, "%a", static_cast<double>(e.lm_head_fp8_wscale));
    r.note("lm_head_fp8_wscale", sc);
    r.note("has_mtp_weights", e.has_mtp_weights ? "1" : "0");
    r.note("has_qsa_indexer", e.has_qsa_indexer ? "1" : "0");
    r.note("total_weight_bytes", std::to_string(e.total_weight_bytes));
}

} // namespace banz::qwen4
