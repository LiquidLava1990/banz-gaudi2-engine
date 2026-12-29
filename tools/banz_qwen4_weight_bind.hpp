// The Qwen4 weight load of one card, for 1, 2 and 4 cards: what the shared planner is asked for (banz/load/plan_card.hpp),
// and which engine field each planned block fills. Both Qwen4 runners and their draft layer load through it; the plan,
// the reading and the copying are the core's (banz/load/pack_load.hpp).
#pragma once

#include "banz_c2_pack_format.hpp"
#include "banz_qwen4_layers.hpp"
#include "banz_qwen4_pack_kind.hpp"
#include "banz_qwen4_weight_make.hpp"

#include "banz/bnzw_loader.hpp"
#include "banz/load/pack_load.hpp"
#include "banz/load/rules_set.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>

namespace banz::qwen4 {

// The model's dims, and what one of `world` cards holds of them.
struct WeightDims {
    static constexpr uint32_t kLayers = kLayerMix.size(), kHidden = 2048u, kWide = 4u * kHidden, kLowRank = 256u, kStreams = 4u;
    static constexpr uint32_t kExperts = 256u, kInter = 512u, kIndexerQk = 640u, kIndexerHead = 128u, kTaps = 4u;

    uint32_t inter = kInter, vocab = 248320u;
    uint32_t gdn_qkv = 8192u, gdn_z = 4096u, gdn_heads = 32u;
    uint32_t qsa_qg = 8192u, qsa_kv = 512u, qsa_q = 4096u;

    static WeightDims of(uint32_t world) {
        WeightDims d;
        for (uint32_t* v : {&d.inter, &d.vocab, &d.gdn_qkv, &d.gdn_z, &d.gdn_heads, &d.qsa_qg, &d.qsa_q}) *v /= world;
        d.qsa_kv = std::max(256u, d.qsa_kv / world); // a card holds one key and value head at least
        return d;
    }
};

inline constexpr uint64_t bf16_bytes(uint64_t rows, uint64_t cols = 1u) noexcept { return rows * cols * 2u; }
inline std::string layer_prefix(uint32_t l) { return "model.language_model.layers." + std::to_string(l) + "."; }

// ---------------------------------------------------------------- the plan
inline load::PlanInput plan_input(const std::string& pack_file, uint32_t world, uint32_t rank, load::LoadRules rules) {
    load::PlanInput in;
    in.pack              = std::filesystem::path(pack_file).parent_path().string();
    in.rank              = rank;
    in.layout            = {"TP" + std::to_string(world), world, load::ExpertSplit::BySpec};
    in.spec.model_id     = "qwen4_35b_a3b";
    in.spec.supported_tp = {1u, 2u, 4u};
    in.spec.ep_mode      = "tp_sharded_experts";
    in.spec.layers       = WeightDims::kLayers;
    in.spec.hidden       = WeightDims::kHidden;
    in.spec.experts      = WeightDims::kExperts;
    in.spec.expert_inter = WeightDims::kInter;
    for (uint32_t l = 0; l < WeightDims::kLayers; ++l) {
        if (!is_qsa_layer(l)) in.spec.recurrent_layers.push_back(l);
    }
    in.rules                 = std::move(rules);
    in.opts.dense_blocks     = true;
    in.opts.c2_scales        = false;
    in.opts.transpose_pairs  = false;
    in.budget.capacity_bytes = ~0ull >> 1; // the runner checks and allocates region by region
    return in;
}

// The kind of an opened pack for a card that holds `inter` columns of each expert.
inline PackKind pack_kind_of(const ge::BnzwLoader& pack, uint32_t inter) {
    constexpr uint32_t kDenseFp8 = banz_c2_pack::kBnzwFlagDensePerNblk128Fp8 | banz_c2_pack::kBnzwFlagDenseFusedProj;
    const uint32_t flags = pack.header().flags;
    const auto*    gate  = pack.find_entry("model.language_model.layers.0.mlp.experts.0.gate_proj.weight");
    const auto*    mixer = pack.find_entry("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    PackKind       k;
    k.n_fastest = gate != nullptr && gate->shape.size() == 2u && gate->shape[0] == int64_t(WeightDims::kHidden) &&
                  gate->shape[1] == int64_t(inter);
    k.dense_fp8 = (flags & kDenseFp8) != 0u || (mixer != nullptr && mixer->dtype == ge::BnzwDType::F8_E4M3);
    k.c2_scales = (flags & banz_c2_pack::kBnzwFlagC2PerNblk128) != 0u;
    return k;
}

inline bool has_draft_layer(const ge::BnzwLoader& pack) {
    return std::ranges::any_of(pack.manifest().tensors, [](const auto& t) { return t.name.starts_with("mtp."); });
}

// ---------------------------------------------------------------- planned blocks to engine fields
using load::Names;

template <class Hc>
void bind_mixer(Names& n, const std::string& p, Hc& hc) {
    hc.hc_norm = n.need(p + "hc_norm.weight", bf16_bytes(WeightDims::kWide));
    hc.w_down  = n.need(p + "input_mix_weight_down.weight", bf16_bytes(WeightDims::kLowRank, WeightDims::kWide));
    hc.w_up    = n.need(p + "input_mix_weight_up.weight", bf16_bytes(WeightDims::kWide, WeightDims::kLowRank));
}

template <class Lw>
void bind_linear_attention(Names& n, const std::string& p, const WeightDims& d, Lw& w) {
    constexpr uint32_t H = WeightDims::kHidden;
    w.gdn_qkvz = n.need_pair(p + "in_proj_qkv.weight", bf16_bytes(d.gdn_qkv, H), p + "in_proj_z.weight", bf16_bytes(d.gdn_z, H));
    w.gdn_ab   = n.need_pair(p + "in_proj_a.weight", bf16_bytes(d.gdn_heads, H), p + "in_proj_b.weight", bf16_bytes(d.gdn_heads, H));
    w.gdn_norm = n.need(p + "norm.weight", bf16_bytes(128u));
    w.gdn_out  = n.need(p + "out_proj.weight", bf16_bytes(H, d.gdn_z));
}

template <class Lw>
void bind_full_attention(Names& n, const std::string& p, const WeightDims& d, Lw& w) {
    constexpr uint32_t H = WeightDims::kHidden;
    w.qsa_q      = n.need(p + "q_proj.weight", bf16_bytes(d.qsa_qg, H));
    w.qsa_k      = n.need(p + "k_proj.weight", bf16_bytes(d.qsa_kv, H));
    w.qsa_v      = n.need(p + "v_proj.weight", bf16_bytes(d.qsa_kv, H));
    w.qsa_q_norm = n.need(p + "q_norm.weight", bf16_bytes(256u));
    w.qsa_k_norm = n.need(p + "k_norm.weight", bf16_bytes(256u));
    w.qsa_o      = n.need(p + "o_proj.weight", bf16_bytes(H, d.qsa_q));
    // The sparse indexer is optional: without it the layer attends to every token.
    w.indexer.index_qk_proj = n.find(p + "indexer.index_qk_proj.weight", bf16_bytes(WeightDims::kIndexerQk, H));
    w.indexer.q_layernorm   = n.find(p + "indexer.q_layernorm.weight", bf16_bytes(WeightDims::kIndexerHead));
    w.indexer.k_layernorm   = n.find(p + "indexer.k_layernorm.weight", bf16_bytes(WeightDims::kIndexerHead));
}

// Router and shared expert. The planner joins the shared gate and up matrices when the pack keeps them apart (JoinRule).
template <class Lw>
void bind_mlp(Names& n, const std::string& p, const WeightDims& d, Lw& w) {
    constexpr uint32_t H    = WeightDims::kHidden;
    const uint64_t     half = bf16_bytes(d.inter, H);
    const std::string  s    = p + "shared_expert.";
    w.router_w   = n.need(p + "gate.weight", bf16_bytes(WeightDims::kExperts, H));
    w.sh_gate_up = n.find(s + "gate_up_proj.weight", 2u * half);
    if (w.sh_gate_up == 0u) w.sh_gate_up = n.need_pair(s + "gate_proj.weight", half, s + "up_proj.weight", half);
    w.sh_down        = n.need(s + "down_proj.weight", bf16_bytes(H, d.inter));
    w.sh_expert_gate = n.need(p + "shared_expert_gate.weight", bf16_bytes(H));
}

// The dense tensors of one layer: a layer of the model or the draft layer, the same names under another prefix.
template <class Lw>
void bind_layer(Names& n, const std::string& p, const WeightDims& d, bool full_attention, Lw& w) {
    w.is_qsa = full_attention;
    for (auto [part, hc] : {std::pair{"attn_hyper_connection.", &w.attn_hc}, std::pair{"mlp_hyper_connection.", &w.mlp_hc}}) {
        bind_mixer(n, p + part, *hc);
        hc->w_inj = n.need(p + part + "block_inject_weight.weight", bf16_bytes(WeightDims::kStreams, WeightDims::kWide));
    }
    if (full_attention) bind_full_attention(n, p + "self_attn.", d, w);
    else bind_linear_attention(n, p + "linear_attn.", d, w);
    bind_mlp(n, p + "mlp.", d, w);
}

// One layer's routed experts: each group starts at expert 0's block.
template <class Lw>
void bind_experts(Names& n, uint32_t layer, const WeightDims& d, Lw& w) {
    const std::string e0 = "L" + std::to_string(layer) + ".E0.";
    const uint64_t    wb = uint64_t(WeightDims::kHidden) * d.inter, sb = wb / (128u * 128u) * 4u;
    w.w_gate_up_T = n.need(e0 + "gate_up", 2u * wb);
    w.s_gate_up_T = n.need(e0 + "gate_up_scale", 2u * sb);
    w.w_down_T    = n.need(e0 + "down", wb);
    w.s_down_T    = n.need(e0 + "down_scale", sb);
}

// `field` of every mixer from its block in a mixer region; `part` is "up" or "down", `tail` the block's suffix.
template <class Engine, class Hc>
void bind_mixer_field(Names& n, const char* part, const char* tail, uint64_t bytes, uint64_t Hc::*field, Engine& e) {
    const std::string name = std::string("input_mix_weight_") + part + ".weight" + tail;
    for (uint32_t l = 0; l < WeightDims::kLayers; ++l) {
        e.layers[l].attn_hc.*field = n.need(layer_prefix(l) + "attn_hyper_connection." + name, bytes);
        e.layers[l].mlp_hc.*field  = n.need(layer_prefix(l) + "mlp_hyper_connection." + name, bytes);
    }
    e.final_hc.*field = n.need("model.language_model.hyper_connection_mixer." + name, bytes);
}

// ---------------------------------------------------------------- the load's steps, one card allocation each
// Dense tensors of the model as stored. `opt` gives the threads and, for patched tensors, their producer.
template <class Engine>
bool load_dense(load::PackLoad& load, const WeightDims& d, load::StreamOptions opt, bool check_crc, Engine& e, std::string* err) {
    opt.zero_gaps = false;
    if (!load.place("own", e.dense_arena, err) || !load.fill("own", opt, err, check_crc)) return false;
    constexpr uint32_t H = WeightDims::kHidden;
    Names              n(load, "own");
    e.embed_w   = n.need("model.language_model.embed_tokens.weight", bf16_bytes(248320u, H));
    e.lm_head_w = n.need("lm_head.weight", bf16_bytes(d.vocab, H));
    bind_mixer(n, "model.language_model.hyper_connection_mixer.", e.final_hc);
    const std::string p = layer_prefix(1u) + "ple.";
    e.ple_w.key_proj    = n.need(p + "key_proj.weight", bf16_bytes(WeightDims::kWide, H));
    e.ple_w.value_proj  = n.need(p + "value_proj.weight", bf16_bytes(H, H));
    e.ple_w.norm_key    = n.need(p + "norm_key.weight", bf16_bytes(WeightDims::kWide));
    e.ple_w.norm_query  = n.need(p + "norm_query.weight", bf16_bytes(WeightDims::kWide));
    e.ple_w.norm_conv   = n.need(p + "norm_conv.weight", bf16_bytes(WeightDims::kWide));
    for (uint32_t l = 0; l < WeightDims::kLayers; ++l) {
        bind_layer(n, layer_prefix(l), d, is_qsa_layer(l), e.layers[l]);
    }
    return n.ok(err);
}

// The tables made from small tensors: conv taps transposed, A_log and dt_bias as FP32, the rotary table.
template <class Engine>
bool load_prep(load::PackLoad& load, const WeightDims& d, load::StreamOptions opt, bool check_crc, Engine& e, std::string* err) {
    opt.computed           = make_rope_table;
    opt.computed_any_order = true;
    if (!load.place("prep", e.prep_arena, err) || !load.fill("prep", opt, err, check_crc)) return false;
    Names n(load, "prep");
    e.ple_w.conv_t = n.need(layer_prefix(1u) + "ple.conv1d.weight", bf16_bytes(WeightDims::kTaps, WeightDims::kWide));
    for (uint32_t l = 0; l < WeightDims::kLayers; ++l) {
        if (is_qsa_layer(l)) continue;
        const std::string p = layer_prefix(l) + "linear_attn.";
        e.layers[l].gdn_conv_t      = n.need(p + "conv1d.weight", bf16_bytes(WeightDims::kTaps, d.gdn_qkv));
        e.layers[l].gdn_a_log_f32   = n.need(p + "A_log", d.gdn_heads * 4u);
        e.layers[l].gdn_dt_bias_f32 = n.need(p + "dt_bias", d.gdn_heads * 4u);
    }
    const load::Block* rope = load.block("prep", "rope_table");
    e.rope_table_va         = rope != nullptr ? n.need("rope_table", rope->bytes) : 0u;
    return n.ok(err);
}

// The routed experts: gate and up rows side by side, down as stored, their scales the same way.
template <class Engine>
bool load_experts(load::PackLoad& load, const WeightDims& d, const load::StreamOptions& opt, bool check_crc, Engine& e,
                  std::string* err) {
    if (!load.place("experts", e.expert_arena, err) || !load.fill("experts", opt, err, check_crc)) return false;
    Names n(load, "experts");
    for (uint32_t l = 0; l < WeightDims::kLayers; ++l) bind_experts(n, l, d, e.layers[l]);
    return n.ok(err);
}

// A region of 81 BF16 mixer tables into `arena`, `field` bound to each. False when a copy failed; a card without room
// for it leaves `arena` empty and `field` 0, which its users read as "not there".
template <class Engine, class Hc>
bool load_mixers(load::PackLoad& load, const char* region, const char* part, const load::StreamOptions& opt,
                 ge::HbmAlloc& arena, uint64_t Hc::*field, Engine& e, std::string* err) {
    if (!load.place(region, arena, nullptr)) return true;
    if (!load.fill(region, opt, err)) return false;
    Names n(load, region);
    bind_mixer_field(n, part, "", bf16_bytes(WeightDims::kWide, WeightDims::kLowRank), field, e);
    return n.ok(err);
}

// The draft layer's weights into its two placed regions.
template <class Dense, class Lw>
bool load_draft(load::PackLoad& load, const WeightDims& d, load::StreamOptions opt, bool check_crc, Dense& m, Lw& w,
                std::string* err) {
    if (!load.fill("experts", opt, err, check_crc)) return false;
    opt.zero_gaps = false;
    if (!load.fill("own", opt, err, check_crc)) return false;
    constexpr uint32_t H = WeightDims::kHidden, wide = WeightDims::kWide, low = WeightDims::kLowRank;
    Names              n(load, "own"), x(load, "experts");
    m.pre_fc_norm_embedding = n.need("mtp.pre_fc_norm_embedding.weight", bf16_bytes(H));
    m.pre_fc_norm_hidden    = n.need("mtp.pre_fc_norm_hidden.weight", bf16_bytes(wide));
    m.fc_embedding          = n.need("mtp.fc_embedding.weight", bf16_bytes(H, H));
    m.fc_hidden             = n.need("mtp.fc_hidden.weight", bf16_bytes(H, H));
    m.mixer_hc_norm         = n.need("mtp.hyper_connection_mixer.hc_norm.weight", bf16_bytes(wide));
    m.mixer_w_down          = n.need("mtp.hyper_connection_mixer.input_mix_weight_down.weight", bf16_bytes(low, wide));
    m.mixer_w_up            = n.need("mtp.hyper_connection_mixer.input_mix_weight_up.weight", bf16_bytes(wide, low));
    w                       = Lw{};
    bind_layer(n, "mtp.layers.0.", d, true, w);
    bind_experts(x, 0u, d, w);
    return n.ok(err) && x.ok(err);
}

} // namespace banz::qwen4
