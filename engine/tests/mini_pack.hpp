// The synthetic Qwen-like pack the loader tests share: names of the Qwen4 rule set, dims small enough for a unit test.
#pragma once

#include "banz/load/image_blocks.hpp"
#include "banz/load/plan_card.hpp"
#include "banz/load/rules_set.hpp"
#include "pack_writer.hpp"

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace minipack {

namespace bl = banz::load;
namespace fs = std::filesystem;
using namespace banz::testing;

constexpr uint32_t kHidden = 256, kInter = 128, kExperts = 4, kLayers = 2;
const std::string  kM = "model.language_model.";

// The synthetic Qwen-like pack: names of the Qwen4 rule set, dims small enough for a unit test.
struct Mini {
    std::vector<PackTensor> ts;
    uint32_t                seed = 1u;

    void add(const std::string& name, const char* dt, std::vector<int64_t> shape, size_t bytes) {
        ts.push_back(tensor(name, dt, std::move(shape), bytes, seed++));
    }
    const PackTensor& get(const std::string& name) const {
        return *std::find_if(ts.begin(), ts.end(), [&](const PackTensor& t) { return t.name == name; });
    }
};

void add_experts(Mini& m, const std::string& lp) {
    for (uint32_t e = 0; e < kExperts; ++e) {
        const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
        m.add(ep + "gate_proj.weight", "U8", {kHidden, kInter}, kHidden * kInter);
        m.add(ep + "up_proj.weight", "U8", {kHidden, kInter}, kHidden * kInter);
        m.add(ep + "down_proj.weight", "U8", {kInter, kHidden}, kHidden * kInter);
        m.add(ep + "gate_proj.weight_scale_inv", "F32", {2, 1}, 8);
        m.add(ep + "up_proj.weight_scale_inv", "F32", {2, 1}, 8);
        m.add(ep + "down_proj.weight_scale_inv", "F32", {1, 2}, 8);
    }
    m.add(lp + "mlp.experts.c2_gate_up_scale", "F32", {kExperts, 2}, 32);
    m.add(lp + "mlp.experts.c2_down_scale", "F32", {kExperts, 2}, 32);
}

void add_layer(Mini& m, uint32_t l) {
    const std::string lp = kM + "layers." + std::to_string(l) + ".";
    if (l == 0u) {
        m.add(lp + "linear_attn.conv1d.weight", "BF16", {4, 32}, 256);
        m.add(lp + "linear_attn.A_log", "BF16", {32}, 64);
        m.add(lp + "linear_attn.dt_bias", "F32", {32}, 128);
    }
    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
        m.add(lp + hc + "input_mix_weight_up.weight", "BF16", {64, 8}, 1024);
        m.add(lp + hc + "input_mix_weight_down.weight", "BF16", {8, 64}, 1024);
    }
    add_experts(m, lp);
}

Mini mini_pack() {
    Mini m;
    m.add(kM + "embed_tokens.weight", "BF16", {16, 8}, 256);
    m.add(kM + "layers.1.ple.conv1d.weight", "BF16", {32, 4}, 256);
    for (uint32_t l = 0; l < kLayers; ++l) add_layer(m, l);
    m.add(kM + "hyper_connection_mixer.input_mix_weight_up.weight", "BF16", {64, 8}, 1024);
    m.add(kM + "hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {8, 64}, 1024);
    m.add("mtp.layers.0.w", "BF16", {4}, 8);
    m.add("lm_head.weight", "BF16", {16, 8}, 256);
    return m;
}

bl::LoadSpec mini_spec() {
    bl::LoadSpec s;
    s.model_id         = "mini";
    s.supported_tp     = {1u};
    s.ep_mode          = "tp_sharded_experts";
    s.layers           = kLayers;
    s.hidden           = kHidden;
    s.experts          = kExperts;
    s.expert_inter     = kInter;
    s.recurrent_layers = {0u};
    return s;
}

bl::PlanInput mini_input(const std::string& pack) {
    bl::PlanInput in;
    in.pack                   = pack;
    in.spec                   = mini_spec();
    in.rules                  = bl::rules_qwen4();
    in.opts.rope_positions    = 8u;
    in.opts.split_down_pairs  = true;
    in.opts.quantize_pairs    = true;
    in.opts.quantize_head     = true;
    in.budget.capacity_bytes  = 1ull << 30;
    bl::parse_layout("TP1", in.layout, nullptr);
    return in;
}

// The block called `name`; with `region` named, the one in that region (a tensor can sit in two regions).
const bl::Block* find_block(const bl::ImagePlan& p, const std::string& name, const char* region = nullptr) {
    for (const bl::Block& b : p.blocks) {
        if (b.name == name && (region == nullptr || p.regions[b.region].name == region)) return &b;
    }
    return nullptr;
}

struct Fixture {
    std::string dir;
    Mini        pack;
    std::string file;
};

Fixture make_fixture(const std::string& root) {
    Fixture f;
    f.dir  = root + "/mini";
    f.pack = mini_pack();
    fs::create_directories(f.dir);
    f.file = f.dir + "/rank0.bnzw";
    write_pack(f.file, f.pack.ts);
    return f;
}

} // namespace minipack
