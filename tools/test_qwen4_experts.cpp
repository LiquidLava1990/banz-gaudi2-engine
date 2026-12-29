// SPDX-License-Identifier: Apache-2.0
// The one place both Qwen4 runners start a layer's grouped expert launches from (banz_qwen4_experts.hpp): the settings it
// takes from the engine's switches, when the switches allow the launches, and which weights, scales, rooms and kernels of
// the layer the call gets, against a stand in engine that keeps what it is asked.
#include "banz_qwen4_experts.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>

namespace {

namespace ex = banz_qwen4_experts;
using Opts   = banz_qwen4_p3::GroupedMoeRunOpts;

int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s\n", what);
}

struct Asked {
    uint32_t rows = 0u, hidden = 0u, inter = 0u, experts = 0u, picks = 0u;
    uint64_t in = 0u, ids = 0u, weights = 0u, up = 0u, up_scale = 0u, down = 0u, down_scale = 0u, out = 0u, ops = 0u, copy = 0u;
    uint32_t cache = 0u;
    Opts     opts{};
    bool     beside = false;
};

struct Card {};
struct Ctx {
    Asked last;
    bool  runs = true;
    template <class Send, class Wait, class H2d, class D2h, class Tpc>
    bool try_run_layer(Card&, uint32_t cache, uint64_t ops_va, uint64_t, uint64_t copy_va, uint64_t, uint64_t, uint32_t rows, uint32_t hidden,
                       uint32_t inter, uint32_t experts, uint32_t picks, uint64_t in, uint64_t ids, uint64_t weights, uint64_t up,
                       uint64_t up_scale, uint64_t down, uint64_t down_scale, uint64_t out, const Opts& o, H2d h2d, D2h d2h, Tpc tpc,
                       const Send& send, const Wait& wait, const std::function<bool()>& shared, const std::function<bool()>& shared_wait) {
        last = Asked{rows, hidden, inter, experts, picks, in, ids, weights, up, up_scale, down, down_scale, out, ops_va, copy_va, cache, o,
                     bool(send) && bool(wait) && bool(shared) && bool(shared_wait)};
        uint32_t w = 7u;
        return h2d(&w, 0x50ULL, 4u) && d2h(&w, 0x60ULL, 4u) && tpc(ge::TpcLaunchParams{}, "gather") && runs;
    }
};

struct Levers {
    banz::Sub4WeightUnpack sub4_weight_unpack            = banz::Sub4WeightUnpack::Off;
    ex::Scales             moe_scale_mode                = ex::Scales::kPerNBlock128Fp8;
    bool                   mme_moe_lossy_oracle_verified = true, mme_rmw_bf16_add = true, mme_dual_out_03ff = false;
    bool                   fast_fp8_dequant = false, moe_ecb_template_patch = false;
};
struct Kernel {
    uint64_t va = 0u, code_hash = 0u;
};
struct Layer {
    uint64_t w_gate_up_T = 0u, s_gate_up_T = 0u, w_down_T = 0u, s_down_T = 0u;
};

struct Engine {
    Levers                  levers;
    bool                    has_moe_mme_ops = true, c2_rescaled = true;
    uint64_t                sram_free_tail_va = 0x9000u, sram_free_tail_bytes = 0x800u;
    Kernel                  k_swiglu{0x11u, 0x12u}, k_moe_mme_ops{0x21u, 0x22u}, k_hc_ops{0x31u, 0x32u};
    uint64_t                s_dummy = 1u, s_mixed = 2u, s_topk_ids = 3u, s_topk_w = 4u, s_sub_out = 5u;
    std::array<Layer, 2>    layers{{{10u, 11u, 12u, 13u}, {20u, 21u, 22u, 23u}}};
    std::array<uint64_t, 2> c2_s_gate_up{{110u, 120u}}, c2_s_down{{113u, 123u}};
    Card                    card;
    Ctx                     moe_mme_ctx;
    std::string             moved;
    bool                    h2d(uint64_t va, const void*, uint64_t) { return moved += "w" + std::to_string(va) + " ", true; }
    bool                    d2h(void*, uint64_t va, uint64_t) { return moved += "r" + std::to_string(va) + " ", true; }
};

void settings_follow_the_switches() {
    const Engine e;
    const Opts   o = ex::grouped_opts(e);
    check(o.scale_mode == ex::Scales::kPerNBlock128Fp8 && o.lossy_oracle_verified && o.rmw_bf16_add && !o.dual_out_03ff, "settings: forms");
    check(!o.fast_dequant_mode1 && !o.use_ecb_template_patch && !o.is_decode && !o.force_for_oracle, "settings: builder");
    check(o.incremental_ecb_evict && o.min_t_sram_bf16 == 0u && !o.windows.on, "settings: what a step adds itself stays at its default");
    check(o.sram_deq_va == 0x9000u && o.sram_deq_bytes == 0x800u && o.swiglu_bf16_va == 0x11u && o.swiglu_bf16_hash == 0x12u, "settings: rooms");
}

void switches_allow_or_refuse() {
    Engine e;
    check(ex::grouped_ready(e, true) && !ex::grouped_ready(e, false) && ex::block_scales(e), "ready: linear weights only");
    e.c2_rescaled = false;
    check(!ex::grouped_ready(e, true) && !ex::block_scales(e), "ready: block scales need the start's rescaled weights");
    e.levers.moe_scale_mode = ex::Scales::kSramBf16Dequant;
    check(ex::grouped_ready(e, true) && !ex::block_scales(e), "ready: the other forms do not");
    e.has_moe_mme_ops = false;
    check(!ex::grouped_ready(e, true), "ready: the helper kernel is there");
    e.has_moe_mme_ops           = true;
    e.levers.sub4_weight_unpack = banz::Sub4WeightUnpack::Mxfp4;
    check(!ex::grouped_ready(e, true), "ready: no packed weights");
}

void the_call_gets_the_layer() {
    Engine      e;
    std::string tags;
    const auto  tpc = [&tags](const ge::TpcLaunchParams&, const char* tag) { return tags += tag, true; };
    check(ex::grouped_experts(e, 77u, 1u, 5u, 256u, true, ex::grouped_opts(e), tpc), "call: ran");
    const Asked& a = e.moe_mme_ctx.last;
    check(a.rows == 5u && a.hidden == 2048u && a.inter == 256u && a.experts == 256u && a.picks == 8u && a.cache == 77u, "call: sizes");
    check(a.in == 2u && a.ids == 3u && a.weights == 4u && a.out == 5u && a.ops == 0x21u && a.copy == 0x31u, "call: rooms and kernels");
    check(a.up == 20u && a.up_scale == 120u && a.down == 22u && a.down_scale == 123u && !a.beside, "call: block scales of the layer");
    check(tags == "gather" && e.moved == "w80 r96 ", "call: the engine's copies and launch");
    ex::Beside b;
    b.send        = [](const ge::TpcLaunchParams&, uint64_t&, ge::PreparedLaunch&) { return true; };
    b.wait        = [](uint64_t, ge::PreparedLaunch&) { return true; };
    b.shared      = [] { return true; };
    b.shared_wait = [] { return true; };
    e.moe_mme_ctx.runs = false;
    check(!ex::grouped_experts(e, 77u, 0u, 1u, 512u, false, ex::grouped_opts(e), tpc, b), "call: a refusal comes back");
    check(a.up == 10u && a.up_scale == 11u && a.down == 12u && a.down_scale == 13u && a.beside, "call: the pack's scales, the launches beside");
}

}  // namespace

int main() {
    settings_follow_the_switches();
    switches_allow_or_refuse();
    the_call_gets_the_layer();
    std::printf("%s test_qwen4_experts: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
