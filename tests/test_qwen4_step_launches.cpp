// Qwen4's step launches (tools/banz_qwen4_step_launches.hpp) on stand-in runners for 1, 2 and 4 cards: every field of
// every launch at rows 1 to 32 and at prompt sizes, hashed. The hashes were frozen when each launch had compared equal,
// field by field, with the text both runners wrote by hand before. Call with --print for the table of this build.
#include "banz_qwen4_step_launches.hpp"

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

using banz::qwen4::shape::TpGeom;

struct Kernel {
    uint64_t va, code_hash;
    bool     small_vlm;
    bool     valid() const noexcept { return va != 0ULL; }
};
constexpr uint64_t at(uint32_t i) noexcept { return 0x100000000ULL + i * 0x101000100ULL; }
constexpr Kernel   kern(uint32_t i, bool small = false) noexcept { return {at(900u + i), 0x9e3779b97f4a7c15ULL * (i + 1u), small}; }

// The fields a runner holds, every address its own.
struct Fields {
    TpGeom geom{};
    struct { bool tpc_two_boxes = false, fp8_hw = true, prmoe_expert_dedup = false, int4_kv_swizzled = true; uint32_t prmoe_ksplit = 3u; } levers;
    bool     has_prmoe_fast = true, has_hc_pre_fused = true;
    uint32_t max_seq = 4096u, max_batch = 32u;
    struct { uint64_t conv_t = at(37u); } ple_w;
    struct { uint64_t s_qk_proj = at(1u); } idx_arena;
    struct { float rms_eps = 1e-6f; } idx_cfg;
    uint64_t s_dummy = at(2u), s_h = at(3u), s_h_norm = at(4u), s_sub_out = at(5u), s_hc_inj = at(6u), s_hc_dn = at(7u),
             s_hc_up = at(8u), s_mixed = at(9u), s_gdn_out = at(10u), s_qkvz = at(11u), s_ab_bf = at(12u), s_ab_f32 = at(13u),
             s_qsa_qg = at(14u), s_qsa_q = at(15u), s_qsa_k = at(16u), s_qsa_out = at(17u), s_embed = at(18u),
             s_exp_outs = at(19u), s_topk_w = at(20u), s_sh_out = at(21u),
             s_exp_gu = at(22u), s_exp_gu_ks = at(23u), s_exp_act = at(24u), s_sh_gu = at(25u), s_sh_act = at(26u), s_topk_ids = at(27u),
             s_route_tok = at(28u), s_exp_hist = at(29u), s_rlogits = at(34u), s_positions = at(35u), rope_table_va = at(36u),
             embed_w = at(46u), s_qsa_meta = at(47u), s_qsa_mask = at(48u), s_qsa_lse = at(49u), s_ple_k = at(50u), s_ple_v = at(51u),
             s_ple_qn = at(52u), s_ple_gv = at(53u), s_ple_gvn = at(54u), s_ple_conv = at(55u), s_ple_delta = at(56u), ple_conv_state = at(57u);
    Kernel k_hc_ops = kern(1u, true), k_rmsnorm = kern(2u, true), k_sigmul = kern(3u, true), k_hc_post_norm = kern(4u),
           k_hc_pre_fused = kern(7u), k_prmoe_fast = kern(8u), k_prmoe = kern(9u), k_swiglu = kern(10u, true), k_router = kern(11u),
           k_embed = kern(12u, true), k_rope_neox = kern(13u, true), k_kv_quant = kern(14u, true), k_kv_deq = kern(15u, true), k_fwht = kern(16u),
           k_attn = kern(17u), k_ple_gate = kern(18u, true), k_ple_conv_d3 = kern(19u), k_conv1d = kern(20u);
};
struct Layer {
    uint64_t gdn_norm = at(40u), w_gate_up_T = at(41u), s_gate_up_T = at(42u), w_down_T = at(43u), s_down_T = at(44u), w_up_T = at(45u);
};
struct Tp : Fields, banz::qwen4::StepLaunches<Tp> {
    static constexpr uint32_t kOneBoxRows = UINT32_MAX;
};
struct One : Fields, banz::qwen4::StepLaunches<One> {
    static constexpr bool kPromptBoxes = true;
    bool   has_hc_act = true, has_hc_mean = true;
    Kernel k_hc_act = kern(5u), k_hc_mean = kern(6u);
};

uint64_t hash(uint64_t h, const ge::TpcLaunchParams& p) {
    const auto mix = [&h](uint64_t v) { h = (h ^ v) * 0x100000001b3ULL; h ^= h >> 29u; };
    mix(p.kernel_text_hbm_va); mix(p.code_hash); mix(p.small_vlm); mix(p.wr_rate_limit_rst_token); mix(p.rd_rate_limit_rst_token);
    for (uint32_t i = 0u; i < 5u; ++i) { mix(p.base_cord[i]); mix(p.grid_size[i]); mix(p.box_size[i]); }
    mix(p.srfs.size());
    for (const uint32_t w : p.srfs) mix(w);
    for (const auto& t : p.tensors) {
        uint32_t w[sizeof(t) / 4u];
        std::memcpy(w, &t, sizeof(t));
        for (const uint32_t v : w) mix(v);
    }
    return h;
}

template <class E>
struct Case {
    const char* name;
    std::function<ge::TpcLaunchParams(const E&, uint32_t)> make;
};

template <class E>
std::vector<Case<E>> norms_and_sums() {
    return {
        {"rms_norm", [](const E& e, uint32_t n) { return e.p_rms_norm(at(30u), at(31u), at(32u), 2048u, n, 1.0f); }},
        {"gdn_norm", [](const E& e, uint32_t n) { return e.p_gdn_norm(at(31u), n); }},
        {"q_norm", [](const E& e, uint32_t n) { return e.p_q_norm(at(31u), n); }},
        {"k_norm", [](const E& e, uint32_t n) { return e.p_k_norm(at(31u), n, n % 2u); }},
        {"idx_norm", [](const E& e, uint32_t n) { return e.p_idx_norm(n % 5u, at(31u), n); }},
        {"copy", [](const E& e, uint32_t n) { return e.p_copy(at(30u), at(32u), 30720u, n, 32768u, 0u); }},
        {"copy_flat", [](const E& e, uint32_t n) { return e.p_copy_flat(at(30u), at(32u), n * 248320u); }},
        {"conv_state_copy", [](const E& e, uint32_t n) { return e.p_conv_state_copy(at(30u) + n * 4096ULL, at(32u)); }},
        {"streams", [](const E& e, uint32_t n) { return e.p_streams(n); }},
        {"tap", [](const E& e, uint32_t n) { return e.p_tap(at(32u), n); }},
        {"ab_cast", [](const E& e, uint32_t n) { return e.p_ab_cast(n, n % 3u, n % 2u != 0u); }},
        {"route_sum", [](const E& e, uint32_t n) { return e.p_route_sum(n); }},
        {"shared_add", [](const E& e, uint32_t n) { return e.p_shared_add(at(31u), n, n % 2u); }},
        {"gdn_gate", [](const E& e, uint32_t n) { return e.p_gdn_gate(n, n % 2u != 0u); }},
        {"qsa_gate", [](const E& e, uint32_t n) { return e.p_qsa_gate(n); }},
    };
}

template <class E>
std::vector<Case<E>> streams() {
    return {
        {"grouped_norm", [](const E& e, uint32_t n) { return e.p_grouped_rmsnorm(at(30u), at(31u), at(32u), n); }},
        {"hc_silu", [](const E& e, uint32_t n) { return e.p_hc_silu(n); }},
        {"hc_silu_split", [](const E& e, uint32_t n) { return e.p_hc_silu_split(at(30u), n, 2u); }},
        {"hc_gmean", [](const E& e, uint32_t n) { return e.p_hc_gmean(n); }},
        {"hc_gmean_piece", [](const E& e, uint32_t n) { return e.p_hc_gmean(e.hc_rows_at(3u, n, at(33u))); }},
        {"hc_post", [](const E& e, uint32_t n) { return e.p_hc_post(n); }},
        {"hc_post_piece", [](const E& e, uint32_t n) { return e.p_hc_post(e.hc_rows_at(3u, n, at(33u))); }},
        {"hc_post_norm", [](const E& e, uint32_t n) { return e.p_hc_post_norm_fused(at(31u), n); }},
    };
}

template <class E>
std::vector<Case<E>> mixes_and_experts() {
    const auto slow = [](E e) { e.levers.fp8_hw = false; return e; };
    const auto dedup = [](E e) { e.levers.prmoe_expert_dedup = true; return e; };
    return {
        {"gdn_norm_gate", [](const E& e, uint32_t n) { return e.p_gdn_norm_sig_fused(Layer{}, n); }},
        {"qsa_norm_rope", [](const E& e, uint32_t n) { return e.p_qsa_norm_rope_fused(at(30u), 512u, 8192u, at(31u), at(32u), 16u, n); }},
        {"ksplit_swiglu", [](const E& e, uint32_t n) { return e.p_ksplit_swiglu(n, 1u + n % 4u); }},
        {"hc_pre_mix", [](const E& e, uint32_t n) { return e.p_hc_pre_mix_fused(Layer{}, n); }},
        {"hc_pre_mix_tap", [](const E& e, uint32_t n) { return e.p_hc_pre_mix_fused(Layer{}, n, at(33u), 10240u); }},
        {"router", [](const E& e, uint32_t n) { return e.p_router(n); }},
        {"swiglu", [](const E& e, uint32_t n) { return e.p_swiglu(at(30u), at(32u), 6144u, n); }},
        {"swiglu_routed", [](const E& e, uint32_t n) { return e.p_swiglu_routed(8u * n); }},
        {"swiglu_shared", [](const E& e, uint32_t n) { return e.p_swiglu_shared(n); }},
        {"experts_gu", [](const E& e, uint32_t n) { return e.p_prmoe_gu(Layer{}, n); }},
        {"experts_gu_dedup", [dedup](const E& e, uint32_t n) { return dedup(e).p_prmoe_gu(Layer{}, n); }},
        {"experts_gu_slow", [slow](const E& e, uint32_t n) { return slow(e).p_prmoe_gu(Layer{}, n); }},
        {"experts_dn", [](const E& e, uint32_t n) { return e.p_prmoe_dn(Layer{}, n, n % 2u != 0u); }},
        {"experts_dn_dedup", [dedup](const E& e, uint32_t n) { return dedup(e).p_prmoe_dn(Layer{}, n, true); }},
        {"experts_dn_slow", [slow](const E& e, uint32_t n) { return slow(e).p_prmoe_dn(Layer{}, n, n % 2u != 0u); }},
    };
}

template <class E>
std::vector<Case<E>> tables_kv_and_convs() {
    const auto linear = [](E e) { e.levers.int4_kv_swizzled = false; return e; };
    return {
        {"embed", [](const E& e, uint32_t n) { return e.p_embed(at(30u), at(32u), n, n <= 4u ? 4u : 2u); }},
        {"table_rows", [](const E& e, uint32_t n) { return e.p_table_rows(at(31u), 64u, n, at(30u), at(32u), n, 1u, 0.75f); }},
        {"rope_q", [](const E& e, uint32_t n) { return e.p_rope_q(n, e.levers.tpc_two_boxes); }},
        {"rope_k", [](const E& e, uint32_t n) { return e.p_rope_k(n); }},
        {"kv_quant", [](const E& e, uint32_t n) { return e.p_kv_quant(at(30u), at(31u), at(32u), n, n % 3u); }},
        {"kv_quant_linear", [linear](const E& e, uint32_t n) { return linear(e).p_kv_quant(at(30u), at(31u), at(32u), n); }},
        {"kv_dequant", [](const E& e, uint32_t n) { return e.p_kv_dequant(at(30u), at(31u), at(32u), n); }},
        {"fwht_kv", [](const E& e, uint32_t n) { return e.p_fwht_kv(at(30u), n, 1); }},
        {"fwht_q", [](const E& e, uint32_t n) { return e.p_fwht_q(at(30u), n, -1); }},
        {"qsa_attn", [](const E& e, uint32_t n) { return e.p_qsa_attn({at(30u), at(31u), n + 3u}, at(32u), 2048u, n); }},
        {"qsa_attn_one", [](const E& e, uint32_t n) { return e.p_qsa_attn({at(30u), at(31u), n + 3u}, at(32u), 2048u, 1u, 1u, 1u, n); }},
        {"ple_gate", [](const E& e, uint32_t n) { return e.p_ple_gate(n); }},
        {"ple_fuse", [](const E& e, uint32_t n) { return e.p_ple_fuse(n); }},
        {"ple_fuse_delta", [](const E& e, uint32_t n) { return e.p_ple_fuse(n, true, 1u + n % 2u); }},
        {"ple_conv", [](const E& e, uint32_t n) { return e.p_ple_conv_d3(1u, n, n % 2u, 0, n % 40u); }},
        {"ple_conv_keep", [](const E& e, uint32_t n) { return e.p_ple_conv_keep(at(30u), n % 8u, at(32u), 16u, n % 2u, n % 16u); }},
        {"gdn_conv", [](const E& e, uint32_t n) { return e.p_gdn_conv(at(30u), at(31u), at(32u), 32u, 1u, n, n % 2u, n % 3u); }},
        {"gdn_conv_each", [](const E& e, uint32_t n) { return e.p_gdn_conv(at(30u), at(31u), at(32u), 32u, 16u, n, 1u, 0u, {at(33u), 128u, at(34u), 8u, 16u}); }},
    };
}

struct Row {
    const char* name;
    uint64_t    cards1, cards2, cards4;
};
constexpr Row kFrozen[] = {
    {"rms_norm", 0xfc30802d37235ed3ULL, 0xfc30802d37235ed3ULL, 0xfc30802d37235ed3ULL},
    {"gdn_norm", 0xa0519ba51e21fd0aULL, 0x2d41aa3cf2cd2dc1ULL, 0x81a0d4d6305d754aULL},
    {"q_norm", 0x9f913827b5942c1bULL, 0x70e5677474bd2912ULL, 0x161bf9b7a664534fULL},
    {"k_norm", 0xfd26a6b04ea5e1a5ULL, 0x812d89825e56d722ULL, 0x812d89825e56d722ULL},
    {"idx_norm", 0x8e878e8c4c02ab36ULL, 0x8e878e8c4c02ab36ULL, 0x8e878e8c4c02ab36ULL},
    {"copy", 0x071292a8436929edULL, 0x071292a8436929edULL, 0x071292a8436929edULL},
    {"copy_flat", 0xc0d67080015e6d14ULL, 0xc0d67080015e6d14ULL, 0xc0d67080015e6d14ULL},
    {"conv_state_copy", 0x5f54357ae6f63cdaULL, 0xafa7e63174cb1768ULL, 0x8dfdca52aac5220eULL},
    {"streams", 0x4288176441ba2ab1ULL, 0x4288176441ba2ab1ULL, 0x4288176441ba2ab1ULL},
    {"tap", 0x771738d5d002e434ULL, 0x771738d5d002e434ULL, 0x771738d5d002e434ULL},
    {"ab_cast", 0xe25ae1a747394737ULL, 0x540ea298e7bdb35aULL, 0xa20907c792ae9ba2ULL},
    {"route_sum", 0xa349804d67b9a303ULL, 0xa349804d67b9a303ULL, 0xa349804d67b9a303ULL},
    {"shared_add", 0xf476208ffa18a9f7ULL, 0xf476208ffa18a9f7ULL, 0xf476208ffa18a9f7ULL},
    {"gdn_gate", 0xd8fd6b3a851fbb5fULL, 0xfa27f216891f7edeULL, 0x4e93559b7fb4579fULL},
    {"qsa_gate", 0x7a182a0a156954eaULL, 0x031f166e3dc8bf65ULL, 0x6ef40e6ab3a98db9ULL},
    {"grouped_norm", 0xb2d8f2fa291788a1ULL, 0xb2d8f2fa291788a1ULL, 0xb2d8f2fa291788a1ULL},
    {"hc_silu", 0x7006d1bdfc931a46ULL, 0xd7cba19844e2aafdULL, 0xd7cba19844e2aafdULL},
    {"hc_silu_split", 0xac5350815f53131eULL, 0xe1a43ce790476503ULL, 0xe1a43ce790476503ULL},
    {"hc_gmean", 0xf8f7bebf4382bdf1ULL, 0xf2d0c693bf69b3e5ULL, 0xf2d0c693bf69b3e5ULL},
    {"hc_gmean_piece", 0x74aba0e098cc1874ULL, 0x04acf19bc7203bd3ULL, 0x04acf19bc7203bd3ULL},
    {"hc_post", 0x338d08bdcbac19f2ULL, 0x338d08bdcbac19f2ULL, 0x338d08bdcbac19f2ULL},
    {"hc_post_piece", 0x34d3e945ba88b24eULL, 0x34d3e945ba88b24eULL, 0x34d3e945ba88b24eULL},
    {"hc_post_norm", 0x3e8aa9d3228c5fd0ULL, 0x3e8aa9d3228c5fd0ULL, 0x3e8aa9d3228c5fd0ULL},
    {"gdn_norm_gate", 0xbed61d4306df14cdULL, 0x6c4586ac42bd987dULL, 0xbffd643fc1e17378ULL},
    {"qsa_norm_rope", 0x72c345219d961fa2ULL, 0xaf5551cabbaee555ULL, 0xaf5551cabbaee555ULL},
    {"ksplit_swiglu", 0xe1ef025236a5e5caULL, 0x5fbef6e919acd879ULL, 0xe10b526c481f261eULL},
    {"hc_pre_mix", 0x99fb16c7ddbfc4b9ULL, 0x76d92c03ccf97773ULL, 0x76d92c03ccf97773ULL},
    {"hc_pre_mix_tap", 0xd3a7736bfba12206ULL, 0x14f202ce6b060149ULL, 0x14f202ce6b060149ULL},
    {"router", 0xe1efeb62652dd90dULL, 0xe1efeb62652dd90dULL, 0xe1efeb62652dd90dULL},
    {"swiglu", 0x2b255d434e748c15ULL, 0x2b255d434e748c15ULL, 0x2b255d434e748c15ULL},
    {"swiglu_routed", 0x7f5b1e5c2a17932eULL, 0x952c7ee31a80abd2ULL, 0xb3735dd55c68b447ULL},
    {"swiglu_shared", 0x8bb50885baff7ea3ULL, 0x43e3bd15b5f67011ULL, 0x1de024ccba0f9874ULL},
    {"experts_gu", 0x34f02ba67b809f2fULL, 0xd2309814ea1c8a68ULL, 0xac2badf092ed9aefULL},
    {"experts_gu_dedup", 0x0e54236c2c53aba1ULL, 0x0af1c51a2c698b9eULL, 0x0496e0364d03a5b7ULL},
    {"experts_gu_slow", 0x9e2f183e78b0a4d4ULL, 0xebc353c32e64a527ULL, 0x095a3666369bf102ULL},
    {"experts_dn", 0x67fad9711f79e2b7ULL, 0x6b540b8635ae69f7ULL, 0xa42433f2dd3ab4a9ULL},
    {"experts_dn_dedup", 0x1dfc82283fc96b3fULL, 0xf15731b1565b9246ULL, 0xbae50648c79b5e5aULL},
    {"experts_dn_slow", 0xf07c1ada557a4d91ULL, 0xffb20a4523510554ULL, 0x39826183df24dc31ULL},
    {"embed", 0x9e3d53ca1858ba2fULL, 0x9e3d53ca1858ba2fULL, 0x9e3d53ca1858ba2fULL},
    {"table_rows", 0xc958d8bedb3c9f36ULL, 0xc958d8bedb3c9f36ULL, 0xc958d8bedb3c9f36ULL},
    {"rope_q", 0xd86b5ac5837bdb4dULL, 0xc318c1287623f8a9ULL, 0x8731f7c6e64171cbULL},
    {"rope_k", 0xb138a96c0f3ff6cdULL, 0xe210aa81aaa55c82ULL, 0xe210aa81aaa55c82ULL},
    {"kv_quant", 0x3e0d402e2e5e1a7cULL, 0x0f77d5b2d0a6ee60ULL, 0x0f77d5b2d0a6ee60ULL},
    {"kv_quant_linear", 0xda64fd9e82a68230ULL, 0xb33d63f3cc287fdaULL, 0xb33d63f3cc287fdaULL},
    {"kv_dequant", 0xc96aca8b919a8882ULL, 0x68c6dce8c5e6251cULL, 0x68c6dce8c5e6251cULL},
    {"fwht_kv", 0x0872bfd72b10fddbULL, 0x9ba3af37c7c40e0cULL, 0x9ba3af37c7c40e0cULL},
    {"fwht_q", 0x720d62c79474bf55ULL, 0x40749eb361a42797ULL, 0x03d55bb19a217befULL},
    {"qsa_attn", 0x9b5939bcd6a3eb57ULL, 0xa3b7ca52ef16f044ULL, 0x53468df6e0839591ULL},
    {"qsa_attn_one", 0xe0a1b7c348533d50ULL, 0xd4a2ba4199a4fac0ULL, 0xbb5d168ce5b5d3caULL},
    {"ple_gate", 0xe7a8af4bd5ef91adULL, 0xe7a8af4bd5ef91adULL, 0xe7a8af4bd5ef91adULL},
    {"ple_fuse", 0x25150479ade78de2ULL, 0x25150479ade78de2ULL, 0x25150479ade78de2ULL},
    {"ple_fuse_delta", 0x884b81b977be330bULL, 0x884b81b977be330bULL, 0x884b81b977be330bULL},
    {"ple_conv", 0xd6e45455cda43cb3ULL, 0xd6e45455cda43cb3ULL, 0xd6e45455cda43cb3ULL},
    {"ple_conv_keep", 0x2dc827095b882c4dULL, 0x2dc827095b882c4dULL, 0x2dc827095b882c4dULL},
    {"gdn_conv", 0x6919567cf54c79d6ULL, 0x74597e6a2ff8f1aaULL, 0x7d36de0e3e48203aULL},
    {"gdn_conv_each", 0x978195f060cbb147ULL, 0xc02f115f63edd955ULL, 0xf752a9a0b81b36adULL},
};

template <class E>
uint64_t run(const Case<E>& c, uint32_t cards) {
    E e;
    e.geom     = TpGeom::make(cards, cards - 1u);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const bool two_boxes : {false, true}) {
        e.levers.tpc_two_boxes = two_boxes;
        for (uint32_t n = 1u; n <= 32u; ++n) h = hash(h, c.make(e, n));
        for (const uint32_t n : {48u, 93u, 128u, 1024u, 4096u}) h = hash(h, c.make(e, n));
    }
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    const bool print = argc > 1 && std::strcmp(argv[1], "--print") == 0;
    auto one = norms_and_sums<One>();
    auto tp  = norms_and_sums<Tp>();
    for (const auto& more : {streams<One>(), mixes_and_experts<One>(), tables_kv_and_convs<One>()}) one.insert(one.end(), more.begin(), more.end());
    for (const auto& more : {streams<Tp>(), mixes_and_experts<Tp>(), tables_kv_and_convs<Tp>()}) tp.insert(tp.end(), more.begin(), more.end());
    size_t bad = std::size(kFrozen) == one.size() ? 0u : 1u;
    for (size_t i = 0u; i < one.size(); ++i) {
        const Row got{one[i].name, run(one[i], 1u), run(tp[i], 2u), run(tp[i], 4u)};
        if (print) {
            std::printf("    {\"%s\", 0x%016llxULL, 0x%016llxULL, 0x%016llxULL},\n", got.name, (unsigned long long)got.cards1,
                        (unsigned long long)got.cards2, (unsigned long long)got.cards4);
            continue;
        }
        const Row* want = i < std::size(kFrozen) ? &kFrozen[i] : nullptr;
        if (want == nullptr || std::strcmp(want->name, got.name) != 0 || want->cards1 != got.cards1 ||
            want->cards2 != got.cards2 || want->cards4 != got.cards4) {
            std::printf("FAIL %s: not the frozen launches\n", got.name);
            ++bad;
        }
    }
    if (!print) std::printf("qwen4 step launches: %zu kinds on 1, 2, 4 cards, %zu differ\n", one.size(), bad);
    return !print && bad != 0u ? 1 : 0;
}
