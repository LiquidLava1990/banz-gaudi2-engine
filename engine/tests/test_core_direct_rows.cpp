// CTest core_direct_rows: the direct decode rows, layouts and banks of the core (banz/core/direct/) for a made up model:
// other sizes, other layers with a compressed KV, no other header than the core's. A model without numbers builds nothing.
#include "banz/core/direct/ffn_rows.hpp"
#include "banz/core/ffn/dense_fp8_gemms.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace banz::core::direct;
int g_checks = 0, g_failed = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_failed, std::printf("FAIL %s\n", what.c_str());
}

constexpr uint64_t kSram = 0x00007FFC00000000ULL, kSramBytes = 50329600ULL, kRx = 0x0000400000000000ULL, kTx = 0x0000400001000000ULL;

// Seven layers: 3 and 5 read a compressed KV, 5 two to one; 3 writes it; 1, 2 and 6 begin with the step of the layer before.
Dims made_up() {
    Dims d{};
    d.num_layers = 7u, d.hidden_size = 1024u, d.hc_mult = 4u, d.world_size = 2u, d.num_local_heads = 6u, d.head_dim = 128u;
    d.q_lora_rank = 256u, d.kv_lora_rank = 128u, d.qa_kv_dim = 384u, d.qb_dim = 768u, d.idx_q_dim = 64u, d.idx_head_dim = 64u;
    d.o_local_groups = 3u, d.o_group_in = 256u, d.o_lora_rank = 64u, d.wob_in = 192u, d.shared_inter = 512u, d.moe_inter = 768u;
    d.num_routed_experts = 48u, d.local_experts = 24u, d.topk = 3u, d.rope_dim = 32u, d.kv_ring = 64u, d.kv_slots = 2u;
    d.window_buf_cap = 128u, d.comp_tile_w = 256u, d.max_rope_seq = 4096u, d.hc_sinkhorn_iters = 5u, d.swiglu_limit = 3.0f;
    d.layers = {.compressed = 0b0101000u, .by_two = 0b0100000u, .kv_source = 0b0001000u, .head_fused = 0b1000110u};
    return d;
}

::ge::MmeDescriptorTemplate tmpl(uint32_t m, uint32_t k, uint32_t n) {
    ::ge::MmeDescriptorTemplate t{};
    t.key.m = m, t.key.k = k, t.key.n = n, t.dwords[0] = 1u;
    return t;
}

struct Bench {
    Dims                       d = made_up();
    DirectDecodeAttnSramLayout S{};
    DirectDecodeRmwSramLayout  rmw{};
    DirectDecodeKernelBank     kb{};
    DirectDecodeMmeBank        mb{};
    DirectDecodeLayerWeights   lw{};
    DirectDecodeWorkspaceVas   ws{};
    uint64_t                   next = 0x0000300000000000ULL;

    explicit Bench(uint32_t rows) {
        std::string err;
        check(DirectDecodeAttnSramLayout::build(kSram, kSramBytes, rows, d, S, &err), "attention layout: " + err);
        check(DirectDecodeRmwSramLayout::build(kSram, kSramBytes, kDirectDecodeCapLarge, d, rmw, &err), "expert layout: " + err);
        for (auto* k : {&kb.hc_fused_fp8, &kb.attn_glue_bf16, &kb.dq_pcie_send_bf16, &kb.mla_pv_oq_bf16, &kb.route_rmw_i32, &kb.rmw_2op_f8, &kb.bf16_to_f8_row,
                        &kb.hc_sinkhorn_f32, &kb.shared_mid_f8, &kb.router_f32})
            *k = {next += 0x10000ULL, next ^ 0x77ULL, false, -1};
        uint32_t n = 0u;
        for (auto* t : {&mb.qkv_a, &mb.q_b, &mb.o_a, &mb.o_b, &mb.shared_up, &mb.shared_down, &mb.hc_proj_bf16, &mb.router_bf16, &mb.mla_qk_w256_bf16, &mb.mla_pv_w256_bf16})
            *t = tmpl(rows, 128u, 64u * ++n);
        for (auto* v : {&lw.attn_norm_va, &lw.q_norm_va, &lw.kv_norm_va, &lw.attn_sink_va, &lw.qkv_a_w_va, &lw.qkv_a_s_va, &lw.q_b_w_va, &lw.q_b_s_va, &lw.o_a_w_va, &lw.o_a_s_va,
                        &lw.o_b_w_va, &lw.o_b_s_va, &lw.ffn_norm_va, &lw.gate_weight_va, &lw.gate_bias_va, &lw.shared_up_w_va, &lw.shared_up_s_va, &lw.shared_down_w_va,
                        &lw.shared_down_s_va, &lw.hc_attn_fn_va, &lw.hc_ffn_fn_va, &lw.win_kv_base_va, &lw.comp_kv_base_va, &ws.rope_pos_va, &ws.rope_base_tab_va,
                        &ws.rope_yarn_tab_va, &ws.win_mask_va, &ws.comp_mask_r1_va, &ws.comp_mask_r2_va, &ws.x_res_va, &ws.topk_idx_va, &ws.topk_w_va, &ws.ffn_x_fp8_va,
                        &ws.ffn_x_scale_va, &ws.rmw_meta_cap8_va, &ws.rmw_w_cap8_va, &ws.dev_route_meta_va, &ws.comm_acc_f32_va, &ws.se_out_hbm_va, &ws.se_hs_hbm_va, &ws.zero_post_va})
            *v = next += 0x100000ULL;
        lw.local_n_experts = d.rank_experts();
    }
    std::vector<::ge::ChainOpSpec> attention(uint32_t layer, uint32_t rows, const ChainSwitches& sw = {}) const {
        return launches::build_attn_chain_ops(layer, rows, d, sw, S, kb, mb, lw, ws, kRx, kTx);
    }
};

bool reads(const std::vector<::ge::ChainOpSpec>& ops, uint64_t va) {
    return std::any_of(ops.begin(), ops.end(), [va](const auto& op) {
        return std::any_of(op.tpc.tensors.begin(), op.tpc.tensors.end(), [va](const auto& t) { return tpc_tensor_va(t) == va; });
    });
}

void layer_facts() {
    const Dims d = made_up();
    const uint32_t ratio[] = {0u, 0u, 0u, 1u, 0u, 2u, 0u};
    for (uint32_t l = 0u; l < d.num_layers; ++l) {
        check(d.layers.compress_ratio(l) == ratio[l], "compress ratio of layer " + std::to_string(l));
        check(d.layers.is_kv_source(l) == (l == 3u) && d.layers.fuses_head(l) == (l == 1u || l == 2u || l == 6u), "facts of layer " + std::to_string(l));
    }
    check(d.layers.compress_ratio(64u) == 0u && !d.layers.fuses_head(200u), "a layer past the masks has no fact");
    check(d.rank_experts() == 24u && d.expert_id(1u, 5u) == 11u && d.route_sets() == 1u && d.rank_moe_inter() == 768u, "whole experts, every second one");
    Dims s = d;
    s.moe_tp_sharded = true;
    check(s.rank_experts() == 48u && s.expert_id(1u, 5u) == 5u && s.route_sets() == 2u && s.rank_moe_inter() == 384u && s.ranks_per_expert() == 2u, "sliced experts");
}

void attention_follows_the_facts(uint32_t rows) {
    const Bench b(rows);
    for (uint32_t l = 0u; l < b.d.num_layers; ++l) {
        const auto        ops = b.attention(l, rows);
        const std::string at  = "rows " + std::to_string(rows) + " layer " + std::to_string(l);
        const bool        comp = b.d.layers.compress_ratio(l) > 0u;
        check(ops.size() > 10u, at + ": a whole chain");
        check(reads(ops, b.ws.rope_yarn_tab_va) == comp && reads(ops, b.ws.rope_base_tab_va) == !comp, at + ": the angle table of its kind");
        check(reads(ops, kRx) == b.d.layers.fuses_head(l), at + ": takes the sum of the layer before in its head");
        uint32_t waits = 0u;
        for (const auto& op : ops) waits += op.wait_sob_mask != 0u ? 1u : 0u;
        check(waits + 4u > ops.size() / 2u, at + ": launches wait for what they read");
    }
    ChainSwitches wide{};
    wide.dual_tile_comp_kv = true;
    Bench two(rows);
    two.mb.mla_qk_w512_bf16 = tmpl(rows, 128u, 256u), two.mb.mla_pv_w512_bf16 = tmpl(rows, 256u, 128u);
    check(reads(two.attention(5u, rows, wide), two.ws.comp_mask_r2_va) && !reads(two.attention(5u, rows, wide), two.ws.comp_mask_r1_va), "two to one mask on layer 5");
    check(reads(two.attention(3u, rows, wide), two.ws.comp_mask_r1_va) && !reads(two.attention(3u, rows, wide), two.ws.comp_mask_r2_va), "one to one mask on layer 3");
    check(!reads(two.attention(2u, rows, wide), two.ws.comp_mask_r1_va), "no compressed tile on layer 2");
}

void ffn_and_experts(uint32_t rows) {
    Bench b(rows);
    launches::FfnStageOptions o{};
    const auto stage = launches::build_ffn_stage_ops(rows, 1u, b.d, {}, b.S, b.kb, b.mb, b.lw, b.ws, kRx, o);
    const auto route = std::find_if(stage.begin(), stage.end(), [&](const auto& op) { return op.tpc.kernel_text_hbm_va == b.kb.route_rmw_i32.hbm_va; });
    check(route != stage.end() && route->tpc.srfs[1] == 3u && route->tpc.srfs[2] == 24u && route->tpc.srfs[3] == 1u && route->tpc.srfs[4] == 2u, "the route's words are the model's");
    const auto send = launches::build_zero_expert_send_ops(rows, b.d, b.rmw, b.kb, b.ws, true);
    check(send.size() == 1u && send[0].tpc.kernel_text_hbm_va == b.kb.rmw_2op_f8.hbm_va, "a rank without an expert sends in one launch");
    const Dd4OpGeometry g = Dd4OpGeometry::route_set(b.d);
    check(g.hidden == 1024u && g.inter == 768u && g.local_experts == 24u && g.valid() && !Dd4OpGeometry{}.valid(), "the double buffer takes the model's sizes and has none of its own");
    check(b.rmw.rmw_slot[1] == b.rmw.rmw_slot[0] + 768ull * 1024ull, "the two halves of an expert's weight lie back to back");
}

}  // namespace

// Every tile of the expert layout has room for what the rows write there: no other tile begins inside it.
static void expert_tiles_keep_apart() {
    const Bench    b(24u);
    const auto&    s     = b.rmw;
    const uint64_t cap   = kDirectDecodeCapLarge, inter = b.d.rank_moe_inter(), hidden = b.d.hidden_size;
    const std::vector<std::pair<const uint64_t*, uint64_t>> tiles = {{s.x_tile, cap * hidden}, {s.xs_tile, cap * 4u}, {s.hq_tile, cap * inter},
                                                                     {s.hs_tile, cap * 4u}, {s.gu_raw, cap * inter * 4u}, {s.out_raw, cap * hidden * 2u}};
    std::vector<std::pair<uint64_t, uint64_t>> all;
    for (const uint64_t va : s.rmw_slot) all.emplace_back(va, inter * hidden);
    for (const auto& [va, bytes] : tiles) all.emplace_back(va[0], bytes), all.emplace_back(va[1], bytes);
    std::sort(all.begin(), all.end());
    for (size_t i = 1u; i < all.size(); ++i) check(all[i - 1u].first + all[i - 1u].second <= all[i].first, "expert tile " + std::to_string(i) + " begins behind the one before");
    check(all.back().first + all.back().second <= s.base + s.total_bytes, "the last tile ends inside the layout");
}

static void scratch_room() {
    const banz::core::ffn::ScratchRoom r{24u, 6144u, 280u};
    check(r.covers(24u, 6144u, 280u) && r.covers(6u, 512u, 280u), "no more than was there");
    check(!r.covers(25u, 6144u, 280u) && !r.covers(24u, 6145u, 280u) && !r.covers(24u, 6144u, 281u), "more rows, wider rows or another weight are looked at");
    check(!r.covers(0u, 6144u, 280u) && !r.covers(24u, 0u, 280u) && !banz::core::ffn::ScratchRoom{}.covers(1u, 1u, 0u), "an empty ask is never taken for granted");
}

int main() {
    layer_facts(), scratch_room(), expert_tiles_keep_apart();
    for (const uint32_t rows : {6u, 24u, 96u}) attention_follows_the_facts(rows), ffn_and_experts(rows);
    check(Dims{}.hidden_size == 0u && Dims{}.layers.compress_ratio(2u) == 0u && !Dims{}.mme_attn.valid(), "the core has no model's numbers");
    std::printf("core_direct_rows: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
