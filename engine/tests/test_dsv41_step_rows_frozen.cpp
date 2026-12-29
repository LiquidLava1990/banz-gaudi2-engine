// CTest dsv41_step_rows_frozen: the launches of the V4.1 decode step, now written as rows of the core part
// (banz/core/chain/step_rows.hpp), are launch for launch those of the hand written builders of 7c6c2e2. Cases: 1 to 96
// rows, packs of 1, 2, 4 and 8 cards, first and last card, every layer kind, every form switch; the batched matrix
// attention with its patch places and flags.
//   --print writes the table below, --all one line a list.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define main dsv41_direct_decode_test_main
#include "test_dsv41_direct_decode.cpp"
#undef main
#pragma GCC diagnostic pop

#include "launch_list_hash.hpp"

#include <functional>
#include <utility>

namespace {

constexpr launch_hash::Book::Frozen kFrozen[] = {
#include "dsv41_step_rows_frozen.inc"
};

using Ops = std::vector<::ge::ChainOpSpec>;

struct Bench {
    EngineFixture              fx;
    DirectDecodeMmeBank        mb{};
    DirectDecodeAttnSramLayout S{};
    DirectDecodeRmwSramLayout  rmw{};
    uint64_t                   next = 0x0000300000000000ULL;

    Bench() {
        auto*        k = &fx.kb.hc_fused_fp8;
        const size_t n = offsetof(DirectDecodeKernelBank, rmw_inter_tail64) / sizeof(DirectDecodeKernelEntry);
        for (size_t i = 0u; i < n; ++i, next += 0x10000ULL)
            k[i] = DirectDecodeKernelEntry{next, next ^ 0x77ULL, (i % 3u) == 0u, i == 2u ? 1 : -1};
        launch_hash::fill_vas(&S.x_norm, &S.ffn_x_q32 + 1, next);
        launch_hash::fill_vas(rmw.rmw_slot, &rmw.out_raw[0] + 2, next);
        fx.ws.zero_post_va = next += 0x100000ULL;
        fx.ws.x_res_va     = next += 0x100000ULL;
    }
    void shape(uint32_t rows, uint32_t cards) {
        DirectDecodeDims& d = fx.dims;
        d                   = DirectDecodeDims{};
        d.world_size        = cards;
        d.num_local_heads   = 64u / cards;
        d.qb_dim            = d.num_local_heads * d.head_dim;
        d.o_local_groups    = 8u / cards;
        d.wob_in            = d.o_local_groups * d.o_lora_rank;
        d.local_experts     = 384u / cards;
        auto* t = &mb.qkv_a;
        for (size_t i = 0u; i < 17u; ++i) t[i] = make_synthetic_mme_tmpl(rows, 512u + 128u * uint32_t(i), 256u, ::ge::MmeDType::BF16);
    }
};

struct Form {
    const char*                                                          name;
    std::function<void(DirectDecodeConfig&, DirectDecodeLayerWeights&)>  edit;
};

std::vector<Form> forms() {
    using C = DirectDecodeConfig;
    using L = DirectDecodeLayerWeights;
    const auto fused = [](C& c) { c.fused_tpc_ops = c.fused_sinkhorn = c.late_shared = true; };
    const auto wide  = [](C& c) { c.disjoint_tpc_cores = c.smart_cache_inv = true; };
    return {{"live", [](C&, L&) {}},
            {"two_launch_norm", [](C& c, L&) { c.attn_compact = false; }},
            {"fused", [fused](C& c, L&) { fused(c); }},
            {"spread", [wide](C& c, L&) { wide(c); }},
            {"spread_two_launch", [wide](C& c, L&) { wide(c), c.attn_compact = false; }},
            {"spread_fused", [wide, fused](C& c, L&) { wide(c), fused(c); }},
            {"host_hc", [](C& c, L&) { c.inline_hc_small_b = c.inline_hc_large_b = false; }},
            {"host_hc_fused", [fused](C& c, L&) { fused(c), c.inline_hc_small_b = c.inline_hc_large_b = false; }},
            {"dual_tile", [](C& c, L&) { c.dual_tile_comp_kv = true; }},
            {"oa_bf16", [wide](C& c, L& w) { wide(c), w.o_a_is_fp8 = false, w.kv_slot_elem_stride = 70000u, w.kv_slots = 3u; }}};
}

DirectDecodePagedAttnLayer paged_layer(uint64_t va, bool split) {
    DirectDecodePagedAttnLayer pa{};
    pa.mla_attn.kernel_text_hbm_va = va;
    for (uint32_t i = 0u; i < 11u; ++i) pa.mla_attn.tensors.push_back(tpc_tensor_2d(va + i * 0x1000ULL, ::ge::kTpcDtBf16, 64u + i, 8u));
    pa.mla_attn.srfs = {1u, 2u, 3u};
    pa.split_for_idx = split;
    pa.attn_in_va    = va + 0x100000ULL;
    return pa;
}

struct Case {
    launch_hash::Book& book;
    const Form&        form;
    std::string        name;
    uint32_t           rows, rank;
};

constexpr uint64_t kRx = 0x0000400000000000ULL, kTx = 0x0000400001000000ULL;

void add_attention(const Case& c, const Bench& b, const DirectDecodeConfig& cfg, const DirectDecodeLayerWeights& lw, uint32_t layer) {
    const auto& fx = b.fx;
    const std::string at = c.name + "l" + std::to_string(layer), group = std::string("attn_") + c.form.name;
    c.book.add(group, at, detail_dag::build_attn_chain_ops(layer, c.rows, fx.dims, cfg, b.S, fx.kb, b.mb, lw, fx.ws, kRx, kTx), &b.mb);
    for (const bool split : {false, true}) {
        Ops pre, post;
        detail_dag::build_paged_attn_chain_ops(layer, c.rows, fx.dims, cfg, b.S, fx.kb, b.mb, lw, fx.ws,
                                               paged_layer(0x0000410000000000ULL, split), kRx, kTx, pre, post);
        c.book.add("paged_" + group, at + (split ? "pre" : "all"), pre, &b.mb);
        c.book.add("paged_" + group, at + "post", post, &b.mb);
    }
}

void add_ffn(const Case& c, const Bench& b, const DirectDecodeConfig& cfg, const DirectDecodeLayerWeights& lw) {
    const auto&       fx    = b.fx;
    const std::string group = std::string("ffn_") + c.form.name;
    for (uint32_t bits = 0u; bits < 32u; ++bits) {
        detail_dag::FfnStageOptions o{};
        o.two_tier_route = (bits & 1u) != 0u;
        o.with_shared_expert = (bits & 2u) != 0u;
        o.defer_shared_tail  = (bits & 5u) == 5u;
        o.emit_route = o.emit_sinkhorn = (bits & 4u) != 0u;
        o.want_fp8_codes = (bits & 8u) != 0u;
        o.x_q32_va = (bits & 16u) != 0u ? b.S.ffn_x_q32 : 0ULL;
        c.book.add(group, c.name + "o" + std::to_string(bits),
                   detail_dag::build_ffn_stage_ops(c.rows, c.rank, fx.dims, cfg, b.S, fx.kb, b.mb, lw, fx.ws, kRx, o), &b.mb);
    }
    for (const bool add : {false, true})
        c.book.add(group, c.name + "send", detail_dag::build_zero_expert_send_ops(c.rows, fx.dims, b.rmw, fx.kb, fx.ws, add), &b.mb);
}

// The inline routed experts: whole experts a card, and every expert sliced.
void add_vmoe(const Case& c, Bench& b, const DirectDecodeConfig& cfg) {
    if (c.rows > detail_dag::kDdVmoeMaxRows || b.fx.dims.world_size != 4u) return;
    for (const bool sliced : {false, true}) {
        const auto lay = sliced ? DdVmoeLayout::tp4(b.fx.dims) : DdVmoeLayout::ep4(b.fx.dims);
        const auto bind = make_vmoe_binding(b.fx, lay);
        for (const uint32_t engines : {24u, 0u, 7u, 18u}) {
            // The hot bank's own tensors, in a group of their own.
            auto     hot = bind.layers.at(3);
            uint64_t va  = 0x0000420000000000ULL;
            hot.hot_fp8_on = true;
            for (auto* t : {&hot.hot_map, &hot.up_hot_w, &hot.up_hot_cs, &hot.dn_hot_w, &hot.dn_hot_cs})
                *t = tpc_tensor_2d(va += 0x100000ULL, ::ge::kTpcDtFp32, 64u, 8u);
            for (const bool shared : {false, true}) {
                c.book.add(std::string("vmoe_hot_") + c.form.name, c.name + lay.name() + std::to_string(engines) + (shared ? "s" : "n"),
                           detail_dag::build_ffn_vmoe_chain_ops(c.rows, c.rank, b.fx.dims, cfg, b.S, b.rmw, b.fx.kb, b.mb, b.fx.layers[3],
                                                                b.fx.ws, bind, hot, kRx, kTx, shared, shared, engines), &b.mb);
            }
        }
        for (const uint32_t engines : {24u, 0u}) {
            c.book.add(std::string("vmoe_") + c.form.name, c.name + lay.name(),
                       detail_dag::build_ffn_vmoe_chain_ops(c.rows, c.rank, b.fx.dims, cfg, b.S, b.rmw, b.fx.kb, b.mb, b.fx.layers[3],
                                                            b.fx.ws, bind, bind.layers.at(3), kRx, kTx, c.rank == 0u, c.rank == 0u, engines), &b.mb);
        }
    }
}

void add_shape(launch_hash::Book& book, Bench& b, uint32_t rows, uint32_t cards) {
    b.shape(rows, cards);
    for (const Form& form : forms()) {
        for (const uint32_t rank : {0u, cards - 1u}) {
            for (const bool sliced : {false, true}) {
                DirectDecodeConfig cfg{};
                b.fx.dims.moe_tp_sharded = sliced;
                const Case c{book, form, "r" + std::to_string(rows) + "w" + std::to_string(cards) + "k" + std::to_string(rank) + (sliced ? "s" : "e"), rows, rank};
                auto lw = b.fx.layers[3];
                lw.local_n_experts = b.fx.dims.rank_experts();
                form.edit(cfg, lw);
                add_ffn(c, b, cfg, lw);
                if (sliced || rank != 0u) continue;
                for (const uint32_t layer : {0u, 1u, 2u, 3u, 14u, 24u}) add_attention(c, b, cfg, lw, layer);
            }
            b.fx.dims.moe_tp_sharded = false;
            DirectDecodeConfig cfg{};
            auto lw = b.fx.layers[3];
            form.edit(cfg, lw);
            add_vmoe({book, form, "r" + std::to_string(rows) + "k" + std::to_string(rank), rows, rank}, b, cfg);
        }
    }
}

// Who makes the key lists of a matrix attention layer, or a bound launch the block refuses.
enum class Lists : uint32_t { kOnCard, kHost, kGroup, kRefused };

// The bound sparse launch of `paged_layer` in the shape the matrix attention reads (11 tensors, 8 SRFs, mask mode 3).
DirectDecodePagedAttnLayer matrix_layer(const Bench& b, const DirectDecodeLayerWeights& lw, bool split, Lists lists) {
    DirectDecodePagedAttnLayer pa = paged_layer(0x0000420000000000ULL, split);
    auto& t = pa.mla_attn.tensors;
    t[0]    = tpc_tensor_3d(tpc_tensor_va(t[0]), ::ge::kTpcDtBf16, b.fx.dims.mme_attn.head_dim, b.fx.dims.mme_attn.heads, 8u);
    t[1]    = tpc_tensor_4d(lw.comp_kv_base_va, ::ge::kTpcDtBf16, 512u, 128u, 1u, 64u);
    t[9]    = tpc_tensor_4d(lw.win_kv_base_va, ::ge::kTpcDtBf16, 512u, 128u, 1u, 96u);
    pa.mla_attn.srfs = {0x3D3504F3u, lists == Lists::kRefused ? 1u : 3u, 128u, 4u, 1u, 0u, 7u, 8u};
    return pa;
}

// A plan for the bucket, its templates in the bank; false: the bucket has no such plan.
bool matrix_plan(Bench& b, uint32_t rows, uint32_t keys, uint32_t slot_end, Lists lists, DdMmeAttnPlan& plan) {
    DirectDecodeAttnSramLayout scratch{};
    if (!DirectDecodeAttnSramLayout::build(0x00007FFC00000000ULL, kDirectDecodeG2TotalSramBytes, rows, b.fx.dims, scratch) ||
        !DdMmeAttnShape::plan(b.fx.dims.mme_attn, rows, keys, DdMmeAttnSramLayout::free_after(scratch), plan.shape) ||
        !DdMmeAttnSramLayout::build_after(scratch, plan.shape, plan.sram)) return false;
    const auto tmpl = [](const ::ge::MmeShapeKey& key) {
        ::ge::MmeDescriptorTemplate t{};
        t.key = key, t.delta_b = 4096LL;
        t.dwords.fill(0x12340000u | key.n);
        return t;
    };
    b.mb.dd_mme_attn_qk = tmpl(plan.shape.qk_key()), b.mb.dd_mme_attn_pv = tmpl(plan.shape.pv_key());
    plan.qk_tmpl = &b.mb.dd_mme_attn_qk, plan.pv_tmpl = &b.mb.dd_mme_attn_pv;
    plan.kernels.gather  = {0x0000100020100000ULL, 0x11ULL, true, -1};
    plan.kernels.softmax = {0x0000100020110000ULL, 0x12ULL, true, -1};
    plan.kernels.merge   = {0x0000100020120000ULL, 0x13ULL, true, -1};
    plan.gather_pb_va = 0x0000100400000000ULL, plan.gather_sl_va = 0x0000100410000000ULL, plan.mask_va = 0x0000100420000000ULL;
    plan.tpc_slot_end = slot_end;
    if (lists == Lists::kGroup) plan.keylist_source.assign(64u, 3u);
    return true;
}

// One layer with the matrix attention: both lists, and by the seed the patch places and the two flags.
bool add_matrix_layer(launch_hash::Book& book, Bench& b, const Form& form, const std::string& name, uint32_t rows,
                      const DdMmeAttnPlan& plan, bool split, Lists lists) {
    DirectDecodeConfig cfg{};
    auto               lw = b.fx.layers[14];
    form.edit(cfg, lw);
    DirectDecodeKernelBank kb = b.fx.kb;
    if (lists == Lists::kHost) kb.dd_kv_keylist = {};
    std::vector<DdMmeAttnPatchSite> sites;
    bool                            used = false, on_card = false;
    Ops                             pre, post;
    detail_dag::build_paged_attn_chain_ops(14u, rows, b.fx.dims, cfg, b.S, kb, b.mb, lw, b.fx.ws, matrix_layer(b, lw, split, lists),
                                           kRx, kTx, pre, post, &plan, &sites, &used, &on_card);
    uint64_t seed = launch_hash::mix(launch_hash::kSeed, (used ? 1u : 0u) | (on_card ? 2u : 0u));
    for (const auto& s : sites)
        for (uint64_t v : {uint64_t(s.op_index), uint64_t(s.index), uint64_t(s.role), uint64_t(s.tag), s.offset}) seed = launch_hash::mix(seed, v);
    const std::string group = std::string("matrix_attn_") + form.name;
    book.add(group, name + "pre", pre, &b.mb, seed);
    book.add(group, name + "post", post, &b.mb, seed);
    return used == (lists != Lists::kRefused) && on_card == (lists == Lists::kOnCard || lists == Lists::kGroup);
}

// Every bucket with 256 (dense) and 640 (sparse) keys a row; false: a case took another path than it is there for.
bool add_matrix(launch_hash::Book& book, Bench& b, uint32_t rows, uint32_t cards) {
    b.shape(rows, cards);
    b.fx.dims.mme_attn = ::banz::core::MmeAttnShape{64u / cards, 512u, 128u, true};
    bool ok = true;
    for (const uint32_t keys : {256u, 640u}) {
        for (const uint32_t slot_end : {kDdMmeAttnTpcWindow.end, 13u}) {
            for (const Lists lists : {Lists::kOnCard, Lists::kHost, Lists::kGroup, Lists::kRefused}) {
                DdMmeAttnPlan plan{};
                if (!matrix_plan(b, rows, keys, slot_end, lists, plan)) continue;
                for (const Form& form : forms())
                    for (const bool split : {false, true})
                        ok &= add_matrix_layer(book, b, form, "r" + std::to_string(rows) + "w" + std::to_string(cards) + "k" + std::to_string(keys) + "e" +
                                               std::to_string(slot_end) + "m" + std::to_string(uint32_t(lists)) + (split ? "s" : "a"), rows, plan, split, lists);
            }
        }
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string arg = argc > 1 ? argv[1] : "";
    launch_hash::Book book(arg == "--all");
    Bench             b;
    for (const uint32_t cards : {1u, 2u, 4u, 8u}) {
        for (const uint32_t rows : {1u, 2u, 4u, 6u, 8u, 12u, 16u, 24u, 48u, 64u, 72u, 96u}) add_shape(book, b, rows, cards);
    }
    Bench matrix;
    bool  as_meant = true;
    for (const uint32_t cards : {1u, 2u, 4u, 8u}) {
        for (const uint32_t rows : kDdMmeAttnAllBuckets) as_meant &= add_matrix(book, matrix, rows, cards);
    }
    if (!as_meant) std::fprintf(stderr, "FAIL: a matrix attention case took another path\n");
    if (arg == "--print") return book.print(), 0;
    return arg == "--all" ? 0 : book.check(kFrozen) + (as_meant ? 0 : 1);
}
