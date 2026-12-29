// CTest qwen4_step_rows_frozen: the launches of Qwen4's step, now written as rows of the core part
// (banz/core/chain/step_rows.hpp), are launch for launch those of the hand written builder of 7c6c2e2: order, slots,
// waits, kernels, tensors, SRFs, matrix addresses and footprints. Cases: 1 to 16, 20, 24, 28 and 32 rows, plain and
// drafted, every form switch alone and together, with every optional kernel and weight there and with none; FP8 without
// its joined kernels and tables, routed experts by a session of their own, the plain draft emitter.
//   --print writes the table below, --all one line a list.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define main qwen4_direct_decode_test_main
#include "test_qwen4_direct_decode.cpp"
#undef main
#pragma GCC diagnostic pop

#include "launch_list_hash.hpp"

#include <functional>
#include <utility>

namespace {

constexpr launch_hash::Book::Frozen kFrozen[] = {
#include "qwen4_step_rows_frozen.inc"
};

struct Bench {
    SyntheticFusedSpecFixture      fx{true};
    Qwen4MmeBank                   mb{};
    Qwen4DirectSramLayout          S{};
    Qwen4KernelBank                bare{};  // only what every step needs
    std::vector<Qwen4LayerWeights> bare_layers;
    uint64_t                       next = 0x0000200000000000ULL;

    Bench() {
        bare        = make_synthetic_kernel_bank(false);
        bare_layers = make_synthetic_layers(false);
        auto* k = reinterpret_cast<Qwen4KernelEntry*>(&fx.kb);
        static_assert(sizeof(Qwen4KernelBank) % sizeof(Qwen4KernelEntry) == 0u);
        for (size_t i = 0u; i < sizeof(Qwen4KernelBank) / sizeof(Qwen4KernelEntry); ++i, next += 0x10000ULL)
            k[i] = Qwen4KernelEntry{next, next ^ 0x77ULL, (i % 3u) == 0u};
        next += 2u * 0x10000ULL;  // the half tile kernels stood here: every address after them stays as recorded
        auto* sram = reinterpret_cast<uint64_t*>(&S.h_res);
        launch_hash::fill_vas(sram, reinterpret_cast<const uint64_t*>(&S.regions), next);
        S.qsa_splits = 4u;
        for (auto& lw : fx.layers) fill_layer(lw);
        launch_hash::fill_vas(&fx.ws.final_hc.hc_norm, &fx.ws.final_hc.w_up_sc + 1, next);
        launch_hash::fill_vas(&fx.ws.ple_w.key_proj, &fx.ws.ple_w.conv_t + 1, next);
        launch_hash::fill_vas(&fx.ws.embed_tokens_va, &fx.ws.lm_head_x_sc_va + 1, next);
        launch_hash::fill_vas(&fx.ws.rope_table_va, &fx.ws.qsa_idx_tau_meta_va + 1, next);
        for (auto& c : fx.ws.context) launch_hash::fill_vas(&c.key, &c.kv_out + 1, next);
        fx.ws.context_store_ex = [this](uint32_t i, uint32_t rows, bool one, bool packed) {
            return std::vector<::ge::TpcLaunchParams>(packed ? 2u : 1u, fx.make_dummy_tpc(fx.k_ctx_st_va, 3u, i * 64u + rows + one));
        };
    }
    void fill_layer(Qwen4LayerWeights& lw) {
        launch_hash::fill_vas(&lw.conv_cow_va, &lw.conv_cow_va + 1, next);
        launch_hash::fill_vas(&lw.attn_hc.hc_norm, &lw.attn_hc.w_up_sc + 1, next);
        launch_hash::fill_vas(&lw.mlp_hc.hc_norm, &lw.mlp_hc.w_up_sc + 1, next);
        launch_hash::fill_vas(&lw.gdn_qkvz_ab_va, &lw.sh_down_sc + 1, next);
    }
    void fill_mme(uint32_t rows) {
        auto* t = reinterpret_cast<::ge::MmeDescriptorTemplate*>(&mb);
        static_assert(sizeof(Qwen4MmeBank) % sizeof(::ge::MmeDescriptorTemplate) == 0u);
        for (size_t i = 0u; i < sizeof(Qwen4MmeBank) / sizeof(::ge::MmeDescriptorTemplate); ++i)
            t[i] = make_synthetic_mme_tmpl(rows, 512u + 128u * static_cast<uint32_t>(i), 256u, (i % 2u) == 0u ? ::ge::MmeDType::BF16 : ::ge::MmeDType::FP8_143);
    }
};

using Edit = std::function<void(Qwen4DirectConfig&, Qwen4DirectDims&, Qwen4StepRequest&)>;

std::vector<std::pair<std::string, Edit>> forms() {
    using C = Qwen4DirectConfig;
    using D = Qwen4DirectDims;
    using R = Qwen4StepRequest;
    std::vector<std::pair<std::string, Edit>> f;
    const auto cfg = [&f](const char* n, std::function<void(C&)> e) { f.push_back({n, [e](C& c, D&, R&) { e(c); }}); };
    const auto diet = [](C& c) { c.op_diet_row1 = c.op_diet_row2 = c.op_diet_row3 = c.op_diet_row4 = c.op_diet_row5 = c.op_diet_hc_tap = true; };
    cfg("live", [](C&) {});
    cfg("diet1", [](C& c) { c.op_diet_row1 = true; });
    cfg("diet2", [](C& c) { c.op_diet_row2 = true; });
    cfg("diet3", [](C& c) { c.op_diet_row3 = true; });
    cfg("diet5", [](C& c) { c.op_diet_row5 = true; });
    cfg("diet_all", diet);
    cfg("fp8", [](C& c) { c.dense_fp8_mme = true; });
    cfg("fp8_channel", [](C& c) { c.dense_fp8_mme = c.dense_fp8_per_channel = true; });
    cfg("fp8_diet", [diet](C& c) { c.dense_fp8_mme = true; diet(c); });
    cfg("grouped", [](C& c) { c.p3_grp_moe = true; });
    cfg("reg2", [](C& c) { c.reg2_down = true; });
    cfg("no_dedup", [](C& c) { c.dedup_moe = false; });
    cfg("tiled_mix", [](C& c) { c.use_hc_pre_mix_t8 = true; });
    cfg("no_t1", [](C& c) { c.use_hc_pre_mix_t1_fp8 = false; });
    cfg("gdn_cow", [](C& c) { c.p3_gdn_tile4_cow = c.gdn_w2_batched = true; });
    cfg("gdn_split", [](C& c) { c.gdn_split_v2 = true; });
    cfg("no_index", [](C& c) { c.use_qsa_sparse_idx = false; });
    cfg("split_qkv", [](C& c) { c.use_fused_qsa_qkv = c.int4_kv_swizzled = false; });
    f.push_back({"index_rule", [](C&, D& d, R&) { d.qsa_idx_rule = d.kv_row_table = true; }});
    f.push_back({"index_only", [](C&, D&, R& r) { r.index_only = true; }});
    f.push_back({"index_rule_only", [](C&, D& d, R& r) { d.qsa_idx_rule = r.index_only = true; }});
    f.push_back({"index_dump", [](C&, D& d, R&) { d.qsa_idx_dump_va = 0x0000300000000000ULL; }});
    f.push_back({"short_gate", [](C& c, D&, R& r) { c.op_diet_short_qsa = r.short_qsa = true; }});
    f.push_back({"taps", [](C&, D&, R& r) { r.capture_taps = r.ingest_taps = true; }});
    f.push_back({"taps_fused", [](C& c, D&, R& r) { c.op_diet_hc_tap = c.op_diet_row4 = r.capture_taps = r.ingest_taps = true; }});
    f.push_back({"taps_slot_fp8", [](C& c, D&, R& r) { c.dense_fp8_mme = r.capture_taps = r.ingest_taps = r.df2_ring_per_slot = true; }});
    f.push_back({"greedy", [](C&, D&, R& r) { r.greedy = true; }});
    f.push_back({"sampled", [](C&, D&, R& r) { r.row_sampled = r.sampled_penalties = true; }});
    f.push_back({"sampled_top64", [](C&, D&, R& r) { r.row_sampled = r.row_top64 = true; }});
    f.push_back({"fused_spec", [](C& c, D&, R& r) { c.fused_spec = r.greedy = r.fused_spec = r.unified_conv = true; }});
    f.push_back({"fused_spec_sampled", [](C& c, D&, R& r) { c.fused_spec = r.row_sampled = r.row_top64 = r.fused_spec = true; }});
    return f;
}

// Which weights lie side by side: one matrix launch then does the work of two.
void join(std::vector<Qwen4LayerWeights>& layers, const Qwen4DirectDims& d) {
    for (auto& lw : layers) {
        lw.sh_gate_up_va = lw.router_w_va + 2ULL * d.hidden_size * d.moe_num_experts;
        for (auto* hc : {&lw.attn_hc, &lw.mlp_hc}) hc->w_inj = hc->w_down + 2ULL * d.hidden4 * d.hc_lowrank;
        lw.qsa_qkv_fused_va = lw.qsa_q_va;
        lw.qsa_k_va         = lw.qsa_q_va + 2ULL * d.qsa_qg_dim * d.hidden_size;
        lw.qsa_v_va         = lw.qsa_k_va + 2ULL * d.qsa_kv_dim * d.hidden_size;
    }
}

void add_shape(launch_hash::Book& book, Bench& b, uint32_t rows, uint32_t tokens) {
    b.fill_mme(rows);
    auto joined = b.fx.layers;
    join(joined, b.fx.dims);
    const Qwen4MmeBank full = b.mb;
    Qwen4MmeBank       bare = make_synthetic_mme_bank(rows);
    for (const auto& [name, edit] : forms()) {
        for (uint32_t side = 0u; side < 3u; ++side) {  // all optional parts, side by side weights, none
            Qwen4DirectConfig cfg{};
            Qwen4DirectDims   d = b.fx.dims;
            Qwen4StepRequest  r{};
            cfg.use_qsa_sparse_idx = true;
            r.bucket_rows = r.active_rows = rows;
            r.tokens_per_sequence = tokens;
            r.is_spec_verify      = tokens > 1u;
            r.qsa_k_sparse        = 2048u;
            edit(cfg, d, r);
            b.mb = side == 2u ? bare : full;
            const auto& layers = side == 0u ? b.fx.layers : side == 1u ? joined : b.bare_layers;
            const auto  ops    = detail_dag::build_full_decode_chain_ops(rows, d, cfg, b.S, side == 2u ? b.bare : b.fx.kb, b.mb,
                                                                         layers, b.fx.ws, r);
            book.add(name, "r" + std::to_string(rows) + "t" + std::to_string(tokens) + "s" + std::to_string(side), ops, &b.mb);
        }
    }
}

// A routed expert session that writes one launch and puts all it was handed into the launch's numbers.
Qwen4DirectOp9Session session(const Bench& b, bool dedup, bool whole) {
    Qwen4DirectOp9Session o{};
    o.is_dedup          = dedup;
    o.fused_epilogue    = whole;
    o.layer_topk_ids_va = [](uint32_t li) { return 0x0000500000000000ULL + li * 0x1000ULL; };
    o.emit_layer = [&b](uint32_t li, std::vector<::ge::ChainOpSpec>& ops, Qwen4SobTracker& sob, uint32_t wait,
                        const Qwen4DirectSramLayout&, const Qwen4DirectOp9EpilogueInfo& e) {
        const int32_t slot = sob.alloc_tpc();
        auto          op   = ::banz::core::chain::tpc_op({}, {}, {}, 1u, 1u, wait, slot);
        op.tpc             = b.fx.make_dummy_tpc(b.fx.k_df2_va, 1u, li);
        for (uint64_t v : {e.sh_gate_w_va, e.next_gamma_va, uint64_t(e.wait_sh_done), uint64_t(e.wait_mlp_inj)})
            op.tpc.srfs.push_back(uint32_t(v)), op.tpc.srfs.push_back(uint32_t(v >> 32u));
        op.tpc.srfs.push_back((e.fuse_next_norm ? 1u : 0u) | (e.combined_inj ? 2u : 0u));
        ops.push_back(std::move(op));
        return ::banz::core::chain::tpc_sob_bit(uint32_t(slot));
    };
    return o;
}

// The rows no form switch reaches: a kernel or table missing on its own, an expert session, the plain draft emitter.
void add_rare(launch_hash::Book& book, Bench& b, uint32_t rows) {
    b.fill_mme(rows);
    const std::string at  = "r" + std::to_string(rows);
    const auto        add = [&](const std::string& group, bool f8, const Qwen4KernelBank& kb, const Qwen4WorkspaceVas& ws,
                                const Qwen4DirectOp9Session* op9, bool draft) {
        Qwen4DirectConfig cfg{};
        Qwen4StepRequest  r{};
        r.bucket_rows = r.active_rows = r.tokens_per_sequence = rows;
        r.is_spec_verify              = rows > 1u;
        r.qsa_k_sparse                = 2048u;
        cfg.use_qsa_sparse_idx        = true;
        cfg.dense_fp8_mme             = f8;
        cfg.use_fused_qsa_qkv         = !f8;
        cfg.fused_spec = r.greedy = r.fused_spec = r.unified_conv = draft;
        Qwen4ChainSectionCounts n{};
        const auto ops = detail_dag::build_full_decode_chain_ops(rows, b.fx.dims, cfg, b.S, kb, b.mb, b.fx.layers, ws, r, &n, op9);
        book.add(group, at, ops, &b.mb, launch_hash::mix(launch_hash::mix(launch_hash::kSeed, n.verify_ops), uint64_t(n.accept_commit_ops) << 32u | n.draft_ops));
    };
    Qwen4KernelBank   kb = b.fx.kb;
    Qwen4WorkspaceVas ws = b.fx.ws;
    kb.hc_gmean_f8sc     = {};
    ws.ple_w.kv_fused    = 0ULL;
    add("rare_fp8_split", true, kb, ws, nullptr, false);
    for (const bool dedup : {false, true}) {
        for (const bool whole : {false, true}) {
            const auto op9 = session(b, dedup, whole);
            add("rare_expert_session", false, b.fx.kb, b.fx.ws, &op9, false);
        }
    }
    ws                         = b.fx.ws;
    const auto with_ring       = ws.fused_df2_draft_emitter_ex;
    ws.fused_df2_draft_emitter = [with_ring](std::vector<::ge::ChainOpSpec>& ops, Qwen4SobTracker& sob, uint32_t accept, uint32_t ple,
                                             uint32_t blk) { return with_ring(ops, sob, accept, ple, blk, false); };
    add("rare_draft", false, b.fx.kb, ws, nullptr, true);
    ws.fused_df2_draft_emitter_ex = nullptr;
    add("rare_draft_plain", false, b.fx.kb, ws, nullptr, true);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string arg = argc > 1 ? argv[1] : "";
    launch_hash::Book book(arg == "--all");
    Bench             b;
    for (uint32_t rows : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 20u, 24u, 28u, 32u}) {
        for (uint32_t tokens : {1u, 2u, 4u, 8u}) {
            if (rows % tokens == 0u) add_shape(book, b, rows, tokens);
        }
        if (rows == 16u) add_shape(book, b, rows, 16u);
    }
    for (uint32_t rows = 1u; rows <= kQwen4DirectMaxRowsCap; ++rows) add_rare(book, b, rows);
    if (arg == "--print") return book.print(), 0;
    return arg == "--all" ? 0 : book.check(kFrozen);
}
