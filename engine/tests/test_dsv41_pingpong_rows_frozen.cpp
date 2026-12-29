// CTest test_dsv41_pingpong_rows_frozen: the ping-pong expert chain, one stage plan and one order in the core
// (banz/core/chain/pingpong_plan.hpp, pingpong_step.hpp), give launch for launch, queue byte for queue byte and refusal
// for refusal what the hand written builder of 22b85f8 gave.
//   --print writes the table below, --all one line a list.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define main dsv41_ep4_pingpong_test_main
#include "test_dsv41_ep4_pingpong.cpp"
#undef main
#pragma GCC diagnostic pop

#include "launch_list_hash.hpp"

namespace {

constexpr launch_hash::Book::Frozen kFrozen[] = {
#include "dsv41_pingpong_rows_frozen.inc"
};

uint64_t text_hash(const std::string& s) {
    uint64_t h = launch_hash::mix(7u, s.size());
    for (const char c : s) h = launch_hash::mix(h, static_cast<unsigned char>(c));
    return h;
}

template <typename Words>
uint64_t words_hash(uint64_t h, const Words& words) {
    for (const auto& w : words) h = launch_hash::mix(h, w);
    return h;
}

// Offsets, sizes, the pack's words and the whole queue image.
template <typename Plan>
uint64_t plan_hash(const Plan& p) {
    uint64_t h = launch_hash::mix(3u, p.valid ? 1u : 0u);
    for (const auto* list : {&p.w13_off, &p.w13_size}) for (const auto& e : *list) h = words_hash(h, e);
    for (const auto* list : {&p.w2_off, &p.w2_size}) for (const auto& e : *list) h = words_hash(h, e);
    return words_hash(words_hash(h, p.cfg_u32), p.qman_init_bytes);
}

uint64_t plan_hash_ep4(const dd::Ep4PingPongQmanPlan& p) {
    uint64_t h = plan_hash(p);
    for (const uint64_t v : {uint64_t(p.k_sram),
                             uint64_t(p.n_w13_stages), uint64_t(p.n_w2_stages), uint64_t(p.swiglu_wave_a), uint64_t(p.swiglu_wave_b),
                             uint64_t(p.slim_qman)}) {
        h = launch_hash::mix(h, v);
    }
    return h;
}

// One bit after the other from a fixed sequence.
struct Bits {
    uint64_t state = 0x1234567ULL;
    uint32_t below(uint32_t n) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(state >> 33u) % n;
    }
    bool one() { return below(2u) != 0u; }
};

struct Bench {
    dd::DirectDecodeDims             d[2] = {make_ep4_dims(), make_ep4_dims()};  // [0] whole experts, [1] split ones (refused)
    dd::DirectDecodeKernelBank       kb   = make_dummy_kernels();
    dd::Ep4PingPongKernels           ek   = make_dummy_ep4_kernels();
    dd::DirectDecodeAttnSramLayout   attn{};
    dd::Ep4PingPongSramLayout        es{};
    dd::Ep4PingPongWorkspaceVas      ew{};
    dd::DirectDecodeLayerWeights     lw[2] = {make_ep4_layer(false), make_ep4_layer(true)};
    dd::DirectDecodeWorkspaceVas     ws{};
    std::vector<dd::Ep4PingPongQmanPlan> eplan;  // k_sram 8, 10, .. 36

    dd::DirectDecodeKernelEntry kernel(uint64_t at) const { return {kHbmBase + 0x00900000ULL + at * 0x10000ULL, at * 77u, (at & 1u) == 0u, -1}; }

    explicit Bench(const dd::DirectDecodeMmeBank& mb) {
        d[1].moe_tp_sharded = true;
        for (auto& x : d) x.gate_temp = 1.25f, x.route_scale = 1.5f, x.hc_rms_eps = 2.0e-20f, x.hc_sinkhorn_eps = 3.0e-6f;
        ws = make_ws();
        std::string err;
        CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d[0], attn, &err));
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn, es, &err));
        ew = dd::Ep4PingPongWorkspaceLayout::compute(6u).bind(0x1001601600000000ULL, true);
        for (uint32_t k = 8u; k <= 36u; k += 2u) {
            eplan.emplace_back();
            CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, ew, es, k % 4u, eplan.back(), &err, true, 4u, k, 0));
        }
    }
};

// The switches that change a chain's form, drawn anew for every list.
struct Draw {
    dd::DirectDecodeConfig       cfg{};
    dd::DirectDecodeKernelBank   kb{};
    dd::DirectDecodeLayerWeights lw{};
    dd::DirectDecodeWorkspaceVas ws{};
    bool                         shared = false, add_shared = false;

    Draw(const Bench& b, Bits& r, const dd::DirectDecodeLayerWeights& layer) : kb(b.kb), lw(layer), ws(b.ws) {
        cfg.enabled           = true;
        cfg.inline_hc_small_b = r.one(), cfg.fused_tpc_ops = r.one(), (void)r.one(), cfg.fused_sinkhorn = r.one();
        cfg.late_shared = r.one(), cfg.smart_cache_inv = r.one(), cfg.disjoint_tpc_cores = r.one(), cfg.attn_compact = r.one();
        if (r.one()) kb.hc_stage_q32 = b.kernel(20u);
        if (r.one()) lw.hc_ffn_fn_va = kHbmBase + 0x70000000ULL, lw.hc_ffn_scale_va = kHbmBase + 0x70100000ULL, lw.hc_ffn_base_va = kHbmBase + 0x70200000ULL;
        if (r.one()) lw.gate_bias_vl_va = r.one() ? lw.gate_bias_va : kHbmBase + 0x70300000ULL;
        if (r.one()) ws.is_image_va = 0ULL;
        shared = r.one(), add_shared = r.one();
    }
};

void add_ep4(launch_hash::Book& book, const Bench& b, const std::vector<dd::DirectDecodeMmeBank>& banks, uint32_t n) {
    Bits r;
    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t rows = 1u + r.below(6u), rank = r.below(4u);
        const Draw     w(b, r, b.lw[r.below(2u)]);
        dd::DirectDecodeEp4PingPongBinding bind{b.ek, b.ew, b.es, b.eplan[r.below(static_cast<uint32_t>(b.eplan.size()))], {}};
        (void)r.one();  // the draws of the lists stay as they were
        if (r.one()) bind.kernels.reduce_sinkhorn_f8 = b.kernel(11u);
        if (r.one()) bind.kernels.shared_mid_join = b.kernel(12u);
        if (r.one()) bind.ws.tok_active_va = 0ULL;
        if (r.one()) bind.counts.region_words = 4096u;
        bind.sram.disjoint_from_attn = r.one();
        std::string err;
        const auto  ops = dd::detail_dag::build_ffn_pingpong_ops(rows, rank, b.d[0], w.cfg, b.attn, w.kb, banks[rows], w.lw, w.ws, bind,
                                                                           w.ws.comm_rx_hbm_va, w.ws.comm_tx_hbm_va, w.shared, w.add_shared, &err);
        CHECK(!ops.empty() && err.empty());
        book.add("ep4_r" + std::to_string(rows), std::to_string(i) + "k" + std::to_string(bind.plan.k_sram), ops, &banks[rows]);
    }
}

void add_plans(launch_hash::Book& book, const Bench& b, const dd::DirectDecodeMmeBank& mb) {
    std::string err;
    for (uint32_t k = 8u; k <= 36u; k += 2u) {
        for (uint32_t bits = 0u; bits < 4u; ++bits) {
            dd::Ep4PingPongQmanPlan p{};
            const uint32_t world = (bits & 1u) != 0u ? 8u : 4u;
            CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, b.ew, b.es, k % world, p, &err, (bits & 1u) == 0u, world, k,
                                                 (bits & 2u) != 0u ? 1 : 0));
            book.add("ep4_plan", "k" + std::to_string(k) + "b" + std::to_string(bits), plan_hash_ep4(p), p.n_w13_stages + p.n_w2_stages);
        }
    }
}

void add_plan_refusals(launch_hash::Book& book, const Bench& b, const dd::DirectDecodeMmeBank& mb) {
    const auto put = [&](const std::string& name, bool ok, const std::string& err) {
        CHECK(!ok && !err.empty());
        book.add("refusals", name + ": " + err, text_hash(err), 0u);
    };
    for (uint32_t c = 0u; c < 6u; ++c) {
        auto ew = b.ew;
        auto es = b.es;
        if (c == 0u) ew.cfg_u32_va = 0ULL;
        if (c == 1u) es.total_bytes = 0ULL;
        if (c == 4u) ew.qman_hbm_bytes = 4096u;
        const auto& up = c == 2u ? mb.moe_w2_cap8 : mb.moe_w13_cap8;
        const auto& dn = c == 3u ? mb.moe_w13_cap8 : mb.moe_w2_cap8;
        std::string e1;
        dd::Ep4PingPongQmanPlan ep{};
        const bool ok1 = dd::Ep4PingPongQmanPlan::build(up, dn, ew, es, c == 5u ? 4u : 0u, ep, &e1, true, 4u, 18u, 0);
        put("ep4_plan" + std::to_string(c), ok1, e1);
    }
}

void add_chain_refusals(launch_hash::Book& book, const Bench& b, const dd::DirectDecodeMmeBank& mb) {
    Bits       r;
    const Draw e(b, r, b.lw[0]);
    for (uint32_t c = 0u; c < 6u; ++c) {
        dd::DirectDecodeEp4PingPongBinding eb{b.ek, b.ew, b.es, b.eplan[5], {}};
        if (c == 0u) eb.kernels.pack_qman = {};
        if (c == 1u) eb.ws.exp_tw_va = 1ULL;
        if (c == 2u) eb.sram.bank[1] = 0ULL;
        if (c == 3u) eb.plan.valid = false;
        const uint32_t rows = c == 4u ? 7u : 6u;
        const auto&    ed = b.d[c == 5u ? 1u : 0u];
        std::string    e1;
        CHECK(dd::detail_dag::build_ffn_pingpong_ops(rows, 0u, ed, e.cfg, b.attn, e.kb, mb, e.lw, e.ws, eb, 1u, 2u, true, true, &e1).empty());
        CHECK(!e1.empty());
        book.add("refusals", "ep4_chain: " + e1, text_hash(e1), 0u);
    }
}

// Second copies (banz/core/experts/holder_device.hpp): the pack reads the layer's words behind its own tensors, the
// unpacks and column scales reach the rows behind the 96 own experts, and nothing else of the chain moves.
void check_copies(const Bench& b, const dd::DirectDecodeMmeBank& mb) {
    Bits       r;
    const Draw e(b, r, b.lw[0]);
    std::string err;
    const auto build = [&](const dd::DirectDecodeEp4PingPongBinding& bind) {
        return dd::detail_dag::build_ffn_pingpong_ops(6u, 0u, b.d[0], e.cfg, b.attn, e.kb, mb, e.lw, e.ws, bind, 1ULL << 20u, 2ULL << 20u, true, true, &err);
    };
    dd::DirectDecodeEp4PingPongBinding off{b.ek, b.ew, b.es, b.eplan[5], {}}, on = off, layer{};
    on.copies = {kHbmBase + 0x71000000ULL, 3u};
    CHECK(build(on).empty() && err.find("do not go together") != std::string::npos);
    on.kernels.copies = true;
    CHECK(&dd::pingpong_layer_binding(off, 5u, layer) == &off);
    const auto& li = dd::pingpong_layer_binding(on, 5u, layer);
    CHECK(li.copies.words_va == on.copies.words_va + 5u * 256u && li.copies.rows == 3u && li.ws.cfg_u32_va == off.ws.cfg_u32_va);
    err.clear();
    const auto plain = build(off), with = build(li);
    CHECK(!plain.empty() && plain.size() == with.size() && err.empty());
    uint32_t packs = 0u, wider = 0u;
    for (size_t i = 0u; i < plain.size() && i < with.size(); ++i) {
        const auto& x = plain[i].tpc.tensors;
        const auto& y = with[i].tpc.tensors;
        if (y.size() == x.size() + 1u) packs += banz::core::chain::tpc_tensor_va(y.back()) == li.copies.words_va && y.back().dim_0_size == 64u;
        CHECK(y.size() == x.size() || y.size() == x.size() + 1u);
        CHECK(plain[i].tpc.srfs == with[i].tpc.srfs && plain[i].wait_sob_mask == with[i].wait_sob_mask);
        for (size_t t = 0u; t < x.size() && t < y.size(); ++t) {
            auto z = y[t];
            if (z.dim_3_size == 99u) z.dim_3_size = 96u, ++wider;
            if (z.dim_1_size == 99u) z.dim_1_size = 96u, ++wider;
            CHECK(std::memcmp(&z, &x[t], sizeof z) == 0);
        }
    }
    // 18 up and 9 down unpacks with weights, scales and codes; two waves and the reduce with one scale table each.
    CHECK(packs == 1u && wider == 3u * (b.eplan[5].n_w13_stages + b.eplan[5].n_w2_stages) + 3u);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string                    arg = argc > 1 ? argv[1] : "";
    launch_hash::Book                    book(arg == "--all");
    std::vector<dd::DirectDecodeMmeBank> banks(7u);
    for (uint32_t rows = 1u; rows <= 6u; ++rows) {
        banks[rows]              = make_ep4_mme_bank(rows);
        banks[rows].hc_proj_bf16 = compile_mme_or_die(rows, 20480u, 24u, ge::MmeDType::BF16, ge::MmeDType::FP32);
    }
    const Bench b(banks[6]);
    add_ep4(book, b, banks, 40000u);
    add_plans(book, b, banks[6]);
    add_plan_refusals(book, b, banks[6]);
    add_chain_refusals(book, b, banks[6]);
    check_copies(b, banks[6]);
    if (g_fail != 0) return std::fprintf(stderr, "FAIL: %d checks\n", g_fail), 1;
    if (arg == "--print") return book.print(), 0;
    return arg == "--all" ? 0 : book.check(kFrozen);
}
