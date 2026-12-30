// SPDX-License-Identifier: Apache-2.0
// Tail pruning inside the expert router's launch (kernels/src/banz_dsv4_router_f32.c built with RT_TAIL_PRUNE), with no
// card. cmake/ds53_l21.cmake runs each part:
//   rule                          the switches' texts mean the same here and in the layer by layer path, off by default
//   take                          which router the direct decode takes: off, no file and a broken file keep the plain one
//   rows                          the direct FFN stage: off, the plain launch; on, two more values and nothing else
//   bind                          the same fused launch bound for the layer by layer path
//   elf <plain.o> <rows4.o> <fused.o>    the default builds' machine code is the pinned one; the fused one loads, under 64 KB
//   sim <spread | dense | shapes> <lib> <rows4.o> <prune.o> <fused.o>    the fused router in the vendor's TPC simulator against the plain router with
//                                 the rule applied on the host, and byte for byte against the two launches it replaces
#include "banz_dsv41_session.hpp"
#include "tpcsim.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace cs = banz::core::session;
namespace dd = banz::core::direct;
namespace ds = banz::dsv41::session;

constexpr float kNan = std::numeric_limits<float>::quiet_NaN(), kInf = std::numeric_limits<float>::infinity();

int  g_checks = 0, g_fails = 0;
bool check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok && ++g_fails <= 40) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    return ok;
}

// ---- The switches ----

void test_rule() {
    const char* const texts[] = {nullptr, "", "0", "0.0", "0.84", "0.849999", "0.85", ".9", "0.9", "0.90", "0.95", "0.99", "0.991", "1", "1.0",
                                 "-0.9", "+0.9", " 0.9", "0.9 ", "0.9x", "0,9", "9e-1", "0x1p-1", "nan", "inf", "on", "."};
    const char* const least[] = {nullptr, "", "0", "1", "2", "3", "4", "5", "6", "7", "44", "4x", " 4", "-2", "four"};
    uint32_t          on      = 0u;
    for (const char* c : texts) {
        for (const char* k : least) {
            const dd::RouterTailPrune     a = cs::tail_prune_of(c, k);
            const ds::tail_prune::Rule    b = ds::tail_prune::rule_of(c, k);
            check(std::bit_cast<uint32_t>(a.cumprob) == std::bit_cast<uint32_t>(b.cumprob) && a.min_topk == b.min_topk && a.on() == b.on(),
                  std::string("both paths read '") + (c ? c : "unset") + "', '" + (k ? k : "unset") + "' alike");
            on += a.on() ? 1u : 0u;
        }
    }
    check(on == 6u * std::size(least), "only the texts from 0.85 to 0.99 turn it on");
    unsetenv("BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB"), unsetenv("BANZ_DSV41_MOE_MIN_TOPK");
    check(!cs::tail_prune_from_env(ds::DirectFacts::kTag).on(), "unset is off");
    setenv("BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB", "0.95", 1), setenv("BANZ_DSV41_MOE_MIN_TOPK", "3", 1);
    const dd::RouterTailPrune r = cs::tail_prune_from_env(ds::DirectFacts::kTag);
    check(r.cumprob == 0.95f && r.min_topk == 3u, "the model's own switches are read");
    setenv("BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB", "0", 1);
    check(!cs::tail_prune_from_env(ds::DirectFacts::kTag).on(), "0 is off");
}

// ---- The router the direct decode takes ----

void test_take() {
    const std::filesystem::path dir = std::filesystem::path("l21_take");
    std::filesystem::create_directories(dir);
    const std::filesystem::path file = dir / (std::string(cs::kTailPruneRouter) + ".o");
    std::filesystem::remove(file);
    const dd::DirectDecodeKernelEntry plain{0x71000u, 7u, false, -1};
    int                               loads = 0;
    bool                              loadable = true;
    const auto load = [&](const char* name, dd::DirectDecodeKernelEntry& dst) {
        ++loads;
        check(std::string(name) == "banz_route_rows4_prune_f32", "the fused router is asked for by its name");
        if (loadable) dst = {0x92000u, 9u, false, -1};
        return loadable;
    };
    const auto take = [&](const dd::RouterTailPrune& rule, cs::TailPruneRouter want, bool fused, int want_loads, const std::string& what) {
        dd::DirectDecodeKernelBank kb{};
        kb.router_f32 = plain;
        loads         = 0;
        check(cs::take_tail_prune_router(rule, dir.string(), load, kb) == want && loads == want_loads, what);
        check(kb.router_f32.hbm_va == (fused ? 0x92000u : 0x71000u) && kb.router_prune.on() == fused, what + ": the router in the bank");
    };
    const dd::RouterTailPrune on{0.9f, 3u};
    take({}, cs::TailPruneRouter::kOff, false, 0, "off without the file");
    take(on, cs::TailPruneRouter::kNoFile, false, 0, "on without the file");
    std::ofstream(file) << "x";
    take({}, cs::TailPruneRouter::kOff, false, 0, "off with the file there loads nothing");
    take(on, cs::TailPruneRouter::kTaken, true, 1, "on with the file");
    loadable = false;
    take(on, cs::TailPruneRouter::kBroken, false, 1, "on with a file that does not load");
    std::filesystem::remove_all(dir);
}

// ---- The launches ----

constexpr uint64_t kSram = 0x00007FFC00000000ULL, kSramBytes = 50329600ULL, kRx = 0x0000400000000000ULL;

// The stage of a made up layer: every address its own, so a launch that reads another table shows.
std::vector<::ge::ChainOpSpec> stage(uint32_t rows, const dd::RouterTailPrune& prune, uint64_t router_va) {
    dd::Dims d{};
    d.num_layers = 7u, d.hidden_size = 1024u, d.hc_mult = 4u, d.world_size = 2u, d.num_local_heads = 6u, d.head_dim = 128u;
    d.q_lora_rank = 256u, d.kv_lora_rank = 128u, d.qa_kv_dim = 384u, d.qb_dim = 768u, d.idx_q_dim = 64u, d.idx_head_dim = 64u;
    d.o_local_groups = 3u, d.o_group_in = 256u, d.o_lora_rank = 64u, d.wob_in = 192u, d.shared_inter = 512u, d.moe_inter = 768u;
    d.num_routed_experts = 48u, d.local_experts = 24u, d.topk = 6u, d.rope_dim = 32u, d.kv_ring = 64u, d.kv_slots = 2u;
    d.window_buf_cap = 128u, d.comp_tile_w = 256u, d.max_rope_seq = 4096u, d.hc_sinkhorn_iters = 5u, d.swiglu_limit = 3.0f;
    dd::DirectDecodeAttnSramLayout S{};
    dd::DirectDecodeKernelBank     kb{};
    dd::DirectDecodeMmeBank        mb{};
    dd::DirectDecodeLayerWeights   lw{};
    dd::DirectDecodeWorkspaceVas   ws{};
    std::string                    err;
    check(dd::DirectDecodeAttnSramLayout::build(kSram, kSramBytes, rows, d, S, &err), "layout: " + err);
    uint64_t next = 0x0000300000000000ULL;
    for (auto* k : {&kb.hc_fused_fp8, &kb.attn_glue_bf16, &kb.route_rmw_i32, &kb.bf16_to_f8_row, &kb.hc_sinkhorn_f32, &kb.shared_mid_f8}) {
        *k = {next += 0x10000ULL, next ^ 0x77ULL, false, -1};
    }
    kb.router_f32   = {router_va, router_va ^ 0x77ULL, false, -1};
    kb.router_prune = prune;
    uint32_t n = 0u;
    for (auto* t : {&mb.shared_up, &mb.shared_down, &mb.hc_proj_bf16, &mb.router_bf16}) t->key.m = rows, t->key.k = 128u, t->key.n = 64u * ++n, t->dwords[0] = 1u;
    for (auto* v : {&lw.ffn_norm_va, &lw.gate_weight_va, &lw.gate_bias_va, &lw.gate_bias_vl_va, &lw.shared_up_w_va, &lw.shared_up_s_va,
                    &lw.shared_down_w_va, &lw.shared_down_s_va, &lw.hc_ffn_fn_va, &lw.hc_ffn_scale_va, &lw.hc_ffn_base_va, &ws.x_res_va,
                    &ws.hc_raw_mixes_va, &ws.hc_ms_va, &ws.pre_mix_va, &ws.attn_hc_pre_va, &ws.attn_hc_post_va, &ws.attn_hc_comb_va,
                    &ws.ffn_hc_post_va, &ws.ffn_hc_comb_va, &ws.rope_pos_va, &ws.is_image_va, &ws.topk_idx_va, &ws.topk_w_va, &ws.ffn_x_fp8_va,
                    &ws.ffn_x_scale_va, &ws.rmw_meta_cap8_va, &ws.rmw_w_cap8_va, &ws.dev_route_meta_va, &ws.se_out_hbm_va, &ws.se_hs_hbm_va}) {
        *v = next += 0x100000ULL;
    }
    lw.local_n_experts = d.rank_experts();
    return dd::launches::build_ffn_stage_ops(rows, 0u, d, {}, S, kb, mb, lw, ws, kRx, {});
}

template <class T>
bool same_list(const T& a, const T& b) { return std::equal(std::begin(a), std::end(a), std::begin(b), std::end(b)); }

bool same_launch(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b, bool same_kernel) {
    bool ok = a.engine_group == b.engine_group && a.wait_before == b.wait_before && a.wait_sob_mask == b.wait_sob_mask &&
              a.tpc.tensors.size() == b.tpc.tensors.size() && same_list(a.tpc.grid_size, b.tpc.grid_size) && same_list(a.tpc.box_size, b.tpc.box_size) &&
              (!same_kernel || (a.tpc.kernel_text_hbm_va == b.tpc.kernel_text_hbm_va && a.tpc.srfs == b.tpc.srfs));
    for (size_t i = 0u; ok && i < a.tpc.tensors.size(); ++i) ok = std::memcmp(&a.tpc.tensors[i], &b.tpc.tensors[i], sizeof(a.tpc.tensors[i])) == 0;
    return ok;
}

void test_rows() {
    constexpr uint64_t kPlain = 0x71000u, kFused = 0x92000u;
    for (const uint32_t rows : {1u, 6u, 8u, 12u, 32u}) {
        const std::string at    = "rows " + std::to_string(rows);
        const auto        plain = stage(rows, {}, kPlain), fused = stage(rows, {0.9f, 3u}, kFused);
        if (!check(plain.size() == fused.size() && !plain.empty(), at + ": no launch is added")) continue;
        uint32_t routers = 0u;
        for (size_t i = 0u; i < plain.size(); ++i) {
            const bool router = plain[i].tpc.kernel_text_hbm_va == kPlain;
            check(same_launch(plain[i], fused[i], !router), at + " op " + std::to_string(i) + ": same tensors, grid and waits");
            if (!router) continue;
            ++routers;
            std::vector<uint32_t> want = plain[i].tpc.srfs;
            check(want.size() == 5u && plain[i].tpc.tensors.size() == 6u && want[0] == 6u && want[4] == 1u, at + ": off, the plain router's five values");
            want.insert(want.end(), {std::bit_cast<uint32_t>(0.9f), 3u});
            check(fused[i].tpc.kernel_text_hbm_va == kFused && fused[i].tpc.srfs == want, at + ": on, the fused router takes the rule behind them");
        }
        check(routers == 1u, at + ": one router launch");
    }
}

void test_bind() {
    const auto bound = [](const std::string& op, float cumprob) {
        banz::LiveStepBuffers bufs{};
        bufs.tpc_params_cb = [](const banz::OpDispatchRecord& rec, ::ge::TpcLaunchParams& p, std::string* e) {
            if (rec.op_name == "bad") return (*e = "refused", false);
            p.srfs = {6u, 1u, 2u, 1u, 1u};
            return true;
        };
        dd::DirectDecodeKernelEntry fused{0x92000u, 9u, false, -1};
        banz::dsv41::RoceFp32Kernel file{};
        file.text_va = fused.hbm_va, file.code_hash = fused.code_hash;
        bufs.tpc_plan_bind_cb = bufs.tpc_params_cb;
        for (uint32_t step = 0u; step < 3u; ++step) cs::fuse_tail_prune(bufs, "route", file, cumprob, 3u);  // the buffers are kept from step to step
        banz::OpDispatchRecord rec{};
        rec.op_name = op;
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = 0x71000u;
        std::string err;
        check(bufs.tpc_params_cb(rec, p, &err) == (op != "bad"), "a refusal stays one");
        ::ge::TpcLaunchParams q{};
        q.kernel_text_hbm_va = 0x71000u;
        check(bufs.tpc_plan_bind_cb(rec, q, &err) == (op != "bad") && q.srfs == p.srfs && q.kernel_text_hbm_va == p.kernel_text_hbm_va,
              "the plan's binder gives the same launch");
        return p;
    };
    const std::vector<uint32_t> five{6u, 1u, 2u, 1u, 1u}, seven{6u, 1u, 2u, 1u, 1u, std::bit_cast<uint32_t>(0.9f), 3u};
    const auto on = bound("route", 0.9f), other = bound("norm", 0.9f), off = bound("route", 0.0f);
    check(on.kernel_text_hbm_va == 0x92000u && on.code_hash == 9u && on.srfs == seven, "the router's launch is the fused one");
    check(other.kernel_text_hbm_va == 0x71000u && other.srfs == five, "every other launch stays");
    check(off.kernel_text_hbm_va == 0x71000u && off.srfs == five, "off, the router's launch stays");
    check(bound("bad", 0.9f).kernel_text_hbm_va == 0x71000u, "a refused launch is not touched");
}

// ---- The compiled kernels ----

uint64_t text_hash(const std::vector<uint8_t>& t) { return banz::core::detail::fnv1a64(t.data(), t.size()); }

void test_elf(const std::string& plain, const std::string& rows4, const std::string& fused) {
    // The machine code of both default builds before RT_TAIL_PRUNE was in the source, by the build image's tpc-clang.
    struct Pin { const std::string& path; size_t bytes; uint64_t hash; };
    for (const Pin& p : {Pin{plain, 18048u, 0x2FB6E9280CE618BBULL}, Pin{rows4, 42784u, 0x11E9353589E7BE26ULL}}) {
        const std::vector<uint8_t> t = tsim::elf_text(p.path);
        std::printf("%s: .text %zu B, fnv1a64 %016llx\n", p.path.c_str(), t.size(), static_cast<unsigned long long>(text_hash(t)));
        check(t.size() == p.bytes && text_hash(t) == p.hash, p.path + ": the default build's machine code is unchanged (pinned for one compiler)");
    }
    const size_t bytes = tsim::elf_text(fused).size();
    std::printf("%s: .text %zu B (limit 65536)\n", fused.c_str(), bytes);
    check(bytes > 0u && bytes < 65536u, "the fused router's code is under 64 KB");
    const auto img = ::ge::load_tpc_elf_text(fused, "banz_route_rows4_prune_f32.o", /*reject_rodata=*/true);
    check(img.has_value() && !img->small_vlm && !img->has_unsupported_rodata && img->raw_size > 0u, "the engine's loader takes the fused router");
}

struct Shape {
    uint32_t rows = 1u, experts = 384u, top_k = 6u;
};
struct Picks {
    uint32_t             top_k = 6u, rows = 0u;
    std::vector<int32_t> ids;
    std::vector<float>   w;
};
struct Gate {  // a router launch's inputs
    std::vector<float>   logits, bias, bias_vl;
    std::vector<int32_t> image;
};

// Rows of every kind: spread, steep, few values (ties), all equal, one heavy expert, two heavy ones, a NaN, all NaN, +inf,
// all -inf (every score 0), a few experts above -inf (weights 0 inside the picks), far negative logits.
Gate make_gate(const Shape& s, uint32_t seed) {
    std::mt19937                    rng(seed);
    std::normal_distribution<float> d(0.0f, 2.0f);
    const uint32_t                  padded = (s.experts + 63u) / 64u * 64u;  // the biases are read in whole vectors
    Gate                            g{std::vector<float>(size_t(s.rows) * s.experts), std::vector<float>(padded), std::vector<float>(padded),
           std::vector<int32_t>(s.rows)};
    for (float& b : g.bias) b = float(int(rng() % 9u) - 4) * 0.03125f;
    for (float& b : g.bias_vl) b = float(int(rng() % 9u) - 4) * 0.0625f;
    for (uint32_t r = 0u; r < s.rows; ++r) {
        float* const   x    = &g.logits[size_t(r) * s.experts];
        const uint32_t kind = (r + seed) % 12u;
        for (uint32_t e = 0u; e < s.experts; ++e) {
            x[e] = d(rng) - (kind == 1u ? 12.0f : 0.0f);
            if (kind == 2u) x[e] = float(int(rng() % 5u)) - 2.0f;
            if (kind == 3u) x[e] = 0.75f;
            if (kind == 9u) x[e] = -kInf;
            if (kind == 10u) x[e] = -kInf;
            if (kind == 11u) x[e] -= 60.0f;
        }
        if (kind == 1u) for (uint32_t i = 0u; i < 3u; ++i) x[rng() % s.experts] = 4.0f + float(i);
        if (kind == 4u) x[rng() % s.experts] = 5000.0f;
        if (kind == 5u) x[rng() % s.experts] = 900.0f, x[rng() % s.experts] = 700.0f;
        if (kind == 6u) x[rng() % s.experts] = kNan;
        if (kind == 7u) std::fill_n(x, s.experts, kNan);
        if (kind == 8u) x[rng() % s.experts] = kInf;
        if (kind == 10u) x[rng() % s.experts] = 1.0f, x[rng() % s.experts] = 2.0f;
        g.image[r] = int32_t(rng() & 1u);
    }
    return g;
}

template <class T>
int put(tsim::Memory& mem, const std::vector<T>& v, bool writable) {
    const int r = mem.add(v.size() * sizeof(T), writable, 0u);
    std::memcpy(mem.regions[size_t(r)].data(), v.data(), v.size() * sizeof(T));
    return r;
}
template <class T>
std::vector<T> take(const tsim::Memory& mem, int region, size_t n) {
    std::vector<T> v(n);
    std::memcpy(v.data(), mem.regions[size_t(region)].data(), n * sizeof(T));
    return v;
}
void check_memory(const tsim::Memory& mem, const std::string& at) {
    check(mem.violations.empty(), at + ": " + (mem.violations.empty() ? std::string() : mem.violations.front()));
    for (const auto& r : mem.regions) check(r.guards_ok(), at + ": no byte outside a table is written");
}

// One router launch over `cores` cores; `rule` null: the plain router's five values. Adds the slowest core's bundles.
Picks run_router(const tsim::Api& api, const std::vector<uint8_t>& text, const Shape& s, const Gate& g, const dd::RouterTailPrune* rule,
                 uint32_t cores, const std::string& at, uint64_t& bundles) {
    tsim::Memory mem;
    const size_t n  = size_t(s.rows) * s.top_k;
    const int    lo = put(mem, g.logits, false), b = put(mem, g.bias, false), bv = put(mem, g.bias_vl, false), im = put(mem, g.image, false);
    const int    ids = mem.add(n * 4u, true, 0x5Au), w = mem.add(n * 4u, true, 0x5Au);
    tsim::Launch l;
    l.tensors = {{lo, tsim::Dt::F32, 2u, {s.experts, s.rows, 1u, 1u, 1u}}, {b, tsim::Dt::F32, 1u, {s.experts, 1u, 1u, 1u, 1u}},
                 {bv, tsim::Dt::F32, 1u, {s.experts, 1u, 1u, 1u, 1u}},     {im, tsim::Dt::I32, 1u, {s.rows, 1u, 1u, 1u, 1u}},
                 {ids, tsim::Dt::I32, 2u, {s.top_k, s.rows, 1u, 1u, 1u}},  {w, tsim::Dt::F32, 2u, {s.top_k, s.rows, 1u, 1u, 1u}}};
    l.srfs    = {s.top_k, std::bit_cast<uint32_t>(1.0f), std::bit_cast<uint32_t>(1.5f), 1u, 1u};
    if (rule != nullptr) l.srfs.insert(l.srfs.end(), {std::bit_cast<uint32_t>(rule->cumprob), rule->min_topk});
    l.grid = {s.rows, 1u, 1u, 1u, 1u};
    bundles += tsim::run_grid(api, mem, text, l, cores).max_instr;
    check_memory(mem, at);
    return {s.top_k, s.rows, take<int32_t>(mem, ids, n), take<float>(mem, w, n)};
}

// The pruning kernel as a launch of its own, behind the plain router.
Picks run_prune(const tsim::Api& api, const std::vector<uint8_t>& text, const Picks& in, const dd::RouterTailPrune& rule, uint32_t cores,
                const std::string& at, uint64_t& bundles) {
    tsim::Memory mem;
    const int    ids = put(mem, in.ids, true), w = put(mem, in.w, true);
    tsim::Launch l;
    l.tensors = {{ids, tsim::Dt::I32, 2u, {in.top_k, in.rows, 1u, 1u, 1u}}, {w, tsim::Dt::F32, 2u, {in.top_k, in.rows, 1u, 1u, 1u}}};
    l.srfs    = {std::bit_cast<uint32_t>(rule.cumprob), rule.min_topk};
    l.grid    = {in.rows, 1u, 1u, 1u, 1u};
    bundles += tsim::run_grid(api, mem, text, l, cores).max_instr;
    check_memory(mem, at);
    return {in.top_k, in.rows, take<int32_t>(mem, ids, in.ids.size()), take<float>(mem, w, in.w.size())};
}

bool same_bytes(const Picks& a, const Picks& b) { return a.ids == b.ids && std::memcmp(a.w.data(), b.w.data(), a.w.size() * 4u) == 0; }

// The rule on one row, from its text; returns the picks that stay.
uint32_t prune_row(int32_t* ids, float* w, uint32_t top_k, float cumprob, uint32_t min_topk) {
    float total = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        if (!(w[k] >= 0.0f)) return top_k;
        total += w[k];
    }
    if (!(total > 0.0f) || !std::isfinite(total)) return top_k;
    float    kept = 0.0f;
    uint32_t keep = 0u;
    while (keep < top_k && (keep < min_topk || kept < cumprob * total)) kept += w[keep++];
    if (keep == top_k) return top_k;
    const float up = total / kept;
    for (uint32_t k = 0u; k < top_k; ++k) {
        w[k]   = k < keep ? w[k] * up : 0.0f;
        ids[k] = k < keep ? ids[k] : -1;
    }
    return keep;
}

struct Tally {
    uint32_t rows = 0u, pruned = 0u, id_diffs = 0u, weight_diffs = 0u, chain_diffs = 0u;
    uint64_t plain = 0u, fused = 0u, chain = 0u;  // bundles of the slowest core, summed over the launches
};

// The fused router's rows against the plain router's with the rule applied on the host: the bytes of ids and weights.
void compare(const Picks& plain, const Picks& got, const dd::RouterTailPrune& rule, const std::string& at, Tally& t) {
    const uint32_t K = plain.top_k;
    for (uint32_t r = 0u; r < plain.rows; ++r) {
        std::vector<int32_t> ids(&plain.ids[size_t(r) * K], &plain.ids[size_t(r) * K] + K);
        std::vector<float>   w(&plain.w[size_t(r) * K], &plain.w[size_t(r) * K] + K);
        const uint32_t       keep = prune_row(ids.data(), w.data(), K, rule.cumprob, rule.min_topk);
        const std::string    row  = at + " row " + std::to_string(r);
        const bool same_ids = std::memcmp(ids.data(), &got.ids[size_t(r) * K], K * 4u) == 0, same_w = std::memcmp(w.data(), &got.w[size_t(r) * K], K * 4u) == 0;
        check(same_ids, row + ": the picks that stay");
        check(same_w, row + ": their weights");
        ++t.rows, t.pruned += keep < K ? 1u : 0u, t.id_diffs += same_ids ? 0u : 1u, t.weight_diffs += same_w ? 0u : 1u;
    }
}

void say(const char* what, const Tally& t) {
    std::printf("%s: %u rows, %u pruned, diffs to the host rule: ids %u, weights %u; launches that differ from router + prune kernel: %u; "
                "slowest core, bundles: plain %llu, fused %llu, router + prune %llu\n",
                what, t.rows, t.pruned, t.id_diffs, t.weight_diffs, t.chain_diffs, static_cast<unsigned long long>(t.plain),
                static_cast<unsigned long long>(t.fused), static_cast<unsigned long long>(t.chain));
}

void test_sim(const std::string& part, const char* lib, const std::string& rows4, const std::string& prune, const std::string& fused) {
    tsim::Api api;
    api.load(lib);
    const std::vector<uint8_t> plain_text = tsim::elf_text(rows4), prune_text = tsim::elf_text(prune), fused_text = tsim::elf_text(fused);
    const std::vector<dd::RouterTailPrune> rules{{0.85f, 2u}, {0.85f, 4u}, {0.90f, 4u}, {0.95f, 5u}, {0.99f, 4u}, {0.90f, 6u}};
    const auto run = [&](const Shape& s, uint32_t cores, const std::vector<dd::RouterTailPrune>& asks, Tally& t) {
        const Gate        g  = make_gate(s, s.rows + s.top_k);
        const std::string at = std::to_string(s.rows) + " rows, " + std::to_string(s.experts) + " experts, top " + std::to_string(s.top_k) + ", " +
                               std::to_string(cores) + " cores";
        uint64_t    plain_n = 0u, none = 0u;
        const Picks plain = run_router(api, plain_text, s, g, nullptr, cores, at + " plain", plain_n);
        for (const dd::RouterTailPrune& rule : asks) {
            const std::string what  = at + ", cumprob " + std::to_string(rule.cumprob) + ", least " + std::to_string(rule.min_topk);
            uint64_t          two   = plain_n;
            const Picks       got   = run_router(api, fused_text, s, g, &rule, cores, what, t.fused);
            const Picks       chain = run_prune(api, prune_text, plain, rule, cores, what + " prune", two);
            compare(plain, got, rule, what, t);
            const bool same = same_bytes(got, chain);
            check(same, what + ": the bytes of the two launches");
            t.chain_diffs += same ? 0u : 1u, t.plain += plain_n, t.chain += two;
        }
        for (const dd::RouterTailPrune& bad : {dd::RouterTailPrune{0.0f, 4u}, {1.0f, 4u}, {kNan, 4u}, {-0.9f, 4u}, {0.9f, 0u}}) {
            check(same_bytes(plain, run_router(api, fused_text, s, g, &bad, cores, at + " off", none)), at + ": a value outside the rule prunes nothing");
        }
    };
    Tally t;
    // spread: as the engine deals them, a core has 6 rows at most, one at a time. dense: all rows on one core, four abreast
    // from 12 rows on. shapes: other expert and pick counts, both loops.
    if (part != "shapes") {
        for (const uint32_t rows : {1u, 7u, 24u, 61u, 128u}) run({rows, 384u, 6u}, part == "spread" ? 24u : 1u, rules, t);
        check(t.rows == 1326u, "1326 rows");
        check(t.pruned * 5u > t.rows && t.pruned < t.rows, "some rows lose picks and some do not");
        return say(part.c_str(), t);
    }
    for (const uint32_t k : {1u, 2u, 8u, 9u, 16u}) {
        run({40u, 384u, k}, 2u, {{0.85f, 2u}, {0.95f, 4u}}, t);
        run({9u, 384u, k}, 2u, {{0.85f, 2u}, {0.95f, 4u}}, t);
    }
    for (const uint32_t e : {13u, 64u, 100u, 512u}) run({40u, e, 6u}, 2u, {{0.85f, 2u}, {0.95f, 4u}}, t);
    say(part.c_str(), t);
}

int usage(const char* name) {
    std::fprintf(stderr, "usage: %s rule | take | rows | bind | elf <plain.o> <rows4.o> <fused.o> | sim <spread | dense | shapes> <lib> <rows4.o> <prune.o> <fused.o>\n", name);
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "";
    if (what == "rule") test_rule();
    else if (what == "take") test_take();
    else if (what == "rows") test_rows();
    else if (what == "bind") test_bind();
    else if (what == "elf" && argc == 5) test_elf(argv[2], argv[3], argv[4]);
    else if (what == "sim" && argc == 7) test_sim(argv[2], argv[3], argv[4], argv[5], argv[6]);
    else return usage(argv[0]);
    std::printf("test_ds53_l21_fused_prune %s: %d checks, %d failed\n", what.c_str(), g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
