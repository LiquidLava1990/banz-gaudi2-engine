// Qwen4's prompt step (tools/banz_qwen4_prompt_step.hpp) on a dry engine with fixed fake addresses: every write, launch
// and group it hands the card is noted in order with a hash of all its bytes, and must be what the reference file says,
// as must the state the step leaves. The files were written by the two forms the step replaced (one chat, several
// chats) on their last day; a change of the step that means to change launches writes them anew (--write). No card.
// CTest runs it with no settings and with those Qwen4 is served with: a process reads its switches once.
#include "../../tools/banz_qwen4_runner.cpp"

#include <fstream>

namespace {

int g_bad = 0, g_run = 0;

struct Note {
    std::string kind;
    uint64_t    hash;
};
using Notes = std::vector<Note>;

struct Case {
    const char*           name;
    std::vector<uint32_t> seats, rows, pos;
    bool                  head = true, best = false, taps = false;
};

void fake_weights(Qwen4FastEngine& e, uint64_t va) {
    const auto put = [&va](std::initializer_list<uint64_t*> to) {
        for (uint64_t* t : to) *t = (va += 0x100000ULL);
    };
    const auto mix = [&put](HcWeights& h) { put({&h.hc_norm, &h.w_down, &h.w_up, &h.w_up_T, &h.w_inj}); };
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        auto& w  = e.layers[l];
        w.is_qsa = l % 4u == 3u;
        mix(w.attn_hc);
        mix(w.mlp_hc);
        put({&w.gdn_qkvz, &w.gdn_ab, &w.gdn_conv_t, &w.gdn_a_log_f32, &w.gdn_dt_bias_f32, &w.gdn_norm, &w.gdn_out, &w.qsa_q, &w.qsa_k, &w.qsa_v,
             &w.qsa_q_norm, &w.qsa_k_norm, &w.qsa_o, &w.router_w, &w.sh_gate_up, &w.sh_down, &w.sh_expert_gate, &w.w_gate_up_T, &w.s_gate_up_T,
             &w.w_down_T, &w.s_down_T, &w.indexer.index_qk_proj, &w.indexer.q_layernorm, &w.indexer.k_layernorm});
    }
    mix(e.final_hc);
    put({&e.ple_w.key_proj, &e.ple_w.value_proj, &e.ple_w.norm_key, &e.ple_w.norm_query, &e.ple_w.norm_conv, &e.ple_w.conv_t, &e.lm_head_w,
         &e.lm_head_w_f8, &e.s_tok_ids, &e.s_positions, &e.s_qsa_meta, &e.s_gdn_qsl, &e.s_gdn_init, &e.s_gdn_cidx, &e.s_gdn_qsl_tail,
         &e.s_gdn_init_tail, &e.s_dummy, &e.s_logits, &e.s_route_tok, &e.s_qsa_bt_prefill, &e.s_qsa_sl, &e.s_df2_tap_cat});
}

void fake_kernels(Qwen4FastEngine& e) {
    banz::core::dry_launch::fake_kernels(
        {&e.k_embed, &e.k_rmsnorm, &e.k_conv1d, &e.k_conv1d_pf, &e.k_gdn, &e.k_sigmul, &e.k_attn, &e.k_router, &e.k_prmoe, &e.k_swiglu, &e.k_kv_quant,
         &e.k_kv_deq, &e.k_hc_ops, &e.k_ple_gate, &e.k_ple_conv_d3, &e.k_rope_neox, &e.k_hc_act, &e.k_hc_mean, &e.k_hc_epi, &e.k_f8_cast, &e.k_prmoe_fast,
         &e.k_prmoe_f8mac, &e.k_swiglu_f8quant, &e.k_hc_post_norm, &e.k_hc_pre_fused, &e.k_fwht, &e.k_res_rmsnorm, &e.k_moe_mme_ops, &e.k_wy_ops,
         &e.k_sh_add_fast, &e.k_gdn_ns_fast, &e.k_mme_prefill_flash, &e.k_mme_attn_tile, &e.k_topk64, &e.k_penalties},
        0x10000000ULL, 0x100000ULL, 0xC0DE0000ULL);
    e.has_conv1d_pf = e.has_hc_post_norm = e.has_hc_pre_fused = e.has_moe_mme_ops = e.has_wy_ops = e.has_sh_add_fast = e.has_gdn_ns_fast = true;
    e.has_mme_prefill_flash = e.has_mme_attn_tile = e.has_topk64 = e.has_penalties_kernel = true;
}

// The shapes the rows' buckets and the recurrent layer's matrix form are looked up by.
void fake_shapes(ge::MmeDescriptorCache& c) {
    const auto add = [&c](const ge::MmeShapeKey& k) {
        ge::MmeDescriptorTemplate t{};
        t.key = k;
        c.insert(t);
    };
    for (const uint32_t hv : {16u, 32u}) {
        for (const uint32_t n : {16u, 64u}) {
            add({n, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, hv});
            add({128u, n, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, hv});
        }
    }
}

void fake_rooms(Qwen4FastEngine& e) {
    e.compute_hot_overlay_layout(0x3000000000ULL, e.max_m, &e.hbm_scratch_vas);
    e.apply_scratch_vas(e.hbm_scratch_vas, false);
    banz::core::RoomList state;
    e.add_state_rooms(state, {256u, 8u, 2u, 16u, uint64_t(e.max_seq) * 1024u});
    state.place(0x4000000000ULL);
    e.keep_hbm_rooms();
    e.deq_pl_slots = 2u;
    for (uint32_t q = 0u; q < 10u; ++q) {
        e.qsa_k_deq_pl[q] = 0x5000000000ULL + q * 0x20000000ULL;
        e.qsa_v_deq_pl[q] = e.qsa_k_deq_pl[q] + 0x10000000ULL;
    }
    e.compute_hot_overlay_layout(0x1000000ULL, 32u, &e.sram_decode_vas);
    e.sram_decode_vas.qsa_k_deq = e.hbm_scratch_vas.qsa_k_deq;
    e.sram_decode_vas.qsa_v_deq = e.hbm_scratch_vas.qsa_v_deq;
    e.sram_active              = true;
    e.sram_hot_max_t           = 32u;
    e.sram_free_tail_va        = 0x2000000ULL;
    e.sram_free_tail_bytes     = 8ULL << 20;
    e.sram_prefill_flash_va    = 0x1000000ULL;
    e.sram_prefill_flash_bytes = 40ULL << 20;
}

std::unique_ptr<Qwen4FastEngine> dry_engine(bool served) {
    auto  p = std::make_unique<Qwen4FastEngine>();
    auto& e = *p;
    e.max_seq   = 8192u;
    e.max_batch = 16u;
    e.max_m     = 4096u;
    fake_kernels(e);
    fake_shapes(e.mme_cache);
    fake_rooms(e);
    fake_weights(e, 0x6000000000ULL);
    e.max_blocks_per_seq     = e.max_seq / 128u;
    e.kv_direct_int4_layout  = true;
    e.dry_card               = true;
    e.async_stream.ready     = served;
    e.wy_ctx.one_plan        = served;
    e.levers.prepared_chain  = true;
    e.levers.wy_prefill      = true;
    e.levers.incr_kv_deq     = true;
    e.levers.device_topk_sample = true;
    e.levers.mme_grouped_moe_prefill = e.levers.mme_prefill_flash_attn = e.levers.mme_longctx_attn = true;
    e.levers.prefill_fa_bf16_shadow = e.levers.batched_dsa_indexer_mme = served;
    e.levers.fused_hc_post_norm = e.levers.fused_gdn_norm_sig = e.levers.fused_qsa_norm_rope = e.levers.prefill_fused_ops = served;
    return p;
}

struct Ran {
    Notes                 notes;
    std::vector<int32_t>  next;
    std::vector<uint16_t> logits, vals;
    std::vector<uint32_t> kept, last;
    std::vector<size_t>   log;
    uint32_t              seat0 = 0u, taps = 0u;
    bool                  ok = false;
};

// The case's tokens, with every chat of `e` where the case says it is.
std::vector<int32_t> place(Qwen4FastEngine& e, const Case& c) {
    std::vector<int32_t> toks;
    for (size_t b = 0u; b < c.seats.size(); ++b) {
        for (uint32_t t = 0u; t < c.rows[b]; ++t) toks.push_back(int32_t(17u + 31u * toks.size() % 9001u));
        e.tokens_for_slot(c.seats[b]).assign(c.pos[b], 7);
        e.slot_deq_pl_valid_hi[c.seats[b]] = c.pos[b];
        if (c.seats[b] == 0u) e.cur_seq_pos = c.pos[b];
    }
    return toks;
}

void step(Qwen4FastEngine& e, const Case& c, const std::vector<int32_t>& toks, Ran& r) {
    std::vector<int32_t> ids;
    auto* const          vals = c.best ? &r.vals : nullptr;
    auto* const          best = c.best ? &ids : nullptr;
    if (c.seats.size() > 1u) {
        r.ok = e.forward_prefill_batch(toks, c.seats, c.rows, c.pos, r.next, &r.logits, c.head, vals, best, nullptr, c.taps ? 2u : 0u);
        return;
    }
    r.next                 = {-5};
    e.capture_prefill_taps = c.taps;
    r.ok   = e.forward_prefill(toks, r.next[0], &r.logits, c.head, c.seats[0], c.seats[0] == 0u ? -1 : int32_t(c.pos[0]), vals, best, nullptr);
    r.taps = c.taps ? e.last_prefill_tap_rows : 0u;
}

// `c` on a fresh engine: what it handed the card and what it left behind.
Ran run(const Case& c, bool served, const std::function<void(Qwen4FastEngine&)>& set) {
    auto  p = dry_engine(served);
    auto& e = *p;
    if (set) set(e);
    Ran        r;
    const auto toks = place(e, c);
    e.dry_step.sink = [&r](const char* kind, const char*, uint64_t h) { r.notes.push_back({kind, h}); };
    step(e, c, toks, r);
    for (const uint32_t seat : c.seats) {
        r.kept.push_back(e.slot_deq_pl_valid_hi[seat]);
        r.last.push_back(e.last_accepted_h_row[seat]);
        r.log.push_back(e.tokens_for_slot(seat).size());
    }
    r.seat0 = e.cur_seq_pos;
    return r;
}

// All of `r` in one number: the calls in order, the words and rows handed back, the state left behind.
uint64_t digest(const Ran& r) {
    uint64_t   h   = 14695981039346656037ULL;
    const auto all = [&h](const auto& v) {
        h = fnv1a_pod(h, uint64_t(v.size()));
        for (const auto& x : v) h = fnv1a_pod(h, x);
    };
    for (const Note& n : r.notes) all(n.kind), h = fnv1a_pod(h, n.hash);
    all(r.next), all(r.logits), all(r.vals), all(r.kept), all(r.last), all(r.log);
    return fnv1a_pod(fnv1a_pod(fnv1a_pod(h, r.seat0), r.taps), uint32_t(r.ok));
}

std::vector<std::string> g_lines;  // what this build's steps are, a line a case

void note(const Case& c, const char* how, bool served, const std::function<void(Qwen4FastEngine&)>& set = {}) {
    const Ran r = run(c, served, set);
    char      line[200];
    std::snprintf(line, sizeof line, "%s, %s%s: %s, %zu calls, all=%016llx", c.name, how, served ? ", served" : "",
                  r.ok ? "ran" : "stopped", r.notes.size(), static_cast<unsigned long long>(digest(r)));
    g_lines.push_back(line);
}

const std::vector<Case>& cases() {
    static const std::vector<Case> v = {
        {"1 chat, 1 row", {0u}, {1u}, {0u}},
        {"1 chat, 1 row behind 3000", {3u}, {1u}, {3000u}},
        {"1 chat, 20 rows behind 3000", {1u}, {20u}, {3000u}},
        {"1 chat, 77 rows, best 64", {0u}, {77u}, {0u}, true, true},
        {"1 chat, 512 rows, not the last piece", {0u}, {512u}, {512u}, false},
        {"1 chat, 517 rows with taps", {5u}, {517u}, {1024u}, true, false, true},
        {"1 chat, 4096 rows", {2u}, {4096u}, {0u}},
        {"2 chats", {0u, 1u}, {64u, 200u}, {0u, 0u}, true, true},
        {"3 chats, one writes", {4u, 0u, 9u}, {1u, 130u, 16u}, {700u, 128u, 0u}, true, false, true},
        {"8 chats", {7u, 6u, 5u, 4u, 3u, 2u, 1u, 0u}, {1u, 1u, 1u, 1u, 300u, 17u, 64u, 513u}, {9u, 90u, 900u, 5000u, 0u, 1u, 640u, 0u}, true, true},
        {"4 chats, no words", {0u, 1u, 2u, 3u}, {5u, 6u, 7u, 8u}, {0u, 8u, 0u, 8u}, false},
    };
    return v;
}

void all_cases(bool served) {
    for (const Case& c : cases()) {
        note(c, "as it is", served);
        note(c, "tiles refused", served, [](Qwen4FastEngine& e) { e.dry_step.flash = false; });
        note(c, "every part refused", served, [](Qwen4FastEngine& e) { e.dry_step.flash = e.dry_step.tiled = e.dry_step.experts = e.dry_step.recurrent = false; });
        note(c, "waves, norm joined", served, [](Qwen4FastEngine& e) { e.dry_step.wave = e.dry_step.normed = true; });
        note(c, "pictures' positions apart", served, [](Qwen4FastEngine& e) { e.s_rope_pos = 0x7000000000ULL; });
        note(c, "FP8 head", served, [](Qwen4FastEngine& e) { e.levers.lm_head_fp8 = true; e.lm_head_w_f8_scale = 0.5f; });
        note(c, "other levers", served, [](Qwen4FastEngine& e) {
            e.levers.fused_hc_post_norm = !e.levers.fused_hc_post_norm;
            e.levers.prefill_fused_ops  = !e.levers.prefill_fused_ops;
            e.levers.fwht_kv = e.has_fwht = true;
            e.levers.incr_kv_deq = false;
            e.has_gdn_ns_fast = e.has_sh_add_fast = false;
        });
    }
}

void refuses() {
    auto                 p = dry_engine(true);
    std::vector<int32_t> next, three(3u, 1);
    int32_t              word = 0;
    const auto no = [&](bool ran, const char* what) {
        ++g_run;
        g_bad += ran ? 1 : 0;
        std::printf("%s refused: %s\n", ran ? "FAIL" : "ok  ", what);
    };
    no(p->prompt_one_chat({}, word, 0u, -1, {}), "no row");
    no(p->prompt_one_chat(three, word, 16u, 0, {}), "a seat there is not");
    no(p->prompt_one_chat(three, word, 1u, 8190, {}), "past the chat's room");
    no(p->prompt_chats(three, {1u}, {3u}, {0u}, {}, next), "one chat as several");
    no(p->prompt_chats(three, {1u, 1u}, {1u, 2u}, {0u, 0u}, {}, next), "a seat twice");
    no(p->prompt_chats(three, {1u, 2u}, {1u, 1u}, {0u, 0u}, {}, next), "tokens that are not the rows");
    p->slot_gdn_is_tile4[1] = 1u;
    no(p->prompt_one_chat(three, word, 1u, 64, {}), "a state in the other layout");
}

// The host's time of a step without a card, the hashes of the notes in it: the median of `rounds`.
bool times(uint32_t rounds) {
    bool whole = true;
    for (const Case& c : cases()) {
        auto                p = dry_engine(true);
        std::vector<double> ms;
        Ran                 r;  // its rows' room is used again, as the runner's is
        p->dry_step.sink = [](const char*, const char*, uint64_t) {};
        for (uint32_t i = 0u; i <= rounds; ++i) {
            const auto toks = place(*p, c);
            const auto t0 = std::chrono::steady_clock::now();
            step(*p, c, toks, r);
            if (i > 0u) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            whole = whole && r.ok;
        }
        std::sort(ms.begin(), ms.end());
        std::printf("host ms a step, %s: %.3f\n", c.name, ms[rounds / 2u]);
    }
    if (!whole) std::printf("FAIL a step did not run to its end\n");
    return whole;
}

// This build's lines against those of the file at `path`, or into it.
void against(const char* path, bool write) {
    if (write) {
        std::ofstream out(path);
        for (const std::string& l : g_lines) out << l << "\n";
        return;
    }
    std::ifstream in(path);
    std::string   want;
    for (const std::string& l : g_lines) {
        if (!std::getline(in, want)) want = "no line";
        const bool same = l == want;
        ++g_run;
        g_bad += same ? 0 : 1;
        std::printf("%s %s\n", same ? "ok  " : "FAIL", l.c_str());
        if (!same) std::printf("     the reference says: %s\n", want.c_str());
    }
    const bool more = static_cast<bool>(std::getline(in, want));
    g_bad += more ? 1 : 0;
    if (more) std::printf("FAIL the reference has more lines: %s\n", want.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    const std::string_view how = argc == 3 ? argv[1] : "";
    if (how == "--time") return times(uint32_t(std::max(1, std::atoi(argv[2])))) ? 0 : 1;
    if (argc != 2 && how != "--write") return std::printf("usage: test_qwen4_prompt_step [--write] REFERENCE | --time ROUNDS\n"), 2;
    all_cases(true);
    all_cases(false);
    against(argv[argc - 1], how == "--write");
    refuses();
    std::printf("%d of %d as they should be\n", g_run - g_bad, g_run);
    return g_bad == 0 ? 0 : 1;
}
