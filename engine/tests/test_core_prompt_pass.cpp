// CPU test of the exact layer ladder (banz/core/prompt_pass.hpp, BANZ_PROMPT_LADDER). The arithmetic (rows a layer
// runs, the tail, the end E aligned to pieces, the resume floor), the rule read from the real model specs (DeepSeek:
// upper layers 21 to 39, window 128; Qwen4: none), the cut of a real compiled DeepSeek step at its first upper layer,
// and the sheet's host test on a reference layer stack at small widths (40 layers, a = 21, W 8, 5 drafter rows,
// prompt 300): the full prompt run against the ladder run, bytes equal for the last row's logits, every key of every
// lower layer, every upper layer's last W window rows and the drafter seed (the top 3 layers' last 5 rows); a next turn
// that goes on from the end, and a resume at the floor, equal to the full run; a resume below the floor and a ladder
// one window short (the negative controls) differ. A launch that goes on in a smaller row bucket once the rows still
// needed fit it (BANZ_CORE_LADDER_ROWS) reads equal to the full run; one row too few differs.
#include "banz/core/ab_switch.hpp"
#include "banz/core/prompt_last_probe.hpp"
#include "banz/core/prompt_pass.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

using banz::core::PromptLadder;

constexpr PromptLadder kDs{40u, 21u, 128u, 160u};

void test_arithmetic() {
    REQUIRE(banz::core::ladder_rows_at(kDs, 39u) == 288u);
    REQUIRE(banz::core::ladder_rows_at(kDs, 21u) == 2592u);
    REQUIRE(banz::core::ladder_rows_at(kDs, 20u) == UINT64_MAX && banz::core::ladder_rows_at(kDs, 40u) == 0u);
    REQUIRE(banz::core::ladder_tail_rows(kDs) == 2592u);
    for (uint32_t j = 22u; j < 40u; ++j) {  // a row a layer runs had right inputs: one window more below it
        REQUIRE(banz::core::ladder_rows_at(kDs, j - 1u) == banz::core::ladder_rows_at(kDs, j) + kDs.window);
    }
    REQUIRE(banz::core::ladder_end(kDs, 13900u, 0u) == 11308u);
    REQUIRE(banz::core::ladder_end(kDs, 13900u, 2048u) == 10240u);
    REQUIRE(banz::core::ladder_end(kDs, 2592u, 2048u) == 0u && banz::core::ladder_end(kDs, 4000u, 2048u) == 0u);
    REQUIRE(banz::core::resume_floor(kDs, 11308u) == 11308u + 128u * 19u);
    REQUIRE(banz::core::resume_floor(kDs, 11308u) <= 13900u - 160u);  // never above the drafter's first row
    REQUIRE(banz::core::resume_floor(kDs, 0u) == 0u);
    constexpr PromptLadder none{40u, 40u, 128u, 160u};
    REQUIRE(none.empty() && banz::core::ladder_end(none, 100000u, 0u) == 0u && banz::core::ladder_tail_rows(none) == 0u);
    constexpr PromptLadder yoco{40u, 0u, 128u, 0u};  // a model whose last 20 layers read keys only
    REQUIRE(banz::core::ladder_rows_at(yoco, 0u) == 40u * 128u && banz::core::ladder_rows_at(yoco, 39u) == 128u);
}

bool load(const std::string& root, const char* file, ge::ModelGraphSpec& spec) {
    std::string err;
    const bool  ok = ge::ModelGraphSpec::load_file(root + "/models/" + file, spec, &err);
    if (!ok) std::fprintf(stderr, "  %s: %s\n", file, err.c_str());
    return ok;
}

void test_rule_from_specs(const std::string& root) {
    ge::ModelGraphSpec ds{};
    REQUIRE(load(root, "deepseek_v4_1_flash_1214.json", ds));
    const PromptLadder l = banz::core::prompt_ladder_from(ds, 160u);
    REQUIRE(l.layers == 40u && l.first_upper == 21u && l.window == 128u && l.tap_rows == 160u);
    REQUIRE(banz::core::prompt_ladder_from(ds, 0u).tap_rows == 1u);
    ge::ModelGraphSpec qw{};
    REQUIRE(load(root, "qwen4_35b_a3b.json", qw));
    REQUIRE(banz::core::prompt_ladder_from(qw, 160u).empty());
    ge::ModelGraphSpec er{};  // a second shape with a ladder: sparse layers every 7th keep state, so only 42 is upper
    REQUIRE(load(root, "ernie55_flash.json", er));
    const PromptLadder e = banz::core::prompt_ladder_from(er, 160u);
    REQUIRE(e.layers == 43u && e.first_upper == 42u && e.window == 128u);
    REQUIRE(banz::core::ladder_tail_rows(e) == 288u && banz::core::ladder_end(e, 13925u, 2048u) == 12288u);
    REQUIRE(banz::core::resume_floor(e, 12288u) == 12416u);
}

// ---- The cut layer and floor follow the spec alone: a kv source moved up, a wider window, an upper layer left
// uncompressed (it reads no source, so it keeps every key) each move them, with no model code touched.
void test_rule_follows_spec(const std::string& root) {
    ge::ModelGraphSpec ds{};
    REQUIRE(load(root, "deepseek_v4_1_flash_1214.json", ds));
    ge::ModelGraphSpec moved = ds;
    moved.layer_schedule.kv_source_layers.push_back(30u);
    const PromptLadder m = banz::core::prompt_ladder_from(moved, 160u);
    REQUIRE(m.first_upper == 31u && banz::core::ladder_tail_rows(m) == 160u + 128u * 9u);
    ge::ModelGraphSpec wide = ds;
    wide.attention.sliding_window_size = 256u;
    const PromptLadder w = banz::core::prompt_ladder_from(wide, 160u);
    REQUIRE(w.first_upper == 21u && banz::core::resume_floor(w, 10240u) == 10240u + 256u * 19u);
    ge::ModelGraphSpec plain = ds;
    plain.layer_schedule.compress_ratios[35] = 0u;
    REQUIRE(plain.is_sparse_layer(35u) && banz::core::prompt_ladder_from(plain, 160u).first_upper == 36u);
}

// Ops past the cut without a layer: only the head (final_norm, lm_head_sram_shortlist at -2). It writes the step's
// logits scratch alone (no key, window, tap, index or compressor write a later row, drafter, resume or saved window
// reads), and every launch without a wanted row already skips it (tools/banz_dsv41_session.hpp epilogue pruning).
// Any other op without a layer past the cut, planted at the end or right after the cut, refuses the cut.
void test_cut_skips_only_the_head(const std::vector<banz::OpDispatchRecord>& ops, size_t cut) {
    std::vector<std::string> unlayered;
    for (size_t i = cut; i < ops.size(); ++i) {
        if (ops[i].layer_idx < 0) unlayered.push_back(ops[i].op_name);
    }
    REQUIRE((unlayered == std::vector<std::string>{"final_norm", "lm_head_sram_shortlist"}));
    for (size_t i = cut; i < ops.size(); ++i) REQUIRE(ops[i].layer_idx >= 0 || banz::core::head_op(ops[i]));
    std::vector<banz::OpDispatchRecord> planted = ops;
    banz::OpDispatchRecord              tap     = ops.back();
    tap.op_name                                 = "mtp_tap_write";
    planted.push_back(tap);
    REQUIRE(!banz::core::head_op(tap) && banz::core::ladder_cut_op(planted, 21u) == 0u);
    planted                    = ops;
    banz::OpDispatchRecord pro = ops[cut];
    pro.layer_idx              = -1;
    pro.op_name                = "kv_commit";
    planted.insert(planted.begin() + static_cast<std::ptrdiff_t>(cut) + 1, pro);
    REQUIRE(banz::core::ladder_cut_op(planted, 21u) == 0u);
}

// The ops of a real compiled DeepSeek prompt step of 256 rows on rank 0 of 4 (the indexer on the card when asked).
std::vector<banz::OpDispatchRecord> real_step_ops(const std::string& root, bool indexer_on_card) {
    ge::ModelGraphSpec spec{};
    REQUIRE(load(root, "deepseek_v4_1_flash_1214.json", spec));
    ge::CompileOptions opts    = ge::CompileOptions::for_cpu_dry_run(4u, 0u);
    opts.mode                  = ge::TurboMode::Tier3FullResident;
    opts.batch_rows            = 256u;
    opts.context_len           = 16384u;
    opts.dsv41_indexer_on_card = indexer_on_card;
    ge::LayerGraph                graph;
    ge::CompileVerificationReport rep{};
    REQUIRE(ge::LayerGraph::compile(spec, opts, graph, &rep) && rep.ok);
    ge::MmeDescriptorCache mme;
    ge::TpcKernelRegistry  reg;
    ge::SramArena          sram(0x0000001000000000ULL);
    banz::StepExecConfig   cfg{};
    cfg.world_size = 4u;
    banz::StepExecutor planner(graph, mme, reg, sram, cfg);
    banz::StepRequest  req{};
    req.prefill_chunk_tokens = 256u;
    const banz::StepExecTrace trace = planner.compile_step_plan(req);
    REQUIRE(trace.ok);
    return trace.ops;
}

void test_cut_of_real_step(const std::string& root) {
    banz::StepExecTrace trace;
    trace.ops        = real_step_ops(root, false);
    const size_t cut = banz::core::ladder_cut_op(trace.ops, 21u);
    REQUIRE(cut > 0u && trace.ops[cut].layer_idx == 21 && trace.ops[cut - 1u].layer_idx <= 20);
    for (size_t i = 0u; i < cut; ++i) REQUIRE(trace.ops[i].layer_idx <= 20);
    std::vector<banz::OpDispatchRecord> back = trace.ops;  // a lower layer op after an upper one: no cut
    back.push_back(trace.ops[cut - 1u]);
    REQUIRE(banz::core::ladder_cut_op(back, 21u) == 0u);
    REQUIRE(banz::core::ladder_cut_op(trace.ops, 40u) == 0u);
    test_cut_skips_only_the_head(trace.ops, cut);
    for (uint32_t k = 22u; k < 40u; ++k) {  // BANZ_CORE_LADDER_LAYERS cuts at any upper layer: a clean cut at each
        const size_t at = banz::core::ladder_cut_op(trace.ops, k);
        REQUIRE(at > cut && trace.ops[at].layer_idx == int32_t(k) && trace.ops[at - 1u].layer_idx < int32_t(k));
        for (size_t i = 0u; i < at; ++i) REQUIRE(trace.ops[i].layer_idx < int32_t(k));
        for (size_t i = at; i < trace.ops.size(); ++i) {
            REQUIRE(trace.ops[i].layer_idx >= int32_t(k) || banz::core::head_op(trace.ops[i]));
        }
    }
}

// The index layers 24, 28, 32 and 36 keep no state of their own that rows the ladder leaves out would miss, read from
// the real compiled plan (the indexer on the card and off): the ops only a kv source runs (layer 20's that index layer
// 24 does not: compressor, compressed rows, index keys) are in no upper layer; an upper layer writes only its window
// ring (kv_win_write, at the row's own position); an index layer's ops past a window layer's (the scoring of layer
// 20's index keys and its all reduce) write nothing.
void test_index_layers_keep_no_state(const std::string& root) {
    for (const bool on_card : {true, false}) {
        std::map<int32_t, std::set<std::string>> names;  // layer -> op names
        for (const banz::OpDispatchRecord& op : real_step_ops(root, on_card)) names[op.layer_idx].insert(op.op_name);
        std::set<std::string> source_only;  // what layer 20 (a kv source) runs and index layer 24 does not
        for (const std::string& n : names[20]) {
            if (names[24].count(n) == 0u) source_only.insert(n);
        }
        REQUIRE(source_only.count("csa_kv_write") == 1u);
        REQUIRE(source_only.count("idx_k_write") == (on_card ? 1u : 0u));
        for (int32_t j = 21; j < 40; ++j) {
            for (const std::string& n : names[j]) {
                const bool writes = n.size() > 6u && n.compare(n.size() - 6u, 6u, "_write") == 0;
                const bool clean  = source_only.count(n) == 0u && (!writes || n == "kv_win_write");
                if (!clean) std::fprintf(stderr, "  layer %d runs %s (indexer on card %d)\n", j, n.c_str(), on_card);
                REQUIRE(clean);
            }
        }
        for (const int32_t j : {24, 28, 32, 36}) {
            size_t extra = 0u;
            for (const std::string& n : names[j]) extra += names[22].count(n) == 0u ? 1u : 0u;
            REQUIRE(extra == 0u || on_card);  // with the indexer on the card it scores layer 20's keys
        }
    }
}

// ---- The reference layer stack: lower layers read every earlier key of their own; upper layers read the W rows
// before a row and itself of their own and every key of the last lower layer (a kv source). Values are 64 bit words
// mixed at every layer, so a row's output changes with any word it reads, however deep (float sums at small widths
// would wash a stale row out within a few layers and hide a wrong ladder).

using Vec = uint64_t;

struct Stack {
    PromptLadder                  l;
    std::vector<std::vector<Vec>> keys;  // [layer][position]: written when the row runs the layer
    std::vector<std::vector<Vec>> outs;  // [layer][position]
};

constexpr Vec kStale = 0x7575757575757575ull;  // what an unrun row leaves: another chat's bytes

Stack make_stack(const PromptLadder& l, uint32_t positions, Vec poison = kStale) {
    Stack s{l, {}, {}};
    s.keys.assign(l.layers, std::vector<Vec>(positions, poison));
    s.outs.assign(l.layers, std::vector<Vec>(positions, poison));
    return s;
}

constexpr Vec mix(Vec z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

Vec sum_rows(const std::vector<Vec>& rows, uint32_t from, uint32_t to) {
    Vec sum = 0u;
    for (uint32_t q = from; q < to; ++q) sum = sum * 31u + rows[q];
    return sum;
}

// Row p through layer j: its key, then its output from what the layer reads.
void run_layer(Stack& s, uint32_t j, uint32_t p, Vec x) {
    s.keys[j][p] = mix(x ^ (Vec(j) << 40));
    Vec y        = x;
    if (j < s.l.first_upper) {
        y += 3u * sum_rows(s.keys[j], 0u, p + 1u);
    } else {
        const uint32_t w0 = p > s.l.window ? p - s.l.window : 0u;  // the W rows before it and itself
        y += 5u * sum_rows(s.keys[j], w0, p + 1u) + 7u * sum_rows(s.keys[s.l.first_upper - 1u], 0u, p + 1u);
    }
    s.outs[j][p] = mix(y ^ Vec(j));
}

// A row's input word from its token.
Vec seed(const Stack&, uint32_t token) {
    return mix(token + 1u);
}

// ---- The float stack: the same reads in floats, so a poison may be NaN or infinity. Its upper layers read their
// window in blocks of 4 keys (a gathered attention tile holds whole rows below a row's window) masked by a select
// (a key out of the window adds nothing) or by a multiply with 0 (it adds 0 x key: 0 x NaN is NaN, 0 x inf is NaN).

enum class Mask : uint8_t { kSelect, kMultiply };

struct FStack {
    PromptLadder                    l;
    std::vector<std::vector<float>> keys;
    std::vector<std::vector<float>> outs;
    Mask                            mask = Mask::kSelect;
};

FStack make_fstack(const PromptLadder& l, uint32_t positions, float poison, Mask mask) {
    FStack s{l, {}, {}, mask};
    s.keys.assign(l.layers, std::vector<float>(positions, poison));
    s.outs.assign(l.layers, std::vector<float>(positions, poison));
    return s;
}

float seed(const FStack&, uint32_t token) {
    return float(token % 1009u) / 1009.0f - 0.5f;
}

// Upper layer j's window part for row p: keys [w0, p] of its own, read in 4 key blocks from the block of w0.
float window_sum(const FStack& s, uint32_t j, uint32_t p) {
    const uint32_t w0  = p > s.l.window ? p - s.l.window : 0u;
    float          acc = 0.0f;
    for (uint32_t q = w0 - w0 % 4u; q <= p; ++q) {
        const bool in = q >= w0;
        if (s.mask == Mask::kMultiply) acc += (in ? 0.5f : 0.0f) * s.keys[j][q];
        if (s.mask == Mask::kSelect && in) acc += 0.5f * s.keys[j][q];
    }
    return acc;
}

void run_layer(FStack& s, uint32_t j, uint32_t p, float x) {
    s.keys[j][p]   = std::sin(x * 1.37f + 0.01f * float(j));
    const uint32_t src = j < s.l.first_upper ? j : s.l.first_upper - 1u;  // every key of its own, or the kv source's
    float          acc = j < s.l.first_upper ? 0.0f : window_sum(s, j, p);
    for (uint32_t q = 0u; q <= p; ++q) acc += 0.125f * s.keys[src][q];
    s.outs[j][p] = std::tanh(x + 0.01f * acc);
}

// Rows [from, to) of `tokens`, row major as a prompt piece runs; rows before `end` stop below the upper layers.
template <class S>
void run_rows(S& s, const std::vector<uint32_t>& tokens, uint32_t from, uint32_t to, uint32_t end) {
    for (uint32_t p = from; p < to; ++p) {
        auto           x    = seed(s, tokens[p]);
        const uint32_t tops = p < end ? s.l.first_upper : s.l.layers;
        for (uint32_t j = 0u; j < tops; ++j) {
            run_layer(s, j, p, x);
            x = s.outs[j][p];
        }
    }
}

bool same(const Vec& a, const Vec& b) {
    return a == b;
}

// Bit equal and finite: a NaN read equals nothing.
bool same(const float& a, const float& b) {
    return std::isfinite(a) && std::memcmp(&a, &b, sizeof(float)) == 0;
}

template <class V>
bool same_rows(const std::vector<V>& a, const std::vector<V>& b, uint32_t from, uint32_t to) {
    for (uint32_t q = from; q < to; ++q) {
        if (!same(a[q], b[q])) return false;
    }
    return true;
}

// Everything the first token and the decode after it read: last logits, lower keys, upper windows, drafter seed.
template <class S>
bool first_token_equal(const S& a, const S& b, uint32_t P) {
    const PromptLadder& l = a.l;
    if (!same(a.outs[l.layers - 1u][P - 1u], b.outs[l.layers - 1u][P - 1u])) return false;
    for (uint32_t j = 0u; j < l.first_upper; ++j) {
        if (!same_rows(a.keys[j], b.keys[j], 0u, P)) return false;
    }
    for (uint32_t j = l.first_upper; j < l.layers; ++j) {
        if (!same_rows(a.keys[j], b.keys[j], P - l.window, P)) return false;
    }
    for (uint32_t j = l.layers - 3u; j < l.layers; ++j) {
        if (!same_rows(a.outs[j], b.outs[j], P - l.tap_rows, P)) return false;
    }
    return true;
}

std::vector<uint32_t> tokens_of(uint32_t n, uint32_t salt) {
    std::vector<uint32_t> t(n);
    for (uint32_t i = 0u; i < n; ++i) t[i] = (i * 2654435761u + salt) % 50021u;
    return t;
}

constexpr PromptLadder kSmall{40u, 21u, 8u, 5u};
constexpr uint32_t     kPrompt = 300u;
constexpr uint32_t     kTurn   = 340u;

Stack prompt_run(const std::vector<uint32_t>& t, uint32_t end) {
    Stack s = make_stack(kSmall, kTurn);
    run_rows(s, t, 0u, kPrompt, end);
    return s;
}

void test_ladder_equals_full() {
    const std::vector<uint32_t> t    = tokens_of(kTurn, 17u);
    const Stack                 full = prompt_run(t, 0u);
    for (const uint32_t align : {0u, 16u, 64u}) {
        const uint32_t end = banz::core::ladder_end(kSmall, kPrompt, align);
        REQUIRE(end > 0u && end <= kPrompt - banz::core::ladder_tail_rows(kSmall));
        REQUIRE(first_token_equal(full, prompt_run(t, end), kPrompt));
    }
    const uint32_t end = banz::core::ladder_end(kSmall, kPrompt, 0u);
    REQUIRE(!first_token_equal(full, prompt_run(t, end + kSmall.window), kPrompt));  // one window short
    REQUIRE(!first_token_equal(full, prompt_run(t, end + 1u), kPrompt));             // one row short
    PromptLadder no_tap = kSmall;  // the tree's ladder without the drafter's rows: the seed differs
    no_tap.tap_rows = 1u;
    REQUIRE(!first_token_equal(full, prompt_run(t, banz::core::ladder_end(no_tap, kPrompt, 0u)), kPrompt));
}

// After the prompt the chat goes on from `from` (rows [from, kTurn) of the next turn run every layer): every new row's
// logits (each may sample a token), the last logits and every upper window equal the full run's, or not.
bool turn_equal(const std::vector<uint32_t>& t, uint32_t end, uint32_t from) {
    Stack full = prompt_run(t, 0u);
    Stack lad  = prompt_run(t, end);
    run_rows(full, t, from, kTurn, 0u);
    run_rows(lad, t, from, kTurn, 0u);
    return first_token_equal(full, lad, kTurn) && same_rows(full.outs.back(), lad.outs.back(), from, kTurn);
}

void test_later_turns() {
    const std::vector<uint32_t> t     = tokens_of(kTurn, 29u);
    const uint32_t              end   = banz::core::ladder_end(kSmall, kPrompt, 0u);
    const uint32_t              floor = banz::core::resume_floor(kSmall, end);
    REQUIRE(floor > end && floor <= kPrompt - kSmall.tap_rows);
    REQUIRE(turn_equal(t, end, kPrompt));            // a normal next turn: on from the end of the prompt
    REQUIRE(turn_equal(t, end, floor));              // a resume at the floor
    REQUIRE(!turn_equal(t, end, floor - 1u));        // one row below it: the guard's case
    REQUIRE(!turn_equal(t, end, end));
}

// A ladder read of a kTurn row prompt that keeps a point `keep` inside it (a stop saved there): upper layer j also
// runs rows [keep_point_from(j) + shift, keep). A row stops at the first layer it does not run (bounds grow with j).
Stack keep_run(const std::vector<uint32_t>& t, uint32_t end, uint32_t keep, uint32_t shift) {
    Stack s = make_stack(kSmall, kTurn);
    for (uint32_t p = 0u; p < kTurn; ++p) {
        Vec x = mix(t[p] + 1u);
        for (uint32_t j = 0u; j < kSmall.layers; ++j) {
            const bool kept = p < keep && p >= banz::core::keep_point_from(kSmall, j, keep) + shift;
            if (j >= kSmall.first_upper && p < end && !kept) break;
            run_layer(s, j, p, x);
            x = s.outs[j][p];
        }
    }
    return s;
}

void test_keep_point() {
    REQUIRE(banz::core::keep_point_from(kDs, 39u, 10000u) == 10000u - 288u);
    REQUIRE(banz::core::keep_point_from(kDs, 21u, 10000u) == 10000u - 2592u);
    REQUIRE(banz::core::keep_point_from(kDs, 20u, 10000u) == 0u && banz::core::keep_point_from(kDs, 21u, 100u) == 0u);
    const std::vector<uint32_t> t    = tokens_of(kTurn, 41u);
    Stack                       full = make_stack(kSmall, kTurn);
    run_rows(full, t, 0u, kTurn, 0u);
    const uint32_t end  = banz::core::ladder_end(kSmall, kTurn, 0u);
    const uint32_t keep = end - 8u;
    REQUIRE(keep > banz::core::ladder_tail_rows(kSmall));
    const Stack kept = keep_run(t, end, keep, 0u);
    REQUIRE(first_token_equal(full, kept, keep));     // everything a chat stopped at the point reads
    REQUIRE(first_token_equal(full, kept, kTurn));    // the prompt's own first token unchanged
    REQUIRE(!first_token_equal(full, keep_run(t, end, keep, 1u), keep));  // one row short at every layer
}

// A later chat may go on from any point within the runner's truncate room R of the prompt's end (reuse goes back that
// far with the ladder off): with resume_rows R upper layer j runs the last max(D, R) + W x (L - j) rows, so the floor
// is at most P - R and a resume there equals the full run; the ladder without it differs there.
void test_resume_room() {
    PromptLadder room = kDs;
    room.resume_rows  = 2048u;
    REQUIRE(banz::core::ladder_rows_at(room, 39u) == 2048u + 128u);
    REQUIRE(banz::core::ladder_tail_rows(room) == 2048u + 128u * 19u);
    for (const uint32_t p : {13900u, 40000u, 121000u}) {
        const uint32_t end = banz::core::ladder_end(room, p, 2048u);
        REQUIRE(end > 0u && banz::core::resume_floor(room, end) <= p - 2048u);
    }
    REQUIRE(banz::core::ladder_end(room, 4480u, 2048u) == 0u);  // within the tail: no row skips
    PromptLadder small = kSmall;
    small.resume_rows  = 24u;
    const std::vector<uint32_t> t   = tokens_of(kTurn, 53u);
    const uint32_t              end = banz::core::ladder_end(small, kPrompt, 0u);
    REQUIRE(end > 0u && banz::core::resume_floor(small, end) <= kPrompt - 24u);
    REQUIRE(turn_equal(t, end, kPrompt - 24u));
    REQUIRE(!turn_equal(t, banz::core::ladder_end(kSmall, kPrompt, 0u), kPrompt - 24u));
}

// A stop kept inside the part of the prompt that runs every layer (at or past the end, below the floor): the end moves
// down, on a piece edge, until the floor reaches the stop, and a chat that goes on from the stop equals the full run; a
// stop below the end leaves the end where it is (the read would run the upper layers far back for it).
void test_keep_inside_uncut() {
    const uint32_t              end   = banz::core::ladder_end(kSmall, kPrompt, 0u);
    const std::vector<uint32_t> keeps{end + 10u};
    const uint32_t              moved = banz::core::ladder_end_keeping(kSmall, kPrompt, 0u, keeps);
    REQUIRE(moved < end && banz::core::resume_floor(kSmall, moved) <= keeps[0]);
    const std::vector<uint32_t> t = tokens_of(kTurn, 59u);
    REQUIRE(turn_equal(t, moved, keeps[0]));
    REQUIRE(!turn_equal(t, end, keeps[0]));
    const std::vector<uint32_t> far{end - 1u}, none{};
    REQUIRE(banz::core::ladder_end_keeping(kSmall, kPrompt, 0u, far) == end);
    REQUIRE(banz::core::ladder_end_keeping(kSmall, kPrompt, 0u, none) == end);
    REQUIRE(banz::core::ladder_end_keeping(kSmall, kPrompt, 16u, keeps) % 16u == 0u);
    PromptLadder ds = kDs;
    ds.resume_rows  = 2048u;
    const std::vector<uint32_t> stop{32768u};  // a 35,768 token prompt: end 30,720, floor 33,152
    REQUIRE(banz::core::ladder_end(ds, 35768u, 2048u) == 30720u);
    REQUIRE(banz::core::ladder_end_keeping(ds, 35768u, 2048u, stop) == 28672u);
}

// Every rank's cut, met over the rank threads' reduce: each rank keeps its own cut (op indices differ with each rank's
// plan) when every rank has a clean one, and all take 0 (the whole step) when any rank has none.
std::vector<size_t> agreed(std::vector<size_t> cuts) {
    banz::RankOrderReduce   reduce(static_cast<uint32_t>(cuts.size()));
    std::vector<int>         ok(cuts.size(), 0);
    std::vector<std::thread> threads;
    for (uint32_t r = 0u; r < cuts.size(); ++r) {
        threads.emplace_back([&, r] {
            std::string err;
            ok[r] = banz::core::agree_ladder_cut(&reduce, r, static_cast<uint32_t>(cuts.size()), cuts[r], &err);
        });
    }
    for (std::thread& t : threads) t.join();
    for (const int o : ok) REQUIRE(o == 1);
    return cuts;
}

void test_rank_agreement() {
    REQUIRE((agreed({12877u, 12901u, 12877u, 12890u}) == std::vector<size_t>{12877u, 12901u, 12877u, 12890u}));
    REQUIRE((agreed({12877u, 0u, 12877u, 12877u}) == std::vector<size_t>{0u, 0u, 0u, 0u}));
    REQUIRE((agreed({0u, 0u}) == std::vector<size_t>{0u, 0u}));
    size_t      one = 500u;
    std::string err;
    REQUIRE(banz::core::agree_ladder_cut(nullptr, 0u, 1u, one, &err) && one == 500u);  // one card: nothing to meet
}

// ---- BANZ_CORE_LADDER_LAYERS: a launch runs the layers its rows need (ladder_launch_layers), not all from E on.

void test_layers_arithmetic() {
    PromptLadder room = kDs;
    room.resume_rows  = 2031u;  // live's truncate room
    const uint32_t P = 13975u, end = banz::core::ladder_end(room, P, 2048u);
    REQUIRE(end == 8192u);  // rs2's 1 chat 14K: 5,783 rows run every layer today
    const uint32_t from = banz::core::ladder_from_keeping(room, P, end, {});
    REQUIRE(from == P - 2031u - 128u * 19u);
    for (uint32_t j = room.first_upper; j < room.layers; ++j) {  // the same rows ladder_rows_at gives every layer
        const uint64_t first = P - banz::core::ladder_rows_at(room, j);
        REQUIRE(banz::core::ladder_layers_at(room, from, first) == j + 1u);
        REQUIRE(banz::core::ladder_layers_at(room, from, first - 1u) == std::max(j, room.first_upper));
    }
    REQUIRE(banz::core::ladder_layers_at(room, 0u, 5u) == 40u && banz::core::ladder_layers_at(room, from, 0u) == 21u);
    REQUIRE(banz::core::ladder_layers_at(room, from, P - 1u) == 40u);
    using Row = banz::core::LadderRow;
    const std::vector<Row> piece4{{from, 8192u, false}, {from, 10239u, false}};
    REQUIRE(banz::core::ladder_launch_layers(room, piece4) == 27u);  // 6 of 19 upper layers instead of all
    const std::vector<Row> piece5{{from, 10240u, false}, {from, 12287u, false}};
    REQUIRE(banz::core::ladder_launch_layers(room, piece5) == 40u);
    const std::vector<Row> low{{from, 100u, false}}, back{{from, 100u, true}}, mixed{{from, 100u, false}, {0u, 3u, false}};
    REQUIRE(banz::core::ladder_launch_layers(room, low) == 21u && banz::core::ladder_launch_layers(room, back) == 40u);
    REQUIRE(banz::core::ladder_launch_layers(room, mixed) == 40u && banz::core::ladder_launch_layers(room, {}) == 40u);
    REQUIRE(banz::core::resume_floor(room, from) == P - 2031u && banz::core::resume_floor(room, end) < P - 2031u);
    // a planned stop at or past the floor of the aligned end keeps its floor; one below it is left (missed as today)
    const uint32_t keep = banz::core::resume_floor(room, end) + 100u;
    const std::vector<uint32_t> keeps{keep, end - 1u};
    const uint32_t kept = banz::core::ladder_from_keeping(room, P, end, keeps);
    REQUIRE(kept >= end && kept < from && banz::core::resume_floor(room, kept) <= keep);
    REQUIRE(banz::core::ladder_from_keeping(room, P, 0u, {}) == 0u && banz::core::ladder_from_keeping(room, 4000u, 0u, {}) == 0u);
    bool bad = true;
    REQUIRE(banz::core::ladder_layers_mode_of(nullptr, &bad) == 0u && !bad);
    REQUIRE(banz::core::ladder_layers_mode_of("0", &bad) == 0u && !bad);
    REQUIRE(banz::core::ladder_layers_mode_of("1", &bad) == 1u && !bad);
    REQUIRE(banz::core::ladder_layers_mode_of("2", &bad) == 2u && !bad);
    REQUIRE(banz::core::ladder_layers_mode_of("11", &bad) == 0u && bad);
    REQUIRE(banz::core::ladder_layers_mode_of("on", &bad) == 0u && bad);
    REQUIRE(banz::core::serve_ladder(kDs, 2031u, 1u, 128u).resume_rows == 2031u);
    REQUIRE(banz::core::serve_ladder(kDs, 2031u, 0u, 128u).resume_rows == 2031u);
    REQUIRE(banz::core::serve_ladder(kDs, 2031u, 2u, 128u).resume_rows == 160u);
    REQUIRE(banz::core::serve_ladder(kSmall, 368u, 2u, 128u).resume_rows == 128u);  // a host page above the taps
    PromptLadder held = kDs;  // the stepper's own resume rows stay in every mode
    held.resume_rows  = 300u;
    REQUIRE(banz::core::serve_ladder(held, 2031u, 2u, 128u).resume_rows == 300u);
    REQUIRE(banz::core::serve_ladder(held, 200u, 1u, 128u).resume_rows == 300u);
}

// One chat's prompt rows on the reference stack, in launches of `align` rows (0: one row each) cut on the chat's own
// rows: a launch runs layers [0, k) for k = ladder_launch_layers of its rows plus `over` (capped at L; more layers
// than needed), minus `shave` when that leaves it above a and below L (the negative control); the last row reads the
// logits. Unrun state keeps `poison`.
template <class S>
S layers_run_on(S s, const std::vector<uint32_t>& t, uint32_t P, uint32_t from, uint32_t align, uint32_t over = 0u,
                uint32_t shave = 0u) {
    const PromptLadder& l    = s.l;
    const uint32_t      step = align > 0u ? align : 1u;
    for (uint32_t s0 = 0u; s0 < P; s0 += step) {
        const uint32_t                     s1 = std::min(P, s0 + step);
        std::vector<banz::core::LadderRow> rows;
        for (uint32_t p = s0; p < s1; ++p) rows.push_back({from, p, p + 1u == P});
        uint32_t k = std::min(l.layers, banz::core::ladder_launch_layers(l, rows) + over);
        if (shave > 0u && k > l.first_upper + shave && k < l.layers) k -= shave;
        for (uint32_t p = s0; p < s1; ++p) {
            auto x = seed(s, t[p]);
            for (uint32_t j = 0u; j < k; ++j) {
                run_layer(s, j, p, x);
                x = s.outs[j][p];
            }
        }
    }
    return s;
}

Stack layers_run(const std::vector<uint32_t>& t, const PromptLadder& l, uint32_t P, uint32_t from, uint32_t align,
                 Vec poison, uint32_t over = 0u, uint32_t shave = 0u) {
    return layers_run_on(make_stack(l, kTurn, poison), t, P, from, align, over, shave);
}

// After a prompt a chat writes rows [P, cut), is cancelled and runs again from `q` (rows [q, kTurn) every layer; a
// next turn is q = P, cut = P): every new row's logits, the last logits and every upper window equal the full run's.
template <class S>
bool rerun_equal(const S& full0, const S& lad0, const std::vector<uint32_t>& t, uint32_t P, uint32_t cut, uint32_t q) {
    S full = full0, lad = lad0;
    run_rows(full, t, P, cut, 0u);
    run_rows(lad, t, P, cut, 0u);
    run_rows(full, t, q, kTurn, 0u);
    run_rows(lad, t, q, kTurn, 0u);
    return first_token_equal(full, lad, kTurn) && same_rows(full.outs.back(), lad.outs.back(), q, kTurn);
}

// The host proof: per launch layers equal the full read on everything any later read takes, for any poison in the
// state left out, for pieces of 1, 16 and 64 rows, with and without resume rows, at every start point from the floor
// to the end of the next turn, after a cancel and rerun, and with more layers than needed in any launch (a launch
// shared with another chat's rows); one layer short or one row below the floor differ.
void test_layers_equal_full() {
    const std::vector<uint32_t> t = tokens_of(kTurn, 71u);
    Stack                       full = make_stack(kSmall, kTurn);
    run_rows(full, t, 0u, kPrompt, 0u);
    for (const uint32_t room : {0u, 24u}) {
        PromptLadder l = kSmall;
        l.resume_rows  = room;
        for (const uint32_t align : {0u, 16u, 64u}) {
            const uint32_t end   = banz::core::ladder_end(l, kPrompt, align);
            const uint32_t from  = banz::core::ladder_from_keeping(l, kPrompt, end, {});
            const uint32_t floor = banz::core::resume_floor(l, from);
            REQUIRE(from > 0u && floor <= kPrompt - std::max(l.tap_rows, room));
            const Stack a = layers_run(t, l, kPrompt, from, align, kStale);
            const Stack b = layers_run(t, l, kPrompt, from, align, ~kStale);
            REQUIRE(first_token_equal(full, a, kPrompt) && first_token_equal(full, b, kPrompt));
            REQUIRE(a.keys.back()[from] == kStale && b.keys.back()[from] == ~kStale);  // left out, and never read
            REQUIRE(first_token_equal(full, layers_run(t, l, kPrompt, from, align, kStale, 3u), kPrompt));
            for (uint32_t q = floor; q <= kPrompt; ++q) REQUIRE(rerun_equal(full, a, t, kPrompt, kPrompt, q));
            for (const uint32_t q : {kPrompt + 1u, kPrompt + 7u, kPrompt + 19u}) {
                REQUIRE(rerun_equal(full, b, t, kPrompt, kPrompt + 20u, q));
            }
        }
        const uint32_t from = banz::core::ladder_from_keeping(l, kPrompt, banz::core::ladder_end(l, kPrompt, 0u), {});
        const uint32_t floor = banz::core::resume_floor(l, from);
        const Stack    a     = layers_run(t, l, kPrompt, from, 0u, kStale);
        const Stack    short1 = layers_run(t, l, kPrompt, from, 0u, kStale, 0u, 1u);  // every launch one layer short
        REQUIRE(!rerun_equal(full, short1, t, kPrompt, kPrompt, floor));
        REQUIRE(room > 0u || !first_token_equal(full, short1, kPrompt));  // with room the first token reads less
        REQUIRE(!rerun_equal(full, a, t, kPrompt, kPrompt, floor - 1u));
    }
}

// NaN and infinity in the state left out (the float stack): with the window read masked by a select every read a
// later row takes equals the full read, at the floor too. Masked by a multiply, a block that reaches below a layer's
// first run row takes 0 x NaN into rows later reads use, and the arm sees it, while a finite poison cannot (0 x a
// finite word is 0): the negative control. With from a multiple of the block no block reaches below it.
void test_layers_nonfinite_poison() {
    const std::vector<uint32_t> t   = tokens_of(kTurn, 83u);
    const float                 nan = std::numeric_limits<float>::quiet_NaN();
    const float                 inf = std::numeric_limits<float>::infinity();
    for (const uint32_t room : {0u, 24u}) {
        PromptLadder l = kSmall;
        l.resume_rows  = room;
        const uint32_t from  = banz::core::ladder_from_keeping(l, kPrompt, banz::core::ladder_end(l, kPrompt, 0u), {});
        const uint32_t floor = banz::core::resume_floor(l, from);
        REQUIRE(from > 0u && (room > 0u || from % 4u != 0u));  // room 0: blocks straddle each layer's first row
        for (const Mask m : {Mask::kSelect, Mask::kMultiply}) {
            FStack full = make_fstack(l, kTurn, 0.0f, m);
            run_rows(full, t, 0u, kPrompt, 0u);
            for (const float poison : {nan, inf, -inf, 1.0e30f}) {
                const FStack lad   = layers_run_on(make_fstack(l, kTurn, poison, m), t, kPrompt, from, 0u);
                const bool   equal = first_token_equal(full, lad, kPrompt) &&
                                   rerun_equal(full, lad, t, kPrompt, kPrompt, floor);
                REQUIRE(equal == (m == Mask::kSelect || std::isfinite(poison) || from % 4u == 0u));
            }
        }
    }
}

// A planned stop keeps its drafter rows: the ladder start for a stop k leaves k - D - W x (L - a) rows below it, so
// a chat stopped at k reads the drafter seed (the top layers' last D rows) and every upper window as the full read.
// DeepSeek: the rows from k - D - W run every layer. Every stop a 16 row piece read may keep, on the small stack.
void test_layers_keep_taps() {
    PromptLadder room = kDs;
    room.resume_rows  = 2031u;
    const uint32_t              P    = 40000u;
    const uint32_t              stop = banz::core::resume_floor(room, banz::core::ladder_end(room, P, 2048u)) + 64u;
    const std::vector<uint32_t> keeps{stop};
    const uint32_t              end  = banz::core::ladder_end_keeping(room, P, 2048u, keeps);
    const uint32_t              from = banz::core::ladder_from_keeping(room, P, end, keeps);
    REQUIRE(stop < P - 2031u && from == stop - 160u - 128u * 19u && end <= from);
    REQUIRE(banz::core::ladder_layers_at(room, from, stop - 160u - 128u) == 40u);
    PromptLadder l = kSmall;
    l.resume_rows  = 24u;
    const std::vector<uint32_t> t    = tokens_of(kTurn, 89u);
    Stack                       full = make_stack(l, kTurn);
    run_rows(full, t, 0u, kPrompt, 0u);
    const uint32_t first = banz::core::resume_floor(l, banz::core::ladder_end(l, kPrompt, 16u));
    REQUIRE(first + 4u < kPrompt - 24u);
    for (uint32_t k = first; k < kPrompt - 24u; ++k) {
        const std::vector<uint32_t> ks{k};
        const uint32_t              e = banz::core::ladder_end_keeping(l, kPrompt, 16u, ks);
        const uint32_t              f = banz::core::ladder_from_keeping(l, kPrompt, e, ks);
        REQUIRE(f >= e && banz::core::resume_floor(l, f) + l.tap_rows <= k);
        REQUIRE(first_token_equal(full, layers_run(t, l, kPrompt, f, 16u, kStale), k));
    }
}

// 24 chats of different lengths read in shared launches of 64 rows (a launch holds the end of one chat and the start
// of the next): each launch runs the most any of its rows needs, and every chat's first token reads equal its own
// full read (a chat's rows that run more layers than they need change nothing a later read takes).
void test_layers_shared_launches() {
    struct Chat {
        std::vector<uint32_t> t;
        uint32_t              P, from;
        Stack                 lad, full;
    };
    std::vector<Chat> chats;
    for (uint32_t c = 0u; c < 24u; ++c) {
        const uint32_t P    = 150u + 7u * c;  // 150 to 311 rows: some within the tail (no ladder), most with one
        const uint32_t end  = banz::core::ladder_end(kSmall, P, 0u);
        Chat           chat{tokens_of(kTurn, 101u + c), P, banz::core::ladder_from_keeping(kSmall, P, end, {}),
                  make_stack(kSmall, kTurn, kStale ^ c), make_stack(kSmall, kTurn)};
        run_rows(chat.full, chat.t, 0u, P, 0u);
        chats.push_back(std::move(chat));
    }
    std::vector<std::pair<uint32_t, uint32_t>> stream;  // {chat, position} in read order
    for (uint32_t c = 0u; c < chats.size(); ++c) {
        for (uint32_t p = 0u; p < chats[c].P; ++p) stream.push_back({c, p});
    }
    for (size_t s0 = 0u; s0 < stream.size(); s0 += 64u) {
        const size_t                       s1 = std::min(stream.size(), s0 + 64u);
        std::vector<banz::core::LadderRow> rows;
        for (size_t i = s0; i < s1; ++i) {
            const Chat& ch = chats[stream[i].first];
            rows.push_back({ch.from, stream[i].second, stream[i].second + 1u == ch.P});
        }
        const uint32_t k = banz::core::ladder_launch_layers(kSmall, rows);
        for (size_t i = s0; i < s1; ++i) {
            Chat&          ch = chats[stream[i].first];
            const uint32_t p  = stream[i].second;
            Vec            x  = mix(ch.t[p] + 1u);
            for (uint32_t j = 0u; j < k; ++j) {
                run_layer(ch.lad, j, p, x);
                x = ch.lad.outs[j][p];
            }
        }
    }
    uint32_t laddered = 0u;
    for (const Chat& ch : chats) {
        REQUIRE(first_token_equal(ch.full, ch.lad, ch.P));
        laddered += ch.from > 0u ? 1u : 0u;
    }
    REQUIRE(laddered >= 16u);
}

// ---- BANZ_CORE_LADDER_LAYERS 3: value 2 plus the start of the prompt's last message kept (ladder_turn_point).

// Rows [from, to) of each segment run every layer on both stacks in turn (a second turn, a cancel, a third turn):
// every row of the last segment reads the same logits, and the last logits and every upper window are equal.
template <class S>
bool turns_equal(S full, S lad, const std::vector<uint32_t>& t, const std::vector<std::pair<uint32_t, uint32_t>>& segs) {
    for (const auto& [from, to] : segs) {
        run_rows(full, t, from, to, 0u);
        run_rows(lad, t, from, to, 0u);
    }
    const auto& [q, end] = segs.back();
    return first_token_equal(full, lad, end) && same_rows(full.outs.back(), lad.outs.back(), q, end);
}

// The kept point: the last message's start on a page edge (and even), kept when it lies more than value 2's rows
// below the end and within the truncate room (deeper the prompt's own tail overwrites it in the window rings). The
// ladder of value 3 keeps P - K rows, so its floor is K; without a turn start it is value 2's.
void test_turn_point_arithmetic() {
    constexpr uint32_t P = 13975u;
    REQUIRE(banz::core::ladder_turn_point(P, 12975u, 128u, 160u, 2031u) == 12928u);
    REQUIRE(banz::core::ladder_turn_point(P, 13900u, 128u, 160u, 2031u) == 0u);  // 151 rows: value 2 keeps it
    REQUIRE(banz::core::ladder_turn_point(P, 11900u, 128u, 160u, 2031u) == 0u);  // 2,199 rows: past the ring
    REQUIRE(banz::core::ladder_turn_point(P, 12100u, 128u, 160u, 2031u) == 12032u);    // 1,943 rows: kept
    REQUIRE(banz::core::ladder_turn_point(1000u, 800u, 0u, 16u, 200u) == 800u);        // the room's edge
    REQUIRE(banz::core::ladder_turn_point(1000u, 799u, 0u, 16u, 200u) == 0u);          // 202 rows (even 798)
    REQUIRE(banz::core::ladder_turn_point(P, 0u, 128u, 160u, 2031u) == 0u);
    REQUIRE(banz::core::ladder_turn_point(P, P, 128u, 160u, 2031u) == 0u);
    REQUIRE(banz::core::ladder_turn_point(P, P + 9u, 128u, 160u, 2031u) == 0u);
    REQUIRE(banz::core::ladder_turn_point(P, 12975u, 0u, 160u, 2031u) == 12974u);  // no page: even
    REQUIRE(banz::core::serve_ladder(kDs, 2031u, 3u, 128u, P, 12975u).resume_rows == P - 12928u);
    REQUIRE(banz::core::serve_ladder(kDs, 2031u, 3u, 128u, P, 0u).resume_rows == 160u);       // no turn: value 2
    REQUIRE(banz::core::serve_ladder(kDs, 2031u, 3u, 128u, P, 11900u).resume_rows == 160u);   // past the ring
    REQUIRE(banz::core::serve_ladder(kDs, 2031u, 2u, 128u, P, 12975u).resume_rows == 160u);   // value 2 ignores it
    REQUIRE(banz::core::serve_ladder(kDs, 2031u, 1u, 128u, P, 12975u).resume_rows == 2031u);
    const PromptLadder l3 = banz::core::serve_ladder(kDs, 2031u, 3u, 128u, P, 12975u);
    const uint32_t end = banz::core::ladder_end(l3, P, 2048u), from = banz::core::ladder_from_keeping(l3, P, end, {});
    REQUIRE(end == 10240u && from == 12928u - 128u * 19u && banz::core::resume_floor(l3, from) == 12928u);
    bool bad = true;
    REQUIRE(banz::core::ladder_layers_mode_of("3", &bad) == 3u && !bad);
    REQUIRE(banz::core::ladder_layers_mode_of("4", &bad) == 0u && bad);
}

// The small stack (L 40, a 21, W 8, D 5), a 300 row prompt whose last message starts at `turn`, value 2's rows 16 (a
// page of 16 above the taps), room 120: the chat reads equal to the full read for any poison; a second turn from the
// kept start, from every point up to the end and past it, a third turn, a cancel and a rerun from the kept start, all
// equal. One row below the kept start differs, and value 2's ladder differs at the kept start (the negative controls).
void test_turn_kept_equals_full() {
    const std::vector<uint32_t> t = tokens_of(kTurn, 97u);
    Stack                       full = make_stack(kSmall, kTurn);
    run_rows(full, t, 0u, kPrompt, 0u);
    const uint32_t     K  = banz::core::ladder_turn_point(kPrompt, 247u, 16u, 16u, 120u);
    const PromptLadder l3 = banz::core::serve_ladder(kSmall, 120u, 3u, 16u, kPrompt, 247u);
    const PromptLadder l2 = banz::core::serve_ladder(kSmall, 120u, 2u, 16u, kPrompt, 247u);
    REQUIRE(K == 240u && l3.resume_rows == 60u && l2.resume_rows == 16u);
    for (const uint32_t align : {0u, 16u, 64u}) {
        const uint32_t from = banz::core::ladder_from_keeping(l3, kPrompt, banz::core::ladder_end(l3, kPrompt, align), {});
        REQUIRE(from > 0u && banz::core::resume_floor(l3, from) == K);
        const Stack a = layers_run(t, l3, kPrompt, from, align, kStale);
        const Stack b = layers_run(t, l3, kPrompt, from, align, ~kStale);
        REQUIRE(first_token_equal(full, a, kPrompt) && first_token_equal(full, b, kPrompt));
        REQUIRE(a.keys.back()[from] == kStale && b.keys.back()[from] == ~kStale);
        for (uint32_t q = K; q <= kPrompt; q += 2u) REQUIRE(turns_equal(full, a, t, {{q, kTurn}}));
        REQUIRE(turns_equal(full, b, t, {{K, 320u}, {320u, kTurn}}));               // second turn from K, third
        REQUIRE(turns_equal(full, b, t, {{kPrompt, 320u}, {320u, kTurn}}));         // second from the end, third
        REQUIRE(turns_equal(full, a, t, {{kPrompt, kPrompt + 20u}, {K, kTurn}}));   // cancelled reply, rerun at K
        REQUIRE(turns_equal(full, a, t, {{K, 290u}, {288u, kTurn}}));                // an edit, then a retry in it
        REQUIRE(!turns_equal(full, a, t, {{K - 1u, kTurn}}));
    }
    const uint32_t from2 = banz::core::ladder_from_keeping(l2, kPrompt, banz::core::ladder_end(l2, kPrompt, 0u), {});
    REQUIRE(!turns_equal(full, layers_run(t, l2, kPrompt, from2, 0u, kStale), t, {{K, kTurn}}));
}

// NaN and infinity left out under value 3 (the float stack, a page of 2 so the window's first row is not on a 4 key
// block): the select mask reads equal to the full read at the kept start; the multiply mask takes 0 x NaN and fails
// (the negative control), a finite poison passes it.
void test_turn_nonfinite_poison() {
    const std::vector<uint32_t> t   = tokens_of(kTurn, 103u);
    const float                 nan = std::numeric_limits<float>::quiet_NaN();
    const float                 inf = std::numeric_limits<float>::infinity();
    const PromptLadder          l3  = banz::core::serve_ladder(kSmall, 120u, 3u, 2u, kPrompt, 243u);
    const uint32_t              K   = banz::core::ladder_turn_point(kPrompt, 243u, 2u, std::max(kSmall.tap_rows, 2u), 120u);
    const uint32_t from = banz::core::ladder_from_keeping(l3, kPrompt, banz::core::ladder_end(l3, kPrompt, 0u), {});
    REQUIRE(K == 242u && banz::core::resume_floor(l3, from) == K && from % 4u != 0u);
    for (const Mask m : {Mask::kSelect, Mask::kMultiply}) {
        FStack full = make_fstack(l3, kTurn, 0.0f, m);
        run_rows(full, t, 0u, kPrompt, 0u);
        for (const float poison : {nan, inf, -inf, 1.0e30f}) {
            const FStack lad   = layers_run_on(make_fstack(l3, kTurn, poison, m), t, kPrompt, from, 0u);
            const bool   equal = first_token_equal(full, lad, kPrompt) && turns_equal(full, lad, t, {{K, kTurn}});
            REQUIRE(equal == (m == Mask::kSelect || std::isfinite(poison)));
        }
    }
}

// 24 chats, each with its own last message start, read in shared launches of 64 rows: each chat's first token reads
// equal its own full read, and so does a second turn from its kept start.
void test_turn_shared_launches() {
    struct Chat {
        std::vector<uint32_t> t;
        uint32_t              P, K, from;
        Stack                 lad, full;
    };
    std::vector<Chat> chats;
    for (uint32_t c = 0u; c < 24u; ++c) {
        const uint32_t     P    = 200u + 6u * c, turn = P - 30u - c;
        const PromptLadder l3   = banz::core::serve_ladder(kSmall, 120u, 3u, 2u, P, turn);
        const uint32_t     from = banz::core::ladder_from_keeping(l3, P, banz::core::ladder_end(l3, P, 0u), {});
        Chat chat{tokens_of(kTurn + 160u, 131u + c), P, banz::core::ladder_turn_point(P, turn, 2u, 5u, 120u), from,
                  make_stack(kSmall, kTurn + 160u, kStale ^ c), make_stack(kSmall, kTurn + 160u)};
        REQUIRE(chat.K > 0u && (from == 0u || banz::core::resume_floor(l3, from) == chat.K));
        run_rows(chat.full, chat.t, 0u, P, 0u);
        chats.push_back(std::move(chat));
    }
    std::vector<std::pair<uint32_t, uint32_t>> stream;
    for (uint32_t c = 0u; c < chats.size(); ++c) {
        for (uint32_t p = 0u; p < chats[c].P; ++p) stream.push_back({c, p});
    }
    for (size_t s0 = 0u; s0 < stream.size(); s0 += 64u) {
        const size_t                       s1 = std::min(stream.size(), s0 + 64u);
        std::vector<banz::core::LadderRow> rows;
        for (size_t i = s0; i < s1; ++i) {
            const Chat& ch = chats[stream[i].first];
            rows.push_back({ch.from, stream[i].second, stream[i].second + 1u == ch.P});
        }
        const uint32_t k = banz::core::ladder_launch_layers(kSmall, rows);
        for (size_t i = s0; i < s1; ++i) {
            Chat& ch = chats[stream[i].first];
            Vec   x  = mix(ch.t[stream[i].second] + 1u);
            for (uint32_t j = 0u; j < k; ++j) {
                run_layer(ch.lad, j, stream[i].second, x);
                x = ch.lad.outs[j][stream[i].second];
            }
        }
    }
    uint32_t laddered = 0u;
    for (const Chat& ch : chats) {
        REQUIRE(first_token_equal(ch.full, ch.lad, ch.P) && turns_equal(ch.full, ch.lad, ch.t, {{ch.K, ch.P + 40u}}));
        laddered += ch.from > 0u ? 1u : 0u;
    }
    REQUIRE(laddered >= 20u);
}

// ---- BANZ_CORE_LADDER_ROWS: a launch goes on in a smaller row bucket once the rows still needed fit it.

using banz::core::LadderRowStep;

constexpr std::array<uint32_t, 4> kListLayers{24u, 28u, 32u, 36u};  // DeepSeek's upper layers with a list of their own

std::vector<banz::core::LadderRow> prompt_rows(uint32_t from, uint32_t first, uint32_t end, uint32_t P) {
    std::vector<banz::core::LadderRow> rows;
    for (uint32_t p = first; p < end; ++p) rows.push_back({from, p, p + 1u == P});
    return rows;
}

void test_row_steps_arithmetic() {
    using Steps = std::vector<LadderRowStep>;
    const std::array<uint32_t, 3>  buckets{512u, 1024u, 2048u};
    const banz::core::LadderPlaces at{buckets, kListLayers};
    const uint32_t P = 39723u, from = P - 2592u;  // 40K: the last piece holds 811 rows, the one before 2,048
    const auto     piece = prompt_rows(from, 36864u, 38912u, P), last = prompt_rows(from, 38912u, P, P);
    REQUIRE((banz::core::ladder_row_steps(kDs, piece, 2048u, at) ==
             Steps{{0u, 2048u, 0u}, {28u, 1024u, 1163u}, {32u, 512u, 1675u}}));
    REQUIRE((banz::core::ladder_row_steps(kDs, last, 1024u, at) == Steps{{0u, 1024u, 0u}}));  // 672 rows from 36 on
    const uint32_t Q = 13975u;  // 14K: a last piece of 1,687 rows
    REQUIRE((banz::core::ladder_row_steps(kDs, prompt_rows(Q - 2592u, 12288u, Q, Q), 2048u, at) ==
             Steps{{0u, 2048u, 0u}, {36u, 1024u, 1015u}}));
    REQUIRE((banz::core::ladder_row_steps(kDs, prompt_rows(Q - 2592u, 10240u, 12288u, Q), 2048u, at) ==
             Steps{{0u, 2048u, 0u}, {24u, 1024u, 1527u}, {28u, 512u, 2039u}}));
    // nothing to change: below the ladder, no ladder start, an empty ladder, no smaller bucket, no place, no rows
    REQUIRE((banz::core::ladder_row_steps(kDs, prompt_rows(from, 0u, 2048u, P), 2048u, at).size() == 1u));
    REQUIRE((banz::core::ladder_row_steps(kDs, prompt_rows(0u, 0u, 2048u, 2048u), 2048u, at).size() == 1u));
    REQUIRE((banz::core::ladder_row_steps(PromptLadder{}, piece, 2048u, at).size() == 1u));
    REQUIRE((banz::core::ladder_row_steps(kDs, piece, 2048u, {std::span(buckets).last(1u), kListLayers}).size() == 1u));
    REQUIRE((banz::core::ladder_row_steps(kDs, piece, 2048u, {buckets, {}}).size() == 1u));
    REQUIRE((banz::core::ladder_row_steps(kDs, {}, 2048u, at) == Steps{{0u, 2048u, 0u}}));
    // a shared launch: 100 rows of another chat that need every layer stay in every leg (1,236 rows, 536 at the top)
    std::vector<banz::core::LadderRow> shared = prompt_rows(from, 36864u, 38000u, P);
    for (uint32_t p = 0u; p < 100u; ++p) shared.insert(shared.begin() + 700, {0u, p, false});
    const Steps s = banz::core::ladder_row_steps(kDs, shared, 2048u, at);
    REQUIRE((s == Steps{{0u, 2048u, 0u}, {24u, 1024u, 651u}}));
}

// Off by default; both forms may take turns in one start (BANZ_CORE_AB), and the end of the turns is today's form again.
void test_row_steps_take_turns() {
    REQUIRE(!banz::core::ladder_rows_on());
    banz::core::ab::Entry* turns = banz::core::ab::find("BANZ_CORE_LADDER_ROWS");
    std::string            why;
    REQUIRE(turns != nullptr && !turns->open("0", "2", why) && turns->open("0", "1", why));
    for (const uint32_t side : {0u, 1u, 1u, 0u}) {
        turns->turn(side);
        REQUIRE(banz::core::ladder_rows_on() == (side == 1u));
    }
    turns->close();
    REQUIRE(!banz::core::ladder_rows_on());
}

struct RowRun {
    Stack    s;
    uint64_t row_layers = 0u;  // rows x layers run
    uint32_t legs       = 0u;
};

// layers_run_on in launches of `align` rows with each launch's legs: layer j runs the rows of its leg only. `late`
// rows more are left out at each later leg (the planted fault).
RowRun row_steps_run(const std::vector<uint32_t>& t, const PromptLadder& l, uint32_t from, uint32_t align, Vec poison,
                     uint32_t late = 0u) {
    const std::array<uint32_t, 3> buckets{align / 4u, align / 2u, align};
    RowRun                        r{make_stack(l, kTurn, poison)};
    for (uint32_t s0 = 0u; s0 < kPrompt; s0 += align) {
        const uint32_t s1    = std::min(kPrompt, s0 + align);
        const auto     rows  = prompt_rows(from, s0, s1, kPrompt);
        const uint32_t k     = banz::core::ladder_launch_layers(l, rows);
        const auto     steps = banz::core::ladder_row_steps(l, rows, align, {buckets, kListLayers});
        std::vector<decltype(seed(r.s, 0u))> x;
        for (const auto& row : rows) x.push_back(seed(r.s, t[row.pos]));
        for (size_t i = 0u; i < steps.size(); ++i) {
            const uint32_t end   = i + 1u < steps.size() ? steps[i + 1u].first_layer : k;
            const uint32_t first = steps[i].first_row + (i > 0u ? late : 0u);
            REQUIRE(s1 - s0 - steps[i].first_row <= steps[i].bucket && steps[i].first_layer < end);
            for (uint32_t j = steps[i].first_layer; j < end; ++j) {
                for (uint32_t q = first; q < rows.size(); ++q, ++r.row_layers) {
                    run_layer(r.s, j, s0 + q, x[q]);
                    x[q] = r.s.outs[j][s0 + q];
                }
            }
        }
        r.legs += uint32_t(steps.size()) - 1u;
    }
    return r;
}

// Row steps equal the full read on everything a later read takes (last logits, lower keys, upper windows, drafter
// rows, every start point from the floor on, the next turn), for any poison in what is left out; they run fewer rows;
// one needed row less at each step differs.
void test_row_steps_equal_full() {
    const std::vector<uint32_t> t = tokens_of(kTurn, 113u);
    Stack                       full = make_stack(kSmall, kTurn);
    run_rows(full, t, 0u, kPrompt, 0u);
    for (const uint32_t room : {0u, 24u}) {
        PromptLadder l = kSmall;
        l.resume_rows  = room;
        for (const uint32_t align : {64u, 128u}) {
            const uint32_t end   = banz::core::ladder_end(l, kPrompt, 16u);
            const uint32_t from  = banz::core::ladder_from_keeping(l, kPrompt, end, {});
            const uint32_t floor = banz::core::resume_floor(l, from);
            const RowRun   a = row_steps_run(t, l, from, align, kStale), b = row_steps_run(t, l, from, align, ~kStale);
            uint64_t       whole = 0u;
            for (uint32_t s0 = 0u; s0 < kPrompt; s0 += align) {
                const uint32_t s1 = std::min(kPrompt, s0 + align);
                whole += uint64_t(s1 - s0) * banz::core::ladder_launch_layers(l, prompt_rows(from, s0, s1, kPrompt));
            }
            REQUIRE(a.legs > 0u && a.row_layers < whole);
            REQUIRE(first_token_equal(full, a.s, kPrompt) && first_token_equal(full, b.s, kPrompt));
            for (uint32_t q = floor; q <= kPrompt; ++q) REQUIRE(rerun_equal(full, a.s, t, kPrompt, kPrompt, q));
            REQUIRE(rerun_equal(full, b.s, t, kPrompt, kPrompt + 20u, kPrompt + 7u));
            const RowRun late = row_steps_run(t, l, from, align, kStale, 1u);
            REQUIRE(!rerun_equal(full, late.s, t, kPrompt, kPrompt, floor));
        }
    }
}

}  // namespace

// ---- The last prompt row probe: best two tokens (first maximum wins a tie, as greedy does), their gap, a hash that
// moves with one bit of any score, and one line naming them.
void test_last_row_probe() {
    std::vector<float> row = {0.5f, 3.0f, -1.0f, 3.0f, 2.75f};
    const banz::core::LastRowScores s = banz::core::last_row_scores(row);
    REQUIRE(s.best == 1 && s.second == 3 && s.best_s == 3.0f && s.second_s == 3.0f);
    row[3] = 2.0f;
    const banz::core::LastRowScores t = banz::core::last_row_scores(row);
    REQUIRE(t.best == 1 && t.second == 4 && t.second_s == 2.75f);
    REQUIRE(t.row_hash != 0u && t.row_hash != s.row_hash);
    std::vector<float> nudged = row;
    uint32_t bits = 0u;
    std::memcpy(&bits, &nudged[0], sizeof(bits));
    bits ^= 1u;
    std::memcpy(&nudged[0], &bits, sizeof(bits));
    REQUIRE(banz::core::last_row_scores(nudged).row_hash != t.row_hash);
    REQUIRE(banz::core::last_row_scores(row).row_hash == t.row_hash);
    const banz::core::LastRowScores none = banz::core::last_row_scores({});
    REQUIRE(none.best == -1 && none.second == -1);
    const std::string line = banz::core::last_row_line(7u, 13925u, t);
    REQUIRE(line.rfind("[PROMPT_LAST] req=7 len=13925 best=1:3 second=4:2.75 gap=0.25 hash=", 0) == 0);
    REQUIRE(line.back() == '\n');
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_core_prompt_pass <repo root>\n");
        return 2;
    }
    test_arithmetic();
    test_rule_from_specs(argv[1]);
    test_rule_follows_spec(argv[1]);
    test_cut_of_real_step(argv[1]);
    test_ladder_equals_full();
    test_later_turns();
    test_keep_point();
    test_resume_room();
    test_keep_inside_uncut();
    test_rank_agreement();
    test_layers_arithmetic();
    test_layers_equal_full();
    test_layers_nonfinite_poison();
    test_layers_keep_taps();
    test_index_layers_keep_no_state(argv[1]);
    test_layers_shared_launches();
    test_turn_point_arithmetic();
    test_turn_kept_equals_full();
    test_turn_nonfinite_poison();
    test_turn_shared_launches();
    test_row_steps_arithmetic();
    test_row_steps_take_turns();
    test_row_steps_equal_full();
    test_last_row_probe();
    std::printf("PASS test_core_prompt_pass\n");
    return 0;
}
