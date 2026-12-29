// SPDX-License-Identifier: Apache-2.0
// Host check of core/decoder/spec_tree_oncard.hpp: switch-off identity, exact greedy parity
// against naive reference across random trees, seeded sampling distribution and rejection parity
// against banz::spec::verify_chain, adaptive width/depth clamping at chats=1,4,8,16, and
// NaN/Inf/all-reject fallback safety.
//
// Build (pure CPU, no devices):
//   g++ -O2 -std=c++20 -Wall -Wextra -Wpedantic -Werror -Iengine/include engine/tests/test_core_spec_tree_oncard.cpp engine/src/core/drafts/spec_verify.cpp -o test_spec_tree
#include "banz/core/decoder/spec_tree_oncard.hpp"
#include "banz/core/drafts/spec_verify.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace st = banz::core::decoder::spec_tree;

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& label) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", label.c_str());
    }
}

// Naive reference greedy argmax (finite entries only, lowest index on ties, -1 if none).
int32_t naive_greedy(const std::vector<float>& row) {
    int32_t best = -1;
    float   val  = 0.0f;
    for (size_t i = 0; i < row.size(); ++i) {
        if (!std::isfinite(row[i])) continue;
        if (best < 0 || row[i] > val) {
            best = static_cast<int32_t>(i);
            val  = row[i];
        }
    }
    return best;
}

// Naive reference tree greedy verifier walking parent->child edges directly.
void naive_tree_greedy(const std::vector<st::TreeSpecNode>& spec,
                       const std::vector<std::vector<float>>& logits,
                       std::vector<uint32_t>& out_path,
                       std::vector<int32_t>& out_accepted,
                       int32_t& out_bonus,
                       bool& out_fallback) {
    out_path.clear();
    out_accepted.clear();
    out_bonus    = -1;
    out_fallback = false;
    uint32_t cur = 0u;
    for (;;) {
        out_path.push_back(cur);
        const int32_t tok = naive_greedy(logits[cur]);
        if (tok < 0) {
            out_bonus    = 0;
            out_fallback = true;
            return;
        }
        int32_t matched = -1;
        for (size_t c = cur + 1u; c < spec.size(); ++c) {
            if (spec[c].parent == static_cast<int32_t>(cur) && spec[c].token == tok) {
                matched = static_cast<int32_t>(c);
                break;
            }
        }
        if (matched < 0) {
            out_bonus = tok;
            return;
        }
        out_accepted.push_back(spec[static_cast<size_t>(matched)].token);
        cur = static_cast<uint32_t>(matched);
    }
}

void set_tree_switch(const char* value) {
#ifdef _WIN32
    check(_putenv_s(st::kSpecTreeOncardEnv, value ? value : "") == 0, "set switch");
#else
    check((value ? setenv(st::kSpecTreeOncardEnv, value, 1) : unsetenv(st::kSpecTreeOncardEnv)) == 0, "set switch");
#endif
}

void test_switch_parsing_and_identity() {
    set_tree_switch(nullptr);
    check(!st::spec_tree_oncard_from_env(), "switch unset defaults off");
    for (const char* v : {"1", "on"}) {
        set_tree_switch(v);
        check(st::spec_tree_oncard_from_env(), std::string("switch on for ") + v);
    }
    for (const char* v : {"", "0", "off", "ON", "yes", "2", "1 "}) {
        set_tree_switch(v);
        check(!st::spec_tree_oncard_from_env(), std::string("switch off for '") + v + "'");
    }
    set_tree_switch(nullptr);

    const st::TreeBudget off_b = st::select_tree_budget(1u, 0.99f, false);
    check(!off_b.enabled && off_b.width == 1u && off_b.depth == 0u && off_b.nodes == 1u,
          "budget off-switch identity");

    const std::vector<st::TreeSpecNode> nodes = {{5, -1}, {1, 0}, {2, 1}};
    st::TreeLayout                      tree{};
    check(st::build_tree_layout(nodes, tree), "build small tree for off-switch test");

    // Root wants token 1 (which would accept child 1 if switch were on!).
    std::vector<float> r0 = {-1.0f, 9.0f, 0.0f, 0.0f};
    std::vector<float> r1 = {-1.0f, 0.0f, 9.0f, 0.0f};
    std::vector<float> r2 = {-1.0f, 0.0f, 0.0f, 9.0f};
    const std::array<st::CandidateRow, 3> rows = {
        st::CandidateRow{nullptr, r0.data(), static_cast<uint32_t>(r0.size())},
        st::CandidateRow{nullptr, r1.data(), static_cast<uint32_t>(r1.size())},
        st::CandidateRow{nullptr, r2.data(), static_cast<uint32_t>(r2.size())},
    };
    st::VerifyConfig cfg{};
    cfg.temperature = 0.0f;
    st::PathResult off_res{};
    check(st::verify_tree_or_fallback(false, tree, rows, {}, cfg, off_res), "off-switch verify ok");
    check(off_res.num_accepted == 0u && off_res.path_len == 1u && off_res.bonus_token == 1 &&
              off_res.rollback_nodes == 2u && !off_res.fallback,
          "off-switch ignores drafts and returns exact root pick");
}

void test_calibrated_shapes() {
    using P = st::TreeProfile;
    struct Point { P profile; uint32_t chats; float rate; uint32_t w, d, n; };
    constexpr Point grid[] = {
        {P::DenseTree, 1, 0.55f, 4, 5, 16},
        {P::DenseTree, 1, 0.65f, 4, 6, 16},
        {P::DenseTree, 1, 0.75f, 3, 6, 16},
        {P::DenseTree, 1, 0.85f, 3, 6, 16},
        {P::DenseTree, 2, 0.55f, 4, 5, 16},
        {P::DenseTree, 2, 0.65f, 4, 6, 16},
        {P::DenseTree, 2, 0.75f, 3, 6, 16},
        {P::DenseTree, 2, 0.85f, 2, 6, 8},
        {P::DenseTree, 4, 0.55f, 4, 5, 16},
        {P::DenseTree, 4, 0.65f, 4, 6, 16},
        {P::DenseTree, 4, 0.75f, 3, 6, 11},
        {P::DenseTree, 4, 0.85f, 1, 6, 7},
        {P::DenseTree, 8, 0.55f, 4, 4, 10},
        {P::DenseTree, 8, 0.65f, 3, 5, 10},
        {P::DenseTree, 8, 0.75f, 2, 6, 8},
        {P::DenseTree, 8, 0.85f, 1, 6, 7},
        {P::DenseTree, 16, 0.55f, 2, 3, 5},
        {P::DenseTree, 16, 0.65f, 1, 4, 5},
        {P::DenseTree, 16, 0.75f, 1, 4, 5},
        {P::DenseTree, 16, 0.85f, 1, 5, 6},
        {P::UnconstrainedSpine, 1, 0.55f, 1, 2, 3},
        {P::UnconstrainedSpine, 1, 0.65f, 1, 3, 4},
        {P::UnconstrainedSpine, 1, 0.75f, 1, 5, 6},
        {P::UnconstrainedSpine, 1, 0.85f, 1, 6, 7},
        {P::UnconstrainedSpine, 2, 0.55f, 1, 2, 3},
        {P::UnconstrainedSpine, 2, 0.65f, 1, 3, 4},
        {P::UnconstrainedSpine, 2, 0.75f, 1, 4, 5},
        {P::UnconstrainedSpine, 2, 0.85f, 1, 6, 7},
        {P::UnconstrainedSpine, 4, 0.55f, 1, 2, 3},
        {P::UnconstrainedSpine, 4, 0.65f, 1, 2, 3},
        {P::UnconstrainedSpine, 4, 0.75f, 1, 4, 5},
        {P::UnconstrainedSpine, 4, 0.85f, 1, 6, 7},
        {P::UnconstrainedSpine, 8, 0.55f, 1, 1, 2},
        {P::UnconstrainedSpine, 8, 0.65f, 1, 2, 3},
        {P::UnconstrainedSpine, 8, 0.75f, 1, 4, 5},
        {P::UnconstrainedSpine, 8, 0.85f, 1, 6, 7},
        {P::UnconstrainedSpine, 16, 0.55f, 1, 2, 3},
        {P::UnconstrainedSpine, 16, 0.65f, 4, 6, 16},
        {P::UnconstrainedSpine, 16, 0.75f, 1, 6, 7},
        {P::UnconstrainedSpine, 16, 0.85f, 1, 6, 7},
    };
    static_assert(std::size(grid) == 40);
    for (const auto& x : grid) {
        st::TreeBudgetConfig cfg{};
        cfg.profile = x.profile;
        if (x.profile == P::UnconstrainedSpine) cfg.max_batch_rows = 0;
        auto b = st::select_tree_budget(x.chats, x.rate, true, cfg);
        check(b.enabled && b.width == x.w && b.depth == x.d && b.nodes == x.n,
              "blueprint grid " + std::to_string(x.chats) + "/" + std::to_string(x.rate));
        if (x.profile == P::UnconstrainedSpine) {
            cfg.profile = P::LinearSpine;
            b = st::select_tree_budget(x.chats, x.rate, true, cfg);
            check(b.width == 1 && b.nodes == b.depth + 1 && b.nodes == (x.w == 1 ? x.n : 4u),
                  "linear spine policy");
        }
    }
    st::TreeBudgetConfig cfg{};
    cfg.max_batch_rows = 64;
    check(st::select_tree_budget(16, .85f, true, cfg).nodes == 4, "explicit 64-row cap");
    cfg.max_depth = 1;
    cfg.max_width = 2;
    check(st::select_tree_budget(1, .75f, true, cfg).nodes == 3, "bounded tree capacity");
    cfg.max_nodes = 1;
    check(st::select_tree_budget(1, .75f, true, cfg).depth == 0, "anchor only");
    const auto mid = st::select_tree_budget(3, .80f, true);
    check(mid.width == 1 && mid.nodes == 7, "round concurrency and break alpha ties up");
    for (unsigned c = 1; c <= 96; ++c) {
        for (unsigned i = 0; i <= 100; ++i) {
            const auto b = st::select_tree_budget(c, i * .01f, true);
            check(b.nodes * c <= 96 && b.nodes <= b.per_chat_cap && b.depth < b.nodes &&
                  b.width <= b.nodes - b.depth && b.depth <= 6, "off-grid constraints");
        }
    }
}

void test_adaptive_budget_clamping() {
    const st::TreeBudgetConfig cfg{};

    for (float acc : {0.10f, 0.30f, 0.55f, 0.80f, 0.95f}) {
        const st::TreeBudget b1  = st::select_tree_budget(1u, acc, true, cfg);
        const st::TreeBudget b4  = st::select_tree_budget(4u, acc, true, cfg);
        const st::TreeBudget b8  = st::select_tree_budget(8u, acc, true, cfg);
        const st::TreeBudget b16 = st::select_tree_budget(16u, acc, true, cfg);

        check(b1.enabled && b4.enabled && b8.enabled && b16.enabled,
              "budgets enabled when switch on");
        check(b1.nodes <= banz::core::kTreeNodes && b1.depth + 1u <= b1.nodes,
              "chats=1 budget internally consistent");
        check(b4.nodes * 4u <= cfg.max_batch_rows && b8.nodes * 8u <= cfg.max_batch_rows &&
                  b16.nodes * 16u <= cfg.max_batch_rows,
              "total batch rows bounded by max_batch_rows");
    }

    // Low acceptance collapses chats=8 and chats=16 to plain decode (no speculation waste).
    const st::TreeBudget low8  = st::select_tree_budget(8u, 0.15f, true, cfg);
    const st::TreeBudget low16 = st::select_tree_budget(16u, 0.15f, true, cfg);
    check(low8.depth == 0u && low8.nodes == 1u && low16.depth == 0u && low16.nodes == 1u,
          "low acceptance disables speculation at chats=8 and 16");

    // Zero or NaN acceptance fails closed to plain decode.
    const st::TreeBudget nan_b = st::select_tree_budget(1u, kNan, true, cfg);
    const st::TreeBudget zero_c = st::select_tree_budget(0u, 0.9f, true, cfg);
    check(nan_b.depth == 0u && nan_b.nodes == 1u && !zero_c.enabled,
          "NaN accept rate and zero chats fail closed");

    // Acceptance tracker smoothing and NaN immunity.
    st::AcceptTracker tr{};
    tr.reset(0.5f);
    tr.update(4u, 4u, 0.5f);
    check(std::fabs(tr.rate - 1.0f) < 1e-6f, "tracker first sample initializes rate");
    tr.update(0u, 4u, 0.5f);
    check(std::fabs(tr.rate - 0.5f) < 1e-6f, "tracker EMA moves smoothly");
    tr.update_rate(kNan, 0.5f);
    check(std::fabs(tr.rate - 0.5f) < 1e-6f, "tracker ignores NaN update");
    tr.update(1u, 0u, 0.5f);
    check(std::fabs(tr.rate - 0.5f) < 1e-6f, "tracker ignores zero proposed depth");

    // Monotonicity in acceptance rate for fixed chat count.
    for (uint32_t c : {1u, 4u, 8u, 16u}) {
        const st::TreeBudget lo = st::select_tree_budget(c, 0.10f, true, cfg);
        const st::TreeBudget hi = st::select_tree_budget(c, 0.80f, true, cfg);
        check(lo.nodes <= hi.nodes && lo.depth <= hi.depth,
              "budget non-decreasing with acceptance rate");
    }
}

void test_tree_masks_and_validation() {
    // Reject malformed trees.
    st::TreeLayout out{};
    const char*    err = nullptr;
    check(!st::build_tree_layout({}, out, &err), "empty tree rejected");
    const std::vector<st::TreeSpecNode> bad_root = {{1, 0}};
    check(!st::build_tree_layout(bad_root, out, &err), "non-root parent at 0 rejected");
    const std::vector<st::TreeSpecNode> bad_parent = {{1, -1}, {2, 1}};
    check(!st::build_tree_layout(bad_parent, out, &err), "forward parent rejected");
    const std::vector<st::TreeSpecNode> dup_sib = {{1, -1}, {7, 0}, {7, 0}};
    check(!st::build_tree_layout(dup_sib, out, &err), "duplicate sibling rejected");
    std::vector<st::TreeSpecNode> too_big(banz::core::kTreeNodes + 1u);
    too_big[0] = {1, -1};
    for (size_t i = 1; i < too_big.size(); ++i) too_big[i] = {static_cast<int32_t>(i + 1), 0};
    check(!st::build_tree_layout(too_big, out, &err), "17-node tree rejected");

    // Valid branching tree: 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5}, 4 -> {6}.
    const std::vector<st::TreeSpecNode> nodes = {
        {10, -1}, {11, 0}, {12, 0}, {13, 1}, {14, 1}, {15, 2}, {16, 4},
    };
    check(st::build_tree_layout(nodes, out, &err), "valid 7-node tree built");
    check(st::tree_masks_match_row_meta(out, 128), "row_meta word2 matches ancestor masks");

    std::vector<uint8_t> dense(7u * 7u, 0u);
    st::write_tree_attn_mask(out, dense.data(), 7u);
    // Node 6 has ancestors {0, 1, 4, 6}.
    for (uint32_t c = 0u; c < 7u; ++c) {
        const bool want = (c == 0u || c == 1u || c == 4u || c == 6u);
        check((dense[6u * 7u + c] != 0u) == want, "dense ancestor mask exact for node 6");
    }

    st::PathResult path{};
    check(st::extract_accepted_path(out, 6u, 99, path), "extract accepted path to node 6");
    check(path.num_accepted == 3u && path.path_len == 4u && path.rollback_nodes == 3u &&
              path.bonus_token == 99 && path.node_path[0] == 0u && path.node_path[1] == 1u &&
              path.node_path[2] == 4u && path.node_path[3] == 6u && path.accepted_tokens[0] == 11 &&
              path.accepted_tokens[1] == 14 && path.accepted_tokens[2] == 16 &&
              path.kv_copy_src[3] == 6u && path.kv_copy_dst[3] == 3u,
          "accepted-prefix path and KV copy map exact");
}

void test_random_tree_greedy_parity() {
    std::mt19937 rng(0xC0DEC0DEu);
    for (int trial = 0; trial < 200; ++trial) {
        std::uniform_int_distribution<uint32_t> n_dist(1u, banz::core::kTreeNodes);
        std::uniform_int_distribution<int32_t>  v_dist(0, 7);
        const uint32_t                          n = n_dist(rng);

        std::vector<st::TreeSpecNode> spec(n);
        spec[0] = {v_dist(rng), -1};
        for (uint32_t i = 1u; i < n; ++i) {
            std::uniform_int_distribution<uint32_t> p_dist(0u, i - 1u);
            uint32_t                                p   = 0u;
            int32_t                                 tok = 0;
            bool                                    ok  = false;
            for (int tries = 0; tries < 64 && !ok; ++tries) {
                p   = p_dist(rng);
                tok = v_dist(rng);
                ok  = true;
                for (uint32_t prev = 1u; prev < i; ++prev) {
                    if (spec[prev].parent == static_cast<int32_t>(p) && spec[prev].token == tok) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                p   = i - 1u;
                tok = static_cast<int32_t>(i);
            }
            spec[i] = {tok, static_cast<int32_t>(p)};
        }

        st::TreeLayout tree{};
        check(st::build_tree_layout(spec, tree), "random tree build");
        check(st::tree_masks_match_row_meta(tree, trial * 3), "random tree row_meta match");

        // Build target logits with deliberate ties, negative values, and occasional NaN/-inf.
        std::uniform_int_distribution<int> l_dist(-2, 2);
        std::vector<std::vector<float>>    logits(n, std::vector<float>(8u, 0.0f));
        std::vector<st::CandidateRow>      rows(n);
        for (uint32_t i = 0u; i < n; ++i) {
            for (size_t k = 0; k < 8u; ++k) {
                const int rv = l_dist(rng);
                logits[i][k] = (rv == -2 && (trial % 7 == 0)) ? kNan : static_cast<float>(rv);
            }
            rows[i] = {nullptr, logits[i].data(), 8u};
        }

        std::vector<uint32_t> ref_path;
        std::vector<int32_t>  ref_acc;
        int32_t               ref_bonus    = -1;
        bool                  ref_fallback = false;
        naive_tree_greedy(spec, logits, ref_path, ref_acc, ref_bonus, ref_fallback);

        st::VerifyConfig cfg{};
        cfg.temperature = (trial % 3 == 0) ? 0.0f : (trial % 3 == 1 ? 1e-7f : kNan);
        st::PathResult got{};
        check(st::verify_tree_oncard(tree, rows, {}, cfg, got), "random tree greedy verify ok");

        bool match = (got.path_len == ref_path.size()) && (got.num_accepted == ref_acc.size()) &&
                     (got.bonus_token == ref_bonus) && (got.fallback == ref_fallback) &&
                     (got.rollback_nodes == n - got.path_len);
        for (size_t i = 0; match && i < ref_path.size(); ++i) {
            if (got.node_path[i] != ref_path[i]) match = false;
        }
        for (size_t i = 0; match && i < ref_acc.size(); ++i) {
            if (got.accepted_tokens[i] != ref_acc[i]) match = false;
        }
        check(match, "random tree greedy matches naive reference");
    }
}

void test_tie_break_and_nan_fallbacks() {
    // Explicit tie-break: unsorted candidate IDs where lower ID must win.
    const std::array<int32_t, 5> ids  = {42, 7, 19, 3, 12};
    const std::array<float, 5>   vals = {5.0f, 5.0f, kNan, 5.0f, kInf};
    const st::CandidateRow       row{ids.data(), vals.data(), 5u};
    const std::vector<st::TreeSpecNode> spec = {{1, -1}};
    st::TreeLayout                      tree{};
    st::build_tree_layout(spec, tree);
    st::VerifyConfig cfg{};
    cfg.temperature = 0.0f;
    st::PathResult res{};
    check(st::verify_tree_oncard(tree, std::span<const st::CandidateRow>(&row, 1u), {}, cfg, res),
          "tie-break verify ok");
    check(res.bonus_token == 3 && !res.fallback, "lowest id wins tie and skips NaN/Inf");

    // All-NaN root row fallback (greedy and sampled).
    const std::array<float, 4> all_nan = {kNan, kNan, kNan, kNan};
    const st::CandidateRow     nan_row{nullptr, all_nan.data(), 4u};
    cfg.temperature    = 0.0f;
    cfg.fallback_token = 0;
    check(st::verify_tree_oncard(tree, std::span<const st::CandidateRow>(&nan_row, 1u), {}, cfg, res),
          "all-NaN greedy fallback returns true");
    check(res.fallback && res.bonus_token == 0 && res.num_accepted == 0u,
          "all-NaN greedy emits fallback token 0");

    cfg.temperature = 0.8f;
    check(st::verify_tree_oncard(tree, std::span<const st::CandidateRow>(&nan_row, 1u), {}, cfg, res),
          "all-NaN sampled fallback returns true");
    check(res.fallback && res.bonus_token == 0, "all-NaN sampled emits fallback token 0");

    // All-NaN at depth 1 preserves accepted draft at depth 0 and flags fallback cleanly.
    const std::vector<st::TreeSpecNode> chain = {{10, -1}, {2, 0}, {3, 1}};
    st::TreeLayout                      ctree{};
    st::build_tree_layout(chain, ctree);
    const std::array<float, 4>             pick2 = {0.0f, 0.0f, 9.0f, 0.0f};
    const std::array<st::CandidateRow, 3>  crows = {
        st::CandidateRow{nullptr, pick2.data(), 4u},
        st::CandidateRow{nullptr, all_nan.data(), 4u},
        st::CandidateRow{nullptr, pick2.data(), 4u},
    };
    cfg.temperature = 0.0f;
    check(st::verify_tree_oncard(ctree, crows, {}, cfg, res), "mid-chain all-NaN verify ok");
    check(res.fallback && res.num_accepted == 1u && res.accepted_tokens[0] == 2 && res.bonus_token == 0 &&
              res.rollback_nodes == 1u,
          "mid-chain all-NaN keeps accepted prefix and flags fallback");

    // Scratch overflow fail-closed check (top_k > kMaxSampleScratch).
    cfg.temperature = 0.8f;
    cfg.top_k       = static_cast<int32_t>(st::kMaxSampleScratch + 1u);
    const char* err = nullptr;
    check(!st::verify_tree_oncard(tree, std::span<const st::CandidateRow>(&row, 1u), {}, cfg, res, &err),
          "top_k overflow fails closed");
    check(res.fallback && err != nullptr, "top_k overflow sets fallback and error");
}

void test_verify_chain_bit_exact_parity() {
    // Verify bit-for-bit Philox parity AND exact result parity with banz::spec::verify_chain
    // on both full-row (streaming) and top_k/top_p (fixed scratch) linear chains.
    const std::array<int32_t, 4> ids = {0, 1, 2, 3};
    const std::vector<std::array<float, 4>> target_logits = {
        {1.2f, 2.0f, 0.4f, -0.5f},
        {0.5f, 1.5f, 1.8f, 0.1f},
        {2.1f, -0.3f, 0.2f, 1.0f},
        {0.0f, 0.7f, 1.1f, 0.9f},
    };
    const std::vector<std::array<double, 4>> q_probs = {
        {0.10, 0.60, 0.20, 0.10},
        {0.25, 0.25, 0.40, 0.10},
        {0.50, 0.10, 0.10, 0.30},
    };

    const std::vector<st::TreeSpecNode> chain = {{9, -1}, {1, 0}, {2, 1}, {0, 2}};
    st::TreeLayout                      tree{};
    st::build_tree_layout(chain, tree);

    std::array<st::CandidateRow, 4> rows{};
    for (size_t i = 0; i < 4; ++i) rows[i] = {ids.data(), target_logits[i].data(), 4u};

    std::array<st::ProbRow, 4> qrows{};
    qrows[0] = {};
    for (size_t i = 0; i < 3; ++i) qrows[i + 1u] = {ids.data(), q_probs[i].data(), 4u};

    // Check both streaming (top_k=0, top_p=1) and fixed-scratch (top_k=4, top_p=0.9) modes.
    for (int mode = 0; mode < 2; ++mode) {
        banz::spec::SampleShape shape{};
        shape.temperature = 0.9f;
        shape.top_k = mode == 0 ? 0 : 4;
        shape.top_p = mode == 0 ? 1.0f : 0.9f;
        std::vector<banz::spec::SparseDist> p_ref(4);
        for (size_t i = 0; i < 4; ++i) banz::spec::shape_dist(ids, target_logits[i], shape, p_ref[i]);

        std::vector<banz::spec::SparseDist> q_ref(3);
        for (size_t i = 0; i < 3; ++i) {
            q_ref[i].ids.assign(ids.begin(), ids.end());
            q_ref[i].probs.assign(q_probs[i].begin(), q_probs[i].end());
        }
        const std::array<int32_t, 3> drafts = {1, 2, 0};

        bool all_match = true;
        for (uint64_t seed = 1u; seed <= 64u; ++seed) {
            const banz::spec::DrawKey key{seed * 0x9E3779B97F4A7C15ull, 3u};
            const uint64_t            base_pos = 100u + seed;

            // Philox uniform bit-exact check.
            const auto ru = banz::spec::lane_uniforms(key, base_pos, banz::spec::DrawStream::kVerify);
            const auto ou = st::sample_uniforms(key.seed, key.lane, base_pos);
            if (ru.a != ou.a || ru.b != ou.b) all_match = false;

            // Deterministic drafts (empty q).
            const auto rc_det = banz::spec::verify_chain(p_ref, {}, drafts, key, base_pos);
            st::VerifyConfig cfg{};
            cfg.temperature = shape.temperature;
            cfg.top_k       = shape.top_k;
            cfg.top_p       = shape.top_p;
            cfg.seed        = key.seed;
            cfg.lane        = key.lane;
            cfg.base_pos    = base_pos;
            st::PathResult got_det{};
            st::verify_tree_oncard(tree, rows, {}, cfg, got_det);
            if (got_det.num_accepted != rc_det.kept || got_det.bonus_token != rc_det.next || got_det.fallback) {
                all_match = false;
            }

            // Stochastic drafts (with q_rows).
            const auto     rc_q = banz::spec::verify_chain(p_ref, q_ref, drafts, key, base_pos);
            st::PathResult got_q{};
            st::verify_tree_oncard(tree, rows, qrows, cfg, got_q);
            if (got_q.num_accepted != rc_q.kept || got_q.bonus_token != rc_q.next || got_q.fallback) {
                all_match = false;
            }
        }
        check(all_match, mode == 0 ? "streaming verify_chain bit-exact parity (64 seeds)"
                                   : "fixed-scratch verify_chain bit-exact parity (64 seeds)");
    }

    // Full streaming path over a vocab larger than kMaxSampleScratch (1024 > 256).
    std::vector<float> big_row(1024u, -3.0f);
    big_row[777] = 5.0f;
    big_row[778] = 4.9f;
    const std::vector<st::TreeSpecNode> big_chain = {{1, -1}, {777, 0}};
    st::TreeLayout                      big_tree{};
    st::build_tree_layout(big_chain, big_tree);
    const std::array<st::CandidateRow, 2> big_rows = {
        st::CandidateRow{nullptr, big_row.data(), 1024u},
        st::CandidateRow{nullptr, big_row.data(), 1024u},
    };
    st::VerifyConfig big_cfg{};
    big_cfg.temperature = 0.7f;
    big_cfg.top_k       = 0;
    big_cfg.top_p       = 1.0f;
    big_cfg.seed        = 42u;
    st::PathResult big_res{};
    check(st::verify_tree_oncard(big_tree, big_rows, {}, big_cfg, big_res) && !big_res.fallback &&
              big_res.bonus_token >= 0,
          "streaming zero-alloc softmax handles vocab > kMaxSampleScratch");
}

void test_lossless_sampling_distribution() {
    // Verify empirical marginal distribution at root matches exact softmax target p
    // under BOTH multi-child deterministic tree branching AND stochastic rejection sampling.
    const std::array<int32_t, 4> ids    = {0, 1, 2, 3};
    const std::array<float, 4>   logits = {0.5f, 1.5f, 0.9f, -0.2f};
    banz::spec::SampleShape shape{};
    shape.temperature = 1.0f;
    banz::spec::SparseDist        p_exact{};
    banz::spec::shape_dist(ids, logits, shape, p_exact);
    std::array<double, 4> target_p{};
    for (size_t i = 0; i < 4; ++i) target_p[static_cast<size_t>(p_exact.ids[i])] = p_exact.probs[i];

    // Branching root with 2 distinct draft siblings {1, 2} (first emitted token is either
    // accepted_tokens[0] when accepted, or bonus_token when both rejected).
    const std::vector<st::TreeSpecNode> tree_spec = {{9, -1}, {1, 0}, {2, 0}};
    st::TreeLayout                      tree{};
    st::build_tree_layout(tree_spec, tree);
    const std::array<st::CandidateRow, 3> rows = {
        st::CandidateRow{ids.data(), logits.data(), 4u},
        st::CandidateRow{ids.data(), logits.data(), 4u},
        st::CandidateRow{ids.data(), logits.data(), 4u},
    };

    constexpr int kTrials = 40000;
    std::array<int, 4> counts{};
    for (int t = 0; t < kTrials; ++t) {
        st::VerifyConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.seed        = static_cast<uint64_t>(t + 1);
        cfg.lane        = 1u;
        cfg.base_pos    = 0u;
        st::PathResult res{};
        st::verify_tree_oncard(tree, rows, {}, cfg, res);
        const int32_t first_tok = (res.num_accepted > 0u) ? res.accepted_tokens[0] : res.bonus_token;
        if (first_tok >= 0 && first_tok < 4) ++counts[static_cast<size_t>(first_tok)];
    }

    double max_err = 0.0;
    for (size_t i = 0; i < 4; ++i) {
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(kTrials);
        max_err          = std::max(max_err, std::fabs(emp - target_p[i]));
    }
    check(max_err < 0.012, "multi-child tree rejection sampling matches exact target distribution");

    // Stochastic single-child all-reject / mixed-accept with mismatched q.
    const std::array<double, 4> q_vals = {0.70, 0.10, 0.10, 0.10};
    const std::array<int32_t, 4> q_ids = {0, 1, 2, 3};
    std::mt19937 rng(12345u);
    std::discrete_distribution<int32_t> q_dist(q_vals.begin(), q_vals.end());
    std::array<int, 4>                  scounts{};
    for (int t = 0; t < kTrials; ++t) {
        const int32_t d = q_dist(rng);
        const std::vector<st::TreeSpecNode> cspec = {{9, -1}, {d, 0}};
        st::TreeLayout                      ctree{};
        st::build_tree_layout(cspec, ctree);
        const std::array<st::CandidateRow, 2> crows = {
            st::CandidateRow{ids.data(), logits.data(), 4u},
            st::CandidateRow{ids.data(), logits.data(), 4u},
        };
        const std::array<st::ProbRow, 2> qrows = {
            st::ProbRow{},
            st::ProbRow{q_ids.data(), q_vals.data(), 4u},
        };
        st::VerifyConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.seed        = static_cast<uint64_t>(t + 100000);
        cfg.lane        = 7u;
        cfg.base_pos    = 12u;
        st::PathResult res{};
        st::verify_tree_oncard(ctree, crows, qrows, cfg, res);
        const int32_t first_tok = (res.num_accepted > 0u) ? res.accepted_tokens[0] : res.bonus_token;
        if (first_tok >= 0 && first_tok < 4) ++scounts[static_cast<size_t>(first_tok)];
    }

    double smax_err = 0.0;
    for (size_t i = 0; i < 4; ++i) {
        const double emp = static_cast<double>(scounts[i]) / static_cast<double>(kTrials);
        smax_err         = std::max(smax_err, std::fabs(emp - target_p[i]));
    }
    check(smax_err < 0.012, "stochastic rejection sampling matches exact target distribution");
}

}  // namespace

int main() {
    test_switch_parsing_and_identity();
    test_calibrated_shapes();
    test_adaptive_budget_clamping();
    test_tree_masks_and_validation();
    test_random_tree_greedy_parity();
    test_tie_break_and_nan_fallbacks();
    test_verify_chain_bit_exact_parity();
    test_lossless_sampling_distribution();
    std::printf("test_core_spec_tree_oncard: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
