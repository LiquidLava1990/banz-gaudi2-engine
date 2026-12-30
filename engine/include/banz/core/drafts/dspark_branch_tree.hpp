// SPDX-License-Identifier: Apache-2.0
// Branched verify trees out of the candidate rows a block drafter (DSpark) already makes: no new weight, no new launch.
// Each draft step's candidates give a best word and a runner up. The chain of best words is today's linear proposal; a
// tree gives some of that chain's last rows to the runner up of the first or the second step instead. Which is worth
// more is known before the verify: the sum over the nodes of the chance that the whole path to a node is right.
//
//   linear        anchor, up to 7 drafts
//   shared_1_2_2  one shared draft, then two arms of 2   (6 rows)
//   split_3_2     two arms from the anchor, 3 and 2      (6 rows)
//   split_4_3     two arms from the anchor, 4 and 3      (8 rows)
//
// The rows a chat may have come from select_tree_budget (spec_tree_oncard.hpp) and from what a step of that many rows
// costs: a batch takes more rows only where the tokens they add outrun the longer step.
//
// Greedy only: a kept node equals the target's argmax, so the text is the linear one's whatever the tree. Switch
// BANZ_CORE_DIRECT_CHAIN_TREE (direct_chain_tree.hpp), off by default; off, plan_batch plans nothing. Host logic only.
//
// No serve loop asks for a plan yet, and none may put a branched one to use as things are: a live slot of a model that
// compresses keys takes no branch (fits_live_slot), and the one port of direct_chain::run takes the rows of a chain only
// (dspine2_verify_adapter.hpp row_in_chain), a whole target step each.
#pragma once

#include "banz/core/attention/row_meta.hpp"
#include "banz/core/decoder/spec_tree_oncard.hpp"
#include "banz/core/drafts/direct_chain_tree.hpp"
#include "banz/core/drafts/draft_tree.hpp"
#include "banz/core/drafts/pair_walk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace banz::core::drafts::dspark {

namespace dc = ::banz::core::drafts::direct_chain;
namespace st = ::banz::core::decoder::spec_tree;
using Token  = dc::Token;

inline constexpr unsigned kMaxRows  = 8u;  // the widest shape: the anchor and 7 drafts
inline constexpr unsigned kMaxSteps = kMaxRows - 1u;

static_assert(dc::capacity == kTreeNodes, "a chain node needs a bit of the row meta's ancestor mask");

// ---- What a step costs ----

struct StepCost {
    unsigned rows;  // the launch's row bucket
    float    ms;
};

// TP4 block-drafter model on 4 cards, the median step of each warm bucket over the shadow logs ([PROF_SL] tot, 308 to 20596
// steps a bucket). No entry past 64 rows: those buckets have no chains at hand and a step takes about 190 ms.
inline constexpr std::array<StepCost, 7> kDsparkStepCosts{
    {{6u, 16.8f}, {8u, 26.1f}, {16u, 26.3f}, {24u, 31.8f}, {32u, 37.2f}, {48u, 43.8f}, {64u, 50.3f}}};

// The step of the smallest bucket (ascending) that holds `rows`; infinity past the last one.
inline double step_ms(std::span<const StepCost> costs, unsigned rows) noexcept {
    for (const StepCost& c : costs) {
        if (rows <= c.rows) return static_cast<double>(c.ms);
    }
    return std::numeric_limits<double>::infinity();
}

// ---- What a batch may spend ----

inline constexpr st::TreeBudgetConfig dspark_budget() noexcept {
    st::TreeBudgetConfig cfg{};
    cfg.max_batch_rows = kDsparkStepCosts.back().rows;
    return cfg;
}

struct Load {
    unsigned                  active_chats = 1u;     // chats in the step, planned here or not
    unsigned                  other_rows   = 0u;     // the step's rows of chats not planned here
    float                     edge_accept  = 0.71f;  // chance a draft is kept once the one before it was (edge_accept_rate)
    std::span<const StepCost> costs        = kDsparkStepCosts;
    st::TreeBudgetConfig      budget       = dspark_budget();
};

// The budget's alpha is a chance per draft. The one that gives `mean_kept` drafts a verify on chains of `depth`.
inline float edge_accept_rate(double mean_kept, unsigned depth) noexcept {
    if (depth == 0u || !(mean_kept > 0.0)) return 0.0f;
    const auto kept_at = [depth](double a) {
        double sum = 0.0;
        for (unsigned d = 0u; d < depth; ++d) sum = a * (1.0 + sum);
        return sum;
    };
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 40; ++i) {
        const double mid = 0.5 * (lo + hi);
        (kept_at(mid) < mean_kept ? lo : hi) = mid;
    }
    return static_cast<float>(0.5 * (lo + hi));
}

struct Limits {
    unsigned rows  = 1u;  // most rows of one chat, the anchor among them
    unsigned width = 1u;  // 1: no branch
    unsigned depth = 0u;  // deepest branched shape; a chain may use all its rows
};

inline Limits limits_of(const Load& load) noexcept {
    const st::TreeBudget b = st::select_tree_budget(load.active_chats, load.edge_accept, true, load.budget);
    return {std::min(b.nodes, kMaxRows), b.width, b.depth};
}

// ---- The drafter's rows ----

// One chat's draft steps: `steps` rows of `k` candidates, best first or not. With `pairs` ready, a candidate's score is
// its logit plus the pair term of the word before it (the Markov head); else the logit alone, `pairs.vocab` the bound of
// the ids. A candidate that is not finite or outside the vocabulary is none.
struct ChatRows {
    Token                    anchor = -1;
    const int32_t*           ids    = nullptr;
    const float*             logits = nullptr;
    unsigned                 k      = 0u;
    unsigned                 steps  = 0u;
    ::banz::spec::PairTables pairs{};
    Token                    eos      = -1;         // nothing is drafted after it; -1: none
    unsigned                 max_rows = kMaxRows;   // rows the chat's slot has room for
    bool                     sampled  = false;      // temperature > 0: no plan, the greedy walk would change the chances
};

using Best = ::banz::core::drafts::detail::Top2Softmax;

// Step `step`'s best word and runner up after `prev`; the smaller id wins an exact tie.
inline Best best_after(const ChatRows& c, unsigned step, Token prev, std::vector<float>& score) {
    const size_t   at  = static_cast<size_t>(step) * c.k;
    const int32_t* ids = c.ids + at;
    if (!c.pairs.ready()) return ::banz::core::drafts::detail::compute_top2_softmax(ids, c.logits + at, c.k, c.pairs);
    score.resize(c.k);
    const auto dot = c.pairs.rank >= 16u ? ::banz::core::drafts::detail::select_dot_f32()
                                         : &::banz::core::drafts::detail::dot_f32_scalar;
    ::banz::core::drafts::detail::score_markov_row(c.pairs, ids, c.logits + at, c.k, prev, dot, score.data());
    return ::banz::core::drafts::detail::compute_top2_softmax(ids, score.data(), c.k, c.pairs);
}

// Drafts one after another with the chance of each once those before it are right.
struct Path {
    std::array<Token, kMaxSteps>  token{};
    std::array<double, kMaxSteps> chance{};
    unsigned                      size = 0u;

    void add(Token t, float p) noexcept {
        token[size]    = t;
        chance[size++] = std::clamp(static_cast<double>(p), 0.0, 1.0);
    }
    // Drafts kept of the first `n`, on average.
    double kept(unsigned n) const noexcept {
        double sum = 0.0;
        for (unsigned i = std::min(n, size); i-- > 0u;) sum = chance[i] * (1.0 + sum);
        return sum;
    }
};

struct Paths {
    Token    anchor   = -1;
    unsigned max_rows = kMaxRows;  // ChatRows::max_rows
    Path     main;                 // the best word of every step: the linear proposal
    Path     root_alt;             // step 0's runner up, then the best words after it
    Path     next_alt;             // step 1's runner up after main's first word, then the best words after it
};

// `path` from its last word on with the best word of each step, to `length` words or an end token.
inline void extend(const ChatRows& c, Path& path, unsigned next_step, unsigned length, std::vector<float>& score) {
    while (path.size < length && next_step < c.steps && path.token[path.size - 1u] != c.eos) {
        const Best b = best_after(c, next_step++, path.token[path.size - 1u], score);
        if (!b.valid) return;
        path.add(b.id1, b.p1);
    }
}

// A runner up's arm: empty where the step has no second word.
inline Path runner_up_arm(const ChatRows& c, const Best& split, unsigned step, unsigned length, std::vector<float>& score) {
    Path arm;
    if (split.id2 < 0) return arm;
    arm.add(split.id2, split.p2);
    extend(c, arm, step + 1u, length, score);
    return arm;
}

inline Paths walk_paths(const ChatRows& c, bool arms) {
    Paths out;
    out.anchor   = c.anchor;
    out.max_rows = std::max(1u, c.max_rows);
    if (c.steps == 0u || c.k == 0u || c.ids == nullptr || c.logits == nullptr || c.anchor < 0 || c.anchor == c.eos) return out;
    std::vector<float> score;
    const Best         first = best_after(c, 0u, c.anchor, score);
    if (!first.valid) return out;
    out.main.add(first.id1, first.p1);
    extend(c, out.main, 1u, kMaxSteps, score);
    if (!arms) return out;
    out.root_alt = runner_up_arm(c, first, 0u, 3u, score);
    if (out.main.size >= 2u) out.next_alt = runner_up_arm(c, best_after(c, 1u, first.id1, score), 1u, 2u, score);
    return out;
}

// ---- The shape ----

struct Arms {
    dc::Shape shape;
    unsigned  rows, main, alt;
    bool      at_root;  // the second arm leaves the anchor; else main's first word
};
inline constexpr std::array<Arms, 3> kBranched{{{dc::Shape::shared_1_2_2, 6u, 3u, 2u, false},
                                                {dc::Shape::split_3_2, 6u, 3u, 2u, true},
                                                {dc::Shape::split_4_3, 8u, 4u, 3u, true}}};

struct Choice {
    dc::Shape shape = dc::Shape::linear;
    unsigned  rows  = 1u;
    double    kept  = 0.0;  // drafts the verify keeps, on average
};

// The shape that keeps most within `lim`; the chain where a tree keeps no more.
inline Choice best_shape(const Paths& p, const Limits& lim) noexcept {
    const unsigned room  = std::max(1u, std::min(lim.rows, p.max_rows));
    const unsigned chain = std::min(p.main.size, room - 1u);
    Choice         best{dc::Shape::linear, chain + 1u, p.main.kept(chain)};
    if (lim.width < 2u) return best;
    for (const Arms& a : kBranched) {
        const Path& alt = a.at_root ? p.root_alt : p.next_alt;
        if (a.rows > room || a.main > lim.depth || p.main.size < a.main || alt.size < a.alt) continue;
        const double kept = p.main.kept(a.main) + (a.at_root ? 1.0 : p.main.chance[0]) * alt.kept(a.alt);
        if (kept > best.kept) best = {a.shape, a.rows, kept};
    }
    return best;
}

// ---- The plan of one chat ----

struct BranchPlan {
    dc::Tree  tree;
    dc::Shape shape = dc::Shape::linear;
    double    kept  = 0.0;
    // BatchRow::tree_meta of each row, word 2 of its seq_meta (row_meta.hpp). All 0 for a chain, which is how a linear
    // step's rows look today: a launch without a tree stays one.
    std::array<uint32_t, dc::capacity> tree_metas{};
};

inline std::optional<BranchPlan> make_plan(const Paths& p, const Choice& c) noexcept {
    std::array<Token, kMaxRows> tokens{};
    unsigned                    n   = 0u;
    const auto                  put = [&](const Path& path, unsigned count) {
        for (unsigned i = 0u; i < count && i < path.size && n < kMaxRows; ++i) tokens[n++] = path.token[i];
    };
    tokens[n++] = p.anchor;
    if (c.shape == dc::Shape::linear) put(p.main, c.rows - 1u);
    for (const Arms& a : kBranched) {
        if (a.shape != c.shape) continue;
        put(p.main, a.main);
        put(a.at_root ? p.root_alt : p.next_alt, a.alt);
    }
    if (n != c.rows) return {};
    auto tree = dc::Tree::make(c.shape, {tokens.data(), n});
    if (!tree) return {};
    BranchPlan out{*tree, c.shape, c.kept, {}};
    for (unsigned i = 0u; out.tree.branched() && i < n; ++i) out.tree_metas[i] = pack_tree_word(i, out.tree.mask(i));
    return out;
}

// ---- The plan of a batch ----

// The most rows a chat gets (the batch's rows end in one bucket, so one number for all): the tokens a step writes over
// what it costs, best of 1 .. lim.rows.
inline unsigned batch_row_cap(std::span<const Paths> chats, const Load& load, const Limits& lim) noexcept {
    unsigned best      = 1u;
    double   best_rate = 0.0;
    for (unsigned cap = 1u; cap <= lim.rows; ++cap) {
        double   tokens = std::max<double>(load.active_chats, static_cast<double>(chats.size()));
        unsigned rows   = load.other_rows;
        for (const Paths& p : chats) {
            const Choice c = best_shape(p, {cap, lim.width, lim.depth});
            tokens += c.kept;
            rows += c.rows;
        }
        const double rate = tokens / step_ms(load.costs, rows);
        if (rate > best_rate) best = cap, best_rate = rate;
    }
    return best;
}

// One plan a chat of `chats`, in order. Empty with the switch off: the caller keeps its linear proposals. A chat without a
// plan (sampled, no anchor) keeps its own.
inline std::vector<std::optional<BranchPlan>> plan_batch(std::span<const ChatRows> chats, const Load& load,
                                                         bool on = dc::enabled()) {
    if (!on || chats.empty()) return {};
    const Limits       lim = limits_of(load);
    std::vector<Paths> paths;
    paths.reserve(chats.size());
    for (const ChatRows& c : chats) {
        if (!c.sampled) paths.push_back(walk_paths(c, lim.width >= 2u));
    }
    const unsigned                         cap = batch_row_cap(paths, load, lim);
    std::vector<std::optional<BranchPlan>> out(chats.size());
    size_t                                 at = 0u;
    for (size_t i = 0u; i < chats.size(); ++i) {
        if (chats[i].sampled) continue;
        const Paths& p = paths[at++];
        out[i]         = make_plan(p, best_shape(p, {cap, lim.width, lim.depth}));
    }
    return out;
}

// ---- After the verify ----

// What a verify that put the tree's rows at start + node leaves to do: the kept rows moved down to start .. live_end - 1
// (in order: every source is past its target), the rows of `rejected` dropped. A verify in private views (direct_chain::
// run) has nothing to move, its winner is contiguous.
struct Rollback {
    std::array<KvCompactMove, dc::capacity> moves{};
    unsigned                                move_count = 0u;
    uint16_t                                rejected   = 0u;  // bit j: node j
    int32_t                                 live_end   = 0;   // position of the next row the chat feeds
};

// `kept` is the path of the accepted nodes, the anchor first; anything else gives nothing.
inline std::optional<Rollback> rollback_of(const dc::Tree& tree, std::span<const unsigned> kept, int32_t start) noexcept {
    if (kept.empty() || kept[0] != 0u || kept.size() > tree.size() || start < 0) return {};
    Rollback out;
    out.rejected = static_cast<uint16_t>((1u << tree.size()) - 1u);
    out.live_end = start + static_cast<int32_t>(kept.size());
    for (unsigned j = 0u; j < kept.size(); ++j) {
        if (kept[j] >= tree.size() || (j > 0u && tree[kept[j]].parent != static_cast<int>(kept[j - 1u]))) return {};
        out.rejected = static_cast<uint16_t>(out.rejected & ~(1u << kept[j]));
        if (kept[j] != j) out.moves[out.move_count++] = {kept[j], j};
    }
    return out;
}

// Whether a plan's rows may go to a chat's live slot in one launch. Rejected rows of a branch would be pooled into a
// compressed key group (mtp_runtime.hpp step_tree_refusal), and Rollback moves rows, not groups: a branched plan of a
// model that compresses keys needs private views (direct_chain::run).
inline bool fits_live_slot(const BranchPlan& plan, unsigned compress_ratio) noexcept {
    return !plan.tree.branched() || compress_ratio <= 1u;
}

// The plan as the proposal the runners' verify_direct_chain takes (its masks and words are the tree's own).
inline DraftTree to_proposal(const BranchPlan& plan) {
    DraftTree out;
    out.kind = !plan.tree.branched()                       ? TreeSplitKind::Linear
               : plan.shape == dc::Shape::shared_1_2_2 ? TreeSplitKind::Depth1
                                                       : TreeSplitKind::Depth0;
    for (unsigned i = 0u; i < plan.tree.size(); ++i) {
        out.nodes.push_back({plan.tree[i].token, plan.tree[i].parent, plan.tree.depth(i), plan.tree.mask(i)});
        out.q_rows.emplace_back();
        if (i > 0u) out.q_rows.back() = {{plan.tree[i].token}, {1.0}};
    }
    compute_tree_masks(out);
    return out;
}

}  // namespace banz::core::drafts::dspark
