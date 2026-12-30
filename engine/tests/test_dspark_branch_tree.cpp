// SPDX-License-Identifier: Apache-2.0
// CTests core_dspark_branch_tree_<part>: verify trees out of the DSpark drafter's rows (drafts/dspark_branch_tree.hpp).
//   parity  a made up target decodes chats of 1, 4, 8, 12 and 16 with every shape and with the planner's own; each verify
//           runs in private views (direct_chain::run), as rows of one launch that see only what their tree word lets them
//           (row_meta.hpp tree_sees) and through both tree checkers. Every text is the plain greedy one, token by token.
//   layout  the plan's tree words through the session's own writers (launch_steps.hpp, step_tables.hpp) on the toy card
//   rules   ties, values that are not finite, end tokens, the switch, the budget, the shape choice
//   model   what the trees keep, against a chain anchored to the served 1343 kept drafts in 670 verifies. The runner up's
//           chances are an assumption (no log counts them), so the numbers are a model's, not a measurement.
// Usage: test_dspark_branch_tree rules|parity|model [metrics.json]
#include "banz/core/drafts/dspark_branch_tree.hpp"
#include "banz/core/drafts/mtp_runtime.hpp"
#include "banz/core/session/launch_steps.hpp"
#include "core_session_toy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

// The session's launch steps read logits by the runner's switches; a toy's names here.
inline const banz::core::LogitsReadSwitches& banz::core::logits_read_switches() noexcept {
    static const LogitsReadSwitches k{"TOY_PIPE", "TOY_CHUNK", "TOY_TEAM"};
    return k;
}

namespace {

namespace cs = banz::core::session;
namespace cd = banz::core::drafts;
namespace ds = banz::core::drafts::dspark;
namespace dc = banz::core::drafts::direct_chain;
namespace st = banz::core::decoder::spec_tree;
using dc::Shape, dc::Token;
using toy::check;
using Tokens = std::vector<Token>;

constexpr float                     kInf = std::numeric_limits<float>::infinity();
constexpr float                     kNan = std::numeric_limits<float>::quiet_NaN();
constexpr std::array<unsigned, 5>   kChats{1u, 4u, 8u, 12u, 16u};
constexpr std::array<Shape, 4>      kShapes{Shape::linear, Shape::shared_1_2_2, Shape::split_3_2, Shape::split_4_3};
constexpr std::array<const char*, 4> kNames{"linear", "shared_1_2_2", "split_3_2", "split_4_3"};

const char* name_of(Shape s) { return kNames[static_cast<size_t>(s)]; }
unsigned    rows_of(Shape s) { return s == Shape::split_4_3 ? 8u : 6u; }

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6u) + (h >> 2u);
    h *= 0xFF51AFD7ED558CCDull;
    return h ^ (h >> 33u);
}

// ---- A made up target and its drafter ----

constexpr Token    kVocab = 48;
constexpr unsigned kWide = 8u, kSteps = 5u;

// The target's row after `text`: quarter steps, so exact ties are common; some words are NaN or infinite.
std::vector<float> target_row(const Tokens& text, uint64_t seed) {
    uint64_t h = seed;
    for (const Token t : text) h = mix(h, static_cast<uint64_t>(t) + 1u);
    std::vector<float> row(kVocab);
    for (Token w = 0; w < kVocab; ++w) {
        const uint64_t u = mix(h, static_cast<uint64_t>(w) + 977u);
        row[w]           = u % 23u == 0u ? (u % 3u == 0u ? kNan : u % 3u == 1u ? kInf : -kInf) : 0.25f * float((u >> 8u) % 33u);
    }
    return row;
}

struct DraftRows {
    std::vector<int32_t> ids;
    std::vector<float>   logits;
    ds::ChatRows view(Token anchor, unsigned k, Token vocab, Token eos = -1) const {
        ds::ChatRows c;
        c.anchor = anchor, c.ids = ids.data(), c.logits = logits.data(), c.k = k;
        c.steps = static_cast<unsigned>(ids.size() / k), c.eos = eos;
        c.pairs.vocab = static_cast<uint32_t>(vocab);
        return c;
    }
};

// Rows of a drafter that has the right word best, second or lower, in changing shares, with ties, NaN and infinities.
DraftRows draft_rows(Tokens text, uint64_t seed, std::mt19937_64& rng) {
    DraftRows  out;
    const auto u = [&] { return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng); };
    const float sure = 0.25f + 0.7f * u();
    for (unsigned s = 0u; s < kSteps; ++s) {
        const Token  right = dc::greedy(target_row(text, seed));
        const float  at    = u();
        const float  score = at < sure ? 6.0f : at < sure + 0.6f * (1.0f - sure) ? 4.0f : 1.0f;
        std::vector<int32_t> words(kVocab);
        for (Token w = 0; w < kVocab; ++w) words[w] = w;
        std::shuffle(words.begin(), words.end(), rng);
        std::vector<int32_t> row(words.begin(), words.begin() + kWide);
        if (std::find(row.begin(), row.end(), right) == row.end()) row[rng() % kWide] = right;
        for (unsigned i = 0u; i < kWide; ++i) {
            float z = row[i] == right ? score : i == 0u ? 5.0f : 0.5f * float(rng() % 9u);
            if (row[i] != right && rng() % 12u == 0u) z = rng() % 2u == 0u ? kNan : kInf;
            out.ids.push_back(row[i]), out.logits.push_back(z);
        }
        text.push_back(right);
    }
    return out;
}

// ---- One verify, four ways ----

struct Tally {
    uint64_t texts = 0u, verifies = 0u, tokens = 0u, wrong_tokens = 0u, bad_masks = 0u, twins = 0u, not_finite = 0u;
    uint64_t disagree = 0u, wrong_slots = 0u, not_planned = 0u;
    std::map<Shape, uint64_t> shapes;
};

// The ancestors of node i, walked over its parents alone.
uint16_t ancestors(const dc::Tree& t, unsigned i) {
    uint16_t m = 0u;
    for (int n = static_cast<int>(i); n >= 0; n = t[static_cast<unsigned>(n)].parent) m = static_cast<uint16_t>(m | (1u << n));
    return m;
}

void look_over(const ds::BranchPlan& p, Tally& t) {
    const dc::Tree& tree = p.tree;
    for (unsigned i = 0u; i < tree.size(); ++i) {
        const uint16_t want = ancestors(tree, i);
        const uint32_t word = tree.branched() ? (i << 16u) | want : 0u;
        t.bad_masks += tree.mask(i) != want || p.tree_metas[i] != word || (i > 0u && tree[i].parent >= static_cast<int>(i));
        for (unsigned j = 1u; j < i; ++j) t.twins += tree[j].parent == tree[i].parent && tree[j].token == tree[i].token;
    }
    for (unsigned i = tree.size(); i < dc::capacity; ++i) t.bad_masks += p.tree_metas[i] != 0u;
    t.not_finite += !std::isfinite(p.kept) || p.kept < 0.0 || p.kept > double(ds::kMaxSteps);
}

// Private views: a view is the text it has seen.
dc::Result in_views(const dc::Tree& tree, Tokens& live, uint64_t seed, Token eos) {
    dc::Options o{static_cast<int32_t>(live.size()), 16u, 4u, eos, true, false};
    const auto  fork   = [](const Tokens& parent) { return std::optional<Tokens>(parent); };
    const auto  append = [&](Tokens& view, const dc::Row& row, Token& next) {
        view.push_back(row.token);
        next = row.terminal ? -1 : dc::greedy(target_row(view, seed));
        return row.position + 1 == static_cast<int32_t>(view.size());
    };
    return dc::run(tree, o, live, fork, append, [](const Tokens&, const dc::Result&) { return true; });
}

// One launch: row i at position start + i of the live slot, reading the keys its tree word shows it.
std::vector<std::vector<float>> in_one_launch(const ds::BranchPlan& p, Tokens& slot, uint64_t seed, Tally& t) {
    const auto start = static_cast<int32_t>(slot.size());
    for (unsigned i = 0u; i < p.tree.size(); ++i) slot.push_back(p.tree[i].token);
    std::vector<std::vector<float>> rows;
    for (unsigned i = 0u; i < p.tree.size(); ++i) {
        const int32_t q = start + static_cast<int32_t>(i);
        Tokens        seen;
        for (int32_t k = 0; k <= q; ++k) {
            if (banz::core::tree_sees(p.tree_metas[i], q, k)) seen.push_back(slot[static_cast<size_t>(k)]);
        }
        t.bad_masks += seen.size() != static_cast<size_t>(start) + p.tree.depth(i) + 1u;  // its rope position is start + depth
        rows.push_back(target_row(seen, seed));
    }
    return rows;
}

// The row moves of a rollback on the live slot, then its new end.
void take_back(const ds::Rollback& back, int32_t start, Tokens& slot) {
    for (unsigned m = 0u; m < back.move_count; ++m) {
        slot[static_cast<size_t>(start) + back.moves[m].dst_slot] = slot[static_cast<size_t>(start) + back.moves[m].src_node];
    }
    slot.resize(static_cast<size_t>(back.live_end));
}

bool same_path(const dc::Tree& tree, const dc::Result& r, const cd::TreeVerifyResult& v, const st::PathResult& s) {
    if (v.win_nodes.size() != r.count || s.path_len != r.count || v.bonus_token != r.bonus || s.bonus_token != r.bonus) return false;
    for (unsigned j = 0u; j < r.count; ++j) {
        if (v.win_nodes[j] != r.kept[j] || s.node_path[j] != r.kept[j]) return false;
        if (j > 0u && v.accepted_tokens[j - 1u] != tree[r.kept[j]].token) return false;
    }
    return true;
}

bool same_moves(const ds::Rollback& back, const cd::TreeVerifyResult& v, const dc::Tree& tree) {
    bool same = back.move_count == v.kv_copies.size() && static_cast<unsigned>(std::popcount(back.rejected)) == v.rollback_count;
    for (unsigned m = 0u; same && m < back.move_count; ++m) {
        same = back.moves[m].src_node == v.kv_copies[m].src_node && back.moves[m].dst_slot == v.kv_copies[m].dst_slot;
    }
    return same && (back.rejected >> tree.size()) == 0u;
}

// The launch's verify against the private views' result `r`; `slot` ends as the chat's live rows.
void launch_agrees(const ds::BranchPlan& p, const dc::Result& r, Tokens& slot, uint64_t seed, Tally& t) {
    const auto start = static_cast<int32_t>(slot.size());
    const auto rows  = in_one_launch(p, slot, seed, t);
    std::vector<st::CandidateRow> cards;
    for (const auto& row : rows) cards.push_back({nullptr, row.data(), static_cast<uint32_t>(row.size())});
    std::vector<st::TreeSpecNode> nodes;
    for (unsigned i = 0u; i < p.tree.size(); ++i) nodes.push_back({p.tree[i].token, p.tree[i].parent});
    st::TreeLayout layout;
    st::PathResult path;
    const auto     host = cd::verify_draft_tree_greedy_rows(ds::to_proposal(p), rows, 0u, kVocab);
    const bool     card = st::build_tree_layout(nodes, layout) && st::verify_tree_oncard(layout, cards, {}, {}, path);
    const auto     back = ds::rollback_of(p.tree, {r.kept.data(), r.count}, start);
    if (!card || !same_path(p.tree, r, host, path) || !back || !same_moves(*back, host, p.tree)) {
        ++t.disagree;
        slot.resize(static_cast<size_t>(start) + 1u);
        return;
    }
    take_back(*back, start, slot);
}

// ---- Whole texts ----

struct Chat {
    uint64_t seed = 0u;
    Token    eos  = -1;
    Tokens   live;      // rows in the private view's live state (the anchor is not in yet)
    Tokens   slot;      // the same of a slot verified by one launch
    Tokens   text;      // what was written
    Token    anchor = 0;
    bool     ended  = false;
};

Tokens plain_text(const Chat& c, size_t tokens) {
    Tokens seen = c.live, out;
    seen.push_back(c.anchor);
    while (out.size() < tokens && (out.empty() || out.back() != c.eos)) {
        out.push_back(dc::greedy(target_row(seen, c.seed)));
        seen.push_back(out.back());
    }
    return out;
}

void verify_step(Chat& c, const ds::BranchPlan& p, Tally& t) {
    look_over(p, t);
    ++t.verifies, ++t.shapes[p.shape];
    const dc::Result r = in_views(p.tree, c.live, c.seed, c.eos);
    if (r.status != dc::Status::committed) {
        ++t.disagree, c.ended = true;
        return;
    }
    if (c.eos < 0) launch_agrees(p, r, c.slot, c.seed, t);  // the checkers leave the end token to their caller
    for (unsigned j = 1u; j < r.count; ++j) c.text.push_back(p.tree[r.kept[j]].token);
    if (r.bonus >= 0) c.text.push_back(r.bonus);
    c.anchor = r.bonus;
    c.ended  = r.stopped;
    t.wrong_slots += c.eos < 0 && c.slot != c.live;
}

// `force`: that shape wherever the rows hold it, else the planner's.
std::optional<ds::BranchPlan> forced_plan(const ds::ChatRows& rows, Shape shape) {
    const ds::Paths paths = ds::walk_paths(rows, true);
    if (auto plan = ds::make_plan(paths, {shape, rows_of(shape), 0.0})) return plan;
    return ds::make_plan(paths, ds::best_shape(paths, {6u, 1u, 0u}));
}

void decode_batch(unsigned chats, std::optional<Shape> force, uint64_t seed, Tally& t) {
    constexpr size_t  kText = 24u;
    std::mt19937_64   rng(seed);
    std::vector<Chat> all(chats);
    for (unsigned i = 0u; i < chats; ++i) {
        all[i].seed = rng();
        for (unsigned n = 1u + unsigned(rng() % 20u); n-- > 0u;) all[i].live.push_back(Token(rng() % kVocab));
        all[i].slot = all[i].live, all[i].anchor = Token(rng() % kVocab);
        if (rng() % 4u == 0u) all[i].eos = Token(rng() % kVocab);
        if (all[i].anchor == all[i].eos) all[i].eos = -1;
    }
    std::vector<Tokens> want;
    for (const Chat& c : all) want.push_back(plain_text(c, kText));
    ds::Load load;
    load.active_chats = chats;
    for (;;) {
        std::vector<DraftRows>    rows;
        std::vector<Chat*>        open;
        std::vector<ds::ChatRows> asks;
        for (Chat& c : all) {
            if (c.ended || c.text.size() >= kText) continue;
            Tokens seen = c.live;
            seen.push_back(c.anchor);
            rows.push_back(draft_rows(seen, c.seed, rng)), open.push_back(&c);
        }
        if (open.empty()) break;
        for (size_t i = 0u; i < open.size(); ++i) asks.push_back(rows[i].view(open[i]->anchor, kWide, kVocab, open[i]->eos));
        const auto plans = ds::plan_batch(asks, load, true);
        for (size_t i = 0u; i < open.size(); ++i) {
            const auto plan = force ? forced_plan(asks[i], *force) : plans.at(i);
            if (plan) verify_step(*open[i], *plan, t);
            else ++t.not_planned, open[i]->ended = true;
        }
    }
    for (unsigned i = 0u; i < chats; ++i) {
        ++t.texts;
        const size_t n = std::min(want[i].size(), all[i].text.size());
        t.tokens += want[i].size(), t.wrong_tokens += want[i].size() - n;
        for (size_t j = 0u; j < n; ++j) t.wrong_tokens += want[i][j] != all[i].text[j];
    }
}

Tally parity() {
    Tally t;
    for (const unsigned chats : kChats) {
        const unsigned rounds = std::max(4u, 64u / chats);
        for (unsigned r = 0u; r < rounds; ++r) {
            for (const Shape s : kShapes) decode_batch(chats, s, mix(chats * 131u + r, uint64_t(s)), t);
            decode_batch(chats, std::nullopt, mix(chats * 131u + r, 99u), t);
        }
    }
    std::printf("[INFO] parity: %llu texts, %llu tokens, %llu verifies (%llu linear, %llu shared_1_2_2, %llu split_3_2, %llu split_4_3)\n",
                (unsigned long long)t.texts, (unsigned long long)t.tokens, (unsigned long long)t.verifies,
                (unsigned long long)t.shapes[Shape::linear], (unsigned long long)t.shapes[Shape::shared_1_2_2],
                (unsigned long long)t.shapes[Shape::split_3_2], (unsigned long long)t.shapes[Shape::split_4_3]);
    check(t.texts >= 1000u && t.verifies >= 1000u, "at least 1000 texts");
    for (const Shape s : kShapes) check(t.shapes[s] >= 1000u, std::string("at least 1000 verifies of ") + name_of(s));
    check(t.wrong_tokens == 0u, "every text is the plain greedy one: " + std::to_string(t.wrong_tokens) + " tokens differ");
    check(t.bad_masks == 0u, "ancestor masks, tree words and rope places: " + std::to_string(t.bad_masks) + " bad");
    check(t.twins == 0u, "no word twice under one parent");
    check(t.not_finite == 0u, "the expected drafts are finite");
    check(t.disagree == 0u, "views, launch and both checkers keep the same path: " + std::to_string(t.disagree) + " differ");
    check(t.wrong_slots == 0u, "the slot of a launch ends as the private view's rows");
    check(t.not_planned == 0u, "every chat got a plan");
    return t;
}

// ---- The words as the session writes them ----

struct Rules {
    bool row(const toy::Kv& kv, int32_t p, bool, std::vector<int32_t>& seq, std::vector<int32_t>& list, std::string&) const {
        seq = {int32_t(kv.window), p, 0, int32_t(kv.window)};
        list.assign(kv.list_width, -1);
        return true;
    }
};

ds::Paths known_paths() {
    ds::Paths p;
    p.anchor = 1;
    for (int i = 0; i < 5; ++i) p.main.add(10 + i, 0.6f);
    for (int i = 0; i < 3; ++i) p.root_alt.add(20 + i, 0.3f);
    for (int i = 0; i < 2; ++i) p.next_alt.add(30 + i, 0.3f);
    return p;
}

// `plan`'s rows, then a linear chat's two, through tree_metas_of and write_batch_meta: word 2 of every layer's rows.
void written_words(const ds::BranchPlan& plan, bool whole) {
    toy::Config cfg;
    cfg.max_slots = 2u, cfg.positions = 64u;
    toy::Rank   r;
    std::string err;
    check(toy::open(r, cfg, err), "toy memory: " + err);
    cs::BucketPlan<toy::Views, toy::Driver, toy::Write> b;
    const cs::TakeFn take = [&](uint64_t n) { return r.card.alloc(n, err); };
    check(cs::bucket_views(r.views, r.list_slice, 16u, take, 16u, b, err), "bucket views: " + err);
    std::vector<cs::BatchRow> rows;
    std::vector<int32_t>      positions(16u, -1);
    for (unsigned i = 0u; i < plan.tree.size() + 2u; ++i) {
        const bool   mine = i < plan.tree.size();
        cs::BatchRow w;
        w.slot_id = mine ? 0u : 1u, w.position = mine ? 9 + int32_t(i) : 3 + int32_t(i - plan.tree.size());
        w.tree_meta = mine ? plan.tree_metas[i] : 0u;
        positions[i] = w.position, rows.push_back(w);
    }
    cs::Launch l;
    l.bucket = 16u;
    for (size_t i = 0u; i < rows.size(); ++i) l.at.push_back(i);
    std::vector<uint32_t> metas;
    const bool            tree = cs::tree_metas_of(rows.data(), l, metas);
    check(tree == plan.tree.branched(), "a launch is a tree's only with a branched plan in it");
    check(cs::write_batch_meta(r, b, positions, whole, Rules{}, err, false, tree ? &metas : nullptr), "tables: " + err);
    for (const toy::Kv& kv : b.views.kv) {
        std::vector<int32_t> card(16u * 4u);
        std::memcpy(card.data(), r.card.d.at(kv.meta_va), card.size() * 4u);
        for (unsigned i = 0u; i < 16u; ++i) {
            const banz::core::RowMeta m    = banz::core::read_row_meta(card.data(), i);
            const bool                node = i < plan.tree.size() && plan.tree.branched();
            check(m.q_pos == positions[i], "row position");
            check(m.tree == (node ? (i << 16u) | ancestors(plan.tree, i) : 0u), std::string(name_of(plan.shape)) + ": tree word");
        }
    }
}

void layout() {
    const ds::Paths p = known_paths();
    const std::map<Shape, Tokens>                want = {{Shape::linear, {1, 10, 11, 12, 13, 14}},
                                                         {Shape::shared_1_2_2, {1, 10, 11, 12, 30, 31}},
                                                         {Shape::split_3_2, {1, 10, 11, 12, 20, 21}},
                                                         {Shape::split_4_3, {1, 10, 11, 12, 13, 20, 21, 22}}};
    const std::map<Shape, std::vector<uint32_t>> words = {
        {Shape::linear, {0u, 0u, 0u, 0u, 0u, 0u}},
        {Shape::shared_1_2_2, {0x00001u, 0x10003u, 0x20007u, 0x3000Fu, 0x40013u, 0x50033u}},
        {Shape::split_3_2, {0x00001u, 0x10003u, 0x20007u, 0x3000Fu, 0x40011u, 0x50031u}},
        {Shape::split_4_3, {0x00001u, 0x10003u, 0x20007u, 0x3000Fu, 0x4001Fu, 0x50021u, 0x60061u, 0x700E1u}}};
    for (const Shape s : kShapes) {
        const auto plan = ds::make_plan(p, {s, rows_of(s), 0.0});
        check(plan.has_value(), std::string(name_of(s)) + ": a plan");
        if (!plan) continue;
        const Tokens& w = want.at(s);
        check(plan->tree.size() == w.size(), "its rows");
        for (unsigned i = 0u; i < w.size() && i < plan->tree.size(); ++i) {
            check(plan->tree[i].token == w[i], "its words in order");
            check(plan->tree_metas[i] == words.at(s)[i], "its tree words");
        }
        written_words(*plan, true), written_words(*plan, false);
        check(ds::fits_live_slot(*plan, 4u) == (s == Shape::linear) && ds::fits_live_slot(*plan, 1u), "compressed keys refuse a branch");
    }
    check(!ds::make_plan(p, {Shape::split_3_2, 5u, 0.0}) && !ds::make_plan(p, {Shape::linear, 8u, 0.0}), "rows that do not add up");
}

// ---- Rules ----

DraftRows rows_of_chances(const std::vector<std::vector<float>>& steps) {
    DraftRows out;
    int32_t   id = 100;
    for (const auto& s : steps) {
        for (const float p : s) out.ids.push_back(id++), out.logits.push_back(std::log(p));
    }
    return out;
}

Shape planned(const DraftRows& r, unsigned k, unsigned chats, unsigned max_rows = ds::kMaxRows) {
    ds::ChatRows c = r.view(1, k, 1000);
    c.max_rows     = max_rows;
    const std::vector<ds::ChatRows> asks(chats, c);
    ds::Load                        load;
    load.active_chats = chats;
    const auto plans  = ds::plan_batch(asks, load, true);
    check(plans.size() == chats && plans[0].has_value(), "a plan a chat");
    return plans[0]->shape;
}

void shape_choice() {
    const std::vector<float> sure = {0.95f, 0.03f, 0.02f}, half = {0.42f, 0.40f, 0.18f}, fair = {0.7f, 0.2f, 0.1f};
    const DraftRows high = rows_of_chances({sure, sure, sure, sure, sure});
    const DraftRows root = rows_of_chances({half, fair, fair, fair, fair});
    const DraftRows next = rows_of_chances({sure, half, fair, fair, fair});
    for (const unsigned chats : kChats) check(planned(high, 3u, chats) == Shape::linear, "a sure drafter keeps its chain");
    for (const unsigned chats : {1u, 4u, 8u}) {
        check(planned(root, 3u, chats) == Shape::split_3_2, "a close first step splits at the anchor");
        check(planned(next, 3u, chats) == Shape::shared_1_2_2, "a close second step splits after one shared draft");
    }
    for (const unsigned chats : {12u, 16u}) check(planned(root, 3u, chats) == Shape::linear, "no room for a branch");
    const ds::Paths wide = ds::walk_paths(root.view(1, 3u, 1000), true);
    check(ds::best_shape(wide, {6u, 2u, 3u}).shape == Shape::split_3_2 && ds::best_shape(wide, {8u, 1u, 7u}).shape == Shape::linear &&
              ds::best_shape(wide, {8u, 2u, 2u}).shape == Shape::linear, "no branch past the budget's width or depth");
    check(planned(root, 3u, 1u, 5u) == Shape::linear, "a slot with room for five rows takes no tree");
    ds::Load cheap;
    const std::array<ds::StepCost, 1> flat{{{64u, 10.0f}}};
    cheap.costs = flat;
    const std::vector<ds::ChatRows> one{root.view(1, 3u, 1000)};
    check(ds::plan_batch(one, cheap, true)[0]->shape == Shape::split_4_3, "eight rows where they cost nothing more");
}

void budget() {
    for (const float a : {0.0f, 0.1f, 0.3f, 0.5f, 0.6f, 0.71f, 0.9f, kNan}) {
        unsigned before = ds::kMaxRows;
        for (unsigned chats = 1u; chats <= 64u; ++chats) {
            ds::Load load;
            load.active_chats = chats, load.edge_accept = a;
            const ds::Limits     lim = ds::limits_of(load);
            const st::TreeBudget b   = st::select_tree_budget(chats, a, true, load.budget);
            check(lim.rows <= b.nodes && lim.width == b.width && lim.depth == b.depth, "never past the budget");
            check(lim.rows * chats <= 64u && lim.rows >= 1u, "64 rows a step");
            if (chats == 1u || chats == 4u || chats == 8u || chats == 12u || chats == 16u) {
                check(lim.rows <= before, "rows a chat shrink with the chats");
                before = lim.rows;
            }
        }
    }
    check(ds::step_ms(ds::kDsparkStepCosts, 6u) < ds::step_ms(ds::kDsparkStepCosts, 7u), "a bucket's price");
    check(std::isinf(ds::step_ms(ds::kDsparkStepCosts, 65u)), "no price past the last bucket");
    const float a = ds::edge_accept_rate(1343.0 / 670.0, 5u);
    check(std::abs(a - 0.7095f) < 1e-3f, "2.00 kept of 5 is 0.71 a draft: " + std::to_string(a));
    check(ds::edge_accept_rate(0.0, 5u) == 0.0f && ds::edge_accept_rate(9.0, 5u) > 0.999f && ds::edge_accept_rate(1.0, 0u) == 0.0f, "its ends");
}

void ties() {
    DraftRows r;
    for (int s = 0; s < 5; ++s) {
        for (const int id : {9, 4, 7, 2}) r.ids.push_back(id + 10 * s), r.logits.push_back(id == 2 ? 0.0f : 3.0f);
    }
    const ds::Paths p = ds::walk_paths(r.view(1, 4u, 100), true);
    check(p.main.token[0] == 4 && p.main.token[1] == 14 && p.root_alt.token[0] == 7 && p.next_alt.token[0] == 17, "the smaller id wins a tie");
    check(p.root_alt.chance[0] == p.main.chance[0], "tied words have one chance");
    const std::array<float, 4> row{1.0f, 5.0f, 5.0f, kInf};
    check(dc::greedy(row) == 1, "the target's too");
    ds::Paths even = known_paths();
    for (int i = 0; i < 3; ++i) even.root_alt.chance[size_t(i)] = 0.0, even.main.chance[size_t(i) + 2u] = 0.0;
    even.next_alt.chance = {};
    check(ds::best_shape(even, {6u, 2u, 6u}).shape == Shape::linear, "a tree that keeps no more is a chain");
}

void odd_rows() {
    DraftRows r;
    r.ids = {5, 6, 5, 6}, r.logits = {kNan, kInf, -kInf, kNan};
    auto plan = ds::plan_batch(std::vector<ds::ChatRows>{r.view(1, 2u, 100)}, {}, true)[0];
    check(plan && plan->tree.size() == 1u && plan->kept == 0.0, "no finite word: the anchor alone");
    r.logits = {1.0f, 1.0f, 1.0f, 1.0f}, r.ids = {500, -1, 7, 7};
    plan = ds::plan_batch(std::vector<ds::ChatRows>{r.view(1, 2u, 100)}, {}, true)[0];
    check(plan && plan->tree.size() == 1u, "words outside the vocabulary are none");
    r.ids = {7, 7, 8, 8};
    const ds::Paths twin = ds::walk_paths(r.view(1, 2u, 100), true);
    check(twin.main.size == 2u && twin.root_alt.size == 0u && twin.next_alt.size == 0u, "one word twice is no runner up");
    r.logits = {3.0e38f, -3.0e38f, 3.0e38f, 3.0e38f}, r.ids = {1, 2, 3, 4};
    const ds::Paths wide = ds::walk_paths(r.view(1, 2u, 100), true);
    check(wide.main.chance[0] == 1.0 && wide.root_alt.chance[0] == 0.0 && std::abs(wide.main.chance[1] - 0.5) < 1e-6, "far logits stay finite");
    ds::ChatRows none;
    check(!ds::plan_batch(std::vector<ds::ChatRows>{none}, {}, true)[0], "no anchor, no plan");
    none.anchor = 3;
    check(ds::plan_batch(std::vector<ds::ChatRows>{none}, {}, true)[0]->tree.size() == 1u, "no rows: the anchor alone");
}

void ends() {
    const std::vector<float> half = {0.42f, 0.40f, 0.18f}, fair = {0.7f, 0.2f, 0.1f};
    const DraftRows          r = rows_of_chances({half, fair, fair, fair, fair});
    const auto               plan_to = [&](Token eos) { return ds::walk_paths(r.view(1, 3u, 1000, eos), true); };
    check(plan_to(103).main.size == 2u && plan_to(103).root_alt.size == 2u, "nothing is drafted after an end token");
    check(plan_to(101).root_alt.size == 1u && plan_to(101).main.size == 5u, "in an arm neither");
    check(ds::best_shape(plan_to(101), {8u, 2u, 6u}).shape != Shape::split_3_2, "an arm cut short makes no split");
    check(plan_to(1).main.size == 0u, "nor after an anchor that ends the text");
}

void switches() {
    const DraftRows                 r = rows_of_chances({{0.5f, 0.45f, 0.05f}, {0.5f, 0.3f, 0.2f}, {0.5f, 0.3f, 0.2f}});
    const std::vector<ds::ChatRows> asks{r.view(1, 3u, 1000)};
    check(dc::enabled("1") && !dc::enabled("0") && !dc::enabled("") && !dc::enabled("11") && !dc::enabled("on") && !dc::enabled(nullptr),
          "only 1 turns it on");
    check(!dc::enabled() && ds::plan_batch(asks, {}).empty() && cd::dspark_proposals(asks, {}).empty(), "off by default: nothing is planned");
    const auto on = cd::dspark_proposals(asks, {}, true);
    check(on.size() == 1u && on[0] && on[0]->branched() && on[0]->kind == cd::TreeSplitKind::Depth0, "on: a branched proposal");
    check(on[0] && cd::direct_chain_plan(*on[0]).has_value(), "that the direct chain takes");
    std::vector<ds::ChatRows> two{asks[0], asks[0]};
    two[0].sampled = true, two[0].anchor = 2;
    const auto mixed = cd::dspark_proposals(two, {}, true);
    check(mixed.size() == 2u && !mixed[0] && mixed[1], "a sampled chat keeps its own drafts");
    check(mixed[1] && mixed[1]->nodes[0].token == 1 && mixed[1]->nodes[1].token == on[0]->nodes[1].token, "the next chat's are its own");
    const auto plan = ds::make_plan(known_paths(), {Shape::split_3_2, 6u, 0.0});
    dc::Options greedy{0, 16u, 1u, -1, false, false};
    Tokens      live;
    const auto  refuse = dc::run(plan->tree, greedy, live, [](const Tokens& t) { return std::optional<Tokens>(t); },
                                 [](Tokens&, const dc::Row&, Token&) { return true; }, [](const Tokens&, const dc::Result&) { return true; });
    check(refuse.status == dc::Status::disabled && live.empty(), "a branched tree with the switch off changes nothing");
}

void rollbacks() {
    const auto plan = ds::make_plan(known_paths(), {Shape::split_4_3, 8u, 0.0});
    const std::array<unsigned, 4> second{0u, 5u, 6u, 7u};
    const auto                    back = ds::rollback_of(plan->tree, second, 100);
    check(back && back->move_count == 3u && back->live_end == 104 && back->rejected == 0x1Eu, "the second arm moves down");
    check(back && back->moves[0].src_node == 5u && back->moves[0].dst_slot == 1u && back->moves[2].src_node == 7u, "in order");
    const std::array<unsigned, 2> gap{0u, 6u}, far{0u, 9u}, no_anchor{1u, 2u};
    check(!ds::rollback_of(plan->tree, gap, 0) && !ds::rollback_of(plan->tree, far, 0) && !ds::rollback_of(plan->tree, no_anchor, 0) &&
              !ds::rollback_of(plan->tree, {}, 0) && !ds::rollback_of(plan->tree, second, -1), "a path that is none gives nothing");
}

// With the pair tables, the chain is word for word the walk the runner drafts with today.
struct PairRows {
    std::vector<float> pred, succ;
    DraftRows          rows;
    PairRows(unsigned vocab, unsigned rank, unsigned k, unsigned steps, std::mt19937_64& rng) {
        std::normal_distribution<float> n(0.0f, 1.0f);
        const float                     scale = 1.0f / std::sqrt(float(rank));
        for (size_t i = 0u; i < size_t(vocab) * rank; ++i) pred.push_back(n(rng)), succ.push_back(2.0f * scale * n(rng));
        std::vector<int32_t> words(vocab);
        for (unsigned w = 0u; w < vocab; ++w) words[w] = int32_t(w);
        for (unsigned s = 0u; s < steps; ++s) {
            std::shuffle(words.begin(), words.end(), rng);
            for (unsigned i = 0u; i < k; ++i) rows.ids.push_back(words[i]), rows.logits.push_back(2.0f * n(rng));
        }
    }
    ds::ChatRows view(unsigned vocab, unsigned rank, unsigned k) const {
        ds::ChatRows c = rows.view(3, k, Token(vocab));
        c.pairs        = {pred.data(), succ.data(), rank, vocab};
        return c;
    }
};

void pair_walk() {
    std::mt19937_64 rng(11u);
    cd::WalkPolicy  policy;
    unsigned        same = 0u, trees = 0u;
    constexpr unsigned kRounds = 300u;
    for (unsigned i = 0u; i < kRounds; ++i) {
        const PairRows     r(200u, 32u, 16u, kSteps, rng);
        const ds::ChatRows c     = r.view(200u, 32u, 16u);
        const ds::Paths    p     = ds::walk_paths(c, true);
        const auto         today = cd::greedy_markov_walk_candidates(policy, c.pairs, c.ids, c.logits, c.k, c.steps, c.anchor);
        same += today.tokens == Tokens(p.main.token.begin(), p.main.token.begin() + p.main.size);
        trees += ds::best_shape(p, {6u, 2u, 6u}).shape != Shape::linear;
    }
    check(same == kRounds, "the chain is today's walk");
    check(trees > 0u && trees < kRounds, "trees where the rows are close, chains elsewhere");
}

void timing() {
    std::mt19937_64           rng(5u);
    std::vector<PairRows>     rows;
    std::vector<ds::ChatRows> asks;
    for (unsigned i = 0u; i < 8u; ++i) rows.emplace_back(4096u, 256u, 64u, kSteps, rng);
    for (const PairRows& r : rows) asks.push_back(r.view(4096u, 256u, 64u));
    ds::Load load;
    load.active_chats = 8u;
    std::vector<double> us;
    for (int i = 0; i < 400; ++i) {
        const auto t0    = std::chrono::steady_clock::now();
        const auto plans = ds::plan_batch(asks, load, true);
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        check(plans.size() == 8u, "a plan a chat");
    }
    std::sort(us.begin(), us.end());
    std::printf("[INFO] plan of 8 chats, 5 steps of 64 words, rank 256: median %.1f us, p99 %.1f us\n", us[200], us[396]);
    check(us[200] < 4000.0, "far under a step");
}

// ---- What the trees keep: a model ----

constexpr double kServedKept = 1343.0 / 670.0;  // a1.log: drafts kept, verifies
// Its 23 requests, the surer and the less sure half of the verifies: named code and prose here, the log names no text.
constexpr std::array<double, 2> kHalves{2.363686721034005, 1.6452685028465919};

struct Guess {
    double second = 0.30;  // of the chance the best word leaves, the runner up's part (wall4 blueprint: 0.42 x 0.71)
    double follow = 0.85;  // an arm's later drafts against what the drafter says of them
    double spread = 1.0;   // how far the drafter's sureness goes up and down, between chats and between steps
};

double logistic(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// How sure the drafter is of a step's best word: a part all five steps share and one of the step's own.
double best_chance(double centre, double swing) { return std::clamp(logistic(centre + swing), 0.02, 0.995); }

// The centre at which the chain of five keeps `kept`, over fixed draws.
double centre_for(double kept, double spread) {
    std::mt19937_64                         rng(17u);
    std::normal_distribution<double>        n(0.0, 1.0);
    std::vector<std::array<double, 6>>      draws(40000u);
    for (auto& d : draws) for (double& x : d) x = n(rng);
    double lo = -6.0, hi = 6.0;
    for (int i = 0; i < 40; ++i) {
        const double c = 0.5 * (lo + hi);
        double       sum = 0.0;
        for (const auto& d : draws) {
            double tail = 0.0;
            for (size_t s = 5u; s-- > 0u;) tail = best_chance(c, spread * (d[5] + d[s])) * (1.0 + tail);
            sum += tail;
        }
        (sum / double(draws.size()) < kept ? lo : hi) = c;
    }
    return 0.5 * (lo + hi);
}

constexpr unsigned kWords = 16u;

// Step s's words are 100 (s + 1) + rank, by falling chance: best, runner up, third, the rest alike.
struct ModelChat {
    DraftRows                                      rows;
    std::array<std::array<double, 2>, kSteps>      chance{};  // best, runner up
    std::array<std::array<double, kSteps + 1u>, 3> draw{};    // the target's uniform: chain, root arm, next arm; by depth
};

ModelChat model_chat(const std::array<double, 2>& centres, const Guess& g, std::mt19937_64& rng) {
    std::normal_distribution<double>       n(0.0, 1.0);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    ModelChat                              c;
    const double                           centre = centres[rng() % 2u], shared = n(rng);
    for (unsigned s = 0u; s < kSteps; ++s) {
        const double p1 = best_chance(centre, g.spread * (shared + n(rng))), p2 = std::min(p1, g.second * (1.0 - p1));
        const double p3 = std::min(p2, g.second * (1.0 - p1 - p2)), rest = std::max(1e-12, (1.0 - p1 - p2 - p3) / double(kWords - 3u));
        c.chance[s] = {p1, p2};
        for (unsigned w = 0u; w < kWords; ++w) {
            c.rows.ids.push_back(int32_t(100u * (s + 1u) + w));
            c.rows.logits.push_back(float(std::log(w == 0u ? p1 : w == 1u ? p2 : w == 2u ? p3 : rest)));
        }
    }
    for (auto& arm : c.draw) for (double& x : arm) x = u(rng);
    return c;
}

// The target's word after node i, by the drafter's own chances: the same draw for one path whatever tree holds it.
Token target_after(const ModelChat& c, const dc::Tree& t, unsigned i, const Guess& g) {
    const unsigned d = t.depth(i);
    if (d >= kSteps) return 1;
    unsigned arm = 0u;
    for (unsigned n = i; n > 0u; n = unsigned(t[n].parent)) if (t[n].token % 100 == 1) arm = t.depth(n);
    const double trust = arm > 0u ? g.follow : 1.0, x = c.draw[arm][d];
    const auto   word  = Token(100u * (d + 1u));
    return x < trust * c.chance[d][0] ? word : x < trust * (c.chance[d][0] + c.chance[d][1]) ? word + 1 : word + 9;
}

unsigned kept_of(const ModelChat& c, const ds::BranchPlan& p, const Guess& g) {
    Tokens next;
    for (unsigned i = 0u; i < p.tree.size(); ++i) next.push_back(target_after(c, p.tree, i, g));
    return cd::verify_draft_tree_greedy_tokens(ds::to_proposal(p), next).num_accepted;
}

struct Arm {
    double   kept = 0.0, rows = 0.0, ms = 0.0, tokens = 0.0;
    uint64_t verifies = 0u;
    std::array<uint64_t, 4> shapes{};

    void add(const ds::BranchPlan& p, unsigned k) {
        kept += k, rows += p.tree.size(), tokens += k + 1.0, ++verifies, ++shapes[size_t(p.shape)];
    }
    double a_verify() const { return kept / double(verifies); }
    double rows_a_chat() const { return rows / double(verifies); }
    double per_ms() const { return tokens / ms; }
};

struct Outcome {
    Arm                served, planned;  // today's chain (choose_draft_depth), the planner's trees
    Arm                same_rows;        // the planner's shape in as many rows as today's chain: what branching alone gives
    std::array<Arm, 4> fixed{};          // one shape for every chat
};

using PlanOf = std::function<std::optional<ds::BranchPlan>(size_t)>;

void run_arm(const std::vector<ModelChat>& chats, const Guess& g, const PlanOf& plan_of, Arm& arm) {
    unsigned rows = 0u;
    for (size_t i = 0u; i < chats.size(); ++i) {
        const auto p = plan_of(i);
        if (!p) return check(false, "a model chat without a plan");
        arm.add(*p, kept_of(chats[i], *p, g));
        rows += p->tree.size();
    }
    arm.ms += ds::step_ms(ds::kDsparkStepCosts, rows);
}

Outcome simulate(unsigned chats, const Guess& g, unsigned verifies) {
    const std::array<double, 2> centres{centre_for(kHalves[0], g.spread), centre_for(kHalves[1], g.spread)};
    std::mt19937_64             rng(mix(chats, 23u));
    Outcome         out;
    cd::DraftPolicy policy;
    policy.mode          = cd::DraftMode::Auto;
    const unsigned depth = cd::choose_draft_depth(policy, chats);
    ds::Load       load;
    load.active_chats = chats, load.edge_accept = ds::edge_accept_rate(kServedKept, kSteps);
    ds::Limits same = ds::limits_of(load);
    same.rows       = std::min(same.rows, depth + 1u);
    for (unsigned done = 0u; done < verifies; done += chats) {
        std::vector<ModelChat>    step;
        std::vector<ds::ChatRows> asks;
        std::vector<ds::Paths>    paths;
        for (unsigned i = 0u; i < chats; ++i) step.push_back(model_chat(centres, g, rng));
        for (const ModelChat& c : step) asks.push_back(c.rows.view(1, kWords, 1000)), paths.push_back(ds::walk_paths(asks.back(), true));
        const auto plans = ds::plan_batch(asks, load, true);
        run_arm(step, g, [&](size_t i) { return plans[i]; }, out.planned);
        run_arm(step, g, [&](size_t i) { return ds::make_plan(paths[i], {Shape::linear, depth + 1u, 0.0}); }, out.served);
        run_arm(step, g, [&](size_t i) { return ds::make_plan(paths[i], ds::best_shape(paths[i], same)); }, out.same_rows);
        for (const Shape s : kShapes) {
            run_arm(step, g, [&](size_t i) { return ds::make_plan(paths[i], {s, rows_of(s), 0.0}); }, out.fixed[size_t(s)]);
        }
    }
    return out;
}

// The one shape that writes most a millisecond when every chat takes it; a chain where a step past 64 rows rules all out.
Shape best_fixed(const Outcome& o) {
    Shape  best = Shape::linear;
    double rate = o.served.per_ms();
    for (const Shape s : kShapes) {
        const double r = o.fixed[size_t(s)].per_ms();
        if (r > rate) best = s, rate = r;
    }
    return best;
}

double gain(const Arm& a, const Outcome& o) { return 100.0 * (a.per_ms() / o.served.per_ms() - 1.0); }

void print_outcome(unsigned chats, const Outcome& o) {
    const Arm&   p = o.planned;
    const double n = double(p.verifies);
    std::printf("[MODEL] %2u chats: chain kept=%.3f rows=%.2f | same rows, trees kept=%.3f tok/ms %+.2f%% | "
                "planner kept=%.3f rows=%.2f tok/ms %+.2f%% | shapes linear %.1f%% "
                "shared_1_2_2 %.1f%% split_3_2 %.1f%% split_4_3 %.1f%% | all one shape: linear %.3f shared %.3f split_3_2 %.3f "
                "split_4_3 %.3f, best %s\n",
                chats, o.served.a_verify(), o.served.rows_a_chat(), o.same_rows.a_verify(), gain(o.same_rows, o),
                p.a_verify(), p.rows_a_chat(), gain(p, o),
                100.0 * double(p.shapes[0]) / n,
                100.0 * double(p.shapes[1]) / n, 100.0 * double(p.shapes[2]) / n, 100.0 * double(p.shapes[3]) / n, o.fixed[0].a_verify(),
                o.fixed[1].a_verify(), o.fixed[2].a_verify(), o.fixed[3].a_verify(), name_of(best_fixed(o)));
}

std::map<unsigned, Outcome> model(std::string& sensitivity) {
    const auto run = [](unsigned chats, Guess g, unsigned verifies) {
        return std::async(std::launch::async, [=] { return simulate(chats, g, verifies); });
    };
    std::map<unsigned, std::future<Outcome>> sizes;
    for (const unsigned chats : kChats) sizes.emplace(chats, run(chats, {}, 240000u));
    constexpr std::array<Guess, 5>    kGuesses{
        {{0.20, 0.70, 1.0}, {0.30, 0.85, 1.0}, {0.45, 1.00, 1.0}, {0.30, 0.85, 0.5}, {0.30, 0.85, 1.5}}};
    std::vector<std::future<Outcome>> others;
    for (const Guess& g : kGuesses) others.push_back(run(1u, g, 120000u));
    std::map<unsigned, Outcome> out;
    for (auto& [chats, later] : sizes) {
        const Outcome o = later.get();
        print_outcome(chats, o);
        check(std::abs(o.fixed[0].a_verify() - kServedKept) < 0.02, "the chain of five keeps the served 2.00");
        check(o.planned.per_ms() >= 0.995 * o.served.per_ms(), "the planner writes no less than the chain");
        check(o.same_rows.a_verify() >= o.served.a_verify() - 0.01, "nor do trees in the chain's rows");
        check(o.planned.rows_a_chat() * chats <= 64.0, "within 64 rows");
        out.emplace(chats, o);
    }
    for (size_t i = 0u; i < others.size(); ++i) {
        const Guess   g = kGuesses[i];
        const Outcome o = others[i].get();
        char          line[240];
        std::snprintf(line, sizeof line, "%s{\"runner_up_part\":%.2f,\"arm_follow\":%.2f,\"spread\":%.1f,"
                      "\"chain_1c\":%.3f,\"planner_1c\":%.3f,\"tok_per_ms_gain_pct_1c\":%.2f}",
                      i == 0u ? "" : ",", g.second, g.follow, g.spread, o.served.a_verify(), o.planned.a_verify(), gain(o.planned, o));
        sensitivity += line;
    }
    std::printf("[MODEL] what the guesses change, 1 chat: [%s]\n", sensitivity.c_str());
    return out;
}

// ---- The parts, each a CTest of its own; with a path, a part's numbers as JSON ----

bool write_json(const char* path, const std::string& text) {
    std::ofstream f(path);
    f << text;
    f.close();
    return !f.fail();
}

std::string parity_json(const Tally& t) {
    return "{\n  \"parity_cases\": " + std::to_string(t.texts) + ",\n  \"parity_mismatches\": " + std::to_string(t.wrong_tokens) +
           ",\n  \"parity_verifies\": " + std::to_string(t.verifies) + ",\n  \"parity_tokens\": " + std::to_string(t.tokens) + "\n}\n";
}

std::string model_json(const std::map<unsigned, Outcome>& all, const std::string& sensitivity) {
    std::string out = "{\n";
    const auto  each = [&](const char* key, const std::function<std::string(const Outcome&)>& value) {
        for (const auto& [chats, o] : all) out += "  \"" + std::string(key) + "_" + std::to_string(chats) + "c\": " + value(o) + ",\n";
    };
    const auto num = [](double v) {
        char text[32];
        std::snprintf(text, sizeof text, "%.3f", v);
        return std::string(text);
    };
    each("branched_accept", [&](const Outcome& o) { return num(o.planned.a_verify()); });
    each("verify_rows", [&](const Outcome& o) { return num(o.planned.rows_a_chat()); });
    each("served_chain_accept", [&](const Outcome& o) { return num(o.served.a_verify()); });
    each("served_chain_rows", [&](const Outcome& o) { return num(o.served.rows_a_chat()); });
    each("tok_per_ms_gain_pct", [&](const Outcome& o) { return num(gain(o.planned, o)); });
    each("same_rows_accept", [&](const Outcome& o) { return num(o.same_rows.a_verify()); });
    each("same_rows_gain_pct", [&](const Outcome& o) { return num(gain(o.same_rows, o)); });
    each("best_shape", [&](const Outcome& o) { return "\"" + std::string(name_of(best_fixed(o))) + "\""; });
    each("planner_branched_pct", [&](const Outcome& o) {
        return num(100.0 * (1.0 - double(o.planned.shapes[0]) / double(o.planned.verifies)));
    });
    return out + "  \"sensitivity\": [" + sensitivity + "]\n}\n";
}

void rules() {
    layout();
    shape_choice();
    budget();
    ties();
    odd_rows();
    ends();
    switches();
    rollbacks();
    pair_walk();
    timing();
}

}  // namespace

int main(int argc, char** argv) {
    const std::string part = argc > 1 ? argv[1] : "";
    std::string       json;
    if (part == "rules") {
        rules();
    } else if (part == "parity") {
        json = parity_json(parity());
    } else if (part == "model") {
        std::string sensitivity;
        const auto  all = model(sensitivity);
        json            = model_json(all, sensitivity);
    } else {
        std::printf("usage: test_dspark_branch_tree rules|parity|model [metrics.json]\n");
        return 2;
    }
    if (argc > 2 && !json.empty()) check(write_json(argv[2], json), std::string("numbers written to ") + argv[2]);
    return toy::done(("dspark_branch_tree " + part).c_str());
}
