// SPDX-License-Identifier: Apache-2.0
// The best words of every draft row a rank found in its shard of the vocabulary, the ranks' lists merged into global
// ids, and the host walk over them: the plain walk (core/drafts/pair_walk.hpp) up to `head` candidates a row, above it
// the wide walk that visits the ranks' heaps lazily. No model: widths, vocabulary and tables come from the caller.
#pragma once

#include "banz/core/drafts/pair_max_early.hpp"
#include "banz/core/drafts/pair_walk.hpp"
#include "banz/core/drafts/wide_walk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace banz::core::session {

struct DraftCand {
    float   val = -std::numeric_limits<float>::infinity();
    int32_t id  = -1;
};

// One rank's best `k` words a draft row.
struct RankDraftTop {
    uint32_t               shard_elems = 0u;
    uint32_t               k           = 0u;
    uint32_t               num_rows    = 0u;
    std::vector<DraftCand> rows;  // [num_rows * k], padded with id = -1 when < k finite entries
    // A walk on the cards: the caller sets walk_ask and walk_steps before one draft launch (cleared on use); walk_done
    // says it ran (rows above not read then) and rank 0's walk_drafts holds one draft list a chat.
    bool                              walk_ask   = false;
    uint32_t                          walk_steps = 0u;
    bool                              walk_done  = false;
    std::vector<std::vector<int32_t>> walk_drafts;
};
using DraftParts = std::vector<RankDraftTop>;

// Row `row` of the ranks' top k merged (ids made global), the best min(k, found) first; returns how many. Up to
// `head` candidates: one sorted merge; wider: the same set kept at a linear cost with only the best `head` in order
// (core drafts select_merged), which the wide walk scores first.
inline size_t merge_topk_row(const DraftParts& parts, uint32_t row, uint32_t k, uint32_t head,
                             std::vector<DraftCand>& merged) {
    merged.clear();
    size_t base_id = 0u;
    for (const RankDraftTop& part : parts) {
        const DraftCand* src = part.rows.data() + size_t(row) * k;
        for (uint32_t j = 0u; j < k; ++j) {
            if (src[j].id < 0) continue;
            merged.push_back(DraftCand{src[j].val, static_cast<int32_t>(base_id) + src[j].id});
        }
        base_id += part.shard_elems;
    }
    if (k > head) return drafts::select_merged(merged, k, head);
    const size_t take = std::min<size_t>(k, merged.size());
    std::partial_sort(merged.begin(), merged.begin() + std::ptrdiff_t(take), merged.end(),
                      [](const DraftCand& a, const DraftCand& b) noexcept {
                          return a.val > b.val || (a.val == b.val && a.id < b.id);
                      });
    return take;
}

// The ranks' top k as a walk needs them: every rank's shard and k, rows to row_offset + steps, the vocab.
inline bool draft_parts_ok(const DraftParts& parts, uint32_t row_offset, uint32_t steps, size_t vocab, uint32_t k,
                           std::string& err) {
    if (parts.empty()) return (err = "no draft topk parts", false);
    size_t total = 0u;
    for (size_t rank = 0u; rank < parts.size(); ++rank) {
        const RankDraftTop& p = parts[rank];
        if (p.shard_elems == 0u || p.k != k || row_offset + steps > p.num_rows ||
            p.rows.size() != size_t(p.num_rows) * k) {
            return (err = "rank " + std::to_string(rank) + " returned malformed draft topk", false);
        }
        total += p.shard_elems;
    }
    if (total == vocab) return true;
    return (err = "draft topk covered " + std::to_string(total) + " logits, not the vocab " + std::to_string(vocab),
            false);
}

// Rows [row_offset, row_offset + steps) merged into {steps, k} ids and logits, -1 and -inf where a row has fewer.
inline bool merge_draft_rows(const DraftParts& parts, uint32_t row_offset, uint32_t steps, size_t vocab, uint32_t k,
                             uint32_t head, std::vector<int32_t>& ids, std::vector<float>& unary, std::string& err) {
    if (!draft_parts_ok(parts, row_offset, steps, vocab, k, err)) return false;
    const size_t total = size_t(steps) * k;
    ids.assign(total, -1);
    unary.assign(total, -std::numeric_limits<float>::infinity());
    if (total == 0u) return true;
    thread_local std::vector<DraftCand> merged;
    if (merged.capacity() < parts.size() * k) merged.reserve(parts.size() * k);
    for (uint32_t s = 0u; s < steps; ++s) {
        const size_t take    = merge_topk_row(parts, row_offset + s, k, head, merged);
        const size_t row_off = size_t(s) * k;
        for (size_t i = 0u; i < take; ++i) {
            ids[row_off + i]   = merged[i].id;
            unary[row_off + i] = merged[i].val;
        }
    }
    return true;
}

// Row `row` of every rank (its candidates up to the first empty one, ids made global) into `work`, one segment a rank.
inline void load_wide_row(const DraftParts& parts, uint32_t row, uint32_t k, std::vector<drafts::TopCand>& work,
                          std::vector<drafts::Segment>& segs) {
    work.clear();
    segs.clear();
    size_t base = 0u;
    for (const RankDraftTop& p : parts) {
        const DraftCand* src   = p.rows.data() + size_t(row) * k;
        const uint32_t   first = uint32_t(work.size());
        for (uint32_t j = 0u; j < k && src[j].id >= 0; ++j) {
            work.push_back(drafts::TopCand{src[j].val, static_cast<int32_t>(base) + src[j].id});
        }
        segs.push_back(drafts::Segment{first, uint32_t(work.size()) - first});
        base += p.shard_elems;
    }
}

// One greedy step into `out` as sample_markov_walk_candidates writes it (point mass q, p1, p2, the second choice, the
// cumulative probability); false when the confidence gate stops the walk before it.
inline bool push_greedy_step(const drafts::WalkPolicy& cfg, uint32_t s, const drafts::Pick& pk, double& p_cum,
                             drafts::MarkovWalkResult& out) {
    const bool   sane     = pk.denom > 0.0 && std::isfinite(pk.denom);
    const float  p1       = sane ? static_cast<float>(1.0 / pk.denom) : 1.0f;
    const float  p2       = sane && pk.id2 >= 0 ? static_cast<float>(std::exp(double(pk.z2) - double(pk.z1)) / pk.denom)
                                                : 0.0f;
    const double next_cum = p_cum * static_cast<double>(p1);
    if (cfg.conf_gate && s >= 1u && next_cum < static_cast<double>(cfg.conf_min_p)) {
        out.stopped_on_confidence = true;
        return false;
    }
    p_cum = next_cum;
    ::banz::spec::SparseDist q;
    q.ids.push_back(pk.id1);
    q.probs.push_back(1.0);
    out.tokens.push_back(pk.id1);
    out.q_rows.push_back(std::move(q));
    out.step_p1.push_back(p1);
    out.step_p2.push_back(p2);
    out.step_top2_ids.push_back(pk.id2);
    out.cum_probs.push_back(static_cast<float>(p_cum));
    return true;
}

// The greedy walk over the ranks' top k rows when k is above `head` (each row a max heap by core drafts `worse`, as the
// wide top select leaves it): each step visits the ranks' heaps in global unary order by core drafts lazy_pick, at
// most k of them, the best `head` scored as the plain walk scores them and after them only what the pair bound lets
// reach the second best. Guesses, second choices and scores equal the plain walk over the merged top k; p1 and the
// cumulative probabilities count the scored candidates. No confidence rows and no end token.
inline bool wide_walk_rows(const drafts::WalkPolicy& cfg, const ::banz::spec::PairTables& pairs,
                           const drafts::PairMax& bound, const DraftParts& parts, uint32_t row_offset, uint32_t depth,
                           size_t vocab, uint32_t k, uint32_t head, int32_t anchor, drafts::MarkovWalkResult& out,
                           std::string& err) {
    out                  = drafts::MarkovWalkResult{};
    const uint32_t steps = std::min(depth, cfg.block_size);
    if (!draft_parts_ok(parts, row_offset, steps, vocab, k, err)) return false;
    if (steps == 0u || k == 0u || !pairs.ready()) return true;
    const drafts::detail::DotF32Fn dot =
        pairs.rank >= 16u ? drafts::detail::select_dot_f32() : &drafts::detail::dot_f32_scalar;
    thread_local std::vector<drafts::TopCand> work;
    thread_local std::vector<drafts::Segment> segs;
    int32_t prev  = anchor;
    double  p_cum = 1.0;
    for (uint32_t s = 0u; s < steps; ++s) {
        load_wide_row(parts, row_offset + s, k, work, segs);
        const drafts::Pick pk = drafts::lazy_pick(pairs, bound, dot, work, segs, k, head, prev);
        if (pk.id1 < 0 || !push_greedy_step(cfg, s, pk, p_cum, out)) break;
        prev = pk.id1;
    }
    return true;
}

// A drafter's walk settings of one start: the pair tables, their bound (the wide walk's), the vocabulary, the width of
// the ranks' lists and how many of them a plain walk scores.
struct WalkTables {
    const ::banz::spec::PairTables& pairs;
    const drafts::PairMax&          bound;
    size_t                          vocab;
    uint32_t                        width, head;
};

// The walk of one chat whose draft rows start at `row_offset`: greedy above `head` the wide walk; else the plain walk
// over the merged rows (drawn ones above `head` over the first `head` of each row).
inline bool walk_draft_rows(const drafts::WalkPolicy& cfg, const WalkTables& t, const DraftParts& parts,
                            uint32_t row_offset, uint32_t depth, int32_t anchor, const ::banz::spec::SampleShape& shape,
                            ::banz::spec::DrawKey key, uint64_t base_pos, drafts::MarkovWalkResult& out,
                            std::string& err) {
    if (t.width > t.head && shape.greedy()) {
        return wide_walk_rows(cfg, t.pairs, t.bound, parts, row_offset, depth, t.vocab, t.width, t.head, anchor, out,
                              err);
    }
    thread_local std::vector<int32_t> ids, head_ids;
    thread_local std::vector<float>   unary, head_unary;
    if (!merge_draft_rows(parts, row_offset, depth, t.vocab, t.width, t.head, ids, unary, err)) return false;
    if (t.width <= t.head) {
        out = drafts::sample_markov_walk_candidates(cfg, t.pairs, ids.data(), unary.data(), t.width, depth, anchor,
                                                    shape, key, base_pos);
        return true;
    }
    head_ids.resize(size_t(depth) * t.head);
    head_unary.resize(head_ids.size());
    for (uint32_t s = 0u; s < depth; ++s) {
        const auto from = std::ptrdiff_t(size_t(s) * t.width), to = std::ptrdiff_t(size_t(s) * t.head);
        std::copy_n(ids.begin() + from, t.head, head_ids.begin() + to);
        std::copy_n(unary.begin() + from, t.head, head_unary.begin() + to);
    }
    out = drafts::sample_markov_walk_candidates(cfg, t.pairs, head_ids.data(), head_unary.data(), t.head, depth, anchor,
                                                shape, key, base_pos);
    return true;
}

}  // namespace banz::core::session
