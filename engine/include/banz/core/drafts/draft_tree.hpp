// SPDX-License-Identifier: Apache-2.0
// The draft tree and the verify of drafts, the same for every model: the greedy verify of a chain of drafts against the
// target's rows (or its pre reduced argmax tokens), the tree of draft candidates the decode kernels read (nodes, masks,
// tree words), the greedy and the lossless sampled verify of a tree, and the KV row moves a kept branch needs. A
// model's drafter builds the chains and trees; the serve loop's accept (banz/core/serve/spec_decoder.hpp) verifies them.
// Host logic only.
#pragma once

#include "banz/core/attention/row_meta.hpp"
#include "banz/core/drafts/draft_policy.hpp"
#include "banz/core/drafts/spec_verify.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace banz::core::drafts {

namespace detail {

// Greedy argmax over finite entries, lowest index on ties; -1 when no entry is finite.
// Matches banz::spec::shape_dist with SampleShape{temperature = 0}.
inline int32_t greedy_argmax_row(std::span<const float> row) noexcept {
    int32_t best_id  = -1;
    float   best_val = -std::numeric_limits<float>::infinity();
    for (size_t i = 0u; i < row.size(); ++i) {
        const float v = row[i];
        if (!std::isfinite(v)) continue;
        if (best_id < 0 || v > best_val) {
            best_val = v;
            best_id  = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

// Residual renormalization after removing token `drop_tok` (used by lossless multi-child tree verification).
inline void residual_drop_token(::banz::spec::SparseDist& d, int32_t drop_tok) noexcept {
    double keep_sum = 0.0;
    for (size_t i = 0u; i < d.ids.size() && i < d.probs.size(); ++i) {
        if (d.ids[i] == drop_tok) {
            d.probs[i] = 0.0;
        } else if (d.probs[i] > 0.0) {
            keep_sum += d.probs[i];
        }
    }
    if (keep_sum > 0.0) {
        const double inv = 1.0 / keep_sum;
        for (double& p : d.probs) p *= inv;
    } else {
        d.clear();
    }
}

inline void residual_sub_dist(const ::banz::spec::SparseDist& p, const ::banz::spec::SparseDist& q, ::banz::spec::SparseDist& out) {
    out.clear();
    double sum = 0.0;
    out.ids.reserve(p.ids.size());
    out.probs.reserve(p.probs.size());
    for (size_t i = 0u; i < p.ids.size() && i < p.probs.size(); ++i) {
        const double rem = p.probs[i] - q.prob_of(p.ids[i]);
        if (rem > 0.0) {
            out.ids.push_back(p.ids[i]);
            out.probs.push_back(rem);
            sum += rem;
        }
    }
    if (sum > 0.0) {
        const double inv = 1.0 / sum;
        for (double& v : out.probs) v *= inv;
    } else {
        out.clear();
    }
}

}  // namespace detail

// Result of verifying `depth` draft tokens against `1 + depth` target rows:
//   accepted_tokens: the kept draft tokens draft[0..num_accepted - 1]
//   num_accepted:    count of kept draft tokens (0..depth)
//   bonus_token:     target token at row num_accepted (correction on rejection, extra on full accept; -1 if invalid)
//   rollback_count:  rejected draft tokens (depth - num_accepted)
// The full committed token sequence for the step is `accepted_tokens` followed by `bonus_token` (when >= 0).
struct VerifyResult {
    std::vector<int32_t> accepted_tokens;
    uint32_t             num_accepted   = 0u;
    int32_t              bonus_token    = -1;
    uint32_t             rollback_count = 0u;
};

// Verifies `draft_tokens` (length depth) against `target_logits` of shape [1 + depth][vocab_size] under greedy target
// selection, wrapping banz::spec::verify_chain. Empty `draft_q_rows` selects deterministic one-hot draft rows.
inline VerifyResult verify_draft_greedy(std::span<const int32_t> draft_tokens, std::span<const float> target_logits,
                                        uint32_t vocab_size, std::span<const ::banz::spec::SparseDist> draft_q_rows = {},
                                        ::banz::spec::DrawKey key = {}, uint64_t base_pos = 0u) {
    VerifyResult out{};
    const size_t depth = draft_tokens.size();
    const size_t rows  = depth + 1u;
    if (vocab_size == 0u || target_logits.size() < rows * static_cast<size_t>(vocab_size)) return out;
    if (!draft_q_rows.empty() && draft_q_rows.size() != depth) return out;

    const ::banz::spec::SampleShape       greedy_shape{};
    std::vector<::banz::spec::SparseDist> p_rows(rows);
    for (size_t r = 0u; r < rows; ++r) {
        const std::span<const float> row(target_logits.data() + r * static_cast<size_t>(vocab_size), vocab_size);
        const int32_t                best_id = detail::greedy_argmax_row(row);
        if (best_id < 0) continue;
        const std::array<int32_t, 1> id_arr{best_id};
        const std::array<float, 1>   logit_arr{row[static_cast<size_t>(best_id)]};
        ::banz::spec::shape_dist(id_arr, logit_arr, greedy_shape, p_rows[r]);
    }

    const ::banz::spec::ChainResult res = ::banz::spec::verify_chain(p_rows, draft_q_rows, draft_tokens, key, base_pos);
    out.num_accepted            = res.kept;
    out.bonus_token             = res.next;
    out.rollback_count          = static_cast<uint32_t>(depth) - res.kept;
    out.accepted_tokens.assign(draft_tokens.begin(), draft_tokens.begin() + static_cast<ptrdiff_t>(res.kept));
    return out;
}

// Zero-copy overload operating directly on per-row logit vectors starting at `first_row`.
inline VerifyResult verify_draft_greedy_rows(std::span<const int32_t> draft_tokens,
                                             const std::vector<std::vector<float>>& logits,
                                             size_t first_row,
                                             uint32_t vocab_size) {
    VerifyResult out{};
    const size_t depth = draft_tokens.size();
    const size_t rows  = depth + 1u;
    if (vocab_size == 0u || first_row + rows > logits.size()) return out;

    const ::banz::spec::SampleShape       greedy_shape{};
    std::vector<::banz::spec::SparseDist> p_rows(rows);
    for (size_t r = 0u; r < rows; ++r) {
        const std::vector<float>& row_vec = logits[first_row + r];
        if (row_vec.size() != vocab_size) return out;
        const std::span<const float> row(row_vec.data(), vocab_size);
        const int32_t                best_id = detail::greedy_argmax_row(row);
        if (best_id < 0) continue;
        const std::array<int32_t, 1> id_arr{best_id};
        const std::array<float, 1>   logit_arr{row[static_cast<size_t>(best_id)]};
        ::banz::spec::shape_dist(id_arr, logit_arr, greedy_shape, p_rows[r]);
    }

    const ::banz::spec::ChainResult res = ::banz::spec::verify_chain(p_rows, {}, draft_tokens, {}, 0u);
    out.num_accepted            = res.kept;
    out.bonus_token             = res.next;
    out.rollback_count          = static_cast<uint32_t>(depth) - res.kept;
    out.accepted_tokens.assign(draft_tokens.begin(), draft_tokens.begin() + static_cast<ptrdiff_t>(res.kept));
    return out;
}

// ---- Confidence-Guided Speculative Tree Drafting (the policy's tree_enabled) ----

enum class TreeSplitKind : uint8_t {
    Linear = 0u, // High confidence: single linear chain (fits in b=6)
    Depth0,      // Split at root (depth 0): fits in b=6 or b=8
    Depth1,      // Split after node 1 (depth 1): fits in b=6 or b=8
    Priority,    // Multi-split best-first probability-priority DAG tree (up to 16 nodes: b=12 / b=16)
};

struct TreeNode {
    int32_t  token     = -1;  // token ID fed at this verify row (node 0 == anchor)
    int32_t  parent    = -1;  // parent node index (-1 for root node 0)
    uint32_t depth     = 0u;  // logical tree depth (0 for root, 1..5 for drafts)
    uint16_t tree_mask = 0u;  // bit j == 1 iff node j is an ancestor of this node or j == this node (j in 0..15)
};

// The tree word of a node, word 2 of its row meta (core row_meta.hpp: the decode kernels' rule).
inline constexpr uint32_t pack_tree_meta(uint32_t node_idx, uint16_t mask16) noexcept {
    return ::banz::core::pack_tree_word(node_idx, mask16);
}

struct DraftTree {
    TreeSplitKind                 kind = TreeSplitKind::Linear;
    std::vector<TreeNode>         nodes;       // nodes[0] is root anchor; size <= kMaxTreeNodes (16)
    std::vector<::banz::spec::SparseDist> q_rows;      // aligned with `nodes` (q_rows[0] empty)
    std::vector<uint32_t>         meta_words;  // packed seq_meta[2] word per node
    float                         root_p1 = 0.0f;
    float                         root_p2 = 0.0f;
    float                         d1_p1   = 0.0f;
    float                         d1_p2   = 0.0f;

    bool     branched() const noexcept { return kind != TreeSplitKind::Linear && nodes.size() > 1u; }
    uint32_t num_nodes() const noexcept { return static_cast<uint32_t>(nodes.size()); }
    uint32_t num_drafts() const noexcept { return nodes.size() > 1u ? static_cast<uint32_t>(nodes.size() - 1u) : 0u; }
};

// Recomputes exact 16-bit ancestor masks (bit j == 1 iff j is an ancestor of r or j == r) and packed seq_meta[2] words.
inline void compute_tree_masks(DraftTree& tree) {
    const size_t n = std::min<size_t>(tree.nodes.size(), kMaxTreeNodes);
    tree.meta_words.assign(n, 0u);
    for (size_t r = 0u; r < n; ++r) {
        uint16_t mask = 0u;
        int32_t  cur  = static_cast<int32_t>(r);
        for (uint32_t guard = 0u; cur >= 0 && static_cast<size_t>(cur) < n && guard < kMaxTreeNodes; ++guard) {
            mask = static_cast<uint16_t>(mask | static_cast<uint16_t>(1u << static_cast<uint32_t>(cur)));
            cur  = tree.nodes[static_cast<size_t>(cur)].parent;
        }
        tree.nodes[r].tree_mask = mask;
        tree.meta_words[r]      = pack_tree_meta(static_cast<uint32_t>(r), mask);
    }
}

// Minimal physical KV row compaction move when a non-contiguous tree branch (e.g. Branch B) wins:
// copies KV (and hidden tap) from physical slot `P + src_node` into contiguous slot `P + dst_slot`.
// Invariant: `dst_slot < src_node` and `dst_slot` strictly increases, so in-place sequential copies are safe.
struct KvCompactMove {
    uint32_t src_node = 0u;
    uint32_t dst_slot = 0u;
};

struct TreeVerifyResult {
    std::vector<int32_t>       accepted_tokens;
    std::vector<uint32_t>      win_nodes;
    std::vector<KvCompactMove> kv_copies;
    uint32_t                   num_accepted   = 0u;
    int32_t                    bonus_token    = -1;
    uint32_t                   rollback_count = 0u;
    bool                       needs_kv_copy  = false;
};

inline void finalize_tree_kv_copies(const DraftTree& tree, TreeVerifyResult& out) {
    out.num_accepted   = static_cast<uint32_t>(out.accepted_tokens.size());
    out.rollback_count = tree.num_drafts() >= out.num_accepted ? (tree.num_drafts() - out.num_accepted) : 0u;
    out.kv_copies.clear();
    out.needs_kv_copy = false;
    for (uint32_t dst = 0u; dst < out.win_nodes.size(); ++dst) {
        if (out.win_nodes[dst] != dst) {
            out.kv_copies.push_back(KvCompactMove{out.win_nodes[dst], dst});
            out.needs_kv_copy = true;
        }
    }
}

// Greedy tree verification against pre-reduced argmax tokens (length >= tree.num_nodes()).
inline TreeVerifyResult verify_draft_tree_greedy_tokens(const DraftTree& tree,
                                                        std::span<const int32_t> target_tokens) {
    TreeVerifyResult out{};
    const size_t     n = tree.nodes.size();
    if (n == 0u || target_tokens.size() < n) return out;
    uint32_t cur = 0u;
    out.win_nodes.push_back(0u);
    for (uint32_t guard = 0u; guard < n; ++guard) {
        const int32_t tok = target_tokens[cur];
        if (tok < 0) {
            out.bonus_token = -1;
            return out;
        }
        int32_t matched_child = -1;
        for (size_t c = cur + 1u; c < n; ++c) {
            if (tree.nodes[c].parent == static_cast<int32_t>(cur) && tree.nodes[c].token == tok) {
                matched_child = static_cast<int32_t>(c);
                break;
            }
        }
        if (matched_child < 0) {
            out.bonus_token = tok;
            break;
        }
        out.accepted_tokens.push_back(tok);
        cur = static_cast<uint32_t>(matched_child);
        out.win_nodes.push_back(cur);
    }
    finalize_tree_kv_copies(tree, out);
    return out;
}

// Greedy tree verification directly against per-row logit vectors starting at `first_row`.
inline TreeVerifyResult verify_draft_tree_greedy_rows(const DraftTree& tree,
                                                      const std::vector<std::vector<float>>& logits,
                                                      size_t first_row, uint32_t vocab_size) {
    TreeVerifyResult out{};
    const size_t     n = tree.nodes.size();
    if (n == 0u || vocab_size == 0u || first_row + n > logits.size()) return out;
    std::vector<int32_t> argmax_ids(n, -1);
    for (size_t r = 0u; r < n; ++r) {
        const std::vector<float>& row_vec = logits[first_row + r];
        if (row_vec.size() != vocab_size) return out;
        argmax_ids[r] = detail::greedy_argmax_row(std::span<const float>(row_vec.data(), vocab_size));
    }
    return verify_draft_tree_greedy_tokens(tree, argmax_ids);
}

// Lossless residual-sampling tree verification for temperature > 0 (reduces identically to greedy when `p_rows`
// are one-hot). Walks from root node 0, testing children in order with exact residual renormalization.
inline TreeVerifyResult verify_draft_tree_sampled(const DraftTree& tree,
                                                  std::span<const ::banz::spec::SparseDist> p_rows,
                                                  ::banz::spec::DrawKey key, uint64_t base_pos) {
    TreeVerifyResult out{};
    const size_t     n = tree.nodes.size();
    if (n == 0u || p_rows.size() < n) return out;
    uint32_t cur = 0u;
    out.win_nodes.push_back(0u);
    for (uint32_t depth = 0u; depth < n; ++depth) {
        const ::banz::spec::SparseDist& p = p_rows[cur];
        if (p.ids.empty()) {
            out.bonus_token = -1;
            return out;
        }
        std::array<uint32_t, kMaxTreeNodes> children{};
        uint32_t                            n_ch = 0u;
        for (size_t c = cur + 1u; c < n && n_ch < kMaxTreeNodes; ++c) {
            if (tree.nodes[c].parent == static_cast<int32_t>(cur)) {
                children[n_ch++] = static_cast<uint32_t>(c);
            }
        }
        const ::banz::spec::UniformPair u = ::banz::spec::lane_uniforms(key, base_pos + depth, ::banz::spec::DrawStream::kVerify);
        if (n_ch == 0u) {
            out.bonus_token = ::banz::spec::draw_from(p, u.a);
            break;
        }
        if (n_ch == 1u) {
            const uint32_t          c  = children[0];
            const int32_t           x  = tree.nodes[c].token;
            const bool              hq = (c < tree.q_rows.size() && !tree.q_rows[c].ids.empty());
            const double            qx = hq ? tree.q_rows[c].prob_of(x) : 1.0;
            const double            px = p.prob_of(x);
            const double            al = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
            if (u.a < al) {
                out.accepted_tokens.push_back(x);
                cur = c;
                out.win_nodes.push_back(cur);
                continue;
            }
            ::banz::spec::SparseDist rem;
            if (hq) {
                detail::residual_sub_dist(p, tree.q_rows[c], rem);
            } else {
                rem = p;
                detail::residual_drop_token(rem, x);
            }
            out.bonus_token = ::banz::spec::draw_from(rem.ids.empty() ? p : rem, u.b);
            break;
        }
        // Multi-child split (2 distinct candidate children): sequential residual test preserves exact target law p.
        ::banz::spec::SparseDist p_rem    = p;
        int32_t          accepted = -1;
        for (uint32_t ci = 0u; ci < n_ch; ++ci) {
            const uint32_t c  = children[ci];
            const int32_t  x  = tree.nodes[c].token;
            const double   px = p_rem.prob_of(x);
            const double   ui =
                (ci == 0u)
                    ? u.a
                    : (ci == 1u ? u.b
                                : ::banz::spec::lane_uniforms(key,
                                                      (1ULL << 62u) | ((base_pos + depth) << 4u) |
                                                          static_cast<uint64_t>(ci),
                                                      ::banz::spec::DrawStream::kVerify)
                                      .a);
            if (px > 0.0 && ui < px) {
                accepted = static_cast<int32_t>(c);
                break;
            }
            detail::residual_drop_token(p_rem, x);
        }
        if (accepted >= 0) {
            cur = static_cast<uint32_t>(accepted);
            out.accepted_tokens.push_back(tree.nodes[cur].token);
            out.win_nodes.push_back(cur);
            continue;
        }
        const double u_bonus =
            ::banz::spec::lane_uniforms(key,
                                (1ULL << 62u) | ((base_pos + depth) << 4u) | static_cast<uint64_t>(n_ch),
                                ::banz::spec::DrawStream::kVerify)
                .a;
        out.bonus_token = ::banz::spec::draw_from(p_rem.ids.empty() ? p : p_rem, u_bonus);
        break;
    }
    finalize_tree_kv_copies(tree, out);
    return out;
}

}  // namespace banz::core::drafts
