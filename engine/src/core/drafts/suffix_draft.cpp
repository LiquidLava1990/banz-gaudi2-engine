// Cross-chat suffix drafts; see engine/include/banz/core/drafts/suffix_draft.hpp.
#include "banz/core/drafts/suffix_draft.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace banz::spec {

namespace {

// Index of the largest share (lowest id on ties); `d` is not empty.
size_t top_share(const SparseDist& d) noexcept {
    size_t best = 0u;
    for (size_t i = 1u; i < d.ids.size(); ++i) {
        const bool more = d.probs[i] > d.probs[best];
        if (more || (d.probs[i] == d.probs[best] && d.ids[i] < d.ids[best])) best = i;
    }
    return best;
}

constexpr size_t kIndexStart = 1024u; // first slot count of the child index (a power of 2)

size_t index_slot(uint32_t node, int32_t tok, size_t mask) noexcept {
    const uint64_t key = (uint64_t(node) << 32) | uint32_t(tok);
    return size_t((key * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
}

} // namespace

bool suffix_child_index_from_env() noexcept {
    const char* raw = std::getenv("BANZ_CORE_SUFFIX_INDEX");
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

bool suffix_behind_from_env() noexcept {
    const char* raw = std::getenv("BANZ_CORE_SUFFIX_BEHIND");
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

SuffixDrafter::SuffixDrafter(SuffixConfig cfg) : cfg_(cfg) {
    cfg_.max_depth = std::max(cfg_.max_depth, 2u);
    cfg_.max_nodes = std::max(cfg_.max_nodes, cfg_.max_depth + 2u);
    reset();
}

void SuffixDrafter::reset() {
    nodes_.assign(1u, Node{});
    open_.clear();
    if (!cfg_.child_index) return;
    index_.assign(kIndexStart, 0u);
    parents_.assign(1u, 0u);
    index_used_ = 0u;
}

uint32_t SuffixDrafter::index_find(uint32_t node, int32_t tok) const noexcept {
    const size_t mask = index_.size() - 1u;
    for (size_t s = index_slot(node, tok, mask);; s = (s + 1u) & mask) {
        const uint32_t c = index_[s];
        if (c == 0u) return 0u;
        if (nodes_[c].tok == tok && parents_[c] == node) return c;
    }
}

void SuffixDrafter::index_put(uint32_t node, uint32_t child) {
    if ((index_used_ + 1u) * 2u > index_.size()) index_grow();
    const size_t mask = index_.size() - 1u;
    size_t       s    = index_slot(node, nodes_[child].tok, mask);
    while (index_[s] != 0u) s = (s + 1u) & mask;
    index_[s] = child;
    ++index_used_;
}

// Doubles the slots (load stays at most one half) and puts every child back.
void SuffixDrafter::index_grow() {
    std::vector<uint32_t> old(index_.size() * 2u, 0u);
    old.swap(index_);
    const size_t mask = index_.size() - 1u;
    for (const uint32_t c : old) {
        if (c == 0u) continue;
        size_t s = index_slot(parents_[c], nodes_[c].tok, mask);
        while (index_[s] != 0u) s = (s + 1u) & mask;
        index_[s] = c;
    }
}

uint64_t SuffixDrafter::trie_digest() const noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (const Node& n : nodes_) {
        for (const uint32_t w : {uint32_t(n.tok), n.count, n.first_child, n.next, n.depth}) {
            h = (h ^ w) * 0x100000001B3ULL;
        }
    }
    return h;
}

uint32_t SuffixDrafter::child(uint32_t node, int32_t tok) const noexcept {
    if (cfg_.child_index) return index_find(node, tok);
    for (uint32_t c = nodes_[node].first_child; c != 0u; c = nodes_[c].next) {
        if (nodes_[c].tok == tok) return c;
    }
    return 0u;
}

uint32_t SuffixDrafter::child_or_add(uint32_t node, int32_t tok) {
    const uint32_t found = child(node, tok);
    if (found != 0u) return found;
    Node n;
    n.tok = tok;
    n.next = nodes_[node].first_child;
    n.depth = nodes_[node].depth + 1u;
    nodes_.push_back(n);
    const auto id = static_cast<uint32_t>(nodes_.size() - 1u);
    nodes_[node].first_child = id;
    if (cfg_.child_index) {
        parents_.push_back(node);
        index_put(node, id);
    }
    return id;
}

void SuffixDrafter::observe(uint64_t chat, std::span<const int32_t> tokens) {
    std::vector<uint32_t> grown;
    for (int32_t tok : tokens) {
        if (nodes_.size() + cfg_.max_depth + 1u > cfg_.max_nodes) reset();
        std::vector<uint32_t>& open = open_[chat];
        open.push_back(0u); // the suffix that starts at this token
        grown.clear();
        for (uint32_t n : open) {
            if (nodes_[n].depth >= cfg_.max_depth) continue;
            const uint32_t c = child_or_add(n, tok);
            ++nodes_[c].count;
            grown.push_back(c);
        }
        open.swap(grown);
    }
}

void SuffixDrafter::forget(uint64_t chat) { open_.erase(chat); }

uint32_t SuffixDrafter::match_tail(std::span<const int32_t> tail) const noexcept {
    const size_t room    = cfg_.max_match > 0u ? std::min(cfg_.max_match, cfg_.max_depth - 1u) : cfg_.max_depth - 1u;
    const size_t longest = std::min<size_t>(tail.size(), room);
    for (size_t m = longest; m >= std::max<size_t>(cfg_.min_match, 1u); --m) {
        uint32_t node = 0u;
        for (size_t i = tail.size() - m; i < tail.size(); ++i) {
            node = child(node, tail[i]);
            if (node == 0u) break;
        }
        if (node != 0u && nodes_[node].first_child != 0u) return node;
    }
    return 0u;
}

void SuffixDrafter::child_shares(uint32_t node, SparseDist& out) const {
    out.clear();
    double total = 0.0;
    for (uint32_t c = nodes_[node].first_child; c != 0u; c = nodes_[c].next) total += nodes_[c].count;
    if (!(total > 0.0)) return;
    for (uint32_t c = nodes_[node].first_child; c != 0u; c = nodes_[c].next) {
        out.ids.push_back(nodes_[c].tok);
        out.probs.push_back(nodes_[c].count / total);
    }
}

// Whether to guess at a node is decided from the path so far and the node's largest share, never from the drawn
// token, so a sampled guess keeps exactly the law of its q row.
SuffixProposal SuffixDrafter::propose(std::span<const int32_t> tail, const DrawKey* key, uint64_t position) const {
    SuffixProposal out;
    uint32_t node = match_tail(tail);
    double score = 1.0;
    SparseDist q;
    for (uint32_t j = 0u; node != 0u && j < cfg_.max_draft && nodes_[node].depth < cfg_.max_depth; ++j) {
        child_shares(node, q);
        if (q.ids.empty() || score * q.probs[top_share(q)] < cfg_.min_score) break;
        const int32_t tok = key ? draw_from(q, lane_uniforms(*key, position + j, DrawStream::kDraft).a)
                                : q.ids[top_share(q)];
        score *= q.prob_of(tok);
        out.drafts.push_back(tok);
        out.expected_kept += score;
        if (key) out.q_rows.push_back(q);
        node = child(node, tok);
    }
    return out;
}

} // namespace banz::spec
