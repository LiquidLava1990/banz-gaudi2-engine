// Cross-chat suffix drafts (gap sweep G05, technique of SuffixDecoding, arXiv 2411.04975, clean room): a guesser with
// no weights. Every written token of every chat extends a bounded suffix trie (paths up to `max_depth` tokens, counts
// on nodes), so a chat repeating code, JSON or a tool call that any chat wrote before finds the continuation. A draft
// follows the longest suffix of the chat's own tail that the trie holds, then the children; its length stops where the
// path score (product of child shares) drops under `min_score`. Proposals feed `verify_chain` (spec_verify.hpp) like
// any guesser: greedy proposals are point mass (no q rows), sampled proposals draw each guess from the child shares
// and return those shares as q rows, so the verify stays lossless. When the trie passes `max_nodes` it starts empty.
#pragma once

#include "banz/core/drafts/spec_verify.hpp"

#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace banz::spec {

struct SuffixConfig {
    uint32_t max_depth = 24u;      // longest stored path (match plus draft)
    uint32_t min_match = 2u;       // shortest tail match that may draft
    uint32_t max_match = 0u;       // longest tail match tried; 0: max_depth - 1, which can leave 1 guess of room
    uint32_t max_draft = 7u;       // most guesses per proposal
    double   min_score = 0.1;      // stop when the path score falls under this
    uint32_t max_nodes = 1u << 20; // trie bound; passing it starts the trie over
    // Finds a child by a hash of (node, token) instead of walking the node's child list (BANZ_CORE_SUFFIX_INDEX=1).
    // The root holds every distinct token seen, so the walk costs about 0.5 s of host time a 40K prompt; the list
    // stays for the shares' order, so the trie and every proposal are the same. Off: today's walk, no extra memory.
    bool     child_index = false;
};

// BANZ_CORE_SUFFIX_INDEX: "1" turns the child index on; unset, "0" or any other value leaves it off.
bool suffix_child_index_from_env() noexcept;
// BANZ_CORE_SUFFIX_BEHIND: "1" lets the serve loop fill the trie behind its launches; anything else leaves it off.
bool suffix_behind_from_env() noexcept;

struct SuffixProposal {
    std::vector<int32_t>    drafts;
    std::vector<SparseDist> q_rows;        // empty for greedy proposals (point mass)
    double                  expected_kept = 0.0; // sum of path scores: the guesses expected to be kept
};

class SuffixDrafter {
public:
    explicit SuffixDrafter(SuffixConfig cfg = {});

    // Chat `chat` wrote `tokens` (prompt or reply, in order); extends the trie with every suffix ending at them.
    void observe(uint64_t chat, std::span<const int32_t> tokens);
    // Chat `chat` ended; drops its open suffixes (the trie keeps what it wrote).
    void forget(uint64_t chat);
    // Guesses after `tail` (the chat's recent tokens, oldest first). `key` null: greedy (most counted child, point
    // mass); otherwise each guess is drawn from the child shares at `position + j` on the draft stream.
    SuffixProposal propose(std::span<const int32_t> tail, const DrawKey* key, uint64_t position) const;

    size_t node_count() const noexcept { return nodes_.size(); }
    // A hash over every node (token, count, links, depth) in id order: equal tries give equal digests (tests).
    uint64_t trie_digest() const noexcept;

private:
    struct Node {
        int32_t  tok         = -1;
        uint32_t count       = 0u;
        uint32_t first_child = 0u; // 0: none (node 0 is the root)
        uint32_t next        = 0u;
        uint32_t depth       = 0u;
    };

    uint32_t child(uint32_t node, int32_t tok) const noexcept;
    uint32_t child_or_add(uint32_t node, int32_t tok);
    uint32_t match_tail(std::span<const int32_t> tail) const noexcept;
    void     child_shares(uint32_t node, SparseDist& out) const;
    void     reset();
    uint32_t index_find(uint32_t node, int32_t tok) const noexcept;
    void     index_put(uint32_t node, uint32_t child);
    void     index_grow();

    SuffixConfig cfg_;
    std::vector<Node> nodes_;
    // Child index (cfg_.child_index only): open addressing slots of child ids (0 empty; the root is no child) and
    // each node's parent, so a slot is checked without a stored key.
    std::vector<uint32_t> index_;
    std::vector<uint32_t> parents_;
    size_t                index_used_ = 0u;
    std::unordered_map<uint64_t, std::vector<uint32_t>> open_; // per chat: nodes of its suffixes still growing
};

} // namespace banz::spec
