// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace banz::core::drafts::direct_chain {

using Token = std::int32_t;
inline constexpr unsigned capacity = 16;
inline constexpr char switch_name[] = "BANZ_CORE_DIRECT_CHAIN_TREE";

// Default 0, only literal 1 opts in.
inline bool enabled(const char* value) noexcept {
    return value && value[0] == '1' && value[1] == '\0';
}
// Captured once per process on first use (session creation), never re-read per step:
// every Options built later sees the same answer and no step calls getenv.
inline bool enabled() noexcept {
    static const bool on = enabled(std::getenv(switch_name));
    return on;
}

struct Node {
    Token token;
    int parent;
};
enum class Shape { linear, shared_1_2_2, split_3_2, split_4_3 };

class Tree {
    std::array<Node, capacity> nodes_{};
    std::array<std::uint16_t, capacity> masks_{};
    std::array<unsigned, capacity> depths_{};
    unsigned count_ = 0;
    bool branched_ = false;
    Tree() = default;

public:
    unsigned size() const noexcept { return count_; }
    bool branched() const noexcept { return branched_; }
    Node operator[](unsigned i) const noexcept { return nodes_[i]; }
    unsigned depth(unsigned i) const noexcept { return depths_[i]; }
    std::uint16_t mask(unsigned i) const noexcept { return masks_[i]; }

    // Parent before child, inclusive ancestry. Never trust imported masks.
    static std::optional<Tree> build(std::span<const Node> nodes,
                                     std::span<const std::uint16_t> masks = {}) noexcept {
        if (nodes.empty() || nodes.size() > capacity || nodes[0].parent != -1 ||
            (!masks.empty() && masks.size() != nodes.size())) return {};
        Tree t;
        for (unsigned i = 0; i < nodes.size(); ++i) {
            const auto [token, p] = nodes[i];
            if (token < 0 || (i && (p < 0 || p >= static_cast<int>(i)))) return {};
            for (unsigned j = 1; j < i; ++j) {
                if (nodes[j].parent != p) continue;
                if (nodes[j].token == token) return {};
                t.branched_ = true;
            }
            t.nodes_[i] = nodes[i];
            t.depths_[i] = i ? t.depths_[p] + 1 : 0;
            t.masks_[i] = static_cast<std::uint16_t>((1u << i) | (i ? t.masks_[p] : 0u));
            if (!masks.empty() && masks[i] != t.masks_[i]) return {};
            ++t.count_;
        }
        return t;
    }

    // Tokens include the anchor, then the shared prefix and each arm in order.
    static std::optional<Tree> make(Shape shape, std::span<const Token> tokens) noexcept {
        if (tokens.empty() || tokens.size() > capacity) return {};
        std::array<Node, capacity> n{};
        for (unsigned i = 0; i < tokens.size(); ++i)
            n[i] = {tokens[i], static_cast<int>(i) - 1};
        switch (shape) {
        case Shape::linear: break;
        case Shape::shared_1_2_2:
            if (tokens.size() != 6) return {};
            n[4].parent = 1;
            break;
        case Shape::split_3_2:
            if (tokens.size() != 6) return {};
            n[4].parent = 0;
            break;
        case Shape::split_4_3:
            if (tokens.size() != 8) return {};
            n[5].parent = 0;
            break;
        default: return {};
        }
        return build({n.data(), tokens.size()});
    }
};

// Dense token order, finite entries only, smallest token wins an exact tie.
inline Token greedy(std::span<const float> logits) noexcept {
    if (logits.size() > static_cast<unsigned>(std::numeric_limits<Token>::max())) return -1;
    Token best = -1;
    for (unsigned i = 0; i < logits.size(); ++i)
        if (std::isfinite(logits[i]) && (best < 0 || logits[i] > logits[best]))
            best = static_cast<Token>(i);
    return best;
}

struct Options {
    std::int32_t start;       // next logical input position, including the anchor
    unsigned block_size;      // raw positions in a storage block
    unsigned compress_ratio;  // 1 for an uncompressed stream
    Token eos = -1;           // -1 disables the stop
    bool allow_branches = enabled();
    // The walk keeps a node only when it equals the target's argmax (want_greedy), which is
    // exact for greedy decoding only. A sampled request (temperature > 0) would get greedy
    // tokens instead of its distribution, so run() refuses it: Status::disabled, live untouched.
    bool sampled = false;
};

struct Row {
    unsigned node;
    Token token;
    std::uint16_t mask;
    std::int32_t position;    // both rotation and private sequence position
    unsigned block_begin;     // aligned logical base, never the node ordinal
    unsigned group_begin;
    bool closes_group;
    bool terminal;
};

enum class Status { pending, committed, disabled, invalid, aborted, no_target };
struct Result {
    Status status = Status::pending;
    // Compaction map: source node kept[j] occupies logical start+j, including
    // the anchor. Emit tokens of kept[1..count), then bonus if present.
    std::array<unsigned, capacity> kept{};
    unsigned count = 0;
    Token bonus = -1;         // correction or extra token, no input KV yet
    bool stopped = false;
};

// Caller holds the slot exclusively through publication. State is an owning
// snapshot (prefer a small COW handle). fork(const State&) -> optional<State>
// must isolate ALL writes, including the inherited partial group, aligned
// blocks, tail ring, index, taps and history. No shared mutable device pages.
// append(State&, Row, Token&) applies one exact serial target transition in
// that private view and fences its writes. False aborts. No next token is
// needed on EOS. No speculative callback may change live state or emit text.
// ready(const State&, const Result&) fences and votes across ranks before
// publication. On false or exception private resources retire via RAII.
// Swapping in the winner promotes already contiguous logical rows, including
// whole private compressor state. Never scatter window rows into a live pool.
template<class State, class Fork, class Append, class Ready>
[[nodiscard]] Result run(const Tree& tree, Options o, State& live,
                         Fork&& fork, Append&& append, Ready&& ready) {
    static_assert(std::is_nothrow_swappable_v<State>);
    if (o.sampled || (tree.branched() && !o.allow_branches)) return {Status::disabled};
    if (o.start < 0 || !o.block_size || !o.compress_ratio || o.eos < -1)
        return {Status::invalid};
    for (unsigned i = 0; i < tree.size(); ++i)
        if (tree.depth(i) > static_cast<unsigned>(std::numeric_limits<std::int32_t>::max() - o.start))
            return {Status::invalid};

    std::array<std::optional<State>, capacity> views{};
    std::array<Token, capacity> next{};
    for (unsigned i = 0; i < tree.size(); ++i) {
        const auto [token, p] = tree[i];
        if (i && (!views[p] || tree[p].token == o.eos)) continue;
        const State& parent = i ? *views[p] : live;
        auto child = fork(parent);
        if (!child) return {Status::aborted};
        const unsigned q = static_cast<unsigned>(o.start) + tree.depth(i);
        const Row row{i, token, tree.mask(i), static_cast<std::int32_t>(q),
                      q - q % o.block_size, q - q % o.compress_ratio,
                      q % o.compress_ratio == o.compress_ratio - 1, token == o.eos};
        next[i] = -1;
        if (!append(*child, row, next[i])) return {Status::aborted};
        views[i].emplace(std::move(*child));
    }

    Result result;
    unsigned cur = 0;
    for (;;) {
        result.kept[result.count++] = cur;
        if (tree[cur].token == o.eos) {
            result.stopped = true;
            break;
        }
        if (next[cur] < 0) return {Status::no_target};
        unsigned child = cur + 1;
        while (child < tree.size() &&
               (tree[child].parent != static_cast<int>(cur) || tree[child].token != next[cur]))
            ++child;
        if (child == tree.size()) {
            result.bonus = next[cur];
            result.stopped = result.bonus == o.eos;
            break;
        }
        cur = child;
    }
    if (!ready(std::as_const(*views[cur]), std::as_const(result))) return {Status::aborted};
    using std::swap;
    swap(live, *views[cur]);
    result.status = Status::committed;
    return result;
}

}  // namespace banz::core::drafts::direct_chain
