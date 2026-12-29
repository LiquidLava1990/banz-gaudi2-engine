// SPDX-License-Identifier: Apache-2.0
// The verify step of a block draft sidecar (dspine2_sidecar.hpp) on the direct chain (direct_chain_tree.hpp), any model.
// A block of `block_size` inputs [anchor, mask, .., mask] gives `gamma` drafts y0 .. y(gamma - 1); the target checks the
// linear chain [anchor, y0 .. y(gamma - 1)], gamma + 1 rows a chat (8 inputs, 8 drafts, 9 rows by default).
//
// Every row is one exact serial target step in a private view forked from its parent (direct_chain::run), so a row the
// target refuses never reaches live state: no compressed key group, block, window ring, index or tap of the live slot is
// written before the accept, whatever block border the chain crosses. That is what keeps the session step tree's border
// fault away (rejected branch rows pooled into compressed keys at a block border, mtp_runtime.hpp step_tree_refusal). The
// winner's view is swapped in whole, so the live rows after the step are exactly the anchor and the accepted drafts, the
// correction or bonus is carried once as the next anchor, and the rejected suffix leaves nothing to roll back.
//
// A chain is linear, so the branch switch (BANZ_CORE_DIRECT_CHAIN_TREE) is neither read nor needed: chain_options sets
// allow_branches false and verify_chain refuses any branched tree. Header only, no switch of its own.
#pragma once

#if __has_include("banz/core/drafts/direct_chain_tree.hpp")
#include "banz/core/drafts/direct_chain_tree.hpp"
#include "banz/core/drafts/dspine2_sidecar.hpp"
#else  // host tests: -I refs -I c_runtime
#include "direct_chain_tree.hpp"
#include "dspine2_sidecar.hpp"
#endif

#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace banz::core::drafts::spine_verify {

namespace dc = ::banz::core::drafts::direct_chain;
namespace sc = ::banz::core::drafts::sidecar;
using Token  = dc::Token;

static_assert(sc::kChainCapacity == dc::capacity, "the sidecar's chain capacity must be the direct chain's");

// The block a chat feeds the drafter: its anchor, then `mask` in every other slot (`block` slots, at most one chain).
inline std::array<Token, dc::capacity> block_inputs(Token anchor, Token mask, uint32_t block) noexcept {
    std::array<Token, dc::capacity> out{};
    out.fill(-1);
    for (uint32_t i = 0u; i < block && i < dc::capacity; ++i) out[i] = i == 0u ? anchor : mask;
    return out;
}

// Chain ids [anchor, y0 .. y(depth - 1)], cut before the first id outside [0, vocab): a short draft shortens the prefix.
// Empty when the anchor is outside the vocabulary or depth + 1 passes one chain.
struct ChainTokens {
    std::array<Token, dc::capacity> ids{};
    uint32_t                        size = 0u;
};
inline ChainTokens chain_tokens(Token anchor, std::span<const Token> drafts, uint32_t depth, Token vocab) noexcept {
    ChainTokens c;
    if (anchor < 0 || anchor >= vocab || depth + 1u > dc::capacity) return c;
    c.ids[c.size++] = anchor;
    for (uint32_t i = 0u; i < depth && i < drafts.size(); ++i) {
        if (drafts[i] < 0 || drafts[i] >= vocab) break;
        c.ids[c.size++] = drafts[i];
    }
    return c;
}

inline std::optional<dc::Tree> build_chain(Token anchor, std::span<const Token> drafts, uint32_t depth, Token vocab) noexcept {
    const ChainTokens c = chain_tokens(anchor, drafts, depth, vocab);
    if (c.size == 0u) return std::nullopt;
    return dc::Tree::make(dc::Shape::linear, std::span<const Token>(c.ids.data(), c.size));
}

// The run options of a chain: `start` is where the anchor is fed, `kv_block_rows` the storage block, `compress_ratio`
// the compressed key group (1 for none). Never reads the branch switch. The walk is greedy
// (argmax match): a sampled chat must set `sampled` on the result, and run() then refuses it.
inline dc::Options chain_options(int32_t start, uint32_t kv_block_rows, uint32_t compress_ratio, Token eos) noexcept {
    return dc::Options{start, kv_block_rows, compress_ratio, eos, false, false};
}

// A row of a linear chain: node i sees rows 0 .. i, inside one chain, at or after its block and group base.
inline bool row_in_chain(const dc::Row& row) noexcept {
    if (row.node >= dc::capacity || row.position < 0) return false;
    const auto pos = static_cast<uint32_t>(row.position);
    return row.mask == static_cast<uint16_t>((1u << (row.node + 1u)) - 1u) && row.block_begin <= pos && row.group_begin <= pos;
}

// What a verify step leaves. `kv_rows` counts the rows live from `start` on: the anchor and the accepted drafts.
struct Outcome {
    dc::Status                      status = dc::Status::pending;
    uint32_t                        accepted = 0u;       // drafts the target kept, 0 .. gamma
    uint32_t                        kv_rows  = 0u;       // accepted + 1 after a commit, 0 otherwise
    std::array<Token, dc::capacity> emitted{};           // the kept drafts, then the correction or bonus
    uint32_t                        emitted_count = 0u;
    Token                           next_anchor = -1;    // the correction or bonus, fed by the next step; -1 after a stop
    bool                            stopped = false;
};

inline Outcome summarize(const dc::Tree& tree, const dc::Result& r) noexcept {
    Outcome o;
    o.status = r.status;
    if (r.status != dc::Status::committed || r.count == 0u) return o;
    o.kv_rows  = r.count;
    o.accepted = r.count - 1u;
    for (uint32_t j = 1u; j < r.count; ++j) o.emitted[o.emitted_count++] = tree[r.kept[j]].token;
    if (r.bonus >= 0) o.emitted[o.emitted_count++] = r.bonus;
    o.stopped     = r.stopped;
    o.next_anchor = r.stopped ? -1 : r.bonus;
    return o;
}

// The chain through the target in private views. The port is the direct chain's: live(), fork(parent) ->
// optional<State>, append_direct(view, row, next) (one exact serial step, fenced; false aborts), ready(view, result)
// (fence and vote across ranks). On anything but committed, live state is untouched.
template <class State, class Port>
[[nodiscard]] Outcome verify_chain(const dc::Tree& tree, const dc::Options& opts, State& live, Port& port) {
    if (tree.branched() || tree.size() == 0u || tree.size() > dc::capacity) return Outcome{dc::Status::invalid};
    const dc::Result r = dc::run(
        tree, opts, live, [&](const State& parent) { return port.fork(parent); },
        [&](State& view, dc::Row row, Token& next) { return row_in_chain(row) && port.append_direct(view, row, next); },
        [&](const State& view, const dc::Result& path) { return port.ready(view, path); });
    return summarize(tree, r);
}

// A chat's ask: its anchor (not fed yet), the drafter's y0 .. y(gamma - 1), the target's vocabulary.
struct ChainAsk {
    Token                  anchor = -1;
    std::span<const Token> drafts;
    Token                  vocab = 0;
};

// The sidecar's whole verify step for one chat. Off: disabled, nothing runs.
template <class State, class Port>
[[nodiscard]] Outcome verify_sidecar_chain(const sc::DSpine2Config& cfg, const ChainAsk& ask, const dc::Options& opts,
                                           State& live, Port& port) {
    if (!cfg.enabled) return Outcome{dc::Status::disabled};
    if (!sc::geometry_refusal(cfg).empty() || ask.drafts.size() > cfg.gamma) return Outcome{dc::Status::invalid};
    const auto tree = build_chain(ask.anchor, ask.drafts, cfg.gamma, ask.vocab);
    if (!tree) return Outcome{dc::Status::invalid};
    return verify_chain(*tree, opts, live, port);
}

}  // namespace banz::core::drafts::spine_verify
