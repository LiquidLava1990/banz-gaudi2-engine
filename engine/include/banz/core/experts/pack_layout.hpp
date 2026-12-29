// SPDX-License-Identifier: Apache-2.0
#pragma once

// How a pack stores the routed experts of the layers (`layers.L.ffn.experts.E.{w1,w2,w3}`), and which of them one rank
// holds. Two layouts exist:
//   EP (`moe_layout` absent or `ep<W>_contig_w13`): rank r holds the whole experts e % W == r, experts / W of them, each
//     at the full intermediate (96 x 2304 of 384 x 2304 on 4 ranks). Local expert l is expert W * l + r.
//   TP-sharded (`tp<W>_shard_<I>[_contig_w13]`): every rank holds every expert, sliced along the intermediate: rows
//     [I * r, I * (r + 1)) of w1 and w3, the same columns of w2 (384 x 576 on 4 ranks). Local expert l is expert l. A
//     rank computes w2_r(SwiGLU(w1_r x, w3_r x)) and the FFN all-reduce sums the ranks' partials into the whole expert,
//     so the route weight is applied once a (token, expert) on every rank.
// Header only: no engine source is needed to read a layout.

#include "banz/core/experts/rank_shard.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::experts {

inline constexpr const char* kEpLocalExperts  = "ep_local_experts"; // ModelGraphSpec::sharding.ep_mode, EP
inline constexpr const char* kContigW13Suffix = "_contig_w13";

// The routed expert grid of the model and the TP world a pack is read at.
struct MoeModelDims {
    int64_t world   = 1;
    int64_t experts = 0; // ffn.moe.n_routed_experts
    int64_t inter   = 0; // ffn.moe.moe_intermediate_size (the whole expert)
    int64_t hidden  = 0;

    constexpr bool valid() const noexcept {
        return world >= 1 && experts > 0 && inter > 0 && hidden > 0 && experts % world == 0 && inter % world == 0;
    }
};

// What a pack says about its routed experts.
struct MoePackLayout {
    std::string tag;                       // `moe_layout` as stored; empty on a pack without one
    bool        tp_sharded_moe    = false; // every rank holds a 1 / world slice of every routed expert
    bool        contiguous_w13    = false; // w1 and w3 back to back, one stride from expert to expert
    int64_t     moe_local_inter   = 0;     // intermediate width one rank holds (576 TP4-sharded, 2304 EP4)
    int64_t     moe_local_experts = 0;     // routed experts one rank holds (384 TP4-sharded, 96 EP4)

    // sharding.ep_mode a graph of this pack compiles under.
    const char* ep_mode() const noexcept { return tp_sharded_moe ? kTpShardedExperts : kEpLocalExperts; }
};

namespace moe_layout_detail {

inline bool refuse(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "moe_layout: " + why;
    return false;
}

// The decimal number at `text[at...]`; `at` moves past it. False when none starts there.
inline bool read_number(const std::string& text, size_t& at, int64_t& out) {
    const size_t first = at;
    out                = 0;
    while (at < text.size() && text[at] >= '0' && text[at] <= '9' && out < (INT64_MAX - 9) / 10) {
        out = out * 10 + (text[at++] - '0');
    }
    return at > first;
}

inline bool starts_at(const std::string& text, size_t at, const char* word) {
    return text.compare(at, std::string(word).size(), word) == 0;
}

inline MoePackLayout ep_layout(const std::string& tag, const MoeModelDims& m, bool contiguous) {
    return MoePackLayout{tag, false, contiguous, m.inter, m.experts / m.world};
}

// A TP-sharded layout is readable only when a rank's slice starts on a byte and on a scale group, and ends in whole
// 256 wide tiles or one 64 wide tail (576 = 2 x 256 + 64): the three tail kernels take nothing else.
inline std::string tp_slice_problem(int64_t local_inter, const MoeModelDims& m) {
    if (local_inter * m.world != m.inter) {
        return std::to_string(local_inter) + " x " + std::to_string(m.world) + " ranks is not the model's intermediate " +
               std::to_string(m.inter);
    }
    if (local_inter % 64 != 0 || (local_inter % 256 != 0 && local_inter % 256 != 64)) {
        return "a rank's intermediate " + std::to_string(local_inter) +
               " is not n x 256 or n x 256 + 64 (the swizzle and the few rows expert kernels take whole 256 wide tiles "
               "and one 64 wide tail)";
    }
    return {};
}

} // namespace moe_layout_detail

// The layout a `moe_layout` tag names, checked against the model's grid. An empty tag is the EP pack.
// An unknown tag is refused: a pack whose layout is not understood must never be read as EP.
inline bool parse_moe_layout(const std::string& tag, const MoeModelDims& m, MoePackLayout& out, std::string* err) {
    namespace d = moe_layout_detail;
    out         = MoePackLayout{};
    if (!m.valid()) return d::refuse(err, "the model's expert grid does not split into the TP world");
    if (tag.empty()) return (out = d::ep_layout(tag, m, false), true);
    const bool tp = d::starts_at(tag, 0u, "tp"), ep = d::starts_at(tag, 0u, "ep");
    size_t     at = 2u;
    int64_t    world = 0, local_inter = 0;
    if ((!tp && !ep) || !d::read_number(tag, at, world)) return d::refuse(err, "unknown layout '" + tag + "'");
    if (world != m.world) {
        return d::refuse(err, "'" + tag + "' was packed for TP" + std::to_string(world) + ", the plan runs TP" +
                                  std::to_string(m.world));
    }
    if (tp && (!d::starts_at(tag, at, "_shard_") || !d::read_number(tag, at += 7u, local_inter))) {
        return d::refuse(err, "unknown layout '" + tag + "'");
    }
    const bool contiguous = d::starts_at(tag, at, kContigW13Suffix);
    if (at + (contiguous ? std::string(kContigW13Suffix).size() : 0u) != tag.size() || (ep && !contiguous)) {
        return d::refuse(err, "unknown layout '" + tag + "'");
    }
    if (ep) return (out = d::ep_layout(tag, m, true), true);
    const std::string why = d::tp_slice_problem(local_inter, m);
    if (!why.empty()) return d::refuse(err, "'" + tag + "': " + why);
    out = MoePackLayout{tag, true, contiguous, local_inter, m.experts};
    return true;
}

// The layout the stored shape of a rank's `layers.L.ffn.experts.0.w1.weight` shows ([rows, hidden / 2] bytes, MXFP4):
// the whole intermediate is EP, a 1 / world slice of it is TP-sharded. For a pack whose TOC carries no tag.
inline bool moe_layout_from_w1_shape(const std::vector<int64_t>& shape, const MoeModelDims& m, MoePackLayout& out,
                                     std::string* err) {
    namespace d = moe_layout_detail;
    out         = MoePackLayout{};
    if (!m.valid()) return d::refuse(err, "the model's expert grid does not split into the TP world");
    if (shape.size() != 2u || shape[1] * 2 != m.hidden) {
        return d::refuse(err, "expert 0's w1.weight is not MXFP4 [rows, hidden / 2]");
    }
    if (shape[0] == m.inter) return (out = d::ep_layout({}, m, false), true);
    const std::string why = d::tp_slice_problem(shape[0], m);
    if (!why.empty()) return d::refuse(err, "expert 0's w1.weight has " + std::to_string(shape[0]) + " rows: " + why);
    out = MoePackLayout{{}, true, false, shape[0], m.experts};
    return true;
}

// K values (two a byte) the boot swizzle and its readers take: whole 256 wide tiles, or those plus one 64 wide tail
// that stays in linear nibbles (banz_mxfp4_swizzle_inplace_u8 swizzles `bytes_k & ~127` and leaves the rest).
constexpr bool swizzle_k_ok(uint32_t k_values) noexcept {
    return k_values >= 64u && ((k_values % 256u) == 0u || (k_values % 256u) == 64u);
}

} // namespace banz::core::experts
