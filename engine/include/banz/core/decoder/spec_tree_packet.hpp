// SPDX-License-Identifier: Apache-2.0
// Reference producer for the W19 fixed-candidate wire format. No RNG here.
#pragma once
#include "banz/core/decoder/spec_tree_oncard.hpp"
#include <bit>

namespace banz::core::decoder::spec_tree::wire {
using Packet = std::array<int32_t, 3200>;
using Result = std::array<int32_t, 128>;
inline constexpr uint64_t scale = uint64_t{1} << 53;
inline constexpr unsigned row(unsigned r) { return 16 + 197 * r; }

// First integer failing the host strict comparison. Division and ceil alone
// can be off by one because the reference rounds the PRODUCT to binary64.
inline uint64_t cutoff(double mass, double threshold) {
    if (!(mass > 0) || !(threshold > 0)) return 0;
    uint64_t low = 0, high = scale;
    while (low < high) {
        const auto mid = (low + high) / 2;
        if ((static_cast<double>(mid) * kTwoPow53Inv) * mass < threshold) low = mid + 1;
        else high = mid;
    }
    return low;
}

inline void store_cut(Packet& pkt, unsigned at, uint64_t value) {
    pkt[at] = static_cast<int32_t>(value >> 32);
    pkt[at + 1] = static_cast<int32_t>(value);
}

inline bool pack(const TreeLayout& tree, std::span<const CandidateRow> rows,
                 std::span<const ProbRow> q, const VerifyConfig& cfg, Packet& pkt) {
    pkt = {};
    if (!tree.valid() || rows.size() < tree.count || (!q.empty() && q.size() < tree.count)) return false;
    const bool sample = !is_greedy(cfg);
    pkt[0] = tree.count;
    pkt[1] = sample;
    pkt[2] = detail::fallback_id(cfg);
    pkt[3] = static_cast<int32_t>(cfg.seed);
    pkt[4] = static_cast<int32_t>(cfg.seed >> 32);
    pkt[5] = static_cast<int32_t>(cfg.lane);
    pkt[6] = static_cast<int32_t>(cfg.base_pos);
    pkt[7] = static_cast<int32_t>(cfg.base_pos >> 32);
    pkt[8] = static_cast<int32_t>(cfg.stream);
    for (unsigned r = 0; r < tree.count; ++r) {
        const unsigned base = row(r);
        pkt[base] = tree.parents[r];
        pkt[base + 1] = tree.tokens[r];
        const auto& in = rows[r];
        if (!in.values || !in.count) continue;
        if (!sample) {
            if (in.count > 64) return false;
            pkt[base + 2] = in.count;
            for (unsigned i = 0; i < in.count; ++i) {
                pkt[base + 5 + 3*i] = in.id_at(i);
                pkt[base + 6 + 3*i] = std::bit_cast<int32_t>(in.values[i]);
            }
            continue;
        }
        detail::FixedDist p{};
        bool overflow = false;
        if (!detail::build_fixed_dist(in, cfg, p, overflow)) {
            if (overflow) return false;
            continue;
        }
        if (p.count > 64) return false;
        auto residual = p;
        double mass = 1.0;
        // Each edge is reachable only if all preceding siblings rejected.
        // Compute that conditional distribution once, independent of any draw.
        for (unsigned c = r + 1; c < tree.count; ++c) {
            if (tree.parents[c] != static_cast<int32_t>(r)) continue;
            const auto token = tree.tokens[c];
            const bool stochastic = !q.empty() && !q[c].empty();
            const double weight = stochastic ? q[c].prob_of(token) : mass;
            if (!(weight > 0) && stochastic) continue;
            store_cut(pkt, row(c) + 3, cutoff(weight, residual.prob_of(token)));
            if (stochastic) {
                mass = 0;
                for (unsigned i = 0; i < p.count; ++i) {
                    auto& x = residual.probs[i];
                    x = std::max(0.0, x - q[c].prob_of(p.ids[i]));
                    mass += x;
                }
            } else {
                for (unsigned i = 0; i < p.count; ++i) {
                    if (p.ids[i] != token) continue;
                    mass = std::max(0.0, mass - residual.probs[i]);
                    residual.probs[i] = 0;
                    break;
                }
            }
        }
        double sum = 0;
        for (unsigned i = 0; i < p.count; ++i) sum += residual.probs[i];
        if (!(mass > 0) || !(sum > 0)) {
            residual = p;
            sum = 0;
            for (unsigned i = 0; i < p.count; ++i) sum += p.probs[i];
        }
        double prefix = 0;
        unsigned n = 0;
        for (unsigned i = 0; i < p.count; ++i) {
            if (!(residual.probs[i] > 0)) continue;
            prefix += residual.probs[i];
            pkt[base + 5 + 3*n] = p.ids[i];
            store_cut(pkt, base + 6 + 3*n, cutoff(sum, prefix));
            ++n;
        }
        if (n) store_cut(pkt, base + 6 + 3*(n-1), scale); // FixedDist::draw returns last on rounding
        pkt[base + 2] = n;
    }
    return true;
}

// Exact 69-word Result layout emitted by kernels/tpc/core_spec_tree_verify_oncard.c (verified against gate 2 harness).
inline constexpr unsigned kResultNumAccepted    = 0;
inline constexpr unsigned kResultPathLen        = 1;
inline constexpr unsigned kResultBonus          = 2;
inline constexpr unsigned kResultRollback       = 3;
inline constexpr unsigned kResultFallback       = 4;
inline constexpr unsigned kResultNodePath       = 5;
inline constexpr unsigned kResultAcceptedTokens = 21;
inline constexpr unsigned kResultKvCopySrc      = 37;
inline constexpr unsigned kResultKvCopyDst      = 53;
inline constexpr unsigned kResultUsedWords      = 69;

// The PathResult verify_tree_oncard gives, from a card's 69-word Result.
// Reconstructs from the terminal node and checks every emitted word and zero padding.
// False (out cleared) for any inconsistent or invalid Result.
inline bool unpack(const TreeLayout& tree, const Result& res, PathResult& out) {
    out = {};
    const int32_t accepted = res[kResultNumAccepted];
    const int32_t path_len = res[kResultPathLen];
    const int32_t bonus    = res[kResultBonus];
    const int32_t rollback = res[kResultRollback];
    const int32_t flag     = res[kResultFallback];
    if (!tree.valid() || accepted < 0 || path_len != accepted + 1) return false;
    if (static_cast<uint32_t>(path_len) > tree.count || static_cast<uint32_t>(path_len) > kTreeNodes) return false;
    if (rollback != static_cast<int32_t>(tree.count) - path_len || (flag != 0 && flag != 1)) return false;
    if (bonus < (flag != 0 ? -1 : 0)) return false;
    const int32_t terminal = res[kResultNodePath + static_cast<unsigned>(accepted)];
    if (terminal < 0 || static_cast<uint32_t>(terminal) >= tree.count) return false;
    if (!extract_accepted_path(tree, static_cast<uint32_t>(terminal), bonus, out, flag != 0)) {
        out = {};
        return false;
    }
    if (out.num_accepted != static_cast<uint32_t>(accepted) || out.path_len != static_cast<uint32_t>(path_len) ||
        out.rollback_nodes != static_cast<uint32_t>(rollback) || out.fallback != (flag != 0) ||
        out.bonus_token != bonus) {
        out = {};
        return false;
    }
    for (uint32_t i = 0u; i < kTreeNodes; ++i) {
        const int32_t want_node = i < out.path_len ? static_cast<int32_t>(out.node_path[i]) : 0;
        const int32_t want_tok  = i < out.num_accepted ? out.accepted_tokens[i] : 0;
        const int32_t want_src  = i < out.path_len ? static_cast<int32_t>(out.kv_copy_src[i]) : 0;
        const int32_t want_dst  = i < out.path_len ? static_cast<int32_t>(out.kv_copy_dst[i]) : 0;
        if (res[kResultNodePath + i] != want_node || res[kResultAcceptedTokens + i] != want_tok ||
            res[kResultKvCopySrc + i] != want_src || res[kResultKvCopyDst + i] != want_dst) {
            out = {};
            return false;
        }
    }
    return true;
}
}  // namespace banz::core::decoder::spec_tree::wire
