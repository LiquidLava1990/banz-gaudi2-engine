// SPDX-License-Identifier: Apache-2.0
// What a rank does with its card before and after the weights land: the chain sync with its slab room, and the boot
// passes over stored matrices (blocks of FP8 made plain BF16, nibble tiles turned in place). No model: the caller names
// the matrices, their kernels and its switches; `R` is its rank, read by its field names.
#pragma once

#include "banz/core/chain/launch_fields.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/kernel_binders.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_set>

namespace banz::core::session {

// The card's chain sync, so the executor may chain launches, and `slab_switch`'s MiB of chain slabs when it is set.
template <class R>
inline bool start_chains(R& r, bool wanted, const char* slab_switch, std::string& err) {
    if (!wanted || r.card.dev().has_qman_chain_sync()) return true;
    if (!r.card.dev().init_chain_sync(&err)) {
        return (err = "rank " + std::to_string(r.rank) + " init_chain_sync: " + err, false);
    }
    std::printf("[INFO] rank %u QMAN chain sync ready\n", r.rank);
    if (const char* sm = std::getenv(slab_switch); sm != nullptr && sm[0] != '\0') {
        char* end = nullptr;
        const unsigned long mib = std::strtoul(sm, &end, 10);
        if (end != sm && *end == '\0' && mib > 0ul) {
            constexpr uint64_t kArcRegionBytes = 1ULL << 28;  // 256 MiB ARC window
            std::string serr;
            if (!r.card.dev().reserve_chain_slabs(uint64_t(mib) << 20u, kArcRegionBytes, &serr)) {
                return (err = "rank " + std::to_string(r.rank) + " reserve_chain_slabs(" + std::to_string(mib) +
                              " MiB): " + serr,
                        false);
            }
            std::printf("[INFO] rank %u reserved %lu MiB chain slab in hbm_shared\n", r.rank, mib);
        }
    }
    return true;
}

// What a boot pass did, for its line.
struct PassCount {
    size_t   matrices = 0u, launches = 0u;
    uint64_t bytes    = 0u;
};

// The op of a matrix key "L<n>.<op>": what follows its last dot.
inline std::string_view op_of(const std::string& key) {
    const size_t dot = key.rfind('.');
    return dot != std::string::npos && dot + 1u < key.size() ? std::string_view(key).substr(dot + 1u)
                                                            : std::string_view(key);
}

// One stored piece (FP8 in blocks of 32 x 32 with a scale each) as BF16 rows of `k` values from `out` on.
template <class Dev, class Kernel, class Piece>
inline bool expand_piece(Dev& dev, const Kernel& slot, const Piece& p, uint64_t weight, uint64_t scale, uint64_t out,
                         uint32_t k, std::string& err) {
    const uint32_t cols = static_cast<uint32_t>(p.cols);
    const uint32_t rows = static_cast<uint32_t>(p.rows);
    const uint32_t g0   = (cols + 127u) / 128u;
    const uint32_t g1   = rows / 32u;
    ge::TpcLaunchParams lp{};
    chain::put_kernel(lp, slot.hbm_va, slot.code_hash, slot.image.small_vlm);
    chain::put_grid(lp, {g0, g1}, {std::max(1u, (g0 + 3u) / 4u), std::max(1u, (g1 + 5u) / 6u)});
    lp.tensors = {
        binders::to_block(binders::tensor_2d(weight, ge::kTpcDtUint8, cols, rows)),
        binders::to_block(binders::tensor_2d(scale, ge::kTpcDtUint8, cols / 32u, rows / 32u)),
        binders::to_block(binders::tensor_2d_strided(out, ge::kTpcDtBf16, cols, rows, k)),
    };
    return dev.launch_tpc_sync(lp, nullptr, &err);
}

// Every matrix of `list` that `wanted` names, expanded into card memory of its own, which the plan then reads
// (addrs.op_weight_vas). `name`: the switch, for the reasons of a failure.
template <class R, class Kernel, class Matrices, class Wanted>
inline bool expand_matrices(R& r, const Kernel& slot, const Matrices& list, const Wanted& wanted,
                            const std::string& name,
                            PassCount& n, std::string& err) {
    for (const auto& g : list) {
        if (!wanted(g) || g.n <= 0 || g.k <= 0) continue;
        const uint64_t bytes  = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.k) * 2u;
        const uint64_t dst_va = r.card.alloc(bytes, err);
        if (dst_va == 0u) return (err = name + " alloc " + g.key + ": " + err, false);
        for (const auto& p : g.pieces) {
            const auto wit = r.addrs.sources.find(p.weight);
            const auto sit = r.addrs.sources.find(p.scale);
            if (wit == r.addrs.sources.end() || sit == r.addrs.sources.end()) {
                return (err = name + ": missing source for " + g.key, false);
            }
            const uint64_t at = static_cast<uint64_t>(p.row) * static_cast<uint64_t>(g.k) + static_cast<uint64_t>(p.col);
            if (!expand_piece(r.card.dev(), slot, p, wit->second, sit->second, dst_va + at * 2u,
                              static_cast<uint32_t>(g.k), err)) {
                return (err = name + " expand " + g.key + ": " + err, false);
            }
            ++n.launches;
        }
        r.addrs.op_weight_vas[g.key] = dst_va;
        n.bytes += bytes;
        ++n.matrices;
    }
    return true;
}

// `rows` rows of `bytes_k` bytes at `va` turned in place into the tile order their readers want.
template <class Dev, class Kernel>
inline bool swizzle_piece(Dev& dev, const Kernel& kern, uint64_t va, uint32_t bytes_k, uint32_t rows, PassCount& n,
                          std::string& err) {
    ge::TpcLaunchParams lp{};
    chain::put_kernel(lp, kern);
    chain::put_grid(lp, {1u, rows, 1u}, {1u, std::max(1u, (rows + 23u) / 24u), 1u});
    lp.tensors = {binders::to_block(binders::tensor_2d(va, ge::kTpcDtUint8, bytes_k, rows))};
    if (!dev.launch_tpc_sync(lp, nullptr, &err)) return false;
    n.bytes += uint64_t(bytes_k) * uint64_t(rows);
    ++n.launches;
    return true;
}

// Every piece of the matrices `wanted` names, once each (`seen`: the addresses done), two values a byte; a width that
// `width_ok` refuses ends the pass with `widths` as the reason.
template <class R, class Kernel, class Matrices, class Wanted>
inline bool swizzle_matrices(R& r, const Kernel& kern, const Matrices& list, const Wanted& wanted,
                             bool (*width_ok)(uint32_t),
                             const char* widths, const std::string& name, std::unordered_set<uint64_t>& seen,
                             PassCount& n, std::string& err) {
    for (const auto& g : list) {
        if (!wanted(g)) continue;
        const size_t before = n.launches;
        for (const auto& p : g.pieces) {
            const auto wit = r.addrs.sources.find(p.weight);
            if (wit == r.addrs.sources.end() || !seen.insert(wit->second).second) continue;
            const uint32_t cols = static_cast<uint32_t>(p.cols);
            const uint32_t rows = static_cast<uint32_t>(p.rows);
            if (!width_ok(cols) || rows == 0u) {
                return (err = name + ": piece of " + g.key + " is " + std::to_string(cols) + " wide, not " + widths,
                        false);
            }
            if (!swizzle_piece(r.card.dev(), kern, wit->second, cols / 2u, rows, n, err)) {
                return (err = name + " swizzle " + g.key + ": " + err, false);
            }
        }
        if (n.launches != before) ++n.matrices;
    }
    return true;
}

// The pieces of the matrices `wanted` names marked as done in `seen`, so no pass turns them; how many.
template <class R, class Matrices, class Wanted>
inline size_t keep_pieces(const R& r, const Matrices& list, const Wanted& wanted, std::unordered_set<uint64_t>& seen) {
    size_t kept = 0u;
    for (const auto& g : list) {
        if (!wanted(g)) continue;
        for (const auto& p : g.pieces) {
            const auto wit = r.addrs.sources.find(p.weight);
            if (wit != r.addrs.sources.end() && seen.insert(wit->second).second) ++kept;
        }
    }
    return kept;
}

}  // namespace banz::core::session
