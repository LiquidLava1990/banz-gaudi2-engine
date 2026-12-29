// SPDX-License-Identifier: Apache-2.0
#pragma once
// The two orders of K an FP8 expert matrix may be stored in, and the checks that never mix them. The matrix engine sums
// over K lane by lane, so the rows it reads must sit in the order of the weights it pairs them with:
//   natural     lane k holds k;
//   K-permuted  inside each 256 tile lane 2j holds k = j and lane 2j + 1 holds k = j + 128 (k_permuted_lane_of): what an
//               unpack writes that splits the nibbles in the load unit, and what the `_kperm` row writers write.
// A model names its switch and its kernel files (PermutedSetNames); the rules here know no model.
#include "banz/hw_direct_scal.hpp"

#include <cstdint>
#include <string>

namespace banz::core::experts {

// The K order an ELF stores, by its name: the K-permuted builds are the LU unpack and the _kperm writers.
inline bool elf_is_k_permuted(const std::string& elf) {
    return elf.find("_slut_lu") != std::string::npos || elf.find("_kperm") != std::string::npos;
}

// Physical lane of logical k inside the K-permuted order (the unpack's and the activation writers').
inline constexpr uint32_t k_permuted_lane_of(uint32_t k) noexcept {
    const uint32_t j = k & 255u;
    return (k & ~255u) | (j < 128u ? 2u * j : 2u * (j - 128u) + 1u);
}

// Refusal naming `who` (and the switch `env`) when the rows a matrix job reads and the weights it pairs them with sit in
// other K orders: each product would pair two different k. Empty when the orders agree.
inline std::string k_order_mismatch(const char* env, const std::string& who, bool weights_permuted, bool rows_permuted) {
    if (weights_permuted == rows_permuted) return {};
    auto order = [](bool permuted) { return permuted ? "the K-permuted order" : "natural K order"; };
    return who + ": FP8 rows in " + order(rows_permuted) + " meet expert weights in " + order(weights_permuted) + " (" +
           env + ")";
}

// Expert geometry the LU unpack's hot path covers: both K (hidden for W1 and W3, inter for W2) 20 or 9 whole tiles.
inline bool cm_slut_lu_geometry_ok(uint32_t hidden, uint32_t inter, std::string* why) {
    auto tiles_ok = [](uint32_t k) { return k % 256u == 0u && (k / 256u == 20u || k / 256u == 9u); };
    if (tiles_ok(hidden) && tiles_ok(inter)) return true;
    if (why != nullptr) {
        *why = "CompactMoE hidden " + std::to_string(hidden) + " x inter " + std::to_string(inter) +
               " has no SLUT_LU hot path (K must be 5120 or 2304)";
    }
    return false;
}

// A launch of the LU unpack that its hot path takes: mode 0 (channel scales, no weight bytes), or swizzled single
// (1, 0x101) or dual (3, 0x103) over 20 or 9 K tiles with one box over all of K. Anything else would get FP8 NaN.
inline bool cm_slut_lu_launch_ok(const ::ge::TpcLaunchParams& p, std::string* why) {
    auto fail = [why](const std::string& m) {
        if (why != nullptr) *why = "SLUT_LU unpack launch " + m;
        return false;
    };
    if (p.srfs.size() < 3u) return fail("has " + std::to_string(p.srfs.size()) + " SRFs, not 3");
    const uint32_t mode = p.srfs[2];
    if (mode == 0u) return true;
    if (mode != 1u && mode != 0x101u && mode != 3u && mode != 0x103u) return fail("mode " + std::to_string(mode));
    const uint32_t tiles = p.srfs[0];
    if (tiles != 20u && tiles != 9u) return fail("over " + std::to_string(tiles) + " K tiles");
    if (p.base_cord[0] != 0u || p.grid_size[0] != tiles || p.box_size[0] != tiles) {
        return fail("box " + std::to_string(p.box_size[0]) + " of grid " + std::to_string(p.grid_size[0]) +
                    " from " + std::to_string(p.base_cord[0]) + " does not hold all " + std::to_string(tiles) +
                    " K tiles");
    }
    return true;
}

// The switch of a K-permuted kernel set and the files that must all be loaded under it.
struct PermutedSetNames {
    const char* env;
    const char* unpack_file;
    const char* row_file;
    const char* gather_file;
};

// What one expert loop loaded while the switch is on; permuted_set_mixed names the first piece that is not of the set.
struct CmSlutLuLoaded {
    bool     unpack_lu      = false; // the scale table's unpack is the LU ELF
    uint64_t unpack_lu_va   = 0ULL;  // its address
    uint64_t unpack_va_used = 0ULL;  // the address the launches carry (another unpack swapped in changes it)
    bool     row_kperm      = false;
    bool     gather_kperm   = false;
    bool     mid_needed     = false; // a fused mid body ELF of its own is chosen
    bool     mid_kperm      = false;
    bool     external_hot   = false; // hot FP8 slots borrowed from another bank
};

inline std::string permuted_set_mixed(const PermutedSetNames& names, const CmSlutLuLoaded& s, const std::string& who) {
    const std::string pre = std::string(names.env) + "=1: " + who + " ";
    if (!s.unpack_lu || s.unpack_lu_va == 0ULL) return pre + "did not load " + names.unpack_file;
    if (s.unpack_va_used != s.unpack_lu_va) return pre + "launches another unpack than " + names.unpack_file;
    if (!s.row_kperm) return pre + "did not load " + names.row_file;
    if (!s.gather_kperm) return pre + "did not load " + names.gather_file;
    if (s.mid_needed && !s.mid_kperm) return pre + "did not load the K-permuted fused mid body";
    if (s.external_hot) return pre + "reads hot FP8 slots of another bank (natural order)";
    return {};
}

}  // namespace banz::core::experts
