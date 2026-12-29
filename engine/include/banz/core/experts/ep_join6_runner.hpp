// SPDX-License-Identifier: Apache-2.0
#pragma once
// Puts a joined program (banz/core/experts/join6_plan.hpp) in place of the live ones at a start, any model: the plain one,
// left out with one line when a file is missing, and the K permuted pair, which goes in whole or refuses the start (one
// alone would pair weights and rows of different K orders). The model gives its switch and file names and the sizes the
// K permuted unpack holds. Header only, no switch.
#include "banz/core/experts/join6_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace banz::core::experts {

// Swaps the joined program in, with one line either way.
inline bool join6_enable(const char* tag, const char* switch_name, const char* file, const JoinKernel& joined,
                         const JoinKernel& shared_mid_live, JoinKernels& pk) {
    const bool on = join6_apply(joined, shared_mid_live, pk);
    if (on) {
        std::fprintf(stderr, "[%s] %s: unpack, SwiGLU and shared mid run %s.o at 0x%llx\n", tag, switch_name, file,
                     static_cast<unsigned long long>(joined.hbm_va));
    } else {
        std::fprintf(stderr, "[%s] %s: left off, %s.o or a live unpack, SwiGLU or shared mid program is not loaded\n", tag,
                     switch_name, file);
    }
    return on;
}

struct Join6PairNames {
    const char* tag;
    const char* switch_name;
    const char* needs;           // the setting the pair stands on
    const char* joined;          // the K permuted joined program
    const char* pack;            // the K permuted pack
    const char* pack_counts;     // its build that writes the stage counts too
    const char* pack_copies;     // its build that reads second expert copies
    uint32_t    hidden, inter;   // the only sizes the unpack holds
};

struct Join6PairFacts {
    bool     join6_wanted = false;
    bool     stage_counts = false;  // wanted: the pack is its counting build when that loads
    bool     copies       = false;  // second expert copies: the pack is the build that reads them
    uint32_t hidden       = 0u;
    uint32_t inter        = 0u;
};

struct Join6Pair {
    JoinKernel  joined;
    JoinKernel  pack;
    const char* pack_name = nullptr;
};

// What stands in the pair's way, empty when nothing does.
inline std::string join6_pair_refusal(const Join6PairNames& n, const Join6PairFacts& f) {
    const std::string pre = std::string(n.switch_name) + "=1 ";
    if (!f.join6_wanted) return pre + "needs " + n.needs;
    if (f.hidden != n.hidden || f.inter != n.inter) {
        return pre + "unpacks K " + std::to_string(n.hidden) + " and " + std::to_string(n.inter) + " only, not " +
               std::to_string(f.hidden) + " and " + std::to_string(f.inter);
    }
    if (f.copies && f.stage_counts) return pre + "has no pack that both writes stage counts and reads second expert copies";
    return {};
}

// Swaps the whole pair in, or changes nothing, returns false and says why.
inline bool join6_pair_swap(const Join6PairNames& n, const Join6Pair& lu, const JoinKernel& shared_mid_live, JoinKernels& pk,
                            std::string& why) {
    const std::string    pre       = std::string(n.switch_name) + "=1: ";
    const char* const    pack_name = lu.pack_name != nullptr ? lu.pack_name : n.pack;
    const Join6PairFault fault     = join6_pair_apply(lu.joined, lu.pack, shared_mid_live, pk);
    if (fault == Join6PairFault::pack) {
        why = pre + pack_name + ".o is not loaded or does not launch as the live pack";
        return false;
    }
    if (fault == Join6PairFault::joined) {
        why = pre + n.joined + ".o or a live unpack, SwiGLU or shared mid program is not loaded";
        return false;
    }
    std::fprintf(stderr, "[%s] %s: unpack, SwiGLU and shared mid run %s.o at 0x%llx, routed rows %s.o at 0x%llx "
                 "(K-permuted pair)\n", n.tag, n.switch_name, n.joined, static_cast<unsigned long long>(lu.joined.hbm_va),
                 pack_name, static_cast<unsigned long long>(lu.pack.hbm_va));
    return true;
}

// Checks the facts, loads both programs through `load_kern(name, entry, required)` and swaps them in.
template <typename LoadKern>
bool join6_pair_enable(const Join6PairNames& n, LoadKern& load_kern, const Join6PairFacts& facts, const JoinKernel& shared_mid_live,
                       JoinKernels& pk, std::string& why) {
    why = join6_pair_refusal(n, facts);
    if (!why.empty()) return false;
    Join6Pair lu{};
    lu.pack_name = n.pack;
    (void)load_kern(n.joined, lu.joined, false);
    const bool counts = facts.stage_counts && load_kern(n.pack_counts, lu.pack, false) && lu.pack.valid();
    if (facts.copies) lu.pack_name = n.pack_copies;
    if (!counts) (void)load_kern(lu.pack_name, lu.pack, false);
    if (!join6_pair_swap(n, lu, shared_mid_live, pk, why)) return false;
    pk.stage_counts = counts;
    pk.copies       = facts.copies;
    return true;
}

}  // namespace banz::core::experts
