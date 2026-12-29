// SPDX-License-Identifier: Apache-2.0
#pragma once
// One program for the few row ping pong loop (banz/core/direct/pingpong_rows.hpp). The chain launches the unpack, the two
// SwiGLU waves and the deferred shared mid in turn, and a core whose program address changes starts cold. A joined program
// holds the three kernels and picks one by a mode word ahead of its SRFs (DirectDecodeKernelEntry::join_mode), so the
// turns run warm. Each mode runs the live kernel's source on the live kernel's tensors and SRFs.
//
// A K permuted joined program writes its weights in another K order, so it goes in only together with a pack kernel that
// writes its rows in that order: both or neither.
//
// The model brings its switches, its programs' names and the sizes they hold.
#include "banz/core/direct/pingpong_rows.hpp"

#include <cstdint>

namespace banz::core::experts {

using JoinKernel  = ::banz::core::direct::DirectDecodeKernelEntry;
using JoinKernels = ::banz::core::direct::PingPongKernels;

// The mode words of a joined program.
inline constexpr int32_t kJoin6ModeUnpack = 0;
inline constexpr int32_t kJoin6ModeSwiglu = 1;
inline constexpr int32_t kJoin6ModeMid    = 2;

inline JoinKernel join6_form(const JoinKernel& joined, int32_t mode) noexcept {
    JoinKernel e = joined;
    e.join_mode  = mode;
    return e;
}

// A live program another one may stand in for: loaded, a program of its own, the same VLM size.
inline bool join6_replaceable(const JoinKernel& live, const JoinKernel& other) noexcept {
    return live.valid() && live.join_mode < 0 && live.small_vlm == other.small_vlm;
}

// Points the unpack and SwiGLU entries at the joined program and sets the chain's shared mid form. Changes nothing and
// returns false unless the joined program and all three live programs are loaded.
inline bool join6_apply(const JoinKernel& joined, const JoinKernel& shared_mid_live, JoinKernels& pk) noexcept {
    if (!joined.valid() || joined.join_mode >= 0) return false;
    if (!join6_replaceable(pk.deq_batched_f8, joined) || !join6_replaceable(pk.sram_swiglu_f8, joined) ||
        !join6_replaceable(shared_mid_live, joined)) {
        return false;
    }
    pk.deq_batched_f8  = join6_form(joined, kJoin6ModeUnpack);
    pk.sram_swiglu_f8  = join6_form(joined, kJoin6ModeSwiglu);
    pk.shared_mid_join = join6_form(joined, kJoin6ModeMid);
    return true;
}

// What kept a K permuted pair out: its pack, or its joined program (or a live program that one stands in for).
enum class Join6PairFault : uint8_t { none, pack, joined };

// Swaps the K permuted pair in, or changes nothing and says which half is missing.
inline Join6PairFault join6_pair_apply(const JoinKernel& joined, const JoinKernel& pack, const JoinKernel& shared_mid_live,
                                       JoinKernels& pk) noexcept {
    if (!pack.valid() || !join6_replaceable(pk.pack_qman, pack)) return Join6PairFault::pack;
    if (!join6_apply(joined, shared_mid_live, pk)) return Join6PairFault::joined;
    pk.pack_qman = pack;
    return Join6PairFault::none;
}

}  // namespace banz::core::experts
