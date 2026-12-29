// SPDX-License-Identifier: Apache-2.0
#pragma once
// One program for the DeepSeek V4.1 6-row expert loop (`BANZ_DSV41_EP4_JOIN6=1`, default off).
//
// The 6-row EP4 chain launches, per layer, 27 MXFP4 unpacks with the two SwiGLU waves and the deferred shared
// mid stage between them. A core whose program address changes runs cold (its I-cache cleared, the code fetched
// again; engine/src/hw_direct_scal.cpp `tpc_last_isa`), so every switch between the three programs costs a cold
// start. kernels/src/banz_dsv4_ep4_join6_f8.c holds the three live kernels in one ELF (60,416 B of text, no
// .rodata, small_vlm 0) and picks one by a mode word in SRF 0. With the switch on, the unpack and SwiGLU entries
// and the EP4 shared mid form point at that one address, so the switches run warm. Each mode runs the live
// kernel's source on the live kernel's tensors and SRFs, so the outputs are the live bytes.
//
// Scope: the scaled-LUT half unpack only (BANZ_DSV41_FAST5_SWZ=1 and BANZ_DSV41_DEQ_SLUT=2 with
// BANZ_DSV41_A2_SRAM_UNPACK off), the unpack the program holds. The shared mid form serves the EP4 chain only
// (ep4_chain_bank); the 48-row chain and MTP keep their own programs. Any missing program leaves every
// entry live. The swap itself, for any model, is banz/core/experts/join6_plan.hpp.
#include "banz/core/experts/ep_join6_runner.hpp"
#include "banz/core/switch_text.hpp"
#include "banz_dsv41_direct_decode.hpp"  // with banz_dsv41_ep4_pingpong.hpp
#include "banz_dsv41_fp8_mme.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::dsv41 {

// Diagnostic only. Do not use a previous step's last-layer count to gate a launch.
inline bool ep4_join6_skew_probe() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_DSV41_JOIN6_SKEW_PROBE");
    return on;
}

inline constexpr const char* kEp4Join6Kernel     = "banz_dsv4_ep4_join6_f8";
inline constexpr int32_t     kEp4Join6ModeDeq    = ::banz::core::experts::kJoin6ModeUnpack;  // banz_dsv4_mxfp4_deq_ep4_slut_half_f8
inline constexpr int32_t     kEp4Join6ModeSwiglu = ::banz::core::experts::kJoin6ModeSwiglu;  // banz_dsv4_ep4_sram_swiglu_f8
inline constexpr int32_t     kEp4Join6ModeMid    = ::banz::core::experts::kJoin6ModeMid;  // banz_dsv4_shared_mid_f8

// True when BANZ_DSV41_EP4_JOIN6 is "1" and the session picks the unpack the joined program holds.
inline bool ep4_join6_wanted() noexcept {
    const char* v = std::getenv("BANZ_DSV41_EP4_JOIN6");
    if (v == nullptr || std::strcmp(v, "1") != 0) return false;
    return !a2_sram_unpack_on() && fast5_swz_on() && deq_slut_mode() == 2;
}

inline DirectDecodeKernelEntry ep4_join6_form(const DirectDecodeKernelEntry& joined, int32_t mode) noexcept {
    return ::banz::core::experts::join6_form(joined, mode);
}

// A live program the joined one may stand in for: loaded, a program of its own, same VLM size as the joined one.
inline bool ep4_join6_replaceable(const DirectDecodeKernelEntry& live, const DirectDecodeKernelEntry& joined) noexcept {
    return ::banz::core::experts::join6_replaceable(live, joined);
}

// Points the unpack and SwiGLU entries at the joined program (modes 0 and 1) and sets the EP4 shared mid form
// (mode 2). Changes nothing and returns false unless the joined program and all three live programs are loaded.
inline bool ep4_join6_apply(const DirectDecodeKernelEntry& joined,
                            const DirectDecodeKernelEntry& shared_mid_live,
                            Ep4PingPongKernels& pk) noexcept {
    return ::banz::core::experts::join6_apply(joined, shared_mid_live, pk);
}

// The session hook's apply, with one stderr line either way.
inline bool ep4_join6_enable(const DirectDecodeKernelEntry& joined, const DirectDecodeKernelEntry& shared_mid_live,
                             Ep4PingPongKernels& pk) {
    return ::banz::core::experts::join6_enable("dsv41", "BANZ_DSV41_EP4_JOIN6", kEp4Join6Kernel, joined, shared_mid_live, pk);
}

// ---- BANZ_DSV41_EP4_JOIN6_LU=1 (default off): the same loop with the LU unpack (nibble split in the load unit, the
// method of BANZ_DSV41_CM_SLUT_LU). Its unpack writes every expert matrix K-permuted inside each 256 tile (lane 2j holds
// k = j, lane 2j + 1 holds k = j + 128), so the two writers of the rows those matrix jobs read do the same: the SwiGLU of
// the joined program and the pack kernel's routed rows. Both programs load or the start is refused: one alone would pair
// weights and rows of different k. The shared expert keeps its own rows and weights in natural order. Not bit exact with
// the live loop: the matrix engine sums each tile in another order. Same launches, tensors and SRFs.

inline constexpr const char* kEp4Join6LuEnv      = "BANZ_DSV41_EP4_JOIN6_LU";
inline constexpr const char* kEp4Join6LuKernel   = "banz_dsv4_ep4_join6_lu_f8";
inline constexpr const char* kEp4PackKpermKernel = "banz_dsv4_ep4_sram_pack_qman_kperm";
inline constexpr const char* kEp4PackKpermCountsKernel = "banz_dsv4_ep4_sram_pack_qman_kperm_counts";  // writes the stage counts too
inline constexpr const char* kEp4PackKpermHolderKernel = "banz_dsv4_ep4_sram_pack_qman_kperm_holder";  // reads second copies

inline bool ep4_join6_lu_wanted() noexcept { return ::banz::core::sw::is_one(kEp4Join6LuEnv); }

inline constexpr ::banz::core::experts::Join6PairNames kEp4LuNames{
    "dsv41", kEp4Join6LuEnv, "BANZ_DSV41_EP4_JOIN6=1 with the scaled LUT half unpack", kEp4Join6LuKernel, kEp4PackKpermKernel,
    kEp4PackKpermCountsKernel, kEp4PackKpermHolderKernel, 5120u, 2304u};

using Ep4LuFacts = ::banz::core::experts::Join6PairFacts;
using Ep4LuPair  = ::banz::core::experts::Join6Pair;

inline std::string ep4_join6_lu_refusal(const Ep4LuFacts& f) { return ::banz::core::experts::join6_pair_refusal(kEp4LuNames, f); }

inline bool ep4_join6_lu_apply(const Ep4LuPair& lu, const DirectDecodeKernelEntry& shared_mid_live, Ep4PingPongKernels& pk,
                               std::string& why) {
    return ::banz::core::experts::join6_pair_swap(kEp4LuNames, lu, shared_mid_live, pk, why);
}

// The session hook: checks the facts, loads both programs through `load_kern(name, entry, required)` and swaps them in.
template <typename LoadKern>
inline bool ep4_join6_lu_enable(LoadKern& load_kern, const Ep4LuFacts& facts, const DirectDecodeKernelEntry& shared_mid_live,
                                Ep4PingPongKernels& pk, std::string& why) {
    return ::banz::core::experts::join6_pair_enable(kEp4LuNames, load_kern, facts, shared_mid_live, pk, why);
}

}  // namespace banz::dsv41
