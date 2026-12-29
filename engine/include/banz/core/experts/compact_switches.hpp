// SPDX-License-Identifier: Apache-2.0
#pragma once
// Switches and per step choices of the many row expert loop (bucket height, overlap, kickoff, turns).

#include "banz/core/chain/step_chain_opts.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/core/experts/compact_owner.hpp"

namespace banz::core::experts {

inline bool compact_moe_mme_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_DSV41_COMPACT_MOE_MME");
    return on;
}

inline uint32_t compact_moe_min_rows() noexcept {
    static const uint32_t v = ::banz::core::sw::in_range<uint32_t>("BANZ_DSV41_COMPACT_MOE_MIN_ROWS", 6ul, 2048ul,
        256u, ::banz::core::sw::Num::Loose);
    return v;
}

// Explicit BANZ_DSV41_COMPACT_MOE_M override (returns 0 when unset, "0", or "auto").
inline uint32_t compact_moe_bucket_m_override() noexcept {
    return ::banz::core::sw::one_of<uint32_t>("BANZ_DSV41_COMPACT_MOE_M", {8ul, 16ul, 32ul, 64ul, 128ul, 192ul,
                                              256ul, 512ul}, 0u);
}

// Small-expert M=4/M=8 compact sub-bucket & zero-gap kickoff for small-batch decode (rows <= 96)
// (`BANZ_DSV41_COMPACT_MOE_SMALL_M8`, default 0; "1" enables M=4 sub-bucket on 1..4-row experts,
// guarantees <=8-row experts never pad to M=16, and tightens Stage-1 kickoff to k_up=2/4).
inline bool compact_moe_small_m8_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_DSV41_COMPACT_MOE_SMALL_M8");
    return on;
}

// Per-layer hot-expert FP8 HBM bypass (`BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER`, default 0; "1"
// evaluates hot-FP8 eligibility per layer instead of rejecting globally when average k/n_local < min_pct,
// supporting skew-weighted variable k_L per layer and direct per-expert MXFP4->FP8 unpack skip).
inline bool compact_moe_hot_per_layer_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER");
    return on;
}

// Single-Loop 3-OP SRAM Pipelined MoE (`BANZ_DSV41_COMPACT_MOE_RMW3OP`, default 0; "1" runs per-expert
// Up(w1||w3) -> SRAM gu -> fused_mid -> SRAM act_f8 -> Down(w2) in ONE pipelined loop for rows <= 128,
// eliminating full-layer Up->Mid->Down barriers and HBM round-trips of gu and act_f8 while overlapping
// MME w2(k) with TPC unpack_w13(k+1) and MME w13(k+1) with TPC unpack_w2(k+1)).
inline bool compact_moe_rmw3op_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_DSV41_COMPACT_MOE_RMW3OP");
    return on;
}

// Auto-bucket M_exp selection when BANZ_DSV41_COMPACT_MOE_M is unset/0/auto:
//   rows >= 512 -> 128; rows >= 256 -> 64; rows > 128 -> 32; rows >= 64 -> 16 (8 when SMALL_M8=1 && rows <= 96); rows < 64 -> 8.
// Using M_exp=8 for rows < 64 ensures need_gu + total_scratch (~3.01 * cap * up_row_bytes) fits inside
// the moe_gu tail for rows=32/48 without falling back to the dense legacy MoE graph.
// When an explicit large prefill override (e.g. BANZ_DSV41_COMPACT_MOE_M=256 for b=2048) is active in a
// multi-bucket process, cap small decode buckets (rows < 512) to their auto tier so b=6..256 never bloat
// `cap` or spill into tail_scratch_alloc.
inline uint32_t compact_moe_bucket_m(uint32_t rows = 0u) noexcept {
    auto auto_m = [](uint32_t r) noexcept -> uint32_t {
        if (r == 0u || r >= 512u) return 128u;
        if (r >= 256u) return 64u;
        if (r > 128u) return 32u;
        if (r >= 64u) return (compact_moe_small_m8_on() && r <= 96u) ? 8u : 16u;
        return 8u;
    };
    const uint32_t explicit_m = compact_moe_bucket_m_override();
    if (explicit_m != 0u) {
        if (rows > 0u && rows < 512u) {
            const uint32_t am = auto_m(rows);
            if (explicit_m > am) return am;
        }
        return explicit_m;
    }
    return auto_m(rows);
}

// Dynamic Tight-M expert bucketing toggle (BANZ_DSV41_COMPACT_MOE_TIGHT_M):
// returns -1 when unset/auto (defaults ON whenever rows >= compact_moe_min_rows()),
// 0 when explicitly disabled, 1 when explicitly enabled.
inline int compact_moe_tight_m_override() noexcept {
    static const int v = ::banz::core::sw::digit<int>("BANZ_DSV41_COMPACT_MOE_TIGHT_M", '0', '1', -1);
    return v;
}

inline bool compact_moe_tight_m_on(uint32_t rows) noexcept {
    const int ov = compact_moe_tight_m_override();
    if (ov >= 0) return ov != 0;
    return rows >= compact_moe_min_rows();
}

// Defer fixed-bucket `lp.chain` preparation when Tight-M is ready (default ON; 0 forces eager prepare).
// Saves ~65-80 MiB of chain_slab HBM per bucket so multi-bucket decode/prefill never spills to host_shared.
inline bool compact_moe_lazy_fixed_chain_on() noexcept {
    return ::banz::core::sw::not_starts_zero("BANZ_DSV41_COMPACT_MOE_LAZY_FIXED_CHAIN");
}

inline bool tight_m_batch_rescale_on() noexcept {
    static const bool on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_TIGHT_M_BATCH_RESCALE");
    return on;
}

// True 4-slot Quad-SRAM TPC/MME ping-pong overlap via per-slot explicit SOBs
// (`BANZ_DSV41_COMPACT_MOE_TRUE_OVERLAP`, default 1 when FP8 Tight-M Dual-MME is active;
// set 0 to A/B against the legacy shared-SOB schedule).
inline bool compact_moe_true_overlap_on() noexcept {
    static const bool on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_COMPACT_MOE_TRUE_OVERLAP");
    return on;
}

// Fused dual-matrix w1+w3 MXFP4->FP8_143 SRAM unpack (mode 3, -1,080 launches/step on b=96, -2,040 on b=2048;
// default 1, set "0" to A/B against separate w1 + w3 unpack launches).
inline bool compact_moe_fused_unpack_w13_on() noexcept {
    static const bool on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_COMPACT_MOE_FUSED_UNPACK_W13");
    return on;
}

// 2-Expert Dual-Slot Batched SRAM Unpack + 4-GEMM B2B MME Burst (`BANZ_DSV41_COMPACT_MOE_PAIR_UNPACK`):
//   unset / "auto" (default): Down pair unpack enabled for ALL rows (packs 2 Down w2 experts into 1 Mode-3
//                             24-TPC launch while preserving full 4-slot Quad-SRAM ping-pong overlap,
//                             cutting -1,920 Down TPC launches/step on b=2048); Up 2-expert pair burst
//                             enabled when `rows <= 128` (packs 2 contiguous Up w1+w3 experts into 1 launch).
//   "0"                     : disabled (A/B baseline).
//   "1"                     : enabled (Down pair unpack for all rows; Up 2-expert pair burst for rows <= 128).
//   "2"                     : force both Up and Down 2-expert pair unpack at all rows.
inline int compact_moe_pair_unpack_override() noexcept {
    static const int v = ::banz::core::sw::digit<int>("BANZ_DSV41_COMPACT_MOE_PAIR_UNPACK", '0', '2', -1);
    return v;
}

inline bool compact_moe_pair_unpack_down_on(uint32_t /*rows*/) noexcept {
    const int ov = compact_moe_pair_unpack_override();
    if (ov == 0) return false;
    return true;
}

// CompactMoE Up-phase overlap (`BANZ_DSV41_CM_UP_OVERLAP`, default off; "1" turns it on):
//   The 2-expert Up pair burst writes all four Quad-SRAM slots, so each pair's unpack waits for the MMEs
//   of every slot: unpack and MME take turns. With the flag on, Up uses the per-expert dual unpack that
//   alternates SRAM halves (the path rows > 128 already use), so expert p+1 unpacks while expert p's
//   MMEs run. The Down pair is unchanged (it already alternates halves). Same kernels, same GEMMs.
inline bool parse_compact_moe_up_overlap(const char* v) noexcept {
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool compact_moe_up_overlap_on() noexcept {
    static const bool on = parse_compact_moe_up_overlap(std::getenv("BANZ_DSV41_CM_UP_OVERLAP"));
    return on;
}

// Pure Up pair-burst selector. `pair_override` is `compact_moe_pair_unpack_override()` (-1 auto, 0, 1, 2);
// the Up overlap flag wins over every pair setting.
inline constexpr bool choose_compact_moe_pair_unpack_up(int pair_override, bool up_overlap,
                                                        uint32_t rows) noexcept {
    if (up_overlap || pair_override == 0) return false;
    if (pair_override >= 2) return true;
    return rows <= 128u;
}

inline bool compact_moe_pair_unpack_up_on(uint32_t rows) noexcept {
    return choose_compact_moe_pair_unpack_up(compact_moe_pair_unpack_override(), compact_moe_up_overlap_on(),
                                             rows);
}

// CompactMoE turn overlap (`BANZ_DSV41_CM_TURN_OVERLAP`, bit mask, default 0 = off). At 48 rows the routed MoE is
// TPC bound, and the TPC waits at two turns while the MME runs its last Up GEMMs (trace build, rank 0, per layer,
// `ds8u/trace/turn_split.py`): before the fused mid (11.3 us) and at the stage-1 to stage-2 chain boundary (9.8 us).
//   bit 0 ("1"): the first cold Down pair unpack runs before the fused mid, into the SRAM half the last cold Up expert
//                does not read; the Down halves then alternate from there.
//   bit 1 ("2"): the stage-1 kickoff chain ends with the unpack of stage 2's first cold Up expert into the free half;
//                stage 2 starts with that expert's GEMMs. Stage 2 cannot start before stage 1 is done: each temp chain
//                ends with a tail that waits for every SOB it touched before control returns to the dispatch barrier
//                (`engine/src/hw_direct_scal.cpp:7882-7885`).
//   "3" sets both. Same kernels and GEMM inputs; only the op order and the SRAM half of a weight change: exact.
inline constexpr uint32_t kCmTurnEarlyDown    = 1u;
inline constexpr uint32_t kCmTurnStagePreload = 2u;
inline constexpr uint32_t kCmNoHalf           = 2u;  // the chain unpacked no cold Up expert
inline constexpr uint32_t kCmBothHalves       = 3u;  // Up pair bursts wrote both halves: none is free

inline uint32_t parse_cm_turn_overlap(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '3' || v[1] != '\0') return 0u;
    return static_cast<uint32_t>(v[0] - '0');
}

inline uint32_t cm_turn_overlap_mode() noexcept {
    static const uint32_t mode = []() noexcept {
        const uint32_t m = parse_cm_turn_overlap(std::getenv("BANZ_DSV41_CM_TURN_OVERLAP"));
        if (m != 0u) {
            std::fprintf(stderr, "[INFO] cm_turn_overlap: %u (early_down=%u, stage_preload=%u)\n", m,
                         (m & kCmTurnEarlyDown) ? 1u : 0u, (m & kCmTurnStagePreload) ? 1u : 0u);
        }
        return m;
    }();
    return mode;
}

// Per-step counts of BANZ_DSV41_CM_TURN_OVERLAP moves (rank 0 with BANZ_DSV41_PROF_STEP): stage-2 unpacks issued
// at the end of stage 1 (pre), those stage 2 took (used), and Down pair unpacks issued before the mid (early).
struct CmTurnProf {
    uint32_t turn_pre   = 0u;
    uint32_t turn_used  = 0u;
    uint32_t turn_early = 0u;

    void print_step(uint32_t rows) {
        if (cm_turn_overlap_mode() != 0u) {
            std::fprintf(stderr, "[PROF_CM_TURN] rows=%u pre=%u used=%u early=%u\n", rows, turn_pre, turn_used,
                         turn_early);
        }
        *this = CmTurnProf{};
    }
};

// SRAM half of the p-th cold expert of a chain whose first cold expert sits in `first_half` (first_half 0 is today's
// `alternate ? (p & 1) : 0` for Up, Down and the odd Down tail).
inline constexpr uint32_t cm_cold_half(uint32_t p, bool alternate, uint32_t first_half) noexcept {
    return alternate ? ((p + first_half) & 1u) : (first_half & 1u);
}

inline constexpr uint32_t cm_last_up_half(uint32_t cold_cnt, bool alternate, uint32_t first_half) noexcept {
    return (cold_cnt == 0u) ? kCmNoHalf : cm_cold_half(cold_cnt - 1u, alternate, first_half);
}

// Half an unpack may write while the last cold Up expert's GEMMs still read theirs.
inline constexpr uint32_t cm_free_half(uint32_t last_half) noexcept {
    return (last_half == kCmNoHalf) ? 0u : ((last_half + 1u) & 1u);
}

// Stage 1 to stage 2 hand-off: the expert group whose W1 and W3 stage 1 already unpacked, and their half.
struct CmUpPreload {
    bool     valid = false;
    uint32_t gi    = 0u;
    uint32_t half  = 0u;
};

// Which chains of a CompactMoE layer hand the stage preload on: the stage-1 head feeds the next chain; a kUpOnly chain
// (three-stage kickoff middle, or an Up sub-chain) takes the one before it and feeds the next; the Up tails take.
struct CmTurnRole {
    bool feeds = false;
    bool takes = false;
};

inline constexpr CmTurnRole cm_turn_role(bool up_head, bool up_only, bool up_tail) noexcept {
    return CmTurnRole{up_head || up_only, up_only || up_tail};
}

struct CmUpTurnIn {
    uint32_t    mode          = 0u;
    bool        feeds_stage2  = false;  // stage-1 kickoff chain followed by an Up tail chain
    bool        is_tail       = false;  // this chain is the Up tail that follows stage 1
    bool        single_half   = false;  // per-expert dual unpacks (no Up pair burst over both halves)
    bool        quad          = false;  // two distinct SRAM halves exist
    uint32_t    cold_cnt      = 0u;
    bool        alternate     = false;  // cold experts alternate halves
    bool        next_ok       = false;  // stage 2 has a cold first expert and two halves
    uint32_t    first_cold_gi = 0u;
    bool        has_first_cold = false;
    CmUpPreload pre{};
};

struct CmUpTurn {
    uint32_t first_half   = 0u;
    bool     consume      = false;  // skip the unpack of the first cold expert: stage 1 did it
    bool     emit_preload = false;  // end this chain with the next stage's first cold unpack
    uint32_t preload_half = 0u;
    uint32_t last_half    = kCmNoHalf;
};

inline constexpr CmUpTurn cm_plan_up_turn(const CmUpTurnIn& in) noexcept {
    CmUpTurn t{};
    const bool on = (in.mode & kCmTurnStagePreload) != 0u && in.single_half && in.quad;
    if (on && in.is_tail && in.has_first_cold && in.pre.valid && in.pre.gi == in.first_cold_gi) {
        t.consume    = true;
        t.first_half = in.pre.half & 1u;
    }
    t.last_half = in.single_half ? cm_last_up_half(in.cold_cnt, in.alternate, t.first_half) : kCmBothHalves;
    if (on && in.feeds_stage2 && in.next_ok) {
        t.emit_preload = true;
        t.preload_half = cm_free_half(t.last_half);
    }
    return t;
}

struct CmDnTurnIn {
    uint32_t mode         = 0u;
    bool     mid_and_down = false;  // the fused mid and the Down GEMMs are in this chain
    bool     explicit_up  = false;  // Up used per-slot SOBs, so a slot's last Up GEMMs can be waited on alone
    bool     same_banks   = false;  // Down slots are the Up slots
    bool     alternate    = false;  // cold Down pairs alternate halves
    bool     pair_ok      = false;  // the first cold pair goes out as one 2-expert pair unpack
    uint32_t cold_pairs   = 0u;
    uint32_t up_last_half = kCmNoHalf;
};

struct CmDnTurn {
    bool     early      = false;  // first cold Down pair unpack goes before the fused mid
    uint32_t first_half = 0u;
};

inline constexpr CmDnTurn cm_plan_dn_turn(const CmDnTurnIn& in) noexcept {
    const bool ok = (in.mode & kCmTurnEarlyDown) != 0u && in.mid_and_down && in.explicit_up && in.same_banks &&
                    in.alternate && in.pair_ok && in.cold_pairs > 0u && in.up_last_half != kCmBothHalves;
    return ok ? CmDnTurn{true, cm_free_half(in.up_last_half)} : CmDnTurn{};
}

// Fused post-Up-MME Up-Rescale + Clamped SwiGLU + UE8M0 Q32 + FP8_143 row-quant pass
// (`BANZ_DSV41_COMPACT_MOE_FUSED_MID`, default 1; set "0" to A/B against unfused 3-pass sequence).
inline bool compact_moe_fused_mid_on() noexcept {
    static const bool on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_COMPACT_MOE_FUSED_MID");
    return on;
}

// Fused Phase-1 BF16 Gather + exact FP8_143 row-quant pass
// (`BANZ_DSV41_COMPACT_MOE_FUSED_GATHER_F8`, default 1; set "0" to A/B against unfused 2-pass sequence).
inline bool compact_moe_fused_gather_f8_on() noexcept {
    static const bool on = ::banz::core::sw::not_starts_zero("BANZ_DSV41_COMPACT_MOE_FUSED_GATHER_F8");
    return on;
}

using ::banz::core::chain::compact_moe_temp_ecb_fast_compile_on;

inline constexpr uint32_t kCompactMoeKickoffAuto = 0xFFFFFFFFu;

// Two-stage kickoff pipelining for Tight-M async temp-chain dispatch (`BANZ_DSV41_COMPACT_MOE_KICKOFF_E`):
//   "auto" / unset (default) -> splits [0, n_eg) into a small kickoff sub-chain [0, k0) + tail [k0, n_eg)
//                               when `can_async_main && n_eg >= 24`, so GPU begins executing the heaviest
//                               k0 experts immediately while CPU compiles the remaining (n_eg - k0) experts!
//   "0"                      -> disabled (single monolithic temp-chain per layer for A/B).
//   N in [2..64]             -> explicit even kickoff expert count.
inline uint32_t compact_moe_kickoff_experts() noexcept {
    static const uint32_t cfg = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_KICKOFF_E");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) {
            return kCompactMoeKickoffAuto;
        }
        if (std::strcmp(v, "0") == 0) return 0u;
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(v, &endp, 10);
        if (endp == v || *endp != '\0' || parsed < 2ul) return 0u;
        const uint32_t clamped = static_cast<uint32_t>(std::min<unsigned long>(parsed, 64ul));
        return clamped & ~1u;
    }();
    return cfg;
}

// Pure kickoff split selector returning `k0` in [0, n_eg): 0 means single monolithic chain.
// Always picks an even `k0` (preserves Dual-MME pairing) with at least 8 experts left in the tail.
inline constexpr uint32_t choose_compact_moe_kickoff_k0(uint32_t n_eg, uint32_t cfg_val) noexcept {
    if (cfg_val == 0u || n_eg < 24u) return 0u;
    uint32_t k0 = 0u;
    if (cfg_val == kCompactMoeKickoffAuto) {
        // ~20% of active experts, rounded up to even and clamped to [8..16]:
        //   b=96  (n_eg ~ 75) -> k0 = 16 (GPU ~290 us hides ~185 us tail compile)
        //   b=2048 (n_eg = 96) -> k0 = 16 (GPU ~650 us hides ~350 us tail compile)
        k0 = ((n_eg + 4u) / 5u + 1u) & ~1u;
        if (k0 < 8u) k0 = 8u;
        if (k0 > 16u) k0 = 16u;
    } else {
        k0 = cfg_val & ~1u;
    }
    if (k0 < 2u || k0 + 8u > n_eg) return 0u;
    return k0;
}

// Phase-split async pipelining mode for Tight-M (`BANZ_DSV41_COMPACT_MOE_PHASE_SPLIT`, default 2):
//   0 -> disabled (legacy expert-split kickoff or single monolithic chain)
//   1 -> 3-stage Phase-Split:
//          Stage 1: `gather_f8` (all rows) + `Up[0 .. k_up)`
//          Stage 2: `Up[k_up .. n_eg)` + `fused_mid` (all rows)
//          Stage 3: `Down[0 .. n_eg)` + `down_rescale` (all rows)
//   2 -> 2-stage Kickoff (default):
//          Stage 1: `gather_f8` (all rows) + `Up[0 .. k_up)` (~15-25 us exposed CPU compile)
//          Stage 2: `Up[k_up .. n_eg)` + `fused_mid` (all rows) + `Down[0 .. n_eg)` + `down_rescale` (all rows)
//        Cuts 120 -> 80 temp chains/step (-40 SCAL submits, -40 full-chip barriers) and allows
//        cold Down `w2` unpack to overlap behind `fused_mid` tail!
inline uint32_t compact_moe_phase_split_mode() noexcept {
    static const uint32_t v = ::banz::core::sw::digit<uint32_t>("BANZ_DSV41_COMPACT_MOE_PHASE_SPLIT", '0', '2', 2u);
    return v;
}

inline bool compact_moe_phase_split_on() noexcept {
    return compact_moe_phase_split_mode() != 0u;
}

// Pure Stage-1 `Up` kickoff expert count for 2/3-stage phase-split: returns even `k_up` in [2, n_eg - 4],
// or 0 to execute as a single monolithic chain.
inline constexpr uint32_t choose_compact_moe_phase_split_k_up(uint32_t n_eg,
                                                              uint32_t cfg_val,
                                                              bool small_m8 = false) noexcept {
    if (cfg_val == 0u || n_eg < (small_m8 ? 6u : 10u)) return 0u;
    uint32_t k_up = 0u;
    if (cfg_val == kCompactMoeKickoffAuto) {
        // Ultra-small Stage-1 kickoff so GPU starts in < 15 us while Stage 2 compiles 100% behind GPU:
        //   small_m8 && n_eg <= 28 -> k_up = 2 (zero-gap kickoff for b=24..96 small experts)
        //   n_eg in [10..36] (b=24..96, avg_act_e~26) -> k_up = 4 (9 TPC ops ~10 us exposed)
        //   n_eg in [37..64]                          -> k_up = 6 (13 TPC ops ~14 us exposed)
        //   n_eg >= 65       (b=2048, n_eg = 96)      -> k_up = 8 (17 TPC ops ~18 us exposed;
        //                                                ~240 us Stage-1 GPU hides Stage-2 compile)
        if (small_m8 && n_eg <= 28u) {
            k_up = 2u;
        } else if (n_eg <= (small_m8 ? 48u : 36u)) {
            k_up = 4u;
        } else if (n_eg <= 64u) {
            k_up = 6u;
        } else {
            k_up = 8u;
        }
    } else {
        k_up = cfg_val & ~1u;
    }
    if (k_up < 2u || k_up + 4u > n_eg) return 0u;
    return k_up;
}

// Opt-in scaled kickoff (`BANZ_DSV41_CM_KICKOFF_SCALE=1`, default off; "1" turns it on). Acts only on the auto
// kickoff of small-M decode layers. A 4-card 50 MHz device trace at 48 rows (12 to 16 experts per card and layer)
// shows the auto k_up=2 stage 1 runs about 71 us, while stage 2 starts 6 to 20 us + 8.6 to 9.4 us per expert after
// stage 1 starts, so the device waits about 62 to 72 us per layer for the stage-2 chain. One more kickoff expert
// adds about 23 us of device time and about 10 us of exposed compile, so stage 1 grows with the layer instead:
// k_up = even ceil(n_eg / 3), clamped to [2, min(10, n_eg - 4)]; below 6 experts the layer stays one chain.
inline bool parse_cm_kickoff_scale(const char* v) noexcept {
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool cm_kickoff_scale_on() noexcept {
    static const bool on = []() noexcept {
        const bool v = parse_cm_kickoff_scale(std::getenv("BANZ_DSV41_CM_KICKOFF_SCALE"));
        if (v) std::fprintf(stderr, "[INFO] cm_kickoff_scale: on (small-M auto kickoff k_up = even ceil(n_eg/3), 2..10)\n");
        return v;
    }();
    return on;
}

inline constexpr uint32_t choose_cm_kickoff_scaled_k_up(uint32_t n_eg) noexcept {
    if (n_eg < 6u) return 0u;
    const uint32_t cap  = std::min<uint32_t>(10u, n_eg - 4u) & ~1u;
    const uint32_t want = (((n_eg + 2u) / 3u) + 1u) & ~1u;
    return std::min(want, cap);
}

// Stage-1 kickoff selector at the call site: today's `choose_compact_moe_phase_split_k_up` unless `scale` is on, the
// layer is small-M and the kickoff count is auto (an explicit BANZ_DSV41_COMPACT_MOE_KICKOFF_E always wins).
inline constexpr uint32_t choose_cm_phase_k_up(uint32_t n_eg, uint32_t cfg_val, bool small_m8, bool scale) noexcept {
    if (scale && small_m8 && cfg_val == kCompactMoeKickoffAuto) return choose_cm_kickoff_scaled_k_up(n_eg);
    return choose_compact_moe_phase_split_k_up(n_eg, cfg_val, small_m8);
}

// Opt-in three-stage kickoff (`BANZ_DSV41_CM_KICKOFF_3STAGE=1`, default off; "1" turns it on). With the scaled
// kickoff, stage 1 of a 48-row layer holds about 10 Up experts, and every engine idles while the host builds and
// compiles all of it after the route read (about 31 us per layer). With the flag on, an auto small-M kickoff of 6 or
// more Up experts runs as two chains instead: gather + Up[0, 2) (a few us of compile), then Up[2, k_up), which
// compiles while the first chain runs. The last chain is today's stage 2. Same ops in the same order per expert; only
// chain boundaries move, at even expert counts.
inline constexpr uint32_t kCmKickoffHeadUp = 2u;

inline bool parse_cm_kickoff_3stage(const char* v) noexcept {
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool cm_kickoff_3stage_on() noexcept {
    static const bool on = []() noexcept {
        const bool v = parse_cm_kickoff_3stage(std::getenv("BANZ_DSV41_CM_KICKOFF_3STAGE"));
        if (v) std::fprintf(stderr, "[INFO] cm_kickoff_3stage: on (auto small-M kickoff of 6+ Up experts = gather + 2 Up, then the rest)\n");
        return v;
    }();
    return on;
}

// Stage-1 Up expert count: `kCmKickoffHeadUp` when the flag is on and an auto small-M kickoff holds 6 or more Up
// experts (stage 2 then holds Up[head, k_up)); otherwise `k_up`, today's two stages.
inline constexpr uint32_t choose_cm_kickoff_head(uint32_t k_up, uint32_t cfg_val, bool small_m8, bool on) noexcept {
    if (!on || !small_m8 || cfg_val != kCompactMoeKickoffAuto || k_up < 6u) return k_up;
    return kCmKickoffHeadUp;
}

} // namespace banz::core::experts
