// SPDX-License-Identifier: Apache-2.0
#pragma once
// Expert wave loop on the matrix engine (on-card FP8 wave MME MoE: pinned expert tables, resident wave ECBs, op9
// dedup tiers, on-card ECB patch). Carried out of the runner that includes it, at the same place, unchanged (owner
// ruling 12-24: move first, clean names after): it still reads the names the runner declares above the include.

// ---------------------------------------------------------------------------
// [Wave 15 Item #16 + #18] On-Card Dynamic FP8 Wave MME MoE Context
//   - Startup-pinned 256-expert base-address tables per layer (0 weight copies!)
//   - Resident HBM FP8 MME wave ECBs (U=8/64/128/256 for T=1/<=8/<=16/<=32)
//   - On-card 24-TPC `banz_patch_mme_ecb.o` + NULL_DESC 0x83FF + RMW BF16 ADD
//   - Mandatory Scheduler-ARC barrier (`kSeparateCcbDispatch`, P1-7) before MME
//   - [W19-STEP2-ARC-OP9] ABI v3 WaveOp9CtrlArena in hbm_shared for single-CCB
//     unbroken PreparedChain (`outer_bar=1, fences=0, pchains=1, ccb=256 B`)
// ---------------------------------------------------------------------------
struct Qwen4WaveMmeMoeCtx {
    // [Wave 24 R3-02] Lifted `kMaxWaveT` 32 -> 64 for deduped `op9` (`B=8xK=8` and `B=16xK=4` = `T=64`!),
    // while keeping non-dedup `op9` gated to `kMaxNonDedupWaveT = 32` (`32*8 = 256 <= kBanzArcMaxSlots`).
    static constexpr uint32_t kMaxNonDedupWaveT = 32u;
    static constexpr uint32_t kMaxWaveT         = 64u;

    struct Op9DedupTierLayout {
        uint32_t n_m8 = 0u;
        uint32_t n_m4 = 0u;
        uint32_t n_m2 = 0u;
        uint32_t n_m1 = 0u;
        constexpr uint32_t total_slots() const noexcept { return n_m8 + n_m4 + n_m2 + n_m1; }
        constexpr uint32_t total_rows() const noexcept {
            return 8u * n_m8 + 4u * n_m4 + 2u * n_m2 + n_m1;
        }
        constexpr bool is_dedup() const noexcept { return (n_m8 + n_m4 + n_m2) > 0u; }
    };

    // [Wave 23 + Wave 24 R3-02] Static Heterogeneous-M ABI v4/v5 slot tiers (`S <= 256`, overflow-safe):
    //   T=1:  8xM1 = 8 slots (8 rows, stays standard m_slot=1)
    //   T=8:  8xM8 + 12xM4 + 20xM2 + 64xM1 = 104 slots (216 rows)
    //   B=16: 12xM8 + 20xM4 + 36xM2 + 128xM1 = 196 slots (376 rows)
    //   T=32: 16xM8 + 28xM4 + 64xM2 + 148xM1 = 256 slots (516 rows; 256 slots == E -> 0 drops!)
    //   T=64: 48xM8 + 64xM4 + 80xM2 + 64xM1  = 256 slots (864 rows <= 1024; 100% dedup active!)
    static constexpr Op9DedupTierLayout compute_op9_dedup_tier_layout(uint32_t T, bool compact = banz::compact::enabled) noexcept {
        if (compact && (T == 16 || T == 32)) return {T * kTopK, 0u, 0u, 0u};
        if (T <= 1u)  return {0u, 0u, 0u, T * kTopK};
        if (T <= 3u)  return {0u, 0u, 8u, T * kTopK};
        if (T <= 4u)  return {0u, 4u, 8u, T * kTopK};
        if (T <= 8u)  return {8u, 12u, 20u, 64u};
        if (T <= 12u) return {10u, 16u, 28u, 96u};
        if (T <= 16u) return {12u, 20u, 36u, 128u};
        if (T <= 24u) return {8u, 12u, 20u, T * kTopK};
        if (T <= 32u) return {16u, 28u, 64u, 148u};
        if (T <= 64u) return {48u, 64u, 80u, 64u};
        return {0u, 0u, 0u, 0u};
    }

    // A het-M dedup layout can never drop a route iff it has at least one slot per route: the packer
    // (banz_moe_dedup_pack_f8_bf16.c step 3) consumes one slot per chunk and every chunk takes >= 1
    // route. T=64 (256 slots, 512 routes) fails this and is refused before launch.
    static constexpr bool op9_dedup_tier_route_safe(uint32_t T) noexcept {
        const Op9DedupTierLayout t = compute_op9_dedup_tier_layout(T);
        return t.is_dedup() && t.total_slots() >= T * kTopK;
    }

    // Host mirror of the packer's greedy tier assignment; returns routes that would be written -1.
    static uint32_t simulate_op9_dedup_drops(uint32_t T, const std::vector<int32_t>& ids_tk) {
        const Op9DedupTierLayout L = compute_op9_dedup_tier_layout(T);
        std::vector<uint32_t> cnt(kNumExperts, 0u);
        for (int32_t id : ids_tk) {
            if (id >= 0 && uint32_t(id) < kNumExperts) ++cnt[uint32_t(id)];
        }
        uint32_t u8 = 0u, u4 = 0u, u2 = 0u, u1 = 0u, dropped = 0u;
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            uint32_t rem = cnt[e];
            while (rem > 0u) {
                int tier = -1;
                auto pick = [&](std::initializer_list<int> order) {
                    for (int o : order) {
                        if ((o == 3 && u8 < L.n_m8) || (o == 2 && u4 < L.n_m4) ||
                            (o == 1 && u2 < L.n_m2) || (o == 0 && u1 < L.n_m1)) { tier = o; return; }
                    }
                };
                if (rem >= 5u)      pick({3, 2, 1, 0});
                else if (rem >= 3u) pick({2, 1, 0, 3});
                else if (rem == 2u) pick({1, 0, 2, 3});
                else                pick({0, 1, 2, 3});
                if (tier < 0) { dropped += rem; break; }
                const uint32_t m = (tier == 3) ? 8u : (tier == 2) ? 4u : (tier == 1) ? 2u : 1u;
                if (tier == 3) ++u8; else if (tier == 2) ++u4; else if (tier == 1) ++u2; else ++u1;
                rem -= std::min(rem, m);
            }
        }
        return dropped;
    }

    struct Op9ScratchView {
        uint64_t scratch_va = 0ULL;
        uint64_t bytes      = 0ULL;
        uint64_t v_slot_tok = 0ULL;
        uint64_t v_tok_slot = 0ULL;
        uint64_t v_slot_eid = 0ULL; // [Wave 23] INT32 [m_tot] per-row expert ID (-1 for pad/unused)
        uint64_t v_x_sc     = 0ULL;
        uint64_t v_mid_sc   = 0ULL;
        uint64_t v_x_bkt    = 0ULL;
        uint64_t v_gu_bkt   = 0ULL;
        uint64_t v_mid_bkt  = 0ULL;
        uint64_t v_dn_bkt   = 0ULL;
        uint32_t m_tot      = 0u;
        bool     dedup_mode = false;
        bool     in_sram    = false;
        bool valid_activations() const noexcept {
            return scratch_va != 0ULL && bytes != 0ULL &&
                   v_x_sc != 0ULL && v_mid_sc != 0ULL &&
                   v_x_bkt != 0ULL && v_gu_bkt != 0ULL && v_mid_bkt != 0ULL && v_dn_bkt != 0ULL;
        }
        bool valid() const noexcept {
            return valid_activations() && v_slot_tok != 0ULL && v_tok_slot != 0ULL &&
                   (!dedup_mode || v_slot_eid != 0ULL);
        }
    };

    // [W20 Die Lever #4] On-die 48 MiB SRAM candidate + explicit overlap guard for Op9ScratchView.
    // Any bounds violation, 64 KiB bottom-guard breach, or range overlap fails closed back to HBM!
    struct Op9SramCandidate {
        struct Range {
            uint64_t base  = 0ULL;
            uint64_t bytes = 0ULL;
        };
        bool                  allow_sram       = false;
        uint64_t              sram_base        = 0ULL;
        uint64_t              sram_total_bytes = 0ULL;
        uint64_t              region_base      = 0ULL;
        uint64_t              region_bytes     = 0ULL;
        std::array<Range, 6>  forbidden{};
        uint32_t              num_forbidden    = 0u;
    };

    struct Op9ScratchOffsets {
        uint64_t o_x_sc     = 0ULL;
        uint64_t o_mid_sc   = 0ULL;
        uint64_t o_x_bkt    = 0ULL;
        uint64_t o_gu_bkt   = 0ULL;
        uint64_t o_mid_bkt  = 0ULL;
        uint64_t o_dn_bkt   = 0ULL;
        uint64_t o_slot_eid = 0ULL;
        uint64_t o_slot_tok = 0ULL;
        uint64_t o_tok_slot = 0ULL;
        uint64_t total_b    = 0ULL;
    };

    // Tight per-T transient activation scratch layout for Qwen4 op9 (0.070 MiB @ T=1 .. 1.07 MiB @ T=16 .. 2.13 MiB @ T=32).
    static Op9ScratchOffsets compute_op9_scratch_offsets(uint32_t T,
                                                         uint32_t m_tot_override = 0u,
                                                         bool include_dedup_meta = false) noexcept {
        Op9ScratchOffsets o{};
        if (T == 0u || T > kMaxWaveT) return o;
        const uint64_t u_slots = (m_tot_override > 0u) ? uint64_t(m_tot_override) : (uint64_t(T) * kTopK);
        uint64_t off = 0ULL;
        auto bump = [&](uint64_t bytes) noexcept {
            const uint64_t p = align_up(off, 256ULL);
            off = p + align_up(std::max<uint64_t>(256ULL, bytes), 256ULL);
            return p;
        };
        o.o_x_sc    = bump(u_slots * 4ULL);
        o.o_mid_sc  = bump(u_slots * 4ULL);
        o.o_x_bkt   = bump(u_slots * kHidden);
        o.o_gu_bkt  = bump(u_slots * kMoeGateUp * 2ULL);
        o.o_mid_bkt = bump(u_slots * kMoeInter);
        o.o_dn_bkt  = bump(u_slots * kHidden * 2ULL);
        if (include_dedup_meta) {
            o.o_slot_eid = bump(u_slots * 4ULL);
            o.o_slot_tok = bump(u_slots * 4ULL);
            o.o_tok_slot = bump(uint64_t(T) * kTopK * 4ULL);
        }
        o.total_b   = align_up(off, 4096ULL);
        return o;
    }

    static uint64_t compute_op9_scratch_bytes(uint32_t T) noexcept {
        return compute_op9_scratch_offsets(T).total_b;
    }

    static bool try_bind_op9_sram_view(uint32_t T,
                                       const Op9SramCandidate& cand,
                                       Op9ScratchView& out_view,
                                       std::string* reason = nullptr,
                                       uint32_t m_tot_override = 0u,
                                       bool include_dedup_meta = false) noexcept {
        out_view = Op9ScratchView{};
        auto reject = [&](const char* msg) noexcept {
            if (reason) *reason = msg;
            return false;
        };
        if (!cand.allow_sram) return reject("sram disabled");
        if (cand.sram_base == 0ULL || cand.sram_total_bytes < (40ULL << 20)) {
            return reject("sram window unavailable or <40MiB");
        }
        const Op9ScratchOffsets off = compute_op9_scratch_offsets(T, m_tot_override, include_dedup_meta);
        if (off.total_b == 0ULL) return reject("invalid T out of [1..32]");
        constexpr uint64_t kGuardB = ge::kSramReservedBottom; // 64 KiB SCAL/ARC reserved bottom guard
        if (cand.region_base == 0ULL || (cand.region_base & 255ULL) != 0ULL) {
            return reject("unaligned or null sram region_base");
        }
        if (cand.region_base < cand.sram_base + kGuardB) {
            return reject("sram region_base below 64KiB bottom guard");
        }
        if (cand.region_bytes < off.total_b) {
            return reject("insufficient sram region_bytes");
        }
        const uint64_t sram_end = cand.sram_base + cand.sram_total_bytes;
        if (sram_end < cand.sram_base || cand.region_base > sram_end ||
            off.total_b > (sram_end - cand.region_base)) {
            return reject("sram region exceeds total sram window");
        }
        const uint32_t nf = std::min<uint32_t>(cand.num_forbidden, static_cast<uint32_t>(cand.forbidden.size()));
        for (uint32_t i = 0u; i < nf; ++i) {
            const auto& r = cand.forbidden[i];
            if (r.base != 0ULL && r.bytes != 0ULL &&
                banz_qwen4_p3::va_spans_overlap(cand.region_base, off.total_b, r.base, r.bytes)) {
                return reject("sram region overlaps existing sram allocation");
            }
        }
        const uint64_t sb = cand.region_base;
        out_view.scratch_va = sb;
        out_view.bytes      = off.total_b;
        out_view.v_x_sc     = sb + off.o_x_sc;
        out_view.v_mid_sc   = sb + off.o_mid_sc;
        out_view.v_x_bkt    = sb + off.o_x_bkt;
        out_view.v_gu_bkt   = sb + off.o_gu_bkt;
        out_view.v_mid_bkt  = sb + off.o_mid_bkt;
        out_view.v_dn_bkt   = sb + off.o_dn_bkt;
        if (include_dedup_meta) {
            out_view.v_slot_eid = sb + off.o_slot_eid;
            out_view.v_slot_tok = sb + off.o_slot_tok;
            out_view.v_tok_slot = sb + off.o_tok_slot;
            out_view.dedup_mode = true;
        }
        out_view.m_tot      = (m_tot_override > 0u) ? m_tot_override : (T * kTopK);
        out_view.in_sram    = true;
        return include_dedup_meta ? out_view.valid() : out_view.valid_activations();
    }

    struct WaveOp9OwnedArena {
        void*    scal_buf     = nullptr;
        uint32_t core_addr    = 0u;
        uint64_t dev_va       = 0ULL;
        uint32_t bytes        = 0u;
        uint32_t T            = 0u;
        uint32_t U            = 0u;
        uint32_t m_tot        = 0u;
        uint32_t gu_acts      = 1u;
        uint32_t dn_acts      = 1u;
        bool     dedup_active = false;
        bool     v5_active    = false; // [Wave 23 Stage 3B] fw_v1.2b ABI v5 128B ctrl block + active_slots
        bool     v5_dyn_patch = false; // [Wave 24 R57-04] Phase 2C V5_DYN_PATCH (slot_meta + BanzV5DynBase + tier_tbl)
        bool     v5_tier_tbl_ready = false; // True when per-engine tier_tbl[4] + 704B QMAN blobs are baked in tail
        bool     even_odd_2mme = false; // [Monster M1] BANZ_OP9_EVEN_ODD_2MME=1 independent 2-MME even/odd dispatch
        bool     wave_loop_single_op9 = false; // [Wave 26] BANZ_OP9_WAVELOOP=1 single-op9 wave loop on fw_v1.5
        uint32_t v5_active_slots_off = 0u; // Relative byte offset inside `scal_buf` (40 * 64 B)
        uint32_t v5_ctrl_region_off  = 0u; // Relative byte offset inside `scal_buf` (80 or 160 * 128 B)
        uint32_t v5_slot_meta_off    = 0u; // Relative byte offset inside `scal_buf` (40 * 1024 B when v5_dyn_patch)
        uint32_t v5_dyn_cfg_off      = 0u; // Relative byte offset inside `scal_buf` (160 * 64 B when v5_dyn_patch)
        uint32_t v5_tier_tbl_off     = 0u; // Relative byte offset inside `scal_buf` (2*2 * 64 B when v5_tier_tbl_ready)
        uint32_t v5_tier_qman_off    = 0u; // Relative byte offset inside `scal_buf` (2*2*4 * 704 B when v5_tier_tbl_ready)
        std::vector<uint8_t> v5_tail_image; // Tail bytes `[arena.total_bytes() .. bytes)` uploaded after base arena
        Op9DedupTierLayout tier{};
        ge::MmeDescriptorTemplate gu_tmpl{};
        ge::MmeDescriptorTemplate dn_tmpl{};
        std::array<ge::MmeDescriptorTemplate, 4> gu_tier_tmpls{}; // idx 0=M1, 1=M2, 2=M4, 3=M8
        std::array<ge::MmeDescriptorTemplate, 4> dn_tier_tmpls{};
        std::array<bool, 4>                      tier_ready{};
        banz_wave_mme::WaveOp9CtrlArena arena{};
        static constexpr size_t tier_idx_for_m(uint32_t m) noexcept {
            return (m == 8u) ? 3u : ((m == 4u) ? 2u : ((m == 2u) ? 1u : 0u));
        }
        const ge::MmeDescriptorTemplate& gu_tier_tmpl(uint32_t m) const noexcept {
            const size_t idx = tier_idx_for_m(m);
            return tier_ready[idx] ? gu_tier_tmpls[idx] : gu_tmpl;
        }
        const ge::MmeDescriptorTemplate& dn_tier_tmpl(uint32_t m) const noexcept {
            const size_t idx = tier_idx_for_m(m);
            return tier_ready[idx] ? dn_tier_tmpls[idx] : dn_tmpl;
        }
        uint32_t v5_active_slots_core_addr(uint32_t l) const noexcept {
            return (v5_active && l < kNumLayers) ? (core_addr + v5_active_slots_off + l * 64u) : 0u;
        }
        uint64_t v5_active_slots_dev_va(uint32_t l) const noexcept {
            return (v5_active && l < kNumLayers) ? (dev_va + uint64_t(v5_active_slots_off) + uint64_t(l) * 64ULL) : 0ULL;
        }
        uint32_t v5_ctrl_rel_off(uint32_t l, uint32_t w, uint32_t e = 0u) const noexcept {
            const uint32_t slot = v5_tier_tbl_ready ? ((l * 2u + w) * 2u + e) : (l * 2u + w);
            return v5_ctrl_region_off + slot * banz_w19_arc_auth::kBanzArcCtrlStrideV5;
        }
        uint32_t v5_ctrl_core_addr(uint32_t l, uint32_t w, uint32_t e = 0u) const noexcept {
            return (v5_active && l < kNumLayers && w < 2u && e < 2u) ? (core_addr + v5_ctrl_rel_off(l, w, e)) : 0u;
        }
        uint32_t v5_slot_meta_core_addr(uint32_t l) const noexcept {
            return (v5_active && v5_dyn_patch && l < kNumLayers)
                       ? (core_addr + v5_slot_meta_off + l * 1024u) : 0u;
        }
        uint32_t v5_dyn_cfg_core_addr(uint32_t l, uint32_t w, uint32_t e = 0u) const noexcept {
            const uint32_t slot = v5_tier_tbl_ready ? ((l * 2u + w) * 2u + e) : (l * 2u + w);
            return (v5_active && v5_dyn_patch && l < kNumLayers && w < 2u && e < 2u)
                       ? (core_addr + v5_dyn_cfg_off + slot * 64u) : 0u;
        }
        uint32_t v5_tier_tbl_core_addr(uint32_t w, uint32_t e) const noexcept {
            return (v5_tier_tbl_ready && w < 2u && e < 2u)
                       ? (core_addr + v5_tier_tbl_off + (w * 2u + e) * 64u) : 0u;
        }
        uint64_t v5_tier_tbl_dev_va(uint32_t w, uint32_t e) const noexcept {
            return (v5_tier_tbl_ready && w < 2u && e < 2u)
                       ? (dev_va + uint64_t(v5_tier_tbl_off) + uint64_t(w * 2u + e) * 64ULL) : 0ULL;
        }
        ge::WaveOp9SobPatchFn
        make_v5_sob_patch_callback(uint32_t l, uint32_t w) {
            return [this, l, w](uint8_t sob_dcore, uint16_t sob_id,
                                uint16_t sob_target, bool wait_sob) -> bool {
                if (!v5_active || l >= kNumLayers || w >= 2u) return false;
                const uint32_t base_b = arena.total_bytes();
                const uint32_t n_eng = v5_tier_tbl_ready ? 2u : 1u;
                for (uint32_t e = 0u; e < n_eng; ++e) {
                    const uint32_t rel = v5_ctrl_rel_off(l, w, e);
                    if (rel < base_b) return false;
                    const size_t toff = size_t(rel - base_b);
                    if (toff + sizeof(banz_w19_arc_auth::BanzMoeCtrlBlockV5Host) > v5_tail_image.size()) {
                        return false;
                    }
                    banz_w19_arc_auth::BanzMoeCtrlBlockV5Host c{};
                    std::memcpy(&c, v5_tail_image.data() + toff, sizeof(c));
                    c.sob_dcore  = sob_dcore;
                    c.wait_sob   = wait_sob ? 1u : 0u;
                    c.sob_id     = sob_id;
                    c.sob_target = sob_target;
                    std::memcpy(v5_tail_image.data() + toff, &c, sizeof(c));
                }
                return true;
            };
        }
        bool valid() const noexcept {
            return scal_buf != nullptr && core_addr != 0u && dev_va != 0ULL &&
                   bytes != 0u && arena.initialized();
        }
    };

    struct ResidentWaveBucket {
        uint32_t U          = 0u;
        uint32_t m_slot     = 0u;
        bool     is_splitk  = true;
        bool     use_rmw_dn = false;
        uint64_t scratch_va = 0ULL;
        banz_moe_mme::StaticEcbImage  gu_img{};
        banz_moe_mme::StaticEcbImage  dn_img{};
        banz_wave_mme::WaveMmeEcbPlan gu_plan{};
        banz_wave_mme::WaveMmeEcbPlan dn_plan{};
        ge::HbmAlloc                  gu_rec_hbm{};
        ge::HbmAlloc                  dn_rec_hbm{};
        bool valid() const noexcept {
            return gu_img.valid() && dn_img.valid() &&
                   gu_plan.valid() && dn_plan.valid() &&
                   gu_rec_hbm.valid() && dn_rec_hbm.valid();
        }
    };

    struct CachedSingleCcbStage {
        banz_moe_mme::StaticEcbImage       patch_img{};
        banz_wave_mme::WavePatchTpcEcbMeta patch_meta{};
        std::vector<uint8_t>               single_ccb;
        bool valid() const noexcept {
            return patch_img.valid() && !single_ccb.empty() && patch_meta.active_tpcs > 0u;
        }
    };

    // [Wave 17 Embedded Path A] Whole-model single-CCB embedded bucket for fixed `(T, is_splitk, topk_ids_va)`:
    //   - `U = T * kTopK`, `m_slot = 1`, `m_tot = U`: ZERO host D2H/H2D of `s_topk_ids` / `s_topk_w`!
    //   - 1 shared `(gu_img, dn_img)` pair in `hbm_shared` (strictly WAR+RAW race-free across all 40L via
    //     outer `DISPATCH_BARRIER` + `FENCE_WAIT(61, 1)`!)
    //   - 40 per-layer signaling TPC patcher pairs `(gu_patch_img[l], dn_patch_img[l])` targeting
    //     `embed_sched_fence.sob_addr64()` (`sm=1`, slot_offset=12, fence_id=61, compute1 scheduler!).
    struct EmbeddedWaveBucket {
        uint32_t T           = 0u;
        uint32_t U           = 0u;
        uint32_t m_slot      = 1u;
        bool     is_splitk   = true;
        uint64_t topk_ids_va = 0ULL;
        uint64_t scratch_va  = 0ULL;
        banz_moe_mme::StaticEcbImage  gu_img{};
        banz_moe_mme::StaticEcbImage  dn_img{};
        banz_wave_mme::WaveMmeEcbPlan gu_plan{};
        banz_wave_mme::WaveMmeEcbPlan dn_plan{};
        ge::HbmAlloc                  gu_rec_hbm{};
        ge::HbmAlloc                  dn_rec_hbm{};
        std::array<banz_moe_mme::StaticEcbImage, kNumLayers>       gu_patch_img{};
        std::array<banz_moe_mme::StaticEcbImage, kNumLayers>       dn_patch_img{};
        std::array<banz_wave_mme::WavePatchTpcEcbMeta, kNumLayers> gu_patch_meta{};
        std::array<banz_wave_mme::WavePatchTpcEcbMeta, kNumLayers> dn_patch_meta{};
        uint64_t v_slot_tok = 0ULL;
        uint64_t v_tok_slot = 0ULL;
        uint64_t v_x_sc     = 0ULL;
        uint64_t v_mid_sc   = 0ULL;
        uint64_t v_x_bkt    = 0ULL;
        uint64_t v_x_k128   = 0ULL;
        uint64_t v_gu_bkt   = 0ULL;
        uint64_t v_mid_bkt  = 0ULL;
        uint64_t v_mid_k128 = 0ULL;
        uint64_t v_dn_bkt   = 0ULL;
        uint64_t v_part     = 0ULL;
        bool valid() const noexcept {
            if (T == 0u || U == 0u || !gu_img.valid() || !dn_img.valid() ||
                !gu_plan.valid() || !dn_plan.valid() ||
                !gu_rec_hbm.valid() || !dn_rec_hbm.valid()) {
                return false;
            }
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                if (!gu_patch_img[l].valid() || !dn_patch_img[l].valid() ||
                    gu_patch_meta[l].active_tpcs == 0u || dn_patch_meta[l].active_tpcs == 0u) {
                    return false;
                }
            }
            return true;
        }
    };

    banz_moe_mme::ScalPoolHelper pool{};
    bool pool_ready       = false;
    bool tables_ready     = false;
    bool warned_fallback  = false;
    bool warned_embed_fb  = false;
    bool warned_op9_fb    = false;
    bool card_poisoned    = false; // [audit W16 P1-3] Set on Path A wait_compute_cg timeout (never free in-flight buffers!)
    bool embed_enabled    = false; // [Wave 17] True when compute1 embed_sched_fence is ready & unpoisoned
    banz_wave_mme::WaveSchedFenceHandle sched_fence{};       // compute0 standalone Path A (slot_offset=4, fence_id=62)
    banz_wave_mme::WaveSchedFenceHandle embed_sched_fence{}; // compute1 embedded 40L Path A (slot_offset=12, fence_id=61)
    banz_wave_mme::WaveMmeDispatchMode  dispatch_mode = banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch;
    ge::HbmAlloc tbl_arena{};
    ge::HbmAlloc scratch{};
    ge::HbmAlloc op9_route_hbm{}; // [W20 Die Lever #4] Persistent 4 KiB HBM identity tables (never clobbered by SRAM reuse!)
    uint64_t op9_route_uploaded_va      = 0ULL;
    uint32_t op9_route_uploaded_T       = 0u;
    uint64_t routing_tables_uploaded_va = 0ULL; // [audit W17 P1-1] scratch.dev_va where static embedded routing tables were uploaded
    uint64_t uploaded_slot_tok_offset = 0, uploaded_tok_slot_offset = 0;
    uint32_t routing_tables_uploaded_T  = 0u;   // [audit W17 P1-1] max T covered by uploaded static embedded routing tables
    std::array<banz_wave_mme::PinnedExpertAddrTable, kNumLayers> pinned_gu_tbls{};
    std::array<banz_wave_mme::PinnedExpertAddrTable, kNumLayers> pinned_dn_tbls{};
    std::array<uint64_t, kNumLayers> layer_gu_tbl_va{};
    std::array<uint64_t, kNumLayers> layer_dn_tbl_va{};
    std::array<uint64_t, kNumLayers> layer_gu_exp0_va{};
    std::array<uint64_t, kNumLayers> layer_dn_exp0_va{};
    std::unordered_map<uint64_t, ResidentWaveBucket>   buckets;
    std::unordered_map<uint64_t, CachedSingleCcbStage> single_ccb_stages;
    std::unordered_map<uint64_t, EmbeddedWaveBucket>   embed_buckets;
    uint64_t embed_bucket_epoch      = 1ULL; // Bumped whenever embedded wave/patch ECBs are evicted
    uint64_t op9_scratch_epoch       = 1ULL; // Bumped whenever op9 scratch VA moves
    uint32_t op9_nonce_gen           = 1u;   // Monotonic nonce generator for WaveOp9CtrlArena
    uint64_t bound_kernel_epoch      = 0ULL;
    uint64_t layers_dispatched       = 0ULL;
    uint64_t wave_ecb_hits           = 0ULL;
    uint64_t wave_ecb_builds         = 0ULL;
    uint64_t single_ccb_dispatches   = 0ULL;
    uint64_t separate_ccb_dispatches = 0ULL;
    uint64_t embed_ccbs_compiled     = 0ULL;
    uint64_t op9_ccbs_compiled       = 0ULL;
    uint64_t scal_quarantined_bytes  = 0ULL; // [audit W16 P1-3] Quarantined in-flight Path A/op9 SCAL bytes

    [[nodiscard]] bool can_embed_path_a(const ge::DirectScalCard& card) const noexcept {
        return pool_ready && tables_ready && embed_enabled &&
               !card_poisoned && !card.poisoned() &&
               embed_sched_fence.valid() && card.tpc_sink_sob_lbw() != 0u;
    }

    [[nodiscard]] bool can_use_arc_op9(const ge::DirectScalCard& card) const noexcept {
        return pool_ready && tables_ready && !card_poisoned && !card.poisoned() &&
               pool.hbm_shared_pool != nullptr;
    }

    static void extract_tmpl_act_delta_bs(const ge::MmeDescriptorTemplate& tmpl,
                                          std::vector<int64_t>& out_db_e0,
                                          std::vector<int64_t>& out_db_e1) {
        out_db_e0.clear();
        out_db_e1.clear();
        if (!tmpl.descs.empty()) {
            std::vector<const ge::MmeEngineDesc*> pe[2];
            for (const auto& ed : tmpl.descs) {
                if (ed.engine_id < 2u) pe[ed.engine_id].push_back(&ed);
            }
            for (uint32_t e = 0u; e < 2u; ++e) {
                std::sort(pe[e].begin(), pe[e].end(),
                          [](const ge::MmeEngineDesc* a, const ge::MmeEngineDesc* b) {
                              return a->activation < b->activation;
                          });
            }
            const size_t n_act = std::max<size_t>(1u, std::max(pe[0].size(), pe[1].size()));
            out_db_e0.resize(n_act, tmpl.delta_b);
            out_db_e1.resize(n_act, tmpl.delta_b);
            for (size_t a = 0u; a < pe[0].size(); ++a) out_db_e0[a] = tmpl.delta_b + pe[0][a]->delta_b;
            for (size_t a = 0u; a < pe[1].size(); ++a) out_db_e1[a] = tmpl.delta_b + pe[1][a]->delta_b;
        } else {
            out_db_e0.push_back(tmpl.delta_b);
            out_db_e1.push_back(tmpl.delta_b);
        }
    }

    void free_op9_arena_buf(void*& scal_buf, uint32_t& bytes, bool can_free) noexcept {
        if (!scal_buf) {
            bytes = 0u;
            return;
        }
        if (can_free && !card_poisoned && pool.api.scal_free_buffer) {
            reinterpret_cast<FnScalFreeBuf>(pool.api.scal_free_buffer)(scal_buf);
        } else {
            scal_quarantined_bytes += uint64_t(bytes);
        }
        scal_buf = nullptr;
        bytes = 0u;
    }

    [[nodiscard]] bool ensure_op9_route_tables_hbm(
        ge::DirectScalCard& card,
        uint32_t T,
        const std::function<bool(const void*, uint64_t, size_t)>& h2d_fn,
        uint64_t& out_slot_tok,
        uint64_t& out_tok_slot,
        std::string* err = nullptr) {
        out_slot_tok = 0ULL;
        out_tok_slot = 0ULL;
        constexpr uint32_t kMaxRoutes = kMaxNonDedupWaveT * kTopK; // 256 (non-dedup identity routing)
        const uint64_t kTblBytes  = align_up(uint64_t(kMaxRoutes) * 4ULL, 256ULL); // 1024 B
        const uint64_t kNeedBytes = align_up(2ULL * kTblBytes, 4096ULL);           // 4096 B
        if (!op9_route_hbm.valid() || op9_route_hbm.bytes < kNeedBytes) {
            op9_route_uploaded_va = 0ULL;
            op9_route_uploaded_T  = 0u;
            if (op9_route_hbm.valid()) card.free_hbm(op9_route_hbm);
            op9_route_hbm = card.alloc_hbm(kNeedBytes, err);
            if (!op9_route_hbm.valid()) return false;
        }
        const uint64_t rb = op9_route_hbm.dev_va;
        if (op9_route_uploaded_va != rb || op9_route_uploaded_T < T) {
            std::array<int32_t, kMaxRoutes> st_tbl{};
            std::array<int32_t, kMaxRoutes> ts_tbl{};
            for (uint32_t r = 0u; r < kMaxRoutes; ++r) {
                st_tbl[r] = static_cast<int32_t>(r / kTopK);
                ts_tbl[r] = static_cast<int32_t>(r);
            }
            if (!h2d_fn ||
                !h2d_fn(st_tbl.data(), rb, st_tbl.size() * sizeof(int32_t)) ||
                !h2d_fn(ts_tbl.data(), rb + kTblBytes, ts_tbl.size() * sizeof(int32_t))) {
                op9_route_uploaded_va = 0ULL;
                op9_route_uploaded_T  = 0u;
                if (err) *err = "failed uploading persistent HBM op9 identity routing tables";
                return false;
            }
            op9_route_uploaded_va = rb;
            op9_route_uploaded_T  = kMaxNonDedupWaveT;
        }
        out_slot_tok = rb;
        out_tok_slot = rb + kTblBytes;
        return true;
    }

    [[nodiscard]] bool ensure_op9_scratch(
        ge::DirectScalCard& card,
        uint32_t T,
        const std::function<bool(const void*, uint64_t, size_t)>& h2d_fn,
        Op9ScratchView& out_view,
        std::string* err = nullptr,
        const Op9SramCandidate* sram_cand = nullptr,
        bool want_dedup = false) {
        out_view = Op9ScratchView{};
        if (!can_use_arc_op9(card) || T == 0u || T > kMaxWaveT || (!want_dedup && T > kMaxNonDedupWaveT) ||
            (want_dedup && !op9_dedup_tier_route_safe(T))) {
            if (err) *err = "ensure_op9_scratch: context unavailable or T out of [1..64] (non-dedup <= 32)";
            return false;
        }
        const Op9DedupTierLayout d_tier = want_dedup ? compute_op9_dedup_tier_layout(T)
                                                     : Op9DedupTierLayout{0u, 0u, 0u, T * kTopK};
        const bool use_dedup_meta = want_dedup && d_tier.is_dedup();
        const uint32_t m_tot_req  = use_dedup_meta ? d_tier.total_rows() : (T * kTopK);
        // [W20 Die Lever #4] Prefer Gaudi 2's 48 MiB on-die SRAM for transient per-layer activation
        // scratch (v_x_sc, v_mid_sc, v_x_bkt, v_gu_bkt, v_mid_bkt, v_dn_bkt: only 0.070-2.13 MiB!)
        // when strictly verified disjoint from all existing SRAM allocations, keeping static identity
        // routing tables (v_slot_tok, v_tok_slot) in persistent 4 KiB HBM (`op9_route_hbm`) so prefill
        // FlashAttn / Card-5 reuse of `sram_free_tail_va` can NEVER clobber them! Fail closed to HBM!
        if (sram_cand && sram_cand->allow_sram) {
            Op9ScratchView sram_v{};
            if (try_bind_op9_sram_view(T, *sram_cand, sram_v, nullptr, m_tot_req, use_dedup_meta)) {
                if (use_dedup_meta) {
                    out_view = sram_v;
                    return out_view.valid();
                }
                uint64_t st_va = 0ULL, ts_va = 0ULL;
                if (ensure_op9_route_tables_hbm(card, T, h2d_fn, st_va, ts_va, err)) {
                    sram_v.v_slot_tok = st_va;
                    sram_v.v_tok_slot = ts_va;
                    out_view = sram_v;
                    return out_view.valid();
                }
            }
        }
        constexpr uint64_t kMaxMTot = banz::compact::enabled ? 2048ULL : 1024ULL;
        constexpr uint64_t kMaxRoutes = uint64_t(kMaxWaveT) * kTopK;
        uint64_t off = 0ULL;
        auto alloc_off = [&](uint64_t bytes) noexcept {
            const uint64_t r = off;
            off += align_up(std::max<uint64_t>(256ULL, bytes), 256ULL);
            return r;
        };
        const uint64_t o_exp_ids       = alloc_off(uint64_t(banz_wave_mme::kMaxWaveSlots) * 4ULL);
        const uint64_t o_slot_tok      = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_slot_exp      = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_slot_rw       = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_tok_slot      = alloc_off(kMaxRoutes * 4ULL);
        const uint64_t o_tok_w         = alloc_off(kMaxRoutes * 4ULL);
        (void)o_exp_ids; (void)o_slot_rw; (void)o_tok_w;
        const uint64_t o_x_sc          = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_mid_sc        = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_x_bkt         = alloc_off(kMaxMTot * kHidden);
        const uint64_t o_x_k128        = alloc_off(kMaxMTot * kHidden);
        const uint64_t o_gu_bkt        = alloc_off(kMaxMTot * kMoeGateUp * 2ULL);
        const uint64_t o_mid_bkt       = alloc_off(kMaxMTot * kMoeInter);
        const uint64_t o_mid_k128      = alloc_off(kMaxMTot * kMoeInter);
        const uint64_t o_dn_bkt        = alloc_off(kMaxMTot * kHidden * 2ULL);
        const uint64_t part_gu_sz      = kMaxMTot * kMoeGateUp * (kHidden / 128u) * 2ULL;
        const uint64_t part_dn_sz      = kMaxMTot * kHidden * (kMoeInter / 128u) * 2ULL;
        const uint64_t o_part          = alloc_off(std::max(part_gu_sz, part_dn_sz));
        (void)o_x_k128; (void)o_mid_k128; (void)o_part;
        const uint64_t o_emb_slot_tok  = alloc_off(kMaxRoutes * 4ULL);
        const uint64_t o_emb_tok_slot  = alloc_off(kMaxRoutes * 4ULL);

        if (!scratch.valid() || scratch.bytes < off) {
            routing_tables_uploaded_va = 0ULL;
            routing_tables_uploaded_T  = 0u;
            clear_ecb_cache(card, /*clear_embedded=*/true);
            if (scratch.valid()) card.free_hbm(scratch);
            scratch = card.alloc_hbm(align_up(off, 4096ULL), err);
            if (!scratch.valid()) return false;
            ++op9_scratch_epoch;
        }
        const uint64_t sb = scratch.dev_va;
        if (!use_dedup_meta &&
            !ensure_embedded_routing_tables_uploaded(sb, o_emb_slot_tok, o_emb_tok_slot, T, h2d_fn, err)) {
            return false;
        }
        out_view.scratch_va = sb;
        out_view.bytes      = scratch.bytes;
        out_view.v_slot_tok = use_dedup_meta ? (sb + o_slot_tok) : (sb + o_emb_slot_tok);
        out_view.v_tok_slot = use_dedup_meta ? (sb + o_tok_slot) : (sb + o_emb_tok_slot);
        out_view.v_slot_eid = use_dedup_meta ? (sb + o_slot_exp) : 0ULL;
        out_view.v_x_sc     = sb + o_x_sc;
        out_view.v_mid_sc   = sb + o_mid_sc;
        out_view.v_x_bkt    = sb + o_x_bkt;
        out_view.v_gu_bkt   = sb + o_gu_bkt;
        out_view.v_mid_bkt  = sb + o_mid_bkt;
        out_view.v_dn_bkt   = sb + o_dn_bkt;
        out_view.m_tot      = m_tot_req;
        out_view.dedup_mode = use_dedup_meta;
        out_view.in_sram    = false;
        // [Wave-26] Greedy per-tensor SRAM fallback: when compact_v5 inflates m_tot to 1024/2048
        // (8.5-17.0 MiB) and exceeds sram_free_tail_bytes, promote hot op9 buckets greedily into
        // verified-disjoint SRAM instead of all-or-nothing spilling 100% of scratch to HBM!
        if (sram_cand && sram_cand->allow_sram &&
            sram_cand->sram_base != 0ULL && sram_cand->sram_total_bytes >= (40ULL << 20) &&
            sram_cand->region_base >= sram_cand->sram_base + ge::kSramReservedBottom &&
            (sram_cand->region_base & 255ULL) == 0ULL) {
            const uint64_t sram_end = sram_cand->sram_base + sram_cand->sram_total_bytes;
            const uint64_t avail = (sram_cand->region_base < sram_end)
                ? std::min(sram_cand->region_bytes, sram_end - sram_cand->region_base) : 0ULL;
            bool ok_sram = (avail >= 4096ULL);
            const uint32_t nf = std::min<uint32_t>(sram_cand->num_forbidden,
                                                   static_cast<uint32_t>(sram_cand->forbidden.size()));
            for (uint32_t fi = 0u; ok_sram && fi < nf; ++fi) {
                const auto& r = sram_cand->forbidden[fi];
                if (r.base != 0ULL && r.bytes != 0ULL &&
                    banz_qwen4_p3::va_spans_overlap(sram_cand->region_base, avail, r.base, r.bytes)) {
                    ok_sram = false;
                }
            }
            if (ok_sram) {
                uint64_t cur_s = 0ULL;
                bool any_sram = false;
                auto try_place = [&](uint64_t& dst_va, uint64_t nbytes) {
                    const uint64_t sz = align_up(nbytes, 256ULL);
                    if (sz > 0ULL && cur_s + sz <= avail) {
                        dst_va = sram_cand->region_base + cur_s;
                        cur_s += sz;
                        any_sram = true;
                    }
                };
                const uint64_t r64 = uint64_t(m_tot_req);
                try_place(out_view.v_x_sc,    r64 * 4ULL);
                try_place(out_view.v_mid_sc,  r64 * 4ULL);
                try_place(out_view.v_gu_bkt,  r64 * uint64_t(kMoeGateUp) * 2ULL);
                try_place(out_view.v_mid_bkt, r64 * uint64_t(kMoeInter));
                try_place(out_view.v_x_bkt,   r64 * uint64_t(kHidden));
                try_place(out_view.v_dn_bkt,  r64 * uint64_t(kHidden) * 2ULL);
                out_view.in_sram = any_sram;
            }
        }
        return out_view.valid();
    }

    [[nodiscard]] bool alloc_op9_arena(
        ge::DirectScalCard& card,
        const ge::MmeDescriptorCache& primary_cache,
        const ge::MmeDescriptorCache* extra_cache,
        uint32_t T,
        bool enable_telem,
        banz_wave_mme::WaveOp9AbiVersion abi_version,
        WaveOp9OwnedArena& out_arena,
        std::string* err = nullptr,
        bool want_dedup = false,
        bool want_v5 = false,
        bool want_v5_dyn_patch = false,
        const Op9ScratchView* v5_dyn_sv = nullptr) {
        free_op9_arena_buf(out_arena.scal_buf, out_arena.bytes, !card.poisoned());
        out_arena = WaveOp9OwnedArena{};
        auto fail = [&](const std::string& msg) -> bool {
            free_op9_arena_buf(out_arena.scal_buf, out_arena.bytes, !card.poisoned());
            out_arena = WaveOp9OwnedArena{};
            if (err) *err = msg;
            return false;
        };
        if (!can_use_arc_op9(card) || T == 0u || T > kMaxWaveT || (!want_dedup && T > kMaxNonDedupWaveT) ||
            (want_dedup && !op9_dedup_tier_route_safe(T))) {
            return fail("alloc_op9_arena: context unavailable or T out of [1..64] (non-dedup <= 32)");
        }
        std::string aerr;
        const char* eo_env = std::getenv("BANZ_OP9_EVEN_ODD_2MME");
        const bool want_even_odd = (eo_env && (eo_env[0] == '1' || eo_env[0] == 'y' || eo_env[0] == 't'));
        out_arena.even_odd_2mme = want_even_odd;
        if (!resolve_fp8_mme_tmpl(primary_cache, extra_cache, /*m_slot=*/1u, kHidden, kMoeGateUp, out_arena.gu_tmpl, &aerr, ge::MmeDType::BF16, want_even_odd) ||
            !resolve_fp8_mme_tmpl(primary_cache, extra_cache, /*m_slot=*/1u, kMoeInter, kHidden, out_arena.dn_tmpl, &aerr, ge::MmeDType::BF16, want_even_odd)) {
            return fail("alloc_op9_arena: splitk=0 FP8 m_slot=1 MME template unavailable: " + aerr);
        }
        std::vector<int64_t> gu_db0, gu_db1, dn_db0, dn_db1;
        extract_tmpl_act_delta_bs(out_arena.gu_tmpl, gu_db0, gu_db1);
        extract_tmpl_act_delta_bs(out_arena.dn_tmpl, dn_db0, dn_db1);
        const uint32_t gu_acts = static_cast<uint32_t>(std::max(gu_db0.size(), gu_db1.size()));
        const uint32_t dn_acts = static_cast<uint32_t>(std::max(dn_db0.size(), dn_db1.size()));
        // [audit audit_doc P2-1]: Fail closed if num_activations > 1 on any
        // MoE op9 wave so multi-activation can NEVER silently stamp act 0's epoch on act 1+.
        if (gu_acts != 1u || dn_acts != 1u) {
            return fail("alloc_op9_arena: multi-activation MoE op9 wave refused (gu_acts=" +
                        std::to_string(gu_acts) + ", dn_acts=" + std::to_string(dn_acts) +
                        "; audit P2-1 fail-closed)");
        }
        const uint32_t acts_per_wave = 1u;

        // [Wave 23] Zero-FW ABI v4 Heterogeneous-M M={8,4,2,1} expert deduplication:
        // Resolve & validate all active tier templates; fail closed cleanly to standard m_slot=1 if any missing!
        Op9DedupTierLayout eff_tier{0u, 0u, 0u, T * kTopK};
        bool dedup_ok = false;
        if (want_dedup && abi_version == banz_wave_mme::WaveOp9AbiVersion::kV4FwV1_2) {
            const Op9DedupTierLayout cand_tier = compute_op9_dedup_tier_layout(T);
            if (cand_tier.is_dedup() && cand_tier.total_slots() <= banz_wave_mme::kBanzArcMaxSlots) {
                bool all_tiers_ok = true;
                out_arena.gu_tier_tmpls[0] = out_arena.gu_tmpl;
                out_arena.dn_tier_tmpls[0] = out_arena.dn_tmpl;
                out_arena.tier_ready[0]    = true;
                const std::array<std::pair<uint32_t, uint32_t>, 3> extra_tiers = {
                    std::make_pair(2u, cand_tier.n_m2),
                    std::make_pair(4u, cand_tier.n_m4),
                    std::make_pair(8u, cand_tier.n_m8),
                };
                for (const auto& [m_s, cnt] : extra_tiers) {
                    if (cnt == 0u) continue;
                    const size_t tidx = WaveOp9OwnedArena::tier_idx_for_m(m_s);
                    ge::MmeDescriptorTemplate gt{}, dt{};
                    std::string terr;
                    if (!resolve_fp8_mme_tmpl(primary_cache, extra_cache, m_s, kHidden, kMoeGateUp, gt, &terr, ge::MmeDType::BF16, want_even_odd) ||
                        !resolve_fp8_mme_tmpl(primary_cache, extra_cache, m_s, kMoeInter, kHidden, dt, &terr, ge::MmeDType::BF16, want_even_odd)) {
                        all_tiers_ok = false;
                        break;
                    }
                    std::vector<int64_t> gdb0, gdb1, ddb0, ddb1;
                    extract_tmpl_act_delta_bs(gt, gdb0, gdb1);
                    extract_tmpl_act_delta_bs(dt, ddb0, ddb1);
                    if (gdb0.size() != 1u || gdb1.size() != 1u || ddb0.size() != 1u || ddb1.size() != 1u ||
                        gdb0[0] != gu_db0[0] || gdb1[0] != gu_db1[0] ||
                        ddb0[0] != dn_db0[0] || ddb1[0] != dn_db1[0]) {
                        all_tiers_ok = false;
                        break;
                    }
                    out_arena.gu_tier_tmpls[tidx] = std::move(gt);
                    out_arena.dn_tier_tmpls[tidx] = std::move(dt);
                    out_arena.tier_ready[tidx]    = true;
                }
                if (all_tiers_ok) {
                    eff_tier = cand_tier;
                    dedup_ok = true;
                }
            }
        }
        const uint32_t U = dedup_ok ? eff_tier.total_slots() : (T * kTopK);
        const uint32_t m_tot = dedup_ok ? eff_tier.total_rows() : U;
        if (U == 0u || U > banz_wave_mme::kBanzArcMaxSlots) {
            return fail("alloc_op9_arena: U exceeds kBanzArcMaxSlots (256)");
        }

        banz_wave_mme::WaveOp9ArenaConfig probe_cfg{};
        probe_cfg.num_layers           = kNumLayers;
        probe_cfg.num_experts          = kNumExperts;
        probe_cfg.top_k                = dedup_ok ? 1u : kTopK;
        probe_cfg.max_tokens           = dedup_ok ? U  : T;
        probe_cfg.waves_per_layer      = 2u;
        probe_cfg.acts_per_wave        = acts_per_wave;
        probe_cfg.topk_ring_depth      = 1u;
        probe_cfg.abi_version          = abi_version;
        probe_cfg.arena_base_core_addr = 0x41000000u;
        probe_cfg.arena_base_dev_va    = 0x100041000000ULL;
        // CRITICAL (fw_v1.1b / fw_v1.2 ABI): ctrl->flags ONLY allows kBanzMoeCtrlFlagTelem (bit 0);
        // [b_min_va, b_max_va] bounds check is enabled automatically whenever b_min_va/b_max_va != 0!
        probe_cfg.ctrl_flags           = enable_telem ? banz_wave_mme::kBanzMoeCtrlFlagTelem : 0u;
        banz_wave_mme::WaveOp9CtrlArena probe_arena;
        if (!probe_arena.init(probe_cfg, &aerr)) {
            return fail("alloc_op9_arena probe failed: " + aerr);
        }
        const uint32_t base_arena_bytes = probe_arena.total_bytes();
        const bool use_v5 = want_v5 && (abi_version == banz_wave_mme::WaveOp9AbiVersion::kV4FwV1_2);
        bool use_v5_dyn = use_v5 && want_v5_dyn_patch && dedup_ok && v5_dyn_sv != nullptr && v5_dyn_sv->valid_activations();
        // Pre-bake 704-byte (87 QW) tier QMAN templates for (w=0..1, e=0..1, tier=0..3) and verify
        // uniform per-engine (delta_a, delta_c) across active tiers before enabling V5_DYN_PATCH.
        std::array<std::array<std::array<std::vector<uint8_t>, 4>, 2>, 2> tier_qman_blobs{};
        std::array<std::array<int64_t, 2>, 2> tier_delta_a{};
        std::array<std::array<int64_t, 2>, 2> tier_delta_c{};
        constexpr uint32_t kTierQmanStride = 704u;
        if (use_v5_dyn) {
            bool blobs_ok = true;
            for (uint32_t w = 0u; w < 2u && blobs_ok; ++w) {
                for (uint32_t e = 0u; e < 2u && blobs_ok; ++e) {
                    bool have_ref = false;
                    int64_t ref_da = 0, ref_dc = 0;
                    for (uint32_t ti = 0u; ti < 4u; ++ti) {
                        const uint32_t m_s = 1u << ti;
                        const auto& tmpl = (w == 0u) ? out_arena.gu_tier_tmpl(m_s) : out_arena.dn_tier_tmpl(m_s);
                        int64_t da = 0, dc = 0;
                        if (!ge::build_v5_tier_qman_blob(tmpl, e, tier_qman_blobs[w][e][ti], da, dc, &aerr) ||
                            tier_qman_blobs[w][e][ti].size() != kTierQmanStride) {
                            blobs_ok = false;
                            break;
                        }
                        if (!have_ref) {
                            ref_da = da;
                            ref_dc = dc;
                            have_ref = true;
                        } else if (out_arena.tier_ready[ti] && (da != ref_da || dc != ref_dc)) {
                            blobs_ok = false;
                            break;
                        }
                    }
                    tier_delta_a[w][e] = ref_da;
                    tier_delta_c[w][e] = ref_dc;
                }
            }
            if (!blobs_ok) {
                // Fail closed to fast v5 early-noop without broken duplicate-A/C dyn patch.
                use_v5_dyn = false;
            }
        }
        const uint32_t v5_ctrl_cnt = use_v5_dyn ? (kNumLayers * 2u * 2u) : (kNumLayers * 2u);
        const uint32_t v5_act_off  = use_v5 ? static_cast<uint32_t>(align_up(base_arena_bytes, 64ULL)) : 0u;
        const uint32_t v5_ctrl_off = use_v5 ? static_cast<uint32_t>(align_up(v5_act_off + kNumLayers * 64u, 128ULL)) : 0u;
        const uint32_t v5_meta_off = use_v5_dyn
            ? static_cast<uint32_t>(align_up(v5_ctrl_off + v5_ctrl_cnt * banz_w19_arc_auth::kBanzArcCtrlStrideV5, 64ULL))
            : 0u;
        const uint32_t v5_dcfg_off = use_v5_dyn
            ? static_cast<uint32_t>(align_up(v5_meta_off + kNumLayers * 1024u, 64ULL))
            : 0u;
        const uint32_t v5_ttbl_off = use_v5_dyn
            ? static_cast<uint32_t>(align_up(v5_dcfg_off + kNumLayers * 2u * 2u * 64u, 64ULL))
            : 0u;
        const uint32_t v5_tqman_off = use_v5_dyn
            ? static_cast<uint32_t>(align_up(v5_ttbl_off + 2u * 2u * 64u, 64ULL))
            : 0u;
        const uint32_t v5_tqman_bytes = 2u * 2u * 4u * kTierQmanStride;
        const uint32_t arena_bytes = use_v5_dyn
            ? static_cast<uint32_t>(align_up(v5_tqman_off + v5_tqman_bytes, 256ULL))
            : (use_v5
                ? static_cast<uint32_t>(align_up(v5_ctrl_off + v5_ctrl_cnt * banz_w19_arc_auth::kBanzArcCtrlStrideV5, 256ULL))
                : base_arena_bytes);
        auto fn_alloc = reinterpret_cast<FnScalAllocBuf>(pool.api.scal_allocate_buffer);
        auto fn_info  = reinterpret_cast<FnScalBufInfo>(pool.api.scal_buffer_get_info);
        if (!fn_alloc || !fn_info) {
            return fail("alloc_op9_arena: SCAL alloc/info symbols missing");
        }
        void* sbuf = nullptr;
        if (fn_alloc(pool.hbm_shared_pool, arena_bytes, &sbuf) != 0 || !sbuf) {
            bool ok_alloc = false;
            for (uint32_t att = 0u; pool.reclaim_cb && att < 32u && !ok_alloc; ++att) {
                if (!pool.reclaim_cb(/*use_hbm=*/true, att)) break;
                sbuf = nullptr;
                ok_alloc = (fn_alloc(pool.hbm_shared_pool, arena_bytes, &sbuf) == 0 && sbuf != nullptr);
            }
            if (!ok_alloc) {
                return fail("alloc_op9_arena: scal_allocate_buffer(hbm_shared, " +
                            std::to_string(arena_bytes) + ") failed");
            }
        }
        out_arena.scal_buf     = sbuf;
        out_arena.bytes        = arena_bytes;
        ScalBufInfoAbi bi{};
        if (fn_info(sbuf, &bi) != 0 || bi.device_address == 0ULL || bi.core_address == 0u ||
            (bi.core_address & 63u) != 0u || (bi.device_address & 63ULL) != 0ULL) {
            return fail("alloc_op9_arena: invalid or unaligned hbm_shared core/device address");
        }
        out_arena.core_addr    = bi.core_address;
        out_arena.dev_va       = bi.device_address;
        out_arena.T            = T;
        out_arena.U            = U;
        out_arena.m_tot        = m_tot;
        out_arena.gu_acts      = gu_acts;
        out_arena.dn_acts      = dn_acts;
        out_arena.dedup_active = dedup_ok;
        out_arena.v5_active    = use_v5;
        const uint64_t tq_lo_va = bi.device_address + uint64_t(v5_tqman_off);
        const uint64_t tq_hi_va = tq_lo_va + uint64_t(v5_tqman_bytes) - 1ULL;
        const bool tier_hi_ok = use_v5_dyn && ((tq_lo_va >> 32) == (tq_hi_va >> 32));
        out_arena.v5_dyn_patch = tier_hi_ok;
        out_arena.v5_tier_tbl_ready = tier_hi_ok;
        out_arena.v5_active_slots_off = v5_act_off;
        out_arena.v5_ctrl_region_off  = v5_ctrl_off;
        out_arena.v5_slot_meta_off    = tier_hi_ok ? v5_meta_off : 0u;
        out_arena.v5_dyn_cfg_off      = tier_hi_ok ? v5_dcfg_off : 0u;
        out_arena.v5_tier_tbl_off     = tier_hi_ok ? v5_ttbl_off : 0u;
        out_arena.v5_tier_qman_off    = tier_hi_ok ? v5_tqman_off : 0u;
        out_arena.tier         = eff_tier;

        banz_wave_mme::WaveOp9ArenaConfig real_cfg = probe_cfg;
        real_cfg.arena_base_core_addr = bi.core_address;
        real_cfg.arena_base_dev_va    = bi.device_address;
        real_cfg.base_wave_nonce      = ((++op9_nonce_gen) << 8) | 1u;
        if (!out_arena.arena.init(real_cfg, &aerr)) {
            return fail("alloc_op9_arena init failed: " + aerr);
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t a = 0u; a < acts_per_wave; ++a) {
                const size_t ga = std::min<size_t>(a, gu_db0.size() - 1u);
                const size_t da = std::min<size_t>(a, dn_db0.size() - 1u);
                if (!out_arena.arena.set_layer_expert_table(
                        l, 0u, pinned_gu_tbls[l], gu_db0[ga], gu_db1[ga], a, &aerr) ||
                    !out_arena.arena.set_layer_expert_table(
                        l, 1u, pinned_dn_tbls[l], dn_db0[da], dn_db1[da], a, &aerr)) {
                    return fail("alloc_op9_arena set_layer_expert_table L" + std::to_string(l) + ": " + aerr);
                }
            }
        }
        if (use_v5) {
            const uint32_t tail_bytes = arena_bytes - base_arena_bytes;
            out_arena.v5_tail_image.assign(tail_bytes, 0u);
            const uint32_t hbm_min = bi.core_address;
            const uint32_t hbm_max = bi.core_address + arena_bytes - 1u;
            const bool dyn_ready = out_arena.v5_dyn_patch && out_arena.v5_tier_tbl_ready;
            const uint32_t tier_va_hi = dyn_ready ? static_cast<uint32_t>((bi.device_address + uint64_t(v5_tqman_off)) >> 32) : 0u;
            if (dyn_ready) {
                for (uint32_t w = 0u; w < 2u; ++w) {
                    for (uint32_t e = 0u; e < 2u; ++e) {
                        const uint32_t tbl_rel = (v5_ttbl_off + (w * 2u + e) * 64u) - base_arena_bytes;
                        for (uint32_t ti = 0u; ti < 4u; ++ti) {
                            const uint32_t qoff = v5_tqman_off + ((w * 2u + e) * 4u + ti) * kTierQmanStride;
                            const uint64_t qva = bi.device_address + uint64_t(qoff);
                            const uint32_t entry[2] = {static_cast<uint32_t>(qva & 0xFFFFFFFFULL), kTierQmanStride};
                            std::memcpy(out_arena.v5_tail_image.data() + tbl_rel + ti * 8u, entry, sizeof(entry));
                            std::memcpy(out_arena.v5_tail_image.data() + (qoff - base_arena_bytes),
                                        tier_qman_blobs[w][e][ti].data(), kTierQmanStride);
                        }
                    }
                }
            }
            const char* wl_env = std::getenv("BANZ_OP9_WAVELOOP");
            const bool want_wl = (wl_env && (wl_env[0] == '1' || wl_env[0] == 'y' || wl_env[0] == 't'));
            bool fw_is_v15 = false;
            if (want_wl && dyn_ready) {
                std::string cur_sha;
                fw_is_v15 = banz_w19_arc_auth::authenticate_mme_arc_fw(nullptr, nullptr, &cur_sha) &&
                            (cur_sha == banz_w19_arc_auth::kExpectedFwV15Sha256 ||
                             cur_sha == banz_w19_arc_auth::kExpectedFwV16Sha256 ||
                             cur_sha == banz_w19_arc_auth::kExpectedFwV17Sha256);
            }
            out_arena.wave_loop_single_op9 = want_wl && dyn_ready && fw_is_v15;
            const uint32_t n_eng_ctrl = dyn_ready ? 2u : 1u;
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                // Fail-closed default active_slots = U (written on-card by dedup packer when active).
                const uint32_t act_val = U;
                const size_t aoff_rel = size_t(v5_act_off + l * 64u - base_arena_bytes);
                std::memcpy(out_arena.v5_tail_image.data() + aoff_rel, &act_val, sizeof(act_val));
                for (uint32_t w = 0u; w < 2u; ++w) {
                    const auto& c4 = out_arena.arena.ctrl_v4(l, w, 0u);
                    for (uint32_t e = 0u; e < n_eng_ctrl; ++e) {
                        banz_w19_arc_auth::BanzMoeCtrlBlockV5Host c5{};
                        c5.abi_version            = banz_w19_arc_auth::kBanzArcAbiVersionV5;
                        c5.struct_size            = banz_w19_arc_auth::kBanzArcCtrlSizeV5;
                        c5.expert_ids_core_addr   = c4.expert_ids_core_addr;
                        c5.expert_tbl_core_addr   = c4.expert_tbl_core_addr;
                        c5.num_experts            = c4.num_experts;
                        c5.num_slots              = c4.num_slots;
                        c5.hbm_min_core_addr      = hbm_min;
                        c5.hbm_max_core_addr      = hbm_max;
                        c5.sob_dcore              = c4.sob_dcore;
                        c5.wait_sob               = c4.wait_sob;
                        c5.sob_id                 = c4.sob_id;
                        c5.sob_target             = c4.sob_target;
                        c5.flags                  = static_cast<uint16_t>(
                            (enable_telem ? banz_wave_mme::kBanzMoeCtrlFlagTelem : 0u) |
                            banz_w19_arc_auth::kBanzMoeCtrlFlagV5EarlyNoop |
                            (dyn_ready ? banz_w19_arc_auth::kBanzMoeCtrlFlagV5DynPatch : 0u) |
                            (out_arena.wave_loop_single_op9 ? banz_w19_arc_auth::kBanzMoeCtrlFlagV5WaveLoop : 0u) |
                            ((out_arena.wave_loop_single_op9 && out_arena.even_odd_2mme) ? banz_w19_arc_auth::kBanzMoeCtrlFlagV5EvenOdd : 0u));
                        c5.wave_nonce             = c4.wave_nonce;
                        c5.reserved0              = 0u;
                        c5.delta_b[0]             = c4.delta_b[0];
                        c5.delta_b[1]             = c4.delta_b[1];
                        c5.b_min_va               = c4.b_min_va;
                        c5.b_max_va               = c4.b_max_va;
                        c5.b_base_va              = c4.b_base_va;
                        c5.expert_stride          = c4.expert_stride;
                        c5.active_slots_core_addr = out_arena.v5_active_slots_core_addr(l);
                        const bool v13_packed_ok  = (dyn_ready && dedup_ok && c4.num_experts <= 1022u);
                        c5.slot_meta_core_addr    = (dyn_ready && !v13_packed_ok) ? out_arena.v5_slot_meta_core_addr(l) : 0u;
                        c5.dyn_cfg_core_addr      = dyn_ready ? out_arena.v5_dyn_cfg_core_addr(l, w, e) : 0u;
                        c5.v5_reserved            = 0u;
                        const size_t coff_rel = size_t(out_arena.v5_ctrl_rel_off(l, w, e) - base_arena_bytes);
                        std::memcpy(out_arena.v5_tail_image.data() + coff_rel, &c5, sizeof(c5));
                        if (dyn_ready && v5_dyn_sv != nullptr) {
                            const uint64_t base_a = (w == 0u) ? v5_dyn_sv->v_x_bkt : v5_dyn_sv->v_mid_bkt;
                            const uint64_t base_c = (w == 0u) ? v5_dyn_sv->v_gu_bkt : v5_dyn_sv->v_dn_bkt;
                            banz_w19_arc_auth::BanzV5DynBaseHost dcfg{};
                            dcfg.a_base_va          = static_cast<uint64_t>(static_cast<int64_t>(base_a) + tier_delta_a[w][e]);
                            dcfg.c_base_va          = static_cast<uint64_t>(static_cast<int64_t>(base_c) + tier_delta_c[w][e]);
                            dcfg.a_row_stride       = (w == 0u) ? kHidden : kMoeInter;
                            dcfg.c_row_stride       = (w == 0u) ? (kMoeGateUp * 2u) : (kHidden * 2u);
                            dcfg.tier_tbl_core_addr = out_arena.v5_tier_tbl_core_addr(w, e);
                            dcfg.tier_va_hi         = tier_va_hi;
                            const size_t doff_rel = size_t(v5_dcfg_off + ((l * 2u + w) * 2u + e) * 64u - base_arena_bytes);
                            std::memcpy(out_arena.v5_tail_image.data() + doff_rel, &dcfg, sizeof(dcfg));
                        }
                    }
                }
                if (dyn_ready) {
                    const uint32_t s_b4 = eff_tier.n_m8;
                    const uint32_t s_b2 = s_b4 + eff_tier.n_m4;
                    const uint32_t s_b1 = s_b2 + eff_tier.n_m2;
                    uint32_t roff = 0u;
                    const size_t moff_rel = size_t(v5_meta_off + l * 1024u - base_arena_bytes);
                    for (uint32_t s = 0u; s < U; ++s) {
                        const uint32_t tier_id = (s < s_b4) ? 3u : ((s < s_b2) ? 2u : ((s < s_b1) ? 1u : 0u));
                        const uint32_t m_s = 1u << tier_id;
                        const uint32_t smeta = banz_w19_arc_auth::pack_v5_slot_meta(tier_id, roff, 0u);
                        std::memcpy(out_arena.v5_tail_image.data() + moff_rel + size_t(s) * 4u, &smeta, sizeof(smeta));
                        roff += m_s;
                    }
                }
            }
        }
        return true;
    }

    [[nodiscard]] bool upload_op9_arena(ge::DirectScalCard& card,
                                        const WaveOp9OwnedArena& oa,
                                        std::string* err = nullptr) const {
        if (!oa.valid()) {
            if (err) *err = "upload_op9_arena: arena invalid";
            return false;
        }
        if (!oa.arena.validate_all(err)) {
            return false;
        }
        const auto& img = oa.arena.host_image();
        const uint64_t cap = card.scratch_bytes();
        if (cap == 0ULL || !card.scratch_host_ptr()) {
            if (err) *err = "upload_op9_arena: card scratch staging unavailable";
            return false;
        }
        size_t off = 0u;
        while (off < img.size()) {
            const size_t chunk = std::min<size_t>(img.size() - off, static_cast<size_t>(cap));
            std::memcpy(card.scratch_host_ptr(), img.data() + off, chunk);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!card.memcpy_h2d(oa.dev_va + off, card.scratch_dev_va(), chunk, nullptr, err)) {
                return false;
            }
            off += chunk;
        }
        if (oa.v5_active && !oa.v5_tail_image.empty()) {
            const uint64_t tail_base_va = oa.dev_va + img.size();
            size_t toff = 0u;
            while (toff < oa.v5_tail_image.size()) {
                const size_t chunk = std::min<size_t>(oa.v5_tail_image.size() - toff, static_cast<size_t>(cap));
                std::memcpy(card.scratch_host_ptr(), oa.v5_tail_image.data() + toff, chunk);
                __atomic_thread_fence(__ATOMIC_RELEASE);
                if (!card.memcpy_h2d(tail_base_va + toff, card.scratch_dev_va(), chunk, nullptr, err)) {
                    return false;
                }
                toff += chunk;
            }
        }
        return true;
    }

    // [audit W16 P1-3] Mirror GLM's P1-G1 quarantine on Path A CG timeout:
    // NEVER free potentially in-flight patch or MME ECB images; null handles, track quarantined bytes,
    // erase the cached stage, poison context, and force kSeparateCcbDispatch!
    void quarantine_path_a_timeout(uint64_t skey, banz_moe_mme::StaticEcbImage& mme_img) noexcept {
        auto sit = single_ccb_stages.find(skey);
        if (sit != single_ccb_stages.end()) {
            scal_quarantined_bytes += uint64_t(sit->second.patch_img.image_bytes);
            sit->second.patch_img.scal_buf    = nullptr;
            sit->second.patch_img.exec_dev_va = 0ULL;
            single_ccb_stages.erase(sit);
        }
        scal_quarantined_bytes += uint64_t(mme_img.image_bytes);
        mme_img.scal_buf    = nullptr;
        mme_img.exec_dev_va = 0ULL;
        card_poisoned       = true;
        embed_enabled       = false;
        dispatch_mode       = banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch;
    }

    // [Wave 17 / audit P1-3] Quarantine ALL embedded Path A SCAL images on compute1 CG timeout:
    // NEVER free potentially in-flight ECBs, null every handle, accumulate quarantined bytes, poison ctx.
    void quarantine_embedded_on_timeout() noexcept {
        for (auto& kv : embed_buckets) {
            auto& eb = kv.second;
            auto qimg = [&](banz_moe_mme::StaticEcbImage& im) noexcept {
                if (im.scal_buf != nullptr || im.exec_dev_va != 0ULL) {
                    scal_quarantined_bytes += uint64_t(im.image_bytes);
                    im.scal_buf    = nullptr;
                    im.exec_dev_va = 0ULL;
                }
            };
            qimg(eb.gu_img);
            qimg(eb.dn_img);
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                qimg(eb.gu_patch_img[l]);
                qimg(eb.dn_patch_img[l]);
            }
        }
        embed_buckets.clear();
        ++embed_bucket_epoch;
        routing_tables_uploaded_va = 0ULL;
        routing_tables_uploaded_T  = 0u;
        card_poisoned = true;
        embed_enabled = false;
        dispatch_mode = banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch;
    }

    // [audit W17 P1-1] Ensure static identity routing tables (`v_slot_tok`, `v_tok_slot`) are uploaded
    // to `scratch_va` regardless of how `scratch` was allocated (e.g. hlthunk 128 MiB prefill fallback
    // or retry after prior H2D failure). Records `routing_tables_uploaded_va` ONLY after both uploads succeed!
    [[nodiscard]] bool ensure_embedded_routing_tables_uploaded(
        uint64_t scratch_va,
        uint64_t o_emb_slot_tok,
        uint64_t o_emb_tok_slot,
        uint32_t max_T,
        const std::function<bool(const void*, uint64_t, size_t)>& h2d_fn,
        std::string* err = nullptr) noexcept {
        if (scratch_va == 0ULL || max_T == 0u || max_T > kMaxNonDedupWaveT) {
            if (err) *err = "invalid scratch VA or T for static embedded routing tables";
            return false;
        }
        if (routing_tables_uploaded_va == scratch_va && routing_tables_uploaded_T >= max_T &&
            uploaded_slot_tok_offset == o_emb_slot_tok && uploaded_tok_slot_offset == o_emb_tok_slot) {
            return true;
        }
        constexpr uint32_t kMaxRoutes = kMaxNonDedupWaveT * kTopK; // 256
        std::array<int32_t, kMaxRoutes> st_tbl{};
        std::array<int32_t, kMaxRoutes> ts_tbl{};
        for (uint32_t r = 0u; r < kMaxRoutes; ++r) {
            st_tbl[r] = static_cast<int32_t>(r / kTopK);
            ts_tbl[r] = static_cast<int32_t>(r);
        }
        if (!h2d_fn ||
            !h2d_fn(st_tbl.data(), scratch_va + o_emb_slot_tok, st_tbl.size() * sizeof(int32_t)) ||
            !h2d_fn(ts_tbl.data(), scratch_va + o_emb_tok_slot, ts_tbl.size() * sizeof(int32_t))) {
            routing_tables_uploaded_va = 0ULL;
            routing_tables_uploaded_T  = 0u;
            if (err) *err = "failed uploading static embedded routing tables to HBM";
            return false;
        }
        routing_tables_uploaded_va = scratch_va;
        uploaded_slot_tok_offset = o_emb_slot_tok;
        uploaded_tok_slot_offset = o_emb_tok_slot;
        routing_tables_uploaded_T  = kMaxNonDedupWaveT;
        return true;
    }

    // Reusable host staging vectors (zero per-layer heap churn)
    std::vector<int32_t> h_ids;
    std::vector<float>   h_w;
    std::vector<uint8_t> d2h_slab;
    std::vector<uint8_t> h2d_slab;
    std::vector<int32_t> h_expert_ids;
    std::vector<int32_t> h_slot_tok;
    std::vector<int32_t> h_slot_exp;
    std::vector<float>   h_slot_rw;
    std::vector<int32_t> h_tok_slot;
    std::vector<float>   h_tok_w;

    static constexpr bool select_bucket(uint32_t T, uint32_t& out_u, uint32_t& out_m_slot) noexcept {
        if (T == 0u || T > kMaxNonDedupWaveT) return false;
        if (T == 1u) {
            out_u = 8u;
            out_m_slot = 1u;
        } else if (T <= 8u) {
            out_u = 64u;
            out_m_slot = 8u;
        } else if (T <= 16u) {
            out_u = 128u;
            out_m_slot = 8u;
        } else {
            out_u = 256u;
            out_m_slot = 4u;
        }
        return true;
    }

    static bool build_pinned_layer_tables(
        const std::array<LayerWeights, kNumLayers>& layers,
        std::array<banz_wave_mme::PinnedExpertAddrTable, kNumLayers>& gu_tbls,
        std::array<banz_wave_mme::PinnedExpertAddrTable, kNumLayers>& dn_tbls,
        std::string* err = nullptr) {
        constexpr uint64_t kGuStride = uint64_t(kMoeGateUp) * kHidden; // 2 MiB FP8_143
        constexpr uint64_t kDnStride = uint64_t(kHidden) * kMoeInter;  // 1 MiB FP8_143
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (!banz_wave_mme::build_pinned_expert_table(
                    layers[l].w_gate_up_T, kGuStride, kNumExperts, gu_tbls[l], err)) {
                return false;
            }
            if (!banz_wave_mme::build_pinned_expert_table(
                    layers[l].w_down_T, kDnStride, kNumExperts, dn_tbls[l], err)) {
                return false;
            }
        }
        return true;
    }

    // Packs `(T * top_k)` token-expert routes into `U` fixed-`m_slot` wave slots.
    // Compacts active slots contiguously from slot 0 (satisfying RMW BF16 ADD compaction
    // invariant) and sets unused slots `[n_used..U-1]` to `-1` (hardware `NULL_DESC 0x83FF`).
    static bool pack_wave_slots(
        uint32_t T,
        uint32_t top_k,
        uint32_t num_experts,
        uint32_t U,
        uint32_t m_slot,
        const int32_t* ids,
        const float* weights,
        std::vector<int32_t>& out_expert_ids,
        std::vector<int32_t>& out_slot_tok,
        std::vector<int32_t>& out_slot_exp,
        std::vector<float>& out_slot_rw,
        std::vector<int32_t>& out_tok_slot,
        std::vector<float>& out_tok_w,
        uint32_t& out_active_slots) {
        out_active_slots = 0u;
        if (!ids || !weights || T == 0u || top_k == 0u || num_experts == 0u ||
            U == 0u || m_slot == 0u || U > banz_wave_mme::kMaxWaveSlots) {
            return false;
        }
        const size_t total_routes = size_t(T) * top_k;
        const size_t m_tot = size_t(U) * m_slot;

        struct RouteRef {
            uint32_t tok_idx;
            uint32_t route_idx;
            float    w;
        };
        std::vector<uint32_t> counts(num_experts, 0u);
        std::vector<uint32_t> active_eids;
        active_eids.reserve(std::min<size_t>(total_routes, num_experts));
        for (size_t r = 0u; r < total_routes; ++r) {
            const int32_t eid = ids[r];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) {
                return false;
            }
            const uint32_t ue = static_cast<uint32_t>(eid);
            if (counts[ue] == 0u) active_eids.push_back(ue);
            ++counts[ue];
        }
        std::sort(active_eids.begin(), active_eids.end());

        std::vector<uint32_t> offsets(num_experts, 0u);
        uint32_t cursor = 0u;
        for (uint32_t ue : active_eids) {
            offsets[ue] = cursor;
            cursor += counts[ue];
        }
        std::vector<uint32_t> write_pos = offsets;
        std::vector<RouteRef> grouped(total_routes);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t r = t * top_k + k;
                const uint32_t ue = static_cast<uint32_t>(ids[r]);
                grouped[write_pos[ue]++] = RouteRef{t, r, weights[r]};
            }
        }

        out_expert_ids.assign(U, -1);
        out_slot_tok.assign(m_tot, 0);
        out_slot_exp.assign(m_tot, 0);
        out_slot_rw.assign(m_tot, 0.0f);
        out_tok_slot.assign(total_routes, 0);
        out_tok_w.assign(total_routes, 0.0f);

        uint32_t slot = 0u;
        for (uint32_t ue : active_eids) {
            const uint32_t beg = offsets[ue];
            const uint32_t cnt = counts[ue];
            for (uint32_t c = 0u; c < cnt; c += m_slot) {
                if (slot >= U) return false;
                out_expert_ids[slot] = static_cast<int32_t>(ue);
                const uint32_t take = std::min<uint32_t>(m_slot, cnt - c);
                const uint32_t row_base = slot * m_slot;
                for (uint32_t j = 0u; j < m_slot; ++j) {
                    out_slot_exp[row_base + j] = static_cast<int32_t>(ue);
                }
                for (uint32_t j = 0u; j < take; ++j) {
                    const RouteRef& rr = grouped[beg + c + j];
                    const uint32_t row = row_base + j;
                    out_slot_tok[row] = static_cast<int32_t>(rr.tok_idx);
                    out_slot_rw[row]  = rr.w;
                    out_tok_slot[rr.route_idx] = static_cast<int32_t>(row);
                    out_tok_w[rr.route_idx]    = rr.w;
                }
                ++slot;
            }
        }
        out_active_slots = slot;
        return slot > 0u && slot <= U;
    }

    static bool build_wave_ecb_for_shape(
        const ge::MmeDescriptorTemplate& tmpl,
        uint32_t U,
        uint32_t m_slot,
        uint32_t K_dim,
        uint32_t N_dim,
        bool is_splitk,
        bool use_rmw_bf16_add,
        uint64_t addr_a_base,
        uint64_t addr_c_base,
        uint64_t fallback_expert0_va,
        std::vector<uint8_t>& out_raw_ecb,
        banz_wave_mme::WaveMmeEcbPlan& out_plan,
        std::string* err = nullptr) {
        if (U == 0u || U > banz_wave_mme::kMaxWaveSlots || m_slot == 0u ||
            K_dim == 0u || N_dim == 0u || (K_dim % 128u) != 0u ||
            addr_a_base == 0ULL || addr_c_base == 0ULL || fallback_expert0_va == 0ULL) {
            if (err) *err = "build_wave_ecb_for_shape: invalid dimension or zero VA";
            return false;
        }
        if (use_rmw_bf16_add && (is_splitk || m_slot != 1u)) {
            if (err) *err = "build_wave_ecb_for_shape: RMW BF16 ADD requires !is_splitk && m_slot==1";
            return false;
        }
        const uint32_t nkb = is_splitk ? (K_dim / 128u) : 1u;
        const uint64_t m_tot = uint64_t(U) * m_slot;

        std::vector<banz_moe_mme::MmeOpItem> ops;
        ops.reserve(size_t(U) * nkb);
        for (uint32_t s = 0u; s < U; ++s) {
            const uint64_t row_off = uint64_t(s) * m_slot;
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                banz_moe_mme::MmeOpItem item{};
                item.tmpl = &tmpl;
                if (is_splitk) {
                    item.addr_a = addr_a_base + banz_wave_mme::split_k_input_offset(row_off, kb, m_tot, K_dim, m_slot);
                    item.addr_b = fallback_expert0_va + uint64_t(kb) * 128ULL * N_dim;
                    const uint64_t bytes = tmpl.key.out_dtype == ge::MmeDType::FP32 ? 4ULL : 2ULL;
                    item.addr_c = addr_c_base + (uint64_t(kb) * m_tot + row_off) * N_dim * bytes;
                } else {
                    item.addr_a = addr_a_base + row_off * K_dim;
                    item.addr_b = fallback_expert0_va;
                    item.addr_c = use_rmw_bf16_add ? addr_c_base : (addr_c_base + row_off * N_dim * 2ULL);
                }
                item.rmw_bf16_add  = use_rmw_bf16_add && (s > 0u);
                item.dual_out_03ff = false;
                ops.push_back(item);
            }
        }

        banz_moe_mme::BatchedMmeBuildOpts bopts{};
        bopts.omit_qman_delay      = true;
        bopts.inter_op_eng_barrier = use_rmw_bf16_add;
        bopts.delta_addr_only      = !use_rmw_bf16_add;

        uint32_t dyn_off = 0u;
        uint32_t stat_off = 0u;
        uint16_t eng_off_chunks = 0u;
        bool single_static = true;
        if (!banz_moe_mme::build_batched_mme_static_image(
                ops, bopts, out_raw_ecb, dyn_off, stat_off, eng_off_chunks, single_static, err)) {
            return false;
        }

        std::array<std::vector<int64_t>, banz_wave_mme::kGaudi2MmeEnginePairs> deltas;
        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            const int64_t kb_delta = is_splitk ? (int64_t(kb) * int64_t(128ULL * N_dim)) : 0LL;
            if (!tmpl.descs.empty()) {
                for (const auto& ed : tmpl.descs) {
                    if (ed.engine_id < banz_wave_mme::kGaudi2MmeEnginePairs) {
                        deltas[ed.engine_id].push_back(tmpl.delta_b + ed.delta_b + kb_delta);
                    }
                }
            } else {
                deltas[0].push_back(tmpl.delta_b + kb_delta);
                deltas[1].push_back(tmpl.delta_b + kb_delta);
            }
        }
        const bool has_both = !deltas[0].empty() && !deltas[1].empty();
        if (!banz_wave_mme::scan_mme_ecb_wave(
                out_raw_ecb, dyn_off, stat_off, eng_off_chunks, U, out_plan, err,
                banz_wave_mme::kGaudi2MmeEnginePairs, has_both, &deltas)) {
            return false;
        }
        out_plan.single_static        = single_static;
        out_plan.rmw_bf16_add_enabled = use_rmw_bf16_add;
        return true;
    }

    static bool resolve_fp8_mme_tmpl(
        const ge::MmeDescriptorCache& primary_cache,
        const ge::MmeDescriptorCache* extra_cache,
        uint32_t m_slot,
        uint32_t K_eff,
        uint32_t N_dim,
        ge::MmeDescriptorTemplate& out_tmpl,
        std::string* err = nullptr, ge::MmeDType output = ge::MmeDType::BF16,
        bool single_engine_independent = false) {
        const ge::MmeShapeKey key{m_slot, K_eff, N_dim, ge::MmeDType::FP8_143, 0u, 0u, output, 1u};
        if (!single_engine_independent) {
            if (auto opt = primary_cache.lookup(key); opt.has_value()) {
                out_tmpl = *opt;
                return true;
            }
            if (extra_cache) {
                if (auto opt = extra_cache->lookup(key); opt.has_value()) {
                    out_tmpl = *opt;
                    return true;
                }
            }
        }
        ge::NativeMmeOptions nopts{};
        nopts.single_engine_independent = single_engine_independent;
        auto comp = ::banz::core::experts::compile_expert_mme({key, nopts, /*need_engine_descs=*/false, "fp8_mme"}, err);
        if (!comp.has_value()) return false;
        out_tmpl = std::move(*comp);
        return true;
    }

    bool init(ge::DirectScalCard& card,
              const std::array<LayerWeights, kNumLayers>& layers,
              const std::function<bool(const void*, uint64_t, size_t)>& h2d_fn,
              std::string* err = nullptr,
              void* compute1_sched_handle = nullptr) {
        destroy(card);
        if (!pool.init(card, err)) return false;
        if (!pool.hbm_shared_pool) {
            if (err) *err = "Qwen4WaveMmeMoeCtx: hbm_shared_pool required for on-card TPC ECB patching";
            return false;
        }
        pool_ready = true;

        if (!build_pinned_layer_tables(layers, pinned_gu_tbls, pinned_dn_tbls, err)) {
            return false;
        }
        const uint64_t one_tbl_bytes = uint64_t(kNumExperts) * 8ULL; // 2048 B (already 256B aligned)
        const uint64_t total_bytes   = uint64_t(kNumLayers) * 2ULL * one_tbl_bytes;
        tbl_arena = card.alloc_hbm(align_up(total_bytes, 4096ULL), err);
        if (!tbl_arena.valid()) return false;

        std::vector<uint8_t> host_tbls(static_cast<size_t>(total_bytes), 0u);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint64_t off_gu = uint64_t(l) * 2ULL * one_tbl_bytes;
            const uint64_t off_dn = off_gu + one_tbl_bytes;
            std::memcpy(host_tbls.data() + off_gu, pinned_gu_tbls[l].lo_hi_dwords.data(), size_t(one_tbl_bytes));
            std::memcpy(host_tbls.data() + off_dn, pinned_dn_tbls[l].lo_hi_dwords.data(), size_t(one_tbl_bytes));
            layer_gu_tbl_va[l]  = tbl_arena.dev_va + off_gu;
            layer_dn_tbl_va[l]  = tbl_arena.dev_va + off_dn;
            layer_gu_exp0_va[l] = pinned_gu_tbls[l].lookup_va(0u);
            layer_dn_exp0_va[l] = pinned_dn_tbls[l].lookup_va(0u);
        }
        if (!h2d_fn(host_tbls.data(), tbl_arena.dev_va, host_tbls.size())) {
            card.free_hbm(tbl_arena);
            if (err) *err = "Qwen4WaveMmeMoeCtx: failed uploading startup-pinned expert tables";
            return false;
        }
        tables_ready = true;
        bound_kernel_epoch = card.kernel_epoch();
        // [Wave 16 Path A] Allocate disjoint sm=1 SOB/MON Scheduler-ARC fence on compute0 for
        // single-CCB Patch->Fence->MME dispatch; fail-closed cleanly to kSeparateCcbDispatch if unavailable.
        sched_fence = banz_wave_mme::WaveSchedFenceHandle{};
        embed_sched_fence = banz_wave_mme::WaveSchedFenceHandle{};
        embed_enabled = false;
        dispatch_mode = banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch;
        std::string ferr;
        if (card.tpc_sink_sob_lbw() != 0u &&
            banz_wave_mme::init_compute0_wave_fence_handle(
                card, sched_fence, banz_wave_mme::kDefaultWaveFenceSlotOffset,
                banz_wave_mme::kDefaultWaveFenceId, /*emit_initial_sob_reset=*/true, &ferr) &&
            sched_fence.valid()) {
            dispatch_mode = banz_wave_mme::WaveMmeDispatchMode::kSingleCcbSchedFence;
        }
        // [Wave 17 Embedded Path A / audit P2-1] Allocate strictly disjoint sm=1 SOB/MON Scheduler-ARC
        // fence targeting `compute1` (`slot_offset = 12`, `fence_id = 61 != 62/63`, exact scheduler check!).
        std::string eferr;
        if (card.tpc_sink_sob_lbw() != 0u && compute1_sched_handle != nullptr &&
            banz_wave_mme::init_stream_wave_fence_handle(
                card, "compute1", compute1_sched_handle, embed_sched_fence,
                banz_wave_mme::kEmbeddedCompute1WaveFenceSlotOffset,
                banz_wave_mme::kEmbeddedCompute1WaveFenceId, /*emit_initial_sob_reset=*/true, &eferr) &&
            embed_sched_fence.valid()) {
            embed_enabled = true;
        }
        return true;
    }

    void free_embedded_bucket(ge::DirectScalCard& card, EmbeddedWaveBucket& eb, bool can_free) noexcept {
        if (!can_free) return;
        pool.free_image(eb.gu_img);
        pool.free_image(eb.dn_img);
        card.free_hbm(eb.gu_rec_hbm);
        card.free_hbm(eb.dn_rec_hbm);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            pool.free_image(eb.gu_patch_img[l]);
            pool.free_image(eb.dn_patch_img[l]);
        }
    }

    void clear_ecb_cache(ge::DirectScalCard& card, bool clear_embedded = true) noexcept {
        const bool can_free = !card_poisoned && !card.poisoned();
        for (auto& kv : single_ccb_stages) {
            if (can_free) pool.free_image(kv.second.patch_img);
        }
        single_ccb_stages.clear();
        for (auto& kv : buckets) {
            if (can_free) {
                pool.free_image(kv.second.gu_img);
                pool.free_image(kv.second.dn_img);
                card.free_hbm(kv.second.gu_rec_hbm);
                card.free_hbm(kv.second.dn_rec_hbm);
            }
        }
        buckets.clear();
        if (clear_embedded && !embed_buckets.empty()) {
            for (auto& kv : embed_buckets) {
                free_embedded_bucket(card, kv.second, can_free);
            }
            embed_buckets.clear();
            ++embed_bucket_epoch;
        }
    }

    void destroy(ge::DirectScalCard& card) noexcept {
        clear_ecb_cache(card, /*clear_embedded=*/true);
        op9_route_uploaded_va      = 0ULL;
        op9_route_uploaded_T       = 0u;
        routing_tables_uploaded_va = 0ULL;
        routing_tables_uploaded_T  = 0u;
        card.free_hbm(op9_route_hbm);
        card.free_hbm(scratch);
        card.free_hbm(tbl_arena);
        sched_fence       = banz_wave_mme::WaveSchedFenceHandle{};
        embed_sched_fence = banz_wave_mme::WaveSchedFenceHandle{};
        embed_enabled     = false;
        dispatch_mode     = banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch;
        pool_ready        = false;
        tables_ready      = false;
    }

    // [Wave 17 Embedded Path A] Lazily builds/caches the resident 40L embedded bucket for
    // `(T, is_splitk, topk_ids_va)` with `U = T * kTopK, m_slot = 1` (ZERO per-token host D2H/H2D!).
    const EmbeddedWaveBucket* ensure_embedded_bucket(
        ge::DirectScalCard& card,
        const ge::MmeDescriptorCache& primary_cache,
        const ge::MmeDescriptorCache* extra_cache,
        uint64_t patch_elf_va,
        uint64_t patch_elf_hash,
        uint32_t T,
        bool c2_rescaled_mode,
        uint64_t topk_ids_va,
        const std::function<bool(const void*, uint64_t, size_t)>& h2d_fn,
        std::string* err = nullptr) {
        auto fail = [&](const std::string& msg) -> const EmbeddedWaveBucket* {
            if (err) *err = msg;
            return nullptr;
        };
        if (!can_embed_path_a(card)) {
            return fail("compute1 embedded Path A fence handle unavailable or context poisoned");
        }
        if (patch_elf_va == 0ULL || topk_ids_va == 0ULL || (topk_ids_va & 3ULL) != 0ULL ||
            T == 0u || T > kMaxWaveT) {
            return fail("invalid patch ELF VA, topk_ids_va, or T out of [1..32]");
        }
        const uint32_t U = T * kTopK;
        if (U == 0u || U > banz_wave_mme::kMaxWaveSlots) {
            return fail("U = T * kTopK exceeds kMaxWaveSlots");
        }
        const bool is_splitk = !c2_rescaled_mode;
        if (bound_kernel_epoch != card.kernel_epoch()) {
            clear_ecb_cache(card, /*clear_embedded=*/true);
            bound_kernel_epoch = card.kernel_epoch();
        }

        // Fixed max-bucket scratch layout (shared across standalone + embedded buckets so scratch VA never moves!).
        constexpr uint64_t kMaxMTot = banz::compact::enabled ? 2048ULL : 1024ULL;
        constexpr uint64_t kMaxRoutes = uint64_t(kMaxWaveT) * kTopK; // 256
        uint64_t off = 0ULL;
        auto alloc_off = [&](uint64_t bytes) noexcept {
            const uint64_t r = off;
            off += align_up(std::max<uint64_t>(256ULL, bytes), 256ULL);
            return r;
        };
        const uint64_t o_exp_ids       = alloc_off(uint64_t(banz_wave_mme::kMaxWaveSlots) * 4ULL);
        const uint64_t o_slot_tok      = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_slot_exp      = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_slot_rw       = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_tok_slot      = alloc_off(kMaxRoutes * 4ULL);
        const uint64_t o_tok_w         = alloc_off(kMaxRoutes * 4ULL);
        (void)o_exp_ids; (void)o_slot_tok; (void)o_slot_exp; (void)o_slot_rw; (void)o_tok_slot; (void)o_tok_w;
        const uint64_t o_x_sc          = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_mid_sc        = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_x_bkt         = alloc_off(kMaxMTot * kHidden);
        const uint64_t o_x_k128        = alloc_off(kMaxMTot * kHidden);
        const uint64_t o_gu_bkt        = alloc_off(kMaxMTot * kMoeGateUp * 2ULL);
        const uint64_t o_mid_bkt       = alloc_off(kMaxMTot * kMoeInter);
        const uint64_t o_mid_k128      = alloc_off(kMaxMTot * kMoeInter);
        const uint64_t o_dn_bkt        = alloc_off(kMaxMTot * kHidden * 2ULL);
        const uint64_t part_gu_sz      = kMaxMTot * kMoeGateUp * (kHidden / 128u) * 2ULL;
        const uint64_t part_dn_sz      = kMaxMTot * kHidden * (kMoeInter / 128u) * 2ULL;
        const uint64_t o_part          = alloc_off(std::max(part_gu_sz, part_dn_sz));
        // Static identity routing tables for embedded Path A (never overwritten by standalone h2d_slab!):
        const uint64_t o_emb_slot_tok  = alloc_off(kMaxRoutes * 4ULL);
        const uint64_t o_emb_tok_slot  = alloc_off(kMaxRoutes * 4ULL);

        std::string aerr;
        if (!scratch.valid() || scratch.bytes < off) {
            routing_tables_uploaded_va = 0ULL;
            routing_tables_uploaded_T  = 0u;
            clear_ecb_cache(card, /*clear_embedded=*/true);
            if (scratch.valid()) card.free_hbm(scratch);
            scratch = card.alloc_hbm(align_up(off, 4096ULL), &aerr);
            if (!scratch.valid()) return fail("scratch HBM alloc failed: " + aerr);
        }
        const uint64_t sb = scratch.dev_va;
        if (!ensure_embedded_routing_tables_uploaded(sb, o_emb_slot_tok, o_emb_tok_slot, T, h2d_fn, &aerr)) {
            return fail(aerr);
        }

        const uint64_t ebkey = (uint64_t(T) * 11400714819323198485ULL) ^
                               (topk_ids_va * 14029467366897019727ULL) ^
                               (is_splitk ? 0x55AA55AA55AA55AAULL : 0xAA55AA55AA55AA55ULL);
        auto it = embed_buckets.find(ebkey);
        if (it != embed_buckets.end() && it->second.valid() &&
            it->second.T == T && it->second.is_splitk == is_splitk &&
            it->second.scratch_va == sb && it->second.topk_ids_va == topk_ids_va) {
            ++wave_ecb_hits;
            return &it->second;
        }
        if (it != embed_buckets.end()) {
            free_embedded_bucket(card, it->second, !card_poisoned && !card.poisoned());
            embed_buckets.erase(it);
            ++embed_bucket_epoch;
        }

        ge::MmeDescriptorTemplate gu_tmpl{}, dn_tmpl{};
        const uint32_t k_gu_eff = is_splitk ? 128u : kHidden;
        const uint32_t k_dn_eff = is_splitk ? 128u : kMoeInter;
        if (!resolve_fp8_mme_tmpl(primary_cache, extra_cache, /*m_slot=*/1u, k_gu_eff, kMoeGateUp, gu_tmpl, &aerr) ||
            !resolve_fp8_mme_tmpl(primary_cache, extra_cache, /*m_slot=*/1u, k_dn_eff, kHidden, dn_tmpl, &aerr)) {
            return fail("MME FP8 m_slot=1 template unavailable: " + aerr);
        }

        EmbeddedWaveBucket nb{};
        nb.T           = T;
        nb.U           = U;
        nb.m_slot      = 1u;
        nb.is_splitk   = is_splitk;
        nb.topk_ids_va = topk_ids_va;
        nb.scratch_va  = sb;
        nb.v_slot_tok  = sb + o_emb_slot_tok;
        nb.v_tok_slot  = sb + o_emb_tok_slot;
        nb.v_x_sc      = sb + o_x_sc;
        nb.v_mid_sc    = sb + o_mid_sc;
        nb.v_x_bkt     = sb + o_x_bkt;
        nb.v_x_k128    = sb + o_x_k128;
        nb.v_gu_bkt    = sb + o_gu_bkt;
        nb.v_mid_bkt   = sb + o_mid_bkt;
        nb.v_mid_k128  = sb + o_mid_k128;
        nb.v_dn_bkt    = sb + o_dn_bkt;
        nb.v_part      = sb + o_part;

        std::vector<uint8_t> raw_gu, raw_dn;
        if (!build_wave_ecb_for_shape(
                gu_tmpl, U, /*m_slot=*/1u, kHidden, kMoeGateUp, is_splitk, false,
                nb.v_x_bkt, is_splitk ? nb.v_part : nb.v_gu_bkt,
                layer_gu_exp0_va[0], raw_gu, nb.gu_plan, &aerr) ||
            !build_wave_ecb_for_shape(
                dn_tmpl, U, /*m_slot=*/1u, kMoeInter, kHidden, is_splitk, false,
                nb.v_mid_bkt, is_splitk ? nb.v_part : nb.v_dn_bkt,
                layer_dn_exp0_va[0], raw_dn, nb.dn_plan, &aerr)) {
            return fail("wave ECB build failed: " + aerr);
        }
        if (!pool.upload_image(card, raw_gu, ge::kScalGroupMme, nb.gu_plan.dyn_off, nb.gu_plan.stat_off,
                               nb.gu_plan.eng_offset_chunks, nb.gu_plan.single_static,
                               /*prefer_hbm=*/true, nb.gu_img, &aerr) ||
            !pool.upload_image(card, raw_dn, ge::kScalGroupMme, nb.dn_plan.dyn_off, nb.dn_plan.stat_off,
                               nb.dn_plan.eng_offset_chunks, nb.dn_plan.single_static,
                               /*prefer_hbm=*/true, nb.dn_img, &aerr) ||
            nb.gu_img.host_ptr != nullptr || nb.dn_img.host_ptr != nullptr) {
            free_embedded_bucket(card, nb, true);
            return fail("failed uploading wave MME ECBs to hbm_shared: " + aerr);
        }
        const size_t gu_rec_bytes = nb.gu_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord);
        const size_t dn_rec_bytes = nb.dn_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord);
        nb.gu_rec_hbm = card.alloc_hbm(align_up(gu_rec_bytes, 256ULL), &aerr);
        nb.dn_rec_hbm = card.alloc_hbm(align_up(dn_rec_bytes, 256ULL), &aerr);
        if (!nb.gu_rec_hbm.valid() || !nb.dn_rec_hbm.valid() ||
            !h2d_fn(nb.gu_plan.records.data(), nb.gu_rec_hbm.dev_va, gu_rec_bytes) ||
            !h2d_fn(nb.dn_plan.records.data(), nb.dn_rec_hbm.dev_va, dn_rec_bytes)) {
            free_embedded_bucket(card, nb, true);
            return fail("failed uploading embedded patch records: " + aerr);
        }

        // Build & upload 40 per-layer (GU, DN) signaling TPC patcher ECB images targeting `embed_sched_fence`!
        // `gu_patch_img[l]` invalidates TPC I-cache (follows k_moe_mme_ops/k_hc_ops);
        // `dn_patch_img[l]` runs immediately after `gu_patch_img[l]` (warm I-cache!).
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            banz_wave_mme::WavePatchLaunchConfig gpc{};
            gpc.kernel_text_hbm_va = patch_elf_va;
            gpc.kernel_code_hash   = patch_elf_hash;
            gpc.small_vlm          = false;
            gpc.expert_ids_va      = topk_ids_va;
            gpc.expert_addr_tbl_va = layer_gu_tbl_va[l];
            gpc.patch_records_va   = nb.gu_rec_hbm.dev_va;
            gpc.ecb_buf_va         = nb.gu_img.exec_dev_va;
            gpc.num_patches        = static_cast<uint32_t>(nb.gu_plan.records.size());
            gpc.num_slots          = U;
            gpc.num_experts        = kNumExperts;
            gpc.ecb_num_dwords     = nb.gu_plan.ecb_num_dwords;
            gpc.num_tpcs           = 0u;
            gpc.signal_after       = true;

            banz_wave_mme::WavePatchLaunchConfig dpc = gpc;
            dpc.expert_addr_tbl_va = layer_dn_tbl_va[l];
            dpc.patch_records_va   = nb.dn_rec_hbm.dev_va;
            dpc.ecb_buf_va         = nb.dn_img.exec_dev_va;
            dpc.num_patches        = static_cast<uint32_t>(nb.dn_plan.records.size());
            dpc.ecb_num_dwords     = nb.dn_plan.ecb_num_dwords;

            ge::TpcLaunchParams gtp{}, dtp{};
            std::vector<uint8_t> raw_gp, raw_dp;
            if (!banz_wave_mme::build_patch_mme_ecb_tpc_params(gpc, gtp, &aerr) ||
                !banz_wave_mme::build_patch_mme_ecb_tpc_params(dpc, dtp, &aerr) ||
                !banz_wave_mme::build_patch_mme_ecb_signaling_image(
                    gtp, embed_sched_fence.sob_addr64(), card.tpc_sink_sob_lbw(),
                    card.tpc_completions(), /*invalidate_icache=*/true,
                    raw_gp, nb.gu_patch_meta[l], &aerr) ||
                !banz_wave_mme::build_patch_mme_ecb_signaling_image(
                    dtp, embed_sched_fence.sob_addr64(), card.tpc_sink_sob_lbw(),
                    card.tpc_completions(), /*invalidate_icache=*/false,
                    raw_dp, nb.dn_patch_meta[l], &aerr) ||
                !pool.upload_image(card, raw_gp, ge::kScalGroupTpc,
                                   nb.gu_patch_meta[l].dyn_off, nb.gu_patch_meta[l].stat_off,
                                   nb.gu_patch_meta[l].eng_offset_chunks, nb.gu_patch_meta[l].single_static,
                                   /*prefer_hbm=*/true, nb.gu_patch_img[l], &aerr) ||
                !pool.upload_image(card, raw_dp, ge::kScalGroupTpc,
                                   nb.dn_patch_meta[l].dyn_off, nb.dn_patch_meta[l].stat_off,
                                   nb.dn_patch_meta[l].eng_offset_chunks, nb.dn_patch_meta[l].single_static,
                                   /*prefer_hbm=*/true, nb.dn_patch_img[l], &aerr)) {
                free_embedded_bucket(card, nb, true);
                return fail("failed building/uploading layer " + std::to_string(l) + " patcher ECB: " + aerr);
            }
        }

        auto res = embed_buckets.emplace(ebkey, std::move(nb));
        ++wave_ecb_builds;
        return &res.first->second;
    }

    bool submit_mme_image_sync(ge::DirectScalCard& card,
                               const banz_moe_mme::StaticEcbImage& img,
                               std::string* err = nullptr) const {
        if (!img.valid()) return false;
        static constexpr uint8_t kAllGrps[4] = {
            ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
        };
        ge::CommandStreamBuilder ccb;
        ccb.set_command_alignment(card.compute_cmd_align());
        ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                  card.compute_barrier_target_all(),
                                  kAllGrps, 4u, true, true, 1u, false);
        banz_moe_mme::enqueue_static_image(ccb, img, nullptr);
        ccb.emit_dispatch_barrier(kAllGrps, 4u);
        ccb.pad_to_256();
        if (ccb.has_error()) {
            if (err) *err = "Qwen4WaveMmeMoeCtx: CCB build error";
            return false;
        }
        uint64_t target = 0ULL;
        const bool sub_ok = card.submit_compute_ccb(ccb.bytes(), &target, nullptr, err);
        card.reset_recipe_base_trackers();
        if (!sub_ok) return false;
        return card.wait_compute_cg(target, 15000.0, err);
    }

    bool try_run_layer(
        ge::DirectScalCard& card,
        const ge::MmeDescriptorCache& primary_cache,
        const ge::MmeDescriptorCache* extra_cache,
        uint64_t patch_elf_va,
        uint64_t patch_elf_hash,
        uint64_t moe_ops_va,
        uint64_t moe_ops_hash,
        uint64_t hc_ops_va,
        uint64_t hc_ops_hash,
        uint64_t dummy_va,
        uint32_t layer_idx,
        uint32_t T,
        bool c2_rescaled_mode,
        uint64_t x_bf16_va,
        uint64_t topk_ids_va,
        uint64_t topk_w_va,
        uint64_t sc_gu_va,
        uint64_t sc_dn_va,
        uint64_t out_bf16_va,
        uint64_t route_act_va, uint64_t route_scale_va,
        const std::function<bool(const void*, uint64_t, size_t)>& h2d_fn,
        const std::function<bool(void*, uint64_t, size_t)>& d2h_fn,
        const std::function<bool(const ge::TpcLaunchParams&, const char*)>& run_tpc_fn) {
        if (!pool_ready || !tables_ready || card_poisoned || card.poisoned() ||
            patch_elf_va == 0ULL || moe_ops_va == 0ULL ||
            layer_idx >= kNumLayers || T == 0u || T > kMaxWaveT) {
            return false;
        }
        const bool is_splitk = !c2_rescaled_mode;
        if (is_splitk && hc_ops_va == 0ULL) return false;

        uint32_t U = 0u, m_slot = 0u;
        if (!select_bucket(T, U, m_slot)) return false;
#ifdef BANZ_WAVE_FP32_PARTIALS
        // One matrix row per original route. The vector down projection reads
        // these rows directly, without a scatter or padded expert buckets.
        if (!is_splitk || T > 16u || !route_act_va || !route_scale_va) return false;
        U = T * kTopK;
        m_slot = 1u;
        constexpr bool wide = true;
#else
        constexpr bool wide = false;
#endif
        const bool pack_inputs = banz_wave_mme::needs_k128_pack(is_splitk, m_slot);
        if (bound_kernel_epoch != card.kernel_epoch()) {
            clear_ecb_cache(card);
            bound_kernel_epoch = card.kernel_epoch();
        }

        const uint32_t gu_kb = is_splitk ? (kHidden / 128u) : 1u;
        const uint32_t dn_kb = is_splitk ? (kMoeInter / 128u) : 1u;
        const uint64_t m_tot = uint64_t(U) * m_slot;
        const size_t total_routes = size_t(T) * kTopK;
        const uint64_t r_bytes = uint64_t(total_routes) * 4ULL;

        // Fetch router top-k IDs & weights (<= 1 KiB for T <= 32).
        h_ids.resize(total_routes);
        h_w.resize(total_routes);
        const bool can_coal_d2h =
            (topk_w_va > topk_ids_va) &&
            ((topk_w_va - topk_ids_va) >= r_bytes) &&
            ((topk_w_va - topk_ids_va) + r_bytes <= r_bytes * 2ULL + 65536ULL) &&
            (card.scratch_bytes() == 0ULL || (topk_w_va - topk_ids_va) + r_bytes <= card.scratch_bytes());
        if (can_coal_d2h) {
            const uint64_t gap = topk_w_va - topk_ids_va;
            const size_t span = size_t(gap + r_bytes);
            if (d2h_slab.size() < span) d2h_slab.resize(span);
            if (!d2h_fn(d2h_slab.data(), topk_ids_va, span)) return false;
            std::memcpy(h_ids.data(), d2h_slab.data(), size_t(r_bytes));
            std::memcpy(h_w.data(), d2h_slab.data() + gap, size_t(r_bytes));
        } else {
            if (!d2h_fn(h_ids.data(), topk_ids_va, total_routes * sizeof(int32_t))) return false;
            if (!d2h_fn(h_w.data(), topk_w_va, total_routes * sizeof(float))) return false;
        }

        uint32_t active_slots = 0u;
        if (wide) {
            h_expert_ids.resize(U);
            h_slot_tok.resize(U);
            h_slot_exp.resize(U);
            h_slot_rw.resize(U);
            h_tok_slot.resize(U);
            h_tok_w.resize(U);
            for (uint32_t r = 0; r < U; ++r) {
                if (uint32_t(h_ids[r]) >= kNumExperts) return false;
                h_expert_ids[r] = h_slot_exp[r] = h_ids[r];
                h_slot_tok[r] = int32_t(r / kTopK);
                h_slot_rw[r] = h_tok_w[r] = h_w[r];
                h_tok_slot[r] = int32_t(r);
            }
        } else if (!pack_wave_slots(T, kTopK, kNumExperts, U, m_slot, h_ids.data(), h_w.data(),
                             h_expert_ids, h_slot_tok, h_slot_exp, h_slot_rw,
                             h_tok_slot, h_tok_w, active_slots)) {
            return false;
        }

        // Fixed max-bucket scratch layout (shared across all 40 layers for this bucket!).
        // Size once for worst-case M_tot=1024 so scratch VA never moves across buckets!
        constexpr uint64_t kMaxMTot = banz::compact::enabled ? 2048ULL : 1024ULL;
        constexpr uint64_t kMaxRoutes = uint64_t(kMaxWaveT) * kTopK;
        uint64_t off = 0ULL;
        auto alloc_off = [&](uint64_t bytes) noexcept {
            const uint64_t r = off;
            off += align_up(std::max<uint64_t>(256ULL, bytes), 256ULL);
            return r;
        };
        const uint64_t o_exp_ids  = alloc_off(uint64_t(banz_wave_mme::kMaxWaveSlots) * 4ULL);
        const uint64_t o_slot_tok = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_slot_exp = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_slot_rw  = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_tok_slot = alloc_off(kMaxRoutes * 4ULL);
        const uint64_t o_tok_w    = alloc_off(kMaxRoutes * 4ULL);
        const uint64_t o_h2d_end  = off;
        const uint64_t o_x_sc     = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_mid_sc   = alloc_off(kMaxMTot * 4ULL);
        const uint64_t o_x_bkt    = alloc_off(kMaxMTot * kHidden);
        const uint64_t o_x_k128   = alloc_off(kMaxMTot * kHidden);
        constexpr uint64_t gu_element_bytes = 2;
        constexpr auto gu_dtype = ge::kTpcDtBf16;
        constexpr int gu_flags = 1;
        const uint64_t o_gu_bkt   = alloc_off(kMaxMTot * kMoeGateUp * gu_element_bytes);
        const uint64_t o_mid_bkt  = alloc_off(kMaxMTot * kMoeInter);
        const uint64_t o_mid_k128 = alloc_off(kMaxMTot * kMoeInter);
        const uint64_t o_dn_bkt   = alloc_off(kMaxMTot * kHidden * 2ULL);
        const auto output = wide ? ge::MmeDType::FP32 : ge::MmeDType::BF16;
        const auto partial_type = wide ? ge::kTpcDtFp32 : ge::kTpcDtBf16;
        const uint64_t partial_bytes = wide ? 4ULL : 2ULL;
        const uint64_t part_gu_sz = kMaxMTot * kMoeGateUp * (kHidden / 128u) * partial_bytes;
        const uint64_t part_dn_sz = kMaxMTot * kHidden * (kMoeInter / 128u) * partial_bytes;
        const uint64_t o_part     = alloc_off(std::max(part_gu_sz, part_dn_sz));

        std::string err;
        if (!scratch.valid() || scratch.bytes < off) {
            routing_tables_uploaded_va = 0ULL;
            routing_tables_uploaded_T  = 0u;
            clear_ecb_cache(card);
            if (scratch.valid()) card.free_hbm(scratch);
            scratch = card.alloc_hbm(align_up(off, 4096ULL), &err);
            if (!scratch.valid()) return false;
        }
        const uint64_t sb = scratch.dev_va;
        const uint64_t v_exp_ids  = sb + o_exp_ids;
        const uint64_t v_slot_exp = sb + o_slot_exp;
        const uint64_t v_slot_tok = sb + o_slot_tok;
        const uint64_t v_tok_slot = sb + o_tok_slot;
        const uint64_t v_tok_w    = sb + o_tok_w;
        const uint64_t v_x_sc     = sb + o_x_sc;
        const uint64_t v_mid_sc   = sb + o_mid_sc;
        const uint64_t v_x_bkt    = sb + o_x_bkt;
        const uint64_t v_x_k128   = sb + o_x_k128;
        const uint64_t v_gu_bkt   = sb + o_gu_bkt;
        const uint64_t v_mid_bkt  = sb + o_mid_bkt;
        const uint64_t v_mid_k128 = sb + o_mid_k128;
        const uint64_t v_dn_bkt   = sb + o_dn_bkt;
        const uint64_t v_part     = sb + o_part;


        // Per-bucket resident wave ECB lookup or lazy compile (reused across all 40 layers!).
        const uint64_t bkey = (uint64_t(U) << 16) | (uint64_t(m_slot) << 4) | (is_splitk ? 1ULL : 0ULL);
        auto it = buckets.find(bkey);
        if (it == buckets.end() || !it->second.valid() || it->second.scratch_va != sb) {
            if (it != buckets.end()) {
                pool.free_image(it->second.gu_img);
                pool.free_image(it->second.dn_img);
                card.free_hbm(it->second.gu_rec_hbm);
                card.free_hbm(it->second.dn_rec_hbm);
                buckets.erase(it);
            }
            ge::MmeDescriptorTemplate gu_tmpl{}, dn_tmpl{};
            const uint32_t k_gu_eff = is_splitk ? 128u : kHidden;
            const uint32_t k_dn_eff = is_splitk ? 128u : kMoeInter;
            if (!resolve_fp8_mme_tmpl(primary_cache, extra_cache, m_slot, k_gu_eff, kMoeGateUp, gu_tmpl, &err, output) ||
                !resolve_fp8_mme_tmpl(primary_cache, extra_cache, m_slot, k_dn_eff, kHidden, dn_tmpl, &err, output)) {
                if (!warned_fallback) {
                    std::fprintf(stderr, "[W15-WAVE-MME] fail-closed MME shape fallback (T=%u U=%u m=%u): %s\n",
                                 T, U, m_slot, err.c_str());
                    warned_fallback = true;
                }
                return false;
            }
            ResidentWaveBucket nb{};
            nb.U          = U;
            nb.m_slot     = m_slot;
            nb.is_splitk  = is_splitk;
            nb.use_rmw_dn = false; // Per-N-block / 2D block-128 scales applied in Mode 2 before weighted combine
            nb.scratch_va = sb;
            std::vector<uint8_t> raw_gu, raw_dn;
            if (!build_wave_ecb_for_shape(
                    gu_tmpl, U, m_slot, kHidden, kMoeGateUp, is_splitk, false,
                    pack_inputs ? v_x_k128 : v_x_bkt, is_splitk ? v_part : v_gu_bkt,
                    layer_gu_exp0_va[0], raw_gu, nb.gu_plan, &err) ||
                !build_wave_ecb_for_shape(
                    dn_tmpl, U, m_slot, kMoeInter, kHidden, is_splitk, false,
                    pack_inputs ? v_mid_k128 : v_mid_bkt, is_splitk ? v_part : v_dn_bkt,
                    layer_dn_exp0_va[0], raw_dn, nb.dn_plan, &err)) {
                if (!warned_fallback) {
                    std::fprintf(stderr, "[W15-WAVE-MME] fail-closed ECB build fallback: %s\n", err.c_str());
                    warned_fallback = true;
                }
                return false;
            }
            // Upload BOTH wave ECB images strictly into `hbm_shared` (`prefer_hbm = true`)!
            if (!pool.upload_image(card, raw_gu, ge::kScalGroupMme, nb.gu_plan.dyn_off, nb.gu_plan.stat_off,
                                   nb.gu_plan.eng_offset_chunks, nb.gu_plan.single_static,
                                   /*prefer_hbm=*/true, nb.gu_img, &err) ||
                !pool.upload_image(card, raw_dn, ge::kScalGroupMme, nb.dn_plan.dyn_off, nb.dn_plan.stat_off,
                                   nb.dn_plan.eng_offset_chunks, nb.dn_plan.single_static,
                                   /*prefer_hbm=*/true, nb.dn_img, &err) ||
                nb.gu_img.host_ptr != nullptr || nb.dn_img.host_ptr != nullptr) {
                pool.free_image(nb.gu_img);
                pool.free_image(nb.dn_img);
                return false;
            }
            const size_t gu_rec_bytes = nb.gu_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord);
            const size_t dn_rec_bytes = nb.dn_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord);
            nb.gu_rec_hbm = card.alloc_hbm(align_up(gu_rec_bytes, 256ULL), &err);
            nb.dn_rec_hbm = card.alloc_hbm(align_up(dn_rec_bytes, 256ULL), &err);
            if (!nb.gu_rec_hbm.valid() || !nb.dn_rec_hbm.valid() ||
                !h2d_fn(nb.gu_plan.records.data(), nb.gu_rec_hbm.dev_va, gu_rec_bytes) ||
                !h2d_fn(nb.dn_plan.records.data(), nb.dn_rec_hbm.dev_va, dn_rec_bytes)) {
                pool.free_image(nb.gu_img);
                pool.free_image(nb.dn_img);
                card.free_hbm(nb.gu_rec_hbm);
                card.free_hbm(nb.dn_rec_hbm);
                return false;
            }
            it = buckets.emplace(bkey, std::move(nb)).first;
            ++wave_ecb_builds;
        } else {
            ++wave_ecb_hits;
        }
        ResidentWaveBucket& bkt = it->second;

        if (!banz_wave_mme::validate_wave_expert_ids_for_rmw(
                h_expert_ids.data(), U, kNumExperts, bkt.dn_plan.rmw_bf16_add_enabled, &err)) {
            return false;
        }

        // Single coalesced H2D upload of `expert_ids[0..U-1]` and compact routing tables!
        if (h2d_slab.size() < size_t(o_h2d_end)) h2d_slab.resize(size_t(o_h2d_end), 0u);
        std::memcpy(h2d_slab.data() + o_exp_ids,  h_expert_ids.data(), h_expert_ids.size() * 4u);
        std::memcpy(h2d_slab.data() + o_slot_tok, h_slot_tok.data(),   h_slot_tok.size() * 4u);
        std::memcpy(h2d_slab.data() + o_slot_exp, h_slot_exp.data(),   h_slot_exp.size() * 4u);
        std::memcpy(h2d_slab.data() + o_slot_rw,  h_slot_rw.data(),    h_slot_rw.size() * 4u);
        std::memcpy(h2d_slab.data() + o_tok_slot, h_tok_slot.data(),   h_tok_slot.size() * 4u);
        std::memcpy(h2d_slab.data() + o_tok_w,    h_tok_w.data(),      h_tok_w.size() * 4u);
        if (!h2d_fn(h2d_slab.data(), sb, size_t(o_h2d_end))) return false;

        const auto dum = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
        const uint32_t mb0 = std::max(1u, static_cast<uint32_t>((m_tot + 23ULL) / 24ULL));

        auto pack_k128 = [&](uint64_t src_flat, uint64_t dst_k128, uint32_t K_dim, const char* tag) -> bool {
            const uint32_t nkb = K_dim / 128u;
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                ge::TpcLaunchParams cp{};
                cp.kernel_text_hbm_va = hc_ops_va;
                cp.code_hash          = hc_ops_hash;
                cp.small_vlm          = false;
                cp.tensors = {
                    banz_moe_mme::make_tpc_tensor(src_flat + uint64_t(kb) * 128ULL,
                                                  ge::kTpcDtBf16, 64u, uint32_t(m_tot), 1u, K_dim / 2u),
                    dum,
                    dum,
                    ge::make_tpc_tensor_2d(dst_k128 + uint64_t(kb) * m_tot * 128ULL,
                                           ge::kTpcDtBf16, 64u, uint32_t(m_tot)),
                };
                cp.srfs = {3u, 1u, f2u(1.0f)};
                for (int d = 0; d < 5; ++d) {
                    cp.base_cord[d] = 0u;
                    cp.grid_size[d] = 1u;
                    cp.box_size[d]  = 1u;
                }
                cp.grid_size[1] = uint32_t(m_tot);
                cp.box_size[1]  = mb0;
                if (!run_tpc_fn(cp, tag)) return false;
            }
            return true;
        };

        auto run_patch_then_mme = [&](const banz_wave_mme::WaveMmeEcbPlan& plan,
                                      banz_moe_mme::StaticEcbImage& img,
                                      uint64_t tbl_va,
                                      uint64_t rec_va,
                                      bool is_down_wave,
                                      const char* ptag) -> bool {
            if (card_poisoned || card.poisoned() || !img.valid()) return false;
            banz_wave_mme::WavePatchLaunchConfig pcfg{};
            pcfg.kernel_text_hbm_va = patch_elf_va;
            pcfg.kernel_code_hash   = patch_elf_hash;
            pcfg.small_vlm          = false;
            pcfg.expert_ids_va      = v_exp_ids;
            pcfg.expert_addr_tbl_va = tbl_va;
            pcfg.patch_records_va   = rec_va;
            pcfg.ecb_buf_va         = img.exec_dev_va;
            pcfg.num_patches        = static_cast<uint32_t>(plan.records.size());
            pcfg.num_slots          = plan.num_slots;
            pcfg.num_experts        = kNumExperts;
            pcfg.ecb_num_dwords     = plan.ecb_num_dwords;
            pcfg.num_tpcs           = 0u; // auto-select min(24u, num_patches)
            pcfg.signal_after       = true;

            // [Wave 16 Path A] Preferred single-CCB Scheduler-ARC fence dispatch (`kSingleCcbSchedFence`):
            // 1 host CCB runs `banz_patch_mme_ecb.o` -> `sm=1` MON_EXP_FENCE_UPDATE + FENCE_WAIT -> MME wave.
            // Falls back cleanly to `kSeparateCcbDispatch` if `sm=1` handle or signaling image build unavailable!
            if (dispatch_mode == banz_wave_mme::WaveMmeDispatchMode::kSingleCcbSchedFence &&
                sched_fence.valid() && card.tpc_sink_sob_lbw() != 0u) {
                const uint64_t skey = (bkey * 11400714819323198485ULL) ^
                                      (uint64_t(layer_idx) * 14029467366897019727ULL) ^
                                      (is_down_wave ? 0xD00D00D00D00D00DULL : 0x5A5A5A5A5A5A5A5AULL);
                auto sit = single_ccb_stages.find(skey);
                bool sc_ready = (sit != single_ccb_stages.end() && sit->second.valid());
                if (!sc_ready) {
                    if (sit != single_ccb_stages.end()) {
                        pool.free_image(sit->second.patch_img);
                        single_ccb_stages.erase(sit);
                    }
                    ge::TpcLaunchParams tp{};
                    std::vector<uint8_t> raw_patch;
                    CachedSingleCcbStage ns{};
                    std::string serr;
                    if (banz_wave_mme::build_patch_mme_ecb_tpc_params(pcfg, tp, &serr) &&
                        banz_wave_mme::build_patch_mme_ecb_signaling_image(
                            tp, sched_fence.sob_addr64(), card.tpc_sink_sob_lbw(),
                            card.tpc_completions(), /*invalidate_icache=*/false,
                            raw_patch, ns.patch_meta, &serr) &&
                        pool.upload_image(card, raw_patch, ge::kScalGroupTpc,
                                          ns.patch_meta.dyn_off, ns.patch_meta.stat_off,
                                          ns.patch_meta.eng_offset_chunks, ns.patch_meta.single_static,
                                          /*prefer_hbm=*/true, ns.patch_img, &serr)) {
                        banz_wave_mme::WaveSingleCcbStage st{};
                        st.patch_tpc         = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(ns.patch_img);
                        st.patch_active_tpcs = ns.patch_meta.active_tpcs;
                        st.wave_mme          = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(img);
                        st.layer_index       = layer_idx;
                        st.is_down_wave      = is_down_wave;
                        const auto scfg = banz_wave_mme::WaveSingleCcbConfig::from_card(card);
                        banz_wave_mme::WaveSingleCcbVerifyReport vrep{};
                        if (banz_wave_mme::build_wave_mme_single_ccb(
                                scfg, sched_fence, {st}, ns.single_ccb, nullptr, &serr) &&
                            banz_wave_mme::verify_wave_mme_single_ccb_packets(
                                ns.single_ccb, sched_fence, 1u, &vrep, &serr)) {
                            sit = single_ccb_stages.emplace(skey, std::move(ns)).first;
                            sc_ready = true;
                        } else {
                            pool.free_image(ns.patch_img);
                        }
                    } else {
                        pool.free_image(ns.patch_img);
                    }
                }
                if (sc_ready) {
                    uint64_t target = 0ULL;
                    const bool sub_ok = card.submit_compute_ccb(sit->second.single_ccb, &target, nullptr, &err);
                    card.reset_recipe_base_trackers();
                    if (!sub_ok) return false;
                    if (!card.wait_compute_cg(target, 15000.0, &err)) {
                        // [audit W16 P1-3] Quarantine potentially in-flight patch + MME SCAL images,
                        // poison context, erase stage, and force kSeparateCcbDispatch!
                        quarantine_path_a_timeout(skey, img);
                        return false;
                    }
                    ++single_ccb_dispatches;
                    return true;
                }
            }

            ge::ChainOpSpec patch_op{};
            if (!banz_wave_mme::build_patch_mme_ecb_op(pcfg, patch_op, &err)) return false;
            // Enforce P1-7 Scheduler-ARC barrier discipline (`kSeparateCcbDispatch`) before MME ECB!
            if (!banz_wave_mme::validate_patch_mme_dispatch_barrier(
                    patch_op, banz_wave_mme::WaveMmeDispatchBarrier::kSeparateCcbDispatch, &err)) {
                return false;
            }
            if (!run_tpc_fn(patch_op.tpc, ptag)) return false;
            ++separate_ccb_dispatches;
            return submit_mme_image_sync(card, img, &err);
        };

        // Stage 1: Gather + dynamic FP8 row quant (+ K-128 pack if exact 2D block-128 Split-K)
        {
            const std::array<ge::BlockTpcTensor, 6> ts = {
                ge::make_tpc_tensor_2d(x_bf16_va, ge::kTpcDtBf16, kHidden, T),
                banz_moe_mme::make_tpc_tensor(v_slot_tok, ge::kTpcDtInt32, uint32_t(m_tot)),
                dum,
                banz_moe_mme::make_tpc_tensor(v_x_bkt, ge::kTpcDtUint8, kHidden, uint32_t(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, uint32_t(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 0, int32_t(kHidden), int32_t(m_tot), 0,
                    /*flags=*/2, 0.0f, uint32_t(m_tot), 1u, 1u, mb0, 1u, 1u, moe_ops_hash),
                    "wave_gather_f8")) {
                return false;
            }
            if (pack_inputs && !pack_k128(v_x_bkt, v_x_k128, kHidden, "wave_pack_x_k128")) {
                return false;
            }
        }

        // Stage 2: 24-TPC patch gate_up ECB + Scheduler-ARC barrier + MME FP8 wave + block-128 scale
        if (!run_patch_then_mme(bkt.gu_plan, bkt.gu_img,
                                layer_gu_tbl_va[layer_idx], bkt.gu_rec_hbm.dev_va,
                                /*is_down_wave=*/false, "wave_patch_gu")) {
            return false;
        }
        {
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(kMoeGateUp / 128u, uint32_t(m_tot), b0, b1, 24u);
            const std::array<ge::BlockTpcTensor, 6> ts = {
                banz_moe_mme::make_tpc_tensor(is_splitk ? v_part : v_gu_bkt, partial_type,
                                              kMoeGateUp, uint32_t(m_tot), gu_kb),
                banz_moe_mme::make_tpc_tensor(sc_gu_va, ge::kTpcDtFp32, kMoeGateUp / 128u,
                                              is_splitk ? (kHidden / 128u) : 1u, kNumExperts),
                banz_moe_mme::make_tpc_tensor(v_slot_exp, ge::kTpcDtInt32, uint32_t(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, uint32_t(m_tot)),
                ge::make_tpc_tensor_2d(v_gu_bkt, gu_dtype, kMoeGateUp, uint32_t(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 2, int32_t(kMoeGateUp), int32_t(m_tot),
                    int32_t(gu_kb), wide ? gu_flags : 0, 0.0f,
                    kMoeGateUp / 128u, uint32_t(m_tot), 1u, b0, b1, 1u, moe_ops_hash),
                    "wave_gu_scale_m2")) {
                return false;
            }
        }

        // Stage 3: SwiGLU -> FP8_143 (+ K-128 pack if Split-K)
        {
            const std::array<ge::BlockTpcTensor, 6> ts = {
                ge::make_tpc_tensor_2d(v_gu_bkt, gu_dtype, kMoeGateUp, uint32_t(m_tot)),
                dum,
                banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, uint32_t(m_tot)),
                banz_moe_mme::make_tpc_tensor(wide ? route_act_va : v_mid_bkt, ge::kTpcDtUint8, kMoeInter, uint32_t(m_tot)),
                banz_moe_mme::make_tpc_tensor(wide ? route_scale_va : v_mid_sc, ge::kTpcDtFp32, uint32_t(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 3, int32_t(kMoeInter), int32_t(m_tot), 0,
                    /*sw_flags=*/wide ? 68 : 4, 0.0f, uint32_t(m_tot), 1u, 1u, mb0, 1u, 1u, moe_ops_hash),
                    "wave_swiglu_m3")) {
                return false;
            }
            if (wide) return true;
            if (pack_inputs && !pack_k128(v_mid_bkt, v_mid_k128, kMoeInter, "wave_pack_mid_k128")) {
                return false;
            }
        }

        // Stage 4: 24-TPC patch down ECB + Scheduler-ARC barrier + MME FP8 wave + block-128 scale
        if (!run_patch_then_mme(bkt.dn_plan, bkt.dn_img,
                                layer_dn_tbl_va[layer_idx], bkt.dn_rec_hbm.dev_va,
                                /*is_down_wave=*/true, "wave_patch_dn")) {
            return false;
        }
        {
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(kHidden / 128u, uint32_t(m_tot), b0, b1, 24u);
            const std::array<ge::BlockTpcTensor, 6> ts = {
                banz_moe_mme::make_tpc_tensor(is_splitk ? v_part : v_dn_bkt, partial_type,
                                              kHidden, uint32_t(m_tot), dn_kb),
                banz_moe_mme::make_tpc_tensor(sc_dn_va, ge::kTpcDtFp32, kHidden / 128u,
                                              is_splitk ? (kMoeInter / 128u) : 1u, kNumExperts),
                banz_moe_mme::make_tpc_tensor(v_slot_exp, ge::kTpcDtInt32, uint32_t(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, uint32_t(m_tot)),
                ge::make_tpc_tensor_2d(v_dn_bkt, ge::kTpcDtBf16, kHidden, uint32_t(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 2, int32_t(kHidden), int32_t(m_tot),
                    int32_t(dn_kb), wide ? 1 : 0, 0.0f,
                    kHidden / 128u, uint32_t(m_tot), 1u, b0, b1, 1u, moe_ops_hash),
                    "wave_dn_scale_m2")) {
                return false;
            }
        }

        // Stage 5: Weighted scatter-add combine into `out_bf16_va`
        {
            uint32_t sb0 = 1u, sb1 = 1u;
            banz_moe_mme::choose_scatter_add_boxes(kHidden, T, sb0, sb1);
            const std::array<ge::BlockTpcTensor, 6> ts = {
                ge::make_tpc_tensor_2d(v_dn_bkt, ge::kTpcDtBf16, kHidden, uint32_t(m_tot)),
                ge::make_tpc_tensor_2d(v_tok_slot, ge::kTpcDtInt32, kTopK, T),
                ge::make_tpc_tensor_2d(v_tok_w, ge::kTpcDtFp32, kTopK, T),
                banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, uint32_t(m_tot)),
                ge::make_tpc_tensor_2d(out_bf16_va, ge::kTpcDtBf16, kHidden, T),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 4, int32_t(kHidden), int32_t(T),
                    int32_t(kTopK), /*sc_flags=*/2, 0.0f,
                    kHidden / 128u, T, 1u, sb0, sb1, 1u, moe_ops_hash),
                    "wave_scatter_m4")) {
                return false;
            }
        }

        ++layers_dispatched;
        return true;
    }
};
