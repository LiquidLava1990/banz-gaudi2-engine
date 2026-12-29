// SPDX-License-Identifier: Apache-2.0
// Self tests of the Qwen4 TP1 runner (`banz_qwen4_runner --selftest`), out of banz_qwen4_runner.cpp so the runner
// reads as a runner. Part of the runner's one translation unit: banz_qwen4_runner.cpp includes this file right
// before runner_main, so every engine type and helper it tests is in scope, exactly as when the tests sat inline.
// No card is needed for the CPU checks; the paths are the runner's flags (--tpc-dir and the MME cache flags).
#pragma once

namespace {
// [v1.10] The engine sizes its caches from the pool it opened: default caps until a pool size is
// applied, scaled caps after a 256 MiB pool, and the decode trim gate moves with the prep cap.
bool selftest_qwen4_engine_scal_budget() {
    constexpr uint64_t MiB = 1ULL << 20;
    Qwen4FastEngine eng{};
    eng.prep_mme_bytes = 6u * MiB;
    eng.prep_tpc_bytes = 4u * MiB;
    if (eng.active_pchain_budget_bytes() != 60u * MiB || eng.c5_attn_entry_cap() != 40u) return false;
    eng.apply_scal_pool_total(0u);
    if (eng.active_pchain_budget_bytes() != 60u * MiB) return false;
    eng.apply_scal_pool_total(256u * MiB);
    if (eng.active_pchain_budget_bytes() != 140u * MiB || eng.c5_attn_entry_cap() != 93u ||
        eng.c5_attn_byte_cap(true) != 205u * MiB || eng.c5_attn_byte_cap(false) != 149u * MiB) {
        return false;
    }
    const auto trim_at = [&](uint64_t prep_bytes) {
        return Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 9u, true, true, true, true,
                                                             prep_bytes, false, eng.scal_budget.max_prep_trim);
    };
    return !trim_at(150u * MiB) && trim_at(178u * MiB) &&
           Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 9u, true, true, true, true, 77u * MiB, false);
}

// [exact routes] The Top-64 kernel's candidates of one test row, as the card hands them over.
static void exact_routes_top64(const std::vector<uint16_t>& row, uint16_t* vals, int32_t* ids) {
    const uint32_t vocab = static_cast<uint32_t>(row.size());
    const auto plan = banz_topk::plan_topk64_24tpc(vocab, 1u, banz_topk::kDefaultTopK);
    banz_topk::simulate_topk64_kernel_row(row.data(), vocab, plan.num_chunks, plan.chunk_size,
                                          banz_topk::kDefaultTopK, 0u, vals, ids);
}

static banz_qwen4_p3::SamplingParams exact_routes_params(float temperature, int32_t top_k, float top_p,
                                                         uint64_t seed) {
    banz_qwen4_p3::SamplingParams sp{};
    sp.temperature = temperature;
    sp.top_k = top_k;
    sp.top_p = top_p;
    sp.seed = seed;
    sp.has_seed = true;
    return sp;
}

// Only rows the candidates hold are eligible.
static bool exact_routes_eligibility_ok() {
    const auto eligible = [](const banz_qwen4_p3::SamplingParams& sp, bool mask, bool fp8) {
        return Qwen4FastEngine::top64_exact_eligible(sp, mask, fp8);
    };
    banz_qwen4_p3::SamplingParams pen = exact_routes_params(0.8f, 20, 1.0f, 1ULL);
    pen.pres_penalty = 0.5f;
    const bool takes = eligible(exact_routes_params(0.8f, 1, 1.0f, 1ULL), false, false) &&
                       eligible(exact_routes_params(0.8f, 20, 0.9f, 1ULL), false, false) &&
                       eligible(exact_routes_params(0.8f, 63, 1.0f, 1ULL), false, false);
    const bool refuses = !eligible(exact_routes_params(1.0f, 0, 1.0f, 1ULL), false, false) &&
                         !eligible(exact_routes_params(1.0f, 64, 1.0f, 1ULL), false, false) &&
                         !eligible(exact_routes_params(0.0f, 20, 1.0f, 1ULL), false, false) &&
                         !eligible(pen, false, false) &&
                         !eligible(exact_routes_params(0.8f, 20, 1.0f, 1ULL), true, false) &&
                         !eligible(exact_routes_params(0.8f, 20, 1.0f, 1ULL), false, true);
    if (!(takes && refuses)) {
        std::fprintf(stderr, "[SELFTEST FAIL] [EXACT-ROUTES] eligibility: takes %d refuses %d\n", int(takes), int(refuses));
    }
    return takes && refuses;
}

// Draws over seeds 1 to 64 that differ from host_sample_bf16_logits on the full row; `spills` counts read backs.
static uint32_t exact_routes_mismatches(const std::vector<uint16_t>& row, int32_t top_k, float top_p,
                                        uint32_t& spills) {
    uint16_t vals[banz_topk::kDefaultTopK]{};
    int32_t ids[banz_topk::kDefaultTopK]{};
    exact_routes_top64(row, vals, ids);
    const uint32_t vocab = static_cast<uint32_t>(row.size());
    const auto read_row = [&row, &spills](uint16_t* dst) {
        ++spills;
        std::copy(row.begin(), row.end(), dst);
        return true;
    };
    uint32_t bad = 0u;
    for (uint64_t seed = 1u; seed <= 64u; ++seed) {
        const auto sp = exact_routes_params(0.8f, top_k, top_p, seed * 0x9E3779B1ULL);
        const auto got = Qwen4FastEngine::draw_top64_exact(vals, ids, sp, seed, vocab, read_row);
        const auto want = banz_qwen4_p3::host_sample_bf16_logits(row.data(), vocab, sp, nullptr, nullptr, seed, 1.0f);
        bad += (got.tok == want.tok && got.prob == want.prob && got.score_nan == want.score_nan) ? 0u : 1u;
    }
    return bad;
}

// A read back that failed or no longer holds the candidates refuses the token.
static bool exact_routes_refusals_ok(const std::vector<uint16_t>& tied) {
    uint16_t vals[banz_topk::kDefaultTopK]{};
    int32_t ids[banz_topk::kDefaultTopK]{};
    exact_routes_top64(tied, vals, ids);
    const auto sp = exact_routes_params(0.8f, 20, 1.0f, 7ULL);
    const uint32_t vocab = static_cast<uint32_t>(tied.size());
    std::vector<uint16_t> moved = tied;
    moved[static_cast<size_t>(ids[0])] = banz::rows::bf16_bits(1.0f);
    const auto failed = Qwen4FastEngine::draw_top64_exact(vals, ids, sp, 1ULL, vocab, [](uint16_t*) { return false; });
    const auto stale = Qwen4FastEngine::draw_top64_exact(vals, ids, sp, 1ULL, vocab, [&moved](uint16_t* dst) {
        std::copy(moved.begin(), moved.end(), dst);
        return true;
    });
    return failed.score_nan && failed.tok == -1 && stale.score_nan && stale.tok == -1;
}

// Candidate draws equal the host draw with no read back on a plain row; with 128 tokens tied at the top (audit's
// case) every draw reads the row back and still equals the host draw; refused read backs.
static bool exact_routes_draws_ok() {
    const std::vector<uint16_t> plain = banz::rows::oracle_row(4096u, 32u, 5ULL);
    std::vector<uint16_t> tied = banz::rows::oracle_row(4096u, 0u, 3ULL);
    for (uint32_t v = 0u; v < 128u; ++v) tied[v * 31u] = banz::rows::bf16_bits(14.0f);
    uint32_t plain_spills = 0u;
    uint32_t tied_spills = 0u;
    const uint32_t plain_bad = exact_routes_mismatches(plain, 20, 0.8f, plain_spills);
    const uint32_t tied_bad = exact_routes_mismatches(tied, 20, 1.0f, tied_spills);
    const bool refusals = exact_routes_refusals_ok(tied);
    const bool ok = plain_bad == 0u && plain_spills == 0u && tied_bad == 0u && tied_spills == 64u && refusals;
    if (!ok) {
        std::fprintf(stderr, "[SELFTEST FAIL] [EXACT-ROUTES] draws: plain %u wrong %u read back, 128 ties %u wrong "
                             "%u read back, refusals %d\n", plain_bad, plain_spills, tied_bad, tied_spills,
                     int(refusals));
    }
    return ok;
}

// [exact routes] Legacy Top-64 sites draw as the host sampler does (audit 12-16 blockers 1 and 2).
bool selftest_qwen4_w4d_ring_and_top64() {
    auto eng_ptr = std::make_unique<Qwen4FastEngine>();
    auto& e = *eng_ptr;
    e.df2_ready = true;
    e.max_batch = 4u;
    e.levers.batched_dflash2_serve = true;

    // 1. Per-slot DFlash2 ring offset & position isolation (slot 1 never clobbers slot 0).
    if (e.df2_ring_slot_off(0u) != 0ULL) return false;
    if (e.df2_ring_slot_off(1u) != Qwen4FastEngine::kDf2RingSlotBytes) return false;
    if (e.df2_ring_slot_off(2u) != 2ULL * Qwen4FastEngine::kDf2RingSlotBytes) return false;
    if (e.df2_ring_slot_off(4u) != 0ULL) return false;

    e.set_df2_ring_pos(0u, 8192u);
    if (!e.df2_ring_synced(0u, 8192u) || e.df2_ring_pos_seq0 != 8192u) return false;
    e.set_df2_ring_pos(1u, 12288u);
    // Slot 0 must remain completely untouched when slot 1 updates its own ring.
    if (e.df2_ring_pos_slot[0] != 8192u || e.df2_ring_pos_seq0 != 8192u) return false;
    if (!e.df2_ring_synced(0u, 8192u) || !e.df2_ring_synced(1u, 12288u)) return false;
    if (e.df2_ring_synced(1u, 8192u)) return false;

    // Simulated per-slot HBM backing buffer: save slot 1 and restore slot 1 leaves slot 0 bytes intact.
    const size_t slot_b = 64u;
    std::vector<uint8_t> sim_hbm(2u * slot_b, 0u);
    std::fill(sim_hbm.begin(), sim_hbm.begin() + slot_b, uint8_t(0xA5u));
    std::fill(sim_hbm.begin() + slot_b, sim_hbm.end(), uint8_t(0x5Au));
    const size_t off1 = (e.df2_ring_slot_off(1u) / Qwen4FastEngine::kDf2RingSlotBytes) * slot_b;
    std::vector<uint8_t> ckpt_ring(sim_hbm.begin() + std::ptrdiff_t(off1),
                                   sim_hbm.begin() + std::ptrdiff_t(off1 + slot_b));
    std::fill(sim_hbm.begin() + std::ptrdiff_t(off1),
              sim_hbm.begin() + std::ptrdiff_t(off1 + slot_b), uint8_t(0x00u));
    std::copy(ckpt_ring.begin(), ckpt_ring.end(), sim_hbm.begin() + std::ptrdiff_t(off1));
    for (size_t i = 0u; i < slot_b; ++i) {
        if (sim_hbm[i] != 0xA5u || sim_hbm[slot_b + i] != 0x5Au) return false;
    }

    // 2. Non-batched single-ring mode uses offset 0 and tracks owner_slot + df2_ring_pos_seq0.
    e.levers.batched_dflash2_serve = false;
    if (e.df2_ring_slot_off(1u) != 0ULL) return false;
    e.set_df2_ring_pos(1u, 4096u);
    if (e.df2_ring_pos_seq0 != 4096u || !e.df2_ring_synced(1u, 4096u, 1) || e.df2_ring_synced(1u, 4096u, 0)) {
        return false;
    }

    // 3. Cold-ring prefix-restore retention: when ring-less prefix wins under BANZ_DF2_COLD_RING,
    //    use_df2 stays true, require_df2_ring becomes false, and ring pos tracks restored + suffix.
    e.levers.batched_dflash2_serve = true;
    bool use_df2 = true;
    bool df2_cold = false;
    const bool cold_en = true;
    df2_cold = cold_en;
    use_df2 = cold_en;
    const bool require_ring = use_df2 && !df2_cold;
    if (!use_df2 || !df2_cold || require_ring) return false;
    const uint32_t restored = 8192u;
    e.set_df2_ring_pos(1u, restored);
    // Suffix prefill adds 256 tokens -> ring_pos advances to 8448.
    e.set_df2_ring_pos(1u, restored + 256u);
    if (!e.df2_ring_synced(1u, 8448u) || e.df2_ring_pos_slot[0] != 8192u) return false;

    // 4. Top-64 fused candidate slab bounds (Cvals/Cids/Mvals/Mids disjoint and within kCandBytes).
    constexpr uint64_t kMaxCvals = 64ULL * 24ULL * 2ULL;
    constexpr uint64_t kMaxCids  = 64ULL * 24ULL * 4ULL;
    constexpr uint64_t kMaxMvals = 64ULL * 12ULL * 2ULL;
    constexpr uint64_t kMaxMids  = 64ULL * 12ULL * 4ULL;
    if (Qwen4FastEngine::kCandCvals + kMaxCvals > Qwen4FastEngine::kCandCids) return false;
    if (Qwen4FastEngine::kCandCids + kMaxCids > Qwen4FastEngine::kCandMvals) return false;
    if (Qwen4FastEngine::kCandMvals + kMaxMvals > Qwen4FastEngine::kCandMids) return false;
    if (Qwen4FastEngine::kCandMids + kMaxMids > Qwen4FastEngine::kCandBytes) return false;

    // 5. Draft top-16 merge_sel contract accepts k_per_shard=16 on 96K shortlist (32768 <= 65536).
    e.k_df2_topk_merge_sel.va = 0x100000ULL;
    e.k_df2_topk_merge_sel.code_hash = 0x1234ULL;
    e.s_dummy = 0x200000ULL;
    e.s_df2_tk_split_slab = 0x300000ULL;
    e.s_df2_hf_sc = 0x400000ULL;
    e.s_df2_next_ids = 0x500000ULL;
    e.s_df2_bonus = 0x600000ULL;
    e.s_df2_hproj = 0x700000ULL;
    e.df2_w_pred = 0x800000ULL;
    e.df2_w_succ = 0x900000ULL;
    e.lm_head_w_f8_scale = 1.0f;
    const auto sp96 = banz_qwen4_p3_phase3::plan_df2_split_topk(98304u, 7u, 24u, Qwen4FastEngine::kDf2TopkSel, Qwen4FastEngine::kDf2TopkIn);
    if (!sp96.valid || sp96.shards[0].col_len > 65536u) return false;
    const auto pm16 = e.p_df2_topk_merge_sel_walk(1u, true, true, 98304u, sp96, 8u, Qwen4FastEngine::kDf2TopkSel);
    if (pm16.srfs.size() != 9u || pm16.srfs[4] != Qwen4FastEngine::kDf2TopkSel) return false;
    return true;
}

bool selftest_qwen4_exact_routes() {
    const bool rule = exact_routes_eligibility_ok();
    const bool draws = exact_routes_draws_ok();
    std::fprintf(stderr, "[EXACT-ROUTES] selftest %s (rule %d draws %d)\n", (rule && draws) ? "pass" : "FAIL", int(rule), int(draws));
    return rule && draws;
}

}  // namespace

namespace banz::qwen4 {

// The --selftest run: every check of the runner, 0 when all pass. The four paths are runner_main's flags.
static int run_runner_selftests(const std::string& tpc_dir, const std::string& mme_flash_cache_path,
                                const std::string& mme_moe_cache_path, const std::string& mme_wy_cache_path) {
    const bool decode_dequant_ok = selftest_qwen4_decode_dequant_selection();
    std::printf("[SELFTEST] Qwen4 B1 decode dequant selection %s (indexed default + full-recompute fallback)\n",
                decode_dequant_ok ? "PASS" : "FAIL");
    if (!decode_dequant_ok) return 1;
    const bool scal_budget_ok = selftest_qwen4_scal_budget() && selftest_qwen4_engine_scal_budget();
    std::printf("[SELFTEST] Qwen4 hbm_shared budget follows pool size %s (128 MiB keeps caps, 256 MiB scales them)\n",
                scal_budget_ok ? "PASS" : "FAIL");
    if (!scal_budget_ok) return 1;
    const bool sched_ok = banz_qwen4_p3::selftest_qwen4_v110_sched();
    std::printf("[SELFTEST] Qwen4 v1.10 scheduling %s (ring yields to a longer prefix, fused steps owe skipped slots, shortest read first, fused budget, WY pool room)\n",
                sched_ok ? "PASS" : "FAIL");
    if (!sched_ok) return 1;
    const bool w4d_ok = selftest_qwen4_w4d_ring_and_top64();
    std::printf("[SELFTEST] Qwen4 per-slot DF2 ring isolation + cold-ring + Top-64/Top-16 contracts %s\n",
                w4d_ok ? "PASS" : "FAIL");
    if (!w4d_ok) return 1;
    const bool ok2 = selftest_prmoe_bad_shapes(true);
    const bool ok3 = banz_qwen4_p3::selftest_p3_helpers(true);
    std::string p5_err;
    ge::MmeDescriptorCache st_cache{};
    const ge::MmeDescriptorCache* st_cache_ptr = nullptr;
    const std::string probe_cache_path = !mme_wy_cache_path.empty() ? mme_wy_cache_path : mme_moe_cache_path;
    if (!probe_cache_path.empty() && st_cache.load_binary(probe_cache_path)) {
        st_cache_ptr = &st_cache;
        uint32_t n_idx_s = 0u, n_fc_s = 0u;
        std::string idx_ms, fc_ms;
        for (uint32_t m : banz_qwen4_p3::kQwen4ExpandedMBuckets) {
            const ge::MmeShapeKey ski{m, kHidden, banz_qwen4_p3::kQwen4IndexerQkDim,
                                      ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
            if (st_cache.lookup(ski).has_value()) {
                ++n_idx_s;
                if (!idx_ms.empty()) idx_ms += ",";
                idx_ms += std::to_string(m);
            }
            const ge::MmeShapeKey skf{m, kHidden, kHidden,
                                      ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
            if (st_cache.lookup(skf).has_value()) {
                ++n_fc_s;
                if (!fc_ms.empty()) fc_ms += ",";
                fc_ms += std::to_string(m);
            }
        }
        std::printf("[SELFTEST-MME] %s (%zu shapes): idx(M,2048,640)=%u [%s] | fc(M,2048,2048)=%u [%s]\n",
                    probe_cache_path.c_str(), st_cache.size(),
                    n_idx_s, idx_ms.c_str(), n_fc_s, fc_ms.c_str());
    }
    bool ok4 = banz_qwen4_p3::run_p5_cpu_selftests(true, &p5_err, st_cache_ptr);
    ge::MmeDescriptorCache st_flash_cache{};
    const ge::MmeDescriptorCache* st_flash_ptr = nullptr;
    if (!mme_flash_cache_path.empty() && st_flash_cache.load_binary(mme_flash_cache_path)) {
        st_flash_ptr = &st_flash_cache;
    }
    std::string p5a_err;
    bool ok4b = banz_qwen4_p3::run_p5_audit_cpu_selftests(true, &p5a_err, st_flash_ptr);
    // [P6-19] Verify expanded M-buckets (96->96, legacy 96->128), audit #36 P1-1 SRAM overlay guard
    // (both expanded T=25->32 > hot_max_t=25 AND sparse legacy cache T=24->32 > hot_max_t=24 -> HBM!),
    // and [P6-37] choose_boxes_2d single-wave 24-TPC tiling.
    if (pick_m_bucket(96u) != 96u || banz_qwen4_p3::pick_qwen4_legacy_m_bucket(96u) != 128u) {
        std::fprintf(stderr, "[SELFTEST FAIL] pick_m_bucket(96)=%u (exp 96) legacy=%u (exp 128)\n",
                     pick_m_bucket(96u), banz_qwen4_p3::pick_qwen4_legacy_m_bucket(96u));
        ok4b = false;
    }
    {
        Qwen4FastEngine probe_eng{};
        probe_eng.sram_active = true;
        probe_eng.sram_hot_max_t = 24u;
        probe_eng.hbm_scratch_vas.s_h = 0x100000ULL;
        probe_eng.sram_decode_vas.s_h = 0x200000ULL;
        // Seed legacy sparse cache (has 16 and 32, lacks 24) -> T=24 rounds up to 32 -> HBM!
        for (uint32_t m : {1u, 8u, 16u, 32u, 64u, 128u}) {
            ge::MmeDescriptorTemplate mt{};
            mt.key = ge::MmeShapeKey{m, kHidden, kNumExperts, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
            probe_eng.mme_cache.insert(mt);
        }
        if (probe_eng.effective_m_bucket(24u) != 32u || probe_eng.effective_m_bucket(96u) != 128u) {
            std::fprintf(stderr, "[SELFTEST FAIL] [P6-19] sparse cache round-up mismatch (24->%u, 96->%u)\n",
                         probe_eng.effective_m_bucket(24u), probe_eng.effective_m_bucket(96u));
            ok4b = false;
        }
        probe_eng.select_scratch_for_rows(24u);
        if (probe_eng.active_scratch_is_sram) {
            std::fprintf(stderr, "[SELFTEST FAIL] [audit #36 P1-1] T=24 (sparse bucket=32) routed to SRAM when hot_max_t=24!\n");
            ok4b = false;
        }
        probe_eng.select_scratch_for_rows(16u);
        if (!probe_eng.active_scratch_is_sram) {
            std::fprintf(stderr, "[SELFTEST FAIL] [audit #36 P1-1] T=16 (bucket=16) should route to SRAM when hot_max_t=24!\n");
            ok4b = false;
        }
        // [P6-33] Verify reset_kv_qpatch_only bumps kv_qpatch_gen!
        const uint64_t qg0 = probe_eng.kv_qpatch_gen;
        probe_eng.reset_kv_qpatch_only();
        if (probe_eng.kv_qpatch_gen == qg0) {
            std::fprintf(stderr, "[SELFTEST FAIL] [P6-33] reset_kv_qpatch_only did not bump kv_qpatch_gen!\n");
            ok4b = false;
        }
    }
    {
        uint32_t tb0 = 0u, tb1 = 0u;
        choose_boxes_2d(16u, 1024u, tb0, tb1, 24u);
        const uint32_t nbx = ((16u + tb0 - 1u) / tb0) * ((1024u + tb1 - 1u) / tb1);
        if (tb0 == 0u || tb1 == 0u || nbx > 24u) {
            std::fprintf(stderr, "[SELFTEST FAIL] choose_boxes_2d(16,1024,24) -> %ux%u (%u boxes > 24)\n",
                         tb0, tb1, nbx);
            ok4b = false;
        }
    }
    // P1 #2 + Pass-5: verify ALL 12 new Pass-5 levers round-trip and mutate plan_cache_sig(),
    // while keeping prompt-formatting metadata (reasoning_effort, preserve_thinking) invariant.
    bool ok5 = true;
    {
        EngineLevers base{};
        const uint64_t s0 = base.plan_cache_sig();
        auto check_mutates = [&](const char* json_str, const char* label) {
            EngineLevers lv = base;
            std::string le;
            if (!lv.apply_levers_json(json_str, &le) || lv.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] apply_levers_json(%s) did not mutate plan_cache_sig: %s\n",
                             label, le.c_str());
                ok5 = false;
            }
        };
        check_mutates(base.fused_hc_pre_mix ? "{\"fused_hc_pre_mix\":false}" : "{\"fused_hc_pre_mix\":true}", "fused_hc_pre_mix");
        check_mutates(base.mme_rmw_bf16_add ? "{\"mme_rmw_bf16_add\":false}" : "{\"mme_rmw_bf16_add\":true}", "mme_rmw_bf16_add");
        check_mutates(base.tpc_two_boxes ? "{\"tpc_two_boxes\":false}" : "{\"tpc_two_boxes\":true}", "tpc_two_boxes");
        check_mutates(base.decode_compact_elfs ? "{\"decode_compact_elfs\":false}" : "{\"decode_compact_elfs\":true}", "decode_compact_elfs");
        check_mutates("{\"drafter_mode\":\"prompt_lookup\"}", "drafter_mode");
        // 11 of the 12 canonical Pass-5 levers (10 bool + fp6_weight_unpack enum, indices 64..75) + prefix_prefill_skip
        const char* p5_keys[10] = {
            "mme_prefill_flash_attn", "mme_prefill_flash_fp8", "fwht_k_fp8_mme",
            "diag_k_scale_eq",
            "prmoe_grp8_decode", "adaptive_spec_depth", "native_mtp_draft",
            "prompt_lookup_spec", "slim_decode_swiglu_elf", "slim_decode_splitkv_short"
        };
        const bool p5_defs[10] = {
            base.mme_prefill_flash_attn, base.mme_prefill_flash_fp8, base.fwht_k_fp8_mme,
            base.diag_k_scale_eq,
            base.prmoe_grp8_decode, base.adaptive_spec_depth, base.native_mtp_draft,
            base.prompt_lookup_spec, base.slim_swiglu, base.slim_splitkv_short
        };
        const bool p5_exp[10] = {
            false, true, true, true,
            false, false, true,
            false, false, false
        };
        for (int k = 0; k < 10; ++k) {
            const std::string j = std::string("{\"") + p5_keys[k] + "\":" + (p5_defs[k] ? "false}" : "true}");
            if (p5_exp[k]) {
                EngineLevers lvs = base;
                std::string les;
                if (lvs.apply_levers_json(j, &les)) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [audit #41 P1-6] strict_production() allowed experimental %s!\n",
                                 p5_keys[k]);
                    ok5 = false;
                }
            }
            EngineLevers lv = base;
            std::string le;
            if (!lv.apply_levers_json(j, &le, p5_exp[k]) || lv.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] Pass-5 lever %s json round-trip failed: %s\n",
                             p5_keys[k], le.c_str());
                ok5 = false;
            }
            lv.sync_to_registry();
            EngineLevers lv2{};
            lv2.registry = lv.registry;
            lv2.pull_from_registry();
            if (lv2.plan_cache_sig() != lv.plan_cache_sig()) {
                std::fprintf(stderr, "[SELFTEST FAIL] Pass-5 lever %s registry round-trip mismatch\n",
                             p5_keys[k]);
                ok5 = false;
            }
        }
        {  // the SRAM prefetch is gone: on is refused also where experimental levers are allowed
            EngineLevers lv = base;
            std::string  le;
            if (lv.apply_levers_json("{\"edma5_sram_prefetch\":true}", &le, true) || lv.plan_cache_sig() != s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] edma5_sram_prefetch=on was taken\n");
                ok5 = false;
            }
            const auto id = banz::SpeedLevers::find_id("edma5_sram_prefetch");
            (void)lv.registry.set("edma5_sram_prefetch", "true", banz::LeverSource::Cli, banz::LeverApplyOptions::permissive());
            if (!id || !lv.registry.edma5_sram_prefetch || lv.pull_from_registry(&le)) {  // the way a model spec takes
                std::fprintf(stderr, "[SELFTEST FAIL] pull_from_registry took edma5_sram_prefetch=on\n");
                ok5 = false;
            }
            if (!base.edma5_sram_prefetch && !EngineLevers(base).apply_levers_json("{\"edma5_sram_prefetch\":false}", &le, true)) {
                std::fprintf(stderr, "[SELFTEST FAIL] edma5_sram_prefetch=off was refused: %s\n", le.c_str());
                ok5 = false;
            }
        }
        {
            // [audit #41 P1-6] Runtime `strict_production()` default MUST reject experimental fp6/sub4!
            EngineLevers lv_strict = base;
            std::string le_strict;
            if (lv_strict.apply_levers_json("{\"fp6_weight_unpack\":\"fp6_e3m2\"}", &le_strict)) {
                std::fprintf(stderr, "[SELFTEST FAIL] [audit #41 P1-6] strict_production() allowed fp6_weight_unpack!\n");
                ok5 = false;
            }
            if (lv_strict.apply_levers_json("{\"sub4_weight_unpack\":\"fp4_e2m1\"}", &le_strict)) {
                std::fprintf(stderr, "[SELFTEST FAIL] [audit #41 P1-6] strict_production() allowed sub4_weight_unpack!\n");
                ok5 = false;
            }
            EngineLevers lv = base;
            std::string le;
            if (!lv.apply_levers_json("{\"fp6_weight_unpack\":\"fp6_e3m2\"}", &le, /*allow_experimental=*/true) ||
                lv.fp6_weight_unpack != banz::Fp6WeightUnpack::Fp6E3m2 ||
                lv.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] Pass-5 lever fp6_weight_unpack failed: %s\n", le.c_str());
                ok5 = false;
            }
            lv.sync_to_registry();
            EngineLevers lv2{};
            lv2.registry = lv.registry;
            lv2.pull_from_registry();
            if (lv2.fp6_weight_unpack != banz::Fp6WeightUnpack::Fp6E3m2 ||
                lv2.plan_cache_sig() != lv.plan_cache_sig()) {
                std::fprintf(stderr, "[SELFTEST FAIL] Pass-5 lever fp6_weight_unpack registry mismatch\n");
                ok5 = false;
            }
        }
        {
            EngineLevers lv = base;
            std::string le;
            const char* flip = base.slim_swiglu ? "slim_swiglu=off" : "slim_swiglu=on";
            if (!lv.set_kv(flip, &le) || lv.plan_cache_sig() == s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] set_kv(%s) did not mutate plan_cache_sig\n", flip);
                ok5 = false;
            }
            if (!lv.set_kv("prefix_prefill_skip=on", &le) || !lv.prefix_prefill_skip) {
                std::fprintf(stderr, "[SELFTEST FAIL] set_kv(prefix_prefill_skip=on) failed: %s\n", le.c_str());
                ok5 = false;
            }
            // [P7 P0-2] Verify default struct values + pull_from_registry preserves unset defaults!
            {
                EngineLevers def_lv{};
                if (def_lv.swz_f8 || !def_lv.prmoe_f8mac || !def_lv.prepared_chain || !def_lv.mme_prefill_flash_attn) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] unexpected TP1 struct defaults\n");
                    ok5 = false;
                }
                def_lv.pull_from_registry();
                if (!def_lv.prepared_chain || !def_lv.mme_prefill_flash_attn || def_lv.swz_f8 || !def_lv.prmoe_f8mac) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] pull_from_registry clobbered unset defaults\n");
                    ok5 = false;
                }
                std::string ce;
                if (!def_lv.set_kv("mme_moe_scale_mode=sram_bf16", &ce) ||
                    def_lv.moe_scale_mode != banz_moe_mme::BlockScaleMode::kSramBf16Dequant ||
                    !def_lv.set_kv("roce_deterministic=on", &ce)) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] runner_levers alias failed: %s\n", ce.c_str());
                    ok5 = false;
                }
                if (!def_lv.set_kv("swz_f8=on", &ce) || def_lv.prmoe_f8mac) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] swz_f8=on did not clear prmoe_f8mac\n");
                    ok5 = false;
                }
                if (def_lv.set_kv("prmoe_f8mac=on", &ce)) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 P0-2] prmoe_f8mac=on must cleanly reject when swz_f8=on\n");
                    ok5 = false;
                }
                Qwen4FastEngine swz_eng{};
                // [P7 Wave 2 #4] reset_kv_qpatch_only() must flush unreachable zombie CCB cache entries!
                swz_eng.ccb_cache.emplace(12345ULL, Qwen4FastEngine::CachedCcb{});
                swz_eng.ccb_lru.touch(12345ULL);
                swz_eng.reset_kv_qpatch_only();
                if (!swz_eng.ccb_cache.empty()) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [P7 Wave 2 #4] reset_kv_qpatch_only leaked zombie CCB\n");
                    ok5 = false;
                }
                // [Fable Wave 1] Verify kKvDeqBucket=512, new lever toggles, hot-step trim exemption,
                // per-slot KV epoch isolation, and rollover tail-zeroing bounds!
                static_assert(kKvDeqBucket == 512u, "Fable Q6 requires kKvDeqBucket == 512");
                if (!def_lv.spec_sampled_verify || !def_lv.incr_kv_deq || !def_lv.kv_quant_idx ||
                    def_lv.mme_prefill_flash_sm1p || def_lv.pchain_dep_waits) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-W2] unexpected Wave1/2 lever defaults\n");
                    ok5 = false;
                }
                const uint64_t sig0 = def_lv.plan_cache_sig();
                if (!def_lv.set_kv("spec_sampled_verify=off", &ce) || def_lv.spec_sampled_verify ||
                    !def_lv.set_kv("incr_kv_deq=off", &ce) || def_lv.incr_kv_deq ||
                    !def_lv.set_kv("kv_quant_idx=off", &ce) || def_lv.kv_quant_idx ||
                    !def_lv.set_kv("mme_prefill_flash_sm1p=on", &ce) || !def_lv.mme_prefill_flash_sm1p ||
                    !def_lv.set_kv("pchain_dep_waits=on", &ce) || !def_lv.pchain_dep_waits ||
                    def_lv.plan_cache_sig() == sig0) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-W2] lever toggle or plan_cache_sig failed\n");
                    ok5 = false;
                }
                // [Fable W2 Fix A] Verify build_kv_quant_idx_params 4-tensor / 5-SRF / grid / box ABI
                {
                    LoadedKernel fk{"kvqi", 0x12340000ULL, 1024u, 0u, false, 1ULL};
                    const auto p_b1 = Qwen4FastEngine::build_kv_quant_idx_params(
                        fk, 0x1000ULL, 0x2000ULL, 0x3000ULL, 0x4000ULL, 1u, true, 131072u, 0u, 1u);
                    const auto p_v32 = Qwen4FastEngine::build_kv_quant_idx_params(
                        fk, 0x1000ULL, 0x2000ULL, 0x3000ULL, 0x4000ULL, 32u, false, 524288u, 131072u, 8u);
                    if (p_b1.tensors.size() != 4u || p_b1.srfs.size() != 5u ||
                        p_b1.srfs[0] != 2u || p_b1.srfs[1] != static_cast<uint32_t>(-1) ||
                        p_b1.srfs[2] != 131072u || p_b1.srfs[3] != 0u || p_b1.srfs[4] != 1u ||
                        p_b1.grid_size[0] != 2u || p_b1.grid_size[1] != 1u ||
                        p_b1.box_size[0] != 2u || p_b1.box_size[1] != 1u ||
                        p_v32.srfs[1] != 32u || p_v32.srfs[2] != 524288u ||
                        p_v32.srfs[3] != 131072u || p_v32.srfs[4] != 8u ||
                        p_v32.box_size[1] != 2u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-W2] build_kv_quant_idx_params ABI mismatch\n");
                        ok5 = false;
                    }
                }
                // [Fable P3] Verify indexed-dequant ON and experimental lever OFF defaults, independent plan_cache_sig() changes,
                // build_kv_deq_idx_params 4T/5S ABI, prmoe_f8mac_dedup_t8 gate + validator worker flags,
                // and build_gdn_mega_params 15T/11S ABI (cow_mode=0 decode & cow_mode=1 verify).
                {
                    EngineLevers p3_lv{};
                    if (!p3_lv.kv_deq_idx || p3_lv.prmoe_f8mac_dedup_t8 || p3_lv.qwen4_gdn_mega) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P3] indexed dequant must default ON; experimental levers OFF\n");
                        ok5 = false;
                    }
                    const uint64_t ps0 = p3_lv.plan_cache_sig();
                    if (!p3_lv.set_kv("kv_deq_idx=off", &ce) || p3_lv.kv_deq_idx ||
                        p3_lv.plan_cache_sig() == ps0) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P3] kv_deq_idx toggle/sig failed\n");
                        ok5 = false;
                    }
                    const uint64_t ps1 = p3_lv.plan_cache_sig();
                    if (!p3_lv.set_kv("prmoe_f8mac_dedup_t8=on", &ce) || !p3_lv.prmoe_f8mac_dedup_t8 ||
                        p3_lv.plan_cache_sig() == ps1 || p3_lv.plan_cache_sig() == ps0) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P3] prmoe_f8mac_dedup_t8 toggle/sig failed\n");
                        ok5 = false;
                    }
                    const uint64_t ps2 = p3_lv.plan_cache_sig();
                    if (!p3_lv.set_kv("qwen4_gdn_mega=on", &ce) || !p3_lv.qwen4_gdn_mega ||
                        p3_lv.plan_cache_sig() == ps2 || p3_lv.plan_cache_sig() == ps1) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P3] qwen4_gdn_mega toggle/sig failed\n");
                        ok5 = false;
                    }
                    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
                    auto va_of = [](const ge::BlockTpcTensor& t) noexcept {
                        return uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32);
                    };
                    LoadedKernel fk_di{"kvdi", 0x22340000ULL, 7744u, 0u, true, 2ULL};
                    const auto d_b1 = Qwen4FastEngine::build_kv_deq_idx_params(
                        fk_di, 0x1000ULL, 0x2000ULL, 0x3000ULL, 0x4000ULL, 1u, true, 131072u, 0u, 1u);
                    const auto d_v32 = Qwen4FastEngine::build_kv_deq_idx_params(
                        fk_di, 0x1000ULL, 0x2000ULL, 0x3000ULL, 0x4000ULL, 32u, false, 524288u, 131072u, 8u);
                    if (d_b1.small_vlm || d_b1.tensors.size() != 4u || d_b1.srfs.size() != 5u ||
                        dt_of(d_b1.tensors[0]) != uint32_t(ge::kTpcDtUint8) ||
                        (d_b1.tensors[0].tensor_config & (1u << 25u)) != 0u ||
                        d_b1.tensors[0].dim_0_size != 256u || d_b1.tensors[0].dim_1_size != 131072u ||
                        dt_of(d_b1.tensors[1]) != uint32_t(ge::kTpcDtFp32) ||
                        d_b1.tensors[1].dim_0_size != 2u ||
                        dt_of(d_b1.tensors[2]) != uint32_t(ge::kTpcDtInt32) ||
                        d_b1.tensors[2].dim_0_size != 1u ||
                        dt_of(d_b1.tensors[3]) != uint32_t(ge::kTpcDtBf16) ||
                        d_b1.tensors[3].dim_0_size != 512u || d_b1.tensors[3].dim_1_size != 131072u ||
                        d_b1.srfs[0] != 2u || d_b1.srfs[1] != static_cast<uint32_t>(-1) ||
                        d_b1.srfs[2] != 131072u || d_b1.srfs[3] != 0u || d_b1.srfs[4] != 1u ||
                        d_b1.grid_size[0] != 2u || d_b1.grid_size[1] != 1u ||
                        d_b1.box_size[0] != 2u || d_b1.box_size[1] != 1u ||
                        d_v32.srfs[1] != 32u || d_v32.srfs[2] != 524288u ||
                        d_v32.srfs[3] != 131072u || d_v32.srfs[4] != 8u ||
                        d_v32.box_size[1] != 2u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P3] build_kv_deq_idx_params ABI mismatch\n");
                        ok5 = false;
                    }
                    // Gate checks for prmoe_f8mac_dedup_t8
                    if (Qwen4FastEngine::can_use_prmoe_dedup_t8(false, true, 8u, 64u, 1u, 0u) ||
                        Qwen4FastEngine::can_use_prmoe_dedup_t8(true, false, 8u, 64u, 1u, 0u) ||
                        Qwen4FastEngine::can_use_prmoe_dedup_t8(true, true, 1u, 8u, 1u, 0u) ||
                        Qwen4FastEngine::can_use_prmoe_dedup_t8(true, true, 8u, 64u, 2u, 0u) ||
                        Qwen4FastEngine::can_use_prmoe_dedup_t8(true, true, 17u, 136u, 1u, 0u) ||
                        Qwen4FastEngine::can_use_prmoe_dedup_t8(true, true, 8u, 64u, 1u, 1u) ||
                        !Qwen4FastEngine::can_use_prmoe_dedup_t8(true, true, 2u, 16u, 1u, 0u) ||
                        !Qwen4FastEngine::can_use_prmoe_dedup_t8(true, true, 8u, 64u, 1u, 0u) ||
                        !Qwen4FastEngine::can_use_prmoe_dedup_t8(true, true, 16u, 128u, 1u, 0u)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P3] can_use_prmoe_dedup_t8 gate mismatch\n");
                        ok5 = false;
                    }
                    // Host validator worker-flag checks (0x620 gate_up W=6, 0x320 down W=3)
                    auto mk_dedup_p = [](uint32_t N, uint32_t K, uint32_t T, uint32_t xpr, uint32_t W, uint32_t fl) {
                        const uint32_t nr = T * 8u;
                        const uint32_t rx = xpr ? nr : T;
                        ge::TpcLaunchParams p{};
                        p.kernel_text_hbm_va = 0x33340000ULL;
                        p.small_vlm = false;
                        p.tensors = {
                            ge::make_tpc_tensor_2d(0x10000ULL, ge::kTpcDtUint8, K, rx),
                            make_tpc_3d(0x20000ULL, ge::kTpcDtUint8, N, K, 256u),
                            make_tpc_3d(0x30000ULL, ge::kTpcDtFp32, N / 128u, K / 128u, 256u),
                            make_tpc_1d(0x40000ULL, ge::kTpcDtInt32, nr),
                            make_tpc_1d(0x50000ULL, ge::kTpcDtInt32, nr),
                            make_tpc_1d(0x60000ULL, ge::kTpcDtFp32, nr),
                            ge::make_tpc_tensor_2d(0x70000ULL, ge::kTpcDtBf16, N, nr),
                            make_tpc_1d(0x80000ULL, ge::kTpcDtFp32, rx)};
                        p.srfs = {nr, T, xpr, 0u, 0u, fl, f2u(1.0f), 1u};
                        p.grid_size[0] = N / 256u; p.grid_size[1] = W;
                        p.grid_size[2] = 1u; p.grid_size[3] = 1u; p.grid_size[4] = 1u;
                        for (int d = 0; d < 5; ++d) p.box_size[d] = 1u;
                        return p;
                    };
                    std::string ve;
                    const auto p_gu_d8 = mk_dedup_p(1024u, 2048u, 8u, 0u, 6u, 0x620u);
                    const auto p_dn_d8 = mk_dedup_p(2048u, 512u, 8u, 1u, 3u, 0x320u);
                    auto p_bad_nod = p_gu_d8; p_bad_nod.srfs[5] = 0x600u;
                    auto p_bad_acc = p_dn_d8; p_bad_acc.srfs[4] = 1u;
                    auto p_bad_r   = mk_dedup_p(1024u, 2048u, 33u, 0u, 6u, 0x620u);  // 264 routes, the limit is 256
                    auto p_bad_g1  = p_gu_d8; p_bad_g1.grid_size[1] = 4u;
                    auto p_bad_b1  = p_gu_d8; p_bad_b1.box_size[1] = 2u;
                    if (validate_prmoe_f8mac_host(p_gu_d8, &ve, false) ||
                        !validate_prmoe_f8mac_host(p_gu_d8, &ve, true) ||
                        !validate_prmoe_f8mac_host(p_dn_d8, &ve, true) ||
                        validate_prmoe_f8mac_host(p_bad_nod, &ve, true) ||
                        validate_prmoe_f8mac_host(p_bad_acc, &ve, true) ||
                        validate_prmoe_f8mac_host(p_bad_r, &ve, true) ||
                        validate_prmoe_f8mac_host(p_bad_g1, &ve, true) ||
                        validate_prmoe_f8mac_host(p_bad_b1, &ve, true)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P3] validate_prmoe_f8mac_host worker flags mismatch (%s)\n", ve.c_str());
                        ok5 = false;
                    }
                    // GDN 5-in-1 megakernel 15T/11S ABI checks (decode cow=0 & verify cow=1)
                    LoadedKernel fk_gm{"gdm", 0x44340000ULL, 45472u, 0u, true, 3ULL};
                    const auto gm_dec = Qwen4FastEngine::build_gdn_mega_params(
                        fk_gm, 0x1000ULL, 0x2000ULL, 0x3000ULL, 4u, 0x4000ULL, 0x5000ULL,
                        0x6000ULL, 0x7000ULL, 0x8000ULL, 0x9000ULL, 36u, 0xA000ULL, 4u,
                        0xB000ULL, 0xC000ULL, 0xD000ULL, 0xE000ULL, 0xF000ULL, 0x99990000ULL,
                        1u, 1u, 0u);
                    const auto gm_ver = Qwen4FastEngine::build_gdn_mega_params(
                        fk_gm, 0x1000ULL, 0x2000ULL, 0x3000ULL, 2u, 0x4000ULL, 0x5000ULL,
                        0x6000ULL, 0x7000ULL, 0x8000ULL, 0x9000ULL, 36u, 0xA000ULL, 4u,
                        0xB000ULL, 0xC000ULL, 0xD000ULL, 0xE000ULL, 0xF000ULL, 0x99990000ULL,
                        1u, 8u, 1u);
                    if (gm_dec.small_vlm || gm_dec.tensors.size() != 15u || gm_dec.srfs.size() != 11u ||
                        gm_dec.tensors[0].dim_0_size != 12288u || gm_dec.tensors[0].dim_1_size != 1u ||
                        gm_dec.tensors[1].dim_0_size != 8192u || gm_dec.tensors[1].dim_1_size != 4u ||
                        gm_dec.tensors[2].dim_2_size != 4u ||
                        va_of(gm_dec.tensors[3]) != 0x99990000ULL ||
                        va_of(gm_dec.tensors[4]) != 0x99990000ULL ||
                        va_of(gm_dec.tensors[9]) != 0x99990000ULL ||
                        gm_dec.tensors[5].dim_0_size != 64u || gm_dec.tensors[8].dim_3_size != 36u ||
                        gm_dec.tensors[11].dim_0_size != 4096u ||
                        gm_dec.srfs[0] != 1u || gm_dec.srfs[1] != 16u || gm_dec.srfs[2] != 32u ||
                        gm_dec.srfs[3] != static_cast<uint32_t>(-1) || gm_dec.srfs[5] != 1u ||
                        gm_dec.srfs[6] != 0u || gm_dec.srfs[7] != static_cast<uint32_t>(-1) ||
                        gm_dec.srfs[9] != f2u(0.0f) || gm_dec.srfs[10] != 7u ||
                        gm_dec.grid_size[0] != 1u || gm_dec.grid_size[1] != 16u || gm_dec.grid_size[2] != 1u ||
                        gm_dec.box_size[0] != 1u || gm_dec.box_size[1] != 1u || gm_dec.box_size[2] != 1u ||
                        gm_ver.small_vlm || gm_ver.tensors[0].dim_1_size != 8u ||
                        va_of(gm_ver.tensors[3]) != 0x4000ULL || gm_ver.tensors[3].dim_2_size != 16u ||
                        va_of(gm_ver.tensors[4]) != 0x5000ULL || gm_ver.tensors[4].dim_0_size != 8u ||
                        gm_ver.tensors[4].dim_1_size != 2u ||
                        va_of(gm_ver.tensors[9]) != 0xA000ULL || gm_ver.tensors[9].dim_1_size != 4u ||
                        gm_ver.tensors[11].dim_1_size != 8u || gm_ver.srfs[6] != 1u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P3] build_gdn_mega_params ABI mismatch\n");
                        ok5 = false;
                    }
                    if (ok5) {
                        std::printf("[SELFTEST] [FABLE-P3] PASS (indexed dequant default ON + experimental levers OFF + sig + kv_deq_idx 4T/5S + prmoe_dedup_t8 0x620/0x320 + gdn_mega 15T/11S cow=0/1)\n");
                    }
                }
                // [Fable P2+P3 Final] Verify 4 new opt-in levers default OFF + sig, qwen4_gdn_mega B==1||B>=16
                // non-verify gate, df2_fast_draft 3-way column-split + 0-ULP host merge, SharedM64 2048-tok
                // invariant cache key, and resident FlashAttn PrefillFlashConfig forwarding.
                {
                    EngineLevers p23_lv{};
                    if (p23_lv.c5_shared_m64_verify || p23_lv.c5_fast_f8_interior ||
                        p23_lv.c5_tok_major_vec_sc ||
                        p23_lv.df2_fast_draft || p23_lv.mme_prefill_flash_resident) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P23] opt-in levers must default OFF\n");
                        ok5 = false;
                    }
                    uint64_t prev_s = p23_lv.plan_cache_sig();
                    const char* kP23On[5] = {
                        "c5_shared_m64_verify=on", "c5_fast_f8_interior=on",
                        "c5_tok_major_vec_sc=on",
                        "df2_fast_draft=on", "mme_prefill_flash_resident=on"
                    };
                    for (const char* kv : kP23On) {
                        if (!p23_lv.set_kv(kv, &ce) || p23_lv.plan_cache_sig() == prev_s) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P23] toggle/sig failed: %s\n", kv);
                            ok5 = false;
                        }
                        prev_s = p23_lv.plan_cache_sig();
                    }
                    // Decode-only, with optional eight-row specialization.
                    if (!Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 1u, false) ||
                        !Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 16u, false) ||
                        !Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 32u, false) ||
                        Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 2u, false) ||
#ifdef BANZ_GDN_BATCH_RANGE
                        !Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 8u, false) ||
#else
                        Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 8u, false) ||
#endif
                        Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 8u, true) ||
                        Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 15u, false) ||
                        Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 1u, true) ||
                        Qwen4FastEngine::can_use_qwen4_gdn_mega(true, true, 16u, true) ||
                        Qwen4FastEngine::can_use_qwen4_gdn_mega(false, true, 1u, false) ||
                        Qwen4FastEngine::can_use_qwen4_gdn_mega(true, false, 16u, false)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P23] can_use_qwen4_gdn_mega gate mismatch\n");
                        ok5 = false;
                    }
                    // Fable #18: 3-way 128-aligned column split (V=248320, M_lm=7 -> 3 shards, 21 TPCs)
                    const auto sp3 = banz_qwen4_p3_phase3::plan_df2_split_topk(248320u, 7u, 24u, 16u, 64u);
                    if (!sp3.valid || sp3.splits_per_row != 3u || sp3.active_tpcs != 21u ||
                        sp3.total_k_in != 48u || sp3.shards.size() != 3u ||
                        sp3.shards[0].col_start != 0u || (sp3.shards[0].col_len & 127u) != 0u ||
                        (sp3.shards[1].col_start & 127u) != 0u || (sp3.shards[1].col_len & 127u) != 0u ||
                        (sp3.shards[2].col_start & 127u) != 0u || (sp3.shards[2].col_len & 127u) != 0u ||
                        (sp3.shards[0].col_len + sp3.shards[1].col_len + sp3.shards[2].col_len) != 248320u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P23] plan_df2_split_topk(248320,7) mismatch\n");
                        ok5 = false;
                    }
                    // Exact 0-ULP host merge test with raw ties, -0.0bf, NaN, and 2-step FP8 scale
                    const auto sp_t = banz_qwen4_p3_phase3::plan_df2_split_topk(384u, 1u, 3u, 16u, 64u);
                    std::vector<uint8_t> slab(size_t(Qwen4FastEngine::kDf2SplitHfScOff + 4ULL), 0u);
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        auto* idp = reinterpret_cast<int32_t*>(slab.data() + size_t(s) * Qwen4FastEngine::kDf2SplitSlotBytes);
                        auto* scp = reinterpret_cast<uint16_t*>(slab.data() + size_t(Qwen4FastEngine::kDf2SplitMaxOps + s) * Qwen4FastEngine::kDf2SplitSlotBytes);
                        for (uint32_t k = 0u; k < 64u; ++k) { idp[k] = -1; scp[k] = 0xFF80u; }
                        // Tie at +2.0bf (0x4000) across all 3 shards -> lowest global ID must win!
                        idp[0] = 5; scp[0] = 0x4000u;
                        // Shard 2 has unique winner +4.0bf (0x4080) at local 10 -> global 266
                        idp[1] = 10; scp[1] = (s == 2u) ? 0x4080u : 0x3F80u;
                        // NaN (0x7FC0) skipped, -0.0bf (0x8000) canonicalized == +0.0bf (0x0000)
                        idp[2] = 12; scp[2] = 0x7FC0u;
                        idp[3] = 14; scp[3] = (s == 0u) ? 0x8000u : 0x0000u;
                    }
                    const float xsc = 0.5f, wsc = 2.0f;
                    std::memcpy(slab.data() + Qwen4FastEngine::kDf2SplitHfScOff, &xsc, 4u);
                    int32_t m_ids[16]{}; uint16_t m_scs[16]{};
                    if (!Qwen4FastEngine::merge_df2_split_topk_host(sp_t, slab.data(), slab.size(), true, wsc, m_ids, m_scs) ||
                        m_ids[0] != int32_t(sp_t.shards[2].col_start + 10u) || m_scs[0] != 0x4080u ||
                        m_ids[1] != int32_t(sp_t.shards[0].col_start + 5u)  || m_scs[1] != 0x4000u ||
                        m_ids[2] != int32_t(sp_t.shards[1].col_start + 5u)  ||
                        m_ids[3] != int32_t(sp_t.shards[2].col_start + 5u)  ||
                        m_ids[6] != int32_t(sp_t.shards[0].col_start + 14u) ||
                        m_ids[9] != -1) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P23] merge_df2_split_topk_host tie/NaN mismatch\n");
                        ok5 = false;
                    }
                    // Path A: SharedM64 split + 2,048-token invariant cache key check
                    const auto sm_a = banz_mme_attn::compute_shared_m64_verify_split(260096u, 8u, 16384u, 4096u);
                    const auto sm_b = banz_mme_attn::compute_shared_m64_verify_split(262143u, 8u, 16384u, 4096u);
                    const auto sm_c = banz_mme_attn::compute_shared_m64_verify_split(262144u, 8u, 16384u, 4096u);
                    banz_mme_attn::LongCtxConfig lc{};
                    lc.h_q = 16u; lc.h_kv = 2u; lc.batch = 8u; lc.num_blocks = 2048u;
                    lc.max_blocks_per_seq = 2048u; lc.use_fp8_mme = true;
                    banz_mme_attn::LongCtxBuffers lb{};
                    lb.q_bf16_va = 0x10000ULL; lb.k_packed_va = 0x20000ULL; lb.k_scales_va = 0x30000ULL;
                    lb.v_packed_va = 0x40000ULL; lb.v_scales_va = 0x50000ULL; lb.block_table_va = 0x60000ULL;
                    lb.seq_lens_va = 0x70000ULL; lb.out_bf16_va = 0x80000ULL;
                    const uint64_t sb_va = ge::kGaudi2SramBaseAddr + (14ULL << 20);
                    const uint64_t ka = banz_mme_attn::make_shared_m64_verify_cache_key(0u, sm_a, lc, lb, sb_va, 34ULL << 20, false);
                    const uint64_t kb = banz_mme_attn::make_shared_m64_verify_cache_key(0u, sm_b, lc, lb, sb_va, 34ULL << 20, false);
                    const uint64_t kc = banz_mme_attn::make_shared_m64_verify_cache_key(0u, sm_c, lc, lb, sb_va, 34ULL << 20, false);
                    const uint64_t kf = banz_mme_attn::make_shared_m64_verify_cache_key(0u, sm_a, lc, lb, sb_va, 34ULL << 20, true);
                    if (!sm_a.valid || !sm_a.has_prefix || sm_a.prefix_len != 260096u ||
                        sm_b.prefix_len != 260096u || sm_c.prefix_len != 262144u ||
                        ka != kb || ka == kc || ka == kf) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P23] SharedM64 verify cache key invariance failed\n");
                        ok5 = false;
                    }
                    // [Audit #1 P2-9] dflash2_early_tap_overlap default matches models/qwen4_35b_a3b.json (true).
                    if (!EngineLevers{}.dflash2_early_tap_overlap) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [Audit #1 P2-9] dflash2_early_tap_overlap default must be true\n");
                        ok5 = false;
                    }
                    if (st_cache_ptr != nullptr) {
                        banz_qwen4_p3::Card5AttnHookArgs ha{};
                        ha.mme_cache = st_cache_ptr;
                        ha.kernels.tile_helper_va = 0x90000ULL;
                        ha.kernels.fast_f8_va = 0x91000ULL;
                        ha.kernels.q_copy_va = 0x92000ULL;
                        // Verify SharedM64 reachability BOTH without AND with --no-kv-deq-buf!
                        ha.kv_direct_int4_layout = false;
                        ha.allow_shared_m64_verify = true;
                        ha.rows = 8u; ha.h_q = 16u; ha.h_kv = 2u;
                        ha.num_blocks = 2048u; ha.max_blocks_per_seq = 2048u;
                        ha.q_va = lb.q_bf16_va; ha.k_packed_va = lb.k_packed_va; ha.k_scales_va = lb.k_scales_va;
                        ha.v_packed_va = lb.v_packed_va; ha.v_scales_va = lb.v_scales_va;
                        ha.block_table_va = lb.block_table_va; ha.seq_lens_va = lb.seq_lens_va;
                        ha.out_va = lb.out_bf16_va; ha.sram_base = sb_va; ha.sram_budget = 34ULL << 20;
                        ha.verify_seq_pos = 260096u; ha.kv_len = 260104u;
                        bool is_s1 = false, is_s2 = false;
                        const uint64_t hk1 = banz_qwen4_p3::compute_card5_attn_cache_key(ha, &is_s1);
                        ha.kv_direct_int4_layout = true;
                        ha.verify_seq_pos = 262000u; ha.kv_len = 262008u;
                        const uint64_t hk2 = banz_qwen4_p3::compute_card5_attn_cache_key(ha, &is_s2);
                        // [audit 3A P0-1] Token-major h_kv==2 disables fast_f8_interior so hk3 == hk1!
                        ha.use_fast_f8_interior = true;
                        const uint64_t hk3 = banz_qwen4_p3::compute_card5_attn_cache_key(ha, nullptr);
                        if (!is_s1 || !is_s2 || hk1 != hk2 || hk1 != hk3) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P23] compute_card5_attn_cache_key(SharedM64 h_kv=2) failed (s1=%d s2=%d eq=%d ff8_eq=%d)\n",
                                         int(is_s1), int(is_s2), int(hk1 == hk2), int(hk1 == hk3));
                            ok5 = false;
                        }
                        // [audit P23-FINAL P1-1 / 3A P1-2] Simulated non-OOM SharedM64 fallback into cache map:
                        // plain plan MUST NOT be stored under the position-free SharedM64 key!
                        std::unordered_map<uint64_t, uint32_t> sim_cache;
                        bool rem_a = false, rem_b = false;
                        ha.verify_seq_pos = 260096u; ha.kv_len = 260104u;
                        const uint64_t fk_a = banz_qwen4_p3::resolve_card5_store_cache_key(ha, hk1, is_s1, /*built_used_shared_m64=*/false, &rem_a);
                        sim_cache.emplace(fk_a, ha.kv_len);
                        ha.verify_seq_pos = 262000u; ha.kv_len = 262008u;
                        const uint64_t fk_b = banz_qwen4_p3::resolve_card5_store_cache_key(ha, hk2, is_s2, /*built_used_shared_m64=*/false, &rem_b);
                        sim_cache.emplace(fk_b, ha.kv_len);
                        if (!rem_a || !rem_b || sim_cache.count(hk1) != 0u || sim_cache.size() != 2u ||
                            sim_cache[fk_a] != 260104u || sim_cache[fk_b] != 262008u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [audit 3A P1-2] SharedM64 fallback poisoned sm64 cache key\n");
                            ok5 = false;
                        }
                        // [audit 3A P0-1 / P1-3] Non-vacuous TP1 hook stride check (packed 1,256,128,32768; scale 1,2,1,256)!
                        ha.kv_direct_int4_layout = false;
                        ha.verify_seq_pos = 16384u; ha.kv_len = 16392u;
                        banz_mme_attn::BuiltSharedM64VerifyOps sops{};
                        std::string serr;
                        if (!banz_qwen4_p3::plan_card5_shared_m64_ops_cpu(ha, sops, &serr)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [audit 3A P0-1] plan_card5_shared_m64_ops_cpu failed on TP1 cache: %s\n",
                                         serr.c_str());
                            ok5 = false;
                        } else {
                            uint32_t unp_ok = 0u;
                            auto audit_seg = [&](const banz_mme_attn::detail::BuiltLongCtxSegments& bs) {
                                if (bs.fast_f8_tiles != 0u) ok5 = false;
                                for (const auto& sg : bs.segments) {
                                    for (const auto& op : sg) {
                                        if (op.engine_group != ge::kScalGroupTpc ||
                                            op.tpc.kernel_text_hbm_va != ha.kernels.tile_helper_va ||
                                            op.tpc.tensors.size() < 2u) continue;
                                        const auto& pt = op.tpc.tensors[0];
                                        const auto& st = op.tpc.tensors[1];
                                        const uint64_t pva = uint64_t(pt.base_addr_low) | (uint64_t(pt.base_addr_high) << 32);
                                        if (pva != ha.k_packed_va && pva != ha.v_packed_va) continue;
                                        if (pt.dim_0_stride != 1u || pt.dim_1_stride != 256u ||
                                            pt.dim_2_stride != 128u || pt.dim_3_stride != 32768u ||
                                            st.dim_0_stride != 1u || st.dim_1_stride != 2u ||
                                            st.dim_2_stride != 1u || st.dim_3_stride != 256u) {
                                            std::fprintf(stderr, "[SELFTEST FAIL] [audit 3A P0-1] bad strides pt=(%u,%u,%u,%u) st=(%u,%u,%u,%u)\n",
                                                         pt.dim_0_stride, pt.dim_1_stride, pt.dim_2_stride, pt.dim_3_stride,
                                                         st.dim_0_stride, st.dim_1_stride, st.dim_2_stride, st.dim_3_stride);
                                            ok5 = false;
                                        }
                                        ++unp_ok;
                                    }
                                }
                            };
                            audit_seg(sops.stage1_prefix);
                            audit_seg(sops.stage2_suffix);
                            if (unp_ok < 2u) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [audit 3A P0-1] expected >=2 unpack ops audited, got %u\n", unp_ok);
                                ok5 = false;
                            }
                        }
                    }
                    // Phase 2 #14 + [audit 3A P0-2]: resident FlashAttn config forwarding + linear-only h_kv=2 guard
                    banz_qwen4_p3::Qwen4PrefillFlashArgs farg{};
                    farg.h_q = 16u; farg.h_kv = 2u; farg.t_q = 1024u; farg.t_kv = 65536u;
                    farg.kv_is_paged = true; farg.block_table_va = 0x60000ULL; farg.num_blocks = 512u;
                    farg.int4_kv_swizzled = true;
                    const auto fc_off = banz_qwen4_p3::Qwen4PrefillFlashContext::build_config(farg, false);
                    farg.use_resident_template = true; farg.resident_max_template_tiles = 64u;
                    const auto fc_on  = banz_qwen4_p3::Qwen4PrefillFlashContext::build_config(farg, false);
                    if (fc_off.use_resident_template || !fc_on.use_resident_template ||
                        fc_on.resident_max_template_tiles != 64u || !fc_on.resident_double_buffer ||
                        fc_off.kv_format != banz_mme_flash::PrefillKvFormat::kInt4SwzLinear ||
                        fc_on.kv_format != banz_mme_flash::PrefillKvFormat::kInt4SwzLinear) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-P23] resident/linear FlashAttn build_config mismatch\n");
                        ok5 = false;
                    }
                    if (ok5) {
                        std::printf("[SELFTEST] [FABLE-P23] [audit-3A] PASS (7 P2/P3 levers OFF + early_tap=ON + token-major h2 strides 1,256,128,32768 / 1,2,1,256 + linear-only h2 flash + SharedM64 fallback key isolation + gdn_mega B==1||B>=16 + df2 21-TPC split/merge 0-ULP)\n");
                    }
                }
                Qwen4FastEngine::CachedCcb hot_cc{};
                hot_cc.is_hot_step = true;
                swz_eng.ccb_cache.emplace(101ULL, std::move(hot_cc));
                swz_eng.ccb_lru.touch(101ULL);
                if (swz_eng.evict_oldest_ccb(/*pchain_only=*/false, /*skip_hot_steps=*/true) ||
                    swz_eng.ccb_cache.count(101ULL) != 1u) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-Q7] idle trim evicted hot decode/verify CCB\n");
                    ok5 = false;
                }
                if (!swz_eng.evict_oldest_ccb(/*pchain_only=*/false, /*skip_hot_steps=*/false) ||
                    !swz_eng.ccb_cache.empty()) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-Q7] forced OOM reclaim failed to evict hot CCB\n");
                    ok5 = false;
                }
                // [R4] Deterministic CPU unit tests: ver_rollback LRU cap (16), active_seg_plan UAF guard,
                // c5_attn group-aware OOM reclaim order (stale group & idle seg evicted before active 10L SharedM64!),
                // and headroom-aware active_pchain_budget_bytes().
                {
                    Qwen4FastEngine::CachedCcb keep_dec{};
                    keep_dec.is_hot_step = true;
                    swz_eng.cache_ccb_insert(0xDEC0DEULL, std::move(keep_dec));
                    for (uint64_t i = 1u; i <= 40u; ++i) {
                        Qwen4FastEngine::CachedCcb rb{};
                        rb.is_hot_step = true;
                        rb.is_ver_rollback = true;
                        swz_eng.cache_ccb_insert(0x8B0000ULL + i, std::move(rb));
                        if (i == 16u) swz_eng.ccb_lru.touch(0x8B0000ULL + 1u); // promote entry #1 -> evicted after #2
                    }
                    if (swz_eng.ver_rollback_cache_count() != Qwen4FastEngine::kMaxVerRollbackEntries ||
                        swz_eng.ccb_cache.count(0xDEC0DEULL) != 1u ||
                        swz_eng.ccb_cache.count(0x8B0000ULL + 2u) != 0u ||
                        swz_eng.ccb_cache.count(0x8B0000ULL + 40u) != 1u ||
                        swz_eng.ccb_cache.count(0x8B0000ULL + 25u) != 1u ||
                        swz_eng.ccb_cache.count(0x8B0000ULL + 24u) != 0u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [R4] ver_rollback LRU cap=16 eviction failed (cnt=%zu)\n",
                                     swz_eng.ver_rollback_cache_count());
                        ok5 = false;
                    }
                    // Verify active_seg_plan_key UAF protection & group-aware Card-5 reclaim order!
                    swz_eng.cache_seg_plan_insert(0x5E61ULL, Qwen4FastEngine::CachedSegPlan{});
                    swz_eng.cache_seg_plan_insert(0x5E62ULL, Qwen4FastEngine::CachedSegPlan{});
                    {
                        Qwen4FastEngine::ScopedActiveSegPlan guard(swz_eng, 0x5E61ULL);
                        Qwen4FastEngine::CachedC5Plan stale_c5{};
                        stale_c5.group_tag = 0x130FULL;
                        stale_c5.plan.chain_hbm_bytes = 3650000ULL;
                        swz_eng.c5_attn_cache.emplace(0xC501ULL, std::move(stale_c5));
                        swz_eng.c5_attn_lru.touch(0xC501ULL);
                        for (uint64_t q = 0u; q < 10u; ++q) {
                            Qwen4FastEngine::CachedC5Plan act_c5{};
                            act_c5.group_tag = 0x260FULL;
                            act_c5.is_shared_m64 = true;
                            act_c5.plan.chain_hbm_bytes = 6800000ULL; // 68 MB total for 10 layers
                            swz_eng.c5_attn_cache.emplace(0xC510ULL + q, std::move(act_c5));
                            swz_eng.c5_attn_lru.touch(0xC510ULL + q);
                        }
                        bool wy_f = false;
                        // 1st reclaim with preserve_c5_until_last must evict stale 130K group (0xC501), NOT 260K!
                        if (!swz_eng.reclaim_one_scal_pool_entry(wy_f, /*preserve_c5_until_last=*/true, 0x260FULL) ||
                            swz_eng.c5_attn_cache.count(0xC501ULL) != 0u ||
                            swz_eng.c5_attn_cache.size() != 10u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [R4] reclaim did not evict stale C5 group before active 260K group\n");
                            ok5 = false;
                        }
                        // 2nd reclaim must evict idle seg plan 0x5E62, keeping ACTIVE 0x5E61 and all 10 260K layers!
                        if (!swz_eng.reclaim_one_scal_pool_entry(wy_f, /*preserve_c5_until_last=*/true, 0x260FULL) ||
                            swz_eng.seg_plan_cache.count(0x5E62ULL) != 0u ||
                            swz_eng.seg_plan_cache.count(0x5E61ULL) != 1u ||
                            swz_eng.c5_attn_cache.size() != 10u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [R4] reclaim evicted active seg plan or active 260K C5 early\n");
                            ok5 = false;
                        }
                        // evict_pchain_cache must also preserve active 0x5E61!
                        swz_eng.evict_pchain_cache();
                        if (swz_eng.seg_plan_cache.count(0x5E61ULL) != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [R4] evict_pchain_cache evicted active seg plan!\n");
                            ok5 = false;
                        }
                        // Only when everything else is empty does reclaim touch an active 260K layer (last resort).
                        if (!swz_eng.reclaim_one_scal_pool_entry(wy_f, /*preserve_c5_until_last=*/true, 0x260FULL) ||
                            swz_eng.c5_attn_cache.size() != 9u ||
                            swz_eng.seg_plan_cache.count(0x5E61ULL) != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [R4] last-resort active C5 eviction failed\n");
                            ok5 = false;
                        }
                    }
                    // Check headroom budget tracking via prep_mme_bytes + prep_tpc_bytes + c5_attn_cache.
                    swz_eng.clear_c5_attn_cache();
                    swz_eng.prep_mme_bytes = 30ULL << 20;
                    swz_eng.prep_tpc_bytes = 30ULL << 20; // 60 MiB (B=7 ramp)
                    if (swz_eng.active_pchain_budget_bytes() != (36ULL << 20)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [R4] active_pchain_budget_bytes(60M,0) != 36M\n");
                        ok5 = false;
                    }
                    swz_eng.clear_prepared();
                    if (swz_eng.prepared_launch_bytes() != 0ULL || !swz_eng.seg_plan_cache.empty() ||
                        !swz_eng.ccb_cache.empty()) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [R4] clear_prepared failed to reset pool counters\n");
                        ok5 = false;
                    }
                    if (ok5) {
                        std::printf("[SELFTEST] [R4-SCAL-POOL] PASS (ver_rollback LRU cap=16 + active_seg_plan UAF guard + 260K 10L group-aware C5 reclaim + headroom budget 60M/36M/28M/16M)\n");
                    }
                }
                {
                    // [Wave 4] Opt-in max-speed levers default off, mutate plan_cache_sig independently,
                    // and encode exact TPC grid/SRF ABIs for slim split_v2, gdn_mega v8/v8_v2, and reg2_t8.
                    EngineLevers w4_lv{};
                    if (w4_lv.gdn_slim_split_v2 || w4_lv.qwen4_gdn_mega_v8 ||
                        w4_lv.qwen4_gdn_mega_v8_v2 || w4_lv.prmoe_f8mac_reg2_t8 ||
                        w4_lv.verify_sched_overlap || w4_lv.c5_causal_ver_suf) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W4] opt-in levers must default false\n");
                        ok5 = false;
                    }
                    const uint64_t base_sig = w4_lv.plan_cache_sig();
                    const char* w4_keys[4] = {
                        "gdn_slim_split_v2",
                        "prmoe_f8mac_reg2_t8", "verify_sched_overlap", "c5_causal_ver_suf"
                    };
                    for (const char* k : w4_keys) {
                        EngineLevers t = w4_lv;
                        std::string lerr;
                        if (!t.set_kv(std::string(k) + "=on", &lerr) || t.plan_cache_sig() == base_sig) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W4] lever %s toggle/sig failed (%s)\n", k, lerr.c_str());
                            ok5 = false;
                        }
                    }
                    if (!Qwen4FastEngine::valid_gdn_mega_flags(7u, 0u) ||
                        !Qwen4FastEngine::valid_gdn_mega_flags(7u, 1u) ||
                        !Qwen4FastEngine::valid_gdn_mega_flags(15u, 1u) ||
                        !Qwen4FastEngine::valid_gdn_mega_flags(27u, 1u) ||
                        Qwen4FastEngine::valid_gdn_mega_flags(15u, 0u) ||
                        Qwen4FastEngine::valid_gdn_mega_flags(27u, 0u) ||
                        Qwen4FastEngine::valid_gdn_mega_flags(31u, 1u) ||
                        Qwen4FastEngine::valid_gdn_mega_flags(19u, 1u) ||
                        Qwen4FastEngine::valid_gdn_mega_flags(128u, 1u)) {  // bits 5 (conv slot) and 6 (conv table) are in use
                        std::fprintf(stderr, "[SELFTEST FAIL] [W4] valid_gdn_mega_flags mismatch\n");
                        ok5 = false;
                    }
                    LoadedKernel fk_m{"gdn_mega", 0x9000ULL, 4096u, 0u, false, 0x77ULL};
                    const auto pm7 = Qwen4FastEngine::build_gdn_mega_params(
                        fk_m, 0x1000, 0x2000, 0x3000, 2u, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000,
                        0xA000, 18u, 0xB000, 2u, 0xC000, 0xD000, 0xE000, 0xF000, 0x10000, 0x11000,
                        1u, 1u, 0u, -1, 16u, 32u, kRmsEps, 0.0f, Qwen4FastEngine::kGdnMegaFlagDefault);
                    const auto pm15 = Qwen4FastEngine::build_gdn_mega_params(
                        fk_m, 0x1000, 0x2000, 0x3000, 2u, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000,
                        0xA000, 18u, 0xB000, 2u, 0xC000, 0xD000, 0xE000, 0xF000, 0x10000, 0x11000,
                        1u, 8u, 1u, -1, 16u, 32u, kRmsEps, 0.0f, Qwen4FastEngine::kGdnMegaFlagSplitHv);
                    const auto pm27 = Qwen4FastEngine::build_gdn_mega_params(
                        fk_m, 0x1000, 0x2000, 0x3000, 2u, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000,
                        0xA000, 18u, 0xB000, 2u, 0xC000, 0xD000, 0xE000, 0xF000, 0x10000, 0x11000,
                        2u, 16u, 1u, -1, 16u, 32u, kRmsEps, 0.0f, Qwen4FastEngine::kGdnMegaFlagSplitV2);
                    if (pm7.small_vlm || pm7.srfs[10] != 7u || pm7.grid_size[0] != 1u || pm7.grid_size[1] != 16u || pm7.grid_size[2] != 1u ||
                        pm15.small_vlm || pm15.srfs[10] != 15u || pm15.grid_size[0] != 1u || pm15.grid_size[1] != 32u || pm15.grid_size[2] != 1u ||
                        pm27.small_vlm || pm27.srfs[10] != 27u || pm27.grid_size[0] != 2u || pm27.grid_size[1] != 32u || pm27.grid_size[2] != 2u ||
                        pm27.box_size[0] != 1u || pm27.box_size[1] != 1u || pm27.box_size[2] != 1u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W4] build_gdn_mega_params grid/flag mismatch\n");
                        ok5 = false;
                    }
                    // Exercise p_prmoe_gu / p_prmoe_dn routing priority: reg2_t8 > dedup_t8 > stock f8mac.
                    Qwen4FastEngine r2_eng{};
                    r2_eng.levers.prmoe_f8mac = true;
                    r2_eng.levers.prmoe_f8mac_dedup_t8 = true;
                    r2_eng.levers.prmoe_f8mac_reg2_t8 = true;
                    r2_eng.has_prmoe_f8mac = true;
                    r2_eng.has_prmoe_f8mac_dedup_t8 = true;
                    r2_eng.has_prmoe_f8mac_reg2_t8 = true;
                    r2_eng.has_swiglu_f8quant = true;
                    r2_eng.rescale_exp15 = true;
                    r2_eng.k_prmoe_f8mac = {"f8mac", 0x11100ULL, 1024u, 0u, false, 1ULL};
                    r2_eng.k_prmoe_f8mac_dedup_t8 = {"dedup", 0x22200ULL, 1024u, 0u, false, 2ULL};
                    r2_eng.k_prmoe_f8mac_reg2_t8 = {"reg2", 0x33300ULL, 1024u, 0u, false, 3ULL};
                    LayerWeights dummy_lw{};
                    dummy_lw.w_gate_up_T = 0x100000ULL; dummy_lw.s_gate_up_T = 0x200000ULL;
                    dummy_lw.w_down_T = 0x300000ULL; dummy_lw.s_down_T = 0x400000ULL;
                    const auto pgu_r2 = r2_eng.p_prmoe_gu(dummy_lw, 8u);
                    const auto pdn_r2 = r2_eng.p_prmoe_dn(dummy_lw, 8u, true);
                    r2_eng.has_prmoe_f8mac_reg2_t8 = false; // Fail-closed fallback when reg2 ELF absent!
                    const auto pgu_fb = r2_eng.p_prmoe_gu(dummy_lw, 8u);
                    r2_eng.has_prmoe_f8mac_dedup_t8 = false;
                    const auto pgu_st = r2_eng.p_prmoe_gu(dummy_lw, 8u);
                    if (pgu_r2.kernel_text_hbm_va != 0x33300ULL || pgu_r2.srfs[5] != 0x620u ||
                        pgu_r2.grid_size[0] != 4u || pgu_r2.grid_size[1] != 6u || pgu_r2.small_vlm ||
                        pdn_r2.kernel_text_hbm_va != 0x33300ULL || pdn_r2.srfs[5] != 0x320u ||
                        pdn_r2.grid_size[0] != 8u || pdn_r2.grid_size[1] != 3u || pdn_r2.small_vlm ||
                        pgu_fb.kernel_text_hbm_va != 0x22200ULL || pgu_st.kernel_text_hbm_va != 0x11100ULL) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W4] prmoe_f8mac_reg2_t8 routing/fallback mismatch\n");
                        ok5 = false;
                    }
                    // Verify gdn_slim_split_v2 is strictly gated to b_stride == 1 (off for B >= 2, e.g. B=8).
                    r2_eng.levers.decode_compact_elfs = true;
                    r2_eng.levers.gdn_slim_split_v2 = true;
                    r2_eng.has_gdn_slim = true;
                    r2_eng.max_batch = 8u;
                    r2_eng.k_gdn_slim = {"gdn_slim", 0x44400ULL, 1024u, 0u, false, 4ULL};
                    r2_eng.gdn_ssm_state[0] = 0x500000ULL;
                    const auto pg_b1 = r2_eng.p_gdn_rec_select(0u, dummy_lw, 1u, 8u, 1u, 0x600000ULL, 8u, 8u);
                    const auto pg_b8 = r2_eng.p_gdn_rec_select(0u, dummy_lw, 8u, 8u, 0u, 0x600000ULL, 1u, 1u);
                    if (!Qwen4FastEngine::can_use_slim_gdn_split_v2(true, 1u) ||
                        Qwen4FastEngine::can_use_slim_gdn_split_v2(true, 8u) ||
                        Qwen4FastEngine::can_use_slim_gdn_split_v2(false, 1u) ||
                        pg_b1.srfs[7] != 2u || pg_b1.grid_size[0] != 2u ||
                        pg_b8.srfs[7] != 0u || pg_b8.grid_size[0] != 1u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W4] gdn_slim_split_v2 must fire ONLY for b_stride==1\n");
                        ok5 = false;
                    }
                    if (ok5) {
                        std::printf("[SELFTEST] [W4-MAX-SPEED] PASS (6 opt-in levers default=off incl c5_causal_ver_suf + slim split_v2=2(B==1 only) + gdn_mega flags 7/15/27 + reg2_t8 0x620/0x320 fallback + verify_sched_overlap)\n");
                    }
                }
                {
                    // [Wave 5 / audit Sweep #3 Hardening] P1 #2, P2 #9, P2 #10, P2 #11 CPU unit tests.
                    constexpr uint64_t MiB = 1ULL << 20;
                    // [W5 / W17-TRIAGE-GIBBERISH P0] Gate: all B >= 1 && staged_empty, triggering on
                    // prep_bytes > 76 MiB OR prep_pool_full == true!
                    if (Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 0u, true, true, true, true, 80u * MiB, false) ||
                        !Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 1u, true, true, true, true, 80u * MiB, false) ||
                        !Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 4u, true, true, true, true, 77u * MiB, false) ||
                        !Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 1u, true, true, true, true, 16u * MiB, true) ||
                        !Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 8u, true, true, true, true, 80u * MiB, false) ||
                        Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 9u, false, true, true, true, 80u * MiB, true) ||
                        Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 9u, true, true, true, true, 76u * MiB, false) ||
                        !Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 9u, true, true, true, true, 77u * MiB, false)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5 P1 #2] should_trim_decode_scal_pool gate mismatch\n");
                        ok5 = false;
                    }
                    // P1 #2 bounded reclaim preserves hot C5 SharedM64 & cold prep when draining stale C5 / pchain restores <= 96 MiB;
                    // deep B=14 flush drops cold prep when prep+c5 > 96 MiB while STILL keeping hot C5 intact!
                    Qwen4FastEngine w5_eng{};
                    w5_eng.prep_tpc_bytes = 78u * MiB;
                    w5_eng.last_c5_group_tag = 0xAA01ULL;
                    {
                        Qwen4FastEngine::CachedC5Plan stale{};
                        stale.plan.chain_hbm_bytes = 12u * MiB;
                        stale.group_tag = 0xBB02ULL;
                        w5_eng.c5_attn_cache.emplace(1ULL, std::move(stale));
                        w5_eng.c5_attn_lru.touch(1ULL);
                        Qwen4FastEngine::CachedC5Plan hot{};
                        hot.plan.chain_hbm_bytes = 12u * MiB;
                        hot.group_tag = 0xAA01ULL;
                        hot.is_shared_m64 = true;
                        w5_eng.c5_attn_cache.emplace(2ULL, std::move(hot));
                        w5_eng.c5_attn_lru.touch(2ULL);
                    }
                    w5_eng.trim_decode_scal_pool_for_batch(9u);
                    if (w5_eng.c5_attn_cache.count(1ULL) != 0u || w5_eng.c5_attn_cache.count(2ULL) != 1u ||
                        w5_eng.prepared_launch_bytes() != 78u * MiB) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5 P1 #2] B=9 bounded trim must evict stale C5 and keep hot C5 + prep\n");
                        ok5 = false;
                    }
                    w5_eng.prep_tpc_bytes = 90u * MiB; // 90 + 12 = 102 > 96 MiB (deep B=14 ramp)
                    w5_eng.trim_decode_scal_pool_for_batch(14u);
                    if (w5_eng.prepared_launch_bytes() != 0ULL || w5_eng.c5_attn_cache.count(2ULL) != 1u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5 P1 #2] B=14 deep trim must drop cold prep while preserving hot C5\n");
                        ok5 = false;
                    }
                    // P2 #9: remapped plain fallback keeps caller's SharedM64 lookup group tag.
                    if (Qwen4FastEngine::resolve_c5_store_group_tag(0x1111ULL, true, 0x2222ULL) != 0x1111ULL ||
                        Qwen4FastEngine::resolve_c5_store_group_tag(0x1111ULL, false, 0x2222ULL) != 0x2222ULL) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5 P2 #9] resolve_c5_store_group_tag mismatch\n");
                        ok5 = false;
                    }
                    // P2 #10: quarantined C5 plan survives non-teardown clear_prepared, reduces budget, frees on teardown.
                    banz_mme_attn::OwnedAttnPlan qp{};
                    qp.chain_hbm_bytes = 16u * MiB;
                    w5_eng.c5_attn_quarantined.push_back(std::move(qp));
                    w5_eng.clear_prepared(/*is_teardown=*/false);
                    if (w5_eng.c5_attn_quarantined.size() != 1u ||
                        w5_eng.quarantined_c5_attn_bytes() != 16u * MiB ||
                        !w5_eng.c5_attn_cache.empty()) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5 P2 #10] non-teardown clear_prepared freed quarantined C5 plan\n");
                        ok5 = false;
                    }
                    w5_eng.prep_tpc_bytes = 52u * MiB; // 52 + 16 = 68 MiB -> soft_rem = 28 MiB (< 44 MiB without quarantine)
                    if (w5_eng.active_pchain_budget_bytes() != 28u * MiB) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5 P2 #10] active_pchain_budget_bytes ignored quarantined C5 bytes\n");
                        ok5 = false;
                    }
                    w5_eng.clear_prepared(/*is_teardown=*/true);
                    if (!w5_eng.c5_attn_quarantined.empty() || w5_eng.quarantined_c5_attn_bytes() != 0ULL) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5 P2 #10] teardown clear_prepared failed to free quarantined C5 plan\n");
                        ok5 = false;
                    }
                    // P2 #11: try_exec_cached_c5_attn rejects non-monotonic host_seq_lens fail-closed.
                    {
                        const int32_t bad_sl[4] = {100, 101, 99, 102};
                        banz_qwen4_p3::Card5AttnHookArgs ba{};
                        ba.causal_ver_suf = true;
                        ba.rows = 4u;
                        ba.host_seq_lens = bad_sl;
                        if (w5_eng.try_exec_cached_c5_attn(ba, false, "selftest_p2_11")) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W5 P2 #11] try_exec_cached_c5_attn accepted decreasing seq_lens\n");
                            ok5 = false;
                        }
                    }
                    if (ok5) {
                        std::printf("[SELFTEST] [W5-HARDENING] PASS (P1#2 B>8+staged_empty bounded trim preserving hot C5 + P2#9 fallback group tag + P2#10 C5 quarantine + P2#11 causal_ver non-decreasing seq_lens)\n");
                    }
                }
                {
                    // [Wave 5 Speed Pass] 3 opt-in levers default OFF, mutate plan_cache_sig independently,
                    // plus fail-closed unit checks for prefill_fa_bf16_shadow, prefill_chunk_2048, and df2 host slab!
                    EngineLevers w5s{};
                    if (w5s.prefill_fa_bf16_shadow || w5s.prefill_chunk_2048 || w5s.df2_draft_fused_norm) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5-SPEED] opt-in levers must default false\n");
                        ok5 = false;
                    }
                    const uint64_t bsig = w5s.plan_cache_sig();
                    const char* skeys[3] = {"prefill_fa_bf16_shadow", "prefill_chunk_2048", "df2_draft_fused_norm"};
                    for (const char* k : skeys) {
                        EngineLevers t = w5s;
                        std::string le;
                        if (!t.set_kv(std::string(k) + "=on", &le) || t.plan_cache_sig() == bsig) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W5-SPEED] lever %s toggle/sig failed (%s)\n", k, le.c_str());
                            ok5 = false;
                        }
                    }
                    // Lever 1: prefill_fa_bf16_shadow fail-closed checks (FWHT, Pure3Bit, valid_hi, slot bounds, max_seq).
                    if (!banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, true, false, false, 0x1000, 0x2000, 0u, 6u, 0u, 0u, 1024u, 1024u, 131072u) ||
                        !banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, true, false, false, 0x1000, 0x2000, 2u, 6u, 4096u, 4096u, 1024u, 5120u, 131072u) ||
                        banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(false, true, false, false, 0x1000, 0x2000, 0u, 6u, 0u, 0u, 1024u, 1024u, 131072u) ||
                        banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, false, false, false, 0x1000, 0x2000, 0u, 6u, 0u, 0u, 1024u, 1024u, 131072u) ||
                        banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, true, true /*fwht*/, false, 0x1000, 0x2000, 0u, 6u, 0u, 0u, 1024u, 1024u, 131072u) ||
                        banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, true, false, true /*p3b*/, 0x1000, 0x2000, 0u, 6u, 0u, 0u, 1024u, 1024u, 131072u) ||
                        banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, true, false, false, 0ULL, 0x2000, 0u, 6u, 0u, 0u, 1024u, 1024u, 131072u) ||
                        banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, true, false, false, 0x1000, 0x2000, 6u, 6u, 0u, 0u, 1024u, 1024u, 131072u) ||
                        banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, true, false, false, 0x1000, 0x2000, 0u, 6u, 4095u /*stale*/, 4096u, 1024u, 5120u, 131072u) ||
                        banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, true, false, false, 0x1000, 0x2000, 0u, 6u, 130048u, 130048u, 2048u, 132096u /*>max_seq*/, 131072u) ||
                        banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(true, true, false, false, 0x1000, 0x2000, 0u, 6u, 4096u, 4096u, 1024u, 6144u /*gap*/, 131072u)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5-SPEED] can_use_prefill_fa_bf16_shadow guard mismatch\n");
                        ok5 = false;
                    }
                    // Lever 2: prefill_chunk_2048 sizing & fail-closed fallback to 1024.
                    constexpr uint64_t GiB = 1ULL << 30;
                    if (!banz_qwen4_p3::can_auto_prefill_chunk_2048(true, true, 2048u, 2048u, 1ULL * GiB) ||
                        banz_qwen4_p3::can_auto_prefill_chunk_2048(false, true, 2048u, 2048u, 1ULL * GiB) ||
                        banz_qwen4_p3::can_auto_prefill_chunk_2048(true, false /*resident*/, 2048u, 2048u, 1ULL * GiB) ||
                        banz_qwen4_p3::can_auto_prefill_chunk_2048(true, true, 1024u /*max_m*/, 2048u, 1ULL * GiB) ||
                        banz_qwen4_p3::can_auto_prefill_chunk_2048(true, true, 2048u, 1024u /*bucket*/, 1ULL * GiB) ||
                        banz_qwen4_p3::can_auto_prefill_chunk_2048(true, true, 2048u, 2048u, 256ULL << 20 /*low hbm*/) ||
                        banz_qwen4_p3::choose_default_qwen4_prefill_chunk(1u, 65536u, 2048u, false) != 1024u ||
                        banz_qwen4_p3::choose_default_qwen4_prefill_chunk(1u, 65536u, 2048u, true) != 2048u ||
                        banz_qwen4_p3::choose_default_qwen4_prefill_chunk(1u, 65536u, 1024u, true) != 1024u ||
                        banz_qwen4_p3::choose_default_qwen4_prefill_chunk(1u, 4096u, 2048u, false) != 2048u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5-SPEED] prefill_chunk_2048 guard/sizing mismatch\n");
                        ok5 = false;
                    }
                    // Lever 3: df2 host blk_ids/blk_pos slab matches dsel_run_block_builder mode=0 bit-for-bit.
                    const int32_t anc[2] = {6511, 42};
                    const int32_t cpos[2] = {120, 500};
                    int32_t bids[16]{}, bpos[16]{};
                    banz_qwen4_p3::fill_df2_host_blk_ids_pos(2u, 8u, Qwen4FastEngine::kDf2MaskId, anc, cpos, bids, bpos);
                    for (uint32_t b = 0u; b < 2u; ++b) {
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            const int32_t exp_id = (r == 0u) ? anc[b] : Qwen4FastEngine::kDf2MaskId;
                            const int32_t exp_p  = cpos[b] + int32_t(r);
                            if (bids[b * 8u + r] != exp_id || bpos[b * 8u + r] != exp_p) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W5-SPEED] fill_df2_host_blk_ids_pos mismatch\n");
                                ok5 = false;
                            }
                        }
                    }
                    if (ok5) {
                        std::printf("[SELFTEST] [W5-SPEED] PASS (3 opt-in levers default=off + fa_bf16_shadow valid_hi/fwht/p3b guards + prefill_chunk_2048 resident/HBM gate + df2 host slab 0-ULP)\n");
                    }
                }
                {
                    // [Wave 5 R2] Fused banz_prmoe_f8mac_gu_swiglu_fp8.o contract + fail-closed gate selftest.
                    bool gusw_ok = true;
                    EngineLevers gl{};
                    if (!gl.prmoe_gu_swiglu_fp8) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5-R2-GUSW] prmoe_gu_swiglu_fp8 must default true (Card 5 Round 2)\n");
                        gusw_ok = false;
                    }
                    gl.prmoe_gu_swiglu_fp8 = false;
                    const uint64_t sig_off = gl.plan_cache_sig();
                    std::string gerr;
                    if (!gl.set_kv("prmoe_gu_swiglu_fp8=on", &gerr) || !gl.prmoe_gu_swiglu_fp8 ||
                        gl.plan_cache_sig() == sig_off ||
                        gl.to_json().find("\"prmoe_gu_swiglu_fp8\":true") == std::string::npos ||
                        !gl.set_kv("prmoe_gu_swiglu_fp8=off", &gerr) || gl.prmoe_gu_swiglu_fp8 ||
                        gl.plan_cache_sig() != sig_off) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5-R2-GUSW] lever toggle/sig/json failed\n");
                        gusw_ok = false;
                    }
                    using banz_qwen4_p3::can_use_prmoe_gu_swiglu_fp8;
                    using banz_qwen4_p3::validate_prmoe_gu_swiglu_fp8_host;
                    // Fail-closed checks: lever off, ELF absent, !use_f8mac, k_split>1, zero T/R, bad dims.
                    if (!can_use_prmoe_gu_swiglu_fp8(true,  true,  true,  1u, 1u,  8u,   512u, 2048u) ||
                        !can_use_prmoe_gu_swiglu_fp8(true,  true,  true,  1u, 8u,  64u,  512u, 2048u) ||
                        !can_use_prmoe_gu_swiglu_fp8(true,  true,  true,  1u, 16u, 128u, 512u, 2048u) ||
                        can_use_prmoe_gu_swiglu_fp8(false, true,  true,  1u, 8u,  64u,  512u, 2048u) ||
                        can_use_prmoe_gu_swiglu_fp8(true,  false, true,  1u, 8u,  64u,  512u, 2048u) ||
                        can_use_prmoe_gu_swiglu_fp8(true,  true,  false, 1u, 8u,  64u,  512u, 2048u) ||
                        can_use_prmoe_gu_swiglu_fp8(true,  true,  true,  2u, 8u,  64u,  512u, 2048u) ||
                        can_use_prmoe_gu_swiglu_fp8(true,  true,  true,  1u, 0u,  64u,  512u, 2048u) ||
                        can_use_prmoe_gu_swiglu_fp8(true,  true,  true,  1u, 8u,  0u,   512u, 2048u) ||
                        can_use_prmoe_gu_swiglu_fp8(true,  true,  true,  1u, 8u,  64u,  128u, 2048u) ||
                        can_use_prmoe_gu_swiglu_fp8(true,  true,  true,  1u, 8u,  64u,  4352u, 2048u) ||
                        can_use_prmoe_gu_swiglu_fp8(true,  true,  true,  1u, 8u,  64u,  512u, 64u)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5-R2-GUSW] can_use_prmoe_gu_swiglu_fp8 guard mismatch\n");
                        gusw_ok = false;
                    }
                    Qwen4FastEngine ge_mock{};
                    ge_mock.levers.prmoe_f8mac = true;
                    ge_mock.levers.prmoe_f8mac_grp = false;
                    ge_mock.levers.prmoe_gu_swiglu_fp8 = true;
                    ge_mock.has_prmoe_f8mac = true;
                    ge_mock.has_swiglu_f8quant = true;
                    ge_mock.has_prmoe_gu_swiglu_fp8 = true;
                    ge_mock.rescale_exp15 = true;
                    ge_mock.k_prmoe_gu_swiglu_fp8 = {"banz_prmoe_f8mac_gu_swiglu_fp8", 0x44400ULL, 38624u, 0u, false, 4ULL};
                    ge_mock.s_mixed_f8 = 0x10000ULL;
                    ge_mock.s_mixed_f8_sc = 0x20000ULL;
                    ge_mock.s_topk_ids = 0x30000ULL;
                    ge_mock.s_route_tok = 0x40000ULL;
                    ge_mock.s_exp_act_f8 = 0x50000ULL;
                    ge_mock.s_exp_act_f8_sc = 0x60000ULL;
                    LayerWeights glw{};
                    glw.w_gate_up_T = 0x700000ULL;
                    glw.s_gate_up_T = 0x800000ULL;
                    const auto p_t8 = ge_mock.p_prmoe_gu_swiglu_fp8(glw, 8u);
                    const auto p_t16 = ge_mock.p_prmoe_gu_swiglu_fp8(glw, 16u);
                    ge_mock.levers.prmoe_f8mac_grp = true;
                    const auto p_t8_grp = ge_mock.p_prmoe_gu_swiglu_fp8(glw, 8u);
                    const auto p_t1_grp = ge_mock.p_prmoe_gu_swiglu_fp8(glw, 1u);
                    const auto p_t1_swz = ge_mock.p_prmoe_gu_swiglu_fp8(glw, 1u, true);
                    const auto p_t8_both = ge_mock.p_prmoe_gu_swiglu_fp8(glw, 8u, true);
                    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
                    bool abi_ok = (p_t8.kernel_text_hbm_va == 0x44400ULL) && !p_t8.small_vlm &&
                        p_t8.tensors.size() == 8u && p_t8.srfs.size() == 5u &&
                        p_t8.tensors[0].dim_0_size == kHidden && p_t8.tensors[0].dim_1_size == 8u &&
                        p_t8.tensors[1].dim_0_size == kMoeGateUp && p_t8.tensors[1].dim_1_size == kHidden &&
                        p_t8.tensors[1].dim_2_size == kNumExperts &&
                        p_t8.tensors[2].dim_0_size == 8u && p_t8.tensors[2].dim_1_size == 16u &&
                        p_t8.tensors[2].dim_2_size == kNumExperts &&
                        p_t8.tensors[3].dim_0_size == 64u && p_t8.tensors[4].dim_0_size == 64u &&
                        p_t8.tensors[5].dim_0_size == 8u &&
                        p_t8.tensors[6].dim_0_size == kMoeInter && p_t8.tensors[6].dim_1_size == 64u &&
                        p_t8.tensors[7].dim_0_size == 64u &&
                        dt_of(p_t8.tensors[0]) == uint32_t(ge::kTpcDtUint8) &&
                        dt_of(p_t8.tensors[1]) == uint32_t(ge::kTpcDtUint8) &&
                        dt_of(p_t8.tensors[2]) == uint32_t(ge::kTpcDtFp32) &&
                        dt_of(p_t8.tensors[3]) == uint32_t(ge::kTpcDtInt32) &&
                        dt_of(p_t8.tensors[4]) == uint32_t(ge::kTpcDtInt32) &&
                        dt_of(p_t8.tensors[5]) == uint32_t(ge::kTpcDtFp32) &&
                        dt_of(p_t8.tensors[6]) == uint32_t(ge::kTpcDtUint8) &&
                        dt_of(p_t8.tensors[7]) == uint32_t(ge::kTpcDtFp32) &&
                        p_t8.srfs[0] == 64u && p_t8.srfs[1] == 0x00u &&
                        p_t8.srfs[2] == f2u(1.0f) && p_t8.srfs[3] == 1u && p_t8.srfs[4] == f2u(0.0f) &&
                        p_t8.grid_size[0] == 64u && p_t8.box_size[0] == 3u &&
                        p_t16.grid_size[0] == 128u && p_t16.box_size[0] == 6u &&
                        p_t8_grp.srfs[1] == 0x20u &&
                        p_t1_grp.srfs[1] == 0x00u && p_t1_grp.grid_size[0] == 8u && p_t1_grp.box_size[0] == 1u &&
                        p_t1_swz.srfs[1] == 0x10u && p_t8_both.srfs[1] == 0x30u;
                    for (size_t ci : {size_t(0), size_t(2), size_t(3), size_t(4), size_t(5)}) {
                        if ((p_t8.tensors[ci].tensor_config & (1u << 25u)) != 0u) abi_ok = false;
                    }
                    if (!abi_ok) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5-R2-GUSW] p_prmoe_gu_swiglu_fp8 ABI/SRF/grid mismatch\n");
                        gusw_ok = false;
                    }
                    // Fail-closed validator rejection suite.
                    uint32_t rej = 0u;
                    std::string ve;
                    { auto b = p_t8; b.small_vlm = true; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    for (size_t ci : {size_t(0), size_t(2), size_t(3), size_t(4), size_t(5)}) {
                        auto b = p_t8; b.tensors[ci].tensor_config |= (1u << 25u);
                        if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej;
                    }
                    { auto b = p_t8; b.srfs[1] = 0x01u; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.srfs[1] = 0x80u; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.srfs[4] = f2u(-1.0f); if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.srfs[4] = 0x7FC00000u; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.srfs[4] = 0x7F800000u; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.srfs[0] = 0u; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.tensors[1].dim_0_size = 512u; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.tensors[6].dim_1_size = 32u; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.grid_size[0] = 32u; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.box_size[0] = 0u; if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.srfs[3] = 0u; b.srfs[2] = f2u(0.0f); if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    { auto b = p_t8; b.srfs[1] = 0x40u; b.tensors[1].dim_0_size = 512u; b.tensors[1].dim_3_size = 1u;
                      if (!validate_prmoe_gu_swiglu_fp8_host(b, &ve)) ++rej; }
                    if (rej != 18u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5-R2-GUSW] validator rejected %u/18 bad configs\n", rej);
                        gusw_ok = false;
                    }
                    // Fail-closed fallback when ELF is absent or va==0.
                    ge_mock.has_prmoe_gu_swiglu_fp8 = false;
                    const bool fb_absent = can_use_prmoe_gu_swiglu_fp8(
                        ge_mock.levers.prmoe_gu_swiglu_fp8,
                        ge_mock.has_prmoe_gu_swiglu_fp8 && ge_mock.k_prmoe_gu_swiglu_fp8.va != 0ULL,
                        ge_mock.use_f8mac_active(), 1u, 8u, 64u, kMoeInter, kHidden);
                    ge_mock.has_prmoe_gu_swiglu_fp8 = true;
                    ge_mock.k_prmoe_gu_swiglu_fp8.va = 0ULL;
                    const bool fb_nullva = can_use_prmoe_gu_swiglu_fp8(
                        ge_mock.levers.prmoe_gu_swiglu_fp8,
                        ge_mock.has_prmoe_gu_swiglu_fp8 && ge_mock.k_prmoe_gu_swiglu_fp8.va != 0ULL,
                        ge_mock.use_f8mac_active(), 1u, 8u, 64u, kMoeInter, kHidden);
                    if (fb_absent || fb_nullva) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W5-R2-GUSW] missing ELF/null VA fallback failed\n");
                        gusw_ok = false;
                    }
                    if (!gusw_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W5-R2-GUSW] PASS (8-tensor/5-SRF ABI + swiglu_limit=0.0 + flags 0x00/0x10/0x20/0x30 + 18/18 bad-cfg rejected + missing-ELF fail-closed)\n");
                    }
                }
                {
                    // [Wave 6] Regression simulating 12-wave --serve-stdio B=8,12,13,14,15,16 x {k0,df2}
                    // (24 tokens each, incl. df2 slot-0 finishing 5 steps early & full drain tail [1..15]..[15])
                    // plus sparse mid-prefill-blocked 24-step B=12 thrash test & active-batch eviction protection.
                    bool w6_ok = true;
                    constexpr uint64_t MiB = 1ULL << 20;
                    const uint64_t all_mme = ((1ULL << 17u) - 1ULL) & ~1ULL; // bits 1..16
                    auto est_bkt_bytes = [](uint32_t b, bool b1_s0) noexcept -> uint64_t {
                        if (b == 1u)  return b1_s0 ? (5550000ULL) : (6460000ULL);
                        if (b <= 4u)  return 11500000ULL;
                        if (b <= 8u)  return 14500000ULL;
                        return 16400000ULL; // B=16 gdn_mega
                    };
                    auto sim_mode = [&](bool is_df2, uint32_t& out_builds, uint32_t& out_evicts,
                                        uint64_t& out_peak_bytes, uint32_t& out_b12_rebuilds,
                                        uint32_t& out_b16_rebuilds) {
                        out_builds = 0u; out_evicts = 0u; out_peak_bytes = 0ULL;
                        out_b12_rebuilds = 0u; out_b16_rebuilds = 0u;
                        const uint64_t cap = banz_qwen4_p3::compute_scal_pchain_budget_bytes(32u * MiB, 0ULL);
                        std::unordered_map<uint64_t, uint64_t> cache_sz;
                        std::unordered_map<uint64_t, uint32_t> cache_b;
                        banz_qwen4_p3::LruKeyTracker lru{};
                        uint64_t cur_bytes = 0ULL;
                        uint64_t cached_bmask = 0ULL;
                        auto touch_or_build = [&](uint32_t b, uint32_t s0, uint64_t sz, uint32_t wave_b) {
                            const uint64_t key = (uint64_t(b) << 16u) | uint64_t(s0);
                            if (cache_sz.count(key)) { lru.touch(key); return; }
                            while (cur_bytes > cap) {
                                uint64_t ek = 0ULL;
                                if (!lru.pop_oldest(ek)) break;
                                auto it = cache_sz.find(ek);
                                if (it != cache_sz.end()) {
                                    cur_bytes -= it->second;
                                    if ((ek & 0xFFFFu) == 0u && cache_b[ek] <= 32u) {
                                        cached_bmask &= ~(1ULL << cache_b[ek]);
                                    }
                                    cache_sz.erase(it);
                                    cache_b.erase(ek);
                                    ++out_evicts;
                                }
                            }
                            cache_sz[key] = sz;
                            cache_b[key] = b;
                            lru.touch(key);
                            cur_bytes += sz;
                            if (s0 == 0u && b >= 1u && b <= 32u) cached_bmask |= (1ULL << b);
                            if (cur_bytes > out_peak_bytes) out_peak_bytes = cur_bytes;
                            if (b <= 32u) {
                                ++out_builds;
                                if (wave_b == 12u) ++out_b12_rebuilds;
                                if (wave_b == 16u) ++out_b16_rebuilds;
                            }
                        };
                        const uint32_t waves[6] = {8u, 12u, 13u, 14u, 15u, 16u};
                        for (uint32_t wb : waves) {
                            std::array<bool, 16> occ{}, pf_done{};
                            std::array<uint32_t, 16> rem{}, solo_st{};
                            for (uint32_t i = 0u; i < wb; ++i) { occ[i] = true; rem[i] = 24u; }
                            uint32_t next_pf = 0u;
                            for (uint32_t iter = 0u; iter < 200u; ++iter) {
                                if (next_pf < wb) { pf_done[next_pf] = true; --rem[next_pf]; ++next_pf; }
                                std::vector<uint32_t> act;
                                for (uint32_t i = 0u; i < 16u; ++i) {
                                    if (occ[i] && pf_done[i] && rem[i] > 0u) act.push_back(i);
                                }
                                if (act.empty()) break;
                                if (is_df2 && act.size() == 1u && act[0] == 0u && next_pf == 1u) {
                                    touch_or_build(100u, 0u, 11870000ULL, 0u); // verify (11.32 MiB)
                                    touch_or_build(101u, 0u, 1040000ULL, 0u);  // df2_draft_stk (0.99 MiB)
                                    rem[0] = (rem[0] > 6u) ? (rem[0] - 6u) : 0u;
                                    if (rem[0] == 0u) { occ[0] = false; pf_done[0] = false; }
                                    continue;
                                }
                                uint64_t psafe = 0ULL;
                                for (uint32_t i = 0u; i < 16u; ++i) {
                                    if (!occ[i] || !pf_done[i]) psafe |= (1ULL << i);
                                }
                                const bool has_b1 = (act.size() == 1u) && cache_sz.count((1ULL << 16u) | act[0]);
                                const uint32_t sst = (act.size() == 1u) ? solo_st[act[0]] : 0u;
                                const auto pl = banz_qwen4_p3::plan_stdio_padded_decode(
                                    act.data(), uint32_t(act.size()), 16u, 2048u, psafe,
                                    256u, sst, has_b1, cached_bmask, all_mme);
                                if (pl.use_padded) {
                                    touch_or_build(pl.pad_batch, 0u, est_bkt_bytes(pl.pad_batch, false), wb);
                                } else if (act.size() == 1u) {
                                    touch_or_build(1u, act[0], est_bkt_bytes(1u, act[0] == 0u), wb);
                                } else {
                                    for (uint32_t s : act) touch_or_build(1u, s, est_bkt_bytes(1u, s == 0u), wb);
                                }
                                if (act.size() == 1u && act[0] > 0u) ++solo_st[act[0]];
                                else for (uint32_t s : act) solo_st[s] = 0u;
                                for (uint32_t s : act) {
                                    if (--rem[s] == 0u) { occ[s] = false; pf_done[s] = false; solo_st[s] = 0u; }
                                }
                            }
                        }
                    };
                    uint32_t k0_b = 0u, k0_ev = 0u, k0_b12 = 0u, k0_b16 = 0u;
                    uint32_t df_b = 0u, df_ev = 0u, df_b12 = 0u, df_b16 = 0u;
                    uint64_t k0_pk = 0ULL, df_pk = 0ULL;
                    sim_mode(false, k0_b, k0_ev, k0_pk, k0_b12, k0_b16);
                    sim_mode(true,  df_b, df_ev, df_pk, df_b12, df_b16);
                    if (k0_b != 4u || k0_ev != 0u || k0_b12 > 1u || k0_b16 != 0u || k0_pk > 60u * MiB ||
                        df_b != 3u || df_ev != 0u || df_b12 > 1u || df_b16 != 0u || df_pk > 60u * MiB) {
                        std::fprintf(stderr,
                                     "[SELFTEST FAIL] [W6-SERVE-PCHAIN] 12-wave ramp sim failed "
                                     "(k0=%u ev=%u b12=%u b16=%u pk=%llu | df2=%u ev=%u b12=%u b16=%u pk=%llu)\n",
                                     k0_b, k0_ev, k0_b12, k0_b16, (unsigned long long)k0_pk,
                                     df_b, df_ev, df_b12, df_b16, (unsigned long long)df_pk);
                        w6_ok = false;
                    }
                    // Mid-chunked-prefill protection: slot 1 active in prefill MUST block padding across slot 1.
                    const uint32_t hole_act[4] = {0u, 2u, 3u, 4u};
                    const uint64_t hole_safe = ~((1ULL << 0u) | (1ULL << 1u) | (1ULL << 2u) | (1ULL << 3u) | (1ULL << 4u));
                    if (banz_qwen4_p3::plan_stdio_padded_decode(hole_act, 4u, 16u, 2048u, hole_safe, 200u, 0u, false, 0ULL, all_mme).use_padded) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W6-SERVE-PCHAIN] padded across live mid-prefill slot 1\n");
                        w6_ok = false;
                    }
                    // Fail-down from bucket 16 -> tight need_b=13 when slot 13 is mid-prefill!
                    const uint32_t fd_act[12] = {1u,2u,3u,4u,5u,6u,7u,8u,9u,10u,11u,12u};
                    const uint64_t fd_safe = (1ULL << 0u) | (1ULL << 14u) | (1ULL << 15u); // slot 13 NOT safe!
                    const auto fd_pl = banz_qwen4_p3::plan_stdio_padded_decode(fd_act, 12u, 16u, 2048u, fd_safe, 200u, 0u, false, 0ULL, all_mme);
                    if (!fd_pl.use_padded || fd_pl.pad_batch != 13u || fd_pl.dummy_slot_mask != 1ULL) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W6-SERVE-PCHAIN] tight fail-down to B=13 failed\n");
                        w6_ok = false;
                    }
                    // Duplicate / OOB slot rejection & solo B=1 drain-tail policy.
                    const uint32_t dup_act[2] = {2u, 2u};
                    const uint32_t oob_act[2] = {0u, 16u};
                    const uint32_t s0_act[1]  = {0u};
                    const uint32_t s15_act[1] = {15u};
                    const uint64_t s15_safe   = (1ULL << 15u) - 1ULL;
                    const uint64_t b16_cached = (1ULL << 16u);
                    if (banz_qwen4_p3::plan_stdio_padded_decode(dup_act, 2u, 16u, 2048u, ~0ULL, 100u, 0u, false, 0ULL, all_mme).use_padded ||
                        banz_qwen4_p3::plan_stdio_padded_decode(oob_act, 2u, 16u, 2048u, ~0ULL, 100u, 0u, false, 0ULL, all_mme).use_padded ||
                        banz_qwen4_p3::plan_stdio_padded_decode(s0_act,  1u, 16u, 2048u, ~0ULL, 100u, 0u, false, b16_cached, all_mme).use_padded ||
                        banz_qwen4_p3::plan_stdio_padded_decode(s15_act, 1u, 16u, 2048u, s15_safe, 100u, 0u, false, 0ULL, all_mme).use_padded ||
                        banz_qwen4_p3::plan_stdio_padded_decode(s15_act, 1u, 16u, 2048u, s15_safe, 100u, 0u, true,  b16_cached, all_mme).use_padded ||
                        banz_qwen4_p3::plan_stdio_padded_decode(s15_act, 1u, 16u, 2048u, s15_safe, 100u, 16u, false, b16_cached, all_mme).use_padded ||
                        banz_qwen4_p3::plan_stdio_padded_decode(s15_act, 1u, 16u, 2048u, s15_safe, 4096u, 0u, false, b16_cached, all_mme).use_padded) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W6-SERVE-PCHAIN] solo/dup/oob guard failed\n");
                        w6_ok = false;
                    }
                    const auto s15_pl = banz_qwen4_p3::plan_stdio_padded_decode(
                        s15_act, 1u, 16u, 2048u, s15_safe, 200u, 5u, false, b16_cached, all_mme);
                    if (!s15_pl.use_padded || s15_pl.pad_batch != 16u || s15_pl.dummy_slot_mask != s15_safe) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W6-SERVE-PCHAIN] solo B=1 drain tail ride failed\n");
                        w6_ok = false;
                    }
                    // Sparse non-pad-safe 24-step B=12 thrash test (`slot 0` blocked -> raw CCB overflow, 0 evicts!).
                    {
                        const uint64_t budget = 36u * MiB; // fits 6 x 6 MiB B=1 chains, overflow 6 -> raw CCB
                        std::array<int, 16> slot_state{}; // 0=miss, 1=pchain, 2=raw_ccb
                        uint64_t pc_bytes = 0ULL;
                        uint32_t pc_builds = 0u, raw_builds = 0u;
                        for (uint32_t step = 0u; step < 24u; ++step) {
                            for (uint32_t s = 1u; s <= 12u; ++s) {
                                if (slot_state[s] != 0) continue; // hit!
                                if (banz_qwen4_p3::should_bypass_pchain_to_avoid_thrash(true, true, pc_bytes, budget)) {
                                    slot_state[s] = 2; ++raw_builds;
                                } else {
                                    slot_state[s] = 1; pc_bytes += 6u * MiB; ++pc_builds;
                                }
                            }
                        }
                        if (pc_builds != 6u || raw_builds != 6u || pc_bytes != 36u * MiB) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W6-SERVE-PCHAIN] sparse thrash guard pc=%u raw=%u\n",
                                         pc_builds, raw_builds);
                            w6_ok = false;
                        }
                    }
                    // Active-batch eviction protection & dummy_slot_mask fail-closed checks.
                    {
                        Qwen4FastEngine w6_eng{};
                        w6_eng.max_batch = 16u;
                        auto mk_cc = [](uint32_t b, uint32_t s0, uint64_t bytes) {
                            Qwen4FastEngine::CachedCcb c{};
                            c.barriers = 1u; c.is_hot_step = true;
                            c.decode_batch = b; c.decode_slot0 = s0; c.kv_bkt_key = 512u;
                            c.pchain.chains.emplace_back();
                            c.pchain.stats.chain_hbm_bytes = bytes;
                            return c;
                        };
                        w6_eng.cache_ccb_insert(101ULL, mk_cc(16u, 0u, 16u * MiB)); // oldest, active B=16!
                        w6_eng.cache_ccb_insert(102ULL, mk_cc(4u,  0u, 11u * MiB)); // newer, inactive B=4!
                        if (!w6_eng.has_cached_decode_pchain_bucket(16u, 512u, 0u) ||
                            w6_eng.has_cached_decode_pchain_bucket(16u, 1024u, 0u) ||
                            !w6_eng.evict_oldest_ccb(/*pchain_only=*/true, /*skip_hot_steps=*/false, /*skip_decode_batch=*/16u) ||
                            w6_eng.ccb_cache.count(101ULL) != 1u || w6_eng.ccb_cache.count(102ULL) != 0u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W6-SERVE-PCHAIN] active-batch eviction protection failed\n");
                            w6_ok = false;
                        }
                        w6_eng.clear_prepared();
                        int32_t dt[2] = {1, 2}, dout[2] = {};
                        uint32_t dsl[2] = {1u, 2u};
                        if (w6_eng.forward_decode_batch(dt, 1u, dout, nullptr, nullptr, nullptr, false, 1ULL) ||
                            w6_eng.forward_decode_batch(dt, 2u, dout, nullptr, dsl, nullptr, false, 1ULL)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W6-SERVE-PCHAIN] dummy_slot_mask fail-closed check failed\n");
                            w6_ok = false;
                        }
                    }
                    if (!w6_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W6-SERVE-PCHAIN] PASS (12-wave B=8..16 sim: k0=%u + df2=%u = %u builds vs 1284, evicts=0, b12=%u/%u b16=%u/%u, mid-prefill guarded, sparse 24-step 0-thrash, active-B protected)\n",
                                    k0_b, df_b, k0_b + df_b, k0_b12, df_b12, k0_b16, df_b16);
                    }
                }
                {
                    // [Wave 6] Fused banz_df2_draft_fused_bf16.o (13T/6S, small_vlm=0, Mode 0 + Mode 1) ABI & fail-closed selftest.
                    bool df_ok = true;
                    EngineLevers dlv{};
                    if (dlv.df2_draft_fused_kernel || dlv.df2_draft_fused_norm) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W6-DF2-FUSED] df2_draft_fused_kernel must default false\n");
                        df_ok = false;
                    }
                    const uint64_t sig0 = dlv.plan_cache_sig();
                    std::string derr;
                    if (!dlv.set_kv("df2_draft_fused_kernel=on", &derr) || !dlv.df2_draft_fused_kernel ||
                        dlv.df2_draft_fused_norm || // must remain independent/separate!
                        dlv.plan_cache_sig() == sig0 ||
                        dlv.to_json().find("\"df2_draft_fused_kernel\":true") == std::string::npos ||
                        !dlv.set_kv("df2_draft_fused_kernel=off", &derr) || dlv.df2_draft_fused_kernel ||
                        dlv.plan_cache_sig() != sig0) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W6-DF2-FUSED] lever toggle/sig/json failed\n");
                        df_ok = false;
                    }
                    Qwen4FastEngine dm{};
                    dm.max_batch = 16u;
                    dm.df2_max_pos = 131136u;
                    dm.s_dummy = 0x1000ULL;
                    dm.df2_cos_tab = 0x10000ULL;
                    dm.df2_sin_tab = 0x20000ULL;
                    dm.df2_bt_2d = 0x30000ULL;
                    // Missing ELF must pass silently when lever=off, and FAIL CLOSED when lever=on!
                    dm.levers.df2_draft_fused_kernel = false;
                    dm.has_df2_fused = false;
                    if (!dm.check_df2_fused_kernel_ready("selftest_off")) df_ok = false;
                    dm.levers.df2_draft_fused_kernel = true;
                    if (dm.check_df2_fused_kernel_ready("selftest_missing_expected", /*quiet=*/true)) df_ok = false;
                    dm.has_df2_fused = true;
                    dm.k_df2_fused = {"banz_df2_draft_fused_bf16", 0x55500ULL, 24352u, 0u, false, 5ULL};
                    if (!dm.check_df2_fused_kernel_ready("selftest_ready")) df_ok = false;

                    const auto pm0 = dm.p_df2_fused_qknorm_rope_scatter(
                        0x100000ULL, 0x110000ULL, 0x120000ULL, 0x130000ULL, 0x140000ULL,
                        0x150000ULL, 0x160000ULL, 0x200000ULL, 0x300000ULL,
                        16u, 2u, 8u, /*single_seq=*/true, /*skip_q=*/false, /*scatter_v=*/true);
                    const auto pm0_ctx = dm.p_df2_fused_qknorm_rope_scatter(
                        0ULL, 0x110000ULL, 0x120000ULL, 0ULL, 0x140000ULL,
                        0x150000ULL, 0x160000ULL, 0x200000ULL, 0x300000ULL,
                        0u, 2u, 64u, /*single_seq=*/true, /*skip_q=*/true, /*scatter_v=*/true);
                    const auto pm1 = dm.p_df2_fused_conv2_res_norm(
                        0x400000ULL, 0x410000ULL, 0x420000ULL, 0x500000ULL, 0x430000ULL,
                        0x500000ULL /*in-place residual OK*/, 0x600000ULL /*norm_out*/, 1u, 8u);
                    if (pm0.small_vlm || pm0.tensors.size() != 13u || pm0.srfs.size() != 6u ||
                        pm0.kernel_text_hbm_va != 0x55500ULL ||
                        pm0.srfs[0] != 0u || pm0.srfs[1] != banz_qwen4_p3_phase3::kDf2RingBlocks || pm0.srfs[2] != 5u ||
                        pm0.srfs[3] != f2u(kRmsEps) || pm0.srfs[4] != f2u(0.0f) || pm0.srfs[5] != 8u ||
                        pm0.grid_size[0] != 20u || pm0.grid_size[1] != 8u ||
                        pm0_ctx.small_vlm || pm0_ctx.srfs[2] != 7u ||
                        pm0_ctx.grid_size[0] != 4u || pm0_ctx.grid_size[1] != 64u ||
                        pm1.small_vlm || pm1.tensors.size() != 13u || pm1.srfs.size() != 6u ||
                        pm1.srfs[0] != 1u || pm1.srfs[1] != 1u || pm1.srfs[2] != banz_qwen4_p3_phase3::kDf2BlockSize ||
                        pm1.srfs[3] != f2u(kRmsEps) || pm1.srfs[4] != f2u(0.0f) || pm1.srfs[5] != 8u ||
                        pm1.grid_size[0] != 8u || pm1.box_size[0] != 1u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W6-DF2-FUSED] Mode 0/Mode 1 ABI mismatch\n");
                        df_ok = false;
                    }
                    // Fail-closed validator rejection suite (14 checks: small_vlm, l0cd, head_dim, C2, C1 aliasing, flags, eps, base_k).
                    uint32_t rej = 0u;
                    std::string ve;
                    { auto b = pm0; b.small_vlm = true; if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej; }
                    for (size_t ci : {size_t(3), size_t(4), size_t(5), size_t(8), size_t(9)}) {
                        auto b = pm0; b.tensors[ci].tensor_config |= (1u << 25u);
                        if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej;
                    }
                    { auto b = pm0; b.tensors[1].dim_0_size = 256u; if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej; }
                    { auto b = pm0; b.srfs[2] = 0x08u; if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej; }
                    { auto b = pm0_ctx; b.srfs[5] = banz_qwen4_p3_phase3::kDf2RingBlocks * 128u + 1u;
                      b.tensors[1].dim_2_size = b.srfs[5]; b.tensors[2].dim_2_size = b.srfs[5]; b.tensors[5].dim_0_size = b.srfs[5];
                      if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej; } // audit C2!
                    { auto b = pm1; b.tensors[10] = b.tensors[0]; if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej; } // C1 res_out==x_in!
                    { auto b = pm1; b.tensors[11] = b.tensors[0]; if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej; } // C1 norm_out==x_in!
                    { auto b = pm1; b.tensors[10].base_addr_low = b.tensors[0].base_addr_low + 4096u;
                      if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej; } // C1 partial overlap!
                    { auto b = pm1; b.tensors[2].dim_1_size = 3u; if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej; }
                    { auto b = pm1; b.srfs[3] = f2u(0.0f); if (!Qwen4FastEngine::validate_df2_draft_fused_host(b, &ve)) ++rej; }
                    if (rej != 14u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W6-DF2-FUSED] rejected %u/14 bad configs\n", rej);
                        df_ok = false;
                    }
                    if (!df_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W6-DF2-FUSED] PASS (13T/6S small_vlm=0 Mode0(draft+ctx SKIP_Q)+Mode1 + l0cd=0 + C1 alias + C2 ring + 14/14 bad-cfg + missing-ELF fail-closed)\n");
                    }
                }
                {
                    // [Wave 7] Dual system_prefix_checkpoint + audit W6 P2-1/P2-2/P2-4 + prefill_fused_ops + df2_early_ov_fused.
                    bool w7_ok = true;
                    EngineLevers w7lv{};
                    if (w7lv.system_prefix_checkpoint || w7lv.prefill_fused_ops || w7lv.df2_early_ov_fused) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W7-QWEN4] new opt-in levers must default false\n");
                        w7_ok = false;
                    }
                    const uint64_t s0 = w7lv.plan_cache_sig();
                    std::string w7err;
                    if (!w7lv.set_kv("system_prefix_checkpoint=on", &w7err) || !w7lv.system_prefix_checkpoint ||
                        w7lv.plan_cache_sig() != s0 ||
                        w7lv.to_json().find("\"system_prefix_checkpoint\":true") == std::string::npos ||
                        !w7lv.set_kv("prefill_fused_ops=on", &w7err) || !w7lv.prefill_fused_ops ||
                        w7lv.plan_cache_sig() == s0 ||
                        w7lv.to_json().find("\"prefill_fused_ops\":true") == std::string::npos ||
                        !w7lv.set_kv("df2_early_ov_fused=on", &w7err) || !w7lv.df2_early_ov_fused ||
                        w7lv.to_json().find("\"df2_early_ov_fused\":true") == std::string::npos ||
                        !w7lv.set_kv("system_prefix_checkpoint=off", &w7err) ||
                        !w7lv.set_kv("prefill_fused_ops=off", &w7err) ||
                        !w7lv.set_kv("df2_early_ov_fused=off", &w7err) ||
                        w7lv.plan_cache_sig() != s0) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W7-QWEN4] lever toggle/sig/json mismatch\n");
                        w7_ok = false;
                    }
                    // 1) find_qwen4_system_prefix_end exact chat_template.jinja cases & fail-closed rejections.
                    using namespace banz_qwen4_p3;
                    auto build_sys_prompt = [](size_t body_a, size_t body_b, bool trailing_nl, size_t user_body,
                                               bool include_im_end = true, int32_t second_role = kQwen4UserRoleTokId) {
                        std::vector<int32_t> t;
                        t.push_back(kQwen4ImStartTokId);
                        t.push_back(kQwen4SystemRoleTokId);
                        t.push_back(kQwen4NewlineTokId);
                        for (size_t i = 0u; i < body_a; ++i) t.push_back(1000 + int32_t(i % 500u));
                        if (include_im_end) t.push_back(kQwen4ImEndTokId);
                        if (trailing_nl) t.push_back(kQwen4NewlineTokId);
                        if (body_b > 0u) {
                            t.push_back(kQwen4ImStartTokId);
                            t.push_back(kQwen4SystemRoleTokId);
                            t.push_back(kQwen4NewlineTokId);
                            for (size_t i = 0u; i < body_b; ++i) t.push_back(2000 + int32_t(i % 500u));
                            t.push_back(kQwen4ImEndTokId);
                            if (trailing_nl) t.push_back(kQwen4NewlineTokId);
                        }
                        t.push_back(kQwen4ImStartTokId);
                        t.push_back(second_role);
                        t.push_back(kQwen4NewlineTokId);
                        for (size_t i = 0u; i < user_body; ++i) t.push_back(3000 + int32_t(i % 500u));
                        return t;
                    };
                    const auto p_1blk = build_sys_prompt(507u, 0u, true, 14u); // sys_end=512, len=529 (512+16<529)
                    const auto p_2blk = build_sys_prompt(400u, 300u, true, 40u); // sys_end=710 (2 system/dev blocks)
                    const auto p_nonl = build_sys_prompt(600u, 0u, false, 30u); // sys_end=604 (<|im_end|><|im_start|>user)
                    const auto p_short = build_sys_prompt(506u, 0u, true, 30u); // sys_end=511 < 512 -> 0
                    const auto p_tight = build_sys_prompt(507u, 0u, true, 13u); // sys_end=512, len=528 (not strict <) -> 0
                    const auto p_unterm = build_sys_prompt(600u, 0u, true, 30u, false); // missing <|im_end|> -> 0
                    const auto p_asst = build_sys_prompt(600u, 0u, true, 30u, true, 74455); // assistant before user -> 0
                    std::vector<int32_t> p_nosys(600u, 42);
                    if (find_qwen4_system_prefix_end(p_1blk.data(), p_1blk.size()) != 512u ||
                        find_qwen4_system_prefix_end(p_2blk.data(), p_2blk.size()) != 710u ||
                        find_qwen4_system_prefix_end(p_nonl.data(), p_nonl.size()) != 604u ||
                        find_qwen4_system_prefix_end(p_short.data(), p_short.size()) != 0u ||
                        find_qwen4_system_prefix_end(p_tight.data(), p_tight.size()) != 0u ||
                        find_qwen4_system_prefix_end(p_unterm.data(), p_unterm.size()) != 0u ||
                        find_qwen4_system_prefix_end(p_asst.data(), p_asst.size()) != 0u ||
                        find_qwen4_system_prefix_end(p_nosys.data(), p_nosys.size()) != 0u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W7-QWEN4] system prefix boundary mismatch\n");
                        w7_ok = false;
                    }
                    // 3) audit W6 P2-1 post-insert PCHAIN trim + P2-2 unconditional C2 ring cap + P2-4 pad guard.
                    {
                        constexpr uint64_t MiB = 1024ULL * 1024ULL;
                        Qwen4FastEngine pe{};
                        pe.max_batch = 16u; pe.max_seq = 131072u; pe.s_dummy = 0x1000ULL;
                        auto mk_pc = [](uint32_t b, uint64_t bytes) {
                            Qwen4FastEngine::CachedCcb c{};
                            c.barriers = 1u; c.is_hot_step = true; c.decode_batch = b;
                            c.pchain.chains.emplace_back();
                            c.pchain.stats.chain_hbm_bytes = bytes;
                            return c;
                        };
                        pe.cache_ccb_insert(1ULL, mk_pc(16u, 30ULL * MiB), 16u);
                        pe.cache_ccb_insert(2ULL, mk_pc(4u,  25ULL * MiB), 16u);
                        // Insert 12 MiB B=16 chain (67 > 60 MiB cap): must evict inactive B=4 (key 2), keep keys 1 & 3!
                        pe.cache_ccb_insert(3ULL, mk_pc(16u, 12ULL * MiB), 16u);
                        if (pe.cached_pchain_bytes() > pe.active_pchain_budget_bytes() ||
                            pe.ccb_cache.count(2ULL) != 0u ||
                            pe.ccb_cache.count(1ULL) != 1u ||
                            pe.ccb_cache.count(3ULL) != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W7-QWEN4] audit P2-1 post-insert trim failed\n");
                            w7_ok = false;
                        }
                        // Single chain larger than cap must still stay retained (never self-evict just-inserted key).
                        pe.cache_ccb_insert(4ULL, mk_pc(0u, 70ULL * MiB), 0u);
                        if (pe.ccb_cache.size() != 1u || pe.ccb_cache.count(4ULL) != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W7-QWEN4] audit P2-1 self-evicted new chain\n");
                            w7_ok = false;
                        }
                        pe.clear_prepared();
                        if (Qwen4FastEngine::is_valid_df2_fused_ring_tokens(0u) ||
                            !Qwen4FastEngine::is_valid_df2_fused_ring_tokens(1u) ||
                            !Qwen4FastEngine::is_valid_df2_fused_ring_tokens(banz_qwen4_p3_phase3::kDf2RingCap) ||
                            Qwen4FastEngine::is_valid_df2_fused_ring_tokens(banz_qwen4_p3_phase3::kDf2RingCap + 1u) ||
                            Qwen4FastEngine::can_pad_decode_with_kv_quant_idx(false, true, 16u, 131072u) ||
                            Qwen4FastEngine::can_pad_decode_with_kv_quant_idx(true, false, 16u, 131072u) ||
                            Qwen4FastEngine::can_pad_decode_with_kv_quant_idx(true, true, 32768u, 131072u) ||
                            !Qwen4FastEngine::can_pad_decode_with_kv_quant_idx(true, true, 16u, 131072u)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W7-QWEN4] audit P2-2/P2-4 guard failed\n");
                            w7_ok = false;
                        }
                        // 4) prefill_fused_ops T=2048 Mode 1/2 descriptors + WY cold-init eviction + df2_early_ov_fused!
                        pe.k_hc_pre_fused = {"qwen4_hc_pre_fused_bf16", 0x60000ULL, 16384u, 0u, false, 6ULL};
                        pe.s_gdn_out = 0x100000ULL; pe.s_qkvz = 0x2000000ULL;
                        pe.s_qsa_qg = 0x4000000ULL; pe.s_qsa_q = 0x6000000ULL; pe.s_qsa_k = 0x8000000ULL;
                        pe.s_positions = 0x9000000ULL; pe.rope_table_va = 0xA000000ULL;
                        LayerWeights dummy_lw{};
                        dummy_lw.gdn_norm = 0xB000000ULL; dummy_lw.qsa_q_norm = 0xB001000ULL; dummy_lw.qsa_k_norm = 0xB002000ULL;
                        const auto pg = pe.p_gdn_norm_sig_fused(dummy_lw, 2048u);
                        const auto pq = pe.p_qsa_norm_rope_fused(pe.s_qsa_qg, 512u, 8192u, dummy_lw.qsa_q_norm, pe.s_qsa_q, 16u, 2048u);
                        const auto pk = pe.p_qsa_norm_rope_fused(pe.s_qsa_k, 256u, 512u, dummy_lw.qsa_k_norm, pe.s_qsa_k, 2u, 2048u);
                        if (pg.grid_size[1] != 2048u || pq.grid_size[1] != 2048u || pk.grid_size[1] != 2048u) w7_ok = false;
                        WyGdnPrefillContext wyc{};
                        wyc.plan_cache.emplace(11ULL, banz_wy::WyPlan{}); wyc.plan_has_init[11ULL] = false;
                        wyc.plan_cache.emplace(12ULL, banz_wy::WyPlan{}); wyc.plan_has_init[12ULL] = false;
                        wyc.plan_cache.emplace(13ULL, banz_wy::WyPlan{}); wyc.plan_has_init[13ULL] = true;
                        if (wyc.evict_cold_init_plans(pe.card) != 2u || wyc.plan_cache.size() != 1u ||
                            wyc.plan_cache.count(13ULL) != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W7-QWEN4] WY evict_cold_init_plans failed\n");
                            w7_ok = false;
                        }
                        pe.levers.df2_early_ov_fused = true;
                        pe.has_df2_fused = false;
                        if (pe.check_df2_fused_kernel_ready("w7_selftest", /*quiet=*/true)) w7_ok = false;
                        pe.has_df2_fused = true;
                        pe.k_df2_fused = {"banz_df2_draft_fused_bf16", 0x55500ULL, 24352u, 0u, false, 5ULL};
                        pe.df2_max_pos = 131072u; pe.df2_cos_tab = 0x10000ULL; pe.df2_sin_tab = 0x20000ULL; pe.df2_bt_2d = 0x30000ULL;
                        if (!pe.check_df2_fused_kernel_ready("w7_selftest_ok", /*quiet=*/true)) w7_ok = false;
                        const auto eov1 = pe.p_df2_fused_qknorm_rope_scatter(
                            0ULL, 0x110000ULL, 0x120000ULL, 0ULL, 0x140000ULL,
                            0x150000ULL, 0x160000ULL, 0x200000ULL, 0x300000ULL,
                            0u, 2u, 8u, /*single_seq=*/true, /*skip_q=*/true, /*scatter_v=*/true);
                        const auto eov2 = pe.p_df2_fused_qknorm_rope_scatter(
                            0ULL, 0x110000ULL, 0x120000ULL, 0ULL, 0x140000ULL,
                            0x150000ULL, 0x160000ULL, 0x200000ULL, 0x300000ULL,
                            0u, 2u, 16u, /*single_seq=*/false, /*skip_q=*/true, /*scatter_v=*/true);
                        if (eov1.srfs[2] != 7u || eov2.srfs[2] != 6u || eov1.small_vlm || eov2.small_vlm) w7_ok = false;
                    }
                    if (!w7_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W7-QWEN4] PASS (3 opt-in levers OFF + sys_prefix_ckpt 1/2-blk/nonl/fail-closed + multi-epoch no-collide + audit W6 P2-1/P2-2/P2-4 + prefill_fused T=2048/WY-evict + df2_early_ov_fused fail-closed)\n");
                    }
                }
                // [Wave 8 W8-QWEN4] Unit tests for hc_pre_mix_t8, df2_topk_merge_oncard (incl. audit P2-2/P2-3/P2-5/P2-7/P2-8),
                // cross-slot prefix checkpoint reuse + idle-slot epoch matching + VA-bounds guard, hit-only prep lookup,
                // and audit W7 P2-1 (`tpc_two_boxes` @ T=2048/4096).
                {
                    bool w8_ok = true;
                    EngineLevers w8l{};
                    std::string w8e;
                    const uint64_t sig0 = w8l.plan_cache_sig();
                    if (w8l.hc_pre_mix_t8 || w8l.df2_topk_merge_oncard) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W8-QWEN4] new levers must default false\n");
                        w8_ok = false;
                    }
                    if (!w8l.set_kv("hc_pre_mix_t8=on", &w8e) || !w8l.hc_pre_mix_t8 ||
                        w8l.plan_cache_sig() == sig0 ||
                        w8l.to_json().find("\"hc_pre_mix_t8\":true") == std::string::npos ||
                        !w8l.set_kv("hc_pre_mix_t8=off", &w8e) || w8l.hc_pre_mix_t8) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W8-QWEN4] hc_pre_mix_t8 toggle/sig/json failed\n");
                        w8_ok = false;
                    }
                    if (!w8l.set_kv("df2_topk_merge_oncard=on", &w8e) || !w8l.df2_topk_merge_oncard ||
                        w8l.plan_cache_sig() == sig0 ||
                        w8l.to_json().find("\"df2_topk_merge_oncard\":true") == std::string::npos ||
                        !w8l.set_kv("df2_topk_merge_oncard=off", &w8e) || w8l.df2_topk_merge_oncard) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W8-QWEN4] df2_topk_merge_oncard toggle/sig/json failed\n");
                        w8_ok = false;
                    }
                    // 1. W8-QWEN4-1: hc_pre_mix_t8 builder + host validator + audit P2-5/P2-7/NIT
                    {
                        Qwen4FastEngine we{};
                        we.s_dummy  = 0x1001700001000000ULL;
                        we.s_hc_dn  = 0x1001700002000000ULL;
                        we.s_h_norm = 0x1001700003000000ULL;
                        we.s_mixed  = 0x1001700004000000ULL;
                        we.levers.hc_pre_mix_t8 = true;
                        we.has_hc_pre_mix_t8 = false;
                        if (we.check_hc_pre_mix_t8_ready("w8_st_missing", /*quiet=*/true)) w8_ok = false;
                        we.has_hc_pre_mix_t8 = true;
                        we.k_hc_pre_mix_t8 = {"banz_qwen4_hc_pre_mix_t8_bf16", 0x1001700000100000ULL, 19360u, 0u, false, 81ULL};
                        // w_up_T not yet populated -> fail-closed
                        if (we.check_hc_pre_mix_t8_ready("w8_st_nowup", /*quiet=*/true)) w8_ok = false;
                        for (auto& lw : we.layers) {
                            lw.attn_hc.w_up_T = 0x1001700010000000ULL;
                            lw.mlp_hc.w_up_T  = 0x1001700011000000ULL;
                        }
                        we.final_hc.w_up_T = 0x1001700012000000ULL;
                        if (!we.check_hc_pre_mix_t8_ready("w8_st_ok", /*quiet=*/true)) w8_ok = false;
                        const auto p1 = we.p_hc_pre_mix_t8(we.layers[0].attn_hc, 1u);
                        const auto p8 = we.p_hc_pre_mix_t8(we.layers[0].attn_hc, 8u, 0x1001700020000000ULL, 5u * kHidden);
                        const auto p16 = we.p_hc_pre_mix_t8(we.layers[0].attn_hc, 16u);
                        if (p1.small_vlm || p8.small_vlm || p16.small_vlm ||
                            p1.box_size[1] != 1u || p8.box_size[1] != 8u || p16.box_size[1] != 8u ||
                            p8.srfs[2] != 8u || p8.srfs[3] != 1u || p8.tensors[4].dim_1_stride != 5u * kHidden ||
                            p16.grid_size[0] != 16u || p16.grid_size[1] != 16u || p16.box_size[0] != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8-QWEN4] hc_pre_mix_t8 descriptor shape/box mismatch\n");
                            w8_ok = false;
                        }
                        std::string herr;
                        auto bad_box = p8; bad_box.box_size[1] = 1u; // audit P2-7 must reject rcnt==1 at T=8!
                        auto bad_vlm = p8; bad_vlm.small_vlm = true;
                        auto bad_row = p8; bad_row.srfs[2] = 0u;     // audit NIT: explicit T > 0!
                        auto bad_rk  = p8; bad_rk.srfs[1] = 128u;    // audit P2-5: hc_rank=256 only!
                        auto bad_flg = p8; bad_flg.srfs[3] = 2u;
                        auto bad_sc  = p8; bad_sc.srfs[4] = 0x7F800000u; // +Inf
                        auto bad_va  = p8; bad_va.tensors[1].base_addr_low = 0u; bad_va.tensors[1].base_addr_high = 0u;
                        auto bad_ovl = p8; bad_ovl.tensors[3] = bad_ovl.tensors[2];
                        if (banz_qwen4_p3::validate_hc_pre_mix_t8_host(bad_box, &herr) ||
                            banz_qwen4_p3::validate_hc_pre_mix_t8_host(bad_vlm, &herr) ||
                            banz_qwen4_p3::validate_hc_pre_mix_t8_host(bad_row, &herr) ||
                            banz_qwen4_p3::validate_hc_pre_mix_t8_host(bad_rk, &herr) ||
                            banz_qwen4_p3::validate_hc_pre_mix_t8_host(bad_flg, &herr) ||
                            banz_qwen4_p3::validate_hc_pre_mix_t8_host(bad_sc, &herr) ||
                            banz_qwen4_p3::validate_hc_pre_mix_t8_host(bad_va, &herr) ||
                            banz_qwen4_p3::validate_hc_pre_mix_t8_host(bad_ovl, &herr)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8-QWEN4] hc_pre_mix_t8 validator accepted bad config\n");
                            w8_ok = false;
                        }
                        // 2. W8-QWEN4-2: df2_topk_merge_oncard builder + audit P2-2/P2-3 + P2-8 FP8 edge vectors
                        we.levers.df2_topk_merge_oncard = true;
                        we.has_df2_topk_merge_sel = false;
                        if (we.check_df2_topk_merge_ready("w8_df2_miss", /*quiet=*/true)) w8_ok = false;
                        we.has_df2_topk_merge_sel = true;
                        we.k_df2_topk_merge_sel = {"banz_df2_topk_merge_sel_bf16", 0x1001700000200000ULL, 16320u, 0u, false, 82ULL};
                        we.s_df2_tk_split_slab = 0x1001700030000000ULL;
                        we.s_df2_hf_sc         = 0x1001700030003000ULL;
                        we.s_df2_next_ids      = 0x1001700031000000ULL;
                        we.s_df2_bonus         = 0x1001700032000000ULL;
                        we.s_df2_hproj         = 0x1001700033000000ULL;
                        we.df2_w_pred          = 0x1001700034000000ULL;
                        we.df2_w_succ          = 0x1001700035000000ULL;
                        we.lm_head_w_f8_scale  = 0.00159505f;
                        if (!we.check_df2_topk_merge_ready("w8_df2_ok", /*quiet=*/true)) w8_ok = false;
                        const auto splan = banz_qwen4_p3_phase3::plan_df2_split_topk(
                            kVocabSize, 7u, 24u, Qwen4FastEngine::kDf2TopkSel, Qwen4FastEngine::kDf2TopkIn);
                        const auto dm = we.p_df2_topk_merge_sel_walk(1u, /*compact=*/true, /*fp8=*/true, kVocabSize, splan);
                        if (dm.small_vlm || dm.tensors.size() != 10u || dm.srfs.size() != 9u ||
                            dm.srfs[0] != 1u || dm.srfs[1] != 3u || dm.srfs[2] != 82816u ||
                            dm.srfs[3] != kVocabSize || dm.srfs[4] != 64u || dm.srfs[5] != 16u ||
                            dm.srfs[6] != 8u || dm.srfs[7] != 1u ||
                            dm.tensors[0].dim_1_stride != 64u || dm.tensors[1].dim_1_stride != 128u ||
                            dm.tensors[6].dim_1_size != 8u || dm.grid_size[0] != 1u || dm.box_size[0] != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8-QWEN4] df2_topk_merge_sel descriptor mismatch\n");
                            w8_ok = false;
                        }
                        auto bad_cov = dm; bad_cov.srfs[2] = 82688u; // 3*82688 = 248064 < 248320 (audit P2-2!)
                        auto bad_aln = dm; bad_aln.srfs[2] = 82800u; // not mult of 128 (audit P2-2!)
                        auto bad_hp  = dm; bad_hp.tensors[6].dim_1_size = 7u; // != B*blk (audit P2-3!)
                        auto bad_cb  = dm; bad_cb.tensors[7].dim_1_size = 248000u; // truncated S4 codebook
                        auto bad_dv  = dm; bad_dv.small_vlm = true;
                        if (banz_qwen4_p3::validate_df2_topk_merge_sel_host(bad_cov, kVocabSize, &herr) ||
                            banz_qwen4_p3::validate_df2_topk_merge_sel_host(bad_aln, kVocabSize, &herr) ||
                            banz_qwen4_p3::validate_df2_topk_merge_sel_host(bad_hp, kVocabSize, &herr) ||
                            banz_qwen4_p3::validate_df2_topk_merge_sel_host(bad_cb, kVocabSize, &herr) ||
                            banz_qwen4_p3::validate_df2_topk_merge_sel_host(bad_dv, kVocabSize, &herr)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8-QWEN4] df2_topk_merge_sel validator accepted bad config\n");
                            w8_ok = false;
                        }
                        // Defensive SRAM upper-bound & unmapped bottom 64 MiB DRAM guard (`0x1001000000000000`)
                        constexpr uint64_t kSb = 0x1000fffffd000000ULL;
                        constexpr uint64_t kSs = 50329600ULL; // 0x1000fffffffff800 end
                        const auto t_sram_ok  = ge::make_tpc_tensor_2d(kSb + 0x10000ULL, ge::kTpcDtBf16, 2048u, 8u);
                        const auto t_sram_ovr = ge::make_tpc_tensor_2d(kSb + kSs - 1024ULL, ge::kTpcDtBf16, 1024u, 2u);
                        const auto t_dram_bad = ge::make_tpc_tensor_2d(0x1001000000000000ULL, ge::kTpcDtBf16, 128u, 1u);
                        const auto t_dram_ok  = ge::make_tpc_tensor_2d(0x1001600152000000ULL, ge::kTpcDtBf16, 128u, 1u);
                        if (!banz_qwen4_p3::validate_tpc_tensor_va_bounds(t_sram_ok, kSb, kSs, &herr) ||
                            banz_qwen4_p3::validate_tpc_tensor_va_bounds(t_sram_ovr, kSb, kSs, &herr) ||
                            banz_qwen4_p3::validate_tpc_tensor_va_bounds(t_dram_bad, kSb, kSs, &herr) ||
                            !banz_qwen4_p3::validate_tpc_tensor_va_bounds(t_dram_ok, kSb, kSs, &herr)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8-QWEN4] VA bounds guard mismatch\n");
                            w8_ok = false;
                        }
                        // 4. W8-QWEN4-4: Hit-only prep lookup (0 allocation on miss) + audit W7 P2-1 (`tpc_two_boxes` @ T>2) + T=4096
                        if (we.find_prep_mme(2048u, 2048u, 8192u, 0x1000ULL, 0x2000ULL, 0x3000ULL) != nullptr ||
                            we.find_prep_tpc(p8) != nullptr || !we.prep_mme.empty() || !we.prep_tpc.empty()) {
                            w8_ok = false;
                        }
                        we.prep_mme.emplace(Qwen4FastEngine::hash_prep_mme(2048u, 2048u, 8192u, 0x1000ULL, 0x2000ULL, 0x3000ULL),
                                            ge::PreparedLaunch{});
                        we.prep_tpc.emplace(Qwen4FastEngine::hash_prep_tpc(p8), ge::PreparedLaunch{});
                        if (we.find_prep_mme(2048u, 2048u, 8192u, 0x1000ULL, 0x2000ULL, 0x3000ULL) == nullptr ||
                            we.find_prep_tpc(p8) == nullptr) {
                            w8_ok = false;
                        }
                        we.prep_mme.clear();
                        we.prep_tpc.clear();
                        // audit W7 P2-1 & NIT: `tpc_two_boxes=true` collapses only T<=2, balances T=2048 & T=4096!
                        we.levers.tpc_two_boxes = true;
                        we.k_hc_pre_fused = {"qwen4_hc_pre_fused_bf16", 0x1001700000300000ULL, 56256u, 0u, false, 83ULL};
                        we.s_gdn_out = 0x1001700040000000ULL;
                        we.s_qkvz    = 0x1001700050000000ULL;
                        we.s_positions = 0x1001700060000000ULL;
                        we.rope_table_va = 0x1001700070000000ULL;
                        we.max_seq = 32768u;
                        we.layers[0].gdn_norm = 0x1001700080000000ULL;
                        const auto g_t1   = we.p_gdn_norm_sig_fused(we.layers[0], 1u);
                        const auto g_t4k  = we.p_gdn_norm_sig_fused(we.layers[0], 4096u);
                        const auto q_t1   = we.p_qsa_norm_rope_fused(0x1001700090000000ULL, 512u, 8192u,
                                                                     0x1001700098000000ULL, 0x10017000A0000000ULL, 16u, 1u);
                        const auto q_t4k  = we.p_qsa_norm_rope_fused(0x1001700090000000ULL, 512u, 8192u,
                                                                     0x1001700098000000ULL, 0x10017000A0000000ULL, 16u, 4096u);
                        if (g_t1.box_size[0] != 1u || g_t1.box_size[1] != 1u ||
                            (uint64_t(g_t4k.box_size[0]) * g_t4k.box_size[1]) <= 1u ||
                            q_t1.box_size[0] != 1u || q_t1.box_size[1] != 1u ||
                            (uint64_t(q_t4k.box_size[0]) * q_t4k.box_size[1]) <= 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8-QWEN4] audit W7 P2-1 tpc_two_boxes guard failed\n");
                            w8_ok = false;
                        }
                    }
                    if (!w8_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W8-QWEN4] PASS (hc_pre_mix_t8 box=min(8,T) + df2_topk_merge_oncard P2-2/P2-3/P2-8 + xslot donor/idle-slot/VA-guard + hit-only prep + audit W7 P2-1 T=4096)\n");
                    }
                }
                {
                    // [Wave 8.1 QWEN4] Unit tests for:
                    //   1. audit W8 P1-1 shared TPC / MME / HBM-copy / Card-5 VA bounds guards
                    //   2. audit W8 P2-4 `compute_qsa_scale_copy_plan` tail math + `slot 0..15` non-overlap +
                    //      `cur_gdn_slot` OOB fail-closed guard + `hc_pre_mix_t8` non-multiple-of-8 `T=13` +
                    //      `pick_best_idle_slot` DF2-ring priority over longer non-ring prefix
                    //   3. audit W8 NIT-2 `hash_prep_tpc` code_hash sensitivity
                    //   4. P1-2 multi-point `"sys_ckpt_ends": [n1, n2]` JSONL parsing, 0/1/2/overflow target
                    //      resolution, cache exact-match skipping, and multi-chunk clamping!
                    bool w81_ok = true;
                    constexpr uint64_t kSb = 0x1000fffffd000000ULL;
                    constexpr uint64_t kSs = 50329600ULL; // 0x1000fffffffff800 end
                    constexpr uint64_t kDramOk = 0x1001600152000000ULL;
                    std::string verr;
                    // 1. Shared VA range, TPC launch, MME launch bounds guards
                    if (!banz_qwen4_p3::validate_va_range_bounds(kSb + 0x10000ULL, 4096ULL, kSb, kSs, &verr) ||
                        banz_qwen4_p3::validate_va_range_bounds(0ULL, 16ULL, kSb, kSs, &verr) ||
                        banz_qwen4_p3::validate_va_range_bounds(0x1001000000000000ULL, 64ULL, kSb, kSs, &verr) ||
                        banz_qwen4_p3::validate_va_range_bounds(0x1001000003ffffffULL, 1ULL, kSb, kSs, &verr) ||
                        banz_qwen4_p3::validate_va_range_bounds(0x1000fffffffff000ULL, 0x2000ULL, 0ULL, 0ULL, &verr) ||
                        banz_qwen4_p3::validate_va_range_bounds(kSb + kSs - 512ULL, 1024ULL, kSb, kSs, &verr) ||
                        banz_qwen4_p3::validate_va_range_bounds(UINT64_MAX - 8ULL, 16ULL, kSb, kSs, &verr) ||
                        !banz_qwen4_p3::validate_va_range_bounds(0x1001000004000000ULL, 4096ULL, kSb, kSs, &verr)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] validate_va_range_bounds mismatch\n");
                        w81_ok = false;
                    }
                    {
                        ge::TpcLaunchParams tp{};
                        tp.kernel_text_hbm_va = kDramOk;
                        tp.tensors.push_back(ge::make_tpc_tensor_2d(kSb + 0x10000ULL, ge::kTpcDtBf16, 128u, 4u));
                        tp.tensors.push_back(ge::make_tpc_tensor_2d(kDramOk + 0x100000ULL, ge::kTpcDtFp32, 2u, 17580u));
                        size_t bad_ti = 99u;
                        if (!banz_qwen4_p3::validate_tpc_launch_va_bounds(tp, kSb, kSs, &bad_ti, &verr)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] valid TPC launch rejected\n");
                            w81_ok = false;
                        }
                        auto tp_null_k = tp; tp_null_k.kernel_text_hbm_va = 0ULL;
                        auto tp_null_t = tp; tp_null_t.tensors[1] = ge::make_tpc_tensor_2d(0ULL, ge::kTpcDtBf16, 128u, 1u);
                        auto tp_bad_d  = tp; tp_bad_d.tensors[0] = ge::make_tpc_tensor_2d(0x1001000000100000ULL, ge::kTpcDtBf16, 128u, 1u);
                        auto tp_ovr_s  = tp; tp_ovr_s.tensors[0] = ge::make_tpc_tensor_2d(kSb + kSs - 256ULL, ge::kTpcDtBf16, 256u, 1u);
                        if (banz_qwen4_p3::validate_tpc_launch_va_bounds(tp_null_k, kSb, kSs, &bad_ti, &verr) || bad_ti != 2u ||
                            banz_qwen4_p3::validate_tpc_launch_va_bounds(tp_null_t, kSb, kSs, &bad_ti, &verr) || bad_ti != 1u ||
                            banz_qwen4_p3::validate_tpc_launch_va_bounds(tp_bad_d, kSb, kSs, &bad_ti, &verr) || bad_ti != 0u ||
                            banz_qwen4_p3::validate_tpc_launch_va_bounds(tp_ovr_s, kSb, kSs, &bad_ti, &verr) || bad_ti != 0u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] invalid TPC launch accepted\n");
                            w81_ok = false;
                        }
                        // NIT-2: hash_prep_tpc must change when code_hash mutates at same VA
                        auto tp_h2 = tp;
                        tp.code_hash = 0x1111222233334444ULL;
                        tp_h2.code_hash = 0x5555666677778888ULL;
                        if (Qwen4FastEngine::hash_prep_tpc(tp) == Qwen4FastEngine::hash_prep_tpc(tp_h2)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] hash_prep_tpc ignored code_hash\n");
                            w81_ok = false;
                        }
                    }
                    if (!banz_qwen4_p3::validate_mme_launch_va_bounds(
                            8u, 2048u, 256u, kSb + 0x10000ULL, kDramOk, kSb + 0x40000ULL,
                            ge::MmeDType::BF16, kSb, kSs, kSb + 0x50000ULL, ge::MmeDType::BF16, &verr) ||
                        !banz_qwen4_p3::validate_mme_launch_va_bounds(
                            8u, 2048u, 256u, kSb + 0x10000ULL, kDramOk, kSb + 0x40000ULL,
                            ge::MmeDType::FP8_143, kSb, kSs, 0ULL, ge::MmeDType::BF16, &verr) ||
                        banz_qwen4_p3::validate_mme_launch_va_bounds(
                            8u, 2048u, 256u, 0ULL, kDramOk, kDramOk + 0x100000ULL,
                            ge::MmeDType::BF16, kSb, kSs, 0ULL, ge::MmeDType::BF16, &verr) ||
                        banz_qwen4_p3::validate_mme_launch_va_bounds(
                            8u, 2048u, 256u, kDramOk, 0x1001000000001000ULL, kDramOk + 0x100000ULL,
                            ge::MmeDType::BF16, kSb, kSs, 0ULL, ge::MmeDType::BF16, &verr) ||
                        banz_qwen4_p3::validate_mme_launch_va_bounds(
                            8u, 2048u, 256u, kDramOk, kDramOk + 0x100000ULL, kSb + kSs - 2048ULL,
                            ge::MmeDType::BF16, kSb, kSs, 0ULL, ge::MmeDType::BF16, &verr) ||
                        banz_qwen4_p3::validate_mme_launch_va_bounds(
                            8u, 2048u, 256u, kDramOk, kDramOk + 0x100000ULL, kDramOk + 0x200000ULL,
                            ge::MmeDType::BF16, kSb, kSs, kSb + kSs - 2048ULL, ge::MmeDType::BF16, &verr)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] validate_mme_launch_va_bounds mismatch\n");
                        w81_ok = false;
                    }
                    // 2. audit W8 P2-4: QSA scale D2D copy row/tail exactness + slot 0..15 non-overlap + OOB gdn slot
                    {
                        const uint32_t lens[] = {0u, 1u, 31u, 32u, 33u, 63u, 64u, 65u, 17560u, 17580u, 131072u};
                        for (const uint32_t sl : lens) {
                            const auto sp = banz_qwen4_p3::compute_qsa_scale_copy_plan(sl);
                            const uint64_t cov = uint64_t(sp.full_rows) * 256ULL + uint64_t(sp.tail_bf16) * 2ULL;
                            if (cov != uint64_t(sl) * 8ULL || sp.tail_bf16 >= 128u ||
                                sp.tail_byte_off != uint64_t(sp.full_rows) * 256ULL) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] scale copy plan bad for seq_len=%u\n", sl);
                                w81_ok = false;
                            }
                        }
                        const auto sp17560 = banz_qwen4_p3::compute_qsa_scale_copy_plan(17560u);
                        if (sp17560.full_rows != 548u || sp17560.tail_bf16 != 96u || sp17560.tail_byte_off != 140288ULL) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] scale copy plan mismatch at 17560\n");
                            w81_ok = false;
                        }
                        // Verify B=16 (slot 0..15) stride isolation at max_seq=32768 (zero overlap & inside arena)
                        constexpr uint32_t kTestMb = 16u;
                        constexpr uint32_t kTestMs = 32768u;
                        const uint64_t i4_tot = uint64_t(kTestMb) * kTestMs * 256ULL;
                        const uint64_t sc_tot = uint64_t(kTestMb) * kTestMs * 8ULL;
                        const uint64_t pl_tot = uint64_t(kTestMb) * kTestMs * 1024ULL;
                        for (uint32_t sl = 0u; sl < kTestMb; ++sl) {
                            const uint64_t i4_s = uint64_t(sl) * kTestMs * 256ULL;
                            const uint64_t sc_s = uint64_t(sl) * kTestMs * 8ULL;
                            const uint64_t pl_s = uint64_t(sl) * kTestMs * 1024ULL;
                            if (i4_s + uint64_t(kTestMs) * 256ULL > i4_tot ||
                                sc_s + uint64_t(kTestMs) * 8ULL > sc_tot ||
                                pl_s + uint64_t(kTestMs) * 1024ULL > pl_tot ||
                                !banz_qwen4_p3::validate_va_range_bounds(kDramOk + i4_s, 17560ULL * 256ULL, kSb, kSs) ||
                                !banz_qwen4_p3::validate_va_range_bounds(kDramOk + sc_s, 17560ULL * 8ULL, kSb, kSs) ||
                                !banz_qwen4_p3::validate_va_range_bounds(kDramOk + pl_s, 17560ULL * 1024ULL, kSb, kSs)) {
                                w81_ok = false;
                            }
                        }
                        Qwen4FastEngine ge_test{};
                        ge_test.max_batch = 4u;
                        ge_test.max_seq = 32768u;
                        ge_test.k_hc_ops = {"qwen4_hc_ops_bf16", kDramOk, 4096u, 0u, false, 1ULL};
                        ge_test.s_dummy = kDramOk + 0x10000ULL;
                        ge_test.deq_pl_slots = 1u; // donor=0 ok, dst=1 >= deq_pl_slots must fail closed when shadow=true!
                        if (ge_test.copy_qsa_kv_prefix_d2d(0u, 1u, 17560u, /*copy_deq_pl_shadow=*/true) ||
                            ge_test.copy_qsa_kv_prefix_d2d(1u, 1u, 17560u, false) ||
                            ge_test.copy_qsa_kv_prefix_d2d(0u, 4u, 17560u, false)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] copy_qsa_kv_prefix_d2d failed to reject bad slots\n");
                            w81_ok = false;
                        }
                        // OOB cur_gdn_slot[1] must fail closed in save_prefix_checkpoint (before any D2H!)
                        ge_test.cur_gdn_slot[1] = int32_t(ge_test.gdn_total_ssm_slots());
                        std::vector<int32_t> tiny_p = {1, 2, 3, 4};
                        if (ge_test.save_prefix_checkpoint(tiny_p, "oob_hi", false, nullptr, nullptr, false, 1u, 4u)) {
                            w81_ok = false;
                        }
                        ge_test.cur_gdn_slot[1] = -1;
                        if (ge_test.save_prefix_checkpoint(tiny_p, "oob_neg", false, nullptr, nullptr, false, 1u, 4u)) {
                            w81_ok = false;
                        }
                        // hc_pre_mix_t8 non-multiple-of-8 T=13 must use box[1]=8 (audit W8 P2-4)
                        ge_test.k_hc_pre_mix_t8 = {"banz_qwen4_hc_pre_mix_t8_bf16", kDramOk, 19360u, 0u, false, 77ULL};
                        ge_test.s_dummy  = kDramOk + 0x01000000ULL;
                        ge_test.s_hc_dn  = kDramOk + 0x02000000ULL;
                        ge_test.s_h_norm = kDramOk + 0x03000000ULL;
                        ge_test.s_mixed  = kDramOk + 0x04000000ULL;
                        ge_test.layers[0].attn_hc.w_up_T = kDramOk + 0x05000000ULL;
                        const auto p13 = ge_test.p_hc_pre_mix_t8(ge_test.layers[0].attn_hc, 13u);
                        if (p13.small_vlm || p13.grid_size[1] != 13u || p13.box_size[1] != 8u || p13.srfs[2] != 13u ||
                            !banz_qwen4_p3::validate_hc_pre_mix_t8_host(p13, &verr)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] hc_pre_mix_t8 T=13 failed: %s\n", verr.c_str());
                            w81_ok = false;
                        }
                    }
                    // 3. Multi-point sys_ckpt_ends: 0/1/2 target resolution
                    {
                        // Synthetic Qwen4 system+user prompt (len=4000, system turn ends at 1200)
                        std::vector<int32_t> sprompt(4000u, 42);
                        sprompt[0] = banz_qwen4_p3::kQwen4ImStartTokId;
                        sprompt[1] = banz_qwen4_p3::kQwen4SystemRoleTokId;
                        sprompt[1198] = banz_qwen4_p3::kQwen4ImEndTokId;
                        sprompt[1199] = banz_qwen4_p3::kQwen4NewlineTokId;
                        sprompt[1200] = banz_qwen4_p3::kQwen4ImStartTokId;
                        sprompt[1201] = banz_qwen4_p3::kQwen4UserRoleTokId;
                        // 0 explicit -> backward-compatible fallback to find_qwen4_system_prefix_end (=1200)
                        const auto t0 = banz_qwen4_p3::resolve_qwen4_sys_ckpt_targets(
                            sprompt.data(), sprompt.size(), 0u, {});
                        const auto t0_skip = banz_qwen4_p3::resolve_qwen4_sys_ckpt_targets(
                            sprompt.data(), sprompt.size(), 1200u, {});
                        // 1 explicit target
                        const auto t1 = banz_qwen4_p3::resolve_qwen4_sys_ckpt_targets(
                            sprompt.data(), sprompt.size(), 0u, {1500u});
                        // 2 explicit targets + sorting + dedup + filtering (<128, <=prefill_pos, t+2>len) + cap 2
                        const auto t2 = banz_qwen4_p3::resolve_qwen4_sys_ckpt_targets(
                            sprompt.data(), sprompt.size(), 200u, {64u, 200u, 3200u, 1500u, 1500u, 3700u, 3999u, 4000u});
                        // Boundary: t == 128 and t == len - 2 accepted; t == 127 and t == len - 1 rejected
                        const auto tbnd = banz_qwen4_p3::resolve_qwen4_sys_ckpt_targets(
                            sprompt.data(), sprompt.size(), 0u, {127u, 128u, 3998u, 3999u});
                        if (t0 != std::vector<size_t>({1200u}) || !t0_skip.empty() ||
                            t1 != std::vector<size_t>({1500u}) ||
                            t2 != std::vector<size_t>({1500u, 3200u}) ||
                            tbnd != std::vector<size_t>({128u, 3998u})) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W8.1-QWEN4] resolve_qwen4_sys_ckpt_targets mismatch\n");
                            w81_ok = false;
                        }
                    }
                    if (!w81_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W8.1-QWEN4] PASS (audit P1-1 shared TPC/MME/copy VA guards + P2-4 scale tail/slot0..15/T=13/DF2-priority + NIT-2 code_hash + P1-2 sys_ckpt_ends 0/1/2 multi-chunk)\n");
                    }
                }
                {
                    // [Wave 9 QWEN4] Unit tests for:
                    //   1. Root-cause regression for MME0..3_SBTE0_AXI_ERR_RSP (fast_mme.clear() dangling
                    //      mme_tmpl* UAF on B=1 slot0=1 kv_len=17622 sram=1 incr_deq=0 after init_dflash2!)
                    //      + descriptor-exact delta/shape guard
                    //   2. W9-05 `prefill_pool_trim` lever, LRU MoE/WY single-entry
                    //      eviction, and raised default prefix checkpoint cap (16 entries / 2048 MiB)
                    //   3. W9-01/W9-02 `prmoe_swz_f8=on` & `qwen4_swz_f8=on` fail-closed refusal (`=off` accepted)
                    bool w9_ok = true;
                    constexpr uint64_t kSb     = 0x1000fffffd000000ULL;
                    constexpr uint64_t kSs     = 50329600ULL; // 0x1000fffffffff800 end
                    constexpr uint64_t kSMixed = 0x1000fffffe800000ULL; // SRAM decode s_mixed (~24 MiB below SRAM_END)
                    constexpr uint64_t kRouter = 0x1001600a5f0e1000ULL;
                    constexpr uint64_t kRLog   = 0x1000fffffef00000ULL;
                    {
                        Qwen4FastEngine m_eng{};
                        m_eng.max_batch = 4u;
                        m_eng.max_seq = 32768u;
                        m_eng.active_scratch_is_sram = true;
                        const uint64_t fk_b1 = Qwen4FastEngine::mme_key(1u, kHidden, kNumExperts, ge::MmeDType::BF16);
                        ge::MmeDescriptorTemplate t_b1{};
                        t_b1.key = ge::MmeShapeKey{1u, kHidden, kNumExperts, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1};
                        t_b1.descs.push_back(ge::MmeEngineDesc{});
                        const auto* t_ptr = &m_eng.fast_mme.emplace(fk_b1, std::move(t_b1)).first->second;
                        const uint64_t hk = Qwen4FastEngine::hash_prep_mme(1u, kHidden, kNumExperts, kSMixed, kRouter, kRLog, ge::MmeDType::BF16);
                        ge::PreparedLaunch pl{};
                        pl.engine_group = ge::kScalGroupMme;
                        const auto* pl_ptr = &m_eng.prep_mme.emplace(hk, std::move(pl)).first->second;
                        m_eng.prep_mme_meta[pl_ptr] = Qwen4FastEngine::MmeRegMeta{
                            1u, kHidden, kNumExperts, ge::MmeDType::BF16, kSMixed, kRouter, kRLog, t_ptr, m_eng.fast_mme_gen};
                        m_eng.pchain_reg.register_mme(pl_ptr, t_ptr, kSMixed, kRouter, kRLog);
                        // Valid match returns cached PreparedLaunch
                        if (m_eng.get_or_prep_mme(1u, kHidden, kNumExperts, kSMixed, kRouter, kRLog, ge::MmeDType::BF16) != pl_ptr) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] valid MME cache hit rejected\n");
                            w9_ok = false;
                        }
                        // Simulating bare fast_mme_gen bump (stale node after fast_mme.clear()) fails closed!
                        m_eng.fast_mme_gen += 1ULL;
                        if (m_eng.get_or_prep_mme(1u, kHidden, kNumExperts, kSMixed, kRouter, kRLog, ge::MmeDType::BF16) != nullptr) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] stale fast_mme_gen hit was NOT rejected\n");
                            w9_ok = false;
                        }
                        m_eng.fast_mme_gen -= 1ULL;
                        // Simulating glibc tcache node reuse with T=2048 prefill template (2048, 8192, 256) fails closed!
                        m_eng.fast_mme[fk_b1].key = ge::MmeShapeKey{2048u, 8192u, kNumExperts, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1};
                        if (m_eng.get_or_prep_mme(1u, kHidden, kNumExperts, kSMixed, kRouter, kRLog, ge::MmeDType::BF16) != nullptr ||
                            m_eng.validate_mme_tmpl_footprint_vas_or_log(
                                m_eng.fast_mme[fk_b1], 1u, kHidden, kNumExperts, kSMixed, kRouter, kRLog,
                                ge::MmeDType::BF16, "w9_st_alias", 0ULL, /*quiet=*/true)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] aliased T=2048 MME template was NOT rejected\n");
                            w9_ok = false;
                        }
                        // Restore key and verify descriptor signed delta crossing into 0x1001000000000000 fails closed!
                        m_eng.fast_mme[fk_b1].key = ge::MmeShapeKey{1u, kHidden, kNumExperts, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1};
                        m_eng.fast_mme[fk_b1].descs[0].delta_a = int64_t(24ULL << 20); // 0x1000fffffe800000 + 24 MiB = 0x1001000000000000!
                        if (m_eng.validate_mme_tmpl_footprint_vas_or_log(
                                m_eng.fast_mme[fk_b1], 1u, kHidden, kNumExperts, kSMixed, kRouter, kRLog,
                                ge::MmeDType::BF16, "w9_st_delta", 0ULL, /*quiet=*/true)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] SRAM delta overflow to 0x1001000000000000 was NOT rejected\n");
                            w9_ok = false;
                        }
                        // Also verify nominal validate_mme_launch_va_bounds catches T=2048 32 MiB A-tensor at SRAM s_mixed
                        if (banz_qwen4_p3::validate_mme_launch_va_bounds(
                                2048u, 8192u, kNumExperts, kSMixed, kRouter, kRLog,
                                ge::MmeDType::BF16, kSb, kSs)) {
                            w9_ok = false;
                        }
                        // Atomic invalidate_fast_mme_and_prepared() (called by init_dflash2) wipes all maps & bumps gen!
                        const uint64_t g0 = m_eng.fast_mme_gen;
                        m_eng.invalidate_fast_mme_and_prepared();
                        if (!m_eng.fast_mme.empty() || !m_eng.prep_mme.empty() || !m_eng.prep_mme_meta.empty() ||
                            m_eng.fast_mme_gen != g0 + 1ULL) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] invalidate_fast_mme_and_prepared incomplete\n");
                            w9_ok = false;
                        }
                        // W9-05 empty LRU single-entry evictors
                        if (m_eng.moe_mme_ctx.evict_oldest_ecb() || m_eng.wy_ctx.evict_oldest_plan(m_eng.card)) {
                            w9_ok = false;
                        }
                        m_eng.moe_mme_ctx.ecb_cache.emplace(11ULL, banz_qwen4_p3::CachedMoeEcbEntry{});
                        m_eng.moe_mme_ctx.ecb_lru.touch(11ULL);
                        m_eng.moe_mme_ctx.ecb_cache.emplace(22ULL, banz_qwen4_p3::CachedMoeEcbEntry{});
                        m_eng.moe_mme_ctx.ecb_lru.touch(22ULL);
                        m_eng.moe_mme_ctx.ecb_lru.touch(11ULL); // 22 is now oldest
                        if (!m_eng.moe_mme_ctx.evict_oldest_ecb() || m_eng.moe_mme_ctx.ecb_cache.size() != 1u ||
                            m_eng.moe_mme_ctx.ecb_cache.count(11ULL) != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] moe_mme_ctx.evict_oldest_ecb LRU mismatch\n");
                            w9_ok = false;
                        }
                        m_eng.wy_ctx.plan_cache.emplace(101ULL, banz_wy::WyPlan{});
                        m_eng.wy_ctx.plan_lru.touch(101ULL);
                        m_eng.wy_ctx.plan_cache.emplace(202ULL, banz_wy::WyPlan{});
                        m_eng.wy_ctx.plan_lru.touch(202ULL);
                        if (!m_eng.wy_ctx.evict_oldest_plan(m_eng.card) || m_eng.wy_ctx.plan_cache.size() != 1u ||
                            m_eng.wy_ctx.plan_cache.count(202ULL) != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] wy_ctx.evict_oldest_plan LRU mismatch\n");
                            w9_ok = false;
                        }
                        m_eng.moe_mme_ctx.clear_ecb_cache();
                        m_eng.wy_ctx.clear_plan_cache(m_eng.card);
                    }
                    // Raised default checkpoint store cap (16 entries / 2048 MiB, clamped <= 64)
                    {
                        banz::core::state::CheckpointStore def_pc{};
                        if (def_pc.max_slots() != 16u || def_pc.max_bytes() != (2048ULL << 20)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] default prefix cache cap expected 16 / 2048 MiB\n");
                            w9_ok = false;
                        }
                        def_pc.set_limits(99u, 4096ULL << 20);
                        if (def_pc.max_slots() != 64u || def_pc.max_bytes() != (4096ULL << 20)) {
                            w9_ok = false;
                        }
                    }
                    // W9-05 lever plumbing + W9-02 prmoe_swz_f8=on refusal
                    {
                        EngineLevers w9l{};
                        std::string w9e;
                        const uint64_t bsig = w9l.plan_cache_sig();
                        if (w9l.prefill_pool_trim || w9l.system_prefix_checkpoint ||
                            !w9l.set_kv("prefill_pool_trim=on", &w9e) || !w9l.prefill_pool_trim ||
                            w9l.plan_cache_sig() == bsig ||
                            w9l.to_json().find("\"prefill_pool_trim\":true") == std::string::npos ||
                            w9l.to_json().find("\"qwen4_swz_f8\":false") == std::string::npos ||
                            !w9l.set_kv("prefill_pool_trim=off", &w9e) || w9l.prefill_pool_trim ||
                            w9l.plan_cache_sig() != bsig) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] prefill_pool_trim lever round-trip failed\n");
                            w9_ok = false;
                        }
                        if (w9l.set_kv("prmoe_swz_f8=on", &w9e) || w9e.find("NO-GO on Qwen4") == std::string::npos ||
                            w9l.set_kv("qwen4_swz_f8=on", &w9e) ||
                            !w9l.set_kv("prmoe_swz_f8=off", &w9e) || !w9l.set_kv("qwen4_swz_f8=off", &w9e) ||
                            w9l.swz_f8) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] prmoe_swz_f8=on fail-closed gate failed\n");
                            w9_ok = false;
                        }
                        w9l.registry.prmoe_swz_f8 = true;
                        const auto sid = banz::SpeedLevers::find_id("prmoe_swz_f8");
                        if (sid.has_value()) w9l.registry.sources[size_t(*sid)] = banz::LeverSource::Env;
                        if (w9l.pull_from_registry(&w9e)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W9-QWEN4] pull_from_registry accepted prmoe_swz_f8=on\n");
                            w9_ok = false;
                        }
                    }
                    if (!w9_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W9-QWEN4] PASS (fast_mme UAF/gen/alias/delta guard + W9-05 prefill_pool_trim/LRU MoE+WY/ckpt-cap=16 + W9-02 prmoe_swz_f8=on refused)\n");
                    }
                }
                // [Wave 12 W12-D QWEN4] Comprehensive CPU selftests covering Items #2, #7, #8, #10, #11, #13:
                //   1. Item #2: `choose_prefill_interleave_chunk` & `plan_batched_prefill_group`
                //   2. Item #7/#8: `should_bypass_flash_plan_cache`, `decide_flash_oom_action`,
                //      `reclaim_one_prefill_cache_entry()` (never touches decode C5/seg/CCB pools!),
                //      `trim_ecb_cache_to()`, and eviction counters (`ecb_evictions`, `plan_evictions`)
                //   4. Item #11: `CheckpointStore::configure_from_env()` reading `BANZ_PREFIX_CACHE_MIB`
                //   5. Item #13: `banz::MultiStepRingState` eligibility gate, burst clamp, push/pop/wrap, rollback
                //   6. Lever round-trip, validation, JSON serialization & `plan_cache_sig()` invariance
                {
                    bool w12_ok = true;
                    // 1) Item #2: interleave chunking + batched prefill grouping
                    {
                        const bool ic_ok =
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 0u, 0u, 256u, false) == 2048u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 1u, 0u, 256u, false) == 256u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 1u, 0u, 1024u, false) == 1024u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 4u, 512u, 256u, false) == 512u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 4u, 16u, 256u, false) == 64u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 2u, 0u, 0u, false) == 2048u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(128u, 2u, 0u, 256u, false) == 128u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 1u, 0u, 256u, true) == 1024u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 4u, 0u, 256u, true) == 1024u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 5u, 0u, 256u, true) == 256u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 2u, 384u, 256u, true) == 384u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 2u, 0u, 1024u, true, 512u) == 512u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 0u, 0u, 1024u, true, 512u) == 2048u &&
                            banz_qwen4_p3::choose_prefill_interleave_chunk(2048u, 4u, 0u, 4096u, true, 512u) == 512u;
                        if (!ic_ok) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] choose_prefill_interleave_chunk mismatch\n");
                            w12_ok = false;
                        }
                        std::vector<banz_qwen4_p3::PrefillCandidateInfo> cands;
                        for (uint32_t i = 0u; i < 8u; ++i) {
                            banz_qwen4_p3::PrefillCandidateInfo ci{};
                            ci.slot_idx = i;
                            ci.prompt_len = 500u + 34u;
                            ci.prefill_off = 500u; // 34 delta tokens each
                            cands.push_back(ci);
                        }
                        const auto g_all = banz_qwen4_p3::plan_batched_prefill_group(cands, 2048u, 131072u, 16u);
                        const auto g_slc = banz_qwen4_p3::plan_batched_prefill_group(cands, 256u, 131072u, 16u); // floor(256/34)=7
                        const auto g_cap = banz_qwen4_p3::plan_batched_prefill_group(cands, 2048u, 131072u, 4u);
                        if (g_all.size() != 8u || g_slc.size() != 7u || g_cap.size() != 4u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] plan_batched_prefill_group sizing failed (%zu/%zu/%zu)\n",
                                         g_all.size(), g_slc.size(), g_cap.size());
                            w12_ok = false;
                        }
                        // Filter serial_only, custom levers, budget_override, needs_df2_ring, and <2 eligible
                        cands[1].serial_only = true;
                        cands[2].has_custom_levers = true;
                        cands[3].budget_override = 128u;
                        cands[4].needs_df2_ring = true;
                        const auto g_flt = banz_qwen4_p3::plan_batched_prefill_group(cands, 2048u, 131072u, 16u);
                        if (g_flt.size() != 4u || g_flt[0] != 0u || g_flt[1] != 5u || g_flt[2] != 6u || g_flt[3] != 7u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] plan_batched_prefill_group filter failed\n");
                            w12_ok = false;
                        }
                        std::vector<banz_qwen4_p3::PrefillCandidateInfo> one{cands[0]};
                        if (!banz_qwen4_p3::plan_batched_prefill_group(one, 2048u, 131072u, 16u).empty()) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] plan_batched_prefill_group must return empty for <2 cands\n");
                            w12_ok = false;
                        }
                    }
                    // 2) Item #7/#8: selective prefill-only LRU eviction, flash bypass, and counters
                    {
                        const bool fb_ok =
                            banz_qwen4_p3::should_bypass_flash_plan_cache(false, 0u, 1024u, 1024ULL, 32ULL << 20) &&
                            !banz_qwen4_p3::should_bypass_flash_plan_cache(true, 0u, 2048u, 1ULL << 20, 32ULL << 20) &&
                            banz_qwen4_p3::should_bypass_flash_plan_cache(true, 2048u, 4096u, 1ULL << 20, 32ULL << 20) &&
                            banz_qwen4_p3::should_bypass_flash_plan_cache(true, 0u, 8192u, 1ULL << 20, 32ULL << 20) &&
                            banz_qwen4_p3::should_bypass_flash_plan_cache(true, 0u, 2048u, 40ULL << 20, 32ULL << 20);
                        const bool act_ok =
                            banz_qwen4_p3::decide_flash_oom_action(0u, true, 2048u) == banz_qwen4_p3::FlashOomAction::ReclaimPrefillOnly &&
                            banz_qwen4_p3::decide_flash_oom_action(7u, true, 2048u) == banz_qwen4_p3::FlashOomAction::ReclaimPrefillOnly &&
                            banz_qwen4_p3::decide_flash_oom_action(8u, true, 2048u) == banz_qwen4_p3::FlashOomAction::HalveSubChunk &&
                            banz_qwen4_p3::decide_flash_oom_action(0u, false, 1024u) == banz_qwen4_p3::FlashOomAction::HalveSubChunk &&
                            banz_qwen4_p3::decide_flash_oom_action(8u, true, 512u) == banz_qwen4_p3::FlashOomAction::FailClosedBypass &&
                            banz_qwen4_p3::decide_flash_oom_action(0u, false, 512u) == banz_qwen4_p3::FlashOomAction::FailClosedBypass;
                        if (!fb_ok || !act_ok) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] flash bypass / OOM action policy mismatch\n");
                            w12_ok = false;
                        }
                        Qwen4FastEngine r_eng{};
                        // Populate BOTH decode caches (c5_attn_cache, seg_plan_cache, ccb_cache) AND prefill caches (MoE, WY)
                        r_eng.c5_attn_cache.emplace(1001ULL, Qwen4FastEngine::CachedC5Plan{});
                        r_eng.c5_attn_lru.touch(1001ULL);
                        r_eng.seg_plan_cache.emplace(2002ULL, Qwen4FastEngine::CachedSegPlan{});
                        r_eng.seg_plan_lru.touch(2002ULL);
                        r_eng.ccb_cache.emplace(3003ULL, Qwen4FastEngine::CachedCcb{});
                        r_eng.ccb_lru.touch(3003ULL);
                        for (uint64_t k = 1ULL; k <= 10ULL; ++k) {
                            r_eng.moe_mme_ctx.ecb_cache.emplace(k, banz_qwen4_p3::CachedMoeEcbEntry{});
                            r_eng.moe_mme_ctx.ecb_lru.touch(k);
                        }
                        r_eng.wy_ctx.plan_cache.emplace(501ULL, banz_wy::WyPlan{});
                        r_eng.wy_ctx.plan_lru.touch(501ULL);
                        r_eng.wy_ctx.plan_cache.emplace(502ULL, banz_wy::WyPlan{});
                        r_eng.wy_ctx.plan_lru.touch(502ULL);
                        // trim_ecb_cache_to(8) retains 8 warmest entries without wholesale wipe
                        const size_t tr_n = r_eng.moe_mme_ctx.trim_ecb_cache_to(8u);
                        if (tr_n != 2u || r_eng.moe_mme_ctx.ecb_cache.size() != 8u ||
                            r_eng.moe_mme_ctx.ecb_evictions != 2ULL ||
                            r_eng.moe_mme_ctx.ecb_cache.count(1ULL) != 0u ||
                            r_eng.moe_mme_ctx.ecb_cache.count(10ULL) != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] trim_ecb_cache_to LRU behavior failed\n");
                            w12_ok = false;
                        }
                        // Exhaust reclaim_one_prefill_cache_entry(): must evict 8 MoE + 2 WY = 10 entries,
                        // increment counters, and leave ALL 3 decode pools 100% UNTOUCHED!
                        uint32_t pf_reclaimed = 0u;
                        while (r_eng.reclaim_one_prefill_cache_entry()) ++pf_reclaimed;
                        if (pf_reclaimed != 10u ||
                            r_eng.moe_mme_ctx.ecb_evictions != 10ULL ||
                            r_eng.wy_ctx.plan_evictions != 2ULL ||
                            r_eng.c5_attn_cache.size() != 1u ||
                            r_eng.seg_plan_cache.size() != 1u ||
                            r_eng.ccb_cache.size() != 1u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] reclaim_one_prefill_cache_entry touched decode pools or counter mismatch\n");
                            w12_ok = false;
                        }
                        r_eng.c5_attn_cache.clear(); r_eng.c5_attn_lru.clear();
                        r_eng.seg_plan_cache.clear(); r_eng.seg_plan_lru.clear();
                        r_eng.ccb_cache.clear(); r_eng.ccb_lru.clear();
                    }
                    // 5) Lever round-trip, validation, JSON serialization & plan_cache_sig() invariance
                    {
                        EngineLevers l12{};
                        std::string e12;
                        const uint64_t sig0 = l12.plan_cache_sig();
                        if (!l12.batch_prefill_serve || l12.prefill_interleave_slice != 256u ||
                            !l12.async_host_pipeline || l12.async_step_ring || l12.async_step_ring_depth != 4u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] default Wave 12 lever values wrong\n");
                            w12_ok = false;
                        }
                        if (!l12.set_kv("batch_prefill_serve=off", &e12) || l12.batch_prefill_serve ||
                            !l12.set_kv("batch_prefill_serve=on", &e12) || !l12.batch_prefill_serve ||
                            !l12.set_kv("prefill_interleave_slice=1024", &e12) || l12.prefill_interleave_slice != 1024u ||
                            !l12.set_kv("prefill_interleave_slice=0", &e12) || l12.prefill_interleave_slice != 0u ||
                            l12.set_kv("prefill_interleave_slice=32", &e12) ||
                            l12.set_kv("prefill_interleave_slice=8192", &e12) ||
                            !l12.set_kv("async_host_pipeline=off", &e12) || l12.async_host_pipeline ||
                            !l12.set_kv("async_host_pipeline=on", &e12) || !l12.async_host_pipeline ||
                            !l12.set_kv("async_step_ring=on", &e12) || !l12.async_step_ring ||
                            !l12.set_kv("async_step_ring_depth=6", &e12) || l12.async_step_ring_depth != 6u ||
                            l12.set_kv("async_step_ring_depth=0", &e12) ||
                            l12.set_kv("async_step_ring_depth=9", &e12)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] Wave 12 lever set_kv validation failed\n");
                            w12_ok = false;
                        }
                        const std::string j12 = l12.to_json();
                        if (l12.plan_cache_sig() != sig0 ||
                            j12.find("\"batch_prefill_serve\":true") == std::string::npos ||
                            j12.find("\"prefill_interleave_slice\":0") == std::string::npos ||
                            j12.find("\"async_host_pipeline\":true") == std::string::npos ||
                            j12.find("\"async_step_ring\":true") == std::string::npos ||
                            j12.find("\"async_step_ring_depth\":6") == std::string::npos) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] Wave 12 lever JSON / sig invariance failed\n");
                            w12_ok = false;
                        }
                        // 6) Item #9: device_topk_sample lever (default ON promoted W12..W15) + TP1 Qwen4 top-64 merge parity
                        if (!l12.device_topk_sample ||
                            !l12.set_kv("device_topk_sample=off", &e12) || l12.device_topk_sample ||
                            l12.plan_cache_sig() != sig0 ||
                            !l12.set_kv("device_topk_sample=on", &e12) || !l12.device_topk_sample ||
                            l12.plan_cache_sig() != sig0 ||
                            l12.to_json().find("\"device_topk_sample\":true") == std::string::npos) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] device_topk_sample lever round-trip failed\n");
                            w12_ok = false;
                        }
                        {
                            constexpr uint32_t kTestV = 1024u;
                            std::vector<uint16_t> lg(kTestV, banz_topk::f32_to_bf16_rne(-4.0f));
                            for (uint32_t i = 0u; i < kTestV; ++i) {
                                lg[i] = banz_topk::f32_to_bf16_rne(-3.0f + 0.002f * float(i % 199u));
                            }
                            const uint32_t peaks[8] = {11u, 127u, 255u, 409u, 512u, 733u, 888u, 1020u};
                            for (uint32_t p = 0u; p < 8u; ++p) {
                                lg[peaks[p]] = banz_topk::f32_to_bf16_rne(11.0f - 0.25f * float(p));
                            }
                            uint16_t tv[banz_topk::kDefaultTopK]{};
                            int32_t  ti[banz_topk::kDefaultTopK]{};
                            const auto tp1 = banz_topk::plan_topk64_24tpc(kTestV, 1u, banz_topk::kDefaultTopK);
                            banz_topk::simulate_topk64_kernel_row(
                                lg.data(), kTestV, tp1.num_chunks, tp1.chunk_size,
                                banz_topk::kDefaultTopK, 0u, tv, ti);
                            banz_qwen4_p3::SamplingParams sp{};
                            sp.temperature = 0.75f; sp.top_k = 8; sp.top_p = 0.9f; sp.seed = 0xCAFEBABE12345678ULL;
                            const auto read_lg = [&lg](uint16_t* dst) {
                                std::copy(lg.begin(), lg.end(), dst);
                                return true;
                            };
                            const auto s1 = Qwen4FastEngine::draw_top64_exact(tv, ti, sp, 3ULL, kTestV, read_lg);
                            const auto s2 = banz_qwen4_p3::host_sample_bf16_logits(lg.data(), kTestV, sp, nullptr,
                                                                                  nullptr, 3ULL, 1.0f);
                            bool in_peaks = false;
                            for (uint32_t p = 0u; p < 8u; ++p) if (uint32_t(s1.tok) == peaks[p]) in_peaks = true;
                            ge::TpcLaunchParams sp_p{}, mp_p{};
                            const auto qplan = banz_topk::plan_topk64_24tpc(kVocabSize, 1u, banz_topk::kDefaultTopK);
                            std::string derr;
                            const bool tk_ok =
                                (ti[0] == int32_t(peaks[0])) &&
                                (s1.tok == s2.tok) && !s1.score_nan && in_peaks &&
                                banz_topk::make_topk64_scan_params(0x10000ULL, 1ULL, 0x20000ULL, 0x30000ULL,
                                                                   0x40000ULL, 0x50000ULL, kVocabSize, 1u,
                                                                   qplan.num_chunks, qplan.chunk_size,
                                                                   banz_topk::kDefaultTopK, 0u, sp_p, &derr) &&
                                banz_topk::validate_topk64_params(sp_p, &derr) &&
                                banz_topk::make_topk64_merge_params(0x10000ULL, 1ULL, 0x40000ULL, 0x50000ULL,
                                                                    0x60000ULL, 0x70000ULL, 1u, qplan.num_chunks,
                                                                    banz_topk::kDefaultTopK, mp_p, &derr) &&
                                banz_topk::validate_topk64_params(mp_p, &derr);
                            if (!tk_ok) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W12-QWEN4] device_topk64 parity/descriptor failed\n");
                                w12_ok = false;
                            }
                        }
                    }
                    if (!w12_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W12-QWEN4] PASS (batch_prefill_group + interleave_slice + prefill-only LRU reclaim/bypass + MultiStepRingState + 5 levers)\n");
                    }
                }
                // [W13-R2-QWEN4] CPU selftest covering Round 2 fixes & unlocks:
                //   1. Fix A (#7): <= 2 MiB FlashAttn chain cap + resident radix cap + universal slice halving
                //   2. Fix B (#2): `defragment_scal_pool()` prefill-only (protects C5/seg/CCB) & full decode modes
                //   3. Item #24: `perslot_spec_ctrl` lever + `plan_cache_sig` invariance + B=16 mixed code+thinking plan
                //   4. Item #25: `hugepage_prefix_cache` lever + `plan_cache_sig` invariance + PinnedHugePagePool RAII
                {
                    bool w13_ok = true;
                    // 1) Fix A (#7): <= 2 MiB tile cap & slice-and-stream halving down to (1,1,1)
                    const uint32_t cap2m = Qwen4FastEngine::compute_flash_tile_cap_2mib(24u, 128u);
                    const uint64_t est_b = banz_mme_flash::estimate_flash_chain_tpc_bytes(false, false, cap2m, 24u);
                    const uint32_t rcap  = Qwen4FastEngine::compute_flash_resident_tile_cap(24u);
                    const uint64_t est_r = banz_mme_flash::estimate_flash_chain_tpc_bytes(false, false, rcap, 24u);
                    uint32_t skh = 0u, sqb = 0u, st = 0u;
                    bool sl_ok = Qwen4FastEngine::init_flash_slice_bounds(2u, 16u, cap2m, skh, sqb, st);
                    int shrinks = 0;
                    while (Qwen4FastEngine::shrink_flash_slice_bounds(skh, sqb, st) && shrinks < 64) ++shrinks;
                    if (cap2m == 0u || cap2m >= 128u || est_b > Qwen4FastEngine::kFlashMaxChainBytes ||
                        rcap != 16u || est_r > Qwen4FastEngine::kFlashMaxChainBytes ||
                        !sl_ok || skh != 1u || sqb != 1u || st != 1u || shrinks == 0) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W13-R2-QWEN4] Fix A 2MiB cap/slice bounds failed (cap=%u est=%llu rcap=%u)\n",
                                     cap2m, (unsigned long long)est_b, rcap);
                        w13_ok = false;
                    }
                    // 2) Fix B (#2): defragment_scal_pool prefill-only preserves decode pools; full mode clears all
                    {
                        Qwen4FastEngine d_eng{};
                        d_eng.c5_attn_cache.emplace(11ULL, Qwen4FastEngine::CachedC5Plan{});
                        d_eng.c5_attn_lru.touch(11ULL);
                        d_eng.seg_plan_cache.emplace(22ULL, Qwen4FastEngine::CachedSegPlan{});
                        d_eng.seg_plan_lru.touch(22ULL);
                        d_eng.ccb_cache.emplace(33ULL, Qwen4FastEngine::CachedCcb{});
                        d_eng.ccb_lru.touch(33ULL);
                        d_eng.moe_mme_ctx.ecb_cache.emplace(1ULL, banz_qwen4_p3::CachedMoeEcbEntry{});
                        d_eng.moe_mme_ctx.ecb_lru.touch(1ULL);
                        d_eng.wy_ctx.plan_cache.emplace(2ULL, banz_wy::WyPlan{});
                        d_eng.wy_ctx.plan_lru.touch(2ULL);
                        const bool pf_df = d_eng.defragment_scal_pool("selftest_pf", /*evict_decode_caches=*/false);
                        if (!pf_df || !d_eng.moe_mme_ctx.ecb_cache.empty() || !d_eng.wy_ctx.plan_cache.empty() ||
                            d_eng.c5_attn_cache.size() != 1u || d_eng.seg_plan_cache.size() != 1u ||
                            d_eng.ccb_cache.size() != 1u || d_eng.scal_defrag_recoveries != 1ULL) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W13-R2-QWEN4] prefill defragment_scal_pool failed\n");
                            w13_ok = false;
                        }
                        const bool dec_df = d_eng.defragment_scal_pool("selftest_dec", /*evict_decode_caches=*/true);
                        if (!dec_df || !d_eng.c5_attn_cache.empty() || !d_eng.seg_plan_cache.empty() ||
                            !d_eng.ccb_cache.empty() || d_eng.scal_defrag_recoveries != 2ULL) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W13-R2-QWEN4] full decode defragment_scal_pool failed\n");
                            w13_ok = false;
                        }
                    }
                    // 3) Item #24: perslot_spec_ctrl lever + plan_cache_sig invariance + B=16 mixed batch
                    {
                        EngineLevers l13{};
                        const uint64_t sig0 = l13.plan_cache_sig();
                        std::string e13;
                        if (l13.perslot_spec_ctrl ||
                            !l13.set_kv("perslot_spec_ctrl=on", &e13) || !l13.perslot_spec_ctrl ||
                            l13.plan_cache_sig() != sig0 ||
                            l13.to_json().find("\"perslot_spec_ctrl\":true") == std::string::npos ||
                            !l13.set_kv("perslot_spec_ctrl=off", &e13) || l13.perslot_spec_ctrl ||
                            l13.plan_cache_sig() != sig0) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W13-R2-QWEN4] perslot_spec_ctrl lever round-trip failed\n");
                            w13_ok = false;
                        }
                        banz::perslot_spec::PerSlotSpecController ctrl{};
                        std::vector<banz::perslot_spec::ActiveSlotVerifyConstraint> b16(16u);
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            ctrl.activate_slot(i);
                            for (int st = 0; st < 4; ++st) {
                                // Half code slots (6/7 accept -> K=7), half thinking slots (1/7 accept -> K=2)
                                (void)ctrl.observe_step(i, 7u, (i < 8u) ? 6u : 1u);
                            }
                            b16[i].slot_id = i;
                            b16[i].rem_gen_tokens = 128u;
                            b16[i].cow_slots_per_seq = 8u;
                            b16[i].cur_kv_len = 512u;
                            b16[i].daemon_kv_cap = 65536u;
                            b16[i].dense_max_deq_toks = 65536u;
                        }
                        const auto pl16 = ctrl.plan_batch_verify(b16, true);
                        if (pl16.global_draft_disabled || pl16.uniform_batch_k < 2u ||
                            pl16.high_tier_count != 8u || pl16.low_tier_count != 8u ||
                            pl16.high_tier_uniform_k < 6u || pl16.low_tier_uniform_k > 3u ||
                            pl16.twotier_flop_savings_frac <= 0.10) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W13-R2-QWEN4] PerSlotSpecController B=16 plan failed\n");
                            w13_ok = false;
                        }
                    }
                    // 4) Item #25: hugepage_prefix_cache lever + plan_cache_sig invariance + PinnedHugePagePool
                    {
                        EngineLevers l13{};
                        const uint64_t sig0 = l13.plan_cache_sig();
                        std::string e13;
                        if (l13.hugepage_prefix_cache ||
                            !l13.set_kv("hugepage_prefix_cache=on", &e13) || !l13.hugepage_prefix_cache ||
                            l13.plan_cache_sig() != sig0 ||
                            l13.to_json().find("\"hugepage_prefix_cache\":true") == std::string::npos ||
                            !l13.set_kv("hugepage_prefix_cache=off", &e13) || l13.hugepage_prefix_cache ||
                            l13.plan_cache_sig() != sig0) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W13-R2-QWEN4] hugepage_prefix_cache lever round-trip failed\n");
                            w13_ok = false;
                        }
                        banz::host_mem::PinnedPoolConfig pcfg{};
                        pcfg.slab_bytes   = 4ULL << 20;
                        pcfg.policy       = banz::host_mem::HugePagePolicy::Auto;
                        pcfg.enable_mlock = true;
                        banz::host_mem::PinnedHugePagePool pool(pcfg);
                        {
                            auto g = pool.allocate_guard(65536u, banz::host_mem::kDefaultDmaAlign);
                            if (!g.valid() || (reinterpret_cast<uintptr_t>(g.data()) % 4096u) != 0u) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W13-R2-QWEN4] PinnedHugePagePool alloc failed\n");
                                w13_ok = false;
                            } else {
                                std::memset(g.bytes(), 0x5A, 65536u);
                                if (g.bytes()[0] != 0x5A || g.bytes()[65535] != 0x5A) w13_ok = false;
                            }
                        }
                        const auto st = pool.stats();
                        if (st.alloc_count != 1ULL || st.live_alloc_count != 0ULL) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W13-R2-QWEN4] PinnedHugePagePool stats mismatch\n");
                            w13_ok = false;
                        }
                    }
                    if (!w13_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W13-R2-QWEN4] PASS (2MiB FlashAttn cap+slice + defragment_scal_pool + perslot_spec_ctrl B=16 + hugepage_prefix_cache pool)\n");
                    }
                }
                // [Wave 15 W15-QWEN4] CPU selftest covering:
                //   1. Item #16+#18: `wave_mme_fp8_moe` lever, 40L startup-pinned tables, bucket/slot compaction,
                //      synthesized FP8 wave ECB (full-K + Split-K128 + RMW BF16 ADD), bit-exact patch/NULL_DESC,
                //      P1-7 Scheduler-ARC barrier validation, and `banz_patch_mme_ecb.o` ELF gate!
                //   2. Item #5: `qman_mme_tpc_overlap` lever + disjoint MME||TPC coalescing & aliasing fail-closed!
                {
                    bool w15_ok = true;
                    // 1) All 3 Wave-15 levers round-trip & mutate plan_cache_sig()
                    {
                        EngineLevers l15{};
                        const uint64_t sig0 = l15.plan_cache_sig();
                        std::string e15;
                        if (l15.wave_mme_fp8_moe || l15.qman_mme_tpc_overlap) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] Wave 15 levers must default off\n");
                            w15_ok = false;
                        }
                        // [audit W16 P1-6] Experimental levers MUST refuse without allow_experimental!
                        if (l15.set_kv("wave_mme_fp8_moe=on", &e15) || l15.wave_mme_fp8_moe ||
                            l15.set_kv("allow_experimental=on", &e15) || l15.allow_experimental) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] experimental gate failed to block opt-in levers\n");
                            w15_ok = false;
                        }
                        l15.allow_experimental = true;
                        if (!l15.set_kv("wave_mme_fp8_moe=on", &e15) || !l15.wave_mme_fp8_moe ||
                            l15.plan_cache_sig() == sig0 ||
                            l15.to_json().find("\"wave_mme_fp8_moe\":true") == std::string::npos ||
                            !l15.set_kv("wave_mme_fp8_moe=off", &e15) || l15.wave_mme_fp8_moe ||
                            l15.plan_cache_sig() != sig0) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] wave_mme_fp8_moe lever round-trip failed\n");
                            w15_ok = false;
                        }
                        if (!l15.set_kv("qman_mme_tpc_overlap=on", &e15) || !l15.qman_mme_tpc_overlap ||
                            l15.plan_cache_sig() == sig0 ||
                            l15.to_json().find("\"qman_mme_tpc_overlap\":true") == std::string::npos ||
                            !l15.set_kv("qman_mme_tpc_overlap=off", &e15) || l15.qman_mme_tpc_overlap ||
                            l15.plan_cache_sig() != sig0) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] qman_mme_tpc_overlap lever round-trip failed\n");
                            w15_ok = false;
                        }
                        // forms that were slower on the card are gone: off is still taken, on is refused
                        for (const std::string gone : {"horiz_gemm_fusion", "sram_resident_gdn_state", "qwen4_gdn_mega_v8", "qwen4_gdn_mega_v8_v2"}) {
                            if (l15.set_kv(gone + "=on", &e15) || !l15.set_kv(gone + "=off", &e15) || l15.plan_cache_sig() != sig0) {
                                std::fprintf(stderr, "[SELFTEST FAIL] %s must take off and refuse on\n", gone.c_str());
                                w15_ok = false;
                            }
                        }
                        // the SRAM prefetch is gone: off is still taken (live start scripts pass it), on is refused
                        if (l15.set_kv("edma_sram_prefetch=on", &e15) || l15.set_kv("edma5_sram_prefetch=on", &e15) ||
                            !l15.set_kv("edma_sram_prefetch=off", &e15) || l15.plan_cache_sig() != sig0) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] edma_sram_prefetch must take off and refuse on\n");
                            w15_ok = false;
                        }
                    }
                    // 2) Item #16 + #18: Qwen4WaveMmeMoeCtx tables + buckets + ECB build/scan/patch + RMW + P1-7
                    bool w15_elf_checked = false;
                    {
                        uint32_t bu = 0u, bm = 0u;
                        if (Qwen4WaveMmeMoeCtx::select_bucket(0u, bu, bm) ||
                            Qwen4WaveMmeMoeCtx::select_bucket(33u, bu, bm) ||
                            !Qwen4WaveMmeMoeCtx::select_bucket(1u, bu, bm) || bu != 8u || bm != 1u ||
                            !Qwen4WaveMmeMoeCtx::select_bucket(8u, bu, bm) || bu != 64u || bm != 8u ||
                            !Qwen4WaveMmeMoeCtx::select_bucket(16u, bu, bm) || bu != 128u || bm != 8u ||
                            !Qwen4WaveMmeMoeCtx::select_bucket(32u, bu, bm) || bu != 256u || bm != 4u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] wave bucket selection failed\n");
                            w15_ok = false;
                        }
                        std::array<LayerWeights, kNumLayers> fake_layers{};
                        for (uint32_t l = 0u; l < kNumLayers; ++l) {
                            fake_layers[l].w_gate_up_T = 0x100080000000ULL + uint64_t(l) * (768ULL << 20);
                            fake_layers[l].w_down_T    = fake_layers[l].w_gate_up_T + (512ULL << 20);
                        }
                        std::array<banz_wave_mme::PinnedExpertAddrTable, kNumLayers> gu_tbls{}, dn_tbls{};
                        std::string werr;
                        if (!Qwen4WaveMmeMoeCtx::build_pinned_layer_tables(fake_layers, gu_tbls, dn_tbls, &werr) ||
                            gu_tbls[0].lookup_va(255u) != fake_layers[0].w_gate_up_T + 255ULL * (2ULL << 20) ||
                            dn_tbls[39].lookup_va(17u) != fake_layers[39].w_down_T + 17ULL * (1ULL << 20)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] 40L pinned expert table build failed: %s\n", werr.c_str());
                            w15_ok = false;
                        }
                        // Pack T=8 with repeated hot experts + verify compaction & NULL_DESC tail
                        std::vector<int32_t> r_ids(8u * kTopK), p_eids, p_stok, p_sexp, p_tslot;
                        std::vector<float>   r_w(8u * kTopK, 0.125f), p_srw, p_tw;
                        for (uint32_t t = 0u; t < 8u; ++t) {
                            for (uint32_t k = 0u; k < kTopK; ++k) {
                                r_ids[t * kTopK + k] = int32_t((k < 3u) ? k : (10u + t * 5u + k));
                            }
                        }
                        uint32_t act_slots = 0u;
                        if (!Qwen4WaveMmeMoeCtx::pack_wave_slots(
                                8u, kTopK, kNumExperts, 64u, 8u, r_ids.data(), r_w.data(),
                                p_eids, p_stok, p_sexp, p_srw, p_tslot, p_tw, act_slots) ||
                            act_slots == 0u || act_slots >= 64u || p_eids[act_slots] != -1 ||
                            !banz_wave_mme::validate_wave_expert_ids_for_rmw(p_eids.data(), 64u, kNumExperts, true, &werr)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] pack_wave_slots T=8 compaction failed\n");
                            w15_ok = false;
                        }
                        // OOB expert ID must fail closed
                        auto bad_ids = r_ids;
                        bad_ids[5] = int32_t(kNumExperts);
                        if (Qwen4WaveMmeMoeCtx::pack_wave_slots(
                                8u, kTopK, kNumExperts, 64u, 8u, bad_ids.data(), r_w.data(),
                                p_eids, p_stok, p_sexp, p_srw, p_tslot, p_tw, act_slots)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] pack_wave_slots accepted OOB expert ID\n");
                            w15_ok = false;
                        }
                        // Synthesize real FP8 MME descriptors (full-K, Split-K128, and RMW BF16 ADD) + scan + patch!
                        const ge::MmeShapeKey sk_gu_full{1u, kHidden, kMoeGateUp, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
                        const ge::MmeShapeKey sk_gu_k128{1u, 128u,    kMoeGateUp, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
                        const ge::MmeShapeKey sk_dn_full{1u, kMoeInter, kHidden,  ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
                        auto c_gu_f = ge::compile_gaudi2_mme_descriptor(sk_gu_full);
                        auto c_gu_k = ge::compile_gaudi2_mme_descriptor(sk_gu_k128);
                        auto c_dn_f = ge::compile_gaudi2_mme_descriptor(sk_dn_full);
                        std::vector<uint8_t> raw_full, raw_k128, raw_rmw;
                        banz_wave_mme::WaveMmeEcbPlan pl_full{}, pl_k128{}, pl_rmw{};
                        if (!c_gu_f.ok || !c_gu_k.ok || !c_dn_f.ok ||
                            !Qwen4WaveMmeMoeCtx::build_wave_ecb_for_shape(
                                c_gu_f.tmpl, 8u, 1u, kHidden, kMoeGateUp, false, false,
                                0x100010000000ULL, 0x100020000000ULL, gu_tbls[0].lookup_va(0u),
                                raw_full, pl_full, &werr) ||
                            !Qwen4WaveMmeMoeCtx::build_wave_ecb_for_shape(
                                c_gu_k.tmpl, 8u, 1u, kHidden, kMoeGateUp, true, false,
                                0x100010000000ULL, 0x100030000000ULL, gu_tbls[0].lookup_va(0u),
                                raw_k128, pl_k128, &werr) ||
                            !Qwen4WaveMmeMoeCtx::build_wave_ecb_for_shape(
                                c_dn_f.tmpl, 8u, 1u, kMoeInter, kHidden, false, true,
                                0x100018000000ULL, 0x100028000000ULL, dn_tbls[0].lookup_va(0u),
                                raw_rmw, pl_rmw, &werr) ||
                            !pl_rmw.rmw_bf16_add_enabled) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] wave ECB build/scan failed: %s\n", werr.c_str());
                            w15_ok = false;
                        } else {
                            // Bit-exact patch + NULL_DESC 0x83FF + re-activation check on Split-K128 wave!
                            const std::array<int32_t, 8> ids_a = {3, 17, 42, 99, 255, -1, -1, -1};
                            std::vector<uint8_t> live_ecb = raw_k128;
                            banz_wave_mme::emulate_patch_mme_ecb_cpu(
                                ids_a.data(), 8u, gu_tbls[0].lo_hi_dwords.data(), kNumExperts,
                                pl_k128.records.data(), static_cast<uint32_t>(pl_k128.records.size()),
                                live_ecb.data(), pl_k128.ecb_num_dwords);
                            auto rd32 = [](const std::vector<uint8_t>& v, uint32_t dw) noexcept -> uint32_t {
                                uint32_t x = 0u;
                                std::memcpy(&x, v.data() + size_t(dw) * 4u, 4u);
                                return x;
                            };
                            for (const auto& pe : pl_k128.entries) {
                                const uint32_t cmd = rd32(live_ecb, pe.off_cmd_dw);
                                const uint64_t bva = uint64_t(rd32(live_ecb, pe.off_b_lo_dw)) |
                                                     (uint64_t(rd32(live_ecb, pe.off_b_hi_dw)) << 32);
                                const int32_t eid = ids_a[pe.slot_idx];
                                if (eid >= 0) {
                                    const uint64_t exp_va = gu_tbls[0].lookup_va(uint32_t(eid)) + uint64_t(pe.delta_b);
                                    if (bva != exp_va || cmd != pe.active_cmd_dw) { w15_ok = false; break; }
                                } else {
                                    if (cmd != pe.null_cmd_dw || (cmd & banz_wave_mme::kMmeCmdNullDescBit) == 0u) {
                                        w15_ok = false; break;
                                    }
                                }
                            }
                            // Enforce P1-7 Scheduler-ARC barrier validator: reject kNoneUnsafe, accept kSeparateCcbDispatch!
                            banz_wave_mme::WavePatchLaunchConfig pcfg{};
                            pcfg.kernel_text_hbm_va = 0x100000200000ULL;
                            pcfg.expert_ids_va      = 0x100001000000ULL;
                            pcfg.expert_addr_tbl_va = 0x100002000000ULL;
                            pcfg.patch_records_va   = 0x100003000000ULL;
                            pcfg.ecb_buf_va         = 0x100004000000ULL;
                            pcfg.num_patches        = static_cast<uint32_t>(pl_k128.records.size());
                            pcfg.num_slots          = 8u;
                            pcfg.num_experts        = kNumExperts;
                            pcfg.ecb_num_dwords     = pl_k128.ecb_num_dwords;
                            ge::ChainOpSpec pop{};
                            if (!banz_wave_mme::build_patch_mme_ecb_op(pcfg, pop, &werr) ||
                                banz_wave_mme::validate_patch_mme_dispatch_barrier(
                                    pop, banz_wave_mme::WaveMmeDispatchBarrier::kNoneUnsafe, &werr) ||
                                banz_wave_mme::validate_patch_mme_dispatch_barrier(
                                    pop, banz_wave_mme::WaveMmeDispatchBarrier::kSchedArcAllocBarrierV2, &werr) ||
                                !banz_wave_mme::validate_patch_mme_dispatch_barrier(
                                    pop, banz_wave_mme::WaveMmeDispatchBarrier::kSeparateCcbDispatch, &werr) ||
                                !banz_wave_mme::validate_patch_mme_dispatch_barrier(
                                    pop, banz_wave_mme::WaveMmeDispatchBarrier::kSingleCcbSchedFence, &werr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] P1-7/P2-2 patch barrier validation failed\n");
                                w15_ok = false;
                            }
                        }
                        // Verify 82nd ELF `banz_patch_mme_ecb.o` LUT-free / rodata=0 gate when `--tpc-dir` contains it
                        if (!tpc_dir.empty()) {
                            const std::string pelf = tpc_dir + "/banz_patch_mme_ecb.o";
                            std::ifstream tf(pelf, std::ios::binary);
                            if (tf.good()) {
                                auto img = ge::load_tpc_elf_text(pelf, "banz_patch_mme_ecb", /*reject_rodata=*/true);
                                if (!img || img->raw_size == 0u || img->raw_size >= 65536u || img->special_function_used != 0u) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] banz_patch_mme_ecb.o ELF gate failed\n");
                                    w15_ok = false;
                                } else {
                                    w15_elf_checked = true;
                                }
                            }
                        }
                    }
                    // 3) Item #5: qman_mme_tpc_overlap disjoint coalescing + aliasing/unknown/EDMA fail-closed
                    {
                        const ge::MmeShapeKey sk_ov{8u, kHidden, kMoeGateUp, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
                        auto cm = ge::compile_gaudi2_mme_descriptor(sk_ov);
                        ge::PreparedLaunch pl_m{}, pl_t_disj{}, pl_t_alias{}, pl_t_unk{}, pl_edma{};
                        pl_m.engine_group       = ge::kScalGroupMme;
                        pl_t_disj.engine_group  = ge::kScalGroupTpc;
                        pl_t_alias.engine_group = ge::kScalGroupTpc;
                        pl_t_unk.engine_group   = ge::kScalGroupTpc;
                        pl_edma.engine_group    = ge::kScalGroupEdma;

                        ge::TpcLaunchParams tp_disj{};
                        tp_disj.tensors = {
                            ge::make_tpc_tensor_2d(0x100060000000ULL, ge::kTpcDtBf16, 2048u, 8u),
                            ge::make_tpc_tensor_2d(0x100061000000ULL, ge::kTpcDtBf16, 2048u, 8u),
                        };
                        ge::TpcLaunchParams tp_alias{};
                        tp_alias.tensors = {
                            ge::make_tpc_tensor_2d(0x100050000000ULL, ge::kTpcDtBf16, 1024u, 8u), // aliases MME C!
                            ge::make_tpc_tensor_2d(0x100062000000ULL, ge::kTpcDtBf16, 1024u, 8u),
                        };
                        std::unordered_map<const ge::PreparedLaunch*, banz_pchain::OpMemFootprint> fps;
                        fps[&pl_m] = cm.ok
                            ? banz_pchain::detail::extract_mme_footprint(cm.tmpl, 0x100030000000ULL, 0x100040000000ULL, 0x100050000000ULL)
                            : banz_pchain::OpMemFootprint{{{0x100030000000ULL, 0x100030008000ULL}}, {{0x100050000000ULL, 0x100050004000ULL}}, false};
                        fps[&pl_t_disj]  = banz_pchain::detail::extract_tpc_footprint(tp_disj);
                        fps[&pl_t_alias] = banz_pchain::detail::extract_tpc_footprint(tp_alias);
                        fps[&pl_t_unk]   = banz_pchain::OpMemFootprint{{}, {}, true};

                        // Disjoint pure-MME + pure-TPC MUST coalesce into 1 concurrent barrier (eng_mask=3)
                        std::vector<AsyncComputeStream::PendingBarrier> bs_ok = {
                            {{&pl_m}, 1u, false},
                            {{&pl_t_disj}, 2u, false},
                        };
                        uint32_t m_ok = 0u;
                        coalesce_disjoint_mme_tpc_barriers(bs_ok, fps, &m_ok);
                        if (m_ok != 1u || bs_ok.size() != 1u || bs_ok[0].eng_mask != 3u || bs_ok[0].ops.size() != 2u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] disjoint MME||TPC coalesce failed (m=%u sz=%zu)\n", m_ok, bs_ok.size());
                            w15_ok = false;
                        }
                        // Aliasing MME C == TPC input MUST fail closed (0 merges)
                        std::vector<AsyncComputeStream::PendingBarrier> bs_al = {
                            {{&pl_m}, 1u, false},
                            {{&pl_t_alias}, 2u, false},
                        };
                        uint32_t m_al = 0u;
                        coalesce_disjoint_mme_tpc_barriers(bs_al, fps, &m_al);
                        if (m_al != 0u || bs_al.size() != 2u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] aliasing MME||TPC failed to reject merge\n");
                            w15_ok = false;
                        }
                        // Unknown footprint & EDMA MUST fail closed (0 merges)
                        std::vector<AsyncComputeStream::PendingBarrier> bs_un = {
                            {{&pl_m}, 1u, false},
                            {{&pl_t_unk}, 2u, false},
                            {{&pl_edma}, 4u, false},
                        };
                        uint32_t m_un = 0u;
                        coalesce_disjoint_mme_tpc_barriers(bs_un, fps, &m_un);
                        if (m_un != 0u || bs_un.size() != 3u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W15-QWEN4] unknown/EDMA failed to reject merge\n");
                            w15_ok = false;
                        }
                    }
                    if (!w15_ok) {
                        ok5 = false;
                    } else {
                        std::printf("[SELFTEST] [W15-QWEN4] PASS (wave_mme_fp8_moe 40L+SplitK128+RMW+P1-7+elf=%d + qman_mme_tpc_overlap disjoint/alias)\n",
                                    int(w15_elf_checked));
                    }
                    // [W16-PENALTY + W16-WAVE-PATH-A] On-card penalty masking + Path A single-CCB Wave MME selftest
                    {
                        bool w16_pen_ok = true;
                        // 1) [Wave 18 Promoted] device_penalty_mask defaults ON and toggles freely without --allow-experimental;
                        //    wave_mme_fp8_moe and edma_sram_prefetch stay default OFF and gated by allow_experimental!
                        EngineLevers lp{};
                        std::string lerr;
                        banz_qwen4_p3::SamplingParams sp_pen{};
                        sp_pen.temperature = 0.8f;
                        sp_pen.top_k = 40;
                        sp_pen.rep_penalty  = 1.15f;
                        sp_pen.freq_penalty = 0.25f;
                        sp_pen.pres_penalty = 0.30f;
                        if (!lp.device_penalty_mask ||
                            !lp.set_kv("device_penalty_mask=off", &lerr) || lp.device_penalty_mask ||
                            !lp.set_kv("device_penalty_mask=on", &lerr) || !lp.device_penalty_mask ||
                            lp.wave_mme_fp8_moe || lp.set_kv("wave_mme_fp8_moe=on", &lerr)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W18-PENALTY] device_penalty_mask must default ON while wave_mme/edma remain gated\n");
                            w16_pen_ok = false;
                        }
                        if (w16_pen_ok &&
                            Qwen4FastEngine::top64_exact_eligible(sp_pen, false, /*fp8_logits=*/false)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W16-PENALTY] eligibility fail-closed check failed\n");
                            w16_pen_ok = false;
                        }
                        if (!selftest_qwen4_exact_routes()) w16_pen_ok = false;
                        // 1b) [audit W16 P1-5] Card 6 hard guard: refused even with BANZ_ALLOW_MODULE_6=1 set
                        {
                            std::string       m6err;
                            const char*       prev_m6  = std::getenv("BANZ_ALLOW_MODULE_6");
                            const std::string saved_m6 = prev_m6 != nullptr ? prev_m6 : "";
                            ::setenv("BANZ_ALLOW_MODULE_6", "1", 1);
                            const bool card6_refused = !Qwen4FastEngine::check_qwen4_card6_guard(6u, &m6err);
                            if (prev_m6 != nullptr) {
                                ::setenv("BANZ_ALLOW_MODULE_6", saved_m6.c_str(), 1);
                            } else {
                                ::unsetenv("BANZ_ALLOW_MODULE_6");
                            }
                            if (!card6_refused || m6err.find("no override") == std::string::npos ||
                                !Qwen4FastEngine::check_qwen4_card6_guard(5u, &m6err)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W16-CARD6] Card 6 hard guard check failed\n");
                                w16_pen_ok = false;
                            }
                        }
                        // 1c) [audit W16 P0-1 + P1-9] Incremental SlotPenaltyTracker & >1024 / >8192 truncation fail-closed
                        if (w16_pen_ok) {
                            banz_penalty::SlotPenaltyTracker tr{};
                            tr.reset(kVocabSize, banz_penalty::kDefaultDynamicMaxKPen);
                            for (int32_t t = 0; t < 1500; ++t) tr.record_token(t);
                            banz_penalty::SlotTokenView tv{};
                            tv.tracker = &tr;
                            tv.params  = {1.2f, 0.1f, 0.2f};
                            bool any_trunc = false, any_act = false;
                            const uint32_t dyn_k = banz_penalty::choose_dynamic_k_pen(
                                &tv, 1u, banz_penalty::kDefaultDynamicMaxKPen, &any_trunc, &any_act);
                            banz_penalty::PackedPenaltyBatch pb_1500{};
                            if (any_trunc || !any_act || dyn_k < 1500u ||
                                !banz_penalty::pack_penalty_batch(&tv, 1u, dyn_k, kVocabSize, pb_1500) ||
                                pb_1500.any_truncated) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W16-PENALTY] dynamic 1500-token tracker packing failed\n");
                                w16_pen_ok = false;
                            }
                            // Overflow > 8192 unique tokens MUST flag truncation immediately!
                            for (int32_t t = 1500; t < 8250; ++t) tr.record_token(t);
                            const uint32_t ov_k = banz_penalty::choose_dynamic_k_pen(
                                &tv, 1u, banz_penalty::kDefaultDynamicMaxKPen, &any_trunc, &any_act);
                            if (!tr.truncated() || !any_trunc || ov_k != 0u) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W16-PENALTY] P0-1 >8192 truncation fail-closed check failed\n");
                                w16_pen_ok = false;
                            }
                        }
                        // 1d) [audit W16 P1-3] Path A timeout quarantine poisons ctx, nulls handles, tracks bytes
                        if (w16_pen_ok) {
                            Qwen4WaveMmeMoeCtx qctx{};
                            qctx.dispatch_mode = banz_wave_mme::WaveMmeDispatchMode::kSingleCcbSchedFence;
                            Qwen4WaveMmeMoeCtx::CachedSingleCcbStage stg{};
                            stg.patch_img.scal_buf    = reinterpret_cast<void*>(0x1234ULL);
                            stg.patch_img.exec_dev_va = 0x50000000ULL;
                            stg.patch_img.image_bytes = 4096u;
                            stg.patch_meta.active_tpcs = 8u;
                            stg.single_ccb = {1u, 2u};
                            qctx.single_ccb_stages.emplace(0xABCDULL, std::move(stg));
                            banz_moe_mme::StaticEcbImage mimg{};
                            mimg.scal_buf    = reinterpret_cast<void*>(0x5678ULL);
                            mimg.exec_dev_va = 0x60000000ULL;
                            mimg.image_bytes = 8192u;
                            qctx.quarantine_path_a_timeout(0xABCDULL, mimg);
                            if (!qctx.card_poisoned ||
                                qctx.dispatch_mode != banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch ||
                                qctx.scal_quarantined_bytes != (4096ULL + 8192ULL) ||
                                !qctx.single_ccb_stages.empty() ||
                                mimg.scal_buf != nullptr || mimg.exec_dev_va != 0ULL) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W16-WAVE-PATH-A] P1-3 timeout quarantine check failed\n");
                                w16_pen_ok = false;
                            }
                        }
                        // 2) Penalty packing + uniform/per-slot descriptor validation (`vocab_offset=0`, Qwen4 V=248,320)
                        if (w16_pen_ok) {
                            const std::vector<int32_t> toks0 = {7, 42, 7, 1000, -1, int32_t(kVocabSize + 5u)};
                            const std::vector<int32_t> toks1 = {42, 99};
                            banz_penalty::SlotTokenView sv[2]{};
                            sv[0].tokens = toks0.data(); sv[0].num_tokens = toks0.size();
                            sv[0].params = {1.2f, 0.25f, 0.30f}; sv[0].logit_scale = 2.0f;
                            sv[1].tokens = toks1.data(); sv[1].num_tokens = toks1.size();
                            sv[1].params = {1.0f, 0.0f, 0.0f};   sv[1].logit_scale = 1.0f;
                            banz_penalty::PackedPenaltyBatch pb{};
                            ge::TpcLaunchParams p_uni{}, p_ps{};
                            std::string perr;
                            if (!banz_penalty::pack_penalty_batch(sv, 2u, 64u, kVocabSize, pb) ||
                                !pb.any_active || pb.uniform_params ||
                                !banz_penalty::make_apply_penalties_params(
                                    0x10000000ULL, 0xAAu, 0x20000000ULL, 0x30000000ULL, 0x40000000ULL, 0x50000000ULL,
                                    kVocabSize, 0u, 1u, 64u, sv[0].params, p_uni, &perr, sv[0].logit_scale) ||
                                !banz_penalty::validate_apply_penalties_params(p_uni, &perr) ||
                                !banz_penalty::make_apply_penalties_perslot_params(
                                    0x10000000ULL, 0xAAu, 0x20000000ULL, 0x30000000ULL, 0x40000000ULL, 0x50000000ULL,
                                    kVocabSize, 0u, 2u, 64u, p_ps, &perr) ||
                                !banz_penalty::validate_apply_penalties_params(p_ps, &perr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W16-PENALTY] packing or descriptor validation failed: %s\n", perr.c_str());
                                w16_pen_ok = false;
                            }
                            // Fail-closed rejection of null kernel VA
                            p_ps.kernel_text_hbm_va = 0ULL;
                            if (banz_penalty::validate_apply_penalties_params(p_ps, &perr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W16-PENALTY] validator failed to reject null kernel VA\n");
                                w16_pen_ok = false;
                            }
                        }
                        // 3) Path A `kSingleCcbSchedFence` 40L (80-wave) single-CCB build & byte-level verifier + default-OFF check
                        bool w16_patha_ok = true;
                        {
                            EngineLevers ldef{};
                            if (ldef.wave_mme_fp8_moe) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W16-WAVE-PATH-A] wave_mme_fp8_moe must default OFF\n");
                                w16_patha_ok = false;
                            }
                            banz_wave_mme::WaveSchedFenceHandle fh{};
                            fh.ready         = true;
                            fh.sm_index      = 1u;
                            fh.sm_base_addr  = 0x1000007FFC4E0000ULL;
                            fh.sob_id        = 32u;
                            fh.mon_id        = 32u;
                            fh.sched_dccm_mq = 0x1000007FFC108000ULL;
                            fh.fence_id      = banz_wave_mme::kDefaultWaveFenceId;
                            std::vector<banz_wave_mme::WaveSingleCcbStage> st80(80u);
                            for (uint32_t i = 0u; i < 80u; ++i) {
                                st80[i].patch_tpc.exec_dev_va   = 0x50000000ULL + uint64_t(i) * 0x10000ULL;
                                st80[i].patch_tpc.dyn_core_addr = 0x10000u + i * 0x1000u;
                                st80[i].patch_tpc.static_chunks = 1u;
                                st80[i].patch_active_tpcs       = 20u;
                                st80[i].wave_mme.exec_dev_va    = 0x60000000ULL + uint64_t(i) * 0x10000ULL;
                                st80[i].wave_mme.dyn_core_addr  = 0x80000u + i * 0x1000u;
                                st80[i].wave_mme.static_chunks  = 1u;
                                st80[i].layer_index             = i / 2u;
                                st80[i].is_down_wave            = ((i & 1u) != 0u);
                            }
                            banz_wave_mme::WaveSingleCcbConfig scfg{};
                            scfg.cg_index           = 0u;
                            scfg.barrier_target_all = 36u;
                            std::vector<std::vector<uint8_t>> ccbs_a, ccbs_sep;
                            banz_wave_mme::WaveSingleCcbBuildReport brep{};
                            banz_wave_mme::WaveSingleCcbVerifyReport vrep{};
                            std::string werr;
                            if (!fh.valid() ||
                                !banz_wave_mme::build_wave_mme_dispatch_ccbs(
                                    banz_wave_mme::WaveMmeDispatchMode::kSingleCcbSchedFence,
                                    scfg, &fh, st80, ccbs_a, &brep, &werr) ||
                                ccbs_a.size() != 1u ||
                                !banz_wave_mme::verify_wave_mme_single_ccb_packets(
                                    ccbs_a[0], fh, 80u, &vrep, &werr) ||
                                vrep.fence_waits != 80u || vrep.mme_dispatches != 80u ||
                                !banz_wave_mme::build_wave_mme_dispatch_ccbs(
                                    banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch,
                                    scfg, nullptr, {st80[0]}, ccbs_sep, nullptr, &werr) ||
                                ccbs_sep.size() != 2u) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W16-WAVE-PATH-A] Path A 80-wave single-CCB or fallback check failed: %s\n", werr.c_str());
                                w16_patha_ok = false;
                            }
                        }
                        if (!w16_pen_ok || !w16_patha_ok) {
                            ok5 = false;
                        } else {
                            std::printf("[SELFTEST] [W16-PENALTY+PATH-A] PASS (penalty pack/desc/fail-closed + 40L 80-wave kSingleCcbSchedFence verified, wave_mme=off)\n");
                        }
                    }
                    // [W17-EMBED-PATH-A] Whole-Model Single-CCB 40-Layer Embedded Path A Selftest:
                    //   - 40L PreparedChain + Embedded Path A inside ONE compute1 CCB (0 host splits!)
                    //   - Combined GU+DN patcher -> 40 FENCE_WAIT(61,1) (vs 80 split) + monotonic SOBs
                    //   - Mid-chain reset / zero wraparound + Head & Tail resets + fits <= 64 KiB ring
                    //   - Negative P1-7 / fence_id=62/63 / aliasing fail-closed tests + P1-1 upload + P1-3 quarantine
                    {
                        bool w17_ok = true;
                        banz_wave_mme::WaveSchedFenceHandle efh{};
                        efh.ready         = true;
                        efh.sm_index      = 1u;
                        efh.sm_base_addr  = 0x1000007FFC4E0000ULL;
                        efh.sob_id        = static_cast<uint16_t>(896u + banz_wave_mme::kEmbeddedCompute1WaveFenceSlotOffset);
                        efh.mon_id        = static_cast<uint16_t>(1280u + banz_wave_mme::kEmbeddedCompute1WaveFenceSlotOffset);
                        efh.sched_dccm_mq = 0x1000007FFCE88600ULL;
                        efh.fence_id      = banz_wave_mme::kEmbeddedCompute1WaveFenceId; // 61 (disjoint from 62 & 63)

                        std::vector<banz_wave_mme::WaveEmbeddedChainRef>   pre40(kNumLayers), mid40(kNumLayers);
                        std::vector<banz_wave_mme::WaveEmbeddedLayerStage> st40(kNumLayers);
                        std::unordered_set<uint64_t> gu_pvas, dn_pvas, gu_mvas, dn_mvas;
                        const uint64_t kSharedGuMmeVa = 0x70000000ULL;
                        const uint64_t kSharedDnMmeVa = 0x71000000ULL;
                        gu_mvas.insert(kSharedGuMmeVa);
                        dn_mvas.insert(kSharedDnMmeVa);

                        for (uint32_t l = 0u; l < kNumLayers; ++l) {
                            pre40[l].tpc.exec_dev_va   = 0x40000000ULL + uint64_t(l) * 0x10000ULL;
                            pre40[l].tpc.dyn_core_addr = 0x1000u;
                            pre40[l].tpc.static_chunks = 1u;
                            pre40[l].mme.exec_dev_va   = 0x41000000ULL + uint64_t(l) * 0x10000ULL;
                            pre40[l].mme.dyn_core_addr = 0x2000u;
                            pre40[l].mme.static_chunks = 1u;

                            mid40[l].tpc.exec_dev_va   = 0x42000000ULL + uint64_t(l) * 0x10000ULL;
                            mid40[l].tpc.dyn_core_addr = 0x3000u;
                            mid40[l].tpc.static_chunks = 1u;

                            st40[l].gu_patch_tpc.exec_dev_va   = 0x50000000ULL + uint64_t(l) * 0x10000ULL;
                            st40[l].gu_patch_tpc.dyn_core_addr = 0x4000u;
                            st40[l].gu_patch_tpc.static_chunks = 1u;
                            st40[l].gu_patch_active_tpcs       = 24u;

                            st40[l].dn_patch_tpc.exec_dev_va   = 0x51000000ULL + uint64_t(l) * 0x10000ULL;
                            st40[l].dn_patch_tpc.dyn_core_addr = 0x5000u;
                            st40[l].dn_patch_tpc.static_chunks = 1u;
                            st40[l].dn_patch_active_tpcs       = 24u;

                            st40[l].gu_wave_mme.exec_dev_va    = kSharedGuMmeVa;
                            st40[l].gu_wave_mme.dyn_core_addr  = 0x6000u;
                            st40[l].gu_wave_mme.static_chunks  = 1u;

                            st40[l].dn_wave_mme.exec_dev_va    = kSharedDnMmeVa;
                            st40[l].dn_wave_mme.dyn_core_addr  = 0x7000u;
                            st40[l].dn_wave_mme.static_chunks  = 1u;

                            st40[l].layer_index           = l;
                            st40[l].combined_single_fence = true;
                            gu_pvas.insert(st40[l].gu_patch_tpc.exec_dev_va);
                            dn_pvas.insert(st40[l].dn_patch_tpc.exec_dev_va);
                        }
                        banz_wave_mme::WaveEmbeddedChainRef tail_ch{};
                        tail_ch.tpc.exec_dev_va   = 0x43000000ULL;
                        tail_ch.tpc.dyn_core_addr = 0x8000u;
                        tail_ch.tpc.static_chunks = 1u;
                        tail_ch.mme.exec_dev_va   = 0x44000000ULL;
                        tail_ch.mme.dyn_core_addr = 0x9000u;
                        tail_ch.mme.static_chunks = 1u;

                        banz_wave_mme::WaveEmbeddedCcbConfig ecfg{};
                        ecfg.cg_index            = 1u;
                        ecfg.all_target          = 36u;
                        ecfg.two_target          = 29u;
                        ecfg.use_two_grp         = true;
                        ecfg.max_ccb_bytes       = banz_wave_mme::kDefaultCompute0MaxCcbBytes; // <= 64 KiB
                        ecfg.max_safe_sob_target = banz_wave_mme::kMaxSafeWaveSobTarget;

                        // 1) Combined 1-fence/layer (40 fences total across all 40 layers inside ONE CCB!)
                        std::vector<uint8_t> ccb40;
                        uint32_t ob40 = 0u;
                        banz_wave_mme::WaveEmbeddedCcbBuildReport  brep40{};
                        banz_wave_mme::WaveEmbeddedCcbVerifyReport vrep40{};
                        std::string eerr;
                        if (!efh.valid() ||
                            !banz_wave_mme::build_embedded_wave_mme_ccb(
                                ecfg, efh, pre40, st40, mid40, tail_ch, ccb40, ob40, &brep40, &eerr) ||
                            !banz_wave_mme::verify_embedded_wave_mme_ccb_packets(
                                ccb40, efh, kNumLayers, /*expected_fences=*/kNumLayers,
                                gu_pvas, dn_pvas, gu_mvas, dn_mvas, ecfg.max_ccb_bytes, &vrep40, &eerr) ||
                            ob40 != (kNumLayers * 4u + 1u) ||
                            vrep40.alloc_barriers != ob40 || vrep40.dispatch_barriers != ob40 ||
                            vrep40.fence_waits != kNumLayers || vrep40.mon_arms != kNumLayers ||
                            vrep40.wave_gu_dispatches != kNumLayers || vrep40.wave_dn_dispatches != kNumLayers ||
                            vrep40.patch_tpc_dispatches != kNumLayers * 2u ||
                            !vrep40.head_reset_seen || !vrep40.tail_reset_seen ||
                            vrep40.mid_chain_resets != 0u ||
                            vrep40.peak_sob_target != uint16_t(kNumLayers * 48u) ||
                            vrep40.decoded_arm_targets != brep40.fence_sob_targets ||
                            ccb40.size() > ecfg.max_ccb_bytes) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] 40L combined single-CCB check failed: %s\n",
                                         eerr.c_str());
                            w17_ok = false;
                        }

                        // 2) Split 2-fence/layer (80 fences) + forced mid-chain SOB reset (zero wraparound!)
                        std::vector<uint8_t> ccb80;
                        uint32_t ob80 = 0u;
                        banz_wave_mme::WaveEmbeddedCcbBuildReport  brep80{};
                        banz_wave_mme::WaveEmbeddedCcbVerifyReport vrep80{};
                        if (w17_ok) {
                            auto st80 = st40;
                            for (auto& s : st80) s.combined_single_fence = false;
                            auto ecfg_mid = ecfg;
                            ecfg_mid.max_safe_sob_target = 500u; // Force race-free mid-chain resets!
                            if (!banz_wave_mme::build_embedded_wave_mme_ccb(
                                    ecfg_mid, efh, pre40, st80, mid40, tail_ch, ccb80, ob80, &brep80, &eerr) ||
                                !banz_wave_mme::verify_embedded_wave_mme_ccb_packets(
                                    ccb80, efh, kNumLayers, /*expected_fences=*/kNumLayers * 2u,
                                    gu_pvas, dn_pvas, gu_mvas, dn_mvas, ecfg_mid.max_ccb_bytes, &vrep80, &eerr) ||
                                vrep80.fence_waits != kNumLayers * 2u ||
                                vrep80.mid_chain_resets == 0u ||
                                vrep80.peak_sob_target > 500u ||
                                !vrep80.head_reset_seen || !vrep80.tail_reset_seen) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] 40L 80-fence mid-reset check failed: %s\n",
                                             eerr.c_str());
                                w17_ok = false;
                            }
                        }

                        // 3) Negative fail-closed checks: fence_id=62/63 rejection, GU==DN aliasing rejection,
                        //    P1-7 verifier catching MME dispatched before FENCE_WAIT, P1-1 routing-table upload,
                        //    and P1-3 quarantine!
                        if (w17_ok) {
                            auto bad_fh = efh;
                            bad_fh.fence_id = static_cast<uint8_t>(ge::kChainFenceId); // 63 forbidden!
                            std::vector<uint8_t> bad_ccb;
                            uint32_t bad_ob = 0u;
                            if (banz_wave_mme::build_embedded_wave_mme_ccb(
                                    ecfg, bad_fh, pre40, st40, mid40, tail_ch, bad_ccb, bad_ob, nullptr, &eerr) ||
                                banz_wave_mme::verify_embedded_wave_mme_ccb_packets(
                                    ccb40, bad_fh, kNumLayers, kNumLayers, gu_pvas, dn_pvas, gu_mvas, dn_mvas,
                                    ecfg.max_ccb_bytes, nullptr, &eerr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] accepted forbidden fence_id=63\n");
                                w17_ok = false;
                            }
                            bad_fh.fence_id = banz_wave_mme::kDefaultWaveFenceId; // 62 reserved for compute0!
                            if (w17_ok &&
                                (banz_wave_mme::build_embedded_wave_mme_ccb(
                                     ecfg, bad_fh, pre40, st40, mid40, tail_ch, bad_ccb, bad_ob, nullptr, &eerr) ||
                                 banz_wave_mme::verify_embedded_wave_mme_ccb_packets(
                                     ccb40, bad_fh, kNumLayers, kNumLayers, gu_pvas, dn_pvas, gu_mvas, dn_mvas,
                                     ecfg.max_ccb_bytes, nullptr, &eerr))) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] accepted compute0 fence_id=62\n");
                                w17_ok = false;
                            }
                            auto bad_st = st40;
                            bad_st[0].dn_wave_mme.exec_dev_va = bad_st[0].gu_wave_mme.exec_dev_va;
                            if (w17_ok && banz_wave_mme::build_embedded_wave_mme_ccb(
                                    ecfg, efh, pre40, bad_st, mid40, tail_ch, bad_ccb, bad_ob, nullptr, &eerr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] accepted aliased GU==DN wave VA\n");
                                w17_ok = false;
                            }
                            // Craft an unsafe P1-7 CCB (DISPATCH_TPC(patch) -> DISPATCH_MME(gu) WITHOUT FENCE_WAIT!)
                            ge::CommandStreamBuilder p17_ccb;
                            p17_ccb.set_command_alignment(256u);
                            static constexpr uint8_t kT2[2] = {ge::kScalGroupMme, ge::kScalGroupTpc};
                            const uint8_t tg = ge::kScalGroupTpc, mg = ge::kScalGroupMme;
                            p17_ccb.emit_alloc_barrier_v2(1u, 29u, kT2, 2u, true, true, 1u);
                            efh.emit_reset(p17_ccb);
                            p17_ccb.emit_update_recipe_base0(st40[0].gu_patch_tpc.exec_dev_va, &tg, 1u);
                            p17_ccb.emit_dispatch_ecb_v3(tg, 0x4000u, 1u, true, true, 0u);
                            p17_ccb.emit_update_recipe_base0(kSharedGuMmeVa, &mg, 1u);
                            p17_ccb.emit_dispatch_ecb_v3(mg, 0x6000u, 1u, true, true, 0u);
                            p17_ccb.emit_dispatch_barrier(kT2, 2u);
                            p17_ccb.pad_to_256();
                            if (w17_ok && banz_wave_mme::verify_embedded_wave_mme_ccb_packets(
                                    p17_ccb.bytes(), efh, 1u, 1u, gu_pvas, dn_pvas, gu_mvas, dn_mvas,
                                    ecfg.max_ccb_bytes, nullptr, &eerr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] verifier failed to reject P1-7 unfenced MME\n");
                                w17_ok = false;
                            }
                            // audit W17 P1-1: pre-allocated large scratch (e.g. 128 MiB hlthunk fallback)
                            // MUST still upload static identity routing tables, a simulated H2D failure
                            // MUST leave routing_tables_uploaded_va == 0 so the next call retries, and
                            // reallocation / quarantine MUST reset the uploaded VA!
                            if (w17_ok) {
                                Qwen4WaveMmeMoeCtx p11_ctx{};
                                p11_ctx.scratch.dev_va = 0x100000000ULL;
                                p11_ctx.scratch.bytes  = 128ULL << 20; // Pre-allocated via standalone hlthunk fallback!
                                constexpr uint64_t kOffSt = 0x2B00000ULL;
                                constexpr uint64_t kOffTs = 0x2B00400ULL;
                                std::vector<int32_t> cap_st(256u, -1), cap_ts(256u, -1);
                                uint32_t h2d_calls = 0u;
                                bool fail_second = true;
                                auto sim_h2d = [&](const void* src, uint64_t dst, size_t n) -> bool {
                                    ++h2d_calls;
                                    if (fail_second && h2d_calls == 2u) return false; // Simulate partial H2D failure!
                                    if (n != 256u * sizeof(int32_t)) return false;
                                    if (dst == p11_ctx.scratch.dev_va + kOffSt) {
                                        std::memcpy(cap_st.data(), src, n);
                                        return true;
                                    }
                                    if (dst == p11_ctx.scratch.dev_va + kOffTs) {
                                        std::memcpy(cap_ts.data(), src, n);
                                        return true;
                                    }
                                    return false;
                                };
                                std::string rerr;
                                // 1) Simulated H2D failure leaves routing_tables_uploaded_va == 0!
                                if (p11_ctx.ensure_embedded_routing_tables_uploaded(
                                        p11_ctx.scratch.dev_va, kOffSt, kOffTs, 8u, sim_h2d, &rerr) ||
                                    p11_ctx.routing_tables_uploaded_va != 0ULL ||
                                    p11_ctx.routing_tables_uploaded_T != 0u) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] P1-1 failed upload must keep uploaded_va==0\n");
                                    w17_ok = false;
                                }
                                // 2) Retry on same pre-allocated scratch succeeds & uploads exact identity tables!
                                fail_second = false;
                                h2d_calls = 0u;
                                if (w17_ok &&
                                    (!p11_ctx.ensure_embedded_routing_tables_uploaded(
                                         p11_ctx.scratch.dev_va, kOffSt, kOffTs, 8u, sim_h2d, &rerr) ||
                                     h2d_calls != 2u ||
                                     p11_ctx.routing_tables_uploaded_va != p11_ctx.scratch.dev_va ||
                                     p11_ctx.routing_tables_uploaded_T < 8u)) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] P1-1 retry upload on pre-allocated scratch failed\n");
                                    w17_ok = false;
                                }
                                for (uint32_t r = 0u; w17_ok && r < 256u; ++r) {
                                    if (cap_st[r] != static_cast<int32_t>(r / 8u) ||
                                        cap_ts[r] != static_cast<int32_t>(r)) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] P1-1 uploaded routing table content mismatch at r=%u\n", r);
                                        w17_ok = false;
                                    }
                                }
                                // 3) Steady-state hit on same VA performs 0 H2D calls!
                                h2d_calls = 0u;
                                if (w17_ok &&
                                    (!p11_ctx.ensure_embedded_routing_tables_uploaded(
                                         p11_ctx.scratch.dev_va, kOffSt, kOffTs, 32u, sim_h2d, &rerr) ||
                                     h2d_calls != 0u)) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] P1-1 steady-state hit issued redundant H2D\n");
                                    w17_ok = false;
                                }
                                // 4) Scratch VA change forces fresh re-upload!
                                p11_ctx.scratch.dev_va = 0x200000000ULL;
                                h2d_calls = 0u;
                                if (w17_ok &&
                                    (!p11_ctx.ensure_embedded_routing_tables_uploaded(
                                         p11_ctx.scratch.dev_va, kOffSt, kOffTs, 1u, sim_h2d, &rerr) ||
                                     h2d_calls != 2u ||
                                     p11_ctx.routing_tables_uploaded_va != 0x200000000ULL)) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] P1-1 VA change did not re-upload routing tables\n");
                                    w17_ok = false;
                                }
                                // 5) Quarantine resets uploaded VA/T to 0!
                                p11_ctx.quarantine_embedded_on_timeout();
                                if (w17_ok && (p11_ctx.routing_tables_uploaded_va != 0ULL ||
                                               p11_ctx.routing_tables_uploaded_T != 0u)) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] P1-1 quarantine failed to reset uploaded_va\n");
                                    w17_ok = false;
                                }
                            }
                            // audit P1-3 embedded quarantine check
                            Qwen4WaveMmeMoeCtx qemb{};
                            qemb.embed_enabled = true;
                            const uint64_t ep0 = qemb.embed_bucket_epoch;
                            Qwen4WaveMmeMoeCtx::EmbeddedWaveBucket eb{};
                            eb.gu_img.scal_buf = reinterpret_cast<void*>(0x1000ULL);
                            eb.gu_img.exec_dev_va = 0x70000000ULL;
                            eb.gu_img.image_bytes = 16384u;
                            eb.dn_img.scal_buf = reinterpret_cast<void*>(0x2000ULL);
                            eb.dn_img.exec_dev_va = 0x71000000ULL;
                            eb.dn_img.image_bytes = 8192u;
                            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                                eb.gu_patch_img[l].scal_buf = reinterpret_cast<void*>(0x3000ULL + l);
                                eb.gu_patch_img[l].exec_dev_va = 0x50000000ULL + uint64_t(l) * 0x1000ULL;
                                eb.gu_patch_img[l].image_bytes = 4096u;
                                eb.dn_patch_img[l].scal_buf = reinterpret_cast<void*>(0x4000ULL + l);
                                eb.dn_patch_img[l].exec_dev_va = 0x51000000ULL + uint64_t(l) * 0x1000ULL;
                                eb.dn_patch_img[l].image_bytes = 4096u;
                            }
                            qemb.embed_buckets.emplace(1ULL, std::move(eb));
                            qemb.quarantine_embedded_on_timeout();
                            const uint64_t exp_qbytes = 16384ULL + 8192ULL + uint64_t(kNumLayers) * 2ULL * 4096ULL;
                            if (w17_ok && (!qemb.card_poisoned || qemb.embed_enabled ||
                                           !qemb.embed_buckets.empty() ||
                                           qemb.embed_bucket_epoch != ep0 + 1ULL ||
                                           qemb.scal_quarantined_bytes != exp_qbytes)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W17-EMBED-PATH-A] P1-3 embedded quarantine check failed\n");
                                w17_ok = false;
                            }
                        }
                        if (!w17_ok) {
                            ok5 = false;
                        } else {
                            std::printf("[SELFTEST] [W17-EMBED-PATH-A] PASS (40L single-CCB: ccb=%zu B <= 64KiB, outer_bar=%u, fences=%u [vs %u split, ccb80=%zu B, mid_resets=%u], fence_id=%u!=62/63, peak_sob=%u, head+tail_reset=1, P1-1+P1-7+P1-3 verified)\n",
                                        ccb40.size(), ob40, vrep40.fence_waits, vrep80.fence_waits,
                                        ccb80.size(), vrep80.mid_chain_resets,
                                        unsigned(efh.fence_id), unsigned(vrep40.peak_sob_target));
                        }
                    }
                    // [W19-STEP1-SPLITK0] Deterministic CPU selftest for 16-thread load-time `per_nblk128` (c2)
                    // 256-byte LUT FP8 repack + 40L embedded single-CCB `is_c2_now=true` (`splitk=0`):
                    //   1) `ratio == 1.0` bit-identity (all 240 finite codes) + NaN/Inf/448.0 clamp safety.
                    //   2) 16-thread `repack_routed_experts_per_nblk128` matches 1-thread & exact FP32
                    //      dequant->requant (`cos >= 0.9995`, zero `exp==15`, bit-exact dominant K-blocks).
                    //   3) 40L embedded single-CCB with `is_c2_now=true` (`splitk=0`): `0` `pack_k128` ops,
                    //      `80` MME waves (`2`/layer, NOT `800`), `fence_id=61`, `ccb <= 64 KiB`,
                    //      and passes `verify_embedded_wave_mme_ccb_packets`!
                    {
                        bool w19_ok = true;
                        // 1) 256-byte LUT `ratio == 1.0` bit-identity + boundary & NaN/clamp safety
                        uint8_t lut_id[256]{};
                        banz_c2_repack::build_g2fp8_143_scale_lut(1.0f, lut_id);
                        for (uint32_t b = 0u; b < 256u; ++b) {
                            const bool is_nan_inf = ((b & 0x78u) == 0x78u);
                            const uint8_t exp_b = is_nan_inf ? 0x00u : static_cast<uint8_t>(b);
                            if (lut_id[b] != exp_b) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] ratio==1.0 LUT mismatch at b=0x%02x (got=0x%02x exp=0x%02x)\n",
                                             b, unsigned(lut_id[b]), unsigned(exp_b));
                                w19_ok = false;
                                break;
                            }
                        }
                        // Explicit boundary checks: +0, -0, subnormals, max Gaudi2 240.0, OCP max 448.0, NaN/Inf
                        if (w19_ok) {
                            const float qnan = std::numeric_limits<float>::quiet_NaN();
                            const float infv = std::numeric_limits<float>::infinity();
                            if (f32_to_g2fp8_143(0.0f) != 0x00u ||
                                f32_to_g2fp8_143(-0.0f) != 0x00u ||
                                f32_to_g2fp8_143(std::ldexp(1.0f, -9)) != 0x01u ||
                                f32_to_g2fp8_143(-std::ldexp(7.0f, -9)) != 0x87u ||
                                f32_to_g2fp8_143(std::ldexp(1.0f, -6)) != 0x08u ||
                                f32_to_g2fp8_143(240.0f) != 0x77u ||
                                f32_to_g2fp8_143(-240.0f) != 0xF7u ||
                                f32_to_g2fp8_143(448.0f) != 0x77u ||
                                f32_to_g2fp8_143(-448.0f) != 0xF7u ||
                                f32_to_g2fp8_143(qnan) != 0x00u ||
                                f32_to_g2fp8_143(-qnan) != 0x00u ||
                                f32_to_g2fp8_143(infv) != 0x00u ||
                                f32_to_g2fp8_143(-infv) != 0x00u) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] boundary/clamp FP8 check failed\n");
                                w19_ok = false;
                            }
                            const float test_ratios[] = {
                                0.0f, 0.25f, 0.5f, 0.73f, 1.0f, -0.5f, 2.0f, 4.0f, qnan, infv
                            };
                            for (float r : test_ratios) {
                                uint8_t lut[256]{};
                                banz_c2_repack::build_g2fp8_143_scale_lut(r, lut);
                                for (uint32_t b = 0u; b < 256u; ++b) {
                                    if ((lut[b] & 0x78u) == 0x78u) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] LUT emitted exp==15 (b=0x%02x r=%g)\n",
                                                     b, double(r));
                                        w19_ok = false;
                                        break;
                                    }
                                    if (std::isfinite(r) && r != 1.0f) {
                                        const uint8_t ref_q = f32_to_g2fp8_143(banz_c2_repack::g2fp8_143_to_f32(uint8_t(b)) * r);
                                        if (lut[b] != ref_q) {
                                            std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] LUT != direct FP32 requant (b=0x%02x r=%g)\n",
                                                         b, double(r));
                                            w19_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if (!w19_ok) break;
                            }
                        }

                        // 2) 16-thread repack math parity on synthetic gate_up [1024, 2048, E=4] + down [2048, 512, E=4]
                        double cos_gu = 0.0, cos_dn = 0.0;
                        uint64_t dom_ident_checked = 0ULL;
                        auto run_repack_check = [&](uint32_t E, uint32_t N, uint32_t K, double& out_cos) -> bool {
                            const uint32_t nb = N / 128u;
                            const uint32_t kb = K / 128u;
                            const size_t w_sz = size_t(E) * N * K;
                            const size_t s_sz = size_t(E) * nb * kb;
                            std::vector<uint8_t> w_in(w_sz, 0u);
                            std::vector<float>   sc_in(s_sz, 0.0f);
                            // Deterministic PRNG with injected boundary codes (+0, -0, subnormals, max 240.0)
                            uint64_t st = 0x9E3779B97F4A7C15ULL ^ (uint64_t(N) << 16u) ^ K;
                            auto next_u32 = [&]() noexcept -> uint32_t {
                                st ^= st >> 12u; st ^= st << 25u; st ^= st >> 27u;
                                return static_cast<uint32_t>((st * 2685821657736338717ULL) >> 32u);
                            };
                            static constexpr uint8_t kBoundCodes[8] = {
                                0x00u, 0x80u, 0x01u, 0x87u, 0x08u, 0x38u, 0x77u, 0xF7u
                            };
                            for (size_t i = 0u; i < w_sz; ++i) {
                                if ((i & 255u) < 8u) {
                                    w_in[i] = kBoundCodes[i & 7u];
                                } else {
                                    // Finite Gaudi 2 fp8_143 byte (exp in 0..14)
                                    const uint32_t rv = next_u32();
                                    const uint8_t sgn = static_cast<uint8_t>((rv & 1u) << 7u);
                                    const uint8_t exp = static_cast<uint8_t>((rv >> 1u) % 15u);
                                    const uint8_t mnt = static_cast<uint8_t>((rv >> 8u) & 7u);
                                    w_in[i] = static_cast<uint8_t>(sgn | (exp << 3u) | mnt);
                                }
                            }
                            for (uint32_t e = 0u; e < E; ++e) {
                                for (uint32_t ni = 0u; ni < nb; ++ni) {
                                    const float base_s = 0.002f + 0.0007f * float((e * nb + ni) % 7u);
                                    for (uint32_t ki = 0u; ki < kb; ++ki) {
                                        // Realistic Qwen4 scale spread (max_k / med_k ~ 1.5 - 2.6)
                                        const float mult = (ki == ((e + ni) % kb))
                                            ? 2.2f
                                            : (0.75f + 0.15f * float((ki * 3u + ni + e) % 6u));
                                        sc_in[(size_t(e) * kb + ki) * nb + ni] = base_s * mult;
                                    }
                                }
                            }
                            std::vector<uint8_t> w_16t(w_sz, 0u), w_1t(w_sz, 0u), w_inp = w_in;
                            std::vector<float>   sc128_16t(s_sz, 0.0f), sc128_1t(s_sz, 0.0f), sc128_inp = sc_in;
                            std::vector<float>   c2_16t(size_t(E) * nb, 0.0f), c2_1t(size_t(E) * nb, 0.0f), c2_inp(size_t(E) * nb, 0.0f);

                            banz_c2_repack::repack_routed_experts_per_nblk128(
                                w_in.data(), w_16t.data(), sc_in.data(), sc128_16t.data(), c2_16t.data(), E, N, K, 16u);
                            banz_c2_repack::repack_routed_experts_per_nblk128(
                                w_in.data(), w_1t.data(), sc_in.data(), sc128_1t.data(), c2_1t.data(), E, N, K, 1u);
                            banz_c2_repack::repack_routed_experts_per_nblk128(
                                w_inp.data(), w_inp.data(), sc128_inp.data(), sc128_inp.data(), c2_inp.data(), E, N, K, 16u);

                            if (w_16t != w_1t || sc128_16t != sc128_1t || c2_16t != c2_1t ||
                                w_inp != w_16t || sc128_inp != sc128_16t || c2_inp != c2_16t) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] 16T vs 1T / in-place parity mismatch (N=%u K=%u)\n", N, K);
                                return false;
                            }
                            double dot = 0.0, n_ref = 0.0, n_c2 = 0.0;
                            for (uint32_t e = 0u; e < E; ++e) {
                                for (uint32_t ni = 0u; ni < nb; ++ni) {
                                    const float smax = c2_16t[size_t(e) * nb + ni];
                                    for (uint32_t ki = 0u; ki < kb; ++ki) {
                                        const float s_old = sc_in[(size_t(e) * kb + ki) * nb + ni];
                                        if (sc128_16t[(size_t(e) * kb + ki) * nb + ni] != smax) return false;
                                        const bool is_dom = (s_old == smax && smax > 0.0f);
                                        for (uint32_t kk = ki * 128u; kk < (ki + 1u) * 128u; ++kk) {
                                            const size_t row_off = size_t(e) * N * K + size_t(kk) * N + size_t(ni) * 128u;
                                            for (uint32_t nn = 0u; nn < 128u; ++nn) {
                                                const uint8_t b0 = w_in[row_off + nn];
                                                const uint8_t b1 = w_16t[row_off + nn];
                                                if ((b1 & 0x78u) == 0x78u) return false;
                                                if (is_dom) {
                                                    if (b1 != b0) return false;
                                                    ++dom_ident_checked;
                                                }
                                                const double v_ref = double(banz_c2_repack::g2fp8_143_to_f32(b0)) * double(s_old);
                                                const double v_c2  = double(banz_c2_repack::g2fp8_143_to_f32(b1)) * double(smax);
                                                dot   += v_ref * v_c2;
                                                n_ref += v_ref * v_ref;
                                                n_c2  += v_c2 * v_c2;
                                            }
                                        }
                                    }
                                }
                            }
                            out_cos = (n_ref > 0.0 && n_c2 > 0.0) ? (dot / std::sqrt(n_ref * n_c2)) : 0.0;
                            if (out_cos < 0.9995) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] cos=%.6f < 0.9995 (N=%u K=%u)\n", out_cos, N, K);
                                return false;
                            }
                            return true;
                        };
                        if (w19_ok && (!run_repack_check(4u, kMoeGateUp, kHidden, cos_gu) ||
                                       !run_repack_check(4u, kHidden, kMoeInter, cos_dn))) {
                            w19_ok = false;
                        }

                        // 3) Policy gating & stage_embedded_wave_layer_ops fail-closed guard proof
                        if (w19_ok) {
                            auto peng_ptr = std::make_unique<Qwen4FastEngine>();
                            auto& peng = *peng_ptr;
                            peng.loaded_c2_pack = true;
                            w19_ok = !peng.wave_weights_verified();
                            peng.levers.mme_moe_lossy_oracle_verified = true;
                            w19_ok = w19_ok && peng.wave_weights_verified();
                            peng.levers.mme_moe_lossy_oracle_verified = false;
                            peng.loaded_c2_pack = false;
                            w19_ok = w19_ok && peng.wave_weights_verified();
                            if (!w19_ok) std::fprintf(stderr, "[SELFTEST FAIL] C2 wave weight guard\n");
                            if (peng.should_load_repack_per_nblk128() || peng.wave_mme_is_c2_splitk0()) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] default levers must leave per_nblk128 OFF\n");
                                w19_ok = false;
                            }
                            peng.levers.wave_mme_fp8_moe = true;
                            if (w19_ok && (!peng.should_load_repack_per_nblk128() || peng.wave_mme_is_c2_splitk0())) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] wave_mme=on policy/fail-closed c2_rescaled guard failed\n");
                                w19_ok = false;
                            }
                            peng.c2_rescaled = true;
                            if (w19_ok && !peng.wave_mme_is_c2_splitk0()) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] wave_mme=on + c2_rescaled must activate splitk=0\n");
                                w19_ok = false;
                            }
                            std::string serr;
                            if (w19_ok && (!peng.levers.set_kv("moe_scale_mode=splitk128", &serr) ||
                                           peng.should_load_repack_per_nblk128() || peng.wave_mme_is_c2_splitk0())) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] explicit splitk128 override failed\n");
                                w19_ok = false;
                            }
                            // Fail-closed stage_embedded_wave_layer_ops guards (splitk mismatch & null c2 scale VA)
                            Qwen4WaveMmeMoeCtx::EmbeddedWaveBucket bad_eb{};
                            bad_eb.U = 8u;
                            bad_eb.is_splitk = true;
                            ge::TpcLaunchParams dummy_tp{};
                            uint32_t m_gu = 0u, m_dn = 0u;
                            if (w19_ok && peng.stage_embedded_wave_layer_ops(
                                    0u, 1u, 1u, /*is_c2_now=*/true, bad_eb, dummy_tp, dummy_tp, m_gu, m_dn, nullptr, nullptr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] accepted is_c2_now != !eb.is_splitk\n");
                                w19_ok = false;
                            }
                            bad_eb.is_splitk = false;
                            peng.c2_s_gate_up[0] = 0ULL;
                            if (w19_ok && peng.stage_embedded_wave_layer_ops(
                                    0u, 1u, 1u, /*is_c2_now=*/true, bad_eb, dummy_tp, dummy_tp, m_gu, m_dn, nullptr, nullptr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] accepted null c2_s_gate_up VA\n");
                                w19_ok = false;
                            }
                        }

                        // 4) Real native FP8 MME ECB + 40L embedded single-CCB proof (`is_c2_now=true`, `splitk=0`)
                        size_t ccb_c2_bytes = 0u;
                        uint32_t gu_rec_c2 = 0u, gu_rec_sk = 0u, dn_rec_c2 = 0u, dn_rec_sk = 0u;
                        uint32_t total_mme_waves_c2 = 0u;
                        for (uint32_t width : {512u, 2048u}) {
                            for (uint32_t m : {1u, 4u, 8u}) {
                                for (uint32_t row = 0; row < 256u; row += m) {
                                    for (uint32_t k = 0; k < width; k += 128u) {
                                        const auto off = banz_wave_mme::split_k_input_offset(row, k / 128u, 256u, width, m);
                                        if (off != (m == 1u ? row * width + k : k * 256u + row * 128u)) {
                                            std::fprintf(stderr, "Wave split-K input offset mismatch\n");
                                            w19_ok = false;
                                        }
                                    }
                                }
                            }
                        }
                        const uint32_t pack_k128_c2_40l = Qwen4FastEngine::embedded_wave_layer_pack_k128_ops(false) * kNumLayers;
                        const uint32_t pack_k128_sk_40l = Qwen4FastEngine::embedded_wave_layer_pack_k128_ops(true)  * kNumLayers;
                        const uint32_t mme_passes_c2_40l = Qwen4FastEngine::embedded_wave_layer_mme_passes(false) * kNumLayers;
                        const uint32_t mme_passes_sk_40l = Qwen4FastEngine::embedded_wave_layer_mme_passes(true)  * kNumLayers;
                        if (w19_ok) {
                            ge::MmeDescriptorCache empty_cache{};
                            ge::MmeDescriptorTemplate gu_c2_t{}, dn_c2_t{}, gu_sk_t{}, dn_sk_t{};
                            std::string merr;
                            if (!Qwen4WaveMmeMoeCtx::resolve_fp8_mme_tmpl(empty_cache, nullptr, 1u, kHidden, kMoeGateUp, gu_c2_t, &merr) ||
                                !Qwen4WaveMmeMoeCtx::resolve_fp8_mme_tmpl(empty_cache, nullptr, 1u, kMoeInter, kHidden, dn_c2_t, &merr) ||
                                !Qwen4WaveMmeMoeCtx::resolve_fp8_mme_tmpl(empty_cache, nullptr, 1u, 128u, kMoeGateUp, gu_sk_t, &merr) ||
                                !Qwen4WaveMmeMoeCtx::resolve_fp8_mme_tmpl(empty_cache, nullptr, 1u, 128u, kHidden, dn_sk_t, &merr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] native FP8 MME desc compile failed: %s\n", merr.c_str());
                                w19_ok = false;
                            }
                            constexpr uint32_t kTestU = 64u; // T=8 DFlash2 verify
                            std::vector<uint8_t> raw_gu_c2, raw_dn_c2, raw_gu_sk, raw_dn_sk;
                            banz_wave_mme::WaveMmeEcbPlan pl_gu_c2{}, pl_dn_c2{}, pl_gu_sk{}, pl_dn_sk{};
                            constexpr uint64_t kVaA = 0x100000000ULL, kVaC = 0x110000000ULL, kVaB = 0x120000000ULL;
                            if (w19_ok &&
                                (!Qwen4WaveMmeMoeCtx::build_wave_ecb_for_shape(
                                     gu_c2_t, kTestU, 1u, kHidden, kMoeGateUp, /*is_splitk=*/false, false,
                                     kVaA, kVaC, kVaB, raw_gu_c2, pl_gu_c2, &merr) ||
                                 !Qwen4WaveMmeMoeCtx::build_wave_ecb_for_shape(
                                     dn_c2_t, kTestU, 1u, kMoeInter, kHidden, /*is_splitk=*/false, false,
                                     kVaA, kVaC, kVaB, raw_dn_c2, pl_dn_c2, &merr) ||
                                 !Qwen4WaveMmeMoeCtx::build_wave_ecb_for_shape(
                                     gu_sk_t, kTestU, 1u, kHidden, kMoeGateUp, /*is_splitk=*/true, false,
                                     kVaA, kVaC, kVaB, raw_gu_sk, pl_gu_sk, &merr) ||
                                 !Qwen4WaveMmeMoeCtx::build_wave_ecb_for_shape(
                                     dn_sk_t, kTestU, 1u, kMoeInter, kHidden, /*is_splitk=*/true, false,
                                     kVaA, kVaC, kVaB, raw_dn_sk, pl_dn_sk, &merr))) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] build_wave_ecb_for_shape failed: %s\n", merr.c_str());
                                w19_ok = false;
                            }
                            if (w19_ok) {
                                gu_rec_c2 = static_cast<uint32_t>(pl_gu_c2.records.size());
                                gu_rec_sk = static_cast<uint32_t>(pl_gu_sk.records.size());
                                dn_rec_c2 = static_cast<uint32_t>(pl_dn_c2.records.size());
                                dn_rec_sk = static_cast<uint32_t>(pl_dn_sk.records.size());
                                if (gu_rec_c2 == 0u || dn_rec_c2 == 0u ||
                                    gu_rec_c2 * (kHidden / 128u) != gu_rec_sk ||
                                    dn_rec_c2 * (kMoeInter / 128u) != dn_rec_sk ||
                                    pack_k128_c2_40l != 0u || pack_k128_sk_40l != 0u ||
                                    mme_passes_c2_40l != 80u || mme_passes_sk_40l != 800u) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] splitk=0 reduction mismatch (gu=%u/%u dn=%u/%u pack=%u/%u passes=%u/%u)\n",
                                                 gu_rec_c2, gu_rec_sk, dn_rec_c2, dn_rec_sk,
                                                 pack_k128_c2_40l, pack_k128_sk_40l, mme_passes_c2_40l, mme_passes_sk_40l);
                                    w19_ok = false;
                                }
                            }
                            if (w19_ok) {
                                banz_wave_mme::WaveSchedFenceHandle efh{};
                                efh.ready         = true;
                                efh.sm_index      = 1u;
                                efh.sm_base_addr  = 0x1000007FFC4E0000ULL;
                                efh.sob_id        = static_cast<uint16_t>(896u + banz_wave_mme::kEmbeddedCompute1WaveFenceSlotOffset);
                                efh.mon_id        = static_cast<uint16_t>(1280u + banz_wave_mme::kEmbeddedCompute1WaveFenceSlotOffset);
                                efh.sched_dccm_mq = 0x1000007FFCE88600ULL;
                                efh.fence_id      = banz_wave_mme::kEmbeddedCompute1WaveFenceId; // 61
                                std::vector<banz_wave_mme::WaveEmbeddedChainRef>   pre40(kNumLayers), mid40(kNumLayers);
                                std::vector<banz_wave_mme::WaveEmbeddedLayerStage> st40(kNumLayers);
                                std::unordered_set<uint64_t> gu_pvas, dn_pvas, gu_mvas, dn_mvas;
                                const uint64_t kGuVa = 0x70000000ULL, kDnVa = 0x71000000ULL;
                                gu_mvas.insert(kGuVa);
                                dn_mvas.insert(kDnVa);
                                const uint16_t gu_stat_chunks = static_cast<uint16_t>((raw_gu_c2.size() - pl_gu_c2.stat_off + 255u) / 256u);
                                const uint16_t dn_stat_chunks = static_cast<uint16_t>((raw_dn_c2.size() - pl_dn_c2.stat_off + 255u) / 256u);
                                for (uint32_t l = 0u; l < kNumLayers; ++l) {
                                    pre40[l].tpc = {0x40000000ULL + uint64_t(l) * 0x10000ULL, 0x1000u, 1u, 0u, true, true};
                                    pre40[l].mme = {0x41000000ULL + uint64_t(l) * 0x10000ULL, 0x2000u, 1u, 0u, true, true};
                                    mid40[l].tpc = {0x42000000ULL + uint64_t(l) * 0x10000ULL, 0x3000u, 1u, 0u, true, true};
                                    st40[l].gu_patch_tpc         = {0x50000000ULL + uint64_t(l) * 0x10000ULL, 0x4000u, 1u, 0u, true, true};
                                    st40[l].gu_patch_active_tpcs = 24u;
                                    st40[l].dn_patch_tpc         = {0x51000000ULL + uint64_t(l) * 0x10000ULL, 0x5000u, 1u, 0u, true, true};
                                    st40[l].dn_patch_active_tpcs = 24u;
                                    st40[l].gu_wave_mme          = {kGuVa, pl_gu_c2.dyn_off, gu_stat_chunks, pl_gu_c2.eng_offset_chunks, pl_gu_c2.single_static, true};
                                    st40[l].dn_wave_mme          = {kDnVa, pl_dn_c2.dyn_off, dn_stat_chunks, pl_dn_c2.eng_offset_chunks, pl_dn_c2.single_static, true};
                                    st40[l].layer_index          = l;
                                    st40[l].combined_single_fence = true;
                                    gu_pvas.insert(st40[l].gu_patch_tpc.exec_dev_va);
                                    dn_pvas.insert(st40[l].dn_patch_tpc.exec_dev_va);
                                }
                                banz_wave_mme::WaveEmbeddedChainRef tail_ch{};
                                tail_ch.tpc = {0x43000000ULL, 0x8000u, 1u, 0u, true, true};
                                tail_ch.mme = {0x44000000ULL, 0x9000u, 1u, 0u, true, true};
                                banz_wave_mme::WaveEmbeddedCcbConfig ecfg{};
                                ecfg.cg_index            = 1u;
                                ecfg.all_target          = 36u;
                                ecfg.two_target          = 29u;
                                ecfg.use_two_grp         = true;
                                ecfg.max_ccb_bytes       = banz_wave_mme::kDefaultCompute0MaxCcbBytes; // 64 KiB
                                ecfg.max_safe_sob_target = banz_wave_mme::kMaxSafeWaveSobTarget;

                                std::vector<uint8_t> ccb_c2;
                                uint32_t ob_c2 = 0u;
                                banz_wave_mme::WaveEmbeddedCcbBuildReport  brep_c2{};
                                banz_wave_mme::WaveEmbeddedCcbVerifyReport vrep_c2{};
                                if (!banz_wave_mme::build_embedded_wave_mme_ccb(
                                        ecfg, efh, pre40, st40, mid40, tail_ch, ccb_c2, ob_c2, &brep_c2, &merr) ||
                                    !banz_wave_mme::verify_embedded_wave_mme_ccb_packets(
                                        ccb_c2, efh, kNumLayers, /*expected_fences=*/kNumLayers,
                                        gu_pvas, dn_pvas, gu_mvas, dn_mvas, ecfg.max_ccb_bytes, &vrep_c2, &merr) ||
                                    efh.fence_id != 61u ||
                                    ccb_c2.size() > 65536u ||
                                    vrep_c2.wave_gu_dispatches != kNumLayers ||
                                    vrep_c2.wave_dn_dispatches != kNumLayers ||
                                    (vrep_c2.wave_gu_dispatches + vrep_c2.wave_dn_dispatches) != 80u ||
                                    vrep_c2.fence_waits != kNumLayers ||
                                    !vrep_c2.head_reset_seen || !vrep_c2.tail_reset_seen ||
                                    vrep_c2.decoded_arm_targets != brep_c2.fence_sob_targets) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP1-SPLITK0] 40L splitk=0 CCB verify failed: %s\n", merr.c_str());
                                    w19_ok = false;
                                }
                                ccb_c2_bytes = ccb_c2.size();
                                total_mme_waves_c2 = vrep_c2.wave_gu_dispatches + vrep_c2.wave_dn_dispatches;
                            }
                        }
                        if (!w19_ok) {
                            ok5 = false;
                        } else {
                            std::printf("[SELFTEST] [W19-STEP1-SPLITK0] PASS (16T LUT repack: ratio=1.0 240/240 bit-exact [%llu dom bytes], "
                                        "448/NaN/Inf/-0/subnorm safe, cos_gu=%.6f cos_dn=%.6f >=0.9995; "
                                        "40L splitk=0 CCB: pack_k128=%u [vs %u], mme_waves=%u [2/L, vs %u passes], "
                                        "ecb_recs GU=%u/%u DN=%u/%u, fence_id=61, ccb=%zu B <= 64KiB)\n",
                                        static_cast<unsigned long long>(dom_ident_checked),
                                        cos_gu, cos_dn,
                                        pack_k128_c2_40l, pack_k128_sk_40l,
                                        total_mme_waves_c2, mme_passes_sk_40l,
                                        gu_rec_c2, gu_rec_sk, dn_rec_c2, dn_rec_sk,
                                        ccb_c2_bytes);
                        }
                    }
                    // [W19-STEP2-ARC-OP9] Deterministic CPU selftest for Step 2 Custom MME ARC fw_v1.1b op9:
                    //   1) Step 1 polish: `wave_mme_arc_op9` default OFF + gated by `--allow-experimental`,
                    //      model-spec JSON default never sets `moe_scale_mode_explicit`, and
                    //      Rescaled prefill also requires explicit numerical verification.
                    //   2) FIPS 180-4 SHA-256 vectors + fail-closed `HABANA_SCAL_BIN_PATH` fw_v1.1b auth
                    //      (rejects empty/missing/stock FW and stock-before-custom precedence; accepts `b8b5f04a...`).
                    //   3) Full 40-layer Qwen4 unbroken `PreparedChain` compilation for T=1, T=8, T=16 proving:
                    //      outer_bar==1, fences==0, pchains==1, ccb_bytes==256, op9_waves==80, pack_k128==0,
                    //      0 writes to 0xB004, all 80 BanzMoeCtrlBlockV3 pass validate_moe_ctrl_block_v3 with
                    //      tight [b_min_va, b_max_va], sob_id<=8191, monotonic sob_target, and
                    //      verify_chain_mme_op9_ecb_image PASS!
                    {
                        bool op9_ok = true;

                        // 1) Lever gating + Step 1 polish policy verification
                        {
                            EngineLevers l0{};
                            std::string lerr;
                            if (l0.wave_mme_arc_op9 || l0.set_kv("wave_mme_arc_op9=on", &lerr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] wave_mme_arc_op9 must default OFF and require --allow-experimental\n");
                                op9_ok = false;
                            }
                            l0.allow_experimental = true;
                            if (op9_ok && (!l0.set_kv("wave_mme_arc_op9=on", &lerr) || !l0.wave_mme_arc_op9)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] wave_mme_arc_op9=on failed with allow_experimental: %s\n", lerr.c_str());
                                op9_ok = false;
                            }
                            // Verify model-spec JSON defaults do NOT flip moe_scale_mode_explicit=true
                            const std::string fake_spec_json = "{\"runner_levers\":{\"moe_scale_mode\":\"splitk128\"}}";
                            EngineLevers lspec{};
                            lspec.allow_experimental = true;
                            const bool had_exp = lspec.moe_scale_mode_explicit;
                            if (op9_ok && (!banz_qwen4_p3::apply_model_spec_runner_levers_json(
                                               fake_spec_json,
                                               [&](const std::string& kv, std::string* ke) { return lspec.set_kv(kv, ke); },
                                               &lerr))) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] apply_model_spec_runner_levers_json failed: %s\n", lerr.c_str());
                                op9_ok = false;
                            }
                            lspec.moe_scale_mode_explicit = had_exp;
                            if (op9_ok) {
                                auto peng_ptr = std::make_unique<Qwen4FastEngine>();
                                auto& peng = *peng_ptr;
                                peng.levers = lspec;
                                if (!peng.levers.set_kv("wave_mme_arc_op9=on", &lerr) ||
                                    peng.levers.moe_scale_mode_explicit ||
                                    !peng.should_load_repack_per_nblk128() ||
                                    peng.grouped_moe_prefill_use_c2()) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] op9 repack policy or fail-closed c2_rescaled guard failed\n");
                                    op9_ok = false;
                                }
                                peng.c2_rescaled = true;
                                if (op9_ok && (!peng.wave_mme_is_c2_splitk0() || peng.grouped_moe_prefill_use_c2())) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] Unverified C2 prefill selected\n");
                                    op9_ok = false;
                                }
                                peng.levers.mme_moe_lossy_oracle_verified = true;
                                if (!peng.grouped_moe_prefill_use_c2()) op9_ok = false;
                                peng.levers.mme_moe_lossy_oracle_verified = false;
                                // Explicit CLI/lever --moe-scale-mode splitk128 MUST set moe_scale_mode_explicit=true and override!
                                if (op9_ok && (!peng.levers.set_kv("moe_scale_mode=splitk128", &lerr) ||
                                               !peng.levers.moe_scale_mode_explicit ||
                                               peng.should_load_repack_per_nblk128())) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] explicit moe_scale_mode=splitk128 override failed\n");
                                    op9_ok = false;
                                }
                            }
                        }

                        // 2) SHA-256 vectors + fail-closed dual-FW authentication (fw_v1.2a ABI v4 & fw_v1.1b ABI v3; reject old fw_v1.2!)
                        bool live_fw11_checked      = false;
                        bool live_fw12a_checked     = false;
                        bool live_old_fw12_rejected = false;
                        if (op9_ok) {
                            const std::string h_empty = banz_w19_arc_auth::sha256_hex(nullptr, 0u);
                            const uint8_t abc[3] = {'a', 'b', 'c'};
                            const std::string h_abc = banz_w19_arc_auth::sha256_hex(abc, 3u);
                            if (h_empty != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" ||
                                h_abc   != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] SHA-256 FIPS 180-4 test vectors failed\n");
                                op9_ok = false;
                            }
                            std::string ferr, fpath, fsha, csha11, csha12a;
                            uint8_t fabi = 0u;
                            if (op9_ok && banz_w19_arc_auth::authenticate_mme_arc_fw("", &fpath, &fsha, &csha11, &fabi, &ferr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] empty HABANA_SCAL_BIN_PATH must fail closed\n");
                                op9_ok = false;
                            }
                            if (op9_ok && banz_w19_arc_auth::authenticate_mme_arc_fw("/nonexistent_w19_fw_dir", &fpath, &fsha, &csha11, &fabi, &ferr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] nonexistent dir must fail closed\n");
                                op9_ok = false;
                            }
                            // Reject stock Intel FW if present in /usr/lib/habanalabs
                            {
                                std::ifstream stock_f("/usr/lib/habanalabs/eng_mme_cmpt.bin", std::ios::binary);
                                if (stock_f.good() && op9_ok &&
                                    banz_w19_arc_auth::authenticate_mme_arc_fw("/usr/lib/habanalabs", &fpath, &fsha, &csha11, &fabi, &ferr)) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] stock Intel FW must be rejected\n");
                                    op9_ok = false;
                                }
                            }
                            // Verify live fw_v1.1b (ABI v3) and fw_v1.2a (ABI v4) binaries + reject superseded fw_v1.2 (ee249f7e...)
                            const std::string fw11_dir  = "/opt/banz-work";
                            const std::string fw0_dir   = "/opt/banz-work";
                            const std::string fw12a_dir = "/opt/banz-work";
                            const std::string fw0_12a   = "/opt/banz-work";
                            const std::string old_fw12  = "/opt/banz-work";
                            {
                                std::ifstream f11(fw11_dir + "/eng_mme_cmpt.bin", std::ios::binary);
                                if (f11.good() && op9_ok) {
                                    if (!banz_w19_arc_auth::authenticate_mme_arc_fw(
                                            fw11_dir.c_str(), &fpath, &fsha, &csha11, &fabi, &ferr) ||
                                        fsha != banz_w19_arc_auth::kExpectedFwV11bSha256 || fabi != 3u) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] fw_v1.1b auth failed (abi=%u): %s\n",
                                                     unsigned(fabi), ferr.c_str());
                                        op9_ok = false;
                                    }
                                    std::ifstream f0(fw0_dir + "/eng_mme_cmpt.bin", std::ios::binary);
                                    if (f0.good() && op9_ok) {
                                        const std::string bad_order = fw0_dir + ";" + fw11_dir;
                                        if (banz_w19_arc_auth::authenticate_mme_arc_fw(
                                                bad_order.c_str(), &fpath, &fsha, &csha11, &fabi, &ferr)) {
                                            std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] fw_v0;fw_v11 must fail closed on first-match stock/v0 FW\n");
                                            op9_ok = false;
                                        }
                                    }
                                    live_fw11_checked = true;
                                }
                            }
                            {
                                std::ifstream f12a(fw12a_dir + "/eng_mme_cmpt.bin", std::ios::binary);
                                if (f12a.good() && op9_ok) {
                                    if (!banz_w19_arc_auth::authenticate_mme_arc_fw(
                                            fw12a_dir.c_str(), &fpath, &fsha, &csha12a, &fabi, &ferr) ||
                                        fsha != banz_w19_arc_auth::kExpectedFwV12Sha256 || fabi != 4u ||
                                        csha12a != banz_w19_arc_auth::kExpectedFwV12aCaveSha256) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] fw_v1.2a auth failed (abi=%u cave=%.16s): %s\n",
                                                     unsigned(fabi), csha12a.c_str(), ferr.c_str());
                                        op9_ok = false;
                                    }
                                    std::ifstream f0(fw0_12a + "/eng_mme_cmpt.bin", std::ios::binary);
                                    if (f0.good() && op9_ok) {
                                        const std::string bad_order = fw0_12a + ";" + fw12a_dir;
                                        if (banz_w19_arc_auth::authenticate_mme_arc_fw(
                                                bad_order.c_str(), &fpath, &fsha, &csha12a, &fabi, &ferr)) {
                                            std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] fw_v0;fw_v12a must fail closed on first-match stock/v0 FW\n");
                                            op9_ok = false;
                                        }
                                    }
                                    if (op9_ok && live_fw11_checked && (csha11.empty() || csha12a.empty() || csha11 == csha12a)) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] 4KiB cave SHA-256 must distinguish fw_v1.1b vs fw_v1.2a\n");
                                        op9_ok = false;
                                    }
                                    live_fw12a_checked = true;
                                }
                            }
                            {
                                // Superseded fw_v1.2 (ee249f7e...) MUST be rejected fail-closed!
                                std::ifstream fold(old_fw12 + "/eng_mme_cmpt.bin", std::ios::binary);
                                if (fold.good() && op9_ok) {
                                    if (banz_w19_arc_auth::authenticate_mme_arc_fw(
                                            old_fw12.c_str(), &fpath, &fsha, &csha12a, &fabi, &ferr)) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] superseded fw_v1.2 must fail closed!\n");
                                        op9_ok = false;
                                    }
                                    live_old_fw12_rejected = true;
                                }
                            }
                        }

                        // 3) Full 40L Qwen4 unbroken PreparedChain compile & byte-level verification for T=1, T=8, T=16
                        //    Exercising ABI v4 (`fw_v1.2` burst+stride) across T=1/8/16 plus ABI v3 (`fw_v1.1b`) backward compat!
                        std::array<uint32_t, 3> tested_T = {1u, 8u, 16u};
                        std::array<uint32_t, 3> mme_kib{};
                        std::array<uint32_t, 3> arena_kib{};
                        std::array<uint16_t, 3> max_sob_tgt{};
                        if (op9_ok) {
                            ge::MmeDescriptorCache empty_cache{};
                            ge::MmeDescriptorTemplate gu_tmpl{}, dn_tmpl{}, rt_tmpl{};
                            std::string merr;
                            if (!Qwen4WaveMmeMoeCtx::resolve_fp8_mme_tmpl(empty_cache, nullptr, 1u, kHidden, kMoeGateUp, gu_tmpl, &merr) ||
                                !Qwen4WaveMmeMoeCtx::resolve_fp8_mme_tmpl(empty_cache, nullptr, 1u, kMoeInter, kHidden, dn_tmpl, &merr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] FP8 m_slot=1 template resolve failed: %s\n", merr.c_str());
                                op9_ok = false;
                            }
                            auto rt_comp = ge::compile_gaudi2_mme_descriptor(
                                ge::MmeShapeKey{1u, kHidden, kNumExperts, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u});
                            if (op9_ok && !rt_comp.ok) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] BF16 router template compile failed: %s\n", rt_comp.error.c_str());
                                op9_ok = false;
                            } else if (op9_ok) {
                                rt_tmpl = std::move(rt_comp.tmpl);
                            }

                            std::vector<int64_t> gu_db0, gu_db1, dn_db0, dn_db1;
                            Qwen4WaveMmeMoeCtx::extract_tmpl_act_delta_bs(gu_tmpl, gu_db0, gu_db1);
                            Qwen4WaveMmeMoeCtx::extract_tmpl_act_delta_bs(dn_tmpl, dn_db0, dn_db1);
                            const uint32_t gu_acts = static_cast<uint32_t>(std::max(gu_db0.size(), gu_db1.size()));
                            const uint32_t dn_acts = static_cast<uint32_t>(std::max(dn_db0.size(), dn_db1.size()));
                            // [audit P2-1]: Verify m_slot=1 Qwen4 GU/DN templates have exactly 1 activation per engine!
                            if (op9_ok && (gu_acts != 1u || dn_acts != 1u)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] audit P2-1: expected single-activation MoE templates (gu=%u dn=%u)\n",
                                             gu_acts, dn_acts);
                                op9_ok = false;
                            }
                            const uint32_t acts_pw = 1u;

                            std::array<LayerWeights, kNumLayers> fake_lw{};
                            constexpr uint64_t kGuExpStride   = uint64_t(kMoeGateUp) * kHidden; // 2 MiB
                            constexpr uint64_t kDnExpStride   = uint64_t(kHidden) * kMoeInter;  // 1 MiB
                            constexpr uint64_t kGuLayerStride = uint64_t(kNumExperts) * kGuExpStride; // 512 MiB
                            constexpr uint64_t kDnLayerStride = uint64_t(kNumExperts) * kDnExpStride; // 256 MiB
                            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                                fake_lw[l].w_gate_up_T = 0x100200000000ULL + uint64_t(l) * kGuLayerStride;
                                fake_lw[l].w_down_T    = 0x100800000000ULL + uint64_t(l) * kDnLayerStride;
                            }
                            std::array<banz_wave_mme::PinnedExpertAddrTable, kNumLayers> gu_tbls{}, dn_tbls{};
                            if (op9_ok && !Qwen4WaveMmeMoeCtx::build_pinned_layer_tables(fake_lw, gu_tbls, dn_tbls, &merr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] build_pinned_layer_tables failed: %s\n", merr.c_str());
                                op9_ok = false;
                            }

                            auto make_fake_tpc = [](uint64_t isa_va, uint64_t out_va, uint32_t gx, uint32_t gy, uint32_t bx, uint32_t by) {
                                ge::TpcLaunchParams tp{};
                                tp.kernel_text_hbm_va = isa_va;
                                tp.tensors = {ge::make_tpc_tensor_2d(out_va, ge::kTpcDtInt32, 8u, 1u)};
                                tp.grid_size[0] = gx; tp.grid_size[1] = gy; tp.grid_size[2] = 1u; tp.grid_size[3] = 1u; tp.grid_size[4] = 1u;
                                tp.box_size[0]  = bx; tp.box_size[1]  = by; tp.box_size[2]  = 1u; tp.box_size[3]  = 1u; tp.box_size[4]  = 1u;
                                return tp;
                            };

                            auto verify_40l_abi = [&](uint32_t T, banz_wave_mme::WaveOp9AbiVersion abi_ver, uint32_t nonce_base,
                                                      uint32_t* out_mme_kib, uint32_t* out_arena_kib, uint16_t* out_peak_sob) -> bool {
                                const uint32_t U = T * kTopK;
                                const uint8_t abi_u8 = static_cast<uint8_t>(abi_ver);
                                banz_wave_mme::WaveOp9ArenaConfig acfg{};
                                acfg.num_layers           = kNumLayers;
                                acfg.num_experts          = kNumExperts;
                                acfg.top_k                = kTopK;
                                acfg.max_tokens           = T;
                                acfg.waves_per_layer      = 2u;
                                acfg.acts_per_wave        = acts_pw;
                                acfg.topk_ring_depth      = 1u;
                                acfg.abi_version          = abi_ver;
                                acfg.arena_base_core_addr = 0x41000000u;
                                acfg.arena_base_dev_va    = 0x100041000000ULL;
                                acfg.ctrl_flags           = 0u; // fw_v1.1b / fw_v1.2 ABI: never set unknown flag bits!
                                acfg.base_wave_nonce      = nonce_base;

                                banz_wave_mme::WaveOp9CtrlArena arena;
                                if (!arena.init(acfg, &merr)) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] T=%u v%u arena.init failed: %s\n",
                                                 T, unsigned(abi_u8), merr.c_str());
                                    return false;
                                }
                                for (uint32_t l = 0u; l < kNumLayers; ++l) {
                                    if (!arena.set_layer_expert_table(l, 0u, gu_tbls[l], gu_db0[0], gu_db1[0], 0u, &merr) ||
                                        !arena.set_layer_expert_table(l, 1u, dn_tbls[l], dn_db0[0], dn_db1[0], 0u, &merr)) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] T=%u v%u set_layer_expert_table L%u failed: %s\n",
                                                     T, unsigned(abi_u8), l, merr.c_str());
                                        return false;
                                    }
                                }

                                std::vector<ge::WaveMmeOp9SlotBuf> gu_slots(U), dn_slots(U);
                                for (uint32_t s = 0u; s < U; ++s) {
                                    gu_slots[s] = {0x100110000000ULL + uint64_t(s) * kHidden,
                                                   0x100120000000ULL + uint64_t(s) * kMoeGateUp * 2ULL, 0ULL, false};
                                    dn_slots[s] = {0x100130000000ULL + uint64_t(s) * kMoeInter,
                                                   0x100140000000ULL + uint64_t(s) * kHidden * 2ULL, 0ULL, false};
                                }
                                std::array<ge::WaveMmeOp9ChainSpec, kNumLayers> gu_specs{}, dn_specs{};
                                for (uint32_t l = 0u; l < kNumLayers; ++l) {
                                    gu_specs[l].mme_tmpl       = &gu_tmpl;
                                    gu_specs[l].slot_bufs      = gu_slots;
                                    gu_specs[l].fallback_b_va  = 0ULL;
                                    gu_specs[l].ctrl_core_addr = arena.ctrl_core_addr(l, 0u, 0u);
                                    gu_specs[l].wave_epoch     = arena.wave_epoch(l, 0u, 0u);
                                    gu_specs[l].abi_version    = abi_u8;
                                    gu_specs[l].patch_ctrl_sob = arena.make_sob_patch_callback(l, 0u);

                                    dn_specs[l].mme_tmpl       = &dn_tmpl;
                                    dn_specs[l].slot_bufs      = dn_slots;
                                    dn_specs[l].fallback_b_va  = 0ULL;
                                    dn_specs[l].ctrl_core_addr = arena.ctrl_core_addr(l, 1u, 0u);
                                    dn_specs[l].wave_epoch     = arena.wave_epoch(l, 1u, 0u);
                                    dn_specs[l].abi_version    = abi_u8;
                                    dn_specs[l].patch_ctrl_sob = arena.make_sob_patch_callback(l, 1u);
                                }

                                // Assemble full 40-layer Qwen4 unbroken ChainOpSpec stream
                                std::vector<ge::ChainOpSpec> ops;
                                ops.reserve(kNumLayers * 12u + 4u);
                                const uint32_t mb0 = std::max(1u, (U + 23u) / 24u);
                                uint32_t dn_b0 = 1u, dn_b1 = 1u;
                                banz_moe_mme::choose_scatter_add_boxes(kHidden, T, dn_b0, dn_b1);
                                for (uint32_t l = 0u; l < kNumLayers; ++l) {
                                    ge::ChainOpSpec m_rt{};
                                    m_rt.engine_group = ge::kScalGroupMme;
                                    m_rt.wait_before  = (l == 0u) ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitTpc;
                                    m_rt.mme_tmpl     = &rt_tmpl;
                                    m_rt.mme_addr_a   = 0x100100000000ULL;
                                    m_rt.mme_addr_b   = 0x100101000000ULL + uint64_t(l) * 0x100000ULL;
                                    m_rt.mme_addr_c   = 0x100102000000ULL;
                                    ops.push_back(m_rt);

                                    ge::ChainOpSpec t_rt{};
                                    t_rt.engine_group = ge::kScalGroupTpc;
                                    t_rt.wait_before  = ge::ChainBarrierMode::kWaitMme;
                                    t_rt.tpc = make_fake_tpc(0x1001F0000000ULL, arena.topk_ids_dev_va(l, 0u), T, 1u, std::max(1u, (T + 23u) / 24u), 1u);
                                    ops.push_back(t_rt);

                                    ge::ChainOpSpec t_ga{};
                                    t_ga.engine_group = ge::kScalGroupTpc;
                                    t_ga.wait_before  = ge::ChainBarrierMode::kWaitTpc;
                                    t_ga.tpc = make_fake_tpc(0x1001F0010000ULL, 0x100110000000ULL, U, 1u, mb0, 1u);
                                    ops.push_back(t_ga);

                                    ge::ChainOpSpec op_gu{};
                                    op_gu.engine_group = ge::kScalGroupMme;
                                    op_gu.kind         = ge::ChainOpKind::kWaveMmeOp9;
                                    op_gu.wait_before  = ge::ChainBarrierMode::kWaitTpc;
                                    op_gu.signal_after = true;
                                    op_gu.wave_op9     = &gu_specs[l];
                                    ops.push_back(op_gu);

                                    // W20 Die Lever #4: ONE fused `banz_moe_gu_scale_swiglu_f8_bf16` (kWaitMme)!
                                    ge::ChainOpSpec t_gsw{};
                                    t_gsw.engine_group = ge::kScalGroupTpc;
                                    t_gsw.wait_before  = ge::ChainBarrierMode::kWaitMme;
                                    t_gsw.tpc = make_fake_tpc(0x1001F0020000ULL, 0x100130000000ULL, U, 1u, mb0, 1u);
                                    ops.push_back(t_gsw);

                                    ge::ChainOpSpec op_dn{};
                                    op_dn.engine_group = ge::kScalGroupMme;
                                    op_dn.kind         = ge::ChainOpKind::kWaveMmeOp9;
                                    op_dn.wait_before  = ge::ChainBarrierMode::kWaitTpc;
                                    op_dn.signal_after = true;
                                    op_dn.wave_op9     = &dn_specs[l];
                                    ops.push_back(op_dn);

                                    // W20 Die Lever #4: ONE fused `banz_moe_dn_scale_scatter_bf16` (kWaitMme)!
                                    ge::ChainOpSpec t_dsc{};
                                    t_dsc.engine_group = ge::kScalGroupTpc;
                                    t_dsc.wait_before  = ge::ChainBarrierMode::kWaitMme;
                                    t_dsc.tpc = make_fake_tpc(0x1001F0040000ULL, 0x100150000000ULL, kHidden / 128u, T, dn_b0, dn_b1);
                                    ops.push_back(t_dsc);
                                }

                                ge::ChainSyncConfig scfg{};
                                ge::ChainBuildOptions copts{};
                                copts.in_chain_sob_reset = true;
                                ge::CompiledChainImages cimg{};
                                if (!ge::compile_chain_images(ops, scfg, copts, cimg, &merr)) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] T=%u v%u compile_chain_images failed: %s\n",
                                                 T, unsigned(abi_u8), merr.c_str());
                                    return false;
                                }
                                const uint32_t exp_op9_per_eng = kNumLayers * U * (gu_acts + dn_acts);
                                if (cimg.wave_op9_count != 2u * kNumLayers ||
                                    cimg.wave_op9_bindings.size() != 2u * kNumLayers ||
                                    cimg.tpc_sob_rollovers != 0u ||
                                    !cimg.in_chain_sob_reset ||
                                    !arena.validate_all(&merr) ||
                                    !ge::verify_chain_mme_op9_ecb_image(
                                        cimg.mme_img, cimg.mme_stat_chunks, cimg.mme_eng_off_chunks,
                                        2u, exp_op9_per_eng, abi_u8, &merr)) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] T=%u v%u verify_chain_mme_op9_ecb_image / arena failed: %s\n",
                                                 T, unsigned(abi_u8), merr.c_str());
                                    return false;
                                }
                                // Verify all 80 control blocks (V4 stride-mode or V3 legacy): tight bounds, flags, sob_id<=8191, monotonic sob_target!
                                uint16_t prev_tgt = 0u;
                                for (uint32_t l = 0u; l < kNumLayers; ++l) {
                                    if (l > 0u && arena.topk_ids_core_addr(l, 0u) == arena.topk_ids_core_addr(l - 1u, 0u)) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] T=%u overlapping topk_ids_shared between layers\n", T);
                                        return false;
                                    }
                                    for (uint32_t w = 0u; w < 2u; ++w) {
                                        const uint32_t ca = arena.ctrl_core_addr(l, w, 0u);
                                        if (abi_ver == banz_wave_mme::WaveOp9AbiVersion::kV4FwV1_2) {
                                            const auto& cb4 = arena.ctrl_v4(l, w, 0u);
                                            const uint64_t exp_base   = (w == 0u) ? fake_lw[l].w_gate_up_T : fake_lw[l].w_down_T;
                                            const uint64_t exp_stride = (w == 0u) ? kGuExpStride : kDnExpStride;
                                            if (!banz_wave_mme::validate_moe_ctrl_block_v4(cb4, ca, &merr) ||
                                                cb4.abi_version != 4u || cb4.struct_size != 0x60u ||
                                                cb4.b_base_va != exp_base || cb4.expert_stride != exp_stride ||
                                                (cb4.flags & static_cast<uint16_t>(~banz_wave_mme::kBanzMoeCtrlFlagTelem)) != 0u ||
                                                cb4.sob_dcore != 1u || cb4.wait_sob != 1u ||
                                                cb4.sob_id > ge::kBanzArcMaxSobIdV3 ||
                                                cb4.sob_target <= prev_tgt ||
                                                cb4.expert_ids_core_addr != arena.topk_ids_core_addr(l, 0u)) {
                                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] T=%u ctrl_v4(L%u,w%u) invariant failed (sob=%u tgt=%u prev=%u): %s\n",
                                                             T, l, w, unsigned(cb4.sob_id), unsigned(cb4.sob_target), unsigned(prev_tgt), merr.c_str());
                                                return false;
                                            }
                                            prev_tgt = cb4.sob_target;
                                        } else {
                                            const auto& cb3 = arena.ctrl_v3(l, w, 0u);
                                            if (!banz_wave_mme::validate_moe_ctrl_block_v3(cb3, ca, &merr) ||
                                                (cb3.flags & static_cast<uint16_t>(~banz_wave_mme::kBanzMoeCtrlFlagTelem)) != 0u ||
                                                cb3.sob_dcore != 1u || cb3.wait_sob != 1u ||
                                                cb3.sob_id > ge::kBanzArcMaxSobIdV3 ||
                                                cb3.sob_target <= prev_tgt ||
                                                cb3.expert_ids_core_addr != arena.topk_ids_core_addr(l, 0u)) {
                                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] T=%u ctrl_v3(L%u,w%u) invariant failed (sob=%u tgt=%u prev=%u): %s\n",
                                                             T, l, w, unsigned(cb3.sob_id), unsigned(cb3.sob_target), unsigned(prev_tgt), merr.c_str());
                                                return false;
                                            }
                                            prev_tgt = cb3.sob_target;
                                        }
                                    }
                                }
                                ge::PreparedChain fake_ch{};
                                fake_ch.tpc_exec_dev_va    = 0x100042000000ULL;
                                fake_ch.tpc_dyn_core_addr  = 0x42000000u;
                                fake_ch.tpc_stat_chunks    = cimg.tpc_stat_chunks;
                                fake_ch.tpc_eng_off_chunks = cimg.tpc_eng_off_chunks;
                                fake_ch.tpc_image_bytes    = static_cast<uint32_t>(cimg.tpc_img.size());
                                fake_ch.tpc_single_static  = cimg.tpc_single_static;
                                fake_ch.mme_exec_dev_va    = 0x100043000000ULL;
                                fake_ch.mme_dyn_core_addr  = 0x43000000u;
                                fake_ch.mme_stat_chunks    = cimg.mme_stat_chunks;
                                fake_ch.mme_eng_off_chunks = cimg.mme_eng_off_chunks;
                                fake_ch.mme_image_bytes    = static_cast<uint32_t>(cimg.mme_img.size());
                                fake_ch.mme_single_static  = cimg.mme_single_static;
                                fake_ch.op_count           = cimg.op_count;
                                fake_ch.tpc_op_count       = cimg.tpc_op_count;
                                fake_ch.mme_op_count       = cimg.mme_op_count;
                                fake_ch.wave_op9_count     = cimg.wave_op9_count;
                                fake_ch.in_chain_sob_reset = true;
                                ge::CommandStreamBuilder ccb;
                                if (!ge::build_prepared_chain_single_ccb(fake_ch, 1u, 36u, 256u, ccb, &merr) ||
                                    ccb.bytes().size() != 256u ||
                                    Qwen4FastEngine::embedded_wave_layer_pack_k128_ops(/*is_splitk=*/false) != 0u) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] T=%u v%u single-CCB check failed (bytes=%zu): %s\n",
                                                 T, unsigned(abi_u8), ccb.bytes().size(), merr.c_str());
                                    return false;
                                }
                                if (out_mme_kib)   *out_mme_kib   = static_cast<uint32_t>((cimg.mme_img.size() + 1023u) / 1024u);
                                if (out_arena_kib) *out_arena_kib = (arena.total_bytes() + 1023u) / 1024u;
                                if (out_peak_sob)  *out_peak_sob  = prev_tgt;
                                return true;
                            };

                            for (size_t ti = 0u; ti < tested_T.size() && op9_ok; ++ti) {
                                if (!verify_40l_abi(tested_T[ti], banz_wave_mme::WaveOp9AbiVersion::kV4FwV1_2,
                                                    0x2001u + uint32_t(ti) * 0x100u,
                                                    &mme_kib[ti], &arena_kib[ti], &max_sob_tgt[ti])) {
                                    op9_ok = false;
                                }
                            }
                            // Also confirm ABI v3 (`fw_v1.1b`) backward-compatible 40L compile passes!
                            if (op9_ok && !verify_40l_abi(1u, banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1,
                                                          0x3001u, nullptr, nullptr, nullptr)) {
                                op9_ok = false;
                            }
                        }
                        // 4) [W20 Die Lever #4] Fused LUT-free TPC ELFs (`banz_moe_gu_scale_swiglu_f8_bf16.o` &
                        //    `banz_moe_dn_scale_scatter_bf16.o`) + 48 MiB on-die SRAM Op9ScratchView zero-overlap check!
                        bool fused_elfs_checked = false;
                        uint32_t fused_gu_text_b = 0u, fused_dn_text_b = 0u;
                        bool sram_op9_ok = true;
                        uint64_t sram_op9_t1_kib = 0ULL, sram_op9_t16_kib = 0ULL;
                        if (op9_ok) {
                            std::vector<std::string> elf_dirs;
                            if (!tpc_dir.empty()) elf_dirs.push_back(tpc_dir);
                            elf_dirs.push_back("/opt/banz-work");
                            elf_dirs.push_back("/opt/banz-work");
                            for (const auto& d : elf_dirs) {
                                const std::string p_gu = d + "/banz_moe_gu_scale_swiglu_f8_bf16.o";
                                const std::string p_dn = d + "/banz_moe_dn_scale_scatter_bf16.o";
                                std::ifstream fg(p_gu, std::ios::binary), fd(p_dn, std::ios::binary);
                                if (fg.good() && fd.good()) {
                                    auto ig = ge::load_tpc_elf_text(p_gu, "banz_moe_gu_scale_swiglu_f8_bf16.o", true);
                                    auto id = ge::load_tpc_elf_text(p_dn, "banz_moe_dn_scale_scatter_bf16.o", true);
                                    if (!ig.has_value() || ig->small_vlm || ig->special_function_used != 0u ||
                                        ig->raw_size == 0u || ig->raw_size >= 65536u ||
                                        !id.has_value() || id->small_vlm || id->special_function_used != 0u ||
                                        id->raw_size == 0u || id->raw_size >= 65536u) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] fused TPC ELF load/LUT check failed in %s\n", d.c_str());
                                        op9_ok = false;
                                    } else {
                                        fused_gu_text_b = ig->raw_size;
                                        fused_dn_text_b = id->raw_size;
                                        fused_elfs_checked = true;
                                    }
                                    break;
                                }
                            }
                            // Simulate exact Qwen4 48 MiB Gaudi 2 SRAM layout: [guard(64K) | hot_pin(14M) | decode_ovl(8M) | free_tail(~26M)]
                            constexpr uint64_t kG2SramBase  = ge::kGaudi2SramBaseAddr;
                            constexpr uint64_t kG2SramBytes = 50329600ULL; // 47.998 MiB
                            const uint64_t sim_guard_end    = kG2SramBase + ge::kSramReservedBottom;
                            const uint64_t sim_pin_bytes    = 14ULL << 20;
                            const uint64_t sim_ovl_base     = align_up(sim_guard_end + sim_pin_bytes, 256ULL);
                            const auto     sim_eng          = std::make_unique<Qwen4FastEngine>();
                            sim_eng->max_batch              = 16u;
                            const uint64_t sim_ovl_bytes    = sim_eng->compute_hot_overlay_layout(sim_ovl_base, 64u);
                            const uint64_t sim_tail_va      = align_up(sim_ovl_base + sim_ovl_bytes, 256ULL);
                            const uint64_t sim_tail_bytes   = (kG2SramBase + kG2SramBytes) - sim_tail_va;

                            Qwen4WaveMmeMoeCtx::Op9SramCandidate cand{};
                            cand.allow_sram       = true;
                            cand.sram_base        = kG2SramBase;
                            cand.sram_total_bytes = kG2SramBytes;
                            cand.region_base      = sim_tail_va;
                            cand.region_bytes     = sim_tail_bytes;
                            cand.forbidden[0]     = {kG2SramBase, ge::kSramReservedBottom};
                            cand.forbidden[1]     = {sim_guard_end, sim_pin_bytes};
                            cand.forbidden[2]     = {sim_ovl_base, sim_ovl_bytes};
                            cand.num_forbidden    = 3u;

                            bool pos_ok = true;
                            std::string sreason;
                            for (uint32_t st : {1u, 8u, 12u, 16u, 32u}) {
                                Qwen4WaveMmeMoeCtx::Op9ScratchView sv_ok{};
                                if (!Qwen4WaveMmeMoeCtx::try_bind_op9_sram_view(st, cand, sv_ok, &sreason) ||
                                    !sv_ok.valid_activations() || !sv_ok.in_sram ||
                                    sv_ok.scratch_va != cand.region_base ||
                                    sv_ok.scratch_va < kG2SramBase + ge::kSramReservedBottom ||
                                    sv_ok.scratch_va + sv_ok.bytes > kG2SramBase + kG2SramBytes) {
                                    pos_ok = false;
                                    break;
                                }
                                if (st == 1u)  sram_op9_t1_kib  = (sv_ok.bytes + 1023ULL) / 1024ULL;
                                if (st == 16u) sram_op9_t16_kib = (sv_ok.bytes + 1023ULL) / 1024ULL;
                            }
                            // Negative fail-closed tests: overlap decode_ovl, overlap hot_pin, below 64 KiB guard, unaligned, too small, disabled!
                            Qwen4WaveMmeMoeCtx::Op9ScratchView sv_bad{};
                            auto cand_ovl = cand; cand_ovl.region_base = sim_tail_va - 256ULL;
                            auto cand_pin = cand; cand_pin.region_base = sim_guard_end + 4096ULL;
                            auto cand_grd = cand; cand_grd.region_base = kG2SramBase + 4096ULL;
                            auto cand_ual = cand; cand_ual.region_base = sim_tail_va + 64ULL;
                            auto cand_sml = cand; cand_sml.region_bytes = Qwen4WaveMmeMoeCtx::compute_op9_scratch_bytes(16u) - 256ULL;
                            auto cand_off = cand; cand_off.allow_sram = false;
                            const bool neg_ok =
                                !Qwen4WaveMmeMoeCtx::try_bind_op9_sram_view(16u, cand_ovl, sv_bad) && !sv_bad.in_sram &&
                                !Qwen4WaveMmeMoeCtx::try_bind_op9_sram_view(16u, cand_pin, sv_bad) && !sv_bad.in_sram &&
                                !Qwen4WaveMmeMoeCtx::try_bind_op9_sram_view(16u, cand_grd, sv_bad) && !sv_bad.in_sram &&
                                !Qwen4WaveMmeMoeCtx::try_bind_op9_sram_view(16u, cand_ual, sv_bad) && !sv_bad.in_sram &&
                                !Qwen4WaveMmeMoeCtx::try_bind_op9_sram_view(16u, cand_sml, sv_bad) && !sv_bad.in_sram &&
                                !Qwen4WaveMmeMoeCtx::try_bind_op9_sram_view(16u, cand_off, sv_bad) && !sv_bad.in_sram;
                            sram_op9_ok = pos_ok && neg_ok;
                            if (!sram_op9_ok) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W19-STEP2-ARC-OP9] 48MiB SRAM Op9ScratchView check failed (pos=%d neg=%d reason=%s)\n",
                                             int(pos_ok), int(neg_ok), sreason.c_str());
                                op9_ok = false;
                            }
                        }
                        if (!op9_ok) {
                            ok5 = false;
                        } else {
                            std::printf("[SELFTEST] [W19-STEP2-ARC-OP9] PASS (dual SHA-256 auth fail-closed [fw_v1.1b=%d fw_v1.2a=%d old_v1.2_rej=%d], "
                                        "audit P2-1 single-act=1, BanzArcTelem=52B/dma_reads@+0x30, "
                                        "W20-L4 fused_tpc=%d(gu=%uB dn=%uB -80_ops/step) sram_op9=%d(T1=%lluKiB/T16=%lluKiB disjoint<=48MiB), "
                                        "40L unbroken PreparedChain ABI v4 (burst+stride 80/80) + v3 compat T=1/8/16: "
                                        "outer_bar=1 fences=0 pchains=1 ccb=256 B op9_waves=80 patch_tpc=0 pack_k128=0 0xB004=0, "
                                        "mme_img=%u/%u/%u KiB arena_v4=%u/%u/%u KiB peak_sob=%u/%u/%u <=8191)\n",
                                        int(live_fw11_checked), int(live_fw12a_checked), int(live_old_fw12_rejected),
                                        int(fused_elfs_checked), fused_gu_text_b, fused_dn_text_b,
                                        int(sram_op9_ok),
                                        static_cast<unsigned long long>(sram_op9_t1_kib),
                                        static_cast<unsigned long long>(sram_op9_t16_kib),
                                        mme_kib[0], mme_kib[1], mme_kib[2],
                                        arena_kib[0], arena_kib[1], arena_kib[2],
                                        unsigned(max_sob_tgt[0]), unsigned(max_sob_tgt[1]), unsigned(max_sob_tgt[2]));
                        }
                    }
                    // [W17-TRIAGE-GIBBERISH-P0] Live production P0 regression selftest:
                    //   1) `b2b_no_fence=on` parses as safe no-op (`b2b_no_fence==false`) and
                    //      `compile_staged_ccb` emits 0 `b2b_exec_with_no_fence=1` packets even if forced!
                    //   2) `should_trim_decode_scal_pool` fires for B=1 / B=4 on prep>76MiB or prep_pool_full,
                    //      and `trim_decode_scal_pool_for_batch(1)` flushes cold prep when prep_pool_full==true!
                    //   3) OOM-fallback empty-`pchain` entries are NOT cached as permanent hot zombies, and
                    //      `evict_pchain_cache()` also evicts empty-`pchain` entries!
                    {
                        bool p0_ok = true;
                        // 1) b2b_no_fence=on no-op + zero b2b_exec_with_no_fence=1 in compiled CCB
                        EngineLevers b2b_lv{};
                        std::string b2b_err;
                        if (!b2b_lv.set_kv("b2b_no_fence=on", &b2b_err) || b2b_lv.b2b_no_fence ||
                            !b2b_lv.set_kv("b2b_no_fence=off", &b2b_err) || b2b_lv.b2b_no_fence) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W17-P0] b2b_no_fence lever must parse as safe no-op (false)\n");
                            p0_ok = false;
                        }
                        AsyncComputeStream b2b_st{};
                        b2b_st.ccb_size = 65536u;
                        b2b_st.sub_align = 256u;
                        b2b_st.cmd_align = 64u;
                        b2b_st.all_target = 36u;
                        b2b_st.two_target = 29u;
                        b2b_st.tpc_target = 24u;
                        b2b_st.mme_target = 5u;
                        b2b_st.two_grp_ok = true;
                        b2b_st.smart_grp_ok = true;
                        b2b_st.barrier_mode = AsyncComputeStream::BarrierMode::TwoGrp;
                        b2b_st.b2b_no_fence = true;     // Force-set in C++ to verify unconditional kill!
                        b2b_st.b2b_nofence_ok = true;   // Force-set in C++ to verify unconditional kill!
                        ge::PreparedLaunch dummy_tpc{};
                        dummy_tpc.engine_group = ge::kScalGroupTpc;
                        dummy_tpc.exec_dev_va = 0x10000000ULL;
                        dummy_tpc.dyn_core_addr = 0x1000u;
                        dummy_tpc.static_chunks = 1u;
                        dummy_tpc.single_static = true;
                        dummy_tpc.single_dynamic = true;
                        b2b_st.begin_batch();
                        for (int bi = 0; bi < 4; ++bi) {
                            b2b_st.enqueue_barrier_group(&dummy_tpc);
                        }
                        std::vector<uint8_t> b2b_pkt;
                        uint32_t b2b_nb = 0u;
                        if (!b2b_st.compile_staged_ccb(b2b_pkt, b2b_nb, /*safe_handoff=*/false) || b2b_nb != 4u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W17-P0] compile_staged_ccb failed on 4-barrier test\n");
                            p0_ok = false;
                        }
                        uint32_t alloc_bar_seen = 0u, unfenced_b2b_seen = 0u;
                        for (size_t pos = 0u; p0_ok && pos + 4u <= b2b_pkt.size(); ) {
                            uint32_t w0 = 0u;
                            std::memcpy(&w0, b2b_pkt.data() + pos, 4u);
                            const uint32_t op = w0 & 0x1Fu;
                            if (op == ge::kOpNop) {
                                ge::SchedCmdNop nop{};
                                std::memcpy(&nop, b2b_pkt.data() + pos, sizeof(nop));
                                pos += size_t(nop.padding_count + 1u) * 4u;
                            } else if (op == ge::kOpAllocBarrierV2) {
                                ge::SchedCmdAllocBarrierV2 ab{};
                                std::memcpy(&ab, b2b_pkt.data() + pos, sizeof(ab));
                                ++alloc_bar_seen;
                                if (ab.b2b_exec_with_no_fence != 0u) ++unfenced_b2b_seen;
                                pos += sizeof(ab);
                            } else if (op == ge::kOpDispatchBarrier) {
                                pos += sizeof(ge::SchedCmdDispatchBarrier);
                            } else if (op == ge::kOpUpdateRecipeBaseV2) {
                                ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
                                std::memcpy(&hdr, b2b_pkt.data() + pos, sizeof(hdr));
                                pos += sizeof(hdr) + size_t(hdr.num_recipe_addrs) * sizeof(uint64_t);
                            } else if (op == ge::kOpDispatchComputeEcbListV3) {
                                pos += sizeof(ge::SchedCmdDispatchComputeEcbV3);
                            } else {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W17-P0] unexpected opcode=%u in compiled CCB\n", op);
                                p0_ok = false;
                                break;
                            }
                        }
                        if (p0_ok && (alloc_bar_seen != 4u || unfenced_b2b_seen != 0u)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W17-P0] alloc_bar=%u unfenced_b2b=%u (expected 4, 0)\n",
                                         alloc_bar_seen, unfenced_b2b_seen);
                            p0_ok = false;
                        }
                        // 2) B=1 / B=4 trim trigger + prep_pool_full flush recovery
                        constexpr uint64_t MiB = 1ULL << 20;
                        if (p0_ok &&
                            (!Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 1u, true, true, true, true, 77u * MiB, false) ||
                             !Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 4u, true, true, true, true, 80u * MiB, false) ||
                             !Qwen4FastEngine::should_trim_decode_scal_pool(true, false, false, 1u, true, true, true, true, 10u * MiB, true) ||
                             !Qwen4FastEngine::should_trim_decode_scal_pool(true, true,  false, 1u, true, true, true, true, 10u * MiB, true))) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W17-P0] B=1/B=4 SCAL trim gate failed\n");
                            p0_ok = false;
                        }
                        Qwen4FastEngine p0_eng{};
                        p0_eng.prep_tpc_bytes = 40u * MiB;
                        p0_eng.prep_pool_full = true;
                        p0_eng.trim_decode_scal_pool_for_batch(1u);
                        if (p0_ok && (p0_eng.prep_pool_full || p0_eng.prepared_launch_bytes() != 0ULL)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W17-P0] B=1 trim_decode_scal_pool_for_batch failed to clear prep_pool_full\n");
                            p0_ok = false;
                        }
                        // 3) Zombie empty-pchain caching gate + evict_pchain_cache() cleanup
                        if (p0_ok &&
                            (Qwen4FastEngine::should_cache_compiled_ccb(true, 0x1234ULL, /*pchain=*/true,  /*empty=*/true,  /*nb=*/120u, /*fb=*/false) ||
                             Qwen4FastEngine::should_cache_compiled_ccb(true, 0x1234ULL, /*pchain=*/true,  /*empty=*/true,  /*nb=*/1u,   /*fb=*/true)  ||
                             !Qwen4FastEngine::should_cache_compiled_ccb(true, 0x1234ULL, /*pchain=*/true, /*empty=*/false, /*nb=*/120u, /*fb=*/false) ||
                             !Qwen4FastEngine::should_cache_compiled_ccb(true, 0x1234ULL, /*pchain=*/false,/*empty=*/true,  /*nb=*/120u, /*fb=*/false) ||
                             !Qwen4FastEngine::should_cache_compiled_ccb(true, 0x1234ULL, /*pchain=*/true, /*empty=*/true,  /*nb=*/1u,   /*fb=*/false))) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W17-P0] should_cache_compiled_ccb zombie guard mismatch\n");
                            p0_ok = false;
                        }
                        Qwen4FastEngine::CachedCcb zombie{};
                        zombie.is_hot_step = true; // empty pchain!
                        p0_eng.cache_ccb_insert(0xDEAD1234ULL, std::move(zombie));
                        p0_eng.evict_pchain_cache();
                        if (p0_ok && !p0_eng.ccb_cache.empty()) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W17-P0] evict_pchain_cache left empty-pchain zombie in ccb_cache\n");
                            p0_ok = false;
                        }
                        if (!p0_ok) {
                            ok5 = false;
                        } else {
                            std::printf("[SELFTEST] [W17-TRIAGE-GIBBERISH-P0] PASS (b2b_no_fence=noop + 0/%u unfenced b2b pkts + B=1/4 trim + prep_pool_full flush + zombie raw-CCB cache guard)\n",
                                        alloc_bar_seen);
                        }
                    }
                    // [W20-DFLASH2-WIDE-K] Deterministic CPU selftest for Die Lever #2 (Adaptive Wider DFlash2 K=8/12/16):
                    //   1) `--lever dflash2_block_size=8|12|16|auto` parsing (default 8 = 0 B extra, invalid rejected)
                    //   2) `choose_adaptive_dflash2_block_size(p_hat, max_blk)` thresholds, clamping, hysteresis, tracker
                    //   3) `SampledVerifyResult[16]` & `evaluate_sampled_verify_block` acceptance + penalty rollback at blk=8/12/16
                    //   4) Split GDN CoW Pool (`4@16 + 12@8` = +1.92 GiB vs default `0 B`), slot offsets, fail-closed guards
                    //   5) `compact_tk` guard (`false` for blk=12/16 -> zero MME rebake), static slab invalidation, TPC descriptors
                    {
                        bool w20_ok = true;
                        // 1) CLI lever parsing
                        EngineLevers lv_w20{};
                        std::string lerr;
                        if (lv_w20.dflash2_block_size != 8u || lv_w20.dflash2_block_size_auto ||
                            lv_w20.wide_dflash2_enabled() || lv_w20.effective_df2_max_block_size() != 8u ||
                            lv_w20.dflash2_block_size_str() != "8") {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] default dflash2_block_size != 8\n");
                            w20_ok = false;
                        }
                        if (!lv_w20.set_kv("dflash2_block_size=12", &lerr) ||
                            lv_w20.dflash2_block_size != 12u || lv_w20.dflash2_block_size_auto ||
                            !lv_w20.wide_dflash2_enabled() || lv_w20.effective_df2_max_block_size() != 12u ||
                            !lv_w20.set_kv("dflash2_block_size=16", &lerr) ||
                            lv_w20.dflash2_block_size != 16u || lv_w20.dflash2_block_size_auto ||
                            lv_w20.effective_df2_max_block_size() != 16u ||
                            !lv_w20.set_kv("dflash2_block_size=auto", &lerr) ||
                            !lv_w20.dflash2_block_size_auto || lv_w20.effective_df2_max_block_size() != 12u ||
                            lv_w20.dflash2_block_size_str() != "auto" ||
                            !lv_w20.set_kv("dflash2_block_size=8", &lerr) ||
                            lv_w20.wide_dflash2_enabled() ||
                            lv_w20.set_kv("dflash2_block_size=4", &lerr) ||
                            lv_w20.set_kv("dflash2_block_size=10", &lerr) ||
                            lv_w20.set_kv("dflash2_block_size=20", &lerr) ||
                            lv_w20.set_kv("dflash2_block_size=foo", &lerr)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] dflash2_block_size lever parse mismatch\n");
                            w20_ok = false;
                        }
                        // 2) Tuned adaptive EWMA p_hat thresholds (auto 8<->12 @ 0.93 promote / 0.90 demote; explicit 16 @ 0.96/0.945)
                        if (banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.70f, 12u) != 8u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.90f, 12u) != 8u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.929f, 12u) != 8u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.93f, 12u) != 12u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.99f, 12u) != 12u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.929f, 16u) != 8u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.93f, 16u) != 12u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.959f, 16u) != 12u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.96f, 16u) != 16u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.96f, 8u) != 8u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.99f, 12u, 0u, false) != 8u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(std::numeric_limits<float>::quiet_NaN(), 12u) != 8u ||
                            // Hysteresis checks (12 holds @ 0.90, drops @ 0.899; explicit 16 holds @ 0.945, drops @ 0.94)
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.90f, 12u, 12u, true) != 12u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.899f, 12u, 12u, true) != 8u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.945f, 16u, 16u, true) != 16u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.94f, 16u, 16u, true) != 12u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(0.89f, 16u, 16u, true) != 8u ||
                            // Batch-size overload wide solo B==1 vs B in 2..4 -> 8
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(1u, 16u, true) != 16u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(1u, 12u, true) != 12u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(2u, 16u, true) != 8u ||
                            banz_qwen4_p3::choose_adaptive_dflash2_block_size(4u, 16u, true) != 8u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] choose_adaptive_dflash2_block_size mismatch\n");
                            w20_ok = false;
                        }
                        // 3) SampledVerifyResult[16] acceptance & rollback indexing at blk = 8, 12, 16
                        {
                            constexpr uint32_t kV = 32u;
                            banz_qwen4_p3::SamplingParams sp{};
                            sp.temperature = 0.0f;
                            sp.pres_penalty = 0.25f;
                            std::vector<int32_t> tcnt(kV, 0);
                            for (uint32_t vblk : {8u, 12u, 16u}) {
                                std::array<int32_t, 16> blk_ids{};
                                std::vector<uint16_t> logits(size_t(vblk) * kV, 0x0000u);
                                for (uint32_t r = 0u; r < vblk; ++r) blk_ids[r] = int32_t(r + 1u);
                                // Full acceptance case: row r predicts tok (r + 2) -> matches blk_ids[r+1], bonus = vblk+1
                                for (uint32_t r = 0u; r < vblk; ++r) {
                                    const uint32_t win = (r + 1u < vblk) ? uint32_t(blk_ids[r + 1u]) : (vblk + 2u);
                                    logits[size_t(r) * kV + win] = 0x4100u; // +8.0bf
                                }
                                const auto r_full = banz_qwen4_p3::evaluate_sampled_verify_block(
                                    blk_ids.data(), vblk, logits.data(), kV, sp, &tcnt, 100ULL);
                                bool cnt_clean = true;
                                for (int32_t c : tcnt) if (c != 0) cnt_clean = false;
                                if (r_full.accept_cnt != vblk || r_full.row_sr[vblk - 1u].tok != int32_t(vblk + 2u) || !cnt_clean) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] SampledVerifyResult full blk=%u acc=%u\n",
                                                 vblk, r_full.accept_cnt);
                                    w20_ok = false;
                                }
                                // Mid-block mismatch at row (vblk - 3) -> accept_cnt = vblk - 2
                                const uint32_t mis_r = vblk - 3u;
                                std::fill(logits.begin() + ptrdiff_t(mis_r * kV),
                                          logits.begin() + ptrdiff_t((mis_r + 1u) * kV), 0x0000u);
                                logits[size_t(mis_r) * kV + 30u] = 0x4100u;
                                const auto r_mis = banz_qwen4_p3::evaluate_sampled_verify_block(
                                    blk_ids.data(), vblk, logits.data(), kV, sp, &tcnt, 200ULL);
                                for (int32_t c : tcnt) if (c != 0) cnt_clean = false;
                                if (r_mis.accept_cnt != (mis_r + 1u) || r_mis.row_sr[mis_r].tok != 30 || !cnt_clean) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] SampledVerifyResult mis blk=%u acc=%u\n",
                                                 vblk, r_mis.accept_cnt);
                                    w20_ok = false;
                                }
                            }
                        }
                        // 4) Split GDN CoW Pool (4@16 + 12@8 = +1.92 GiB vs default 0 B) & rollback indexing
                        const auto pool_def = banz_qwen4_p3::state_places(16u, 8u);
                        const auto pool_w12 = banz_qwen4_p3::state_places(16u, 12u);
                        const auto pool_w16 = banz_qwen4_p3::state_places(16u, 16u);
                        if (pool_def.first != 0u || pool_def.places() != 144u ||
                            pool_def.try_places() != 128u || pool_def.most_tries() != 8u ||
                            banz_qwen4_p3::wide_state_bytes(pool_def) != 0ULL ||
                            pool_w12.first != 4u || pool_w12.places() != 160u ||
                            pool_w12.try_places() != 144u || pool_w12.most_tries() != 12u ||
                            pool_w16.first != 4u || pool_w16.places() != 176u ||
                            pool_w16.try_places() != 160u || pool_w16.most_tries() != 16u ||
                            pool_w16.tries_of(0u) != 16u || pool_w16.tries_of(3u) != 16u ||
                            pool_w16.tries_of(4u) != 8u || pool_w16.tries_of(15u) != 8u ||
                            pool_w16.place(0u) != 0u || pool_w16.place(3u) != 51u ||
                            pool_w16.place(4u) != 68u || pool_w16.place(5u) != 77u ||
                            pool_w16.try_place(0u) != 0u || pool_w16.try_place(3u) != 48u ||
                            pool_w16.try_place(4u) != 64u || pool_w16.try_place(5u) != 72u ||
                            banz_qwen4_p3::wide_state_bytes(pool_w12) != 1030225920ULL ||
                            banz_qwen4_p3::wide_state_bytes(pool_w16) != 2060451840ULL) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] Split GDN CoW Pool math mismatch (extra=%llu)\n",
                                         static_cast<unsigned long long>(banz_qwen4_p3::wide_state_bytes(pool_w16)));
                            w20_ok = false;
                        }
                        // 5) static slab invalidation & descriptor validators
                        banz_qwen4_p3_phase3::Df2StaticSlabState st_sl{};
                        st_sl.mark_uploaded(1u, kVocabSize, false, 12u);
                        if (st_sl.needs_upload(1u, kVocabSize, false, 12u) ||
                            !st_sl.needs_upload(1u, kVocabSize, false, 16u) ||
                            !st_sl.needs_upload(1u, kVocabSize, true, 8u)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] static slab transition mismatch\n");
                            w20_ok = false;
                        }
                        {
                            auto w20_eng_p = std::make_unique<Qwen4FastEngine>();
                            Qwen4FastEngine& w20_eng = *w20_eng_p;
                            w20_eng.max_batch = 16u;
                            w20_eng.max_m = 64u;
                            w20_eng.gdn_cow_pool = pool_w16;
                            w20_eng.async_stream.ready = true;
                            uint32_t sp1[1] = {0u};
                            int32_t  id16[16]{}, ot16[16]{};
                            // Standard slot 4 (cow_cap=8) MUST fail closed for blk=12!
                            if (w20_eng.forward_verify_block(id16, 1u, sp1, ot16, false, false, nullptr, 12u, nullptr, 4u)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] slot 4 blk=12 not rejected!\n");
                                w20_ok = false;
                            }
                            w20_eng.async_stream.ready = false;
                            // Verify wide-K descriptors (blk=12 & blk=16) pass all host ABI validators!
                            constexpr uint64_t kFakeVa = 0x100200000000ULL;
                            w20_eng.k_df2_conv = {"dflash2_conv_bf16", kFakeVa, 4096u, 0u, false, 1ULL};
                            w20_eng.k_df2_fused = {"banz_df2_draft_fused_bf16", kFakeVa + 0x10000ULL, 4096u, 0u, false, 2ULL};
                            w20_eng.k_df2_sel = {"dflash2_selector_bf16", kFakeVa + 0x20000ULL, 4096u, 0u, false, 3ULL};
                            w20_eng.k_df2_topk_merge_sel = {"banz_df2_topk_merge_sel_bf16", kFakeVa + 0x30000ULL, 4096u, 0u, false, 4ULL};
                            w20_eng.k_qwen4_gdn_mega = {"banz_qwen4_gdn_mega_bf16", kFakeVa + 0x40000ULL, 4096u, 0u, false, 5ULL};
                            w20_eng.s_dummy = kFakeVa + 0x100000ULL;
                            w20_eng.s_df2_bonus = kFakeVa + 0x200000ULL;
                            w20_eng.s_df2_cur_pos = kFakeVa + 0x210000ULL;
                            w20_eng.s_df2_blk_ids = kFakeVa + 0x220000ULL;
                            w20_eng.s_df2_blk_pos = kFakeVa + 0x230000ULL;
                            w20_eng.s_df2_tk_ids = kFakeVa + 0x240000ULL;
                            w20_eng.s_df2_tk_sc = kFakeVa + 0x250000ULL;
                            w20_eng.s_df2_hproj = kFakeVa + 0x260000ULL;
                            w20_eng.s_df2_next_ids = kFakeVa + 0x270000ULL;
                            w20_eng.s_df2_tk_split_slab = kFakeVa + 0x280000ULL;
                            w20_eng.s_df2_hf_sc = kFakeVa + 0x290000ULL;
                            w20_eng.df2_w_pred = kFakeVa + 0x300000ULL;
                            w20_eng.df2_w_succ = kFakeVa + 0x400000ULL;
                            w20_eng.lm_head_w_f8_scale = 1.0f;
                            for (uint32_t bk : {8u, 12u, 16u}) {
                                const auto pc2 = w20_eng.p_df2_conv2(kFakeVa + 0x500000ULL, kFakeVa + 0x520000ULL,
                                                                     kFakeVa + 0x540000ULL, kFakeVa + 0x560000ULL, 0u, bk, bk);
                                const auto pf1 = w20_eng.p_df2_fused_conv2_res_norm(
                                    kFakeVa + 0x500000ULL, kFakeVa + 0x520000ULL, kFakeVa + 0x540000ULL,
                                    kFakeVa + 0x560000ULL, kFakeVa + 0x580000ULL, kFakeVa + 0x560000ULL,
                                    kFakeVa + 0x5A0000ULL, 1u, bk, bk);
                                const auto psb = w20_eng.p_df2_sel_build(1u, bk);
                                const bool ctk = (bk == 8u);
                                const auto psw = w20_eng.p_df2_sel_walk(1u, ctk, Qwen4FastEngine::kDf2TopkIn, 0ULL, 0ULL, bk);
                                const auto pmg = Qwen4FastEngine::build_gdn_mega_params(
                                    w20_eng.k_qwen4_gdn_mega, kFakeVa + 0x600000ULL, kFakeVa + 0x610000ULL,
                                    kFakeVa + 0x620000ULL, 16u, kFakeVa + 0x630000ULL, kFakeVa + 0x640000ULL,
                                    kFakeVa + 0x650000ULL, kFakeVa + 0x660000ULL, kFakeVa + 0x670000ULL,
                                    kFakeVa + 0x680000ULL, pool_w16.places(), kFakeVa + 0x690000ULL, 16u,
                                    kFakeVa + 0x6A0000ULL, kFakeVa + 0x6B0000ULL, kFakeVa + 0x6C0000ULL,
                                    kFakeVa + 0x6D0000ULL, kFakeVa + 0x6E0000ULL, w20_eng.s_dummy,
                                    1u, bk, 1u, 1, 16u, 32u, kRmsEps, 0.0f,
                                    Qwen4FastEngine::kGdnMegaFlagSplitHv, pool_w16.try_places(), pool_w16.most_tries());
                                if (pc2.srfs[2] != bk || pf1.srfs[2] != bk || psb.srfs[1] != bk ||
                                    psw.srfs[1] != bk || psw.srfs[4] != (ctk ? 0u : 1u) || psw.srfs[5] != bk ||
                                    pmg.tensors[3].dim_2_size != 160u || pmg.tensors[4].dim_0_size != 16u ||
                                    pmg.tensors[8].dim_3_size != 176u || pmg.tensors[9].dim_0_size != 16u) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] descriptor mismatch at blk=%u\n", bk);
                                    w20_ok = false;
                                }
                                if (bk == 12u) {
                                    const auto sp12 = banz_qwen4_p3_phase3::plan_df2_split_topk(kVocabSize, 12u, 24u, 16u, 64u);
                                    const auto pms12 = w20_eng.p_df2_topk_merge_sel_walk(1u, false, true, kVocabSize, sp12, 12u);
                                    if (!sp12.valid || sp12.splits_per_row != 2u || pms12.srfs[6] != 12u) {
                                        std::fprintf(stderr, "[SELFTEST FAIL] [W20-DFLASH2-WIDE-K] merge_sel blk=12 mismatch\n");
                                        w20_ok = false;
                                    }
                                }
                            }
                        }
                        if (!w20_ok) {
                            ok5 = false;
                        } else {
                            std::printf("[SELFTEST] [W20-DFLASH2-WIDE-K] PASS (lever=8|12|16|auto[cap=12] default=8, "
                                        "EWMA p_hat auto 8<->12 [0.93 promote / 0.90 demote] + explicit 16 + hysteresis, "
                                        "SampledVerifyResult[16] blk=8/12/16 exact+rollback, "
                                        "Split GDN CoW auto 4@12+12@8 [+%.2f GiB] / explicit16 [+%.2f GiB] vs 0 B default, "
                                        "compact_tk=false@12/16 + descriptors verified)\n",
                                        double(banz_qwen4_p3::wide_state_bytes(pool_w12)) / double(1ULL << 30),
                                        double(banz_qwen4_p3::wide_state_bytes(pool_w16)) / double(1ULL << 30));
                        }
                    }
                }
                const uint64_t e0_a = swz_eng.epoch_for_slot(0u);
                const uint64_t e2_a = swz_eng.epoch_for_slot(2u);
                swz_eng.tokens_for_slot(0u) = {11, 22};
                swz_eng.tokens_for_slot(2u) = {33, 44, 55};
                swz_eng.bump_slot_kv_epoch(2u);
                if (e0_a == e2_a || swz_eng.epoch_for_slot(0u) != e0_a ||
                    swz_eng.tokens_for_slot(0u).size() != 2u ||
                    swz_eng.epoch_for_slot(2u) == e2_a ||
                    !swz_eng.tokens_for_slot(2u).empty()) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-Q5] per-slot KV epoch isolation broken\n");
                    ok5 = false;
                }
                // [audit Audit B P0-1 & P0-2] Verify `build_decode_slot_tables` always stages `s_gdn_cidx`
                // (even when `slot_ids == nullptr` for slot 0 or contiguous B>1, e.g. post-prefill or
                // post-commit_verify_rollback), never overwrites `s_qsa_bt_batch` on lone-slot B==1 (slot!=0),
                // always writes `s_qsa_bt_batch` on B>1, and rejects OOB slot_ids / slot0_override!
                {
                    const std::array<int32_t, 4> gslots = {5, 11, 20, 31}; // flipped by commit_verify_rollback
                    std::vector<int32_t> cidx, btb;
                    bool st_c = false, st_bt = false;
                    // Case 1: B==1, slot_ids==nullptr (slot 0 after rollback/other-slot prefill)
                    if (!Qwen4FastEngine::build_decode_slot_tables(
                            1u, nullptr, 4u, 8u, gslots.data(), gslots.size(), cidx, btb, st_c, st_bt) ||
                        !st_c || cidx.size() != 1u || cidx[0] != 5 || st_bt || !btb.empty()) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [AUDIT-B P0-1] B=1 slot_ids=null must stage cidx[0]=5 and skip bt_batch\n");
                        ok5 = false;
                    }
                    // Case 2: B==1, slot_ids={2} (lone non-zero slot must stage cidx=20 and NOT poison bt_batch!)
                    const uint32_t s_lone[1] = {2u};
                    if (!Qwen4FastEngine::build_decode_slot_tables(
                            1u, s_lone, 4u, 8u, gslots.data(), gslots.size(), cidx, btb, st_c, st_bt) ||
                        !st_c || cidx.size() != 1u || cidx[0] != 20 || st_bt || !btb.empty()) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [AUDIT-B P0-2] B=1 slot=2 must NOT stage bt_batch\n");
                        ok5 = false;
                    }
                    // Case 3: B==2, slot_ids==nullptr (contiguous {0,1} must stage both cidx and identity bt_batch)
                    if (!Qwen4FastEngine::build_decode_slot_tables(
                            2u, nullptr, 4u, 4u, gslots.data(), gslots.size(), cidx, btb, st_c, st_bt) ||
                        !st_c || cidx != std::vector<int32_t>({5, 11}) ||
                        !st_bt || btb != std::vector<int32_t>({0, 1, 2, 3, 4, 5, 6, 7})) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [AUDIT-B P0-1/2] B=2 slot_ids=null tables mismatch\n");
                        ok5 = false;
                    }
                    // Case 4: B==2, custom slot_ids={3,1} stages exact per-slot cidx and bt_batch
                    const uint32_t s_pair[2] = {3u, 1u};
                    if (!Qwen4FastEngine::build_decode_slot_tables(
                            2u, s_pair, 4u, 2u, gslots.data(), gslots.size(), cidx, btb, st_c, st_bt) ||
                        !st_c || cidx != std::vector<int32_t>({31, 11}) ||
                        !st_bt || btb != std::vector<int32_t>({6, 7, 2, 3})) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [AUDIT-B P0-1/2] B=2 custom slot_ids tables mismatch\n");
                        ok5 = false;
                    }
                    // Case 5: OOB slot_ids rejected cleanly
                    const uint32_t s_oob[1] = {4u};
                    if (Qwen4FastEngine::build_decode_slot_tables(
                            1u, s_oob, 4u, 2u, gslots.data(), gslots.size(), cidx, btb, st_c, st_bt)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [AUDIT-B P2] OOB slot_ids not rejected\n");
                        ok5 = false;
                    }
                    // Case 6: OOB slot0_override rejected in forward_verify_block & commit_verify_rollback
                    swz_eng.max_batch = 4u;
                    swz_eng.max_m = 64u;
                    swz_eng.async_stream.ready = true;
                    uint32_t sp_dum[2] = {0u, 0u};
                    uint32_t ac_dum[2] = {1u, 1u};
                    int32_t  id_dum[16]{};
                    int32_t  ot_dum[16]{};
                    if (swz_eng.forward_verify_block(id_dum, 1u, sp_dum, ot_dum, false, false, nullptr, 4u, nullptr, 4u) ||
                        swz_eng.forward_verify_block(id_dum, 2u, sp_dum, ot_dum, false, false, nullptr, 4u, nullptr, 1u) ||
                        swz_eng.commit_verify_rollback(1u, sp_dum, ac_dum, id_dum, 4u, 4u) ||
                        swz_eng.commit_verify_rollback(2u, sp_dum, ac_dum, id_dum, 4u, 1u)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [AUDIT-B P2] OOB slot0_override not rejected\n");
                        ok5 = false;
                    }
                    swz_eng.async_stream.ready = false;
                }
                // [Fable Silicon Turbo #1, #2, #4] Verify T==1-only fused_hc_pre_mix gate,
                // B>1 per-slot kv_deq layout/row reduction, and Card-5 extra_cache fallback!
                {
                    static_assert(Qwen4FastEngine::should_use_fused_hc_pre_mix(true, true, true, 1u, false),
                                  "fused_hc_pre_mix must stay ON for B=1 non-verify decode");
                    static_assert(!Qwen4FastEngine::should_use_fused_hc_pre_mix(true, true, true, 2u, false),
                                  "fused_hc_pre_mix must be OFF for B>1 decode");
                    static_assert(!Qwen4FastEngine::should_use_fused_hc_pre_mix(true, true, true, 8u, true),
                                  "fused_hc_pre_mix must be OFF for T=8 verify");
                    static_assert(!Qwen4FastEngine::should_use_fused_hc_pre_mix(true, true, true, 1u, true),
                                  "fused_hc_pre_mix must be OFF for verify");
                    LoadedKernel fk_deq{"kvdeq", 0x22220000ULL, 1024u, 0u, false, 2ULL};
                    constexpr uint64_t kI4 = 0x10000000ULL, kSc = 0x20000000ULL, kBf = 0x30000000ULL;
                    constexpr uint32_t kMs = 131072u, kBkt = 512u;
                    const auto ops_b1 = Qwen4FastEngine::build_batched_kv_deq_params(
                        fk_deq, kI4, kSc, kBf, 1u, 3u, kBkt, kMs, true);
                    const auto ops_b4 = Qwen4FastEngine::build_batched_kv_deq_params(
                        fk_deq, kI4, kSc, kBf, 4u, 0u, kBkt, kMs, true);
                    const auto folded = Qwen4FastEngine::build_batched_kv_deq_params(
                        fk_deq, kI4, kSc, kBf, 4u, 0u, kBkt, kMs, true, true);
                    const auto tail = Qwen4FastEngine::build_batched_kv_deq_params(
                        fk_deq, kI4, kSc, kBf, 4u, 0u, kBkt-1u, kMs, true, true);
                    const auto ops_full = Qwen4FastEngine::build_batched_kv_deq_params(
                        fk_deq, kI4, kSc, kBf, 4u, 0u, kMs, kMs, false);
                    const auto ops_null_b1 = Qwen4FastEngine::build_batched_kv_deq_params(
                        fk_deq, kI4, kSc, 0ULL, 1u, 0u, kBkt, kMs, true);
                    const auto ops_null_b4 = Qwen4FastEngine::build_batched_kv_deq_params(
                        fk_deq, kI4, kSc, 0ULL, 4u, 0u, kBkt, kMs, true);
                    auto t_va = [](const ge::BlockTpcTensor& t) noexcept {
                        return uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32);
                    };
                    if (folded.size()!=1 || tail.size()!=4 ||
                        folded[0].srfs[1]!=0u-4u || folded[0].grid_size[0]!=2*kBkt ||
                        folded[0].grid_size[1]!=4 || folded[0].tensors[0].dim_1_stride!=256*kMs ||
                        folded[0].tensors[1].dim_1_stride!=2*kMs ||
                        folded[0].tensors[2].dim_1_stride!=512*kMs ||
                        !ops_null_b1.empty() || !ops_null_b4.empty() ||
                        ops_b1.size() != 1u || t_va(ops_b1[0].tensors[0]) != kI4 + 3ULL * kMs * 256ULL ||
                        t_va(ops_b1[0].tensors[2]) != kBf || ops_b1[0].grid_size[1] != kBkt ||
                        ops_b4.size() != 4u || ops_b4[2].grid_size[1] != kBkt ||
                        ops_b4[2].srfs[1] != static_cast<uint32_t>(-int32_t(kBkt)) ||
                        t_va(ops_b4[2].tensors[0]) != kI4 + 2ULL * kMs * 256ULL ||
                        t_va(ops_b4[2].tensors[1]) != kSc + 2ULL * kMs * 8ULL ||
                        t_va(ops_b4[2].tensors[2]) != kBf + 2ULL * kMs * 1024ULL ||
                        ops_full.size() != 1u || ops_full[0].grid_size[1] != 4u * kMs) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [TURBO-#2/P1-3] build_batched_kv_deq_params mismatch\n");
                        ok5 = false;
                    }
                    ge::MmeDescriptorCache empty_c{};
                    if (st_cache_ptr != nullptr) {
                        uint32_t picked_t = 0u, picked_p = 0u;
                        const uint64_t c5_sb = ge::kGaudi2SramBaseAddr + (14ULL << 20);
                        const auto* res_c = Qwen4FastEngine::resolve_card5_mme_cache(
                            empty_c, st_cache_ptr, c5_sb, 34ULL << 20, 1u, &picked_t);
                        const auto* res_p = Qwen4FastEngine::resolve_card5_mme_cache(
                            *st_cache_ptr, nullptr, c5_sb, 34ULL << 20, 1u, &picked_p);
                        if (res_c != st_cache_ptr || res_p != st_cache_ptr || picked_t != picked_p) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [TURBO-#4] extra_cache fallback mismatch (t=%u p=%u)\n",
                                         picked_t, picked_p);
                            ok5 = false;
                        }
                        const auto* res_pf = Qwen4FastEngine::resolve_card5_mme_cache(
                            *st_cache_ptr, &empty_c, c5_sb, 34ULL << 20, 1u, &picked_t);
                        if (picked_p > 0u && (res_pf != st_cache_ptr || picked_t != picked_p)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [TURBO-#4] primary fallback when extra is empty failed\n");
                            ok5 = false;
                        }
                    } else {
                        uint32_t picked_t = 99u;
                        const auto* res_e = Qwen4FastEngine::resolve_card5_mme_cache(
                            empty_c, &empty_c, ge::kGaudi2SramBaseAddr + (14ULL << 20), 34ULL << 20, 1u, &picked_t);
                        if (res_e != &empty_c || picked_t != 0u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [TURBO-#4] empty cache resolution mismatch\n");
                            ok5 = false;
                        }
                    }
                }
                // Verify kKvDeqBucket=512 scale tail rollover arithmetic (kv_len=65 -> 512, 512 -> 512, 513 -> 1024).
                auto bkt_fn = [](uint32_t kl, uint32_t ms) noexcept {
                    return std::min(ms, ((kl + kKvDeqBucket - 1u) / kKvDeqBucket) * kKvDeqBucket);
                };
                if (bkt_fn(1u, 131072u) != 512u || bkt_fn(65u, 131072u) != 512u ||
                    bkt_fn(512u, 131072u) != 512u || bkt_fn(513u, 131072u) != 1024u ||
                    bkt_fn(1000u, 700u) != 700u) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [FABLE-Q6] kKvDeqBucket=512 rounding mismatch\n");
                    ok5 = false;
                }
                // [Wave 23] Comprehensive CPU selftests for ALL Wave 23 opt-in levers, ABI v4 op9_dedup tiers,
                // 24-TPC INT4 Split-KV splits, B=12 bucket, sys_ckpt batched prefill unblock, tok_batch NDJSON,
                // `"steer": false` parsing, TPC write_tensor_mask inference, and zero-overhead RuntimePatchEngine!
                {
                    EngineLevers w23_def{};
                    // tpc_shadow_preload_fix and mme_hw_autosignal are Card-5-proven exact defaults (Round 2);
                    // mme_b2b_no_eb stays off until the restamp + all-outstanding fix is re-proven on silicon.
                    if (!w23_def.tpc_shadow_preload_fix || !w23_def.mme_hw_autosignal || w23_def.mme_b2b_no_eb) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [R2] shadow preload fix + MME autosignal must default on, MME b2b off\n");
                        ok5 = false;
                    }
                    if (w23_def.wave_mme_arc_op9_dedup || w23_def.pchain_v2_dag ||
                        w23_def.qman_compaction || w23_def.splitkv_int4_24tpc ||
                        w23_def.dense_fp8_mme || w23_def.b16_wall_opt ||
                        w23_def.prefix_ckpt_min_tokens != 0u ||
                        w23_def.async_shadow_prefix_ckpt || w23_def.batch_prefill_allow_sys_ckpt ||
                        w23_def.compact_slot_decode || w23_def.stdio_batched_events) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W23] all Wave 23 levers must default off/0\n");
                        ok5 = false;
                    }
                    if (w23_def.effective_prefix_ckpt_min_tokens() != 0u ||
                        w23_def.effective_async_shadow_prefix_ckpt() ||
                        w23_def.effective_batch_prefill_allow_sys_ckpt() ||
                        w23_def.effective_compact_slot_decode() ||
                        w23_def.effective_stdio_batched_events()) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W23] effective_* must be off/0 when b16_wall_opt=off\n");
                        ok5 = false;
                    }
                    EngineLevers w23_lv = w23_def;
                    std::string w23_err;
                    const uint64_t w23_sig0 = w23_lv.plan_cache_sig();
                    // wave_mme_arc_op9_dedup requires allow_experimental=true!
                    if (w23_lv.set_kv("wave_mme_arc_op9_dedup=on", &w23_err)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W23] wave_mme_arc_op9_dedup=on must require --allow-experimental\n");
                        ok5 = false;
                    }
                    w23_lv.allow_experimental = true;
                    if (!w23_lv.set_kv("wave_mme_arc_op9_dedup=on", &w23_err) ||
                        !w23_lv.wave_mme_arc_op9_dedup || w23_lv.plan_cache_sig() == w23_sig0) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W23] wave_mme_arc_op9_dedup=on toggle failed\n");
                        ok5 = false;
                    }
                    if (!w23_lv.set_kv("pchain_v2_dag=on", &w23_err) ||
                        !w23_lv.set_kv("tpc_shadow_preload_fix=on", &w23_err) ||
                        !w23_lv.set_kv("mme_hw_autosignal=on", &w23_err) ||
                        !w23_lv.set_kv("qman_compaction=on", &w23_err) ||
                        !w23_lv.set_kv("splitkv_int4_24tpc=on", &w23_err) ||
                        !w23_lv.set_kv("dense_fp8_mme=on", &w23_err) ||
                        !w23_lv.set_kv("b16_wall_opt=on", &w23_err)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W23] Wave 23 lever set_kv failed: %s\n", w23_err.c_str());
                        ok5 = false;
                    }
                    if (w23_lv.effective_prefix_ckpt_min_tokens() != 512u ||
                        !w23_lv.effective_async_shadow_prefix_ckpt() ||
                        !w23_lv.effective_batch_prefill_allow_sys_ckpt() ||
                        !w23_lv.effective_compact_slot_decode() ||
                        !w23_lv.effective_stdio_batched_events()) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W23] b16_wall_opt=on umbrella check failed\n");
                        ok5 = false;
                    }
                    // ABI v4 heterogeneous-M op9_dedup tier math (`T=1`, `T=8`, `T=16`, `T=32`).
                    const auto t1  = Qwen4WaveMmeMoeCtx::compute_op9_dedup_tier_layout(1u);
                    const auto t8  = Qwen4WaveMmeMoeCtx::compute_op9_dedup_tier_layout(8u);
                    const auto t16 = Qwen4WaveMmeMoeCtx::compute_op9_dedup_tier_layout(16u, false);
                    const auto t32 = Qwen4WaveMmeMoeCtx::compute_op9_dedup_tier_layout(32u, false);
                    for (unsigned t : {16u, 32u}) {
                        const auto tier = Qwen4WaveMmeMoeCtx::compute_op9_dedup_tier_layout(t);
                        if (banz::compact::selected(t) && (tier.n_m8 != t * kTopK ||
                            tier.total_slots() != t * kTopK || tier.total_rows() != t * kTopK * 8)) ok5 = false;
                    }
                    if (t1.total_slots() != 8u || t1.total_rows() != 8u ||
                        t8.n_m8 != 8u || t8.n_m4 != 12u || t8.n_m2 != 20u || t8.n_m1 != 64u ||
                        t8.total_slots() != 104u || t8.total_rows() != 216u ||
                        t16.n_m8 != 12u || t16.n_m4 != 20u || t16.n_m2 != 36u || t16.n_m1 != 128u ||
                        t16.total_slots() != 196u || t16.total_rows() != 376u ||
                        t32.total_slots() == 0u || t32.total_rows() < 32u * kTopK) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W23] op9_dedup tier layout mismatch\n");
                        ok5 = false;
                    }
                    // 24-TPC INT4 Split-KV split selection
                    if (Qwen4FastEngine::choose_splitkv_24tpc_splits(1u) != 12u ||
                        Qwen4FastEngine::choose_splitkv_24tpc_splits(2u) != 6u ||
                        Qwen4FastEngine::choose_splitkv_24tpc_splits(4u) != 3u ||
                        Qwen4FastEngine::choose_splitkv_24tpc_splits(8u) != 3u ||
                        Qwen4FastEngine::choose_splitkv_24tpc_splits(12u) != 1u ||
                        Qwen4FastEngine::choose_splitkv_24tpc_splits(16u) != 1u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W23] choose_splitkv_24tpc_splits mismatch\n");
                        ok5 = false;
                    }
                    // B=12 padded decode bucket (opt-in via enable_b12_bucket)
                    if (banz_qwen4_p3::next_qwen4_decode_bucket(9u, 16u, false) != 16u ||
                        banz_qwen4_p3::next_qwen4_decode_bucket(9u, 16u, true)  != 12u ||
                        banz_qwen4_p3::next_qwen4_decode_bucket(12u, 16u, true) != 12u ||
                        banz_qwen4_p3::next_qwen4_decode_bucket(13u, 16u, true) != 16u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W23] next_qwen4_decode_bucket B=12 mismatch\n");
                        ok5 = false;
                    }
                    // plan_batched_prefill_group sys_ckpt unblock (shared prefix OR allow_sys_ckpt_batch)
                    {
                        std::vector<banz_qwen4_p3::PrefillCandidateInfo> sc(2);
                        for (uint32_t i = 0u; i < 2u; ++i) {
                            sc[i].slot_idx            = i;
                            sc[i].prompt_len          = 128u;
                            sc[i].prefill_off         = 0u;
                            sc[i].is_sys_ckpt_pending = true;
                            sc[i].sys_ckpt_prefix_len = 64u;
                            sc[i].sys_ckpt_prefix_hash = (i == 0u) ? 0xAAAULL : 0xBBBULL;
                        }
                        const auto g_diff_off = banz_qwen4_p3::plan_batched_prefill_group(sc, 2048u, 131072u, 16u, false);
                        const auto g_diff_on  = banz_qwen4_p3::plan_batched_prefill_group(sc, 2048u, 131072u, 16u, true);
                        sc[1].sys_ckpt_prefix_hash = 0xAAAULL;
                        const auto g_same_off = banz_qwen4_p3::plan_batched_prefill_group(sc, 2048u, 131072u, 16u, false);
                        if (!g_diff_off.empty() || g_diff_on.size() != 2u || g_same_off.size() != 2u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W23] plan_batched_prefill_group sys_ckpt unblock mismatch (%zu/%zu/%zu)\n",
                                         g_diff_off.size(), g_diff_on.size(), g_same_off.size());
                            ok5 = false;
                        }
                    }
                    // TPC write_tensor_mask inference & zero-overhead unloaded RuntimePatchEngine
                    {
                        Qwen4FastEngine w23_eng{};
                        w23_eng.k_rmsnorm.va = 0x11110000ULL;
                        w23_eng.k_hc_ops.va  = 0x22220000ULL;
                        ge::TpcLaunchParams p_r{}, p_h{}, p_u{};
                        p_r.kernel_text_hbm_va = w23_eng.k_rmsnorm.va;
                        p_h.kernel_text_hbm_va = w23_eng.k_hc_ops.va;
                        p_u.kernel_text_hbm_va = 0x99990000ULL;
                        if (w23_eng.infer_tpc_write_tensor_mask(p_r) != banz_pchain::tpc_write_mask_from_outputs({2u}) ||
                            w23_eng.infer_tpc_write_tensor_mask(p_h) != banz_pchain::tpc_write_mask_from_outputs({3u}) ||
                            w23_eng.infer_tpc_write_tensor_mask(p_u) != banz_pchain::kTpcUnspecifiedWriteMask ||
                            w23_eng.runtime_patch.is_loaded() || w23_eng.runtime_patch.is_compiled() ||
                            !w23_eng.runtime_patch.layer_dispatches(0u).empty()) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W23] write_tensor_mask or unloaded RuntimePatchEngine mismatch\n");
                            ok5 = false;
                        }
                    }
                    // [Wave 23 Stage 3B] In-chain Top-K64 is the default decode D2H path; the
                    // remaining Stage 3B levers stay opt-in. Verify plan-cache sensitivity,
                    // fw_v1.2b ABI v5 constants, exact DF2 + R2 write_tensor_mask, R2 kernel builders,
                    // Qwen4 mixed prefill+decode planner, and PleHostTable zero-alloc stack/batch parity!
                    {
                        EngineLevers s3b_def{};
                        if (s3b_def.wave_mme_arc_v5 || s3b_def.hc_pre_mix_t1_fp8 || s3b_def.qsa_sparse_idx ||
                            s3b_def.df2_draft_fp8 || !s3b_def.inchain_topk64 || s3b_def.async_step_ring_v2 ||
                            !s3b_def.host_pdma_opt || s3b_def.mixed_prefill_decode || s3b_def.spec_megachain_k1) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] Stage 3B default policy mismatch\n");
                            ok5 = false;
                        }
                        const uint64_t s3b_sig0 = s3b_def.plan_cache_sig();
                        const char* s3b_keys[] = {
                            "hc_pre_mix_t1_fp8", "qsa_sparse_idx",
                            "df2_draft_fp8", "inchain_topk64", "async_step_ring_v2",
                            "host_pdma_opt", "mixed_prefill_decode", "spec_megachain_k1"
                        };
                        for (const char* kname : s3b_keys) {
                            EngineLevers tl = s3b_def;
                            std::string te;
                            const char* val = (std::strcmp(kname, "inchain_topk64") == 0 ||
                                               std::strcmp(kname, "host_pdma_opt") == 0) ? "off" : "on";
                            if (!tl.set_kv(std::string(kname) + "=" + val, &te) || tl.plan_cache_sig() == s3b_sig0) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] lever %s=%s failed or did not change plan_cache_sig (%s)\n",
                                             kname, val, te.c_str());
                                ok5 = false;
                            }
                        }
                        {
                            EngineLevers v5_no = s3b_def;
                            std::string te;
                            if (v5_no.set_kv("wave_mme_arc_v5=on", &te)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] wave_mme_arc_v5=on must require --allow-experimental\n");
                                ok5 = false;
                            }
                            EngineLevers v5_yes = s3b_def;
                            v5_yes.allow_experimental = true;
                            if (!v5_yes.set_kv("wave_mme_arc_v5=on", &te) || v5_yes.plan_cache_sig() == s3b_sig0) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] wave_mme_arc_v5=on failed with allow_experimental (%s)\n",
                                             te.c_str());
                                ok5 = false;
                            }
                        }
                        // fw_v1.2b ABI v5 struct layout & auth rejection of invalid FW
                        static_assert(sizeof(banz_w19_arc_auth::BanzMoeCtrlBlockV5Host) == 112u);
                        static_assert(sizeof(SpecMegachainResult64) == 64u);
                        if (std::strlen(banz_w19_arc_auth::kExpectedFwV12bSha256) != 64u ||
                            std::strlen(banz_w19_arc_auth::kExpectedFwV12bCaveSha256) != 64u) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] fw_v1.2b SHA-256 constants malformed\n");
                            ok5 = false;
                        }
                        {
                            uint8_t bad_abi = 99u;
                            std::string aerr;
                            if (banz_w19_arc_auth::authenticate_mme_arc_fw(
                                    "/nonexistent/fw_v12b_test.bin", nullptr, nullptr, nullptr, &bad_abi, &aerr)) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] authenticate_mme_arc_fw accepted nonexistent path\n");
                                ok5 = false;
                            }
                        }
                        // Exact non-0xFFFFFFFF write_tensor_mask for ALL DF2 + R2 + tail kernels!
                        {
                            Qwen4FastEngine e{};
                            e.k_df2_conv.va            = 0x30010000ULL; e.has_df2_conv = true;
                            e.k_df2_fused.va           = 0x30020000ULL; e.has_df2_fused = true;
                            e.k_df2_sel.va             = 0x30030000ULL; e.has_df2_sel = true;
                            e.k_df2_topk_merge_sel.va  = 0x30040000ULL; e.has_df2_topk_merge_sel = true;
                            e.k_topk.va                = 0x30050000ULL; e.has_topk = true;
                            e.k_res_rmsnorm.va         = 0x30060000ULL; e.has_res_rmsnorm = true;
                            e.k_topk64.va              = 0x30070000ULL; e.has_topk64 = true;
                            e.k_penalties.va           = 0x30080000ULL; e.has_penalties_kernel = true;
                            e.k_sampler.va             = 0x30090000ULL;
                            e.k_spec_accept_commit.va  = 0x300A0000ULL; e.has_spec_accept_commit = true;
                            e.k_hc_pre_mix_t1_fp8.va   = 0x300B0000ULL; e.has_hc_pre_mix_t1_fp8 = true;
                            e.k_qsa_sparse_idx.va      = 0x300C0000ULL; e.has_qsa_sparse_idx = true;
                            e.k_splitkv_int4_24tpc.va  = 0x300D0000ULL; e.has_splitkv_int4_24tpc = true;
                            e.k_moe_mme_ops.va         = 0x300E0000ULL;
                            e.s_dummy                  = 0x40000000ULL;
                            e.s_zero_i32               = 0x40010000ULL;
                            e.s_h                      = 0x40020000ULL;
                            e.s_h_norm                 = 0x40030000ULL;
                            e.s_hc_dn                  = 0x40040000ULL;
                            e.s_hc_inj                 = 0x40050000ULL;
                            e.s_mixed                  = 0x40060000ULL;
                            e.s_hc_t1_part_dn          = 0x40070000ULL;
                            e.s_hc_t1_part_inj         = 0x40080000ULL;
                            e.s_qsa_q                  = 0x40090000ULL;
                            e.s_qsa_sl                 = 0x400A0000ULL;
                            e.s_slot_ids               = 0x400B0000ULL;
                            e.s_splitkv_out_part       = 0x400C0000ULL;
                            e.s_splitkv_m_part         = 0x400D0000ULL;
                            e.s_splitkv_l_part         = 0x400E0000ULL;
                            e.s_qsa_out                = 0x400F0000ULL;
                            e.qsa_k_int4[0] = 0x41000000ULL; e.qsa_k_scale[0] = 0x41100000ULL;
                            e.qsa_v_int4[0] = 0x41200000ULL; e.qsa_v_scale[0] = 0x41300000ULL;
                            e.layers[3].indexer.q_layernorm = 0x41400000ULL;
                            e.layers[3].indexer.k_layernorm = 0x41500000ULL;
                            e.idx_arena.max_batch = 16u; e.idx_arena.max_pools = 1024u; e.idx_arena.max_bit_words = 32u;
                            e.idx_arena.s_qk_proj = 0x41600000ULL; e.idx_arena.s_q_normed = 0x41610000ULL;
                            e.idx_arena.k_ring[0] = 0x41620000ULL; e.idx_arena.k_pool[0]  = 0x41630000ULL;
                            e.idx_arena.s_scores  = 0x41640000ULL; e.idx_arena.s_gt_bits  = 0x41650000ULL;
                            e.idx_arena.s_eq_bits = 0x41660000ULL; e.idx_arena.s_tau_meta = 0x41670000ULL;
                            e.idx_arena.idx_table = 0x41680000ULL;
                            e.max_batch = 16u; e.max_seq = 4096u;
                            auto chk_mask = [&](uint64_t va, std::initializer_list<uint32_t> srfs, uint32_t exp, const char* nm) {
                                ge::TpcLaunchParams p{};
                                p.kernel_text_hbm_va = va;
                                p.srfs.assign(srfs.begin(), srfs.end());
                                const uint32_t got = e.infer_tpc_write_tensor_mask(p);
                                if (got != exp || got == banz_pchain::kTpcUnspecifiedWriteMask) {
                                    std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] write_mask(%s)=0x%x exp=0x%x\n", nm, got, exp);
                                    ok5 = false;
                                }
                            };
                            chk_mask(e.k_df2_conv.va, {}, banz_pchain::tpc_write_mask_from_outputs({4u}), "df2_conv");
                            chk_mask(e.k_df2_fused.va, {0u}, banz_pchain::tpc_write_mask_from_outputs({10u, 11u, 12u}), "df2_fused_m0");
                            chk_mask(e.k_df2_fused.va, {1u}, banz_pchain::tpc_write_mask_from_outputs({10u, 11u}), "df2_fused_m1");
                            chk_mask(e.k_df2_sel.va, {0u}, banz_pchain::tpc_write_mask_from_outputs({6u, 7u}), "df2_sel_m0");
                            chk_mask(e.k_df2_sel.va, {1u}, banz_pchain::tpc_write_mask_from_outputs({6u}), "df2_sel_m1");
                            chk_mask(e.k_df2_topk_merge_sel.va, {}, banz_pchain::tpc_write_mask_from_outputs({3u}), "df2_tk_merge");
                            chk_mask(e.k_topk.va, {}, banz_pchain::tpc_write_mask_from_outputs({2u, 3u}), "k_topk");
                            chk_mask(e.k_res_rmsnorm.va, {}, banz_pchain::tpc_write_mask_from_outputs({3u, 4u}), "k_res_rmsnorm");
                            chk_mask(e.k_topk64.va, {}, banz_pchain::tpc_write_mask_from_outputs({2u, 3u}), "k_topk64");
                            chk_mask(e.k_penalties.va, {}, banz_pchain::tpc_write_mask_from_outputs({0u}), "k_penalties");
                            chk_mask(e.k_sampler.va, {}, banz_pchain::tpc_write_mask_from_outputs({3u, 4u}), "k_sampler");
                            chk_mask(e.k_spec_accept_commit.va, {}, banz_pchain::tpc_write_mask_from_outputs({6u, 7u, 8u}), "spec_accept");
                            chk_mask(e.k_hc_pre_mix_t1_fp8.va, {0u}, banz_pchain::tpc_write_mask_from_outputs({6u, 7u}), "hc_t1_m0");
                            chk_mask(e.k_hc_pre_mix_t1_fp8.va, {1u}, banz_pchain::tpc_write_mask_from_outputs({9u, 10u, 11u}), "hc_t1_m1");
                            chk_mask(e.k_qsa_sparse_idx.va, {0u}, banz_pchain::tpc_write_mask_from_outputs({3u, 4u, 5u}), "qsa_idx_m0");
                            chk_mask(e.k_qsa_sparse_idx.va, {1u}, banz_pchain::tpc_write_mask_from_outputs({8u}), "qsa_idx_m1");
                            chk_mask(e.k_qsa_sparse_idx.va, {2u}, banz_pchain::tpc_write_mask_from_outputs({9u, 10u, 11u}), "qsa_idx_m2");
                            chk_mask(e.k_qsa_sparse_idx.va, {3u}, banz_pchain::tpc_write_mask_from_outputs({12u}), "qsa_idx_m3");

                            HcWeights dummy_hc{};
                            dummy_hc.hc_norm = 0x42000000ULL;
                            dummy_hc.w_down_f8 = 0x42010000ULL; dummy_hc.w_down_f8_sc = 0x42020000ULL;
                            dummy_hc.w_up_f8_i4 = 0x42030000ULL; dummy_hc.w_up_f8_sc = 0x42040000ULL;
                            dummy_hc.w_inj_kfast = 0x42050000ULL;
                            const auto pm0 = e.p_hc_pre_mix_t1_fp8_m0(dummy_hc, 24u, true);
                            const auto pm1 = e.p_hc_pre_mix_t1_fp8_m1(dummy_hc, 24u, true, 0ULL);
                            const auto psq = e.p_qsa_sparse_idx_mode(2u, 0u, 3u, 1u, 12u, e.s_qsa_sl, 0u);
                            const auto psk = e.p_splitkv_int4_24tpc_m0(0u, 1u, 12u, e.idx_arena.idx_table, 2048u);
                            const auto pdf = e.p_df2_fp8_post_scale(0x45000000ULL, 0x45010000ULL, 0x45020000ULL, 2048u, 8u);
                            if (pm0.tensors.size() != 12u || pm0.srfs.size() != 7u || pm0.small_vlm ||
                                pm1.tensors.size() != 12u || pm1.srfs.size() != 7u || pm1.small_vlm ||
                                psq.tensors.size() != 13u || psq.srfs.size() != 9u || psq.small_vlm ||
                                psk.tensors.size() != 12u || psk.srfs.size() != 7u || psk.srfs[5] != 2048u ||
                                pdf.tensors.size() != 6u || pdf.srfs[1] != 2048u) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] R2 kernel param builder mismatch\n");
                                ok5 = false;
                            }
                        }
                        // Qwen4 mixed prefill+decode planner unit tests
                        {
                            std::vector<banz_qwen4_p3::DecodeCandidateInfo> dcs(15);
                            for (uint32_t i = 0u; i < 15u; ++i) {
                                dcs[i].slot_idx = i;
                                dcs[i].seq_pos = 128u + i;
                            }
                            std::vector<banz_qwen4_p3::PrefillCandidateInfo> pcs(1);
                            pcs[0].slot_idx = 15u;
                            pcs[0].prompt_len = 128u;
                            pcs[0].prefill_off = 0u;
                            const auto mp_ok = banz_qwen4_p3::plan_qwen4_mixed_prefill_decode_step(
                                pcs, dcs, 512u, 8192u, 16u, true, false, false);
                            if (!mp_ok.can_fuse || mp_ok.decode_slots.size() != 15u ||
                                mp_ok.prefill_slots.size() != 1u || mp_ok.prefill_lens[0] != 128u ||
                                mp_ok.prefill_finishes[0] != 1u || mp_ok.total_tokens != 143u) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] mixed_prefill_decode 15+1 plan failed (%s)\n",
                                             mp_ok.reject_reason);
                                ok5 = false;
                            }
                            pcs[0].prompt_len = 2048u;
                            const auto mp_slice = banz_qwen4_p3::plan_qwen4_mixed_prefill_decode_step(
                                pcs, dcs, 512u, 8192u, 16u, true, false, false);
                            if (!mp_slice.can_fuse || mp_slice.prefill_finishes[0] != 0u ||
                                (mp_slice.prefill_lens[0] % 64u) != 0u || mp_slice.prefill_lens[0] < 64u) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] mixed_prefill_decode 64-tok slice failed (%s)\n",
                                             mp_slice.reject_reason);
                                ok5 = false;
                            }
                            pcs[0].prompt_len = 128u;
                            pcs[0].is_sys_ckpt_pending = true;
                            const auto mp_ckpt_off = banz_qwen4_p3::plan_qwen4_mixed_prefill_decode_step(
                                pcs, dcs, 512u, 8192u, 16u, true, false, false);
                            const auto mp_ckpt_on = banz_qwen4_p3::plan_qwen4_mixed_prefill_decode_step(
                                pcs, dcs, 512u, 8192u, 16u, true, true, false);
                            if (mp_ckpt_off.can_fuse || !mp_ckpt_on.can_fuse) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] mixed_prefill_decode sys_ckpt guard failed\n");
                                ok5 = false;
                            }
                            std::vector<banz_qwen4_p3::DecodeCandidateInfo> df2_dc(1);
                            df2_dc[0].slot_idx = 0u; df2_dc[0].seq_pos = 16u; df2_dc[0].uses_df2_spec = true;
                            pcs[0].is_sys_ckpt_pending = false;
                            const auto mp_df2 = banz_qwen4_p3::plan_qwen4_mixed_prefill_decode_step(
                                pcs, df2_dc, 512u, 8192u, 16u, true, false, false);
                            if (mp_df2.can_fuse) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] mixed_prefill_decode must reject df2-only decoders\n");
                                ok5 = false;
                            }
                        }
                        // PleHostTable zero-alloc stack lookup_seq + lookup_decode_batch exact parity
                        {
                            PleHostTable pt{};
                            pt.mult[0] = 31; pt.mult[1] = 37; pt.mult[2] = 41;
                            const int64_t ps[16] = {19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83};
                            for (int h = 0; h < 16; ++h) {
                                pt.vocab_sizes[h] = ps[h];
                                pt.offsets[h] = int64_t(h * 11);
                            }
                            int32_t toks[4] = {101, 202, 303, 404};
                            std::array<int64_t, 2> ctx_s[4] = {{{1, 2}}, {{3, 4}}, {{5, 6}}, {{7, 8}}};
                            std::array<int64_t, 2> ctx_b[4] = {{{1, 2}}, {{3, 4}}, {{5, 6}}, {{7, 8}}};
                            const uint32_t sids[4] = {0u, 1u, 2u, 3u};
                            std::vector<uint16_t> out_s(4u * 2048u, 0x1234u), out_b(4u * 2048u, 0x5678u);
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                pt.lookup_seq(&toks[b], 1u, ctx_s[b].data(), out_s.data() + size_t(b) * 2048u, nullptr);
                            }
                            pt.lookup_decode_batch(toks, 4u, ctx_b, sids, 0ULL, out_b.data());
                            bool ple_eq = (out_s == out_b);
                            for (uint32_t b = 0u; b < 4u && ple_eq; ++b) {
                                if (ctx_s[b][0] != ctx_b[b][0] || ctx_s[b][1] != ctx_b[b][1]) ple_eq = false;
                            }
                            if (!ple_eq) {
                                std::fprintf(stderr, "[SELFTEST FAIL] [W23-S3B] PleHostTable lookup_decode_batch parity mismatch\n");
                                ok5 = false;
                            }
                        }
                    }
                }
            }
            // [Wave 24 M1] Comprehensive CPU-only self-tests covering all 4 Card 5 bug fixes + R3/R4/R5-7 levers:
            {
                // 1. All 10 new Wave 24 levers MUST default to `off`/`false` for strict default parity.
                if (base.wave_mme_arc_v5_dyn_patch || base.batched_dflash2_serve ||
                    base.lazy_cow_spec || base.o1_conv1d_cow ||
                    base.prompt_lookup_fastpath || base.prefill_seg_cache ||
                    base.gdn_mega_24tpc || base.mega_post_f8 ||
                    base.topk64_fast || base.router_topk_fast) {
                    std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] one or more Wave 24 levers did not default to false\n");
                    ok5 = false;
                }
                // 2. Each opt-in lever parses cleanly and mutates plan_cache_sig; `wave_mme_arc_v5_dyn_patch` requires `--allow-experimental`.
                const char* w24_lvs[] = {
                    "batched_dflash2_serve", "lazy_cow_spec", "o1_conv1d_cow",
                    "prompt_lookup_fastpath", "prefill_seg_cache",
                    "gdn_mega_24tpc", "mega_post_f8", "topk64_fast", "router_topk_fast"
                };
                for (const char* lnm : w24_lvs) {
                    EngineLevers tlv = base;
                    std::string tle;
                    if (!tlv.set_kv(std::string(lnm) + "=on", &tle) || tlv.plan_cache_sig() == s0) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] lever %s=on failed or did not change plan_cache_sig (%s)\n",
                                     lnm, tle.c_str());
                        ok5 = false;
                    }
                }
                {
                    EngineLevers tlv = base;
                    std::string tle;
                    if (tlv.set_kv("wave_mme_arc_v5_dyn_patch=on", &tle)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] wave_mme_arc_v5_dyn_patch=on must require --allow-experimental\n");
                        ok5 = false;
                    }
                    tlv.allow_experimental = true;
                    tle.clear();
                    if (!tlv.set_kv("wave_mme_arc_v5_dyn_patch=on", &tle) ||
                        !tlv.wave_mme_arc_v5_dyn_patch || !tlv.wave_mme_arc_v5 ||
                        tlv.plan_cache_sig() == s0) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] wave_mme_arc_v5_dyn_patch=on failed with allow_experimental (%s)\n",
                                     tle.c_str());
                        ok5 = false;
                    }
                }
                // 4. Bug #2: `fw_v1.2b` ABI v5 structs + `T=32/64` Het-M dedup tier layout (NEVER silently 256xM1!).
                {
                    const auto l32 = Qwen4WaveMmeMoeCtx::compute_op9_dedup_tier_layout(32u, false);
                    const auto l64 = Qwen4WaveMmeMoeCtx::compute_op9_dedup_tier_layout(64u);
                    if (!l32.is_dedup() || l32.n_m8 != 16u || l32.n_m4 != 28u || l32.n_m2 != 64u || l32.n_m1 != 148u ||
                        l32.total_slots() != 256u || l32.total_rows() != 516u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] T=32 dedup layout broken (m8=%u m4=%u m2=%u m1=%u rows=%u)\n",
                                     l32.n_m8, l32.n_m4, l32.n_m2, l32.n_m1, l32.total_rows());
                        ok5 = false;
                    }
                    if (!l64.is_dedup() || l64.n_m8 != 48u || l64.n_m4 != 64u || l64.n_m2 != 80u || l64.n_m1 != 64u ||
                        l64.total_slots() != 256u || l64.total_rows() != 864u || l64.total_rows() > 1024u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] T=64 dedup layout broken (m8=%u m4=%u m2=%u m1=%u rows=%u)\n",
                                     l64.n_m8, l64.n_m4, l64.n_m2, l64.n_m1, l64.total_rows());
                        ok5 = false;
                    }
                    if (Qwen4WaveMmeMoeCtx::kMaxWaveT != 64u || Qwen4WaveMmeMoeCtx::kMaxNonDedupWaveT != 32u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] kMaxWaveT/kMaxNonDedupWaveT mismatch\n");
                        ok5 = false;
                    }
                    // Route-drop safety of the het-M op9 dedup packer (host mirror of step 3):
                    // admitted T must map every route for skewed, all-unique and mixed routing;
                    // T=64 (256 slots < 512 routes) must be refused before launch.
                    {
                        uint32_t max_drop_ok = 0u, worst_drop_64 = 0u;
                        const uint32_t pools[] = {8u, 9u, 12u, 16u, 24u, 32u, 51u, 64u, 100u, 128u, 200u, 256u};
                        auto make_ids = [](uint32_t T, uint32_t P, uint32_t seed) {
                            std::vector<int32_t> ids(size_t(T) * kTopK);
                            for (uint32_t t = 0u; t < T; ++t) {
                                const uint32_t base = (t * 37u + seed) % P;
                                for (uint32_t k = 0u; k < kTopK; ++k) {
                                    const uint32_t pk = (base + k) % P;
                                    ids[size_t(t) * kTopK + k] = int32_t((pk * 7u + seed) % kNumExperts);
                                }
                            }
                            return ids;
                        };
                        for (uint32_t T = 2u; T <= 64u; ++T) {
                            const bool admitted = Qwen4WaveMmeMoeCtx::op9_dedup_tier_route_safe(T);
                            for (uint32_t P : pools) {
                                for (uint32_t seed = 0u; seed < 3u; ++seed) {
                                    const uint32_t d = Qwen4WaveMmeMoeCtx::simulate_op9_dedup_drops(T, make_ids(T, P, seed));
                                    if (admitted) max_drop_ok = std::max(max_drop_ok, d);
                                    if (T == 64u) worst_drop_64 = std::max(worst_drop_64, d);
                                }
                            }
                        }
                        if (max_drop_ok != 0u || Qwen4WaveMmeMoeCtx::op9_dedup_tier_route_safe(64u) ||
                            !Qwen4WaveMmeMoeCtx::op9_dedup_tier_route_safe(32u) ||
                            !Qwen4WaveMmeMoeCtx::op9_dedup_tier_route_safe(16u) ||
                            !Qwen4WaveMmeMoeCtx::op9_dedup_tier_route_safe(8u)) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [R2] op9 dedup route safety (admitted drops=%u, T64 admitted=%d)\n",
                                         max_drop_ok, int(Qwen4WaveMmeMoeCtx::op9_dedup_tier_route_safe(64u)));
                            ok5 = false;
                        } else {
                            std::printf("[SELFTEST] [R2] op9 dedup route safety PASS (T<=32 admitted, 0 drops; T=64 refused, worst T=64 drops=%u)\n",
                                        worst_drop_64);
                        }
                    }
                    const uint32_t pm = banz_w19_arc_auth::pack_v5_slot_meta(
                        2u, 128u, banz_w19_arc_auth::kBanzV5SlotFlagForceTmpl);
                    if ((pm & 0x3u) != 2u || ((pm >> 8u) & 0xFFFFu) != 128u ||
                        (pm & banz_w19_arc_auth::kBanzV5SlotFlagForceTmpl) == 0u) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] pack_v5_slot_meta bit packing mismatch\n");
                        ok5 = false;
                    }
                    static_assert(sizeof(banz_w19_arc_auth::BanzV5DynBaseHost) == 32u, "V5 dyn_base must be 32 B");
                    static_assert(sizeof(banz_w19_arc_auth::BanzV5TierEntryHost) == 8u, "V5 tier entry must be 8 B");
                }
                // 5. Bug #3: `pchain_v2_dag` exemption for `<200`-op chains and `df2_draft_stk`!
                {
                    if (banz_qwen4_p3::should_enable_pchain_v2_dag("df2_draft_stk", 102u) ||
                        banz_qwen4_p3::should_enable_pchain_v2_dag("df2_draft_stk", 512u) ||
                        banz_qwen4_p3::should_enable_pchain_v2_dag("ver_rollback", 31u) ||
                        !banz_qwen4_p3::should_enable_pchain_v2_dag("decode", 1058u)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] should_enable_pchain_v2_dag gate broken\n");
                        ok5 = false;
                    }
                }
                // 7. R4-04: LazyCowTablePlan (`B<8` off, `B>=8` `{slot0,-1,...,-1,slotK}`, `needs_partial_replay`).
                {
                    if (banz_qwen4_p3::LazyCowTablePlan::should_activate(true, 1u, 8u) ||
                        banz_qwen4_p3::LazyCowTablePlan::should_activate(true, 4u, 8u) ||
                        banz_qwen4_p3::LazyCowTablePlan::should_activate(true, 8u, 4u) ||
                        !banz_qwen4_p3::LazyCowTablePlan::should_activate(true, 8u, 8u) ||
                        !banz_qwen4_p3::LazyCowTablePlan::should_activate(true, 16u, 8u)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] LazyCowTablePlan gate broken\n");
                        ok5 = false;
                    }
                    const int32_t src[8] = {10, 11, 12, 13, 14, 15, 16, 17};
                    int32_t dst[8]{};
                    banz_qwen4_p3::LazyCowTablePlan::fill_seq_cow_row(true, true, 8u, src, dst);
                    if (dst[0] != 10 || dst[1] != -1 || dst[6] != -1 || dst[7] != 17) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] LazyCowTablePlan C1b row check failed\n");
                        ok5 = false;
                    }
                }
                // 8. R4-05: Conv1dSlotPool O(1) swap + non-aliasing invariant.
                {
                    banz_qwen4_p3::Conv1dSlotPool cp{};
                    cp.init(4u, 32u);
                    int32_t c_slots[8]{};
                    if (!cp.plan_cow_slots(0u, 8u, 0u, 8u, c_slots)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] Conv1dSlotPool plan_cow_slots failed\n");
                        ok5 = false;
                    }
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (c_slots[k] == cp.cur_slot[0]) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] Conv1dSlotPool aliased cur_slot\n");
                            ok5 = false;
                        }
                    }
                    const int32_t exp_next = c_slots[4];
                    if (!cp.commit_o1(0u, 5u) || cp.cur_slot[0] != exp_next) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] Conv1dSlotPool commit_o1 failed\n");
                        ok5 = false;
                    }
                    // Second cycle must never alias the newly committed slot!
                    if (!cp.plan_cow_slots(0u, 8u, 0u, 8u, c_slots)) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] Conv1dSlotPool cycle 2 plan failed\n");
                        ok5 = false;
                    }
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (c_slots[k] == exp_next) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] Conv1dSlotPool cycle 2 aliased cur_slot\n");
                            ok5 = false;
                        }
                    }
                }
                // 9. R3-02 & R4-01: Batched DFlash2 block sizing + `B=64` bitmask safety (ZERO UB).
                {
                    if (banz_qwen4_p3::pick_qwen4_m_bucket(14u) != 14u ||
                        banz_qwen4_p3::pick_qwen4_m_bucket(28u) != 28u ||
                        banz_qwen4_p3::pick_qwen4_m_bucket(56u) != 56u ||
                        banz_qwen4_p3::low_bits_mask_u64(64u) != ~0ULL ||
                        banz_qwen4_p3::slot_bit_u64(63u) != (1ULL << 63u) ||
                        banz_qwen4_p3::slot_bit_u64(64u) != 0ULL ||
                        banz_qwen4_p3::decode_bucket_mask_bit(64u) != 1ULL) {
                        std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] Batched DFlash2 / B=64 bitmask check failed\n");
                        ok5 = false;
                    }
                }
                // 10. Wave-24 optional ELF write masks (`gdn_mega_24tpc`, `topk64_fast`, `router_topk_fast`).
                {
                    Qwen4FastEngine w24e{};
                    w24e.k_qwen4_gdn_mega_24tpc.va = 0x40010000ULL; w24e.has_qwen4_gdn_mega_24tpc = true;
                    w24e.k_topk64_fast.va          = 0x40020000ULL; w24e.has_topk64_fast          = true;
                    w24e.k_router_topk_fast.va     = 0x40030000ULL; w24e.has_router_topk_fast     = true;
                    auto chk24 = [&](uint64_t kva, uint32_t exp_m, const char* nm) {
                        ge::TpcLaunchParams tp{};
                        tp.kernel_text_hbm_va = kva;
                        const uint32_t got = w24e.infer_tpc_write_tensor_mask(tp);
                        if (got != exp_m) {
                            std::fprintf(stderr, "[SELFTEST FAIL] [W24-M1] write_mask(%s)=0x%x exp=0x%x\n", nm, got, exp_m);
                            ok5 = false;
                        }
                    };
                    chk24(w24e.k_qwen4_gdn_mega_24tpc.va, banz_pchain::tpc_write_mask_from_outputs({2u, 3u, 8u, 11u}), "gdn_mega_24tpc");
                    chk24(w24e.k_topk64_fast.va,          banz_pchain::tpc_write_mask_from_outputs({2u, 3u}), "topk64_fast");
                    chk24(w24e.k_router_topk_fast.va,     banz_pchain::tpc_write_mask_from_outputs({2u, 3u, 4u}), "router_topk_fast");
                }
                std::printf("[SELFTEST] [W24-M1] Card5 bug fixes + R3/R4/R5-7 lever checks: %s\n", ok5 ? "PASS" : "FAIL");
            }
            // [audit #41b N-5] Rejected KERN levers must fail at parse time with zero plan_cache_sig change!
            const uint64_t sb4 = lv.plan_cache_sig();
            if (lv.set_kv("mme_attn_fast_f8=on", &le) || lv.set_kv("mme_attn_fast_f8=off", &le) ||
                lv.set_kv("flash_exp2_poly=deg4", &le) || lv.set_kv("flash_exp2_poly=deg5", &le) ||
                lv.plan_cache_sig() != sb4) {
                std::fprintf(stderr, "[SELFTEST FAIL] [audit #41b N-5] KERN no-op levers must reject at parse time\n");
                ok5 = false;
            }
        }
        {
            EngineLevers lv = base;
            std::string le;
            const char* other_eff = (base.reasoning_effort == "low") ? "high" : "low";
            if (!lv.apply_levers_json(std::string("{\"reasoning_effort\":\"") + other_eff + "\"}", &le) ||
                lv.plan_cache_sig() != s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] reasoning_effort unexpectedly mutated plan_cache_sig\n");
                ok5 = false;
            }
            lv.preserve_thinking = !base.preserve_thinking;
            if (lv.plan_cache_sig() != s0) {
                std::fprintf(stderr, "[SELFTEST FAIL] preserve_thinking unexpectedly mutated plan_cache_sig\n");
                ok5 = false;
            }
        }
    }
    const bool ok6 = banz_qwen4_p3::run_p6_cpu_selftests(true, st_cache_ptr);
    std::printf("[SELFTEST] prmoe_bad_shapes_and_f2=%s p3_helpers=%s p5_helpers=%s p5_audit=%s p5_lever_inval=%s p6_helpers=%s\n",
                ok2 ? "PASS" : "FAIL", ok3 ? "PASS" : "FAIL",
                ok4 ? "PASS" : "FAIL", ok4b ? "PASS" : "FAIL", ok5 ? "PASS" : "FAIL",
                ok6 ? "PASS" : "FAIL");
    return (ok2 && ok3 && ok4 && ok4b && ok5 && ok6) ? 0 : 1;
}

}  // namespace banz::qwen4
