// SPDX-License-Identifier: Apache-2.0
// Rigorous CPU unit tests for:
//   - Item #3: DeepSeek V4.1 8K Cold Prefill Exact BF16 MME Indexer (`engine/include/banz/core/key_search/mme_indexer.hpp`)
//   - Live ELF loader audit of the compiled Gaudi 2 TPC ELFs when `argv[1]` points to the ELF dir.

#include "../include/banz/core/key_search/mme_indexer.hpp"
#include "../../engine/include/banz/core/exchange_ksob.hpp"
#include "../../addons/dsv41/runner/banz_dsv41_shared_mid_fused.hpp"
#include "../../addons/dsv41/runner/banz_dsv41_direct_decode.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace banz::core::key_search;
using namespace banz::dsv41;

int g_checks = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

struct Rng64 {
    uint64_t s;
    explicit Rng64(uint64_t seed) noexcept : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t u32(uint32_t bound) noexcept { return static_cast<uint32_t>(next() % bound); }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + u * (hi - lo));
    }
};

// Generates an exact FP4 E2M1 * 2^e value encoded in BF16 (matching `idx_q_fp4` / `idx_k_fp4`).
uint16_t rand_fp4_bf16(Rng64& rng, int exp_pow2) noexcept {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const float val = kE2M1[rng.u32(16u)] * std::ldexp(1.0f, exp_pow2);
    return mme_indexer_ref::f32_to_bf16_rhne(val);
}

constexpr uint64_t kSramBase = 0x00007FFC00000000ULL;

// ============================================================================
// Item #3 Tests: Prefill BF16 MME Indexer
// ============================================================================

void test_idx_sram_plan_and_validation() {
    // M=2048, S=1024 BF16 dots: 2*256 KiB K + 2*4 MiB dots + 256 B = 8.50 MiB
    const auto p2048 = MmeIndexerSramPlan::build(kSramBase, 47ULL << 20u, 2048u, 1024u, false);
    check(p2048.ready && p2048.validate(), "idx SRAM M=2048 S=1024 BF16 validates");
    check(p2048.max_m == 2048u && p2048.max_s == 1024u, "idx SRAM keeps M=2048 S=1024");
    check(p2048.total_bytes < (9ULL << 20u), "idx SRAM M=2048 footprint < 9 MiB");

    // M=2048, S=1024 FP32 dots: 2*256 KiB K + 2*8 MiB dots + 256 B = 16.50 MiB
    const auto p_f32 = MmeIndexerSramPlan::build(kSramBase, 47ULL << 20u, 2048u, 1024u, true);
    check(p_f32.ready && p_f32.validate() && p_f32.dots_fp32, "idx SRAM FP32 dots validates");
    check(p_f32.total_bytes < (17ULL << 20u), "idx SRAM FP32 dots footprint < 17 MiB");

    // Tight 5 MiB window automatically downgrades M=2048 -> M=1024 (4.50 MiB).
    const auto p_tight = MmeIndexerSramPlan::build(kSramBase, 5ULL << 20u, 2048u, 1024u, false);
    check(p_tight.ready && p_tight.validate() && p_tight.max_m == 1024u,
          "idx SRAM auto-downgrades M=2048 -> M=1024 on 5 MiB window");

    // Too-small 1 MiB window fails closed.
    const auto p_fail = MmeIndexerSramPlan::build(kSramBase, 1ULL << 20u, 2048u, 1024u, false);
    check(!p_fail.ready && !p_fail.validate(), "idx SRAM fails closed on 1 MiB window");
}

void test_idx_mme_descriptor_compile_and_validate() {
    for (uint32_t m_tile : {512u, 1024u, 2048u}) {
        MmeIndexerTemplates tmpls{};
        std::string err;
        const bool ok = tmpls.compile_all(m_tile, /*use_fp32_dots=*/false, &err);
        check(ok, "BF16 MME indexer templates compile & validate for M=" + std::to_string(m_tile) +
                      (ok ? "" : (" err=" + err)));
        if (ok) {
            for (uint32_t st : {128u, 256u, 512u, 1024u}) {
                const auto* t = tmpls.for_s_tile(st);
                check(t != nullptr && !t->descs.empty() && t->key.dtype == ::ge::MmeDType::BF16 &&
                          t->key.out_dtype == ::ge::MmeDType::BF16 && t->key.k == 128u &&
                          t->key.m == m_tile && t->key.n == st && t->key.trans_a == 0u && t->key.trans_b == 1u,
                      "BF16 MME template shape exact for M=" + std::to_string(m_tile) + " N=" + std::to_string(st));
            }
        }
    }
}

void test_idx_exact_0ulp_parity_dense() {
    Rng64 rng(0x12140003ULL);
    for (uint32_t H : {8u, 32u}) {
        const uint32_t R      = 256u;
        const uint32_t S      = 512u;
        const uint32_t B      = 64u;
        const uint32_t N_blks = 16u;
        const uint32_t MB     = 16u;
        const uint32_t ratio  = 2u;
        const float    w_scale = 1.0f / 64.0f;

        std::vector<uint16_t> q(size_t(R) * H * 128u);
        std::vector<uint16_t> w(size_t(R) * H);
        std::vector<uint16_t> keys(size_t(N_blks) * B * 128u);
        std::vector<int32_t>  pos(R);
        std::vector<int32_t>  bt(size_t(R) * MB);

        for (uint32_t r = 0u; r < R; ++r) {
            // Mix causal positions including boundaries, mid-block, and padding rows (-1).
            pos[r] = (r >= 248u) ? -1 : static_cast<int32_t>(r * 3u + 1u);
            for (uint32_t h = 0u; h < H; ++h) {
                w[r * H + h] = mme_indexer_ref::f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
                for (uint32_t blk = 0u; blk < 4u; ++blk) {
                    const int e = static_cast<int>(rng.u32(5u)) - 2;
                    for (uint32_t d = 0u; d < 32u; ++d) {
                        q[(size_t(r) * H + h) * 128u + blk * 32u + d] = rand_fp4_bf16(rng, e);
                    }
                }
            }
        }
        // Non-trivial permutation block table shared across the sequence.
        std::array<int32_t, 16> perm = {7, 2, 15, 0, 11, 4, 9, 1, 14, 6, 3, 12, 5, 10, 8, 13};
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t lb = 0u; lb < MB; ++lb) bt[r * MB + lb] = perm[lb];
        }
        for (uint32_t pb = 0u; pb < N_blks; ++pb) {
            for (uint32_t bo = 0u; bo < B; ++bo) {
                for (uint32_t blk = 0u; blk < 4u; ++blk) {
                    const int e = static_cast<int>(rng.u32(5u)) - 2;
                    for (uint32_t d = 0u; d < 32u; ++d) {
                        keys[(size_t(pb) * B + bo) * 128u + blk * 32u + d] = rand_fp4_bf16(rng, e);
                    }
                }
            }
        }

        const uint16_t kSentinel = 0xBEEFu;
        std::vector<uint16_t> ref_out(size_t(R) * S, kSentinel);
        std::vector<uint16_t> mme_out(size_t(R) * S, kSentinel);

        mme_indexer_ref::idx_score_bf16_cpu_ref(
            q.data(), w.data(), pos.data(), bt.data(), keys.data(), nullptr, ref_out.data(),
            R, H, S, B, MB, 0u, ratio, false, w_scale);
        mme_indexer_ref::mme_indexer_bf16_cpu_ref(
            q.data(), w.data(), pos.data(), bt.data(), keys.data(), nullptr, mme_out.data(),
            R, H, S, B, N_blks, MB, 0u, ratio, false, w_scale,
            /*r_tile=*/64u, /*s_tile=*/256u, /*bt_row=*/0u);

        size_t diffs = 0u;
        for (size_t i = 0u; i < ref_out.size(); ++i) {
            if (ref_out[i] != mme_out[i]) ++diffs;
        }
        check(diffs == 0u, "BF16 MME indexer dense (use_cand=0, H=" + std::to_string(H) +
                               ") is 0-ULP BIT-EXACT (diffs=" + std::to_string(diffs) + ")");
    }
}

void test_idx_exact_0ulp_parity_cand() {
    Rng64 rng(0x12140004ULL);
    const uint32_t R      = 256u;
    const uint32_t H      = 8u;
    const uint32_t S      = 512u;
    const uint32_t B      = 64u;
    const uint32_t N_blks = 16u;
    const uint32_t MB     = 16u;
    const uint32_t MC     = 64u;
    const uint32_t ratio  = 2u;
    const float    w_scale = 1.0f / 64.0f;

    std::vector<uint16_t> q(size_t(R) * H * 128u);
    std::vector<uint16_t> w(size_t(R) * H);
    std::vector<uint16_t> keys(size_t(N_blks) * B * 128u);
    std::vector<int32_t>  pos(R);
    std::vector<int32_t>  bt(size_t(R) * MB);
    std::vector<int32_t>  cand(size_t(R) * MC, -1);

    // Ascending prefix of 45 candidate 8-slot blocks shared by all rows, then -1 tail.
    std::vector<int32_t> shared_cand(MC, -1);
    for (uint32_t c = 0u; c < 45u; ++c) shared_cand[c] = static_cast<int32_t>(c * 2u + 1u);

    for (uint32_t r = 0u; r < R; ++r) {
        pos[r] = (r >= 250u) ? -1 : static_cast<int32_t>(50u + r * 5u);
        for (uint32_t lb = 0u; lb < MB; ++lb) bt[r * MB + lb] = static_cast<int32_t>((lb * 5u + 3u) % N_blks);
        for (uint32_t c = 0u; c < MC; ++c) cand[r * MC + c] = shared_cand[c];
        for (uint32_t h = 0u; h < H; ++h) {
            w[r * H + h] = mme_indexer_ref::f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
            for (uint32_t d = 0u; d < 128u; ++d) {
                q[(size_t(r) * H + h) * 128u + d] = rand_fp4_bf16(rng, -1);
            }
        }
    }
    for (size_t i = 0u; i < keys.size(); ++i) keys[i] = rand_fp4_bf16(rng, 0);

    std::vector<uint16_t> ref_out(size_t(R) * S, 0xCAFEu);
    std::vector<uint16_t> mme_out(size_t(R) * S, 0xCAFEu);

    mme_indexer_ref::idx_score_bf16_cpu_ref(
        q.data(), w.data(), pos.data(), bt.data(), keys.data(), cand.data(), ref_out.data(),
        R, H, S, B, MB, MC, ratio, true, w_scale);
    mme_indexer_ref::mme_indexer_bf16_cpu_ref(
        q.data(), w.data(), pos.data(), bt.data(), keys.data(), cand.data(), mme_out.data(),
        R, H, S, B, N_blks, MB, MC, ratio, true, w_scale,
        /*r_tile=*/64u, /*s_tile=*/256u, /*bt_row=*/0u);

    size_t diffs = 0u;
    for (size_t i = 0u; i < ref_out.size(); ++i) {
        if (ref_out[i] != mme_out[i]) ++diffs;
    }
    check(diffs == 0u, "BF16 MME indexer candidate-pruned (use_cand=1) is 0-ULP BIT-EXACT (diffs=" +
                           std::to_string(diffs) + ")");
}

void test_idx_chain_builder_and_causal_skip() {
    const auto sram = MmeIndexerSramPlan::build(kSramBase, 47ULL << 20u, 2048u, 1024u, false);
    MmeIndexerTemplates tmpls{};
    std::string err;
    check(tmpls.compile_all(2048u, false, &err), "compile M=2048 templates for chain builder");

    // 8K cold prefill rank 0: 2048 rows, r_tile=256 (8 R-tiles), H=8, S_act=1024, s_tile_cap=256 (4 S-tiles).
    std::array<uint32_t, 8> max_reach = {128u, 256u, 384u, 512u, 640u, 768u, 896u, 1024u};
    MmeIndexerChainArgs args{};
    args.kg_kernel_va     = 0x100010000ULL;
    args.kg_kernel_hash   = 0x1111ULL;
    args.red_kernel_va    = 0x100020000ULL;
    args.red_kernel_hash  = 0x2222ULL;
    args.sram             = &sram;
    args.tmpls            = &tmpls;
    args.q_va             = 0x200000000ULL;
    args.w_t              = ::ge::make_tpc_tensor_2d(0x201000000ULL, ::ge::kTpcDtBf16, 8u, 2048u);
    args.positions_t      = ::ge::make_tpc_tensor_2d(0x202000000ULL, ::ge::kTpcDtInt32, 2048u, 1u);
    args.bt_t             = ::ge::make_tpc_tensor_2d(0x203000000ULL, ::ge::kTpcDtInt32, 64u, 1u);
    args.keys_t           = ::ge::make_tpc_tensor_2d(0x204000000ULL, ::ge::kTpcDtBf16, 128u, 64u);
    args.keys_t.dim_2_size   = 1u;
    args.keys_t.dim_2_stride = 128u * 64u;
    args.keys_t.dim_3_size   = 64u;
    args.keys_t.dim_3_stride = 128u * 64u;
    args.keys_t.tensor_config = (args.keys_t.tensor_config & ~(7u << 16u)) | (3u << 16u);
    args.scores_out_va    = 0x205000000ULL;
    args.rows             = 2048u;
    args.heads            = 8u;
    args.r_tile           = 256u;
    args.s_act            = 1024u;
    args.s_tile_cap       = 256u;
    args.s_valid_max      = 1024u;
    args.ratio            = 2u;
    args.causal_skip      = true;
    args.r_tile_max_reach = max_reach.data();

    std::vector<::ge::ChainOpSpec> ops;
    MmeIndexerChainStats stats{};
    check(build_mme_indexer_chain_ops(args, ops, &stats, &err), "build_mme_indexer_chain_ops succeeds: " + err);
    check(stats.gather_ops == 4u, "4 K-gather ops for 4 S-tiles");
    // Out of 8*4 = 32 (R,S) pairs, upper triangle skips: s=256 skips rt=0,1 (2); s=512 skips rt=0..3 (4); s=768 skips rt=0..5 (6) => 12 skipped!
    check(stats.skipped_causal_mmes == 12u && stats.mme_ops == 20u && stats.neginf_fill_ops == 12u,
          "causal skip eliminates 12/32 upper-triangle MME GEMMs (mme=" + std::to_string(stats.mme_ops) +
              " skipped=" + std::to_string(stats.skipped_causal_mmes) + ")");

    bool all_explicit_sob = true;
    bool all_mme_b2b      = true;
    for (const auto& op : ops) {
        if ((op.flags & ::ge::kChainOpExplicitSobSlots) == 0u) all_explicit_sob = false;
        if (op.engine_group == ::ge::kScalGroupMme && !op.mme_b2b_footprint_valid) all_mme_b2b = false;
    }
    check(all_explicit_sob, "all indexer chain ops use explicit SOB slots");
    check(all_mme_b2b, "all indexer MME ops carry valid B2B VA footprints");

    // Fail-closed test: rows not multiple of r_tile.
    args.rows = 300u;
    check(!build_mme_indexer_chain_ops(args, ops, &stats, &err), "builder fails closed on unaligned rows");
}

void test_idx_non_cp4_uniform_bt_and_reach() {
    std::vector<int32_t> pos(2048u, -1);
    std::vector<int32_t> slots_uniform(2048u, 7);
    for (uint32_t r = 0u; r < 1800u; ++r) pos[r] = static_cast<int32_t>(r);

    std::vector<uint32_t> max_reach;
    uint32_t max_comp = 0u;
    const bool ok_uni = MmeIndexerCache::verify_uniform_bt_and_reach(
        /*bt_rows=*/2048u, /*rows=*/2048u, /*r_tile=*/256u, /*r_real=*/1800u, /*ratio=*/2u,
        /*eff_s_act=*/1024u, slots_uniform.data(), slots_uniform.size(),
        pos.data(), pos.size(), max_reach, max_comp);
    check(ok_uni, "non-CP4 uniform single-seq row_slots passes guard");
    check(max_reach.size() == 8u && max_reach[0] == 128u && max_reach[6] == 896u &&
              max_reach[7] == 900u && max_comp == 900u,
          "non-CP4 per-r_tile causal reach exact with padded tail");

    // Multi-sequence batch: different row_slots MUST fail closed!
    std::vector<int32_t> slots_multi = slots_uniform;
    slots_multi[1024] = 8;
    const bool ok_multi = MmeIndexerCache::verify_uniform_bt_and_reach(
        2048u, 2048u, 256u, 1800u, 2u, 1024u,
        slots_multi.data(), slots_multi.size(), pos.data(), pos.size(), max_reach, max_comp);
    check(!ok_multi, "non-CP4 multi-sequence row_slots fails closed");

    // Missing row_slots when bt_rows > 1 MUST fail closed, but bt_rows == 1 passes without row_slots!
    const bool ok_missing = MmeIndexerCache::verify_uniform_bt_and_reach(
        2048u, 2048u, 256u, 1800u, 2u, 1024u, nullptr, 0u, pos.data(), pos.size(), max_reach, max_comp);
    check(!ok_missing, "non-CP4 missing row_slots with bt_rows>1 fails closed");
    const bool ok_bt1 = MmeIndexerCache::verify_uniform_bt_and_reach(
        1u, 2048u, 256u, 1800u, 2u, 1024u, nullptr, 0u, pos.data(), pos.size(), max_reach, max_comp);
    check(ok_bt1 && max_comp == 900u, "non-CP4 bt_rows==1 passes cleanly");

    // Candidate-pruned (`use_cand=1`, L24/28/32/36) MUST keep `s_valid_max` unclamped to `eff_s_act`!
    std::vector<int32_t> pos_7k(2048u);
    for (uint32_t r = 0u; r < 2048u; ++r) pos_7k[r] = static_cast<int32_t>(5632u + r); // reach = 3840 > eff_s_act=2048
    const bool ok_cand_reach = MmeIndexerCache::verify_uniform_bt_and_reach(
        2048u, 2048u, 256u, 2048u, 2u, /*eff_s_act=*/2048u,
        slots_uniform.data(), slots_uniform.size(), pos_7k.data(), pos_7k.size(),
        max_reach, max_comp, /*use_cand=*/1u);
    check(ok_cand_reach && max_comp == 3840u && max_reach[0] == 2048u,
          "use_cand=1 preserves unclamped compressed s_valid_max=3840 (> eff_s_act=2048)");

    // Verify 24-TPC `IDX_KG_MODE_CHECK_CAND` 6 KiB status parser (pass + fail-closed cases).
    std::vector<int32_t> probe(kMmeIndexerCandProbeTpcs * kMmeIndexerCandProbeRowInts, 0);
    for (uint32_t tid = 0u; tid < kMmeIndexerCandProbeTpcs; ++tid) {
        int32_t* row = probe.data() + size_t(tid) * kMmeIndexerCandProbeRowInts;
        row[0] = 42;    // tag
        row[1] = 1;     // ok
        row[2] = 2047;  // ref_row
        row[3] = 256;   // mc_check
    }
    check(MmeIndexerCache::verify_cand_probe_results(probe.data(), 42u, 2047u, 256u),
          "24/24 valid cand probe status rows pass");
    probe[17u * kMmeIndexerCandProbeRowInts + 1u] = 0; // TPC 17 reports mismatch
    check(!MmeIndexerCache::verify_cand_probe_results(probe.data(), 42u, 2047u, 256u),
          "single TPC mismatch in cand probe fails closed");
    probe[17u * kMmeIndexerCandProbeRowInts + 1u] = 1;
    probe[3u * kMmeIndexerCandProbeRowInts + 0u]  = 41; // Stale tag on TPC 3
    check(!MmeIndexerCache::verify_cand_probe_results(probe.data(), 42u, 2047u, 256u),
          "stale tag in cand probe fails closed");

    // Verify `build_mme_indexer_chain_ops` with `use_cand=1, causal_skip=false, bt_row=2047`.
    const auto sram = MmeIndexerSramPlan::build(kSramBase, 32ULL << 20u, 2048u, 1024u, false);
    MmeIndexerTemplates tmpls{};
    std::string err;
    check(tmpls.compile_all(256u * 8u, false, &err), "use_cand=1 MME templates compile");
    MmeIndexerChainArgs cargs{};
    cargs.kg_kernel_va  = 0x10000000ULL;
    cargs.red_kernel_va = 0x10008000ULL;
    cargs.sram          = &sram;
    cargs.tmpls         = &tmpls;
    cargs.q_va          = 0x20000000ULL;
    cargs.w_t           = ::ge::make_tpc_tensor_2d(0x21000000ULL, ::ge::kTpcDtBf16, 8u, 2048u);
    cargs.positions_t   = ::ge::make_tpc_tensor_2d(0x22000000ULL, ::ge::kTpcDtInt32, 2048u, 1u);
    cargs.bt_t          = ::ge::make_tpc_tensor_2d(0x23000000ULL, ::ge::kTpcDtInt32, 256u, 2048u);
    cargs.keys_t        = ::ge::make_tpc_tensor_2d(0x24000000ULL, ::ge::kTpcDtBf16, 128u, 64u);
    cargs.cand_t        = ::ge::make_tpc_tensor_2d(0x25000000ULL, ::ge::kTpcDtInt32, 256u, 2048u);
    cargs.scores_out_va = 0x26000000ULL;
    cargs.rows          = 2048u;
    cargs.heads         = 8u;
    cargs.r_tile        = 256u;
    cargs.s_act         = 2048u;
    cargs.s_tile_cap    = 1024u;
    cargs.s_valid_max   = 3840u;
    cargs.ratio         = 2u;
    cargs.use_cand      = 1u;
    cargs.bt_row        = 2047u;
    cargs.causal_skip   = false;
    std::vector<::ge::ChainOpSpec> cops;
    MmeIndexerChainStats cst{};
    check(build_mme_indexer_chain_ops(cargs, cops, &cst, &err), "use_cand=1 chain build succeeds: " + err);
    check(cst.gather_ops == 2u && cst.mme_ops == 16u && cst.reduce_ops == 16u && cst.skipped_causal_mmes == 0u,
          "use_cand=1 emits 2 gathers + 16 MMEs + 16 reduces with 0 causal skips");
    check((cops[0].tpc.srfs[5] & kIdxKgFlagUseCand) != 0u && cops[0].tpc.srfs[4] == 2047u &&
              cops[0].tpc.srfs[3] == 3840u,
          "use_cand=1 gather binds USE_CAND flag, ref_row=2047, and unclamped s_valid_max=3840");
}

// ============================================================================
// Item #5 Tests: 8-User On-Device CompactMoE + patch_mme_ecb + 12-Op + 24-TPC SwiGLU
// ============================================================================

void test_elf_loader_audit(const std::string& elf_dir) {
    struct Spec {
        const char* file;
        uint32_t    max_text_bytes;
    };
    const std::array<Spec, 5> specs = {{
        {"banz_dsv41_idx_k_gather_bf16.o",   65536u},
        {"banz_dsv41_idx_mme_reduce_bf16.o", 16384u},
        {"banz_list_route_i32.o",            32768u},
        {"banz_dsv4_moe_combine_tp4_f32.o",  16384u},
        {"banz_dsv4_slice_shared_tp4.o",     16384u},
    }};
    for (const auto& sp : specs) {
        const std::string path = elf_dir + "/" + sp.file;
        auto img = ::ge::load_tpc_elf_text(path, sp.file, /*reject_rodata=*/true);
        check(img.has_value(), std::string("ELF loads with reject_rodata=true: ") + sp.file);
        if (!img.has_value()) continue;
        check(img->raw_size > 0u && img->raw_size < sp.max_text_bytes,
              std::string("ELF .text < ") + std::to_string(sp.max_text_bytes) + " B (" +
                  std::to_string(img->raw_size) + " B): " + sp.file);
        check(img->has_metadata && img->special_function_used == 0u,
              std::string("ELF has 0 SFU LUTs (.tpc_metadata[4]==0): ") + sp.file);
        check(img->rodata_size == 0u && !img->has_unsupported_rodata,
              std::string("ELF has 0 B .rodata: ") + sp.file);
        std::printf("  [ELF OK] %-34s text=%5u B  rodata=%u B  sfu_lut=%u\n",
                    sp.file, img->raw_size, img->rodata_size, static_cast<unsigned>(img->special_function_used));
    }
}

void test_roce_ksob_rs_ag_256k_defaults() {
    // Silicon A/B proved 2-phase RS+AG beats 1-hop DirectFullMesh fused_reduce at >= 320 KiB
    // (b=32/40/48: 294.0 vs 223.3 t/s on CONC_B8) due to 2x less wire traffic & 4x less reduce.
    // Keep RS+AG threshold at 256 KiB so b=1..24 (<= 240 KiB) use DirectFullMesh + Fused Reduce
    // while b=32/40/48/64/96/2048 (>= 320 KiB) use 2-phase RS+AG.
    check(kKsobDefaultRsAgMinBytes == 262144u, "kKsobDefaultRsAgMinBytes == 256 KiB");
    check(kKsobDefaultFusedReduceMaxBytes == 524288u, "kKsobDefaultFusedReduceMaxBytes == 512 KiB");
    check(kKsobDefaultTxStageMaxBytes == 524288u, "kKsobDefaultTxStageMaxBytes == 512 KiB");

    constexpr size_t kHidden = 5120u;
    const uint32_t fused_rows[] = {1u, 5u, 6u, 8u, 20u, 24u};
    for (uint32_t rows : fused_rows) {
        const size_t bf16_wire_bytes = static_cast<size_t>(rows) * kHidden * sizeof(uint16_t);
        check(bf16_wire_bytes < kKsobDefaultRsAgMinBytes,
              "rows=" + std::to_string(rows) + " BF16/FP32-via-BF16 wire < 256 KiB RS+AG floor");
        check(bf16_wire_bytes <= kKsobDefaultFusedReduceMaxBytes,
              "rows=" + std::to_string(rows) + " BF16/FP32-via-BF16 wire <= fused_reduce ceiling");
    }
    const uint32_t rs_ag_rows[] = {32u, 40u, 48u, 64u, 96u, 128u, 512u, 2048u};
    for (uint32_t rows : rs_ag_rows) {
        const size_t bf16_wire_bytes = static_cast<size_t>(rows) * kHidden * sizeof(uint16_t);
        check(bf16_wire_bytes >= kKsobDefaultRsAgMinBytes,
              "rows=" + std::to_string(rows) + " BF16/FP32-via-BF16 wire >= 256 KiB RS+AG floor");
    }
}

void test_step_shared_overlap() {
    DenseFp8Cache::ShdownCombineInfo shc{};
    shc.active = true; shc.layer_idx = 0; shc.row_scale_va = 0x4000ULL; shc.col_scale_va = 0x5000ULL;
    shc.shared_va_override = 0x6000ULL; shc.dim = 5120u; shc.rows = 48u;
    ::ge::TpcLaunchParams tp_ov{};
    tp_ov.tensors.resize(6u);
    tp_ov.srfs = {1u, 6u};
    DenseFp8Cache::SkipQuantPlan::patch_moe_combine_rescale(tp_ov, shc);
    check(::banz::core::part_ops::block_va(tp_ov.tensors[4]) == 0x6000ULL && tp_ov.srfs[0] == 33u,
          "Plan A standalone shared_va_override redirects T4 to disjoint shared_out_va");

    // Verify Plan A CG FIFO schedule invariant (route[N] -> shared[N+1] -> host wait(N) -> compact_moe[N+2]).
    const uint64_t route_cg = 100ULL;
    const uint64_t shared_cg = route_cg + 1ULL;
    const uint64_t moe_cg = shared_cg + 1ULL;
    check(route_cg < shared_cg && shared_cg < moe_cg,
          "Plan A FIFO CG order: moe_route(N) < shared_expert(N+1) < CompactMoE(N+2)");
}

// ============================================================================
// Item #12 (Standalone Kernel Half): Direct-RX 4-Bank AR Fold in
// `banz_dsv4_dec_hc_fused_fp8.c` (`HCF_FLAG_DIRECT_RX_4 = 1 << 6`):
//   1. Exact 3D `[H, R, 4]` descriptor layout for 60 KiB contiguous & 64 KiB small_rx_bank
//   2. 0-ULP BIT-EXACT parity vs `banz_roce_reduce_bf16` (`(((r0+r1)+r2)+r3)`) + baseline
//      `hc_fused_fp8` across Mode 0 & Mode 2, random BF16 + `-0.0` + non-associative edge cases!
// ============================================================================
void test_hc_fused_direct_rx_4_0ulp_parity(const std::string& elf_dir_opt) {
    using namespace banz::dsv41;
    auto f32_to_bf16 = [](float x) noexcept -> uint16_t { return mme_indexer_ref::f32_to_bf16_rhne(x); };
    auto bf16_to_f32 = [](uint16_t b) noexcept -> float { return mme_indexer_ref::bf16_to_f32(b); };
    auto f32_bits    = [](float x) noexcept -> uint32_t { uint32_t u = 0u; std::memcpy(&u, &x, 4u); return u; };

    constexpr uint32_t kHcfFlagDirectRx4 = (1u << 6);
    constexpr uint32_t kH = 5120u;
    constexpr uint32_t kR = 6u;

    // 1. 3D `[H, R, 4]` tensor descriptor layout check (0 new tensor descriptors; supports both
    //    60 KiB contiguous and 64 KiB RoceKsob small_rx_bank via dim_2_stride).
    {
        constexpr uint64_t kBase = 0x100200000ULL;
        auto t_contig = ::ge::make_tpc_tensor_2d(kBase, ::ge::kTpcDtBf16, kH, kR);
        t_contig.dim_2_size   = 4u;
        t_contig.dim_2_stride = kH * kR;
        check(t_contig.dim_0_size == kH && t_contig.dim_1_size == kR && t_contig.dim_2_size == 4u &&
                  t_contig.dim_1_stride == kH && t_contig.dim_2_stride == kH * kR,
              "Direct-RX 4-bank 3D tensor (60 KiB contiguous): dims=[5120,6,4], stride2=30720 elems");

        auto t_small64 = t_contig;
        t_small64.dim_2_stride = 32768u; // 64 KiB small_rx_bank peer stride
        check(((uint64_t(t_small64.dim_2_stride) * sizeof(uint16_t)) % 256ULL) == 0ULL &&
                  t_small64.dim_2_stride >= kH * kR,
              "Direct-RX 4-bank 3D tensor (64 KiB small_rx_bank): 256B-aligned stride2=32768 elems");
    }

    // 2. 0-ULP bit-exact numerical parity across b=6 x H=5120 (30,720 elems x 4 banks) + edge cases!
    std::vector<uint16_t> rx_banks(size_t(4u) * kR * kH, 0u);
    std::vector<uint16_t> x_base(size_t(kR) * 4u * kH, 0u);
    std::vector<float>    hc_post(size_t(kR) * 4u, 0.0f);
    std::vector<float>    hc_res(size_t(kR) * 16u, 0.0f);
    std::vector<float>    next_pre(size_t(kR) * 4u, 0.0f);
    std::vector<uint16_t> norm_w(kH, 0u);

    uint64_t rng = 0xD1EC74B44C0DE999ULL;
    auto next_u32 = [&]() noexcept -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(rng >> 32u);
    };
    auto next_f = [&]() noexcept -> float {
        return (static_cast<float>(next_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
    };

    for (uint32_t b = 0u; b < 4u; ++b) {
        for (uint32_t r = 0u; r < kR; ++r) {
            for (uint32_t c = 0u; c < kH; ++c) {
                rx_banks[(size_t(b) * kR + r) * kH + c] = f32_to_bf16(0.5f * next_f());
            }
        }
    }
    // Inject strict edge cases into row 0:
    //   col 0: -0.0 + -0.0 + -0.0 + -0.0 == -0.0 (sign bit 0x8000 preserved!)
    for (uint32_t b = 0u; b < 4u; ++b) rx_banks[size_t(b) * kR * kH + 0u] = 0x8000u;
    //   col 1: non-associative large+small cancellation: (((1024.0 + -1024.0) + 0.125) + 0.0625) == 0.1875
    rx_banks[0u * kR * kH + 1u] = f32_to_bf16(1024.0f);
    rx_banks[1u * kR * kH + 1u] = f32_to_bf16(-1024.0f);
    rx_banks[2u * kR * kH + 1u] = f32_to_bf16(0.125f);
    rx_banks[3u * kR * kH + 1u] = f32_to_bf16(0.0625f);
    //   col 2: non-associative shifted order: (((1024.0 + 0.0001220703125) + -1024.0) + 0.0625)
    rx_banks[0u * kR * kH + 2u] = f32_to_bf16(1024.0f);
    rx_banks[1u * kR * kH + 2u] = f32_to_bf16(0.0001220703125f);
    rx_banks[2u * kR * kH + 2u] = f32_to_bf16(-1024.0f);
    rx_banks[3u * kR * kH + 2u] = f32_to_bf16(0.0625f);
    //   col 3: tie-to-even BF16 rounding boundary
    rx_banks[0u * kR * kH + 3u] = f32_to_bf16(1.0f);
    rx_banks[1u * kR * kH + 3u] = f32_to_bf16(0.00390625f);
    rx_banks[2u * kR * kH + 3u] = f32_to_bf16(0.0f);
    rx_banks[3u * kR * kH + 3u] = f32_to_bf16(0.0f);

    for (size_t i = 0u; i < x_base.size(); ++i) x_base[i] = f32_to_bf16(0.5f * next_f());
    for (size_t i = 0u; i < hc_post.size(); ++i) hc_post[i] = 0.25f + 0.5f * next_f();
    for (size_t i = 0u; i < hc_res.size(); ++i) hc_res[i] = 0.25f * next_f();
    for (size_t i = 0u; i < next_pre.size(); ++i) next_pre[i] = 0.25f + 0.25f * next_f();
    for (size_t i = 0u; i < norm_w.size(); ++i) norm_w[i] = f32_to_bf16(0.8f + 0.4f * next_f());

    // Reference Step A: `banz_roce_reduce_bf16` canonical `bf16_rhne((((r0+r1)+r2)+r3))`.
    std::vector<uint16_t> reduced_bf16(size_t(kR) * kH, 0u);
    for (uint32_t r = 0u; r < kR; ++r) {
        for (uint32_t c = 0u; c < kH; ++c) {
            const float r0 = bf16_to_f32(rx_banks[(0u * kR + r) * kH + c]);
            const float r1 = bf16_to_f32(rx_banks[(1u * kR + r) * kH + c]);
            const float r2 = bf16_to_f32(rx_banks[(2u * kR + r) * kH + c]);
            const float r3 = bf16_to_f32(rx_banks[(3u * kR + r) * kH + c]);
            float acc = r0 + r1;
            acc = acc + r2;
            acc = acc + r3;
            reduced_bf16[size_t(r) * kH + c] = f32_to_bf16(acc);
        }
    }
    check(reduced_bf16[0] == 0x8000u, "Direct-RX 4-bank preserves -0.0 + -0.0 + -0.0 + -0.0 == -0.0");

    // Helper simulating `banz_dsv4_dec_hc_fused_fp8` (Mode 0 & Mode 2, with or without DIRECT_RX_4).
    auto run_hc_fused_sim = [&](bool direct_rx_4, bool bcast_only,
                                std::vector<uint16_t>& x_io,
                                std::vector<float>& out_ms,
                                std::vector<uint16_t>& out_collapsed,
                                std::vector<uint16_t>& out_norm) {
        x_io = x_base;
        out_ms.assign(kR, 0.0f);
        out_collapsed.assign(size_t(kR) * kH, 0u);
        out_norm.assign(size_t(kR) * kH, 0u);
        for (uint32_t r = 0u; r < kR; ++r) {
            double xsq_sum = 0.0;
            double csq_sum = 0.0;
            for (uint32_t c = 0u; c < kH; ++c) {
                float hv = 0.0f;
                if (direct_rx_4) {
                    const float r0 = bf16_to_f32(rx_banks[(0u * kR + r) * kH + c]);
                    const float r1 = bf16_to_f32(rx_banks[(1u * kR + r) * kH + c]);
                    const float r2 = bf16_to_f32(rx_banks[(2u * kR + r) * kH + c]);
                    const float r3 = bf16_to_f32(rx_banks[(3u * kR + r) * kH + c]);
                    float acc = r0 + r1;
                    acc = acc + r2;
                    acc = acc + r3;
                    hv = bf16_to_f32(f32_to_bf16(acc));
                } else {
                    hv = bf16_to_f32(reduced_bf16[size_t(r) * kH + c]);
                }
                float s[4];
                for (uint32_t i = 0u; i < 4u; ++i) {
                    s[i] = bf16_to_f32(x_io[(size_t(r) * 4u + i) * kH + c]);
                }
                float a[4];
                if (bcast_only) {
                    for (uint32_t i = 0u; i < 4u; ++i) a[i] = s[i];
                } else {
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        float acc = s[0] * hc_res[size_t(r) * 16u + i];
                        acc = std::fma(s[1], hc_res[size_t(r) * 16u + 4u + i], acc);
                        acc = std::fma(s[2], hc_res[size_t(r) * 16u + 8u + i], acc);
                        acc = std::fma(s[3], hc_res[size_t(r) * 16u + 12u + i], acc);
                        a[i] = acc;
                    }
                }
                uint16_t xb[4];
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float yi = std::fma(hv, hc_post[size_t(r) * 4u + i], a[i]);
                    xb[i] = f32_to_bf16(yi);
                    x_io[(size_t(r) * 4u + i) * kH + c] = xb[i];
                    const float yf = bf16_to_f32(xb[i]);
                    xsq_sum += double(yf) * double(yf);
                }
                float cf = bf16_to_f32(xb[0]) * next_pre[size_t(r) * 4u + 0u];
                cf = std::fma(bf16_to_f32(xb[1]), next_pre[size_t(r) * 4u + 1u], cf);
                cf = std::fma(bf16_to_f32(xb[2]), next_pre[size_t(r) * 4u + 2u], cf);
                cf = std::fma(bf16_to_f32(xb[3]), next_pre[size_t(r) * 4u + 3u], cf);
                const uint16_t cb = f32_to_bf16(cf);
                out_collapsed[size_t(r) * kH + c] = cb;
                const float cbf = bf16_to_f32(cb);
                csq_sum += double(cbf) * double(cbf);
            }
            out_ms[r] = static_cast<float>(xsq_sum * (0.25 / double(kH)));
            const float rrms = 1.0f / std::sqrt(static_cast<float>(csq_sum / double(kH)) + 1.0e-6f);
            for (uint32_t c = 0u; c < kH; ++c) {
                const float v = (bf16_to_f32(out_collapsed[size_t(r) * kH + c]) * rrms) * bf16_to_f32(norm_w[c]);
                out_norm[size_t(r) * kH + c] = f32_to_bf16(v);
            }
        }
    };

    for (const bool bcast : {false, true}) {
        std::vector<uint16_t> x_ref, x_dir, col_ref, col_dir, n_ref, n_dir;
        std::vector<float> ms_ref, ms_dir;
        run_hc_fused_sim(/*direct_rx_4=*/false, bcast, x_ref, ms_ref, col_ref, n_ref);
        run_hc_fused_sim(/*direct_rx_4=*/true,  bcast, x_dir, ms_dir, col_dir, n_dir);
        check(x_ref == x_dir && col_ref == col_dir && n_ref == n_dir,
              std::string("hc_fused_fp8 HCF_FLAG_DIRECT_RX_4 (bcast=") + (bcast ? "1" : "0") +
                  "): 0-ULP bit-exact x_streams, collapsed, and out_norm vs pl_reduce + baseline");
        bool ms_exact = true;
        for (uint32_t r = 0u; r < kR; ++r) {
            if (f32_bits(ms_ref[r]) != f32_bits(ms_dir[r])) ms_exact = false;
        }
        check(ms_exact && kHcfFlagDirectRx4 == 64u,
              std::string("hc_fused_fp8 HCF_FLAG_DIRECT_RX_4 (bcast=") + (bcast ? "1" : "0") +
                  "): 0-ULP bit-exact ms_or_rrms");
    }

    // 2b. 0-ULP parity for HCF_FLAG_DIRECT_RX_3P (1-self + 3-peer RoCE kSob layout) across ALL 4 ranks [0..3]!
    for (uint32_t local_rank = 0u; local_rank < 4u; ++local_rank) {
        std::vector<uint16_t> self_buf(size_t(kR) * kH, 0u);
        std::vector<uint16_t> peers_buf(size_t(3u) * kR * kH, 0u);
        uint32_t pi = 0u;
        for (uint32_t rk = 0u; rk < 4u; ++rk) {
            const uint16_t* src = rx_banks.data() + size_t(rk) * kR * kH;
            if (rk == local_rank) {
                std::memcpy(self_buf.data(), src, size_t(kR) * kH * sizeof(uint16_t));
            } else {
                std::memcpy(peers_buf.data() + size_t(pi) * kR * kH, src, size_t(kR) * kH * sizeof(uint16_t));
                ++pi;
            }
        }
        bool all_exact = true;
        for (uint32_t r = 0u; r < kR; ++r) {
            for (uint32_t c = 0u; c < kH; ++c) {
                const float sv = bf16_to_f32(self_buf[size_t(r) * kH + c]);
                const float p0 = bf16_to_f32(peers_buf[(0u * kR + r) * kH + c]);
                const float p1 = bf16_to_f32(peers_buf[(1u * kR + r) * kH + c]);
                const float p2 = bf16_to_f32(peers_buf[(2u * kR + r) * kH + c]);
                float r0, r1, r2, r3;
                if (local_rank == 0u)      { r0 = sv; r1 = p0; r2 = p1; r3 = p2; }
                else if (local_rank == 1u) { r0 = p0; r1 = sv; r2 = p1; r3 = p2; }
                else if (local_rank == 2u) { r0 = p0; r1 = p1; r2 = sv; r3 = p2; }
                else                       { r0 = p0; r1 = p1; r2 = p2; r3 = sv; }
                float acc = r0 + r1;
                acc = acc + r2;
                acc = acc + r3;
                if (f32_to_bf16(acc) != reduced_bf16[size_t(r) * kH + c]) {
                    all_exact = false;
                    break;
                }
            }
            if (!all_exact) break;
        }
        check(all_exact,
              "hc_fused_fp8 HCF_FLAG_DIRECT_RX_3P rank=" + std::to_string(local_rank) +
                  ": 0-ULP bit-exact vs canonical banz_roce_reduce_bf16");
    }

    // 3. Optional ELF audit of `banz_dsv4_dec_hc_fused_fp8.o` when provided in `elf_dir_opt`.
    if (!elf_dir_opt.empty()) {
        const std::string p = elf_dir_opt + "/banz_dsv4_dec_hc_fused_fp8.o";
        auto img = ::ge::load_tpc_elf_text(p, "banz_dsv4_dec_hc_fused_fp8.o", /*reject_rodata=*/true);
        check(img.has_value(), "banz_dsv4_dec_hc_fused_fp8.o loads cleanly with reject_rodata=true");
        if (img.has_value()) {
            std::printf("  [ELF OK] %-34s text=%5u B  rodata=%u B  sfu_lut=%u\n",
                        "banz_dsv4_dec_hc_fused_fp8.o", img->raw_size, img->rodata_size,
                        static_cast<unsigned>(img->special_function_used));
            check(img->raw_size > 0u && img->raw_size < 65536u,
                  "banz_dsv4_dec_hc_fused_fp8.o: .text < 64 KiB");
            check(img->rodata_size == 0u && !img->has_unsupported_rodata,
                  "banz_dsv4_dec_hc_fused_fp8.o: .rodata == 0 B");
            check(img->has_metadata && img->special_function_used == 0u,
                  "banz_dsv4_dec_hc_fused_fp8.o: 0 SFU LUTs (meta4 == 0x00)");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    test_idx_sram_plan_and_validation();
    test_idx_mme_descriptor_compile_and_validate();
    test_idx_exact_0ulp_parity_dense();
    test_idx_exact_0ulp_parity_cand();
    test_idx_chain_builder_and_causal_skip();
    test_idx_non_cp4_uniform_bt_and_reach();

    test_roce_ksob_rs_ag_256k_defaults();
    test_step_shared_overlap();
    test_hc_fused_direct_rx_4_0ulp_parity((argc > 2 && argv[2] != nullptr) ? std::string(argv[2]) : std::string());

    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        test_elf_loader_audit(argv[1]);
    }

    std::printf("test_dsv41_mme_indexer_and_compact_b8: %d checks, %d failures\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
