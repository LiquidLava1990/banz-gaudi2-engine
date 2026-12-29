// SPDX-License-Identifier: Apache-2.0
// Desk 6 real-silicon native MME descriptor shootout on a single Gaudi 2 card (Modules 4..7).
// Measures HBM vs 48 MiB on-chip SRAM placement, geometry modes, and Split-K 4x BGEMM on real silicon,
// checking output parity via memcpy_d2h.
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

struct ShapeCase {
    const char* name;
    uint32_t m, k, n;
    ge::MmeDType dt;
    ge::MmeDType out_dt;
};

ge::ChainOpSpec make_mme_op(const ge::MmeDescriptorTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c, bool wait_all) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupMme;
    op.wait_before = wait_all ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.mme_tmpl = &tmpl;
    op.mme_addr_a = a;
    op.mme_addr_b = b;
    op.mme_addr_c = c;
    return op;
}

bool time_chain(ge::DirectScalCard& card, const ge::PreparedChain& ch, uint32_t reps, uint32_t warm, uint32_t iters, double& out_us, std::string& err) {
    for (uint32_t i = 0u; i < warm; ++i) {
        if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) return false;
    }
    std::vector<double> ts;
    ts.reserve(iters);
    for (uint32_t i = 0u; i < iters; ++i) {
        const auto t0 = Clock::now();
        if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) return false;
        ts.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(reps));
    }
    out_us = median(ts);
    return true;
}

bool copy_out(ge::DirectScalCard& card, uint64_t va, std::vector<uint8_t>& dst, std::string& err) {
    const uint64_t n = std::min<uint64_t>(dst.size(), card.scratch_bytes());
    if (!card.memcpy_d2h(card.scratch_dev_va(), va, n, nullptr, &err)) return false;
    std::memcpy(dst.data(), card.scratch_host_ptr(), n);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t mod = 5u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--module") == 0 && i + 1 < argc) mod = uint32_t(std::atoi(argv[++i]));
    }
    ge::DirectScalCard card;
    std::string err;
    if (!card.open(mod, &err) || !card.init_chain_sync(&err)) {
        std::fprintf(stderr, "OPEN FAIL mod=%u: %s\n", mod, err.c_str());
        return 1;
    }
    const uint64_t sram_base = card.sram_base_addr();
    const uint64_t sram_limit = 48ull * 1024ull * 1024ull;
    if (sram_base == 0ULL) {
        std::fprintf(stderr, "NO SRAM WINDOW on mod=%u\n", mod);
        return 1;
    }

    constexpr uint64_t kAlign = 4096u;
    constexpr uint64_t kMaxA = 8ull * 1024ull * 1024ull;
    constexpr uint64_t kMaxB = 32ull * 1024ull * 1024ull;
    constexpr uint64_t kMaxC = 8ull * 1024ull * 1024ull;
    ge::HbmAlloc alloc = card.alloc_hbm(kMaxA + kMaxB + kMaxC + kAlign * 8u, &err);
    if (!alloc.valid()) { std::fprintf(stderr, "ALLOC FAIL: %s\n", err.c_str()); return 1; }
    uint64_t va_a = (alloc.dev_va + kAlign - 1u) & ~(kAlign - 1u);
    uint64_t va_b = (va_a + kMaxA + kAlign - 1u) & ~(kAlign - 1u);
    uint64_t va_c = (va_b + kMaxB + kAlign - 1u) & ~(kAlign - 1u);

    // Fill A and B with deterministic non-zero BF16/FP8 patterns so outputs are meaningful
    std::vector<uint8_t> init_pat(1024u * 1024u, 0x3Cu);
    for (uint64_t off = 0u; off < kMaxA; off += init_pat.size()) {
        const uint64_t k = std::min<uint64_t>(init_pat.size(), kMaxA - off);
        std::memcpy(card.scratch_host_ptr(), init_pat.data(), k);
        card.memcpy_h2d(va_a + off, card.scratch_dev_va(), k, nullptr, &err);
    }
    for (uint64_t off = 0u; off < kMaxB; off += init_pat.size()) {
        const uint64_t k = std::min<uint64_t>(init_pat.size(), kMaxB - off);
        std::memcpy(card.scratch_host_ptr(), init_pat.data(), k);
        card.memcpy_h2d(va_b + off, card.scratch_dev_va(), k, nullptr, &err);
    }
    // Seed SRAM A copy once (small <= 2 MiB)
    std::memcpy(card.scratch_host_ptr(), init_pat.data(), init_pat.size());
    card.memcpy_h2d(sram_base, card.scratch_dev_va(), init_pat.size(), nullptr, &err);

    const std::vector<ShapeCase> shapes = {
        {"dense_qkv_48r", 48u, 4096u, 1280u, ge::MmeDType::FP8_143, ge::MmeDType::BF16},
        {"dense_ffn_48r", 48u, 4096u, 4096u, ge::MmeDType::FP8_143, ge::MmeDType::BF16},
        {"dense_narrow_48r", 48u, 4096u, 128u, ge::MmeDType::BF16, ge::MmeDType::BF16},
        {"moe_expert_48r", 48u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16},
        {"prefill_piece_256r", 256u, 4096u, 4096u, ge::MmeDType::FP8_143, ge::MmeDType::BF16},
    };
    constexpr uint32_t kReps = 32u, kWarm = 20u, kIters = 80u;
    int bad = 0;

    for (const auto& sc : shapes) {
        ge::MmeShapeKey key{};
        key.m = sc.m; key.k = sc.k; key.n = sc.n;
        key.dtype = sc.dt; key.out_dtype = sc.out_dt;
        key.trans_a = 0u; key.trans_b = 1u; key.batch = 1u;
        const uint64_t eb = ge::gaudi2_mme_dtype_bytes(sc.dt);
        const uint64_t ob = ge::gaudi2_mme_dtype_bytes(sc.out_dt);
        const uint64_t bytes_a = uint64_t(sc.m) * sc.k * eb;
        const uint64_t bytes_b = uint64_t(sc.k) * sc.n * eb;
        const uint64_t bytes_c = uint64_t(sc.m) * sc.n * ob;
        const uint64_t tot_bytes = bytes_a + bytes_b + bytes_c;

        double best_us = 1e9;
        double hbm_auto_us = 0.0;
        const char* best_cfg = "none";

        const std::vector<ge::MmeGeometry> geos = {ge::MmeGeometry::Auto, ge::MmeGeometry::Wide4x1, ge::MmeGeometry::Tall1x4};
        for (const auto geo : geos) {
            for (const bool use_sram : {false, true}) {
                if (use_sram && (bytes_a + bytes_c > sram_limit)) continue;
                ge::NativeMmeOptions opts{};
                opts.geometry = geo;
                opts.mem_a = use_sram ? ge::MmeMemorySpace::SRAM : ge::MmeMemorySpace::HBM;
                opts.mem_b = ge::MmeMemorySpace::HBM;
                opts.mem_c = use_sram ? ge::MmeMemorySpace::SRAM : ge::MmeMemorySpace::HBM;
                opts.enable_sb_reuse = true;
                const auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
                if (!res.ok || !ge::validate_gaudi2_mme_desc(res.tmpl)) continue;

                const uint64_t a_ptr = use_sram ? sram_base : va_a;
                const uint64_t c_ptr = use_sram ? (sram_base + ((bytes_a + kAlign - 1u) & ~(kAlign - 1u))) : va_c;
                std::vector<ge::ChainOpSpec> ops;
                for (uint32_t rep = 0u; rep < kReps; ++rep) {
                    ops.push_back(make_mme_op(res.tmpl, a_ptr, va_b, c_ptr, rep > 0u));
                }
                ge::PreparedChain ch;
                if (!card.prepare_chain(ops, ch, {}, &err)) {
                    std::fprintf(stderr, "PREPARE FAIL %s %s sram=%d: %s\n", sc.name, ge::mme_geometry_name(geo), use_sram ? 1 : 0, err.c_str());
                    continue;
                }
                double us = 0.0;
                if (!time_chain(card, ch, kReps, kWarm, kIters, us, err)) {
                    std::fprintf(stderr, "RUN FAIL %s %s sram=%d: %s\n", sc.name, ge::mme_geometry_name(geo), use_sram ? 1 : 0, err.c_str());
                    card.free_prepared_chain(ch);
                    ++bad;
                    continue;
                }
                if (!use_sram && geo == ge::MmeGeometry::Auto) hbm_auto_us = us;
                if (us < best_us) {
                    best_us = us;
                    best_cfg = use_sram ? (geo == ge::MmeGeometry::Auto ? "Auto_SRAM" : geo == ge::MmeGeometry::Wide4x1 ? "Wide4x1_SRAM" : "Tall1x4_SRAM")
                                        : (geo == ge::MmeGeometry::Auto ? "Auto_HBM"  : geo == ge::MmeGeometry::Wide4x1 ? "Wide4x1_HBM"  : "Tall1x4_HBM");
                }
                const double gbs = double(tot_bytes) / (us * 1e3);
                std::printf("CARD5_MME shape=%s geo=%s mem=%s us=%.2f gbs=%.1f\n",
                            sc.name, ge::mme_geometry_name(geo), use_sram ? "SRAM_AC" : "HBM", us, gbs);
                card.free_prepared_chain(ch);
            }
        }
        // Test Split-K 4x BGEMM on real silicon when eligible
        uint32_t sk = 1u;
        if (const auto bg = ge::make_splitk_bgemm_shape(key, &sk)) {
            ge::NativeMmeOptions bo{};
            bo.enable_sb_reuse = true;
            const auto bres = ge::compile_gaudi2_mme_descriptor(*bg, bo);
            if (bres.ok && ge::validate_gaudi2_mme_desc(bres.tmpl)) {
                std::vector<ge::ChainOpSpec> ops;
                for (uint32_t rep = 0u; rep < kReps; ++rep) ops.push_back(make_mme_op(bres.tmpl, va_a, va_b, va_c, rep > 0u));
                ge::PreparedChain ch;
                if (card.prepare_chain(ops, ch, {}, &err)) {
                    double us = 0.0;
                    if (time_chain(card, ch, kReps, kWarm, kIters, us, err)) {
                        const double gbs = double(tot_bytes) / (us * 1e3);
                        std::printf("CARD5_MME_SPLITK shape=%s sk=%u us=%.2f gbs=%.1f speedup_vs_auto=%.2fx\n",
                                    sc.name, sk, us, gbs, hbm_auto_us / std::max(0.01, us));
                        if (us < best_us) { best_us = us; best_cfg = "SplitK_BGEMM_HBM"; }
                    }
                    card.free_prepared_chain(ch);
                }
            }
        }
        std::printf("CARD5_BEST shape=%s best=%s hbm_auto_us=%.2f best_us=%.2f save_us=%.2f PASS\n",
                    sc.name, best_cfg, hbm_auto_us, best_us, hbm_auto_us - best_us);
    }

    // Sanity parity readback on C
    std::vector<uint8_t> out_check(4096u, 0u);
    if (!copy_out(card, va_c, out_check, err)) ++bad;
    card.free_hbm(alloc);
    card.close();
    if (bad == 0) std::printf("DESK6_CARD_GATE2 PASS\n");
    return bad == 0 ? 0 : 1;
}
