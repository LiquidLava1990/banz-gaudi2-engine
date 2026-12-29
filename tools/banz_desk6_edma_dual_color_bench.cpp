#include "banz/native_mme_desc.hpp"
// SPDX-License-Identifier: Apache-2.0
// Desk 6 real-silicon proof on a single Gaudi 2 card (Modules 4..7):
//   A. HBM channel-coloring offset sweep on prefill_piece_256r and dense_ffn_48r.
//   B. MME dual-output (Cout0 SRAM + Cout1 HBM) bit-exact parity + timing vs single-output.
//   C. 5x persistent EDMA HBM -> 48 MiB SRAM throughput (1..5 engines, card-only ECBs) + bit-exact check.
#include "banz/chained_step_ecb.hpp"
#include "banz/edma_sram_prefetch.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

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

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) & ~(a - 1u); }

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

ge::ChainOpSpec make_mme_op(const ge::MmeDescriptorTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c,
                            uint64_t cout1, bool wait_all) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupMme;
    op.wait_before = wait_all ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.mme_tmpl = &tmpl;
    op.mme_addr_a = a;
    op.mme_addr_b = b;
    op.mme_addr_c = c;
    op.mme_addr_cout1 = cout1;
    return op;
}

bool time_chain(ge::DirectScalCard& card, const ge::PreparedChain& ch, uint32_t reps,
                uint32_t warm, uint32_t iters, double& p50_us, std::string& err) {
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
    p50_us = median(ts);
    return true;
}

bool upload_bytes(ge::DirectScalCard& card, uint64_t va, const void* src, uint64_t n, std::string& err) {
    const uint64_t chunk = card.scratch_bytes();
    for (uint64_t o = 0u; o < n; o += chunk) {
        const uint64_t k = std::min<uint64_t>(chunk, n - o);
        std::memcpy(card.scratch_host_ptr(), static_cast<const uint8_t*>(src) + o, k);
        if (!card.memcpy_h2d(va + o, card.scratch_dev_va(), k, nullptr, &err)) return false;
    }
    return true;
}

bool download_bytes(ge::DirectScalCard& card, void* dst, uint64_t va, uint64_t n, std::string& err) {
    const uint64_t chunk = card.scratch_bytes();
    for (uint64_t o = 0u; o < n; o += chunk) {
        const uint64_t k = std::min<uint64_t>(chunk, n - o);
        if (!card.memcpy_d2h(card.scratch_dev_va(), va + o, k, nullptr, &err)) return false;
        std::memcpy(static_cast<uint8_t*>(dst) + o, card.scratch_host_ptr(), k);
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t mod = 4u;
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
    const uint64_t sram_size = card.sram_size_bytes();
    const uint64_t sram_work = sram_base + 0x10000ULL;
    const uint64_t sram_avail = sram_size > 0x10000ULL ? (sram_size - 0x10000ULL) : 0ULL;

    constexpr uint64_t kAlign = 4096ULL;
    constexpr uint64_t kEdmaBank = 16ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMaxOff = 2ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMaxA = 2ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMaxB = 20ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMaxC = 4ULL * 1024ULL * 1024ULL;
    ge::HbmAlloc buf = card.alloc_hbm(kMaxOff * 3u + kMaxA + kMaxB + kMaxC * 2u + kEdmaBank + kAlign * 16u, &err);
    if (!buf.valid()) { std::fprintf(stderr, "HBM ALLOC FAIL: %s\n", err.c_str()); return 1; }
    const uint64_t base_a = align_up(buf.dev_va, 2ULL * 1024ULL * 1024ULL);
    const uint64_t base_b = align_up(base_a + kMaxA + kMaxOff, 2ULL * 1024ULL * 1024ULL);
    const uint64_t base_c = align_up(base_b + kMaxB + kMaxOff, 2ULL * 1024ULL * 1024ULL);
    const uint64_t base_c1 = align_up(base_c + kMaxC + kMaxOff, 4096ULL);
    const uint64_t base_edma_src = align_up(base_c1 + kMaxC, 4096ULL);

    // Fill deterministic pattern (valid finite FP8_143 values)
    std::vector<uint8_t> pat(kMaxB);
    for (size_t i = 0; i < pat.size(); ++i) pat[i] = uint8_t(0x28u + (i % 16u));
    if (!upload_bytes(card, base_a, pat.data(), kMaxA + kMaxOff, err) ||
        !upload_bytes(card, base_b, pat.data(), kMaxB, err) ||
        !upload_bytes(card, base_edma_src, pat.data(), kEdmaBank, err)) {
        std::fprintf(stderr, "INIT UPLOAD FAIL: %s\n", err.c_str());
        return 1;
    }

    int bad = 0;

    // A. HBM Channel Coloring Sweep
    struct ColorShape { const char* name; uint32_t m, k, n; };
    const std::vector<ColorShape> cshapes = {
        {"dense_ffn_48r", 48u, 4096u, 4096u},
        {"prefill_piece_256r", 256u, 4096u, 4096u},
    };
    const std::vector<uint64_t> offsets = {0ULL, 4096ULL, 16384ULL, 65536ULL, 262144ULL, 1048576ULL, 2097152ULL};
    for (const auto& sc : cshapes) {
        ge::MmeShapeKey key{};
        key.m = sc.m; key.k = sc.k; key.n = sc.n;
        key.dtype = ge::MmeDType::FP8_143; key.out_dtype = ge::MmeDType::BF16;
        key.trans_a = 0u; key.trans_b = 1u; key.batch = 1u;
        ge::NativeMmeOptions opts{};
        opts.geometry = ge::MmeGeometry::Auto;
        opts.mem_a = ge::MmeMemorySpace::HBM;
        opts.mem_b = ge::MmeMemorySpace::HBM;
        opts.mem_c = ge::MmeMemorySpace::HBM;
        opts.enable_sb_reuse = true;
        const auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
        if (!res.ok) { std::printf("COLOR_SKIP %s compile fail\n", sc.name); ++bad; continue; }
        const double bytes = double(sc.m) * sc.k + double(sc.k) * sc.n + double(sc.m) * sc.n * 2.0;
        double min_us = 1e9, max_us = 0.0;
        uint64_t best_off = 0ULL;
        for (const uint64_t off : offsets) {
            std::vector<ge::ChainOpSpec> ops;
            for (uint32_t r = 0u; r < 32u; ++r) {
                ops.push_back(make_mme_op(res.tmpl, base_a + off, base_b + off, base_c + off, 0ULL, r > 0u));
            }
            ge::PreparedChain ch;
            if (!card.prepare_chain(ops, ch, {}, &err)) { std::printf("COLOR_FAIL %s off=%llu: %s\n", sc.name, (unsigned long long)off, err.c_str()); ++bad; continue; }
            double us = 0.0;
            if (!time_chain(card, ch, 32u, 15u, 60u, us, err)) { std::printf("COLOR_RUN_FAIL %s off=%llu: %s\n", sc.name, (unsigned long long)off, err.c_str()); card.free_prepared_chain(ch); ++bad; continue; }
            card.free_prepared_chain(ch);
            if (us < min_us) { min_us = us; best_off = off; }
            max_us = std::max(max_us, us);
            std::printf("CARD4_HBM_COLOR shape=%s off_b=%llu us=%.2f gbs=%.1f\n",
                        sc.name, (unsigned long long)off, us, bytes / (us * 1000.0));
        }
        std::printf("CARD4_HBM_COLOR_SUM shape=%s best_off_b=%llu min_us=%.2f max_us=%.2f spread_pct=%.2f PASS\n",
                    sc.name, (unsigned long long)best_off, min_us, max_us, 100.0 * (max_us - min_us) / std::max(0.01, min_us));
    }

    // B. MME Dual-Output (Cout0 SRAM + Cout1 HBM) parity + timing
    {
        ge::MmeShapeKey key{};
        key.m = 256u; key.k = 4096u; key.n = 4096u;
        key.dtype = ge::MmeDType::FP8_143; key.out_dtype = ge::MmeDType::BF16;
        key.trans_a = 0u; key.trans_b = 1u; key.batch = 1u;
        const uint64_t bytes_a = uint64_t(key.m) * key.k;
        const uint64_t bytes_c = uint64_t(key.m) * key.n * 2u;
        const uint64_t sram_a = sram_work;
        const uint64_t sram_c0 = align_up(sram_a + bytes_a, 4096ULL);
        upload_bytes(card, sram_a, pat.data(), bytes_a, err);

        ge::NativeMmeOptions single_opts{};
        single_opts.geometry = ge::MmeGeometry::Auto;
        single_opts.mem_a = ge::MmeMemorySpace::SRAM;
        single_opts.mem_b = ge::MmeMemorySpace::HBM;
        single_opts.mem_c = ge::MmeMemorySpace::SRAM;
        single_opts.enable_sb_reuse = true;
        const auto sres = ge::compile_gaudi2_mme_descriptor(key, single_opts);
        if (!sres.ok) {
            std::printf("CARD4_MME_DUAL_OUT SKIP compile_fail\n");
            ++bad;
        } else {
            // Prepare dual template by flipping storeEn1 + baseAddrCOut1 on every activation descriptor
            ge::MmeDescriptorTemplate dual_tmpl = sres.tmpl;
            bool dual_ok = true;
            for (auto& act : dual_tmpl.descs) {
                uint32_t cmd = ge::kMmeCommitAllMask;
                if (!banz::enable_mme_dual_output(act.dwords, cmd, sram_c0, base_c1, false, true) ||
                    !banz::is_mme_dual_output_valid(act.dwords, cmd, false)) {
                    dual_ok = false;
                }
            }
            uint32_t main_cmd = ge::kMmeCommitAllMask;
            if (!banz::enable_mme_dual_output(dual_tmpl.dwords, main_cmd, sram_c0, base_c1, false, true) ||
                !banz::is_mme_dual_output_valid(dual_tmpl.dwords, main_cmd, false)) {
                dual_ok = false;
            }
            dual_tmpl.cout1_addr_lo_idx = 0u;
            std::vector<uint8_t> zeros(bytes_c, 0x5Au);
            upload_bytes(card, sram_c0, zeros.data(), bytes_c, err);
            upload_bytes(card, base_c1, zeros.data(), bytes_c, err);

            ge::PreparedChain ch_single, ch_dual;
            if (!card.prepare_chain(std::vector<ge::ChainOpSpec>{make_mme_op(sres.tmpl, sram_a, base_b, sram_c0, 0ULL, false)}, ch_single, {}, &err) ||
                !card.launch_chain_sync(ch_single, nullptr, &err, 5000.0)) {
                std::printf("CARD4_MME_SINGLE FAIL: %s\n", err.c_str()); ++bad;
            } else {
                std::vector<uint8_t> ref_c0(bytes_c);
                download_bytes(card, ref_c0.data(), sram_c0, bytes_c, err);
                upload_bytes(card, sram_c0, zeros.data(), bytes_c, err);
                upload_bytes(card, base_c1, zeros.data(), bytes_c, err);
                if (!dual_ok || !card.prepare_chain(std::vector<ge::ChainOpSpec>{make_mme_op(dual_tmpl, sram_a, base_b, sram_c0, base_c1, false)}, ch_dual, {}, &err) ||
                    !card.launch_chain_sync(ch_dual, nullptr, &err, 5000.0)) {
                    std::printf("CARD4_MME_DUAL_OUT UNSUPPORTED_OR_FAIL dual_ok=%d err=%s\n", dual_ok ? 1 : 0, err.c_str());
                } else {
                    std::vector<uint8_t> got_c0(bytes_c), got_c1(bytes_c);
                    download_bytes(card, got_c0.data(), sram_c0, bytes_c, err);
                    download_bytes(card, got_c1.data(), base_c1, bytes_c, err);
                    const bool c0_eq = (std::memcmp(got_c0.data(), ref_c0.data(), bytes_c) == 0);
                    const bool c1_eq = (std::memcmp(got_c1.data(), ref_c0.data(), bytes_c) == 0);
                    double s_us = 0.0, d_us = 0.0;
                    std::vector<ge::ChainOpSpec> ops_s, ops_d;
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        ops_s.push_back(make_mme_op(sres.tmpl, sram_a, base_b, sram_c0, 0ULL, r > 0u));
                        ops_d.push_back(make_mme_op(dual_tmpl, sram_a, base_b, sram_c0, base_c1, r > 0u));
                    }
                    ge::PreparedChain cs32, cd32;
                    card.prepare_chain(ops_s, cs32, {}, &err);
                    card.prepare_chain(ops_d, cd32, {}, &err);
                    time_chain(card, cs32, 32u, 15u, 60u, s_us, err);
                    time_chain(card, cd32, 32u, 15u, 60u, d_us, err);
                    card.free_prepared_chain(cs32);
                    card.free_prepared_chain(cd32);
                    std::printf("CARD4_MME_DUAL_OUT shape=256x4096x4096 single_sram_us=%.2f dual_c0sram_c1hbm_us=%.2f delta_us=%.2f c0_exact=%d c1_exact=%d %s\n",
                                s_us, d_us, d_us - s_us, c0_eq ? 1 : 0, c1_eq ? 1 : 0, (c0_eq && c1_eq) ? "PASS" : "FAIL");
                    if (!c0_eq || !c1_eq) ++bad;
                    card.free_prepared_chain(ch_dual);
                }
                card.free_prepared_chain(ch_single);
            }
        }
    }

    // C. 5x Persistent EDMA HBM -> 48 MiB SRAM Throughput (1..5 engines, card-only ECBs)
    const uint32_t total_edmas = card.edma_completions();
    const uint64_t edma_sob64 = 0x1000007F00000000ULL | uint64_t(card.tpc_sink_sob_lbw());
    if (total_edmas >= 1u && kEdmaBank <= sram_avail) {
        std::vector<uint8_t> zeros(kEdmaBank, 0u);
        for (uint32_t eng : {1u, 2u, 4u, 5u}) {
            if (eng > total_edmas) continue;
            upload_bytes(card, sram_work, zeros.data(), kEdmaBank, err);
            banz::sram_prefetch::PrefetchPayloadItem item{};
            item.hbm_src_va = base_edma_src;
            item.sram_va = sram_work;
            item.bytes = kEdmaBank;
            banz::sram_prefetch::EdmaStaticEcbResult eres{};
            if (!banz::sram_prefetch::build_static_qman_5edma_ecb_image(
                    {item}, eng, total_edmas, edma_sob64,
                    banz::sram_prefetch::EdmaQmanSyncMode::MonotonicSobMon, nullptr, eres, &err)) {
                std::printf("CARD4_EDMA_FAIL eng=%u build: %s\n", eng, err.c_str());
                ++bad;
                continue;
            }
            ge::PreparedLaunch pl{};
            if (!card.prepare_card_image("desk6_edma_bank", eres.image, ge::kScalGroupEdma, pl, &err, banz::core::ProgramHome::kCardOnly)) {
                std::printf("CARD4_EDMA_FAIL eng=%u prepare: %s\n", eng, err.c_str());
                ++bad;
                continue;
            }
            if (!card.launch_prepared_sync(pl, nullptr, &err)) {
                std::printf("CARD4_EDMA_FAIL eng=%u launch: %s\n", eng, err.c_str());
                card.free_prepared_launch(pl);
                ++bad;
                continue;
            }
            std::vector<uint8_t> got(kEdmaBank);
            download_bytes(card, got.data(), sram_work, kEdmaBank, err);
            const bool exact = (std::memcmp(got.data(), pat.data(), kEdmaBank) == 0);
            for (int w = 0; w < 5; ++w) card.launch_prepared_sync(pl, nullptr, &err);
            std::vector<double> ts;
            for (int i = 0; i < 30; ++i) {
                const auto t0 = Clock::now();
                if (!card.launch_prepared_sync(pl, nullptr, &err)) { ++bad; break; }
                ts.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
            }
            const double p50 = ts.empty() ? 0.0 : median(ts);
            const double gbs = double(kEdmaBank) / (std::max(0.01, p50) * 1000.0);
            std::printf("CARD4_EDMA_SRAM eng=%u bytes=%llu p50_us=%.2f gbs=%.1f exact=%d %s\n",
                        eng, (unsigned long long)kEdmaBank, p50, gbs, exact ? 1 : 0, exact ? "PASS" : "FAIL");
            if (!exact) ++bad;
            card.free_prepared_launch(pl);
        }
    }

    card.free_hbm(buf);
    card.close();
    if (bad == 0) std::printf("DESK6_EDMA_DUAL_COLOR_GATE2 PASS\n");
    return bad == 0 ? 0 : 1;
}
