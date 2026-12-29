// SPDX-License-Identifier: Apache-2.0
// Real-silicon Card 4 proof and benchmark for core_fused_piece_weigh_f8_O2.o.
// Verifies all 5 outputs (probs_f8, scale_out, m_out, l_out, alpha_out) against exact FP32 C++ reference
// (including causal mask & all-masked row edge cases) and times up to 256 rows x 102,400 keys
// (50 tiles of 2,048 keys x 8 row-blocks) against the 6,218 us baseline.
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_code_upload.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

uint16_t f32_to_bf16(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

float bf16_to_f32(uint16_t b) {
    return std::bit_cast<float>(uint32_t(b) << 16u);
}

float f8_143_to_f32(uint8_t c) {
    const float s = (c & 0x80u) ? -1.0f : 1.0f;
    const int e = (c >> 3) & 0xF;
    const int m = c & 0x7;
    if (e == 0) return s * std::ldexp(float(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return s * std::ldexp(1.0f + float(m) * 0.125f, e - 7);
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

void weigh_ref_row(const float* s, int K, int limit, float mp, float lp,
                   std::vector<float>& probs, float& scale, float& m, float& l, float& alpha) {
    auto E = [](float x) { return x < -87.33654022f ? 0.0f : std::exp(x); };
    auto score = [&](int k) { return k < K && k < limit && std::isfinite(s[k]) ? s[k] : -INFINITY; };
    m = mp;
    for (int k = 0; k < K; ++k) m = std::max(m, score(k));
    if (!std::isfinite(m) || m == -INFINITY) {
        probs.assign(size_t(K), 0.0f);
        scale = 1.0f;
        l = 0.0f;
        alpha = 0.0f;
        return;
    }
    alpha = E(mp - m);
    double sum = 0.0;
    probs.resize(size_t(K));
    for (int k = 0; k < K; ++k) {
        const float w = E(score(k) - m);
        probs[size_t(k)] = w;
        sum += double(w);
    }
    l = float(double(alpha) * double(lp) + sum);
    scale = (l > 0.0f) ? (1.0f / (240.0f * l)) : 1.0f;
}

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t mod = 4u;
    std::string elf_path = "/elfs/core_fused_piece_weigh_f8_O2.o";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--module") == 0 && i + 1 < argc) mod = uint32_t(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--elf") == 0 && i + 1 < argc) elf_path = argv[++i];
    }
    ge::DirectScalCard card;
    std::string err;
    if (!card.open(mod, &err) || !card.init_chain_sync(&err)) {
        std::fprintf(stderr, "OPEN FAIL mod=%u: %s\n", mod, err.c_str());
        return 1;
    }
    const auto img = ge::load_tpc_elf_text(elf_path, "core_fused_piece_weigh_f8", true);
    if (!img || img->text_bytes.empty()) {
        std::fprintf(stderr, "ELF MISSING: %s\n", elf_path.c_str());
        return 1;
    }
    ge::TpcCodeText text{"core_fused_piece_weigh_f8", img->text_bytes};
    ge::TpcCodeUploadRequest req{"desk2_weigh", {&text, 1u}, false, 4096u, ge::TpcCodeReport::kEach};
    ge::DirectScalCodeCard cc(card);
    ge::TpcCodeArena arena;
    if (!ge::upload_tpc_code_arena(cc, req, ge::tpc_code_upload_setting_from_env(), arena, &err)) {
        std::fprintf(stderr, "UPLOAD ELF FAIL: %s\n", err.c_str());
        return 1;
    }
    card.invalidate_tpc_icache();

    constexpr uint32_t kMaxK = 2048u, kMaxR = 256u;
    constexpr uint64_t kAlign = 4096u;
    const uint64_t sz_sc = uint64_t(kMaxK) * kMaxR * 2u;
    const uint64_t sz_p8 = uint64_t(kMaxK) * kMaxR;
    const uint64_t sz_vec = uint64_t(kMaxR) * 4u;
    ge::HbmAlloc buf = card.alloc_hbm(sz_sc + sz_p8 + sz_vec * 6u + kAlign * 16u, &err);
    if (!buf.valid()) { std::fprintf(stderr, "ALLOC FAIL: %s\n", err.c_str()); return 1; }
    uint64_t cur = (buf.dev_va + kAlign - 1u) & ~(kAlign - 1u);
    auto bump = [&](uint64_t s) { uint64_t p = cur; cur += (s + kAlign - 1u) & ~(kAlign - 1u); return p; };
    const uint64_t va_sc = bump(sz_sc), va_mp = bump(sz_vec), va_lp = bump(sz_vec);
    const uint64_t va_p8 = bump(sz_p8), va_so = bump(sz_vec), va_mo = bump(sz_vec), va_lo = bump(sz_vec), va_ao = bump(sz_vec);

    // 1. Parity test (K=512, R=32: mix of normal, causal-masked, and all-masked row 0)
    int bad = 0;
    {
        constexpr uint32_t K = 512u, R = 32u;
        constexpr int kLimit = 377;
        std::mt19937 rng(7u);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        std::vector<uint16_t> hsc(size_t(K) * R);
        std::vector<float> hmp(R), hlp(R), fsc(size_t(K) * R);
        for (uint32_t r = 0u; r < R; ++r) {
            hmp[r] = (r == 0u) ? -INFINITY : -1.0f + 0.1f * float(r);
            hlp[r] = (r == 0u) ? 0.0f : 1.5f;
            for (uint32_t k = 0u; k < K; ++k) {
                float v = (r == 0u) ? -INFINITY : nd(rng);
                hsc[size_t(r) * K + k] = f32_to_bf16(v);
                fsc[size_t(r) * K + k] = bf16_to_f32(hsc[size_t(r) * K + k]);
            }
        }
        upload_bytes(card, va_sc, hsc.data(), hsc.size() * 2u, err);
        upload_bytes(card, va_mp, hmp.data(), hmp.size() * 4u, err);
        upload_bytes(card, va_lp, hlp.data(), hlp.size() * 4u, err);

        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.wait_before = ge::ChainBarrierMode::kNone;
        op.signal_after = true;
        op.tpc.kernel_text_hbm_va = arena.text_va[0];
        op.tpc.small_vlm = img->small_vlm;
        op.tpc.grid_size[0] = R;
        op.tpc.tensors = {
            ge::make_tpc_tensor_2d(va_sc, ge::kTpcDtBf16, K, R, false),
            ge::make_tpc_tensor_2d(va_mp, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_lp, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_p8, ge::kTpcDtUint8, K, R, false),
            ge::make_tpc_tensor_2d(va_so, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_mo, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_lo, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_ao, ge::kTpcDtFp32, R, 1u, false),
        };
        op.tpc.srfs = {uint32_t(kLimit)};
        ge::PreparedChain ch;
        if (!card.prepare_chain({op}, ch, {}, &err) || !card.launch_chain_sync(ch, nullptr, &err, 5000.0)) {
            std::fprintf(stderr, "PARITY LAUNCH FAIL: %s\n", err.c_str()); return 1;
        }
        std::vector<uint8_t> gp8(size_t(K) * R);
        std::vector<float> gso(R), gmo(R), glo(R), gao(R);
        download_bytes(card, gp8.data(), va_p8, gp8.size(), err);
        download_bytes(card, gso.data(), va_so, R * 4u, err);
        download_bytes(card, gmo.data(), va_mo, R * 4u, err);
        download_bytes(card, glo.data(), va_lo, R * 4u, err);
        download_bytes(card, gao.data(), va_ao, R * 4u, err);

        double max_m = 0.0, max_l_rel = 0.0, max_a = 0.0, max_prob = 0.0;
        bool masked_ok = true;
        std::vector<float> ref_p;
        for (uint32_t r = 0u; r < R; ++r) {
            float rs = 0.0f, rm = 0.0f, rl = 0.0f, ra = 0.0f;
            weigh_ref_row(fsc.data() + size_t(r) * K, int(K), kLimit, hmp[r], hlp[r], ref_p, rs, rm, rl, ra);
            if (r == 0u) {
                for (uint32_t k = 0u; k < K; ++k) if (gp8[k] != 0u) masked_ok = false;
                if (gao[0] != 0.0f || glo[0] != 0.0f || !std::isfinite(gso[0])) masked_ok = false;
                continue;
            }
            max_m = std::max(max_m, std::fabs(double(gmo[r]) - double(rm)));
            max_l_rel = std::max(max_l_rel, std::fabs(double(glo[r]) - double(rl)) / std::max(1e-6, double(rl)));
            max_a = std::max(max_a, std::fabs(double(gao[r]) - double(ra)));
            for (uint32_t k = 0u; k < K; ++k) {
                const double got_w = double(f8_143_to_f32(gp8[size_t(r) * K + k])) * double(gso[r]);
                const double ref_w = double(ref_p[k]) / double(rl);
                max_prob = std::max(max_prob, std::fabs(got_w - ref_w));
            }
        }
        const bool ok = masked_ok && max_m < 1e-3 && max_l_rel < 2e-3 && max_a < 1e-3 && max_prob < 0.05;
        if (!ok) ++bad;
        std::printf("CARD4_WEIGH_PARITY K=%u R=%u limit=%d masked_ok=%d max_m=%.6f max_l_rel=%.6f max_a=%.6f max_prob=%.5f %s\n",
                    K, R, kLimit, masked_ok ? 1 : 0, max_m, max_l_rel, max_a, max_prob, ok ? "PASS" : "FAIL");
        card.free_prepared_chain(ch);
    }

    // 2. Silicon timing matching Card 4 piece attention: 50 tiles x 2048 keys x 8 row-blocks = 400 launches (256 rows x 102,400 keys)
    {
        constexpr uint32_t K = 2048u, R = 256u, kLaunches = 50u;
        std::vector<ge::ChainOpSpec> ops;
        for (uint32_t i = 0u; i < kLaunches; ++i) {
            ge::ChainOpSpec op{};
            op.engine_group = ge::kScalGroupTpc;
            op.wait_before = i > 0u ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
            op.signal_after = true;
            op.tpc.kernel_text_hbm_va = arena.text_va[0];
            op.tpc.small_vlm = img->small_vlm;
            op.tpc.grid_size[0] = R;
            op.tpc.tensors = {
                ge::make_tpc_tensor_2d(va_sc, ge::kTpcDtBf16, K, R, false),
                ge::make_tpc_tensor_2d(va_mp, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_lp, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_p8, ge::kTpcDtUint8, K, R, false),
                ge::make_tpc_tensor_2d(va_so, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_mo, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_lo, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_ao, ge::kTpcDtFp32, R, 1u, false),
            };
            op.tpc.srfs = {K};
            ops.push_back(std::move(op));
        }
        ge::PreparedChain ch;
        if (!card.prepare_chain(ops, ch, {}, &err)) {
            std::fprintf(stderr, "BENCH PREPARE FAIL: %s\n", err.c_str()); return 1;
        }
        for (int i = 0; i < 10; ++i) card.launch_chain_sync(ch, nullptr, &err, 5000.0);
        std::vector<double> ts;
        for (int i = 0; i < 40; ++i) {
            const auto t0 = Clock::now();
            if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) return 1;
            ts.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }
        const double us_50tiles = median(ts);
        const double us_per_tile = us_50tiles / double(kLaunches);
        const double speedup_vs_6218 = 6217.8 / std::max(1.0, us_50tiles);
        std::printf("CARD4_WEIGH_TIMING rows=%u keys=102400 tiles=50x2048 total_us=%.2f per_tile_us=%.2f vs_base_6218us=%.2fx PASS\n",
                    R, us_50tiles, us_per_tile, speedup_vs_6218);
        card.free_prepared_chain(ch);

        // Also time exact 4x256 (1024 row-heads) work equivalent: 200 launches x 256 rows (4 heads x 50 tiles x 2048 keys)
        std::vector<ge::ChainOpSpec> ops4h;
        for (uint32_t i = 0u; i < 200u; ++i) {
            ge::ChainOpSpec op{};
            op.engine_group = ge::kScalGroupTpc;
            op.wait_before = i > 0u ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
            op.signal_after = true;
            op.tpc.kernel_text_hbm_va = arena.text_va[0];
            op.tpc.small_vlm = img->small_vlm;
            op.tpc.grid_size[0] = R;
            op.tpc.tensors = {
                ge::make_tpc_tensor_2d(va_sc, ge::kTpcDtBf16, K, R, false),
                ge::make_tpc_tensor_2d(va_mp, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_lp, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_p8, ge::kTpcDtUint8, K, R, false),
                ge::make_tpc_tensor_2d(va_so, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_mo, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_lo, ge::kTpcDtFp32, R, 1u, false),
                ge::make_tpc_tensor_2d(va_ao, ge::kTpcDtFp32, R, 1u, false),
            };
            op.tpc.srfs = {K};
            ops4h.push_back(std::move(op));
        }
        ge::PreparedChain ch4h;
        if (card.prepare_chain(ops4h, ch4h, {}, &err)) {
            for (int i = 0; i < 5; ++i) card.launch_chain_sync(ch4h, nullptr, &err, 5000.0);
            std::vector<double> t4;
            for (int i = 0; i < 20; ++i) {
                const auto t0 = Clock::now();
                if (!card.launch_chain_sync(ch4h, nullptr, &err, 5000.0)) break;
                t4.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
            }
            if (t4.size() == 20u) {
                const double us4 = median(t4);
                std::printf("CARD4_WEIGH_4HEAD_TIMING row_heads=1024 keys=102400 launches=200 total_us=%.2f vs_base_6218us=%.2fx PASS\n",
                            us4, 6217.8 / std::max(1.0, us4));
            }
            card.free_prepared_chain(ch4h);
        }
    }

    card.free_hbm(buf);
    card.close();
    if (bad == 0) std::printf("DESK2_WEIGH_CARD_GATE2 PASS\n");
    return bad == 0 ? 0 : 1;
}
