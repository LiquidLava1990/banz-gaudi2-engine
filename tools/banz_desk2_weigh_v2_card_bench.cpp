// SPDX-License-Identifier: Apache-2.0
// Desk 2 real-silicon parity + timing benchmark for core_fused_piece_weigh_f8_v2_O2.o on Gaudi 2.
// Parity covers full, causal, windowed, ragged, causal+window+ragged, and all-masked rows.
// Timing measures apples-to-apples 1,024 row-heads x 102,400 keys in ONE TPC launch vs 6,217.8 us baseline.
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_code_upload.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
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

float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

uint16_t f32_to_bf16_rhne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    const uint32_t lsb = (u >> 16u) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16u);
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

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) & ~(a - 1u); }

struct ParityCase {
    const char* name;
    uint32_t K, Q, H;
    int32_t prefix, query0, window, flags;
    bool test_all_masked;
};

struct ParityStats {
    double max_m = 0.0, max_l_rel = 0.0, max_a = 0.0, max_prob = 0.0;
    bool masked_ok = true;
    bool empty_ok = true;
    bool finite_ok = true;
};

ParityStats run_parity_case(ge::DirectScalCard& card, uint64_t text_va, bool small_vlm,
                            uint64_t va_sc, uint64_t va_mp, uint64_t va_lp, uint64_t va_p8,
                            uint64_t va_so, uint64_t va_mo, uint64_t va_lo, uint64_t va_ao, uint64_t va_rl,
                            const ParityCase& pc, std::string& err) {
    const uint32_t R = pc.Q * pc.H;
    std::mt19937 rng(42u + uint32_t(pc.flags) * 13u + uint32_t(pc.window));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hsc(size_t(R) * pc.K);
    for (auto& v : hsc) v = f32_to_bf16_rhne(nd(rng) * 1.5f);
    std::vector<float> hmp(R, -std::numeric_limits<float>::infinity()), hlp(R, 0.0f);
    std::vector<int32_t> hrl(R, int32_t(pc.K));
    if (pc.flags & 2) {
        for (uint32_t r = 0u; r < R; ++r) {
            hrl[r] = int32_t((r % 7u == 0u) ? 0u : (10u + (r * 37u) % pc.K));
        }
    }
    if (pc.test_all_masked) {
        for (uint32_t r = 0u; r < R; ++r) hrl[r] = 0;
    }
    std::vector<uint8_t> init_p8(size_t(R) * pc.K, 0xA5u);
    if (!upload_bytes(card, va_sc, hsc.data(), hsc.size() * 2u, err) ||
        !upload_bytes(card, va_mp, hmp.data(), hmp.size() * 4u, err) ||
        !upload_bytes(card, va_lp, hlp.data(), hlp.size() * 4u, err) ||
        !upload_bytes(card, va_rl, hrl.data(), hrl.size() * 4u, err) ||
        !upload_bytes(card, va_p8, init_p8.data(), init_p8.size(), err)) {
        ParityStats st{}; st.finite_ok = false; return st;
    }
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc;
    op.wait_before = ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.tpc.kernel_text_hbm_va = text_va;
    op.tpc.small_vlm = small_vlm;
    op.tpc.code_hash = 0x202;
    op.tpc.grid_size[0] = R;
    op.tpc.box_size[0] = 1u;
    op.tpc.tensors = {
        ge::make_tpc_tensor_2d(va_sc, ge::kTpcDtBf16, pc.K, R, false),
        ge::make_tpc_tensor_2d(va_mp, ge::kTpcDtFp32, R, 1u, false),
        ge::make_tpc_tensor_2d(va_lp, ge::kTpcDtFp32, R, 1u, false),
        ge::make_tpc_tensor_2d(va_p8, ge::kTpcDtUint8, pc.K, R, false),
        ge::make_tpc_tensor_2d(va_so, ge::kTpcDtFp32, R, 1u, false),
        ge::make_tpc_tensor_2d(va_mo, ge::kTpcDtFp32, R, 1u, false),
        ge::make_tpc_tensor_2d(va_lo, ge::kTpcDtFp32, R, 1u, false),
        ge::make_tpc_tensor_2d(va_ao, ge::kTpcDtFp32, R, 1u, false),
        ge::make_tpc_tensor_2d(va_rl, ge::kTpcDtInt32, R, 1u, false),
    };
    op.tpc.srfs = {uint32_t(pc.prefix), pc.Q, uint32_t(pc.query0), uint32_t(pc.window), uint32_t(pc.flags)};
    ge::PreparedChain ch;
    ParityStats st{};
    if (!card.prepare_chain({op}, ch, {}, &err) || !card.launch_chain_sync(ch, nullptr, &err, 5000.0)) {
        st.finite_ok = false; return st;
    }
    card.free_prepared_chain(ch);

    std::vector<uint8_t> hp8(size_t(R) * pc.K);
    std::vector<float> hso(R), hmo(R), hlo(R), hao(R);
    download_bytes(card, hp8.data(), va_p8, hp8.size(), err);
    download_bytes(card, hso.data(), va_so, hso.size() * 4u, err);
    download_bytes(card, hmo.data(), va_mo, hmo.size() * 4u, err);
    download_bytes(card, hlo.data(), va_lo, hlo.size() * 4u, err);
    download_bytes(card, hao.data(), va_ao, hao.size() * 4u, err);

    for (uint32_t r = 0u; r < R; ++r) {
        int32_t lo = 0;
        int32_t hi = std::min<int32_t>(int32_t(pc.K), pc.prefix);
        if ((pc.flags & 1) || pc.window > 0) {
            const int32_t next = pc.query0 + int32_t(r % pc.Q) + 1;
            hi = std::min(hi, next);
            if (pc.window > 0) lo = std::max(lo, next - pc.window);
        }
        if (pc.flags & 2) hi = std::min(hi, hrl[r]);
        if (hi <= lo) {
            const bool m_ok = (hmo[r] == -std::numeric_limits<float>::infinity());
            if (!m_ok || hlo[r] != 0.0f || hao[r] != 0.0f || hso[r] != 1.0f) st.empty_ok = false;
            for (uint32_t k = 0u; k < pc.K; ++k) if (hp8[size_t(r) * pc.K + k] != 0u) st.masked_ok = false;
            continue;
        }
        if (!std::isfinite(hmo[r]) || !std::isfinite(hlo[r]) || !std::isfinite(hao[r]) || !std::isfinite(hso[r])) {
            st.finite_ok = false; continue;
        }
        double m_ref = -std::numeric_limits<double>::infinity();
        for (int32_t k = lo; k < hi; ++k) m_ref = std::max(m_ref, double(bf16_to_f32(hsc[size_t(r) * pc.K + size_t(k)])));
        double l_ref = 0.0;
        for (int32_t k = lo; k < hi; ++k) l_ref += std::exp(double(bf16_to_f32(hsc[size_t(r) * pc.K + size_t(k)])) - m_ref);
        st.max_m = std::max(st.max_m, std::fabs(double(hmo[r]) - m_ref));
        st.max_l_rel = std::max(st.max_l_rel, std::fabs(double(hlo[r]) - l_ref) / std::max(1e-12, l_ref));
        st.max_a = std::max(st.max_a, std::fabs(double(hao[r]) - 0.0));
        for (uint32_t k = 0u; k < pc.K; ++k) {
            const uint8_t b = hp8[size_t(r) * pc.K + k];
            if (int32_t(k) < lo || int32_t(k) >= hi) {
                if (b != 0u) st.masked_ok = false;
            } else {
                const double pref = std::exp(double(bf16_to_f32(hsc[size_t(r) * pc.K + k])) - m_ref) / l_ref;
                const double pgot = double(f8_143_to_f32(b)) * double(hso[r]);
                st.max_prob = std::max(st.max_prob, std::fabs(pgot - pref));
            }
        }
    }
    return st;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t mod = 4u;
    std::string elf_path = "/elfs/core_fused_piece_weigh_f8_v2_O2.o";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--module") == 0 && i + 1 < argc) mod = uint32_t(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--elf") == 0 && i + 1 < argc) elf_path = argv[++i];
    }
    ge::DirectScalCard card;
    std::string err;
    if (!card.open(mod, &err) || !card.init_chain_sync(&err)) {
        std::fprintf(stderr, "OPEN FAIL mod=%u: %s\n", mod, err.c_str()); return 1;
    }
    const auto img = ge::load_tpc_elf_text(elf_path, "core_fused_piece_weigh_f8_v2", true);
    if (!img || img->text_bytes.empty()) { std::fprintf(stderr, "ELF FAIL: %s\n", elf_path.c_str()); return 1; }
    ge::TpcCodeText t{"core_fused_piece_weigh_f8_v2", img->text_bytes};
    ge::TpcCodeUploadRequest req{"desk2_weigh_v2", {&t, 1u}, false, 4096u, ge::TpcCodeReport::kEach};
    ge::TpcCodeArena arena;
    ge::DirectScalCodeCard cc(card);
    if (!ge::upload_tpc_code_arena(cc, req, ge::tpc_code_upload_setting_from_env(), arena, &err)) {
        std::fprintf(stderr, "UPLOAD CODE FAIL: %s\n", err.c_str()); return 1;
    }
    card.invalidate_tpc_icache();

    constexpr uint32_t K = 102400u, Q = 256u, H = 4u, R = Q * H;
    constexpr uint64_t kAlign = 4096u;
    const uint64_t b_sc = align_up(uint64_t(R) * K * 2u, kAlign);
    const uint64_t b_p8 = align_up(uint64_t(R) * K, kAlign);
    const uint64_t b_r4 = align_up(uint64_t(R) * 4u, kAlign);
    ge::HbmAlloc buf = card.alloc_hbm(b_sc + b_p8 + b_r4 * 7u + kAlign * 4u, &err);
    if (!buf.valid()) { std::fprintf(stderr, "ALLOC FAIL: %s\n", err.c_str()); return 1; }
    uint64_t cur = align_up(buf.dev_va, kAlign);
    auto bump = [&](uint64_t s) { uint64_t p = cur; cur += s; return p; };
    const uint64_t va_sc = bump(b_sc), va_p8 = bump(b_p8);
    const uint64_t va_mp = bump(b_r4), va_lp = bump(b_r4), va_so = bump(b_r4);
    const uint64_t va_mo = bump(b_r4), va_lo = bump(b_r4), va_ao = bump(b_r4), va_rl = bump(b_r4);

    const std::vector<ParityCase> pcases = {
        {"prefix377", 512u, 32u, 1u, 377, 0, 0, 0, false},
        {"causal",    512u, 32u, 1u, 512, 480, 0, 1, false},
        {"window64",  512u, 32u, 1u, 512, 480, 64, 1, false},
        {"ragged",    512u, 32u, 1u, 512, 0, 0, 2, false},
        {"combo_cwr", 512u, 32u, 1u, 500, 480, 96, 3, false},
        {"all_mask",  512u, 32u, 1u, 512, 0, 0, 2, true},
    };
    int bad = 0;
    for (const auto& pc : pcases) {
        const auto st = run_parity_case(card, arena.text_va[0], img->small_vlm,
                                        va_sc, va_mp, va_lp, va_p8, va_so, va_mo, va_lo, va_ao, va_rl, pc, err);
        const bool ok = st.finite_ok && st.masked_ok && st.empty_ok && st.max_m <= 1e-5 && st.max_l_rel <= 1e-4 && st.max_a <= 1e-5 && st.max_prob <= 0.025;
        if (!ok) ++bad;
        std::printf("CARD4_WEIGH_V2_PARITY case=%s masked_ok=%d empty_ok=%d finite_ok=%d max_m=%.6f max_l_rel=%.6f max_a=%.6f max_prob=%.5f %s\n",
                    pc.name, st.masked_ok ? 1 : 0, st.empty_ok ? 1 : 0, st.finite_ok ? 1 : 0,
                    st.max_m, st.max_l_rel, st.max_a, st.max_prob, ok ? "PASS" : "FAIL");
    }

    {
        std::mt19937 rng(777u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint16_t> chunk(size_t(64u) * K);
        for (auto& v : chunk) v = f32_to_bf16_rhne(nd(rng));
        for (uint32_t r0 = 0u; r0 < R; r0 += 64u) {
            if (!upload_bytes(card, va_sc + uint64_t(r0) * K * 2u, chunk.data(), chunk.size() * 2u, err)) {
                std::fprintf(stderr, "INIT SC FAIL: %s\n", err.c_str()); return 1;
            }
        }
        std::vector<float> hmp(R, -std::numeric_limits<float>::infinity()), hlp(R, 0.0f);
        std::vector<int32_t> hrl(R, int32_t(K));
        upload_bytes(card, va_mp, hmp.data(), hmp.size() * 4u, err);
        upload_bytes(card, va_lp, hlp.data(), hlp.size() * 4u, err);
        upload_bytes(card, va_rl, hrl.data(), hrl.size() * 4u, err);
    }

    for (uint32_t box_x : {1u, (R + 23u) / 24u}) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.wait_before = ge::ChainBarrierMode::kNone;
        op.signal_after = true;
        op.tpc.kernel_text_hbm_va = arena.text_va[0];
        op.tpc.small_vlm = img->small_vlm;
        op.tpc.code_hash = 0x202;
        op.tpc.grid_size[0] = R;
        op.tpc.box_size[0] = box_x;
        op.tpc.tensors = {
            ge::make_tpc_tensor_2d(va_sc, ge::kTpcDtBf16, K, R, false),
            ge::make_tpc_tensor_2d(va_mp, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_lp, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_p8, ge::kTpcDtUint8, K, R, false),
            ge::make_tpc_tensor_2d(va_so, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_mo, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_lo, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_ao, ge::kTpcDtFp32, R, 1u, false),
            ge::make_tpc_tensor_2d(va_rl, ge::kTpcDtInt32, R, 1u, false),
        };
        op.tpc.srfs = {K, Q, 0u, 0u, 0u};
        ge::PreparedChain ch;
        if (!card.prepare_chain({op}, ch, {}, &err)) {
            std::fprintf(stderr, "PREPARE TIMING FAIL box=%u: %s\n", box_x, err.c_str()); return 1;
        }
        for (int w = 0; w < 5; ++w) {
            if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) {
                std::fprintf(stderr, "WARM FAIL box=%u: %s\n", box_x, err.c_str()); return 1;
            }
        }
        std::vector<double> ts;
        for (int i = 0; i < 20; ++i) {
            const auto t0 = Clock::now();
            if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) {
                std::fprintf(stderr, "RUN FAIL box=%u: %s\n", box_x, err.c_str()); return 1;
            }
            ts.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }
        std::sort(ts.begin(), ts.end());
        const double p50 = ts[10];
        const double bytes = 5.0 * double(R) * double(K);
        const double gbs = bytes / (p50 * 1000.0);
        const double spd = 6217.8 / p50;
        std::printf("CARD4_WEIGH_V2_TIMING row_heads=%u keys=%u launches=1 box_x=%u p50_us=%.2f pmin_us=%.2f pmax_us=%.2f gbs=%.1f vs_base_6218us=%.2fx vs_v1_7397us=%.2fx %s\n",
                    R, K, box_x, p50, ts.front(), ts.back(), gbs, spd, 7397.07 / p50, p50 < 6217.8 ? "BEAT_BASE" : "SLOWER");
        card.free_prepared_chain(ch);
    }

    card.free_hbm(buf);
    card.close();
    if (bad == 0) std::printf("DESK2_WEIGH_V2_CARD_GATE2 PASS\n");
    return bad == 0 ? 0 : 1;
}
