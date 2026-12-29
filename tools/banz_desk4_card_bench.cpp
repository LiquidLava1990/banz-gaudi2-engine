// SPDX-License-Identifier: Apache-2.0
// Desk 4 real-silicon vector fusion shootout on a single Gaudi 2 card (Modules 4..7).
// Compares unfused sigmoid_mul_bf16 + banz_row_quant_plain_bf16 against newly codegen'd
// fused FP8 ELFs (O2 and O3), plus standalone core_fused_scale_norm_row_quant_f8 (O2/O3).
// Interleaved ABBA chains amortize host submit overhead and check real silicon output parity.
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
#include <random>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t(u >> 16u);
}

float f8_143_to_f32(uint8_t c) {
    const float s = (c & 0x80u) ? -1.0f : 1.0f;
    const int e = (c >> 3) & 0xF;
    const int m = c & 0x7;
    if (e == 0) return s * std::ldexp(float(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return s * std::ldexp(1.0f + float(m) * 0.125f, e - 7);
}

ge::BlockTpcTensor make_1d(uint64_t va, ge::TpcTensorDataType dt, uint32_t n) {
    return ge::make_tpc_tensor_2d(va, dt, n, 1u, false);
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

struct LoadedKernel {
    ge::TpcCodeArena arena;
    uint64_t text_va = 0ULL;
    bool small_vlm = false;
    uint64_t hash = 0ULL;
};

bool load_kernel(ge::DirectScalCard& card, const std::string& path, const char* name, uint64_t hash, LoadedKernel& out, std::string& err) {
    const auto img = ge::load_tpc_elf_text(path, name, true);
    if (!img || img->text_bytes.empty()) { err = "missing elf: " + path; return false; }
    ge::TpcCodeText text{name, img->text_bytes};
    ge::TpcCodeUploadRequest req{"desk4", {&text, 1u}, false, 4096u, ge::TpcCodeReport::kEach};
    ge::DirectScalCodeCard cc(card);
    if (!ge::upload_tpc_code_arena(cc, req, ge::tpc_code_upload_setting_from_env(), out.arena, &err)) return false;
    out.text_va = out.arena.text_va[0];
    out.small_vlm = img->small_vlm;
    out.hash = hash;
    return true;
}

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

ge::ChainOpSpec make_tpc_op(const LoadedKernel& k, std::vector<ge::BlockTpcTensor> tensors,
                            std::vector<uint32_t> srfs, uint32_t gx, uint32_t gy, bool wait_all) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc;
    op.wait_before = wait_all ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.tpc.kernel_text_hbm_va = k.text_va;
    op.tpc.small_vlm = k.small_vlm;
    op.tpc.code_hash = k.hash;
    op.tpc.tensors = std::move(tensors);
    op.tpc.srfs = std::move(srfs);
    op.tpc.grid_size[0] = gx;
    op.tpc.grid_size[1] = gy;
    return op;
}

bool bench_pair(ge::DirectScalCard& card, const ge::PreparedChain& unf, const ge::PreparedChain& fus,
                uint32_t reps, uint32_t warm, uint32_t iters, double& unf_us, double& fus_us, std::string& err) {
    for (uint32_t i = 0u; i < warm; ++i) {
        if (!card.launch_chain_sync(unf, nullptr, &err, 5000.0)) return false;
        if (!card.launch_chain_sync(fus, nullptr, &err, 5000.0)) return false;
    }
    std::vector<double> ta, tb;
    ta.reserve(iters); tb.reserve(iters);
    for (uint32_t i = 0u; i < iters; ++i) {
        const bool ab = (i & 1u) == 0u;
        auto run_one = [&](const ge::PreparedChain& ch, std::vector<double>& dst) -> bool {
            const auto t0 = Clock::now();
            if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) return false;
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(reps);
            dst.push_back(us);
            return true;
        };
        if (ab) { if (!run_one(unf, ta) || !run_one(fus, tb)) return false; }
        else    { if (!run_one(fus, tb) || !run_one(unf, ta)) return false; }
    }
    unf_us = median(ta);
    fus_us = median(tb);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t mod = 4u;
    std::string elf_dir = "/elfs";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--module") == 0 && i + 1 < argc) mod = uint32_t(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--elfs") == 0 && i + 1 < argc) elf_dir = argv[++i];
    }
    ge::DirectScalCard card;
    std::string err;
    if (!card.open(mod, &err) || !card.init_chain_sync(&err)) {
        std::fprintf(stderr, "OPEN FAIL mod=%u: %s\n", mod, err.c_str());
        return 1;
    }
    LoadedKernel k_sm, k_rq, k_f_o2, k_f_o3, k_sn_o2, k_sn_o3;
    if (!load_kernel(card, elf_dir + "/sigmoid_mul_bf16.o", "sigmoid_mul_bf16", 0x401, k_sm, err) ||
        !load_kernel(card, elf_dir + "/banz_row_quant_plain_bf16.o", "banz_row_quant_plain_bf16", 0x402, k_rq, err) ||
        !load_kernel(card, elf_dir + "/core_fused_sigmoid_mul_row_quant_f8_O2.o", "core_fused_sigmoid_mul_row_quant_f8", 0x403, k_f_o2, err) ||
        !load_kernel(card, elf_dir + "/core_fused_sigmoid_mul_row_quant_f8_O3.o", "core_fused_sigmoid_mul_row_quant_f8", 0x404, k_f_o3, err) ||
        !load_kernel(card, elf_dir + "/core_fused_scale_norm_row_quant_f8_O2.o", "core_fused_scale_norm_row_quant_f8", 0x405, k_sn_o2, err) ||
        !load_kernel(card, elf_dir + "/core_fused_scale_norm_row_quant_f8_O3.o", "core_fused_scale_norm_row_quant_f8", 0x406, k_sn_o3, err)) {
        std::fprintf(stderr, "ELF LOAD FAIL: %s\n", err.c_str());
        return 1;
    }
    card.invalidate_tpc_icache();

    constexpr uint32_t kMaxR = 256u, kMaxW = 4096u;
    constexpr uint64_t kAlign = 4096u;
    const uint64_t max_bf16 = uint64_t(kMaxR) * kMaxW * 2u;
    const uint64_t max_u8 = uint64_t(kMaxR) * kMaxW;
    const uint64_t max_f32 = uint64_t(kMaxR) * 4u;
    const uint64_t total_alloc = max_bf16 * 5u + max_u8 * 2u + max_f32 * 4u + kAlign * 16u;
    ge::HbmAlloc buf = card.alloc_hbm(total_alloc, &err);
    if (!buf.valid()) { std::fprintf(stderr, "ALLOC FAIL: %s\n", err.c_str()); return 1; }
    uint64_t cur = (buf.dev_va + kAlign - 1u) & ~(kAlign - 1u);
    auto bump = [&](uint64_t sz) { uint64_t p = cur; cur += ((sz + kAlign - 1u) & ~(kAlign - 1u)); return p; };
    const uint64_t va_x = bump(max_bf16), va_g = bump(max_bf16), va_mid = bump(max_bf16);
    const uint64_t va_res = bump(max_bf16), va_rout = bump(max_bf16);
    const uint64_t va_uc = bump(max_u8), va_fc = bump(max_u8);
    const uint64_t va_us = bump(max_f32), va_fs = bump(max_f32), va_bs = bump(max_f32), va_gm = bump(kMaxW * 2u);

    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hx(kMaxR * kMaxW), hg(kMaxR * kMaxW), hres(kMaxR * kMaxW), hgm(kMaxW);
    std::vector<float> hbs(kMaxR);
    for (size_t i = 0; i < hx.size(); ++i) { hx[i] = f32_to_bf16(nd(rng)); hg[i] = f32_to_bf16(nd(rng)); hres[i] = f32_to_bf16(nd(rng)); }
    for (size_t i = 0; i < hgm.size(); ++i) hgm[i] = f32_to_bf16(0.5f + 0.1f * nd(rng));
    for (size_t i = 0; i < hbs.size(); ++i) hbs[i] = 0.5f + 0.01f * float(i % 17u);
    if (!upload_bytes(card, va_x, hx.data(), hx.size() * 2u, err) ||
        !upload_bytes(card, va_g, hg.data(), hg.size() * 2u, err) ||
        !upload_bytes(card, va_res, hres.data(), hres.size() * 2u, err) ||
        !upload_bytes(card, va_gm, hgm.data(), hgm.size() * 2u, err) ||
        !upload_bytes(card, va_bs, hbs.data(), hbs.size() * 4u, err)) {
        std::fprintf(stderr, "UPLOAD FAIL: %s\n", err.c_str()); return 1;
    }

    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {
        {12u, 1024u}, {24u, 1024u}, {48u, 1024u}, {48u, 4096u}, {256u, 4096u}
    };
    constexpr uint32_t kReps = 32u, kWarm = 20u, kIters = 80u;
    int bad = 0;
    for (const auto& [r, w] : shapes) {
        const auto tx = ge::make_tpc_tensor_2d(va_x, ge::kTpcDtBf16, w, r, false);
        const auto tg = ge::make_tpc_tensor_2d(va_g, ge::kTpcDtBf16, w, r, false);
        const auto tmid = ge::make_tpc_tensor_2d(va_mid, ge::kTpcDtBf16, w, r, false);
        const auto tuc = ge::make_tpc_tensor_2d(va_uc, ge::kTpcDtUint8, w, r, false);
        const auto tfc = ge::make_tpc_tensor_2d(va_fc, ge::kTpcDtUint8, w, r, false);
        const auto tus = make_1d(va_us, ge::kTpcDtFp32, r);
        const auto tfs = make_1d(va_fs, ge::kTpcDtFp32, r);

        std::vector<ge::ChainOpSpec> ops_u, ops_o2, ops_o3;
        for (uint32_t rep = 0u; rep < kReps; ++rep) {
            ops_u.push_back(make_tpc_op(k_sm, {tx, tg, tmid}, {0u, 0u}, (w + 127u) / 128u, r, rep > 0u));
            ops_u.push_back(make_tpc_op(k_rq, {tmid, tuc, tus}, {}, r, 1u, true));
            ops_o2.push_back(make_tpc_op(k_f_o2, {tx, tg, tfc, tfs}, {}, r, 1u, rep > 0u));
            ops_o3.push_back(make_tpc_op(k_f_o3, {tx, tg, tfc, tfs}, {}, r, 1u, rep > 0u));
        }
        ge::PreparedChain ch_u, ch_o2, ch_o3;
        if (!card.prepare_chain(ops_u, ch_u, {}, &err) ||
            !card.prepare_chain(ops_o2, ch_o2, {}, &err) ||
            !card.prepare_chain(ops_o3, ch_o3, {}, &err)) {
            std::fprintf(stderr, "PREPARE FAIL r=%u w=%u: %s\n", r, w, err.c_str()); return 1;
        }
        double u_us = 0.0, o2_us = 0.0, o3_us = 0.0;
        if (!bench_pair(card, ch_u, ch_o2, kReps, kWarm, kIters, u_us, o2_us, err) ||
            !bench_pair(card, ch_u, ch_o3, kReps, kWarm, kIters, u_us, o3_us, err)) {
            std::fprintf(stderr, "RUN FAIL r=%u w=%u: %s\n", r, w, err.c_str()); return 1;
        }
        // Parity check against latest fused output vs unfused output
        std::vector<uint8_t> uc(size_t(r) * w), fc(size_t(r) * w);
        std::vector<float> us(r), fs(r);
        download_bytes(card, uc.data(), va_uc, uc.size(), err);
        download_bytes(card, fc.data(), va_fc, fc.size(), err);
        download_bytes(card, us.data(), va_us, us.size() * 4u, err);
        download_bytes(card, fs.data(), va_fs, fs.size() * 4u, err);
        size_t exact = 0u;
        double max_sr = 0.0;
        for (uint32_t i = 0u; i < r; ++i) max_sr = std::max(max_sr, std::fabs(double(fs[i]) - double(us[i])) / std::max(1e-6, std::fabs(double(us[i]))));
        for (size_t i = 0u; i < uc.size(); ++i) if (uc[i] == fc[i]) ++exact;
        const double exact_pct = 100.0 * double(exact) / double(uc.size());
        const bool ok = (exact_pct >= 96.0) && (max_sr < 0.02);
        if (!ok) ++bad;
        const double best_us = std::min(o2_us, o3_us);
        const char* best_opt = (o2_us <= o3_us) ? "O2" : "O3";
        std::printf("CARD4_SM_RQ r=%u w=%u unfused_us=%.2f o2_us=%.2f o3_us=%.2f best=%s speedup=%.2fx exact_pct=%.2f max_scale_rel=%.5f %s\n",
                    r, w, u_us, o2_us, o3_us, best_opt, u_us / std::max(0.01, best_us), exact_pct, max_sr, ok ? "PASS" : "FAIL");
        card.free_prepared_chain(ch_u);
        card.free_prepared_chain(ch_o2);
        card.free_prepared_chain(ch_o3);
    }

    // Standalone real silicon timing for core_fused_scale_norm_row_quant_f8 (O2 & O3)
    for (const auto& [r, w] : shapes) {
        const auto tx = ge::make_tpc_tensor_2d(va_x, ge::kTpcDtBf16, w, r, false);
        const auto tbs = make_1d(va_bs, ge::kTpcDtFp32, r);
        const auto tres = ge::make_tpc_tensor_2d(va_res, ge::kTpcDtBf16, w, r, false);
        const auto tgm = make_1d(va_gm, ge::kTpcDtBf16, w);
        const auto trout = ge::make_tpc_tensor_2d(va_rout, ge::kTpcDtBf16, w, r, false);
        const auto tfc = ge::make_tpc_tensor_2d(va_fc, ge::kTpcDtUint8, w, r, false);
        const auto tfs = make_1d(va_fs, ge::kTpcDtFp32, r);
        std::vector<ge::ChainOpSpec> ops_o2, ops_o3;
        uint32_t eps_bits = 0u, off_bits = 0u;
        const float eps = 1e-6f, off = 0.0f;
        std::memcpy(&eps_bits, &eps, 4u); std::memcpy(&off_bits, &off, 4u);
        for (uint32_t rep = 0u; rep < kReps; ++rep) {
            ops_o2.push_back(make_tpc_op(k_sn_o2, {tx, tbs, tres, tgm, trout, tfc, tfs}, {eps_bits, off_bits}, r, 1u, rep > 0u));
            ops_o3.push_back(make_tpc_op(k_sn_o3, {tx, tbs, tres, tgm, trout, tfc, tfs}, {eps_bits, off_bits}, r, 1u, rep > 0u));
        }
        ge::PreparedChain ch2, ch3;
        if (!card.prepare_chain(ops_o2, ch2, {}, &err) || !card.prepare_chain(ops_o3, ch3, {}, &err)) {
            std::fprintf(stderr, "PREPARE SN FAIL r=%u w=%u: %s\n", r, w, err.c_str()); return 1;
        }
        double o2_us = 0.0, o3_us = 0.0;
        if (!bench_pair(card, ch2, ch3, kReps, kWarm, kIters, o2_us, o3_us, err)) return 1;
        auto bf16_rhne = [](float f) -> uint16_t {
            uint32_t u = 0u; std::memcpy(&u, &f, 4u);
            if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return uint16_t((u >> 16u) | 0x0040u);
            return uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
        };
        auto f32_to_f8_143 = [](float f) -> uint8_t {
            if (!std::isfinite(f)) return 0u;
            if (f > 240.0f) f = 240.0f;
            if (f < -240.0f) f = -240.0f;
            const uint8_t sign = (f < 0.0f) ? 0x80u : 0x00u;
            const float af = std::fabs(f);
            if (af == 0.0f) return sign;
            uint8_t best = 0u; float best_d = 1e30f;
            for (int c = 0; c < 127; ++c) {
                const float v = f8_143_to_f32(uint8_t(c));
                const float d = std::fabs(af - v);
                if (d < best_d) { best_d = d; best = uint8_t(c); }
            }
            return uint8_t(sign | best);
        };
        std::vector<double> ref_res(size_t(r) * w), ref_norm(size_t(r) * w);
        std::vector<double> ref_scale(r);
        std::vector<uint8_t> ref_codes(size_t(r) * w);
        for (uint32_t ri = 0u; ri < r; ++ri) {
            double ss = 0.0;
            for (uint32_t ci = 0u; ci < w; ++ci) {
                const size_t idx = size_t(ri) * w + ci;
                const double v = double(bf16_to_f32(hres[idx])) + double(bf16_to_f32(hx[idx])) * double(hbs[ri]);
                ref_res[idx] = v;
                const double rb = double(bf16_to_f32(bf16_rhne(float(v))));
                ss += rb * rb;
            }
            const double rrms = 1.0 / std::sqrt(ss / double(w) + double(eps));
            double peak = 0.0;
            for (uint32_t ci = 0u; ci < w; ++ci) {
                const size_t idx = size_t(ri) * w + ci;
                const double rb = double(bf16_to_f32(bf16_rhne(float(ref_res[idx]))));
                const double nv = rb * rrms * (double(bf16_to_f32(hgm[ci])) + double(off));
                ref_norm[idx] = nv;
                peak = std::max(peak, std::fabs(nv));
            }
            ref_scale[ri] = std::max(peak / 240.0, 1e-12);
            const double inv_s = 1.0 / ref_scale[ri];
            for (uint32_t ci = 0u; ci < w; ++ci) {
                const size_t idx = size_t(ri) * w + ci;
                ref_codes[idx] = f32_to_f8_143(float(ref_norm[idx] * inv_s));
            }
        }
        bool both_ok = true;
        for (int oi = 0; oi < 2; ++oi) {
            const char* opt = (oi == 0) ? "O2" : "O3";
            ge::PreparedChain& ch_run = (oi == 0) ? ch2 : ch3;
            if (!card.launch_chain_sync(ch_run, nullptr, &err, 5000.0)) {
                std::fprintf(stderr, "PARITY RUN FAIL %s r=%u w=%u: %s\n", opt, r, w, err.c_str()); return 1;
            }
            std::vector<uint16_t> rout(size_t(r) * w);
            std::vector<uint8_t> fc(size_t(r) * w);
            std::vector<float> fs(r);
            download_bytes(card, rout.data(), va_rout, rout.size() * 2u, err);
            download_bytes(card, fc.data(), va_fc, fc.size(), err);
            download_bytes(card, fs.data(), va_fs, fs.size() * 4u, err);
            bool finite_ok = true;
            double max_res_err = 0.0, max_scale_rel = 0.0, max_q_err = 0.0;
            size_t exact = 0u;
            for (uint32_t ri = 0u; ri < r; ++ri) {
                if (!std::isfinite(fs[ri]) || fs[ri] <= 0.0f) finite_ok = false;
                max_scale_rel = std::max(max_scale_rel, std::fabs(double(fs[ri]) - ref_scale[ri]) / std::max(1e-6, ref_scale[ri]));
                for (uint32_t ci = 0u; ci < w; ++ci) {
                    const size_t idx = size_t(ri) * w + ci;
                    max_res_err = std::max(max_res_err, std::fabs(double(bf16_to_f32(rout[idx])) - ref_res[idx]));
                    const double dv = double(f8_143_to_f32(fc[idx])) * double(fs[ri]);
                    max_q_err = std::max(max_q_err, std::fabs(dv - ref_norm[idx]));
                    if (fc[idx] == ref_codes[idx]) ++exact;
                }
            }
            const double exact_pct = 100.0 * double(exact) / double(ref_codes.size());
            const bool ok = finite_ok && max_res_err <= 0.05 && max_scale_rel <= 0.01 && max_q_err <= 0.35 && exact_pct >= 95.0;
            if (!ok) both_ok = false;
            std::printf("CARD5_SN_RQ_PARITY r=%u w=%u opt=%s o2_us=%.2f o3_us=%.2f finite=%d max_res_err=%.5f max_scale_rel=%.5f max_q_err=%.5f exact_pct=%.2f %s\n",
                        r, w, opt, o2_us, o3_us, finite_ok ? 1 : 0, max_res_err, max_scale_rel, max_q_err, exact_pct, ok ? "PASS" : "FAIL");
        }
        if (!both_ok) ++bad;
        card.free_prepared_chain(ch2);
        card.free_prepared_chain(ch3);
    }

    card.free_hbm(buf);
    card.close();
    if (bad == 0) std::printf("DESK4_CARD_GATE2 PASS\n");
    return bad == 0 ? 0 : 1;
}
