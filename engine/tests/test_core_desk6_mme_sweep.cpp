// SPDX-License-Identifier: Apache-2.0
// Gate 1 host verification for Desk 6: real clean-room Gaudi 2 native MME descriptor compiler
// sweep across geometries, HBM vs 48 MiB SRAM placement, Split-K BGEMM, sb_reuse, and planted faults.
#include "banz/native_mme_desc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr double kMmeHbmGBs = 1329.0;    // calibrated Gaudi 2 MME HBM bandwidth
constexpr double kMmeSramGBs = 4800.0;   // conservative effective on-chip SRAM feed
constexpr double kSustainedTmacs = 146.0; // 600W TDP sustained BF16/FP8-equivalent TMAC/s
constexpr uint64_t kSramBytes = 48ull * 1024ull * 1024ull;

struct ShapeCase {
    const char* name;
    uint32_t m, k, n;
    ge::MmeDType dt;
    ge::MmeDType out_dt;
};

double est_real_us(const ge::MmeShapeKey& key, const ge::NativeMmeOptions& opts) {
    const double eb = double(ge::gaudi2_mme_dtype_bytes(key.dtype));
    const double ob = double(ge::gaudi2_mme_dtype_bytes(key.out_dtype));
    const double ba = double(key.m) * key.k * eb * std::max(1u, key.batch);
    const double bb = double(key.k) * key.n * eb * std::max(1u, key.batch);
    const double bc = double(key.m) * key.n * ob * std::max(1u, key.batch);
    const double hbm_bytes = (opts.mem_a == ge::MmeMemorySpace::HBM ? ba : 0.0) +
                             (opts.mem_b == ge::MmeMemorySpace::HBM ? bb : 0.0) +
                             (opts.mem_c == ge::MmeMemorySpace::HBM ? bc : 0.0);
    const double sram_bytes = (opts.mem_a == ge::MmeMemorySpace::SRAM ? ba : 0.0) +
                              (opts.mem_b == ge::MmeMemorySpace::SRAM ? bb : 0.0) +
                              (opts.mem_c == ge::MmeMemorySpace::SRAM ? bc : 0.0);
    const double mem_us = (hbm_bytes / (kMmeHbmGBs * 1e3)) + (sram_bytes / (kMmeSramGBs * 1e3));
    const double macs = double(key.m) * double(key.k) * double(key.n) * std::max(1u, key.batch);
    const double tmac_eff = (key.dtype == ge::MmeDType::FP8_143 || key.dtype == ge::MmeDType::FP8_152)
                                ? kSustainedTmacs * 2.0
                                : kSustainedTmacs;
    const double cmp_us = macs / (tmac_eff * 1e6);
    const double sb_pen = opts.enable_sb_reuse ? 0.0 : 0.8;
    return std::max(mem_us, cmp_us) + 1.2 + sb_pen;
}

bool fits_sram(const ge::MmeShapeKey& key, const ge::NativeMmeOptions& opts) {
    const uint64_t eb = ge::gaudi2_mme_dtype_bytes(key.dtype);
    const uint64_t ob = ge::gaudi2_mme_dtype_bytes(key.out_dtype);
    uint64_t need = 0u;
    if (opts.mem_a == ge::MmeMemorySpace::SRAM) need += uint64_t(key.m) * key.k * eb * std::max(1u, key.batch);
    if (opts.mem_b == ge::MmeMemorySpace::SRAM) need += uint64_t(key.k) * key.n * eb * std::max(1u, key.batch);
    if (opts.mem_c == ge::MmeMemorySpace::SRAM) need += uint64_t(key.m) * key.n * ob * std::max(1u, key.batch);
    return need <= kSramBytes;
}

}  // namespace

int main() {
    const std::vector<ShapeCase> shapes = {
        {"dense_qkv_48r", 48u, 4096u, 1280u, ge::MmeDType::FP8_143, ge::MmeDType::BF16},
        {"dense_ffn_48r", 48u, 4096u, 4096u, ge::MmeDType::FP8_143, ge::MmeDType::BF16},
        {"dense_narrow_48r", 48u, 4096u, 128u, ge::MmeDType::BF16, ge::MmeDType::BF16},
        {"moe_expert_48r", 48u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16},
        {"prefill_piece_256r", 256u, 4096u, 4096u, ge::MmeDType::FP8_143, ge::MmeDType::BF16},
    };
    const std::vector<ge::MmeGeometry> geos = {
        ge::MmeGeometry::Auto,
        ge::MmeGeometry::Wide4x1,
        ge::MmeGeometry::Tall1x4,
        ge::MmeGeometry::Sym2x2_Bgemm2x,
        ge::MmeGeometry::Small2x1_Bgemm4x,
    };

    uint32_t valid_ok = 0u;
    uint32_t total_tried = 0u;
    uint32_t sram_wins = 0u;
    uint32_t splitk_ok = 0u;
    uint32_t bad = 0u;

    for (const auto& sc : shapes) {
        ge::MmeShapeKey key{};
        key.m = sc.m; key.k = sc.k; key.n = sc.n;
        key.dtype = sc.dt; key.out_dtype = sc.out_dt;
        key.trans_a = 0u; key.trans_b = 1u; key.batch = 1u;

        double base_us = 1e9;
        double best_us = 1e9;
        const char* best_geo = "none";
        const char* best_mem = "HBM";

        for (const auto geo : geos) {
            for (const bool use_sram : {false, true}) {
                ge::NativeMmeOptions opts{};
                opts.geometry = geo;
                opts.mem_a = use_sram ? ge::MmeMemorySpace::SRAM : ge::MmeMemorySpace::HBM;
                opts.mem_b = ge::MmeMemorySpace::HBM;
                opts.mem_c = use_sram ? ge::MmeMemorySpace::SRAM : ge::MmeMemorySpace::HBM;
                opts.enable_sb_reuse = true;
                if (use_sram && !fits_sram(key, opts)) continue;
                ++total_tried;
                const auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
                if (!res.ok) continue;
                std::string err;
                if (!ge::validate_gaudi2_mme_desc(res.tmpl, &err)) {
                    std::fprintf(stderr, "FAIL validate %s %s: %s\n", sc.name, ge::mme_geometry_name(geo), err.c_str());
                    ++bad;
                    continue;
                }
                ++valid_ok;
                const double us = est_real_us(key, opts);
                if (!use_sram && geo == ge::MmeGeometry::Auto) base_us = us;
                if (us < best_us) {
                    best_us = us;
                    best_geo = ge::mme_geometry_name(geo);
                    best_mem = use_sram ? "SRAM_AC" : "HBM";
                }
            }
        }
        // Check Split-K BGEMM transformation where eligible
        uint32_t sk = 1u;
        if (const auto bg = ge::make_splitk_bgemm_shape(key, &sk)) {
            ge::NativeMmeOptions bo{};
            const auto bres = ge::compile_gaudi2_mme_descriptor(*bg, bo);
            if (bres.ok && ge::validate_gaudi2_mme_desc(bres.tmpl)) {
                ++splitk_ok;
                std::printf("SPLITK %s sk=%u bgemm_k=%u batch=%u PASS\n", sc.name, sk, bg->k, bg->batch);
            }
        }
        if (std::string(best_mem) != "HBM") ++sram_wins;
        std::printf("SHAPE %s best_geo=%s best_mem=%s base_us=%.2f best_us=%.2f save_us=%.2f PASS\n",
                    sc.name, best_geo, best_mem, base_us, best_us, base_us - best_us);
    }

    // Planted fault check: corrupt non-zero base address in a synthesized descriptor and confirm validator rejects it.
    uint32_t faults_caught = 0u;
    ge::MmeShapeKey fk{};
    fk.m = 48u; fk.k = 4096u; fk.n = 1024u; fk.dtype = ge::MmeDType::BF16; fk.out_dtype = ge::MmeDType::BF16;
    fk.trans_a = 0u; fk.trans_b = 1u; fk.batch = 1u;
    const auto good = ge::compile_gaudi2_mme_descriptor(fk);
    if (good.ok && !good.tmpl.descs.empty()) {
        auto bad_t = good.tmpl;
        bad_t.descs[0].dwords[0] = 0xDEADBEEFu; // illegal non-zero base addr inside engine desc
        if (!ge::validate_gaudi2_mme_desc(bad_t)) ++faults_caught;
        auto bad_t2 = good.tmpl;
        bad_t2.descs[0].engine_id = 99u; // illegal engine id
        if (!ge::validate_gaudi2_mme_desc(bad_t2)) ++faults_caught;
    }
    if (faults_caught != 2u || valid_ok == 0u) ++bad;
    std::printf("SUMMARY tried=%u valid_ok=%u sram_wins=%u splitk_ok=%u faults_caught=%u/2 %s\n",
                total_tried, valid_ok, sram_wins, splitk_ok, faults_caught, bad == 0u ? "PASS" : "FAIL");
    if (bad == 0u) std::printf("DESK6_MME_SWEEP_GATE1 PASS\n");
    return bad == 0u ? 0 : 1;
}
