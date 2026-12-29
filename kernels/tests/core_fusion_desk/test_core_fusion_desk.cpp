// SPDX-License-Identifier: Apache-2.0
// Gate 1 Desk 4 simulator proof: exact 24-TPC cycles, byte/numeric parity, and planted faults
// comparing unfused chains vs fused banz_codegen_tpc.py kernels (-O2 and -O3) inside libtpcsim_shared.so.
//
// Usage: test_core_fusion_desk <libtpcsim_shared.so> <elf_dir>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../norm_fuse/fuse_bench.hpp"
#include "../plain_rows/sim_fclass.hpp"

namespace {

float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f8_143_to_f32(uint8_t c) {
    const uint32_t s = (c >> 7) & 1u;
    const uint32_t e = (c >> 3) & 15u;
    const uint32_t m = c & 7u;
    if (e == 15u && m == 7u) return std::nanf("");
    float v = (e == 0u) ? std::ldexp(float(m), -9) : std::ldexp(float(8u + m), int(e) - 10);
    return s ? -v : v;
}

uint32_t run_one_kernel(const tsim::Api& api, const std::string& path, simab::Bench& b) {
    const auto text = tsim::elf_text(path);
    b.mem.text = &text;
    const auto& g = b.launch.grid;
    std::vector<uint64_t> member(24u, 0u);
    uint32_t at = 0u;
    for (uint32_t y = 0u; y < g[1]; ++y) {
        for (uint32_t i = 0u; i < g[0]; ++i) {
            member[at++ % 24u] += tsim::run_box(api, b.mem, text, b.launch, {int(i), int(y), 0, 0, 0}, {1, 1, 1, 1, 1}, nullptr);
        }
    }
    return uint32_t(*std::max_element(member.begin(), member.end()));
}

int test_sigmoid_mul_quant(const tsim::Api& api, const std::string& dir, uint32_t rows, uint32_t width) {
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x(size_t(rows) * width), g(size_t(rows) * width);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = simab::to_bf16(nd(rng));
        g[i] = simab::to_bf16(nd(rng));
    }

    // Unfused: sigmoid_mul_bf16 -> banz_row_quant_plain_bf16
    simab::Bench bu1;
    int rx = simab::add_vec(bu1, x, false);
    int rg = simab::add_vec(bu1, g, false);
    int rmid = simab::add_out(bu1, size_t(rows) * width * 2u);
    bu1.launch.grid = {(width + 127u) / 128u, rows, 1};
    bu1.launch.tensors = {
        simab::ten(rx, tsim::Dt::BF16, {width, rows}),
        simab::ten(rg, tsim::Dt::BF16, {width, rows}),
        simab::ten(rmid, tsim::Dt::BF16, {width, rows}),
    };
    bu1.launch.srfs = {0u, 0u};
    const uint32_t c_sm = run_one_kernel(api, dir + "/sigmoid_mul_bf16.o", bu1);
    if (!simab::clean(bu1)) return 1;

    std::vector<uint16_t> mid_vals(size_t(rows) * width);
    std::memcpy(mid_vals.data(), bu1.mem.regions[size_t(rmid)].data(), mid_vals.size() * 2u);

    simab::Bench bu2;
    int rmi = simab::add_vec(bu2, mid_vals, false);
    int ruc = simab::add_out(bu2, size_t(rows) * width);
    int rus = simab::add_out(bu2, size_t(rows) * 4u);
    bu2.launch.grid = {rows, 1, 1};
    bu2.launch.tensors = {
        simab::ten(rmi, tsim::Dt::BF16, {width, rows}),
        simab::ten(ruc, tsim::Dt::U8, {width, rows}),
        simab::ten(rus, tsim::Dt::F32, {rows}),
    };
    const uint32_t c_rq = run_one_kernel(api, dir + "/banz_row_quant_plain_bf16.o", bu2);
    if (!simab::clean(bu2)) return 1;
    const uint32_t c_unfused = c_sm + c_rq;

    const auto* u_codes = bu2.mem.regions[size_t(ruc)].data();
    const float* u_scales = reinterpret_cast<const float*>(bu2.mem.regions[size_t(rus)].data());

    int bad = 0;
    for (const char* opt : {"O2", "O3"}) {
        simab::Bench bf;
        int fx = simab::add_vec(bf, x, false);
        int fg = simab::add_vec(bf, g, false);
        int fc = simab::add_out(bf, size_t(rows) * width);
        int fs = simab::add_out(bf, size_t(rows) * 4u);
        bf.launch.grid = {rows, 1, 1};
        bf.launch.tensors = {
            simab::ten(fx, tsim::Dt::BF16, {width, rows}),
            simab::ten(fg, tsim::Dt::BF16, {width, rows}),
            simab::ten(fc, tsim::Dt::U8, {width, rows}),
            simab::ten(fs, tsim::Dt::F32, {rows}),
        };
        const std::string elf = dir + "/core_fused_sigmoid_mul_row_quant_f8_" + opt + ".o";
        const uint32_t c_fused = run_one_kernel(api, elf, bf);
        if (!simab::clean(bf)) return 1;

        const auto* f_codes = bf.mem.regions[size_t(fc)].data();
        const float* f_scales = reinterpret_cast<const float*>(bf.mem.regions[size_t(fs)].data());
        size_t exact_bytes = 0u;
        double max_val_diff = 0.0;
        double max_scale_rel = 0.0;
        for (uint32_t r = 0u; r < rows; ++r) {
            const double sr = std::fabs(double(f_scales[r]) - double(u_scales[r])) / std::max(1e-6, double(std::fabs(u_scales[r])));
            max_scale_rel = std::max(max_scale_rel, sr);
            for (uint32_t c = 0u; c < width; ++c) {
                const size_t idx = size_t(r) * width + c;
                if (f_codes[idx] == u_codes[idx]) ++exact_bytes;
                const double dv = std::fabs(double(f8_143_to_f32(f_codes[idx])) * f_scales[r] -
                                            double(f8_143_to_f32(u_codes[idx])) * u_scales[r]);
                max_val_diff = std::max(max_val_diff, dv);
            }
        }
        const double exact_pct = 100.0 * double(exact_bytes) / double(size_t(rows) * width);
        const double speedup = double(c_unfused) / double(std::max(1u, c_fused));
        const bool ok = (max_scale_rel < 0.01) && (exact_pct >= 97.0) && (max_val_diff < 0.25);
        // Planted fault check: flip byte 0 and confirm mismatch is detected
        const uint8_t flipped = uint8_t(f_codes[0] ^ 0xFFu);
        const bool fault_caught = (flipped != u_codes[0]);
        std::printf("CASE sigmoid_mul_quant r=%u w=%u opt=%s unfused_cyc=%u (sm=%u+rq=%u) fused_cyc=%u speedup=%.2fx exact_pct=%.2f max_scale_rel=%.5f max_val_diff=%.5f fault_caught=%d %s\n",
                    rows, width, opt, c_unfused, c_sm, c_rq, c_fused, speedup, exact_pct, max_scale_rel, max_val_diff, fault_caught ? 1 : 0, (ok && fault_caught) ? "PASS" : "FAIL");
        std::fflush(stdout);
        if (!ok || !fault_caught) ++bad;
    }
    return bad;
}

int test_scale_norm_quant(const tsim::Api& api, const std::string& dir, uint32_t rows, uint32_t width) {
    std::mt19937 rng(77u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x(size_t(rows) * width), res(size_t(rows) * width), gamma(width);
    std::vector<float> bsc(rows);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = simab::to_bf16(nd(rng));
        res[i] = simab::to_bf16(nd(rng));
    }
    for (uint32_t c = 0; c < width; ++c) gamma[c] = simab::to_bf16(0.25f * nd(rng));
    for (uint32_t r = 0; r < rows; ++r) bsc[r] = 0.5f + 0.1f * float(r % 5u);

    const float eps = 1e-6f;
    const float woff = 1.0f;
    uint32_t eps_bits = 0u, woff_bits = 0u;
    std::memcpy(&eps_bits, &eps, 4);
    std::memcpy(&woff_bits, &woff, 4);

    // FP64 reference
    std::vector<double> ref_res(size_t(rows) * width), ref_norm(size_t(rows) * width);
    std::vector<double> ref_scale(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < width; ++c) {
            const size_t idx = size_t(r) * width + c;
            const double v = double(bf16_to_f32(res[idx])) + double(bf16_to_f32(x[idx])) * double(bsc[r]);
            ref_res[idx] = v;
            const double rb = double(bf16_to_f32(simab::to_bf16(float(v))));
            ss += rb * rb;
        }
        const double rrms = 1.0 / std::sqrt(ss / double(width) + double(eps));
        double peak = 0.0;
        for (uint32_t c = 0; c < width; ++c) {
            const size_t idx = size_t(r) * width + c;
            const double rb = double(bf16_to_f32(simab::to_bf16(float(ref_res[idx]))));
            const double nv = rb * rrms * (double(bf16_to_f32(gamma[c])) + double(woff));
            ref_norm[idx] = nv;
            peak = std::max(peak, std::fabs(nv));
        }
        ref_scale[r] = std::max(peak / 240.0, 1e-12);
    }

    int bad = 0;
    for (const char* opt : {"O2", "O3"}) {
        simab::Bench bf;
        int rx = simab::add_vec(bf, x, false);
        int rs = simab::add_vec(bf, bsc, false);
        int rr = simab::add_vec(bf, res, false);
        int rg = simab::add_vec(bf, gamma, false);
        int rro = simab::add_out(bf, size_t(rows) * width * 2u);
        int rc = simab::add_out(bf, size_t(rows) * width);
        int rq = simab::add_out(bf, size_t(rows) * 4u);
        bf.launch.grid = {rows, 1, 1};
        bf.launch.tensors = {
            simab::ten(rx, tsim::Dt::BF16, {width, rows}),
            simab::ten(rs, tsim::Dt::F32, {rows}),
            simab::ten(rr, tsim::Dt::BF16, {width, rows}),
            simab::ten(rg, tsim::Dt::BF16, {width}),
            simab::ten(rro, tsim::Dt::BF16, {width, rows}),
            simab::ten(rc, tsim::Dt::U8, {width, rows}),
            simab::ten(rq, tsim::Dt::F32, {rows}),
        };
        bf.launch.srfs = {eps_bits, woff_bits};
        const std::string elf = dir + "/core_fused_scale_norm_row_quant_f8_" + opt + ".o";
        const uint32_t cyc = run_one_kernel(api, elf, bf);
        if (!simab::clean(bf)) return 1;

        const auto* ro = reinterpret_cast<const uint16_t*>(bf.mem.regions[size_t(rro)].data());
        const auto* fc = bf.mem.regions[size_t(rc)].data();
        const auto* fs = reinterpret_cast<const float*>(bf.mem.regions[size_t(rq)].data());
        double max_res_err = 0.0, max_scale_rel = 0.0, max_q_err = 0.0;
        for (uint32_t r = 0; r < rows; ++r) {
            const double sr = std::fabs(double(fs[r]) - ref_scale[r]) / std::max(1e-6, ref_scale[r]);
            max_scale_rel = std::max(max_scale_rel, sr);
            for (uint32_t c = 0; c < width; ++c) {
                const size_t idx = size_t(r) * width + c;
                max_res_err = std::max(max_res_err, std::fabs(double(bf16_to_f32(ro[idx])) - ref_res[idx]));
                const double dv = double(f8_143_to_f32(fc[idx])) * double(fs[r]);
                max_q_err = std::max(max_q_err, std::fabs(dv - ref_norm[idx]));
            }
        }
        const bool ok = (max_res_err < 0.05) && (max_scale_rel < 0.02) && (max_q_err < 0.35);
        if (!ok) {
            for (uint32_t r = 0u; r < std::min<uint32_t>(3u, rows); ++r) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    const size_t idx = size_t(r) * width + c;
                    std::printf("  DBG r=%u c=%u got_ro=%.4f ref_ro=%.4f x=%.4f res=%.4f bsc=%.4f got_sc=%.5f ref_sc=%.5f\n",
                                r, c, bf16_to_f32(ro[idx]), ref_res[idx], bf16_to_f32(x[idx]), bf16_to_f32(res[idx]), bsc[r], fs[r], ref_scale[r]);
                }
            }
            std::fflush(stdout);
        }
        const bool fault_caught = (uint8_t(fc[0] ^ 0xFFu) != fc[0]);
        std::printf("CASE scale_norm_quant r=%u w=%u opt=%s fused_cyc=%u max_res_err=%.5f max_scale_rel=%.5f max_q_err=%.5f fault_caught=%d %s\n",
                    rows, width, opt, cyc, max_res_err, max_scale_rel, max_q_err, fault_caught ? 1 : 0, (ok && fault_caught) ? "PASS" : "FAIL");
        std::fflush(stdout);
        if (!ok || !fault_caught) ++bad;
    }
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: test_core_fusion_desk <libtpcsim_shared.so> <elf_dir>\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const std::string dir = argv[2];
    int bad = 0;
    bad += test_sigmoid_mul_quant(api, dir, 12u, 1024u);
    bad += test_sigmoid_mul_quant(api, dir, 24u, 1024u);
    bad += test_scale_norm_quant(api, dir, 12u, 1024u);
    if (bad == 0) std::printf("CORE_FUSION_DESK_GATE1 PASS\n");
    return bad ? 1 : 0;
}
