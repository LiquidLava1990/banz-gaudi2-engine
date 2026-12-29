// CPU unit test: one builder for every banz_moe_mme_ops_bf16 launch (banz/core/experts/mme_dispatch.hpp,
// fill_moe_ops_params_into).
//
// The launches it writes must equal, bit for bit, the hand written builders it replaces, kept here frozen as they
// were at 62a61e0:
//   1. make_moe_ops_params (the second and third runners' builder), over a sweep of modes, dims, flags, float
//      parameters and grids, zeros included (the builder lifts a zero grid or box to 1);
//   2. the expert loop's byte gather (Mode 0) in both forms, fill_gather_params_into and make_gather_params, and its
//      fused gather with FP8 row quant (Mode 7) with and without the inverse store and the 8 row cyclic boxes, over
//      rows, widths, row totals and TPC counts; each in place into a fresh launch and into a reused one that held
//      another launch (fewer and more tensors and SRFs, other grid, other tokens).

#include "banz_dsv41_experts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace dw = banz::dsv41;
namespace mm = banz_moe_mme;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        if (g_fails <= 20) std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

bool same_launch(const ge::TpcLaunchParams& a, const ge::TpcLaunchParams& b) {
    return a.kernel_text_hbm_va == b.kernel_text_hbm_va && a.code_hash == b.code_hash &&
           a.small_vlm == b.small_vlm && a.wr_rate_limit_rst_token == b.wr_rate_limit_rst_token &&
           a.rd_rate_limit_rst_token == b.rd_rate_limit_rst_token &&
           std::memcmp(a.base_cord, b.base_cord, sizeof(a.base_cord)) == 0 &&
           std::memcmp(a.grid_size, b.grid_size, sizeof(a.grid_size)) == 0 &&
           std::memcmp(a.box_size, b.box_size, sizeof(a.box_size)) == 0 && a.srfs == b.srfs &&
           a.tensors.size() == b.tensors.size() &&
           (a.tensors.empty() ||
            std::memcmp(a.tensors.data(), b.tensors.data(), a.tensors.size() * sizeof(ge::BlockTpcTensor)) == 0);
}

// ---- frozen references (62a61e0) ----

ge::TpcLaunchParams ref_make_moe_ops_params(uint64_t kernel_va, const std::array<ge::BlockTpcTensor, 6>& ts,
                                            int32_t mode, int32_t dim0, int32_t dim1, int32_t dim2, int32_t flags,
                                            float fparam, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t b0,
                                            uint32_t b1, uint32_t b2, uint64_t code_hash) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.small_vlm          = false;
    p.code_hash          = code_hash;
    p.tensors.assign(ts.begin(), ts.end());
    p.srfs = {static_cast<uint32_t>(mode), static_cast<uint32_t>(dim0), static_cast<uint32_t>(dim1),
              static_cast<uint32_t>(dim2), static_cast<uint32_t>(flags), mm::f32_to_u32(fparam)};
    p.grid_size[0] = std::max(1u, g0);
    p.grid_size[1] = std::max(1u, g1);
    p.grid_size[2] = std::max(1u, g2);
    p.box_size[0]  = std::max(1u, b0);
    p.box_size[1]  = std::max(1u, b1);
    p.box_size[2]  = std::max(1u, b2);
    return p;
}

struct GatherKernel {
    uint64_t va        = 0x7F00012000ULL;
    uint64_t hash      = 0xC0DE5EEDULL;
    bool     small_vlm = true;
};

void ref_fill_gather(const GatherKernel& k, ge::TpcLaunchParams& p, uint64_t x_in_va, uint32_t rows, uint64_t tok_va,
                     uint64_t x_bkt_va, uint64_t dummy_sc_va, uint32_t hidden, uint32_t m_tot) {
    const uint32_t k_bytes = hidden * 2u;
    const uint32_t tpcs    = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
    const uint32_t box0    = std::max(1u, (m_tot + tpcs - 1u) / tpcs);
    p.kernel_text_hbm_va      = k.va;
    p.code_hash               = k.hash;
    p.small_vlm               = k.small_vlm;
    p.wr_rate_limit_rst_token = ge::kTpcDefaultWrRateLimitRstToken;
    p.rd_rate_limit_rst_token = ge::kTpcDefaultRdRateLimitRstToken;
    for (int i = 0; i < 5; ++i) {
        p.base_cord[i] = 0u;
        p.grid_size[i] = 1u;
        p.box_size[i]  = 1u;
    }
    p.grid_size[0] = m_tot;
    p.box_size[0]  = box0;
    p.tensors.clear();
    p.tensors.push_back(ge::make_tpc_tensor_2d(x_in_va, ge::kTpcDtUint8, k_bytes, rows));
    p.tensors.push_back(ge::make_tpc_tensor_2d(tok_va, ge::kTpcDtInt32, m_tot, 1u));
    p.tensors.push_back(ge::make_tpc_tensor_2d(dummy_sc_va, ge::kTpcDtFp32, 1u, 1u));
    p.tensors.push_back(ge::make_tpc_tensor_2d(x_bkt_va, ge::kTpcDtUint8, k_bytes, m_tot));
    p.tensors.push_back(ge::make_tpc_tensor_2d(dummy_sc_va, ge::kTpcDtFp32, 1u, 1u));
    p.tensors.push_back(ge::make_tpc_tensor_2d(dummy_sc_va, ge::kTpcDtFp32, 1u, 1u));
    p.srfs = {0u, k_bytes, m_tot, 0u, 4u, 0u};
}

ge::TpcLaunchParams ref_make_gather(const GatherKernel& k, uint64_t x_in_va, uint32_t rows, uint64_t tok_va,
                                    uint64_t x_bkt_va, uint64_t dummy_sc_va, uint32_t hidden, uint32_t m_tot) {
    const uint32_t k_bytes = hidden * 2u;
    const uint32_t tpcs    = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
    const uint32_t box0    = std::max(1u, (m_tot + tpcs - 1u) / tpcs);
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = k.va;
    p.code_hash          = k.hash;
    p.small_vlm          = k.small_vlm;
    p.grid_size[0]       = m_tot;
    p.grid_size[1]       = 1u;
    p.box_size[0]        = box0;
    p.box_size[1]        = 1u;
    p.tensors.push_back(ge::make_tpc_tensor_2d(x_in_va, ge::kTpcDtUint8, k_bytes, rows));
    p.tensors.push_back(ge::make_tpc_tensor_2d(tok_va, ge::kTpcDtInt32, m_tot, 1u));
    p.tensors.push_back(ge::make_tpc_tensor_2d(dummy_sc_va, ge::kTpcDtFp32, 1u, 1u));
    p.tensors.push_back(ge::make_tpc_tensor_2d(x_bkt_va, ge::kTpcDtUint8, k_bytes, m_tot));
    p.tensors.push_back(ge::make_tpc_tensor_2d(dummy_sc_va, ge::kTpcDtFp32, 1u, 1u));
    p.tensors.push_back(ge::make_tpc_tensor_2d(dummy_sc_va, ge::kTpcDtFp32, 1u, 1u));
    p.srfs = {0u, k_bytes, m_tot, 0u, 4u, 0u};
    return p;
}

void ref_fill_fused_f8(const GatherKernel& k, ge::TpcLaunchParams& p, uint64_t x_in_va, uint32_t rows,
                       uint64_t tok_va, uint64_t x_f8_va, uint64_t x_rs_va, uint64_t dummy_sc_va, uint32_t hidden,
                       uint32_t m_tot, bool skip_inv_store, bool enable_blk8_cyclic, uint32_t alloc_tpcs) {
    const uint32_t eff_tpcs = std::max(1u, alloc_tpcs);
    const bool use_blk8_cyclic = enable_blk8_cyclic && eff_tpcs >= 2u && m_tot >= eff_tpcs * 8u;
    const uint32_t tpcs = use_blk8_cyclic ? eff_tpcs : std::min(std::max(1u, m_tot), eff_tpcs);
    const uint32_t box0 = use_blk8_cyclic ? 1u : std::max(1u, (m_tot + tpcs - 1u) / tpcs);
    const uint32_t flags = (skip_inv_store ? 8u : 0u) | (use_blk8_cyclic ? 16u : 0u);
    p.kernel_text_hbm_va      = k.va;
    p.code_hash               = k.hash;
    p.small_vlm               = k.small_vlm;
    p.wr_rate_limit_rst_token = ge::kTpcDefaultWrRateLimitRstToken;
    p.rd_rate_limit_rst_token = ge::kTpcDefaultRdRateLimitRstToken;
    for (int i = 0; i < 5; ++i) {
        p.base_cord[i] = 0u;
        p.grid_size[i] = 1u;
        p.box_size[i]  = 1u;
    }
    p.grid_size[0] = use_blk8_cyclic ? tpcs : m_tot;
    p.box_size[0]  = box0;
    if (p.tensors.size() != 6u) p.tensors.resize(6u);
    p.tensors[0] = ge::make_tpc_tensor_2d(x_in_va, ge::kTpcDtBf16, hidden, rows);
    p.tensors[1] = ge::make_tpc_tensor_2d(tok_va, ge::kTpcDtInt32, m_tot, 1u);
    p.tensors[2] = ge::make_tpc_tensor_2d(dummy_sc_va, ge::kTpcDtFp32, 1u, 1u);
    p.tensors[3] = ge::make_tpc_tensor_2d(x_f8_va, ge::kTpcDtUint8, hidden, m_tot);
    p.tensors[4] = ge::make_tpc_tensor_2d(x_rs_va, ge::kTpcDtFp32, m_tot, 1u);
    p.tensors[5] = ge::make_tpc_tensor_2d(dummy_sc_va, ge::kTpcDtFp32, 1u, 1u);
    if (p.srfs.size() != 6u) p.srfs.resize(6u);
    p.srfs = {7u, hidden, m_tot, use_blk8_cyclic ? tpcs : 0u, flags, 0u};
}

// A launch some other builder left behind: other sizes, grid, coordinates and tokens.
ge::TpcLaunchParams stale_launch(size_t tensors, size_t srfs) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = 0xDEAD0000ULL;
    p.code_hash          = 0xBADULL;
    p.small_vlm          = false;
    p.wr_rate_limit_rst_token = 3u;
    p.rd_rate_limit_rst_token = 5u;
    for (int i = 0; i < 5; ++i) {
        p.base_cord[i] = 7u + uint32_t(i);
        p.grid_size[i] = 9u;
        p.box_size[i]  = 11u;
    }
    p.tensors.assign(tensors, ge::make_tpc_tensor_2d(0x1234ULL, ge::kTpcDtBf16, 77u, 3u));
    p.srfs.assign(srfs, 0xFFFFFFFFu);
    return p;
}

// ---- 1. the second and third runners' builder ----

void test_make_moe_ops_params() {
    std::array<ge::BlockTpcTensor, 6> ts{};
    for (size_t i = 0u; i < ts.size(); ++i) {
        ts[i] = mm::make_tpc_tensor(0x5000000000ULL + 0x100000ULL * i, ge::kTpcDtBf16, 64u * uint32_t(i + 1u),
                                    3u + uint32_t(i), 1u + uint32_t(i & 1u));
    }
    const int32_t modes[] = {0, 2, 3, 5, 7};
    const int32_t dims[]  = {0, 1, 128, 4096, 7168, -1};
    const int32_t flags[] = {0, 2, 4, 192, 448, 0x620};
    const float   fps[]   = {0.0f, -0.0f, 1.0f, 10.0f, -3.5f, std::numeric_limits<float>::infinity()};
    const uint32_t grids[] = {0u, 1u, 24u, 1000u};
    int n = 0;
    for (const int32_t mode : modes)
        for (const int32_t d : dims)
            for (const int32_t fl : flags)
                for (const float fp : fps)
                    for (const uint32_t g : grids) {
                        const uint32_t b = (g + 23u) / 24u;
                        const auto want = ref_make_moe_ops_params(0x11000000ULL, ts, mode, d, d / 2, 1, fl, fp, g,
                                                                  g / 3u, 1u, b, 0u, 2u, 0xC0DE0042ULL);
                        const auto got = mm::make_moe_ops_params(0x11000000ULL, ts, mode, d, d / 2, 1, fl, fp, g,
                                                                 g / 3u, 1u, b, 0u, 2u, 0xC0DE0042ULL);
                        check(same_launch(want, got), "make_moe_ops_params mode " + std::to_string(mode) + " dim " +
                                                          std::to_string(d) + " grid " + std::to_string(g));
                        ++n;
                    }
    check(n == 5 * 6 * 6 * 6 * 4, "make_moe_ops_params sweep size");
}

// ---- 2. the expert loop's gathers ----

void test_gathers() {
    const GatherKernel k{};
    dw::CompactMoeCache c{};
    c.gather_va        = k.va;
    c.gather_hash      = k.hash;
    c.gather_small_vlm = k.small_vlm;
    const uint32_t rows_s[]  = {1u, 48u, 2048u};
    const uint32_t hiddens[] = {256u, 4096u, 6144u, 7168u};
    const uint32_t m_tots[]  = {0u, 1u, 2u, 23u, 24u, 25u, 96u, 191u, 192u, 256u, 3072u};
    const uint32_t tpcs_s[]  = {0u, 1u, 2u, 23u, 24u, 32u};
    const uint64_t x = 0x6000000000ULL, tok = 0x6100000000ULL, bkt = 0x6200000000ULL, f8 = 0x6300000000ULL,
                   rs = 0x6400000000ULL, dum = 0x6500000000ULL;
    int n = 0;
    for (const uint32_t rows : rows_s)
        for (const uint32_t h : hiddens)
            for (const uint32_t m : m_tots) {
                const std::string at = " rows " + std::to_string(rows) + " hidden " + std::to_string(h) + " m " +
                                       std::to_string(m);
                ge::TpcLaunchParams want{}, fresh{};
                ref_fill_gather(k, want, x, rows, tok, bkt, dum, h, m);
                c.fill_gather_params_into(fresh, x, rows, tok, bkt, dum, h, m);
                check(same_launch(want, fresh), "mode 0 gather, fresh launch" + at);
                for (const size_t sz : {size_t(2u), size_t(9u)}) {
                    ge::TpcLaunchParams reused = stale_launch(sz, sz + 5u);
                    c.fill_gather_params_into(reused, x, rows, tok, bkt, dum, h, m);
                    check(same_launch(want, reused), "mode 0 gather, reused launch of " + std::to_string(sz) + at);
                }
                check(same_launch(ref_make_gather(k, x, rows, tok, bkt, dum, h, m),
                                  c.make_gather_params(x, rows, tok, bkt, dum, h, m)),
                      "mode 0 gather, made" + at);
                for (const uint32_t t : tpcs_s)
                    for (const bool skip : {false, true})
                        for (const bool cyc : {false, true}) {
                            const std::string at7 = at + " tpcs " + std::to_string(t) + (skip ? " skip" : "") +
                                                    (cyc ? " cyclic" : "");
                            ge::TpcLaunchParams w7{}, f7{};
                            ref_fill_fused_f8(k, w7, x, rows, tok, f8, rs, dum, h, m, skip, cyc, t);
                            c.fill_fused_gather_f8_params_into(f7, x, rows, tok, f8, rs, dum, h, m, skip, cyc, t);
                            check(same_launch(w7, f7), "mode 7 fused gather, fresh launch" + at7);
                            ge::TpcLaunchParams r7 = stale_launch(4u, 14u);
                            c.fill_fused_gather_f8_params_into(r7, x, rows, tok, f8, rs, dum, h, m, skip, cyc, t);
                            check(same_launch(w7, r7), "mode 7 fused gather, reused launch" + at7);
                            ++n;
                        }
                ge::TpcLaunchParams wd{}, fd{};
                ref_fill_fused_f8(k, wd, x, rows, tok, f8, rs, dum, h, m, false, false, banz::kG2DefaultTpcCores);
                c.fill_fused_gather_f8_params_into(fd, x, rows, tok, f8, rs, dum, h, m);
                check(same_launch(wd, fd), "mode 7 fused gather, default arguments" + at);
            }
    check(n == 3 * 4 * 11 * 6 * 4, "gather sweep size");
}

// ---- 3. the comparison itself sees a one bit change ----

void test_compare_sees_bits() {
    const GatherKernel k{};
    ge::TpcLaunchParams a{}, b{};
    ref_fill_gather(k, a, 0x1000ULL, 48u, 0x2000ULL, 0x3000ULL, 0x4000ULL, 4096u, 96u);
    ref_fill_gather(k, b, 0x1000ULL, 48u, 0x2000ULL, 0x3000ULL, 0x4000ULL, 4096u, 96u);
    check(same_launch(a, b), "control: two equal launches compare equal");
    b.tensors[3].dim_2_stride ^= 1u;
    check(!same_launch(a, b), "control: one tensor bit differs");
    b = a;
    b.box_size[4] = 2u;
    check(!same_launch(a, b), "control: a box of dim 4 differs");
    b = a;
    b.small_vlm = !b.small_vlm;
    check(!same_launch(a, b), "control: the VLM size differs");
}

}  // namespace

int main() {
    test_make_moe_ops_params();
    test_gathers();
    test_compare_sees_bits();
    std::printf("test_moe_ops_params: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
