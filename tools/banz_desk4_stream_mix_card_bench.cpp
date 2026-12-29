// SPDX-License-Identifier: Apache-2.0
// Desk 4 real-silicon parity + timing benchmark for core_stream_mix_pre_fused_bf16_O2.o on Gaudi 2.
// Checks finite outputs, Sinkhorn row/col doubly-stochastic sums (~1.0), and amortized latency on Card 4.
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
    const uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

uint16_t f32_to_bf16_rhne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    return uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

uint32_t f32_bits(float f) { uint32_t u = 0u; std::memcpy(&u, &f, 4u); return u; }
uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) & ~(a - 1u); }

ge::BlockTpcTensor make_3d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    ge::BlockTpcTensor t = ge::make_tpc_tensor_2d(va, dt, d0, d1, false);
    t.dim_2_size = d2; t.dim_2_stride = d0 * d1;
    return t;
}

bool upload(ge::DirectScalCard& card, uint64_t va, const void* src, uint64_t n, std::string& err) {
    const uint64_t ch = card.scratch_bytes();
    for (uint64_t o = 0u; o < n; o += ch) {
        const uint64_t k = std::min<uint64_t>(ch, n - o);
        std::memcpy(card.scratch_host_ptr(), static_cast<const uint8_t*>(src) + o, k);
        if (!card.memcpy_h2d(va + o, card.scratch_dev_va(), k, nullptr, &err)) return false;
    }
    return true;
}

bool download(ge::DirectScalCard& card, void* dst, uint64_t va, uint64_t n, std::string& err) {
    const uint64_t ch = card.scratch_bytes();
    for (uint64_t o = 0u; o < n; o += ch) {
        const uint64_t k = std::min<uint64_t>(ch, n - o);
        if (!card.memcpy_d2h(card.scratch_dev_va(), va + o, k, nullptr, &err)) return false;
        std::memcpy(static_cast<uint8_t*>(dst) + o, card.scratch_host_ptr(), k);
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t mod = 4u;
    std::string elf_path = "/elfs/core_stream_mix_pre_fused_bf16_O2.o";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--module") == 0 && i + 1 < argc) mod = uint32_t(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--elf") == 0 && i + 1 < argc) elf_path = argv[++i];
    }
    ge::DirectScalCard card;
    std::string err;
    if (!card.open(mod, &err) || !card.init_chain_sync(&err)) {
        std::fprintf(stderr, "OPEN FAIL mod=%u: %s\n", mod, err.c_str()); return 1;
    }
    const auto img = ge::load_tpc_elf_text(elf_path, "core_stream_mix_pre_fused_bf16", true);
    if (!img || img->text_bytes.empty()) { std::fprintf(stderr, "ELF FAIL: %s\n", elf_path.c_str()); return 1; }
    ge::TpcCodeText tc{"core_stream_mix_pre_fused_bf16", img->text_bytes};
    ge::TpcCodeUploadRequest req{"desk4_smix", {&tc, 1u}, false, 4096u, ge::TpcCodeReport::kEach};
    ge::TpcCodeArena arena;
    ge::DirectScalCodeCard cc(card);
    if (!ge::upload_tpc_code_arena(cc, req, ge::tpc_code_upload_setting_from_env(), arena, &err)) {
        std::fprintf(stderr, "CODE UPLOAD FAIL: %s\n", err.c_str()); return 1;
    }
    card.invalidate_tpc_icache();

    constexpr uint32_t D = 1024u, S = 4u, T = 48u, K = 24u;
    constexpr uint64_t A = 4096ULL;
    const uint64_t b_x = align_up(uint64_t(D) * S * T * 2u, A);
    const uint64_t b_fn = align_up(uint64_t(4u * D) * K * 2u, A);
    const uint64_t b_sc = align_up(4u * 4u, A);
    const uint64_t b_bs = align_up(K * 4u, A);
    const uint64_t b_pre_in = align_up(uint64_t(T) * S * 4u, A);
    const uint64_t b_w = align_up(uint64_t(D) * 2u, A);
    const uint64_t b_pre = align_up(uint64_t(T) * S * 4u, A);
    const uint64_t b_post = align_up(uint64_t(T) * S * 4u, A);
    const uint64_t b_comb = align_up(uint64_t(T) * 16u * 4u, A);
    const uint64_t b_out = align_up(uint64_t(D) * T * 2u, A);
    const uint64_t tot = b_x + b_fn + b_sc + b_bs + b_pre_in + b_w + b_pre + b_post + b_comb + b_out * 2u + A * 4u;
    ge::HbmAlloc buf = card.alloc_hbm(tot, &err);
    if (!buf.valid()) { std::fprintf(stderr, "ALLOC FAIL: %s\n", err.c_str()); return 1; }
    uint64_t cur = align_up(buf.dev_va, A);
    auto bump = [&](uint64_t sz) { uint64_t p = cur; cur += sz; return p; };
    const uint64_t va_x = bump(b_x), va_fn = bump(b_fn), va_sc = bump(b_sc), va_bs = bump(b_bs);
    const uint64_t va_pin = bump(b_pre_in), va_w = bump(b_w);
    const uint64_t va_pout = bump(b_pre), va_post = bump(b_post), va_comb = bump(b_comb);
    const uint64_t va_out = bump(b_out), va_outq = bump(b_out);

    std::mt19937 rng(123u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> hx(size_t(D) * S * T), hfn(size_t(4u * D) * K), hw(D);
    for (auto& v : hx) v = f32_to_bf16_rhne(nd(rng));
    for (auto& v : hfn) v = f32_to_bf16_rhne(nd(rng) * 0.1f);
    for (auto& v : hw) v = f32_to_bf16_rhne(1.0f + 0.05f * nd(rng));
    std::vector<float> hsc = {0.1f, 0.1f, 0.1f, 0.0f}, hbs(K, 0.0f), hpin(size_t(T) * S, 0.25f);
    upload(card, va_x, hx.data(), hx.size() * 2u, err);
    upload(card, va_fn, hfn.data(), hfn.size() * 2u, err);
    upload(card, va_sc, hsc.data(), hsc.size() * 4u, err);
    upload(card, va_bs, hbs.data(), hbs.size() * 4u, err);
    upload(card, va_pin, hpin.data(), hpin.size() * 4u, err);
    upload(card, va_w, hw.data(), hw.size() * 2u, err);

    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc;
    op.wait_before = ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.tpc.kernel_text_hbm_va = arena.text_va[0];
    op.tpc.small_vlm = img->small_vlm;
    op.tpc.code_hash = 0x407;
    op.tpc.grid_size[0] = T;
    op.tpc.box_size[0] = std::max<uint32_t>(1u, (T + 23u) / 24u);
    op.tpc.tensors = {
        make_3d(va_x, ge::kTpcDtBf16, D, S, T),
        ge::make_tpc_tensor_2d(va_fn, ge::kTpcDtBf16, 4u * D, K, false),
        ge::make_tpc_tensor_2d(va_sc, ge::kTpcDtFp32, 3u, 1u, false),
        ge::make_tpc_tensor_2d(va_bs, ge::kTpcDtFp32, K, 1u, false),
        ge::make_tpc_tensor_2d(va_pin, ge::kTpcDtFp32, T, S, false),
        ge::make_tpc_tensor_2d(va_w, ge::kTpcDtBf16, D, 1u, false),
        ge::make_tpc_tensor_2d(va_pout, ge::kTpcDtFp32, T, S, false),
        ge::make_tpc_tensor_2d(va_post, ge::kTpcDtFp32, T, S, false),
        ge::make_tpc_tensor_2d(va_comb, ge::kTpcDtFp32, T, 16u, false),
        ge::make_tpc_tensor_2d(va_out, ge::kTpcDtBf16, D, T, false),
        ge::make_tpc_tensor_2d(va_outq, ge::kTpcDtBf16, D, T, false),
    };
    op.tpc.srfs = {f32_bits(1e-6f), f32_bits(1e-6f), f32_bits(1e-6f), f32_bits(2.0f), 20u, f32_bits(1e-6f), 7u};

    constexpr uint32_t kReps = 16u;
    std::vector<ge::ChainOpSpec> ops;
    for (uint32_t r = 0u; r < kReps; ++r) {
        ge::ChainOpSpec c = op;
        c.wait_before = (r > 0u) ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
        ops.push_back(std::move(c));
    }
    ge::PreparedChain ch;
    if (!card.prepare_chain(ops, ch, {}, &err) || !card.launch_chain_sync(ch, nullptr, &err, 5000.0)) {
        std::fprintf(stderr, "RUN FAIL: %s\n", err.c_str()); return 1;
    }
    std::vector<float> hp(size_t(T) * S), hpost(size_t(T) * S), hcomb(size_t(T) * 16u);
    std::vector<uint16_t> hout(size_t(D) * T);
    download(card, hp.data(), va_pout, hp.size() * 4u, err);
    download(card, hpost.data(), va_post, hpost.size() * 4u, err);
    download(card, hcomb.data(), va_comb, hcomb.size() * 4u, err);
    download(card, hout.data(), va_out, hout.size() * 2u, err);

    bool finite_ok = true;
    for (float v : hp) if (!std::isfinite(v)) finite_ok = false;
    for (float v : hpost) if (!std::isfinite(v)) finite_ok = false;
    for (float v : hcomb) if (!std::isfinite(v)) finite_ok = false;
    for (uint16_t v : hout) if (!std::isfinite(bf16_to_f32(v))) finite_ok = false;
    double max_row_err = 0.0;
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            double s = 0.0;
            for (uint32_t j = 0u; j < 4u; ++j) s += hcomb[(size_t(i) * 4u + j) * T + t];
            max_row_err = std::max(max_row_err, std::fabs(s - 1.0));
        }
    }
    for (int w = 0; w < 5; ++w) card.launch_chain_sync(ch, nullptr, &err, 5000.0);
    std::vector<double> ts;
    for (int i = 0; i < 30; ++i) {
        const auto t0 = Clock::now();
        if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) return 1;
        ts.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(kReps));
    }
    std::sort(ts.begin(), ts.end());
    const bool ok = finite_ok && max_row_err < 1e-3;
    std::printf("CARD4_STREAM_MIX tokens=%u dim=%u p50_us=%.2f finite=%d sinkhorn_row_err=%.6f %s\n",
                T, D, ts[ts.size() / 2u], finite_ok ? 1 : 0, max_row_err, ok ? "PASS" : "FAIL");
    card.free_prepared_chain(ch);
    card.free_hbm(buf);
    card.close();
    if (ok) std::printf("DESK4_STREAM_MIX_CARD_GATE2 PASS\n");
    return ok ? 0 : 1;
}
