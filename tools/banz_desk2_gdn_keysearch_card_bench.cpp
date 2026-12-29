// SPDX-License-Identifier: Apache-2.0
// Desk 2 separate micro-profile for GDN / Gated-Delta-Net and key-search / indexer kernels
// on a single accelerator card (Card 5 / Module 5).
// Measures independently:
//   - Key-search / indexer: indexer_score_bf16, banz_dsv41_idx_score_bf16,
//     banz_dsv41_idx_score_fp4, banz_key_score_exact_bf16
//   - GDN: gdn_diag_inv16_bf16, gdn_recurrent (T=1 fast decode path, fuse_gating=0)
// Reports launch latency (us), effective GB/s, and exact/numerical parity vs host reference.
#include "banz/core/attention/kv_page_fp4.hpp"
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

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) & ~(a - 1u); }

uint16_t f32_to_bf16_rhne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t exp = (u >> 23u) & 0xFFu;
    if (exp == 0xFFu) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
        return static_cast<uint16_t>(u >> 16u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

constexpr float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
float e2m1_to_f32(uint8_t c) {
    const float m = kE2M1Mag[c & 7u];
    return (c & 8u) ? -m : m;
}

ge::BlockTpcTensor make_tpc_tensor_3d(uint64_t dev_va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, uint32_t d2) {
    ge::BlockTpcTensor t{};
    t.base_addr_low = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    const uint32_t last_dim = (d2 > 1u) ? 2u : ((d1 > 1u) ? 1u : 0u);
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8) | (last_dim << 16);
    t.dim_0_size = d0; t.dim_0_stride = 1u;
    t.dim_1_size = d1; t.dim_1_stride = d0;
    t.dim_2_size = d2; t.dim_2_stride = d0 * d1;
    t.dim_3_size = 1u; t.dim_3_stride = d0 * d1 * d2;
    t.dim_4_size = 1u; t.dim_4_stride = d0 * d1 * d2;
    return t;
}

ge::BlockTpcTensor make_tpc_tensor_4d(uint64_t dev_va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    ge::BlockTpcTensor t{};
    t.base_addr_low = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    const uint32_t last_dim = (d3 > 1u) ? 3u : ((d2 > 1u) ? 2u : ((d1 > 1u) ? 1u : 0u));
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8) | (last_dim << 16);
    t.dim_0_size = d0; t.dim_0_stride = 1u;
    t.dim_1_size = d1; t.dim_1_stride = d0;
    t.dim_2_size = d2; t.dim_2_stride = d0 * d1;
    t.dim_3_size = d3; t.dim_3_stride = d0 * d1 * d2;
    t.dim_4_size = 1u; t.dim_4_stride = d0 * d1 * d2 * d3;
    return t;
}

bool upload_bytes(ge::DirectScalCard& card, uint64_t dev_va, const void* src, uint64_t n, std::string& err) {
    const uint64_t chunk = card.scratch_bytes();
    for (uint64_t o = 0u; o < n; o += chunk) {
        const uint64_t k = std::min<uint64_t>(chunk, n - o);
        std::memcpy(card.scratch_host_ptr(), static_cast<const uint8_t*>(src) + o, k);
        if (!card.memcpy_h2d(dev_va + o, card.scratch_dev_va(), k, nullptr, &err)) return false;
    }
    return true;
}

bool download_bytes(ge::DirectScalCard& card, void* dst, uint64_t dev_va, uint64_t n, std::string& err) {
    const uint64_t chunk = card.scratch_bytes();
    for (uint64_t o = 0u; o < n; o += chunk) {
        const uint64_t k = std::min<uint64_t>(chunk, n - o);
        if (!card.memcpy_d2h(card.scratch_dev_va(), dev_va + o, k, nullptr, &err)) return false;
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

bool load_kernel(ge::DirectScalCard& card, const std::string& path, const char* name,
                 uint64_t hash, LoadedKernel& out, std::string& err) {
    const auto img = ge::load_tpc_elf_text(path, name, true);
    if (!img || img->text_bytes.empty()) { err = "missing elf: " + path; return false; }
    ge::TpcCodeText text{name, img->text_bytes};
    ge::TpcCodeUploadRequest req{name, {&text, 1u}, false, 4096u, ge::TpcCodeReport::kEach};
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

bool bench_op(ge::DirectScalCard& card, const ge::ChainOpSpec& op,
              uint32_t reps, uint32_t warm, uint32_t iters, double& out_us, std::string& err) {
    std::vector<ge::ChainOpSpec> ops;
    ops.reserve(reps);
    for (uint32_t r = 0u; r < reps; ++r) {
        ge::ChainOpSpec o = op;
        o.wait_before = (r > 0u) ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
        ops.push_back(o);
    }
    ge::PreparedChain ch;
    if (!card.prepare_chain(ops, ch, {}, &err)) return false;
    for (uint32_t i = 0u; i < warm; ++i) {
        if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) { card.free_prepared_chain(ch); return false; }
    }
    std::vector<double> ts;
    ts.reserve(iters);
    for (uint32_t i = 0u; i < iters; ++i) {
        const auto t0 = Clock::now();
        if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) { card.free_prepared_chain(ch); return false; }
        ts.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(reps));
    }
    card.free_prepared_chain(ch);
    out_us = median(ts);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t mod = 5u;
    std::string elf_dir = "/elfs";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--module") == 0 && i + 1 < argc) mod = uint32_t(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--elf-dir") == 0 && i + 1 < argc) elf_dir = argv[++i];
    }

    ge::DirectScalCard card;
    std::string err;
    if (!card.open(mod, &err) || !card.init_chain_sync(&err)) {
        std::fprintf(stderr, "OPEN FAIL mod=%u: %s\n", mod, err.c_str());
        return 1;
    }

    LoadedKernel k_idx_simple, k_idx_bf16, k_idx_fp4, k_idx_exact, k_gdn_inv, k_gdn_rec;
    if (!load_kernel(card, elf_dir + "/indexer_score_bf16.o", "indexer_score_bf16", 0x201, k_idx_simple, err) ||
        !load_kernel(card, elf_dir + "/banz_dsv41_idx_score_bf16.o", "banz_dsv41_idx_score_bf16", 0x202, k_idx_bf16, err) ||
        !load_kernel(card, elf_dir + "/banz_dsv41_idx_score_fp4.o", "banz_dsv41_idx_score_fp4", 0x203, k_idx_fp4, err) ||
        !load_kernel(card, elf_dir + "/banz_key_score_exact_bf16.o", "banz_key_score_exact_bf16", 0x204, k_idx_exact, err) ||
        !load_kernel(card, elf_dir + "/gdn_diag_inv16_bf16.o", "gdn_diag_inv16_bf16", 0x205, k_gdn_inv, err) ||
        !load_kernel(card, elf_dir + "/gdn_recurrent.o", "gdn_recurrent", 0x206, k_gdn_rec, err)) {
        std::fprintf(stderr, "ELF LOAD FAIL: %s\n", err.c_str());
        return 1;
    }
    card.invalidate_tpc_icache();

    constexpr uint64_t kAlign = 4096u;
    constexpr uint64_t kArenaBytes = 64ULL << 20;
    ge::HbmAlloc arena = card.alloc_hbm(kArenaBytes, &err);
    if (!arena.valid()) { std::fprintf(stderr, "HBM ALLOC FAIL: %s\n", err.c_str()); return 1; }
    uint64_t bump = align_up(arena.dev_va, kAlign);
    auto alloc = [&](uint64_t n) {
        const uint64_t p = bump;
        bump = align_up(bump + n, kAlign);
        return p;
    };

    int total_fail = 0;
    const uint32_t kReps = 20u, kWarm = 5u, kIters = 25u;

    std::printf("=== DESK 2 KEY-SEARCH / INDEXER MICRO-PROFILE (mod=%u) ===\n", mod);
    {
        // 1) indexer_score_bf16: raw [L, H, T], weights [H, T], limits [T], scores [L, T].
        constexpr uint32_t kL = 2048u, kH = 16u, kT = 16u;
        std::mt19937 rng(0x201001u);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::vector<uint16_t> raw(size_t(kL) * kH * kT), w(size_t(kH) * kT), ref(size_t(kL) * kT);
        std::vector<int32_t> lim(kT);
        for (auto& x : raw) x = f32_to_bf16_rhne(ud(rng));
        for (auto& x : w) x = f32_to_bf16_rhne(ud(rng));
        for (uint32_t t = 0u; t < kT; ++t) lim[t] = static_cast<int32_t>(kL - 37u * t);
        for (uint32_t t = 0u; t < kT; ++t) {
            for (uint32_t col = 0u; col < kL; ++col) {
                if (int32_t(col) >= lim[t]) { ref[size_t(t) * kL + col] = 0xFF80u; continue; }
                float acc = 0.0f;
                for (uint32_t h = 0u; h < kH; ++h) {
                    const float rv = bf16_to_f32(raw[(size_t(t) * kH + h) * kL + col]);
                    const float wv = bf16_to_f32(w[size_t(t) * kH + h]);
                    const float prod = bf16_to_f32(f32_to_bf16_rhne(std::max(rv, 0.0f) * wv));
                    acc += prod;
                }
                ref[size_t(t) * kL + col] = f32_to_bf16_rhne(acc);
            }
        }
        const uint64_t va_raw = alloc(raw.size() * 2u);
        const uint64_t va_w   = alloc(w.size() * 2u);
        const uint64_t va_lim = alloc(lim.size() * 4u);
        const uint64_t va_sc  = alloc(ref.size() * 2u);
        if (!upload_bytes(card, va_raw, raw.data(), raw.size() * 2u, err) ||
            !upload_bytes(card, va_w, w.data(), w.size() * 2u, err) ||
            !upload_bytes(card, va_lim, lim.data(), lim.size() * 4u, err)) return 1;

        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.wait_before = ge::ChainBarrierMode::kNone;
        op.signal_after = true;
        op.tpc.kernel_text_hbm_va = k_idx_simple.text_va;
        op.tpc.small_vlm = k_idx_simple.small_vlm;
        op.tpc.code_hash = k_idx_simple.hash;
        op.tpc.tensors = {
            make_tpc_tensor_3d(va_raw, ge::kTpcDtBf16, kL, kH, kT),
            ge::make_tpc_tensor_2d(va_w, ge::kTpcDtBf16, kH, kT, false),
            ge::make_tpc_tensor_2d(va_lim, ge::kTpcDtInt32, kT, 1u, false),
            ge::make_tpc_tensor_2d(va_sc, ge::kTpcDtBf16, kL, kT, false),
        };
        op.tpc.grid_size[0] = kL / 128u; op.tpc.grid_size[1] = kT;
        op.tpc.box_size[0] = 2u;         op.tpc.box_size[1] = 2u;
        ge::PreparedChain ch1;
        if (!card.prepare_chain({op}, ch1, {}, &err) || !card.launch_chain_sync(ch1, nullptr, &err, 5000.0)) return 1;
        card.free_prepared_chain(ch1);
        std::vector<uint16_t> got(ref.size(), 0u);
        if (!download_bytes(card, got.data(), va_sc, got.size() * 2u, err)) return 1;
        int bit_mm = 0;
        for (size_t i = 0; i < ref.size(); ++i) if (got[i] != ref[i]) ++bit_mm;
        double us = 0.0;
        if (!bench_op(card, op, kReps, kWarm, kIters, us, err)) return 1;
        const double bytes = double(raw.size() * 2u + w.size() * 2u + lim.size() * 4u + ref.size() * 2u);
        if (bit_mm != 0) ++total_fail;
        std::printf("KEYSEARCH_SIMPLE kernel=indexer_score_bf16 shape=L%u_H%u_T%u us=%.2f gbs=%.1f bit_mismatches=%d %s\n",
                    kL, kH, kT, us, bytes / (std::max(0.01, us) * 1000.0), bit_mm, bit_mm == 0 ? "PASS" : "FAIL");
    }

    {
        // 2) banz_dsv41_idx_score_bf16, banz_dsv41_idx_score_fp4, banz_key_score_exact_bf16.
        // Use exact E2M1 codes with unit power-of-2 scale so BF16, FP4, and exact kernels match 0-bit!
        namespace attn = banz::core::attention;
        constexpr uint32_t kD = 128u, kH = 8u, kR = 8u, kB = 128u, kN = 16u, kS = kB * kN;  // 2048 keys/row
        constexpr uint32_t kKeyLines = attn::kvq_key_lines(kB);  // 34
        constexpr uint32_t kKeyBlkBytes = attn::kvq_key_block_bytes(kB);  // 8704
        const float w_scale = 0.125f;

        std::mt19937 rng(0x202002u);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::vector<uint16_t> q_bf(size_t(kD) * kH * kR), w_bf(size_t(kH) * kR);
        std::vector<uint16_t> keys_bf(size_t(kD) * kB * kN);
        std::vector<uint8_t> keys_fp4(size_t(kN) * kKeyBlkBytes, 0u);
        std::vector<int32_t> pos(kR), bt(size_t(kN) * kR), cand(size_t(16u) * kR, -1);
        for (uint32_t r = 0u; r < kR; ++r) {
            pos[r] = static_cast<int32_t>(kS - 1u);
            for (uint32_t p = 0u; p < kN; ++p) bt[size_t(r) * kN + p] = static_cast<int32_t>(p);
        }
        for (auto& x : q_bf) x = f32_to_bf16_rhne(e2m1_to_f32(static_cast<uint8_t>(rng() & 15u)));
        for (auto& x : w_bf) x = f32_to_bf16_rhne(ud(rng));

        for (uint32_t blk = 0u; blk < kN; ++blk) {
            uint8_t* bp = keys_fp4.data() + size_t(blk) * kKeyBlkBytes;
            for (uint32_t row = 0u; row < kB; ++row) {
                uint8_t* cp = bp + size_t(row >> 2u) * attn::kKvqLine + size_t(row & 3u) * 64u;
                uint8_t* sp = bp + size_t((kB >> 2u) + (row >> 6u)) * attn::kKvqLine + size_t(row & 63u) * 4u;
                for (uint32_t d = 0u; d < 4u; ++d) {
                    const uint8_t eb = 127u;  // scale 1.0 (exact E8M0)
                    sp[d] = eb;
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        const uint8_t code = static_cast<uint8_t>(rng() & 15u);
                        const float v = e2m1_to_f32(code);
                        keys_bf[(size_t(blk) * kB + row) * kD + d * 32u + k] = f32_to_bf16_rhne(v);
                        cp[k * 2u + (d >> 1u)] |= static_cast<uint8_t>(code << ((d & 1u) * 4u));
                    }
                }
            }
        }

        std::vector<uint16_t> ref_scores(size_t(kS) * kR, 0u);
        for (uint32_t r = 0u; r < kR; ++r) {
            for (uint32_t s = 0u; s < kS; ++s) {
                float sum = 0.0f;
                for (uint32_t h = 0u; h < kH; ++h) {
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < kD; ++d) {
                        dot += bf16_to_f32(q_bf[(size_t(r) * kH + h) * kD + d]) *
                               bf16_to_f32(keys_bf[size_t(s) * kD + d]);
                    }
                    const float dot_bf = bf16_to_f32(f32_to_bf16_rhne(dot));
                    const float we = bf16_to_f32(f32_to_bf16_rhne(bf16_to_f32(w_bf[size_t(r) * kH + h]) * w_scale));
                    const float term = bf16_to_f32(f32_to_bf16_rhne(std::max(dot_bf, 0.0f) * we));
                    sum += term;
                }
                ref_scores[size_t(r) * kS + s] = f32_to_bf16_rhne(sum);
            }
        }

        const uint64_t va_q    = alloc(q_bf.size() * 2u);
        const uint64_t va_w    = alloc(w_bf.size() * 2u);
        const uint64_t va_pos  = alloc(pos.size() * 4u);
        const uint64_t va_bt   = alloc(bt.size() * 4u);
        const uint64_t va_kbf  = alloc(keys_bf.size() * 2u);
        const uint64_t va_kfp4 = alloc(keys_fp4.size());
        const uint64_t va_cand = alloc(cand.size() * 4u);
        const uint64_t va_sc   = alloc(ref_scores.size() * 2u);
        if (!upload_bytes(card, va_q, q_bf.data(), q_bf.size() * 2u, err) ||
            !upload_bytes(card, va_w, w_bf.data(), w_bf.size() * 2u, err) ||
            !upload_bytes(card, va_pos, pos.data(), pos.size() * 4u, err) ||
            !upload_bytes(card, va_bt, bt.data(), bt.size() * 4u, err) ||
            !upload_bytes(card, va_kbf, keys_bf.data(), keys_bf.size() * 2u, err) ||
            !upload_bytes(card, va_kfp4, keys_fp4.data(), keys_fp4.size(), err) ||
            !upload_bytes(card, va_cand, cand.data(), cand.size() * 4u, err)) return 1;

        auto run_idx = [&](const LoadedKernel& k, const char* name, bool fp4) {
            ge::ChainOpSpec op{};
            op.engine_group = ge::kScalGroupTpc;
            op.wait_before = ge::ChainBarrierMode::kNone;
            op.signal_after = true;
            op.tpc.kernel_text_hbm_va = k.text_va;
            op.tpc.small_vlm = k.small_vlm;
            op.tpc.code_hash = k.hash;
            op.tpc.tensors = {
                make_tpc_tensor_3d(va_q, ge::kTpcDtBf16, kD, kH, kR),
                ge::make_tpc_tensor_2d(va_w, ge::kTpcDtBf16, kH, kR, false),
                ge::make_tpc_tensor_2d(va_pos, ge::kTpcDtInt32, kR, 1u, false),
                ge::make_tpc_tensor_2d(va_bt, ge::kTpcDtInt32, kN, kR, false),
                fp4 ? make_tpc_tensor_4d(va_kfp4, ge::kTpcDtUint8, attn::kKvqLine, kKeyLines, 1u, kN)
                    : make_tpc_tensor_4d(va_kbf, ge::kTpcDtBf16, kD, kB, 1u, kN),
                ge::make_tpc_tensor_2d(va_cand, ge::kTpcDtInt32, 16u, kR, false),
                ge::make_tpc_tensor_2d(va_sc, ge::kTpcDtBf16, kS, kR, false),
            };
            op.tpc.srfs = {1u, 0u, f32_bits(w_scale)};
            op.tpc.grid_size[0] = kS / 128u; op.tpc.grid_size[1] = kR;
            op.tpc.box_size[0] = 2u;         op.tpc.box_size[1] = 4u;
            ge::PreparedChain ch1;
            if (!card.prepare_chain({op}, ch1, {}, &err) || !card.launch_chain_sync(ch1, nullptr, &err, 5000.0)) {
                std::fprintf(stderr, "IDX RUN FAIL %s: %s\n", name, err.c_str()); return false;
            }
            card.free_prepared_chain(ch1);
            std::vector<uint16_t> got(ref_scores.size(), 0u);
            if (!download_bytes(card, got.data(), va_sc, got.size() * 2u, err)) return false;
            int bit_mm = 0;
            for (size_t i = 0; i < ref_scores.size(); ++i) if (got[i] != ref_scores[i]) ++bit_mm;
            double us = 0.0;
            if (!bench_op(card, op, kReps, kWarm, kIters, us, err)) return false;
            const double kbytes = double(fp4 ? keys_fp4.size() : keys_bf.size() * 2u);
            const double bytes = double(q_bf.size() * 2u + w_bf.size() * 2u + kbytes + ref_scores.size() * 2u);
            if (bit_mm != 0) ++total_fail;
            std::printf("KEYSEARCH_IDX kernel=%s shape=S%u_H%u_R%u us=%.2f gbs=%.1f bit_mismatches=%d %s\n",
                        name, kS, kH, kR, us, bytes / (std::max(0.01, us) * 1000.0), bit_mm, bit_mm == 0 ? "PASS" : "FAIL");
            return true;
        };
        if (!run_idx(k_idx_bf16, "banz_dsv41_idx_score_bf16", false) ||
            !run_idx(k_idx_fp4, "banz_dsv41_idx_score_fp4", true) ||
            !run_idx(k_idx_exact, "banz_key_score_exact_bf16", false)) return 1;
    }

    std::printf("=== DESK 2 GDN MICRO-PROFILE (mod=%u) ===\n", mod);
    {
        // 1) gdn_diag_inv16_bf16: U = (I + scale_a * strict_lower(A))^-1 for 256 16x16 blocks.
        constexpr uint32_t kBlks = 256u;
        std::mt19937 rng(0x205001u);
        std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
        std::vector<uint16_t> a_in(size_t(kBlks) * 256u, 0u);
        std::vector<float> ref_u(size_t(kBlks) * 256u, 0.0f);
        for (uint32_t b = 0u; b < kBlks; ++b) {
            for (uint32_t r = 0u; r < 16u; ++r) {
                for (uint32_t c = 0u; c < r; ++c) {
                    a_in[size_t(b) * 256u + r * 16u + c] = f32_to_bf16_rhne(ud(rng));
                }
            }
            ref_u[size_t(b) * 256u + 0u] = 1.0f;
            for (uint32_t i = 1u; i < 16u; ++i) {
                ref_u[size_t(b) * 256u + i * 16u + i] = 1.0f;
                for (uint32_t j = 0u; j < i; ++j) {
                    float acc = 0.0f;
                    for (uint32_t k = j; k < i; ++k) {
                        acc -= bf16_to_f32(a_in[size_t(b) * 256u + i * 16u + k]) *
                               ref_u[size_t(b) * 256u + k * 16u + j];
                    }
                    ref_u[size_t(b) * 256u + i * 16u + j] = acc;
                }
            }
        }
        const uint64_t va_a = alloc(a_in.size() * 2u);
        const uint64_t va_u = alloc(ref_u.size() * 2u);
        if (!upload_bytes(card, va_a, a_in.data(), a_in.size() * 2u, err)) return 1;

        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.wait_before = ge::ChainBarrierMode::kNone;
        op.signal_after = true;
        op.tpc.kernel_text_hbm_va = k_gdn_inv.text_va;
        op.tpc.small_vlm = k_gdn_inv.small_vlm;
        op.tpc.code_hash = k_gdn_inv.hash;
        op.tpc.tensors = {
            make_tpc_tensor_3d(va_a, ge::kTpcDtBf16, 16u, 16u, kBlks),
            make_tpc_tensor_3d(va_u, ge::kTpcDtBf16, 16u, 16u, kBlks),
        };
        op.tpc.srfs = {kBlks, 0u, f32_bits(1.0f)};
        op.tpc.grid_size[0] = kBlks;
        op.tpc.box_size[0] = 12u;
        ge::PreparedChain ch1;
        if (!card.prepare_chain({op}, ch1, {}, &err) || !card.launch_chain_sync(ch1, nullptr, &err, 5000.0)) return 1;
        card.free_prepared_chain(ch1);
        std::vector<uint16_t> got_u(ref_u.size(), 0u);
        if (!download_bytes(card, got_u.data(), va_u, got_u.size() * 2u, err)) return 1;
        double max_abs = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
        for (size_t i = 0; i < ref_u.size(); ++i) {
            const double r = double(ref_u[i]), g = double(bf16_to_f32(got_u[i]));
            max_abs = std::max(max_abs, std::fabs(g - r));
            dot += r * g; nr += r * r; ng += g * g;
        }
        const double cos = dot / (std::sqrt(nr) * std::sqrt(ng));
        double us = 0.0;
        if (!bench_op(card, op, kReps, kWarm, kIters, us, err)) return 1;
        const double bytes = double(a_in.size() * 2u + got_u.size() * 2u);
        const bool ok = (max_abs < 0.02) && (cos >= 0.9999);
        if (!ok) ++total_fail;
        std::printf("GDN_DIAG_INV16 kernel=gdn_diag_inv16_bf16 shape=16x16x%u us=%.2f gbs=%.1f max_abs=%.6f cos=%.6f %s\n",
                    kBlks, us, bytes / (std::max(0.01, us) * 1000.0), max_abs, cos, ok ? "PASS" : "FAIL");
    }

    {
        // 2) gdn_recurrent: T=1 decode fast path (K=128, V=128, H=4, HV=8, B=4, fuse_gating=0).
        constexpr uint32_t kK = 128u, kV = 128u, kH = 4u, kHV = 8u, kB = 4u;
        const float q_scale = 1.0f / std::sqrt(float(kK));
        std::mt19937 rng(0x206001u);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

        std::vector<uint16_t> q(size_t(kK) * kH * kB), k(size_t(kK) * kH * kB), v(size_t(kV) * kHV * kB);
        std::vector<float> a_g(size_t(kHV) * kB), b_beta(size_t(kHV) * kB), a_log(kHV, 0.0f), dt_bias(kHV, 0.0f);
        std::vector<int32_t> qsl(kB + 1u), cache_idx(kB), has_init(kB, 1), cow_tab(4u, 0);
        std::vector<float> ssm_in(size_t(kV) * kK * kHV * kB);
        std::vector<float> ssm_ref(ssm_in.size(), 0.0f);
        std::vector<uint16_t> out_ref(size_t(kV) * kHV * kB, 0u);

        for (uint32_t b = 0u; b < kB; ++b) { qsl[b] = static_cast<int32_t>(b); cache_idx[b] = static_cast<int32_t>(b); }
        qsl[kB] = static_cast<int32_t>(kB);
        for (auto& x : q) x = f32_to_bf16_rhne(ud(rng));
        for (auto& x : k) x = f32_to_bf16_rhne(ud(rng));
        for (auto& x : v) x = f32_to_bf16_rhne(ud(rng));
        for (auto& x : a_g) x = -0.1f + 0.05f * ud(rng);
        for (auto& x : b_beta) x = 0.5f + 0.2f * ud(rng);
        for (auto& x : ssm_in) x = 0.1f * ud(rng);

        // Host FP32 GDN T=1 reference (matches gdn_recurrent_body.h L2-norm + delta update).
        const uint32_t gqa = kHV / kH;
        for (uint32_t b = 0u; b < kB; ++b) {
            for (uint32_t hv = 0u; hv < kHV; ++hv) {
                const uint32_t hq = hv / gqa;
                double qn2 = 0.0, kn2 = 0.0;
                for (uint32_t d = 0u; d < kK; ++d) {
                    const float qv = bf16_to_f32(q[(size_t(b) * kH + hq) * kK + d]);
                    const float kv = bf16_to_f32(k[(size_t(b) * kH + hq) * kK + d]);
                    qn2 += double(qv) * qv;
                    kn2 += double(kv) * kv;
                }
                const float qinv = static_cast<float>(q_scale / std::sqrt(qn2 + 1e-6));
                const float kinv = static_cast<float>(1.0 / std::sqrt(kn2 + 1e-6));
                const float decay = std::exp(a_g[size_t(b) * kHV + hv]);
                const float beta = b_beta[size_t(b) * kHV + hv];
                for (uint32_t vr = 0u; vr < kV; ++vr) {
                    float* s_in_row = ssm_in.data() + ((size_t(b) * kHV + hv) * kV + vr) * kK;
                    float* s_out_row = ssm_ref.data() + ((size_t(b) * kHV + hv) * kV + vr) * kK;
                    float sk = 0.0f;
                    for (uint32_t d = 0u; d < kK; ++d) {
                        const float kd = bf16_to_f32(k[(size_t(b) * kH + hq) * kK + d]) * kinv;
                        s_out_row[d] = s_in_row[d] * decay;
                        sk += s_out_row[d] * kd;
                    }
                    const float vd = bf16_to_f32(v[(size_t(b) * kHV + hv) * kV + vr]);
                    const float delta = (vd - sk) * beta;
                    float oy = 0.0f;
                    for (uint32_t d = 0u; d < kK; ++d) {
                        const float kd = bf16_to_f32(k[(size_t(b) * kH + hq) * kK + d]) * kinv;
                        const float qd = bf16_to_f32(q[(size_t(b) * kH + hq) * kK + d]) * qinv;
                        s_out_row[d] += kd * delta;
                        oy += s_out_row[d] * qd;
                    }
                    out_ref[(size_t(b) * kHV + hv) * kV + vr] = f32_to_bf16_rhne(oy);
                }
            }
        }

        const uint64_t va_q = alloc(q.size() * 2u);
        const uint64_t va_k = alloc(k.size() * 2u);
        const uint64_t va_v = alloc(v.size() * 2u);
        const uint64_t va_ag = alloc(a_g.size() * 4u);
        const uint64_t va_bb = alloc(b_beta.size() * 4u);
        const uint64_t va_al = alloc(a_log.size() * 4u);
        const uint64_t va_db = alloc(dt_bias.size() * 4u);
        const uint64_t va_qsl = alloc(qsl.size() * 4u);
        const uint64_t va_ci = alloc(cache_idx.size() * 4u);
        const uint64_t va_hi = alloc(has_init.size() * 4u);
        const uint64_t va_si = alloc(ssm_in.size() * 4u);
        const uint64_t va_so = alloc(ssm_ref.size() * 4u);
        const uint64_t va_out = alloc(out_ref.size() * 2u);
        const uint64_t va_cow = alloc(cow_tab.size() * 4u);
        if (!upload_bytes(card, va_q, q.data(), q.size() * 2u, err) ||
            !upload_bytes(card, va_k, k.data(), k.size() * 2u, err) ||
            !upload_bytes(card, va_v, v.data(), v.size() * 2u, err) ||
            !upload_bytes(card, va_ag, a_g.data(), a_g.size() * 4u, err) ||
            !upload_bytes(card, va_bb, b_beta.data(), b_beta.size() * 4u, err) ||
            !upload_bytes(card, va_al, a_log.data(), a_log.size() * 4u, err) ||
            !upload_bytes(card, va_db, dt_bias.data(), dt_bias.size() * 4u, err) ||
            !upload_bytes(card, va_qsl, qsl.data(), qsl.size() * 4u, err) ||
            !upload_bytes(card, va_ci, cache_idx.data(), cache_idx.size() * 4u, err) ||
            !upload_bytes(card, va_hi, has_init.data(), has_init.size() * 4u, err) ||
            !upload_bytes(card, va_si, ssm_in.data(), ssm_in.size() * 4u, err) ||
            !upload_bytes(card, va_cow, cow_tab.data(), cow_tab.size() * 4u, err)) return 1;

        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.wait_before = ge::ChainBarrierMode::kNone;
        op.signal_after = true;
        op.tpc.kernel_text_hbm_va = k_gdn_rec.text_va;
        op.tpc.small_vlm = k_gdn_rec.small_vlm;
        op.tpc.code_hash = k_gdn_rec.hash;
        op.tpc.tensors = {
            make_tpc_tensor_3d(va_q, ge::kTpcDtBf16, kK, kH, kB),
            make_tpc_tensor_3d(va_k, ge::kTpcDtBf16, kK, kH, kB),
            make_tpc_tensor_3d(va_v, ge::kTpcDtBf16, kV, kHV, kB),
            ge::make_tpc_tensor_2d(va_ag, ge::kTpcDtFp32, kHV, kB, false),
            ge::make_tpc_tensor_2d(va_bb, ge::kTpcDtFp32, kHV, kB, false),
            ge::make_tpc_tensor_2d(va_al, ge::kTpcDtFp32, kHV, 1u, false),
            ge::make_tpc_tensor_2d(va_db, ge::kTpcDtFp32, kHV, 1u, false),
            ge::make_tpc_tensor_2d(va_qsl, ge::kTpcDtInt32, kB + 1u, 1u, false),
            ge::make_tpc_tensor_2d(va_ci, ge::kTpcDtInt32, kB, 1u, false),
            ge::make_tpc_tensor_2d(va_hi, ge::kTpcDtInt32, kB, 1u, false),
            make_tpc_tensor_4d(va_si, ge::kTpcDtFp32, kK, kV, kHV, kB),
            make_tpc_tensor_4d(va_so, ge::kTpcDtFp32, kK, kV, kHV, kB),
            make_tpc_tensor_3d(va_out, ge::kTpcDtBf16, kV, kHV, kB),
            ge::make_tpc_tensor_2d(va_cow, ge::kTpcDtInt32, 4u, 1u, false),
        };
        op.tpc.srfs = {kB, 0u, static_cast<uint32_t>(-1), f32_bits(q_scale), kB, 0u};
        op.tpc.grid_size[0] = 1u; op.tpc.grid_size[1] = kHV; op.tpc.grid_size[2] = kB;
        op.tpc.box_size[0] = 1u;  op.tpc.box_size[1] = 2u;  op.tpc.box_size[2] = 1u;
        ge::PreparedChain ch1;
        if (!card.prepare_chain({op}, ch1, {}, &err) || !card.launch_chain_sync(ch1, nullptr, &err, 5000.0)) return 1;
        card.free_prepared_chain(ch1);
        std::vector<uint16_t> got_out(out_ref.size(), 0u);
        std::vector<float> got_ssm(ssm_ref.size(), 0.0f);
        if (!download_bytes(card, got_out.data(), va_out, got_out.size() * 2u, err) ||
            !download_bytes(card, got_ssm.data(), va_so, got_ssm.size() * 4u, err)) return 1;
        double max_out_abs = 0.0, dot = 0.0, nr = 0.0, ng = 0.0, max_ssm_abs = 0.0;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            const double r = double(bf16_to_f32(out_ref[i])), g = double(bf16_to_f32(got_out[i]));
            max_out_abs = std::max(max_out_abs, std::fabs(g - r));
            dot += r * g; nr += r * r; ng += g * g;
        }
        for (size_t i = 0; i < ssm_ref.size(); ++i) {
            max_ssm_abs = std::max(max_ssm_abs, std::fabs(double(got_ssm[i]) - double(ssm_ref[i])));
        }
        const double cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
        double us = 0.0;
        if (!bench_op(card, op, kReps, kWarm, kIters, us, err)) return 1;
        const double bytes = double(ssm_in.size() * 4u + ssm_ref.size() * 4u + out_ref.size() * 2u +
                                    q.size() * 2u + k.size() * 2u + v.size() * 2u);
        const bool ok = (max_out_abs < 0.02) && (max_ssm_abs < 0.02) && (cos >= 0.999);
        if (!ok) ++total_fail;
        std::printf("GDN_RECURRENT kernel=gdn_recurrent shape=B%u_H%u_HV%u_K%u_V%u us=%.2f gbs=%.1f max_out_abs=%.6f max_ssm_abs=%.6f cos=%.6f %s\n",
                    kB, kH, kHV, kK, kV, us, bytes / (std::max(0.01, us) * 1000.0), max_out_abs, max_ssm_abs, cos, ok ? "PASS" : "FAIL");
    }

    card.free_hbm(arena);
    card.close();
    if (total_fail == 0) {
        std::printf("DESK2_GDN_KEYSEARCH_CARD_GATE2 PASS\n");
        return 0;
    }
    std::printf("DESK2_GDN_KEYSEARCH_CARD_GATE2 FAIL count=%d\n", total_fail);
    return 1;
}
