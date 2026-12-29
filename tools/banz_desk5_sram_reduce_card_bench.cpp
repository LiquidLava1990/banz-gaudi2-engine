// SPDX-License-Identifier: Apache-2.0
// Desk 5 real-silicon proof for core_roce_reduce_sram_bf16_O2.o on a single Gaudi 2 card (Modules 4..7).
// Tests ways={2,4,8}, bytes={32 KiB, 128 KiB, 256 KiB} plus an unaligned tail shape in BOTH HBM and
// 48 MB SRAM (out-of-place and in-place out==rx_shards[0]). Verifies 0-bit canonical BF16 RHNE parity
// including all-negative-zero preservation, and compares amortized per-launch latency (HBM vs SRAM).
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
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rhne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return uint16_t((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return uint16_t((u + bias) >> 16u);
}

uint16_t f32_to_bf16_trunc(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t(u >> 16u);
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
    ge::TpcCodeUploadRequest req{"desk5_sram", {&text, 1u}, false, 4096u, ge::TpcCodeReport::kEach};
    ge::DirectScalCodeCard cc(card);
    if (!ge::upload_tpc_code_arena(cc, req, ge::tpc_code_upload_setting_from_env(), out.arena, &err)) return false;
    out.text_va = out.arena.text_va[0];
    out.small_vlm = img->small_vlm;
    out.hash = hash;
    return true;
}

ge::ChainOpSpec make_reduce_op(const LoadedKernel& k, uint64_t rx_va, uint64_t out_va,
                               uint32_t capacity, uint32_t out_cap, uint32_t elem_count,
                               uint32_t ways, uint32_t stride, bool wait_all) {
    const uint32_t tiles = (elem_count + 127u) / 128u;
    const uint32_t box = std::max<uint32_t>(1u, (tiles + 23u) / 24u);
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupTpc;
    op.wait_before = wait_all ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
    op.signal_after = true;
    op.tpc.kernel_text_hbm_va = k.text_va;
    op.tpc.small_vlm = k.small_vlm;
    op.tpc.code_hash = k.hash;
    op.tpc.tensors = {
        ge::make_tpc_tensor_2d(rx_va, ge::kTpcDtBf16, capacity, 1u, false),
        ge::make_tpc_tensor_2d(out_va, ge::kTpcDtBf16, out_cap, 1u, false),
    };
    op.tpc.srfs = {elem_count, ways, stride};
    op.tpc.grid_size[0] = tiles;
    op.tpc.box_size[0] = box;
    return op;
}

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

bool bench_pair(ge::DirectScalCard& card, const ge::PreparedChain& a, const ge::PreparedChain& b,
                uint32_t reps, uint32_t warm, uint32_t iters, double& a_us, double& b_us, std::string& err) {
    for (uint32_t i = 0u; i < warm; ++i) {
        if (!card.launch_chain_sync(a, nullptr, &err, 5000.0)) return false;
        if (!card.launch_chain_sync(b, nullptr, &err, 5000.0)) return false;
    }
    std::vector<double> ta, tb;
    ta.reserve(iters); tb.reserve(iters);
    for (uint32_t i = 0u; i < iters; ++i) {
        const bool ab = (i & 1u) == 0u;
        auto run_one = [&](const ge::PreparedChain& ch, std::vector<double>& dst) -> bool {
            const auto t0 = Clock::now();
            if (!card.launch_chain_sync(ch, nullptr, &err, 5000.0)) return false;
            dst.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(reps));
            return true;
        };
        if (ab) { if (!run_one(a, ta) || !run_one(b, tb)) return false; }
        else    { if (!run_one(b, tb) || !run_one(a, ta)) return false; }
    }
    a_us = median(ta);
    b_us = median(tb);
    return true;
}

uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) & ~(a - 1u); }

int check_exact_bits(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, uint32_t elem_count, uint32_t& first_bad, uint16_t& g_bad, uint16_t& r_bad) {
    int diff = 0;
    for (uint32_t i = 0u; i < elem_count; ++i) {
        if (got[i] != ref[i]) {
            if (diff == 0) { first_bad = i; g_bad = got[i]; r_bad = ref[i]; }
            ++diff;
        }
    }
    return diff;
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t mod = 4u;
    std::string elf_path = "/elfs/core_roce_reduce_sram_bf16_O2.o";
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
    const uint64_t sram_base = card.sram_base_addr();
    const uint64_t sram_size = card.sram_size_bytes();
    if (sram_base == 0ULL || sram_size < 4ull * 1024ull * 1024ull) {
        std::fprintf(stderr, "SRAM UNAVAILABLE base=0x%llx size=%llu\n", (unsigned long long)sram_base, (unsigned long long)sram_size);
        return 1;
    }
    LoadedKernel kern;
    if (!load_kernel(card, elf_path, "core_roce_reduce_sram_bf16", 0x501, kern, err)) {
        std::fprintf(stderr, "ELF LOAD FAIL: %s\n", err.c_str());
        return 1;
    }
    card.invalidate_tpc_icache();

    // Reserve enough for ways=8, 256 KiB shard + out-of-place output
    constexpr uint64_t kAlign = 4096u;
    constexpr uint64_t kMaxWays = 8u;
    constexpr uint64_t kMaxElems = 131072u; // 256 KiB
    constexpr uint64_t kMaxRxBytes = kMaxWays * kMaxElems * 2u;
    constexpr uint64_t kMaxOutBytes = kMaxElems * 2u;
    const uint64_t sram_rx = sram_base + 0x10000u; // skip bottom 64 KiB reserved window
    const uint64_t sram_out = sram_rx + align_up(kMaxRxBytes, kAlign);
    if (sram_out + kMaxOutBytes > sram_base + sram_size) {
        std::fprintf(stderr, "SRAM LAYOUT OVERFLOW\n");
        return 1;
    }
    ge::HbmAlloc hbuf = card.alloc_hbm(kMaxRxBytes + kMaxOutBytes + kAlign * 4u, &err);
    if (!hbuf.valid()) { std::fprintf(stderr, "HBM ALLOC FAIL: %s\n", err.c_str()); return 1; }
    const uint64_t hbm_rx = align_up(hbuf.dev_va, kAlign);
    const uint64_t hbm_out = hbm_rx + align_up(kMaxRxBytes, kAlign);

    struct Case { uint32_t ways; uint32_t elem_count; uint32_t stride; const char* tag; bool timing; };
    const std::vector<Case> cases = {
        {2u, 16384u, 16384u, "32KiB", true},
        {2u, 65536u, 65536u, "128KiB", true},
        {2u, 131072u, 131072u, "256KiB", true},
        {4u, 16384u, 16384u, "32KiB", true},
        {4u, 65536u, 65536u, "128KiB", true},
        {4u, 131072u, 131072u, "256KiB", true},
        {8u, 16384u, 16384u, "32KiB", true},
        {8u, 65536u, 65536u, "128KiB", true},
        {8u, 131072u, 131072u, "256KiB", true},
        {4u, 16384u + 37u, 16512u, "32KiB_tail37", false},
        {7u, 128u + 13u, 256u, "tail13_odd7", false},
    };

    std::mt19937 rng(20261226u);
    std::uniform_real_distribution<float> ud(-4.0f, 4.0f);
    int bad = 0;
    constexpr uint32_t kReps = 64u, kWarm = 10u, kIters = 40u;

    for (const auto& tc : cases) {
        const uint32_t cap = tc.ways * tc.stride;
        const uint64_t rx_bytes = uint64_t(cap) * 2u;
        const uint64_t out_bytes = uint64_t(tc.elem_count) * 2u;
        std::vector<uint16_t> rx(cap, 0x3C00u); // sentinel fill in padding
        for (uint32_t r = 0u; r < tc.ways; ++r) {
            for (uint32_t i = 0u; i < tc.elem_count; ++i) {
                float v = ud(rng);
                // Force non-commutative values & rounding tie patterns & -0.0 preservation
                if (i == 0u) v = -0.0f;
                else if (i == 1u) v = (r == 0u) ? 16777216.0f : ((r == 1u) ? 1.0f : -16777216.0f);
                else if (i == 2u) v = (r % 2u == 0u) ? 1.0f : 0.0078125f;
                rx[size_t(r) * tc.stride + i] = (i == 0u) ? 0x8000u : f32_to_bf16_trunc(v);
            }
        }
        std::vector<uint16_t> ref(tc.elem_count, 0u);
        for (uint32_t i = 0u; i < tc.elem_count; ++i) {
            float acc = bf16_to_f32(rx[i]);
            for (uint32_t r = 1u; r < tc.ways; ++r) acc += bf16_to_f32(rx[size_t(r) * tc.stride + i]);
            ref[i] = f32_to_bf16_rhne(acc);
        }

        // Verify all 4 modes: HBM oop, HBM inplace, SRAM oop, SRAM inplace
        const struct { const char* name; uint64_t rx_va; uint64_t out_va; uint32_t out_cap; } modes[4] = {
            {"hbm_oop", hbm_rx, hbm_out, tc.elem_count},
            {"hbm_ip",  hbm_rx, hbm_rx,  cap},
            {"sram_oop", sram_rx, sram_out, tc.elem_count},
            {"sram_ip",  sram_rx, sram_rx,  cap},
        };
        int case_bad = 0;
        for (const auto& m : modes) {
            if (!upload_bytes(card, m.rx_va, rx.data(), rx_bytes, err)) {
                std::fprintf(stderr, "UPLOAD FAIL %s %s: %s\n", tc.tag, m.name, err.c_str()); return 1;
            }
            ge::PreparedChain ch;
            std::vector<ge::ChainOpSpec> ops = {make_reduce_op(kern, m.rx_va, m.out_va, cap, m.out_cap, tc.elem_count, tc.ways, tc.stride, false)};
            if (!card.prepare_chain(ops, ch, {}, &err) || !card.launch_chain_sync(ch, nullptr, &err, 5000.0)) {
                std::fprintf(stderr, "RUN FAIL %s %s: %s\n", tc.tag, m.name, err.c_str()); return 1;
            }
            std::vector<uint16_t> got(tc.elem_count, 0xDEADu);
            if (!download_bytes(card, got.data(), m.out_va, out_bytes, err)) {
                std::fprintf(stderr, "DOWNLOAD FAIL %s %s: %s\n", tc.tag, m.name, err.c_str()); return 1;
            }
            uint32_t fb = 0u; uint16_t gb = 0u, rb = 0u;
            const int diff = check_exact_bits(got, ref, tc.elem_count, fb, gb, rb);
            if (diff != 0) {
                std::printf("PARITY FAIL ways=%u tag=%s mode=%s diff=%d first=%u got=0x%04x ref=0x%04x\n",
                            tc.ways, tc.tag, m.name, diff, fb, gb, rb);
                ++case_bad;
            }
            card.free_prepared_chain(ch);
        }
        if (case_bad != 0) ++bad;

        if (!tc.timing) {
            std::printf("CARD4_SRAM_REDUCE ways=%u elems=%u tag=%s modes_0bit=%s %s\n",
                        tc.ways, tc.elem_count, tc.tag, case_bad == 0 ? "4/4" : "FAIL", case_bad == 0 ? "PASS" : "FAIL");
            continue;
        }
        // Amortized HBM vs SRAM timing (out-of-place & in-place)
        std::vector<ge::ChainOpSpec> oh_oop, os_oop, oh_ip, os_ip;
        for (uint32_t rep = 0u; rep < kReps; ++rep) {
            oh_oop.push_back(make_reduce_op(kern, hbm_rx, hbm_out, cap, tc.elem_count, tc.elem_count, tc.ways, tc.stride, rep > 0u));
            os_oop.push_back(make_reduce_op(kern, sram_rx, sram_out, cap, tc.elem_count, tc.elem_count, tc.ways, tc.stride, rep > 0u));
            oh_ip.push_back(make_reduce_op(kern, hbm_rx, hbm_rx, cap, cap, tc.elem_count, tc.ways, tc.stride, rep > 0u));
            os_ip.push_back(make_reduce_op(kern, sram_rx, sram_rx, cap, cap, tc.elem_count, tc.ways, tc.stride, rep > 0u));
        }
        ge::PreparedChain ch_ho, ch_so, ch_hi, ch_si;
        if (!card.prepare_chain(oh_oop, ch_ho, {}, &err) || !card.prepare_chain(os_oop, ch_so, {}, &err) ||
            !card.prepare_chain(oh_ip, ch_hi, {}, &err) || !card.prepare_chain(os_ip, ch_si, {}, &err)) {
            std::fprintf(stderr, "PREPARE BENCH FAIL ways=%u tag=%s: %s\n", tc.ways, tc.tag, err.c_str()); return 1;
        }
        double ho_us = 0.0, so_us = 0.0, hi_us = 0.0, si_us = 0.0;
        if (!bench_pair(card, ch_ho, ch_so, kReps, kWarm, kIters, ho_us, so_us, err) ||
            !bench_pair(card, ch_hi, ch_si, kReps, kWarm, kIters, hi_us, si_us, err)) {
            std::fprintf(stderr, "BENCH FAIL ways=%u tag=%s: %s\n", tc.ways, tc.tag, err.c_str()); return 1;
        }
        const double rw_bytes = double(tc.ways + 1u) * double(out_bytes);
        std::printf("CARD4_SRAM_REDUCE ways=%u tag=%s hbm_oop_us=%.2f sram_oop_us=%.2f sram_oop_spd=%.2fx hbm_ip_us=%.2f sram_ip_us=%.2f sram_ip_spd=%.2fx sram_gbs=%.1f modes_0bit=%s %s\n",
                    tc.ways, tc.tag, ho_us, so_us, ho_us / std::max(0.01, so_us),
                    hi_us, si_us, hi_us / std::max(0.01, si_us),
                    rw_bytes / (std::max(0.01, si_us) * 1000.0),
                    case_bad == 0 ? "4/4" : "FAIL", case_bad == 0 ? "PASS" : "FAIL");
        card.free_prepared_chain(ch_ho);
        card.free_prepared_chain(ch_so);
        card.free_prepared_chain(ch_hi);
        card.free_prepared_chain(ch_si);
    }

    card.free_hbm(hbuf);
    card.close();
    if (bad == 0) std::printf("DESK5_SRAM_REDUCE_CARD_GATE2 PASS\n");
    return bad == 0 ? 0 : 1;
}
