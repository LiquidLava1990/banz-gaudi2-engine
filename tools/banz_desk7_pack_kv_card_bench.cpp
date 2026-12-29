// SPDX-License-Identifier: Apache-2.0
// Desk 7 real-card round-trip proof on a single accelerator card (Card 5 / Module 5).
// Benchmarks:
//   (a) FP4 E2M1 KV page quant/pack (host + on-card) -> HBM channel-colored offsets
//       {0, 1 MiB, 2 MiB} -> on-card FP4 unpack/dequant round-trip vs FP32 & BF16 refs.
//   (b) MXFP4 (E2M1 + UE8M0/32) weight pack -> HBM channel-colored offsets
//       {0, 1 MiB, 2 MiB} -> on-card BF16 exact expand, BF16 SRAM unpack, and FP8_143
//       SRAM unpack round-trips with separate host-pack us vs on-card consumer us and GB/s.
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

uint8_t f32_to_fp8_143_rhne_clip(float x) {
    if (std::isnan(x)) return 0x7Fu;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24u) & 0x80u);
    const float ax = std::fabs(x);
    if (std::isinf(ax) || ax >= 240.0f) return static_cast<uint8_t>(sign | 0x77u);
    if (ax == 0.0f) return sign;
    double best_err = 1e300;
    uint8_t best_code = 0u;
    for (uint8_t c = 0u; c <= 0x77u; ++c) {
        const int e = (c >> 3u) & 0xFu;
        const int m = c & 0x7u;
        const double val = (e == 0) ? std::ldexp(double(m) / 8.0, -6)
                                    : std::ldexp(1.0 + double(m) / 8.0, e - 7);
        const double err = std::fabs(double(ax) - val);
        if (err < best_err || (err == best_err && (c & 1u) == 0u && (best_code & 1u) != 0u)) {
            best_err = err;
            best_code = c;
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

constexpr float kE2M1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

float e2m1_to_f32(uint8_t code) {
    const float m = kE2M1Mag[code & 7u];
    return (code & 8u) ? -m : m;
}

uint8_t encode_e2m1(float x, float scale) {
    const float ax = std::fabs(x);
    uint8_t m = 0u;
    if (ax > 0.25f * scale) ++m;
    if (ax > 0.75f * scale) ++m;
    if (ax > 1.25f * scale) ++m;
    if (ax > 1.75f * scale) ++m;
    if (ax > 2.50f * scale) ++m;
    if (ax > 3.50f * scale) ++m;
    if (ax > 5.00f * scale) ++m;
    if (m == 0u) return 0u;
    return (x < 0.0f) ? static_cast<uint8_t>(m | 8u) : m;
}

// Match core_kv_fp4.h kvq_scale_e4m3 (BF16 scale = 0x3600 + 16*b).
uint8_t kvq_e4m3_scale_byte(float amax_bf16) {
    const float a = std::max(amax_bf16, 0x1.8p-7f);
    const float neg6 = -6.0f;
    const float inv6 = 1.0f / 6.0f;
    const float q0 = a * inv6;
    const float q = std::min(std::fma(std::fma(q0, neg6, a), inv6, q0), 448.0f);
    uint32_t qb = 0;
    std::memcpy(&qb, &q, sizeof(qb));
    const uint32_t p2b = qb & 0x7F800000u;
    float p2 = 0.0f;
    std::memcpy(&p2, &p2b, sizeof(p2));
    p2 = std::max(p2, 0x1p-6f);
    const float magic = p2 * 1572864.0f;
    const float r = (q + magic) - magic;
    const float s = (q > r) ? (r + p2 * 0.125f) : r;
    const uint16_t s_bf = f32_to_bf16_rhne(s);
    return static_cast<uint8_t>(((s_bf - 0x3600u) >> 4u) & 0xFFu);
}

float kvq_e4m3_byte_to_f32(uint8_t b) {
    return bf16_to_f32(static_cast<uint16_t>(0x3600u + (uint32_t(b) << 4u)));
}

ge::BlockTpcTensor make_tpc_tensor_3d(uint64_t dev_va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, uint32_t d2,
                                      bool bypass_l0 = false) {
    ge::BlockTpcTensor t{};
    t.base_addr_low = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    const uint32_t last_dim = (d2 > 1u) ? 2u : ((d1 > 1u) ? 1u : 0u);
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8) |
                      (last_dim << 16) | (bypass_l0 ? (1u << 25) : 0u);
    t.dim_0_size = d0; t.dim_0_stride = 1u;
    t.dim_1_size = d1; t.dim_1_stride = d0;
    t.dim_2_size = d2; t.dim_2_stride = d0 * d1;
    t.dim_3_size = 1u; t.dim_3_stride = d0 * d1 * d2;
    t.dim_4_size = 1u; t.dim_4_stride = d0 * d1 * d2;
    return t;
}

ge::BlockTpcTensor make_tpc_tensor_4d(uint64_t dev_va, ge::TpcTensorDataType dt,
                                      uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
                                      bool bypass_l0 = false) {
    ge::BlockTpcTensor t{};
    t.base_addr_low = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    const uint32_t last_dim = (d3 > 1u) ? 3u : ((d2 > 1u) ? 2u : ((d1 > 1u) ? 1u : 0u));
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8) |
                      (last_dim << 16) | (bypass_l0 ? (1u << 25) : 0u);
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

bool bench_chain(ge::DirectScalCard& card, const ge::PreparedChain& ch,
                 uint32_t reps, uint32_t warm, uint32_t iters, double& out_us, std::string& err) {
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
    out_us = median(ts);
    return true;
}

struct ErrStats {
    double max_abs = 0.0;
    double max_rel_ge1 = 0.0;
    double cosine = 0.0;
};

ErrStats compute_err_stats(const std::vector<float>& ref, const std::vector<uint16_t>& got_bf16) {
    double max_abs = 0.0;
    double max_rel_ge1 = 0.0;
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = double(ref[i]);
        const double g = double(bf16_to_f32(got_bf16[i]));
        const double ae = std::fabs(g - r);
        if (ae > max_abs) max_abs = ae;
        if (std::fabs(r) >= 1.0) {
            const double re = ae / std::fabs(r);
            if (re > max_rel_ge1) max_rel_ge1 = re;
        }
        dot += r * g;
        nr += r * r;
        ng += g * g;
    }
    const double cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    return {max_abs, max_rel_ge1, cos};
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

    LoadedKernel k_kv_write, k_kv_gather, k_fp4_exp, k_mxfp4_bf16, k_mxfp4_f8;
    if (!load_kernel(card, elf_dir + "/banz_dsv41_kv_write_fp4.o", "banz_dsv41_kv_write_fp4", 0x701, k_kv_write, err) ||
        !load_kernel(card, elf_dir + "/banz_dsv4_kv_gather_fp4.o", "banz_dsv4_kv_gather_fp4", 0x702, k_kv_gather, err) ||
        !load_kernel(card, elf_dir + "/banz_dsv4_fp4b32_expand_bf16.o", "banz_dsv4_fp4b32_expand_bf16", 0x703, k_fp4_exp, err) ||
        !load_kernel(card, elf_dir + "/banz_mxfp4_weight_unpack_sram.o", "banz_mxfp4_weight_unpack_sram", 0x704, k_mxfp4_bf16, err) ||
        !load_kernel(card, elf_dir + "/banz_dsv4_mxfp4_unpack_sram_f8_fast.o", "banz_dsv4_mxfp4_unpack_sram_f8_fast", 0x705, k_mxfp4_f8, err)) {
        std::fprintf(stderr, "ELF LOAD FAIL: %s\n", err.c_str());
        return 1;
    }
    card.invalidate_tpc_icache();

    // 4 MiB-aligned HBM arena so offsets {0, 1 MiB, 2 MiB} hit distinct 1 MiB HBM channel colors.
    constexpr uint64_t kAlign4M = 4ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kColorOff[3] = {0ULL, 1ULL << 20, 2ULL << 20};
    constexpr uint64_t kSlotStride = 8ULL << 20;
    constexpr uint64_t kArenaBytes = 64ULL << 20;
    ge::HbmAlloc arena = card.alloc_hbm(kArenaBytes + kAlign4M, &err);
    if (!arena.valid()) {
        std::fprintf(stderr, "HBM ALLOC FAIL: %s\n", err.c_str());
        return 1;
    }
    const uint64_t base = align_up(arena.dev_va, kAlign4M);
    int total_fail = 0;

    std::printf("=== DESK 7 PART A: FP4 KV PAGE QUANT/PACK & UNPACK (mod=%u) ===\n", mod);
    {
        namespace attn = banz::core::attention;
        constexpr uint32_t kPages = 16u;
        constexpr uint32_t kRowsPerPage = 128u;
        constexpr uint32_t kTotalRows = kPages * kRowsPerPage;  // 2048 rows
        constexpr uint32_t kWidth = 512u;
        constexpr uint32_t kLines = attn::kvq_latent_lines(kRowsPerPage);  // 144
        constexpr uint32_t kPageBytes = attn::kvq_latent_block_bytes(kRowsPerPage);  // 36864
        constexpr uint32_t kPackedBytes = kPages * kPageBytes;  // 589824 B
        constexpr uint32_t kOutBytes = kTotalRows * kWidth * 2u;  // 2097152 B

        std::mt19937 rng(0xD7A001u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> src_f32(kTotalRows * kWidth);
        std::vector<uint16_t> src_bf16(kTotalRows * kWidth);
        for (size_t i = 0; i < src_f32.size(); ++i) {
            const float v = std::clamp(nd(rng) * 2.5f, -40.0f, 40.0f);
            src_bf16[i] = f32_to_bf16_rhne(v);
            src_f32[i] = bf16_to_f32(src_bf16[i]);
        }

        std::vector<uint8_t> host_packed(kPackedBytes, 0u);
        std::vector<uint16_t> host_deq_bf16(kTotalRows * kWidth, 0u);
        std::vector<int32_t> pos(kTotalRows), row_slots(kTotalRows), u_pb(kTotalRows), u_sl(kTotalRows);
        std::vector<int32_t> block_tables(kPages * kTotalRows, -1);
        for (uint32_t r = 0u; r < kTotalRows; ++r) {
            const uint32_t p = r / kRowsPerPage;
            const uint32_t sl = r % kRowsPerPage;
            pos[r] = static_cast<int32_t>(r);
            row_slots[r] = 0;
            u_pb[r] = static_cast<int32_t>(p);
            u_sl[r] = static_cast<int32_t>(sl);
            block_tables[r * kPages + p] = static_cast<int32_t>(p);
        }

        const auto hp0 = Clock::now();
        for (uint32_t r = 0u; r < kTotalRows; ++r) {
            const uint32_t blk = r / kRowsPerPage;
            const uint32_t row = r % kRowsPerPage;
            uint8_t* blk_ptr = host_packed.data() + size_t(blk) * kPageBytes;
            uint8_t* code_line = blk_ptr + size_t(row) * attn::kKvqLine;
            uint8_t* scale_base = blk_ptr + size_t(kRowsPerPage + (row >> 3u)) * attn::kKvqLine +
                                  size_t(row & 7u) * 32u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                for (uint32_t g = 0u; g < 8u; ++g) {
                    const uint32_t off = c * 128u + g * 16u;
                    float amax = 0.0f;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        amax = std::max(amax, std::fabs(src_f32[size_t(r) * kWidth + off + k]));
                    }
                    const uint8_t sb = kvq_e4m3_scale_byte(amax);
                    const float sc = kvq_e4m3_byte_to_f32(sb);
                    scale_base[c * 8u + g] = sb;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float x = src_f32[size_t(r) * kWidth + off + k];
                        const uint8_t code = encode_e2m1(x, sc);
                        const uint32_t lane16 = g * 16u + k;
                        const uint32_t byte_idx = lane16 * 2u + (c >> 1u);
                        const uint32_t shift = (c & 1u) * 4u;
                        code_line[byte_idx] |= static_cast<uint8_t>(code << shift);
                        host_deq_bf16[size_t(r) * kWidth + off + k] = f32_to_bf16_rhne(e2m1_to_f32(code) * sc);
                    }
                }
            }
        }
        const double host_pack_us = std::chrono::duration<double, std::micro>(Clock::now() - hp0).count();
        const double host_pack_gbs = double(kOutBytes + kPackedBytes) / (std::max(0.01, host_pack_us) * 1000.0);
        std::printf("KV_FP4_HOST_PACK rows=%u pages=%u packed_bytes=%u out_bytes=%u host_pack_us=%.1f host_pack_gbs=%.2f\n",
                    kTotalRows, kPages, kPackedBytes, kOutBytes, host_pack_us, host_pack_gbs);

        const uint64_t va_src = base + 0 * kSlotStride;
        const uint64_t va_pos = base + 1 * kSlotStride;
        const uint64_t va_rsl = va_pos + align_up(pos.size() * 4u, 4096u);
        const uint64_t va_bt  = va_rsl + align_up(row_slots.size() * 4u, 4096u);
        const uint64_t va_upb = va_bt  + align_up(block_tables.size() * 4u, 4096u);
        const uint64_t va_usl = va_upb + align_up(u_pb.size() * 4u, 4096u);
        const uint64_t va_win = va_usl + align_up(u_sl.size() * 4u, 4096u);
        const uint64_t va_out = base + 2 * kSlotStride;
        const uint64_t va_pk_base = base + 3 * kSlotStride;
        const uint64_t va_card_pk = base + 4 * kSlotStride;

        if (!upload_bytes(card, va_src, src_bf16.data(), src_bf16.size() * 2u, err) ||
            !upload_bytes(card, va_pos, pos.data(), pos.size() * 4u, err) ||
            !upload_bytes(card, va_rsl, row_slots.data(), row_slots.size() * 4u, err) ||
            !upload_bytes(card, va_bt, block_tables.data(), block_tables.size() * 4u, err) ||
            !upload_bytes(card, va_upb, u_pb.data(), u_pb.size() * 4u, err) ||
            !upload_bytes(card, va_usl, u_sl.data(), u_sl.size() * 4u, err)) {
            std::fprintf(stderr, "KV UPLOAD FAIL: %s\n", err.c_str()); return 1;
        }

        std::vector<uint16_t> got_bf16(kTotalRows * kWidth, 0u);
        std::vector<uint8_t> got_pk(kPackedBytes, 0u);
        std::vector<uint8_t> zeros(kPackedBytes, 0u);
        const uint32_t kReps = 16u, kWarm = 5u, kIters = 25u;

        for (int ci = 0; ci < 3; ++ci) {
            const uint64_t pk_va = va_pk_base + kColorOff[ci];
            const uint64_t cpk_va = va_card_pk + kColorOff[ci];
            if (!upload_bytes(card, pk_va, host_packed.data(), kPackedBytes, err) ||
                !upload_bytes(card, cpk_va, zeros.data(), kPackedBytes, err)) {
                std::fprintf(stderr, "KV PK UPLOAD FAIL: %s\n", err.c_str()); return 1;
            }

            ge::ChainOpSpec op_g{};
            op_g.engine_group = ge::kScalGroupTpc;
            op_g.wait_before = ge::ChainBarrierMode::kNone;
            op_g.signal_after = true;
            op_g.tpc.kernel_text_hbm_va = k_kv_gather.text_va;
            op_g.tpc.small_vlm = k_kv_gather.small_vlm;
            op_g.tpc.code_hash = k_kv_gather.hash;
            op_g.tpc.tensors = {
                make_tpc_tensor_4d(pk_va, ge::kTpcDtUint8, attn::kKvqLine, kLines, 1u, kPages, false),
                make_tpc_tensor_4d(va_win, ge::kTpcDtBf16, kWidth, 16u, 1u, 1u, false),
                ge::make_tpc_tensor_2d(va_upb, ge::kTpcDtInt32, kTotalRows, 1u, false),
                ge::make_tpc_tensor_2d(va_usl, ge::kTpcDtInt32, kTotalRows, 1u, false),
                ge::make_tpc_tensor_2d(va_out, ge::kTpcDtBf16, kWidth, kTotalRows, false),
            };
            op_g.tpc.srfs = {kTotalRows, 0u};
            op_g.tpc.grid_size[0] = kTotalRows;
            op_g.tpc.box_size[0] = (kTotalRows + 23u) / 24u;

            ge::PreparedChain ch_g1, ch_gt;
            std::vector<ge::ChainOpSpec> ops_gt;
            for (uint32_t r = 0u; r < kReps; ++r) {
                ge::ChainOpSpec o = op_g;
                o.wait_before = (r > 0u) ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
                ops_gt.push_back(o);
            }
            if (!card.prepare_chain({op_g}, ch_g1, {}, &err) || !card.prepare_chain(ops_gt, ch_gt, {}, &err)) {
                std::fprintf(stderr, "KV GATHER PREP FAIL: %s\n", err.c_str()); return 1;
            }
            if (!card.launch_chain_sync(ch_g1, nullptr, &err, 5000.0) ||
                !download_bytes(card, got_bf16.data(), va_out, kOutBytes, err)) {
                std::fprintf(stderr, "KV GATHER RUN FAIL: %s\n", err.c_str()); return 1;
            }
            int bit_diff = 0;
            for (size_t i = 0; i < got_bf16.size(); ++i) {
                if (got_bf16[i] != host_deq_bf16[i]) ++bit_diff;
            }
            const ErrStats es = compute_err_stats(src_f32, got_bf16);
            std::vector<float> deq_ref_f32(host_deq_bf16.size());
            for (size_t i = 0; i < host_deq_bf16.size(); ++i) deq_ref_f32[i] = bf16_to_f32(host_deq_bf16[i]);
            const ErrStats es_rt = compute_err_stats(deq_ref_f32, got_bf16);
            double unp_us = 0.0;
            if (!bench_chain(card, ch_gt, kReps, kWarm, kIters, unp_us, err)) return 1;
            const double unp_gbs = double(kPackedBytes + kOutBytes) / (std::max(0.01, unp_us) * 1000.0);

            ge::ChainOpSpec op_w{};
            op_w.engine_group = ge::kScalGroupTpc;
            op_w.wait_before = ge::ChainBarrierMode::kNone;
            op_w.signal_after = true;
            op_w.tpc.kernel_text_hbm_va = k_kv_write.text_va;
            op_w.tpc.small_vlm = k_kv_write.small_vlm;
            op_w.tpc.code_hash = k_kv_write.hash;
            op_w.tpc.tensors = {
                ge::make_tpc_tensor_2d(va_src, ge::kTpcDtBf16, kWidth, kTotalRows, false),
                ge::make_tpc_tensor_2d(va_pos, ge::kTpcDtInt32, kTotalRows, 1u, false),
                ge::make_tpc_tensor_2d(va_rsl, ge::kTpcDtInt32, kTotalRows, 1u, false),
                ge::make_tpc_tensor_2d(va_bt, ge::kTpcDtInt32, kPages, kTotalRows, false),
                make_tpc_tensor_4d(cpk_va, ge::kTpcDtUint8, attn::kKvqLine, kLines, 1u, kPages, false),
            };
            op_w.tpc.srfs = {1u, 1u};
            op_w.tpc.grid_size[0] = 1u; op_w.tpc.grid_size[1] = kTotalRows;
            op_w.tpc.box_size[0] = 1u;  op_w.tpc.box_size[1] = (kTotalRows + 23u) / 24u;

            ge::PreparedChain ch_w1, ch_wt;
            std::vector<ge::ChainOpSpec> ops_wt;
            for (uint32_t r = 0u; r < kReps; ++r) {
                ge::ChainOpSpec o = op_w;
                o.wait_before = (r > 0u) ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
                ops_wt.push_back(o);
            }
            if (!card.prepare_chain({op_w}, ch_w1, {}, &err) || !card.prepare_chain(ops_wt, ch_wt, {}, &err)) {
                std::fprintf(stderr, "KV WRITE PREP FAIL: %s\n", err.c_str()); return 1;
            }
            if (!card.launch_chain_sync(ch_w1, nullptr, &err, 5000.0) ||
                !download_bytes(card, got_pk.data(), cpk_va, kPackedBytes, err)) {
                std::fprintf(stderr, "KV WRITE RUN FAIL: %s\n", err.c_str()); return 1;
            }
            int pk_diff = 0;
            for (size_t i = 0; i < got_pk.size(); ++i) {
                if (got_pk[i] != host_packed[i]) ++pk_diff;
            }
            double card_pack_us = 0.0;
            if (!bench_chain(card, ch_wt, kReps, kWarm, kIters, card_pack_us, err)) return 1;
            const double card_pack_gbs = double(kOutBytes + kPackedBytes) / (std::max(0.01, card_pack_us) * 1000.0);

            const bool ok = (bit_diff == 0) && (pk_diff == 0) && (es_rt.cosine >= 0.999999);
            if (!ok) ++total_fail;
            std::printf("KV_FP4_COLOR off_mib=%llu host_pack_us=%.1f card_pack_us=%.2f card_pack_gbs=%.1f card_unpack_us=%.2f card_unpack_gbs=%.1f max_abs_fp32=%.4f max_rel_ge1=%.4f cos_raw_fp32=%.6f cos_rt_ref=%.6f deq_bit_diff=%d pack_byte_diff=%d %s\n",
                        (unsigned long long)(kColorOff[ci] >> 20), host_pack_us,
                        card_pack_us, card_pack_gbs, unp_us, unp_gbs,
                        es.max_abs, es.max_rel_ge1, es.cosine, es_rt.cosine, bit_diff, pk_diff,
                        ok ? "PASS" : "FAIL");
            card.free_prepared_chain(ch_g1); card.free_prepared_chain(ch_gt);
            card.free_prepared_chain(ch_w1); card.free_prepared_chain(ch_wt);
        }
    }

    std::printf("=== DESK 7 PART B: MXFP4 WEIGHT PACK & UNPACK (mod=%u) ===\n", mod);
    {
        constexpr uint32_t kK = 4096u;
        constexpr uint32_t kN = 256u;
        constexpr uint32_t kTilesK = kK / 256u;
        constexpr uint32_t kKb = kK / 32u;
        constexpr uint32_t kWBytes = (kK / 2u) * kN;
        constexpr uint32_t kScBytes = kKb * kN;
        constexpr uint32_t kBf16Bytes = kK * kN * 2u;
        constexpr uint32_t kFp8Bytes = kK * kN;

        std::mt19937 rng(0xD7B002u);
        std::vector<uint8_t> raw_codes(size_t(kK) * kN);
        std::vector<uint8_t> scales(kScBytes);
        for (size_t i = 0; i < raw_codes.size(); ++i) raw_codes[i] = static_cast<uint8_t>(rng() & 15u);
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<uint8_t>(118u + (rng() % 18u));

        std::vector<uint8_t> packed_w(kWBytes, 0u);
        std::vector<uint16_t> ref_bf16_exact(size_t(kK) * kN, 0u);
        std::vector<uint16_t> ref_bf16_pos0(size_t(kK) * kN, 0u);
        const auto hp0 = Clock::now();
        for (uint32_t n = 0u; n < kN; ++n) {
            for (uint32_t k = 0u; k < kK; k += 2u) {
                const uint8_t c0 = raw_codes[size_t(n) * kK + k];
                const uint8_t c1 = raw_codes[size_t(n) * kK + k + 1u];
                packed_w[size_t(n) * (kK / 2u) + (k >> 1u)] = static_cast<uint8_t>(c0 | (c1 << 4u));
            }
        }
        const double host_pack_us = std::chrono::duration<double, std::micro>(Clock::now() - hp0).count();
        const double host_pack_gbs = double(kWBytes + kScBytes) / (std::max(0.01, host_pack_us) * 1000.0);

        std::vector<uint8_t> ref_cc(kN, 7u);
        std::vector<uint8_t> ref_fp8(size_t(kK) * kN, 0u);
        for (uint32_t n = 0u; n < kN; ++n) {
            uint8_t emax = 0u;
            for (uint32_t kb = 0u; kb < kKb; ++kb) {
                const uint8_t bs = scales[size_t(n) * kKb + kb];
                if (bs != 255u && bs > emax) emax = bs;
            }
            const uint8_t cc = static_cast<uint8_t>(std::max<int>(7, std::min<int>(254, int(emax) + 1)));
            ref_cc[n] = cc;
            for (uint32_t k = 0u; k < kK; ++k) {
                const uint8_t c = raw_codes[size_t(n) * kK + k];
                const uint8_t bs = scales[size_t(n) * kKb + (k >> 5u)];
                const float sc = std::ldexp(1.0f, int(bs) - 127);
                const float val = e2m1_to_f32(c) * sc;
                uint16_t bf = f32_to_bf16_rhne(val);
                if (c == 8u) bf = 0x8000u;
                ref_bf16_exact[size_t(n) * kK + k] = bf;
                ref_bf16_pos0[size_t(n) * kK + k] = (c == 8u) ? 0x0000u : bf;

                const int diff = int(cc) - int(bs);
                const float pot_sc = (diff >= 16) ? 0.0f : std::ldexp(1.0f, 6 - diff);
                ref_fp8[size_t(n) * kK + k] = f32_to_fp8_143_rhne_clip(e2m1_to_f32(c) * pot_sc);
            }
        }
        std::printf("MXFP4_HOST_PACK K=%u N=%u w_bytes=%u sc_bytes=%u host_pack_us=%.1f host_pack_gbs=%.2f\n",
                    kK, kN, kWBytes, kScBytes, host_pack_us, host_pack_gbs);

        const uint64_t va_w_base  = base + 5 * kSlotStride;
        const uint64_t va_sc_base = va_w_base + align_up(kWBytes, 4096u);
        const uint64_t va_bf_out  = base + 6 * kSlotStride;
        const uint64_t va_f8_out  = va_bf_out + align_up(kBf16Bytes, 4096u);
        const uint64_t va_cc      = va_f8_out + align_up(kFp8Bytes, 4096u);
        const uint64_t va_cs      = va_cc + align_up(kN, 4096u);

        std::vector<uint16_t> got_bf(size_t(kK) * kN, 0u);
        std::vector<uint8_t> got_f8(size_t(kK) * kN, 0u);
        std::vector<uint8_t> got_cc(kN, 0u);
        const uint32_t kReps = 20u, kWarm = 5u, kIters = 25u;

        for (int ci = 0; ci < 3; ++ci) {
            const uint64_t w_va  = va_w_base + kColorOff[ci];
            const uint64_t sc_va = va_sc_base + kColorOff[ci];
            if (!upload_bytes(card, w_va, packed_w.data(), kWBytes, err) ||
                !upload_bytes(card, sc_va, scales.data(), kScBytes, err)) return 1;

            {
                ge::ChainOpSpec op{};
                op.engine_group = ge::kScalGroupTpc;
                op.wait_before = ge::ChainBarrierMode::kNone;
                op.signal_after = true;
                op.tpc.kernel_text_hbm_va = k_fp4_exp.text_va;
                op.tpc.small_vlm = k_fp4_exp.small_vlm;
                op.tpc.code_hash = k_fp4_exp.hash;
                op.tpc.tensors = {
                    ge::make_tpc_tensor_2d(w_va, ge::kTpcDtUint8, kK / 2u, kN, false),
                    ge::make_tpc_tensor_2d(sc_va, ge::kTpcDtUint8, kKb, kN, false),
                    ge::make_tpc_tensor_2d(va_bf_out, ge::kTpcDtBf16, kK, kN, false),
                };
                op.tpc.grid_size[0] = kK / 256u; op.tpc.grid_size[1] = kN / 32u;
                op.tpc.box_size[0] = 1u;         op.tpc.box_size[1] = 1u;
                ge::PreparedChain ch1, cht;
                std::vector<ge::ChainOpSpec> ops;
                for (uint32_t r = 0u; r < kReps; ++r) {
                    ge::ChainOpSpec o = op;
                    o.wait_before = (r > 0u) ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
                    ops.push_back(o);
                }
                if (!card.prepare_chain({op}, ch1, {}, &err) || !card.prepare_chain(ops, cht, {}, &err)) return 1;
                if (!card.launch_chain_sync(ch1, nullptr, &err, 5000.0) ||
                    !download_bytes(card, got_bf.data(), va_bf_out, kBf16Bytes, err)) return 1;
                int mm = 0;
                for (size_t i = 0; i < got_bf.size(); ++i) if (got_bf[i] != ref_bf16_exact[i]) ++mm;
                double us = 0.0;
                if (!bench_chain(card, cht, kReps, kWarm, kIters, us, err)) return 1;
                const double gbs = double(kWBytes + kScBytes + kBf16Bytes) / (std::max(0.01, us) * 1000.0);
                if (mm != 0) ++total_fail;
                std::printf("MXFP4_FP4B32_BF16 off_mib=%llu host_pack_us=%.1f card_us=%.2f card_gbs=%.1f exact_bit_mismatches=%d %s\n",
                            (unsigned long long)(kColorOff[ci] >> 20), host_pack_us, us, gbs, mm, mm == 0 ? "PASS" : "FAIL");
                card.free_prepared_chain(ch1); card.free_prepared_chain(cht);
            }

            {
                const float gsc = 1.0f;
                uint32_t gsc_u = 0;
                std::memcpy(&gsc_u, &gsc, sizeof(gsc_u));
                ge::ChainOpSpec op{};
                op.engine_group = ge::kScalGroupTpc;
                op.wait_before = ge::ChainBarrierMode::kNone;
                op.signal_after = true;
                op.tpc.kernel_text_hbm_va = k_mxfp4_bf16.text_va;
                op.tpc.small_vlm = k_mxfp4_bf16.small_vlm;
                op.tpc.code_hash = k_mxfp4_bf16.hash;
                op.tpc.tensors = {
                    ge::make_tpc_tensor_2d(w_va, ge::kTpcDtUint8, kK / 2u, kN, false),
                    ge::make_tpc_tensor_2d(sc_va, ge::kTpcDtUint8, kKb, kN, false),
                    ge::make_tpc_tensor_2d(va_bf_out, ge::kTpcDtBf16, kK, kN, false),
                };
                op.tpc.srfs = {kTilesK, kN, 0u, gsc_u};
                op.tpc.grid_size[0] = kTilesK; op.tpc.grid_size[1] = kN;
                op.tpc.box_size[0] = kTilesK;  op.tpc.box_size[1] = (kN + 23u) / 24u;
                ge::PreparedChain ch1, cht;
                std::vector<ge::ChainOpSpec> ops;
                for (uint32_t r = 0u; r < kReps; ++r) {
                    ge::ChainOpSpec o = op;
                    o.wait_before = (r > 0u) ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
                    ops.push_back(o);
                }
                if (!card.prepare_chain({op}, ch1, {}, &err) || !card.prepare_chain(ops, cht, {}, &err)) return 1;
                if (!card.launch_chain_sync(ch1, nullptr, &err, 5000.0) ||
                    !download_bytes(card, got_bf.data(), va_bf_out, kBf16Bytes, err)) return 1;
                int mm_exact = 0, mm_pos0 = 0;
                for (size_t i = 0; i < got_bf.size(); ++i) {
                    if (got_bf[i] != ref_bf16_exact[i]) ++mm_exact;
                    if (got_bf[i] != ref_bf16_pos0[i]) ++mm_pos0;
                }
                double us = 0.0;
                if (!bench_chain(card, cht, kReps, kWarm, kIters, us, err)) return 1;
                const double gbs = double(kWBytes + kScBytes + kBf16Bytes) / (std::max(0.01, us) * 1000.0);
                if (mm_pos0 != 0) ++total_fail;
                std::printf("MXFP4_SRAM_BF16 off_mib=%llu host_pack_us=%.1f card_us=%.2f card_gbs=%.1f mismatches_pos0=%d neg0_sign_diffs=%d %s\n",
                            (unsigned long long)(kColorOff[ci] >> 20), host_pack_us, us, gbs, mm_pos0, mm_exact - mm_pos0, mm_pos0 == 0 ? "PASS" : "FAIL");
                card.free_prepared_chain(ch1); card.free_prepared_chain(cht);
            }

            {
                auto make_f8_op = [&](uint32_t mode) {
                    ge::ChainOpSpec op{};
                    op.engine_group = ge::kScalGroupTpc;
                    op.wait_before = ge::ChainBarrierMode::kNone;
                    op.signal_after = true;
                    op.tpc.kernel_text_hbm_va = k_mxfp4_f8.text_va;
                    op.tpc.small_vlm = k_mxfp4_f8.small_vlm;
                    op.tpc.code_hash = k_mxfp4_f8.hash;
                    op.tpc.tensors = {
                        ge::make_tpc_tensor_2d(w_va, ge::kTpcDtUint8, kK / 2u, kN, false),
                        make_tpc_tensor_3d(sc_va, ge::kTpcDtUint8, kKb, kN, 1u, false),
                        ge::make_tpc_tensor_2d(va_f8_out, ge::kTpcDtFp8_143, kK, kN, false),
                        ge::make_tpc_tensor_2d(va_cc, ge::kTpcDtUint8, kN, 1u, false),
                        ge::make_tpc_tensor_2d(va_cs, ge::kTpcDtFp32, kN, 1u, false),
                        ge::make_tpc_tensor_2d(w_va, ge::kTpcDtUint8, kK / 2u, kN, false),
                        make_tpc_tensor_3d(sc_va, ge::kTpcDtUint8, kKb, kN, 1u, false),
                        ge::make_tpc_tensor_2d(va_f8_out, ge::kTpcDtFp8_143, kK, kN, false),
                        ge::make_tpc_tensor_2d(va_cc, ge::kTpcDtUint8, kN, 1u, false),
                    };
                    op.tpc.srfs = {kTilesK, kN, mode};
                    if (mode == 0u) {
                        op.tpc.grid_size[0] = kN; op.tpc.grid_size[1] = 1u;
                        op.tpc.box_size[0] = (kN + 23u) / 24u; op.tpc.box_size[1] = 1u;
                    } else {
                        op.tpc.grid_size[0] = kTilesK; op.tpc.grid_size[1] = kN;
                        op.tpc.box_size[0] = kTilesK; op.tpc.box_size[1] = (kN + 23u) / 24u;
                    }
                    return op;
                };
                ge::ChainOpSpec op_cs = make_f8_op(0u);
                ge::ChainOpSpec op_u1 = make_f8_op(1u);
                op_u1.wait_before = ge::ChainBarrierMode::kWaitAll;
                ge::PreparedChain ch_init, ch_t;
                std::vector<ge::ChainOpSpec> ops_t;
                for (uint32_t r = 0u; r < kReps; ++r) {
                    ge::ChainOpSpec o = make_f8_op(1u);
                    o.wait_before = (r > 0u) ? ge::ChainBarrierMode::kWaitAll : ge::ChainBarrierMode::kNone;
                    ops_t.push_back(o);
                }
                if (!card.prepare_chain({op_cs, op_u1}, ch_init, {}, &err) ||
                    !card.prepare_chain(ops_t, ch_t, {}, &err)) return 1;
                if (!card.launch_chain_sync(ch_init, nullptr, &err, 5000.0) ||
                    !download_bytes(card, got_cc.data(), va_cc, kN, err) ||
                    !download_bytes(card, got_f8.data(), va_f8_out, kFp8Bytes, err)) return 1;
                int cc_mm = 0, f8_mm = 0, f8_neg0 = 0;
                for (size_t i = 0; i < kN; ++i) if (got_cc[i] != ref_cc[i]) ++cc_mm;
                for (size_t i = 0; i < got_f8.size(); ++i) {
                    if (got_f8[i] != ref_fp8[i]) {
                        if (got_f8[i] == 0x00u && ref_fp8[i] == 0x80u) { ++f8_neg0; }
                        else {
                            if (f8_mm < 5) {
                                const size_t n_i = i / kK, k_i = i % kK;
                                const uint8_t c_i = raw_codes[i];
                                const uint8_t bs_i = scales[n_i * kKb + (k_i >> 5u)];
                                std::printf("  FP8_DIFF[%zu] n=%zu k=%zu code=%u bs=%u cc=%u diff=%d got=0x%02x ref=0x%02x\n",
                                            i, n_i, k_i, c_i, bs_i, ref_cc[n_i], int(ref_cc[n_i]) - int(bs_i), got_f8[i], ref_fp8[i]);
                            }
                            ++f8_mm;
                        }
                    }
                }
                double us = 0.0;
                if (!bench_chain(card, ch_t, kReps, kWarm, kIters, us, err)) return 1;
                const double gbs = double(kWBytes + kScBytes + kFp8Bytes) / (std::max(0.01, us) * 1000.0);
                const bool ok = (cc_mm == 0) && (f8_mm == 0);
                if (!ok) ++total_fail;
                std::printf("MXFP4_SRAM_FP8 off_mib=%llu host_pack_us=%.1f card_us=%.2f card_gbs=%.1f cc_mismatches=%d fp8_mismatches=%d fp8_neg0_diffs=%d %s\n",
                            (unsigned long long)(kColorOff[ci] >> 20), host_pack_us, us, gbs, cc_mm, f8_mm, f8_neg0, ok ? "PASS" : "FAIL");
                card.free_prepared_chain(ch_init); card.free_prepared_chain(ch_t);
            }
        }
    }

    card.free_hbm(arena);
    card.close();
    if (total_fail == 0) {
        std::printf("DESK7_PACK_KV_CARD_GATE2 PASS\n");
        return 0;
    }
    std::printf("DESK7_PACK_KV_CARD_GATE2 FAIL count=%d\n", total_fail);
    return 1;
}
