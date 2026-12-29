// SPDX-License-Identifier: Apache-2.0
#pragma once
// Where the direct decode step keeps its rows and tiles in SRAM: attention and FFN head, then the routed experts' slots.

#include "banz/core/chain/sram_arena.hpp"
#include "banz/core/direct/dims.hpp"
#include <string>
#include <utility>
#include <vector>

namespace banz::core::direct {

using ::banz::core::SramArenaBuilder;
using ::banz::core::SramRegion;

// Attention + FFN-Prep scratch SRAM layout for row bucket R (fits comfortably within <= 47 MiB;
// ~1.5 MiB at R=6, ~23.1 MiB at R=96).
struct DirectDecodeAttnSramLayout {
    uint64_t base          = 0ULL;
    uint64_t total_bytes   = 0ULL;
    uint32_t rows          = 0u;

    uint64_t x_norm        = 0ULL; // [R, H] BF16
    uint64_t x_fp8         = 0ULL; // [R, H] FP8_143
    uint64_t x_scale       = 0ULL; // [R, 64] FP32
    uint64_t qa_kv_raw     = 0ULL; // [R, 1792] BF16
    uint64_t qr_fp8        = 0ULL; // [R, 1280] FP8_143
    uint64_t qr_s          = 0ULL; // [R] FP32
    uint64_t q_raw         = 0ULL; // [R, 8192 + 1024] BF16
    uint64_t q_all         = 0ULL; // [R, 16, 512] BF16
    uint64_t idx_q         = 0ULL; // [R, 1024] BF16
    uint64_t comp_x_f32    = 0ULL; // [R, H] FP32
    uint64_t comp_kv_f32   = 0ULL; // [R, 512] FP32
    uint64_t comp_sc_f32   = 0ULL; // [R, 512] FP32
    uint64_t comp_lat_bf16 = 0ULL; // [R, 512] BF16
    uint64_t comp_valid    = 0ULL; // [R] I32
    uint64_t idx_k_raw     = 0ULL; // [R, 128] BF16
    uint64_t idx_k_norm    = 0ULL; // [R, 128] BF16
    uint64_t mla_s         = 0ULL; // [R * 16, 256] BF16
    uint64_t mla_s1        = 0ULL; // [R * 16, 512] BF16
    uint64_t mla_p         = 0ULL; // [R * 16, 256] BF16
    uint64_t mla_p1        = 0ULL; // [R * 16, 512] BF16
    uint64_t mla_pv        = 0ULL; // [R * 16, 512] FP32
    uint64_t mla_o_acc     = 0ULL; // [R * 16, 512] FP32
    uint64_t mla_m         = 0ULL; // [R * 16] FP32
    uint64_t mla_l         = 0ULL; // [R * 16] FP32
    uint64_t mla_alpha     = 0ULL; // [R * 16] FP32
    uint64_t o_g_fp8[2]    = {0ULL, 0ULL}; // Contiguous 3D [4096, 2, R] (o_g_fp8[0] base, [1] +4096*R)
    uint64_t o_row_scale   = 0ULL;         // [align_up_64(R), 2] FP32 (per-(row, group) scale for o_a)
    uint64_t woa_raw[2]    = {0ULL, 0ULL}; // Contiguous [2048, R] BF16 (woa_raw[0] base, [1] +1024*R)
    uint64_t wob_fp8       = 0ULL; // [R, 2048] FP8_143
    uint64_t wob_s         = 0ULL; // [R] FP32
    uint64_t attn_raw      = 0ULL; // [R, H] BF16

    // FFN-Prep staging buffers (kept disjoint in same arena; <= 2.2 MiB at R=96).
    uint64_t router_logits = 0ULL; // [R, 384] FP32
    uint64_t se_gu_raw     = 0ULL; // [R, 2 * shared_inter] BF16
    uint64_t se_hq         = 0ULL; // [R, shared_inter] FP8_143
    uint64_t se_hs         = 0ULL; // [R] FP32
    uint64_t se_out_raw    = 0ULL; // [R, H] BF16
    uint64_t ffn_x_q32     = 0ULL; // [R, H] BF16 `ffn_in_q8` rows of the inline Vector-MoE (0 unless asked for)

    std::vector<SramRegion> regions;

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t rows,
                      const Dims& d,
                      DirectDecodeAttnSramLayout& out,
                      std::string* err = nullptr,
                      bool with_ffn_x_q32 = false) {
        if (sram_total_bytes <= kDirectDecodeSramReservedBottom) {
            if (err != nullptr) *err = "SRAM window too small for bottom guard";
            return false;
        }
        const uint64_t usable_base = sram_base + kDirectDecodeSramReservedBottom;
        const uint64_t budget      = std::min<uint64_t>(
            sram_total_bytes - kDirectDecodeSramReservedBottom, kDirectDecodeMaxSramBytes);
        SramArenaBuilder ab(usable_base, budget);
        const uint64_t R  = static_cast<uint64_t>(rows);
        const uint64_t qR = R * static_cast<uint64_t>(d.num_local_heads);

        DirectDecodeAttnSramLayout s{};
        s.base          = ab.base();
        s.rows          = rows;
        s.x_norm        = ab.alloc("x_norm", R * d.hidden_size * 2ULL);
        s.x_fp8         = ab.alloc("x_fp8", R * d.hidden_size * 1ULL);
        s.x_scale       = ab.alloc("x_scale", R * 64ULL * 4ULL);
        s.qa_kv_raw     = ab.alloc("qa_kv_raw", R * d.qa_kv_dim * 2ULL);
        s.qr_fp8        = ab.alloc("qr_fp8", R * d.q_lora_rank * 1ULL);
        s.qr_s          = ab.alloc("qr_s", R * 4ULL);
        s.q_raw         = ab.alloc("q_raw", R * (d.qb_dim + d.idx_q_dim) * 2ULL);
        s.q_all         = ab.alloc("q_all", qR * d.head_dim * 2ULL);
        s.idx_q         = ab.alloc("idx_q", R * d.idx_q_dim * 2ULL);
        s.comp_x_f32    = ab.alloc("comp_x_f32", R * d.hidden_size * 4ULL);
        s.comp_kv_f32   = ab.alloc("comp_kv_f32", R * d.kv_lora_rank * 4ULL);
        s.comp_sc_f32   = ab.alloc("comp_sc_f32", R * d.kv_lora_rank * 4ULL);
        s.comp_lat_bf16 = ab.alloc("comp_lat_bf16", R * d.kv_lora_rank * 2ULL);
        s.comp_valid    = ab.alloc("comp_valid", R * 4ULL);
        s.idx_k_raw     = ab.alloc("idx_k_raw", R * d.idx_head_dim * 2ULL);
        s.idx_k_norm    = ab.alloc("idx_k_norm", R * d.idx_head_dim * 2ULL);
        s.mla_s         = ab.alloc("mla_s", qR * d.window_buf_cap * 2ULL);
        s.mla_s1        = ab.alloc("mla_s1", qR * d.comp_tile_w * 2ULL);
        s.mla_p         = ab.alloc("mla_p", qR * d.window_buf_cap * 2ULL);
        s.mla_p1        = ab.alloc("mla_p1", qR * d.comp_tile_w * 2ULL);
        s.mla_pv        = ab.alloc("mla_pv", qR * d.head_dim * 4ULL);
        s.mla_o_acc     = ab.alloc("mla_o_acc", qR * d.head_dim * 4ULL);
        s.mla_m         = ab.alloc("mla_m", qR * 4ULL);
        s.mla_l         = ab.alloc("mla_l", qR * 4ULL);
        s.mla_alpha     = ab.alloc("mla_alpha", qR * 4ULL);
        const uint64_t o_f8_bytes = R * d.o_group_in * d.o_local_groups * 1ULL;
        s.o_g_fp8[0]    = ab.alloc("o_g_fp8_all", o_f8_bytes);
        s.o_g_fp8[1]    = s.o_g_fp8[0] + R * d.o_group_in * 1ULL;
        s.o_row_scale   = ab.alloc("o_row_scale", static_cast<uint64_t>(dd_align_up_64(rows)) * d.o_local_groups * 4ULL);
        s.woa_raw[0]    = ab.alloc("woa_raw_all", R * d.wob_in * 2ULL);
        s.woa_raw[1]    = s.woa_raw[0] + R * d.o_lora_rank * 2ULL;
        s.wob_fp8       = ab.alloc("wob_fp8", R * d.wob_in * 1ULL);
        s.wob_s         = ab.alloc("wob_s", R * 4ULL);
        s.attn_raw      = ab.alloc("attn_raw", R * d.hidden_size * 2ULL);
        s.router_logits = ab.alloc("router_logits", R * d.num_routed_experts * 4ULL);
        const uint64_t sh_i = static_cast<uint64_t>(d.shared_inter);
        s.se_gu_raw     = ab.alloc("se_gu_raw", R * (2ULL * sh_i) * 2ULL);
        s.se_hq         = ab.alloc("se_hq", R * sh_i * 1ULL);
        s.se_hs         = ab.alloc("se_hs", R * 4ULL);
        s.se_out_raw    = ab.alloc("se_out_raw", R * d.hidden_size * 2ULL);
        // Allocated last and only for the buckets that run the inline Vector-MoE: every other bucket keeps
        // the layout (and the SRAM budget) it had.
        if (with_ffn_x_q32) s.ffn_x_q32 = ab.alloc("ffn_x_q32", R * d.hidden_size * 2ULL);

        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

// 4-Slot 45 MiB SRAM Layout for 3-OP RMW-MoE (time-multiplexed after Attention + FFN-Prep):
//   - rmw_slot[0..1] : 22.50 MiB strictly contiguous w13 `[2*I, H]` FP8 bank
//   - rmw_slot[2..3] : 22.50 MiB double-buffered w2 `[I, H]` FP8 banks (bank 0 & bank 1)
//   - Double-buffered activation tiles for cap_max <= 32: 1.64 MiB
//   - Grand total = 46.64 MiB (48,907,264 B) <= 47.00 MiB (49,283,072 B)!
struct DirectDecodeRmwSramLayout {
    uint64_t base        = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint32_t cap_max     = kDirectDecodeCapLarge;

    uint64_t rmw_slot[4] = {0ULL, 0ULL, 0ULL, 0ULL}; // [0..1] contiguous w13, [2..3] double-buf w2
    uint64_t x_tile[2]   = {0ULL, 0ULL};             // [cap_max, H] FP8_143
    uint64_t xs_tile[2]  = {0ULL, 0ULL};             // [cap_max] FP32
    uint64_t hq_tile[2]  = {0ULL, 0ULL};             // [cap_max, I] FP8_143
    uint64_t hs_tile[2]  = {0ULL, 0ULL};             // [cap_max] FP32
    uint64_t gu_raw[2]   = {0ULL, 0ULL};             // [cap_max, 2*I] BF16
    uint64_t out_raw[2]  = {0ULL, 0ULL};             // [cap_max, H] BF16

    std::vector<SramRegion> regions;

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t cap_max,
                      const Dims& d,
                      DirectDecodeRmwSramLayout& out,
                      std::string* err = nullptr) {
        if (sram_total_bytes <= kDirectDecodeSramReservedBottom) {
            if (err != nullptr) *err = "SRAM window too small for RMW-MoE bottom guard";
            return false;
        }
        const uint64_t usable_base = sram_base + kDirectDecodeSramReservedBottom;
        const uint64_t budget      = std::min<uint64_t>(
            sram_total_bytes - kDirectDecodeSramReservedBottom, kDirectDecodeMaxSramBytes);
        SramArenaBuilder ab(usable_base, budget);
        const uint64_t slot_bytes = d.rmw_matrix_bytes(); // 2304 * 5120 = 11,796,480 B (11.25 MiB); 576 * 5120 TP4
        const uint64_t C          = static_cast<uint64_t>(cap_max);
        const uint64_t I          = d.rank_moe_inter();

        DirectDecodeRmwSramLayout s{};
        s.base        = ab.base();
        s.cap_max     = cap_max;
        s.rmw_slot[0] = ab.alloc("rmw_slot0_w1", slot_bytes);
        s.rmw_slot[1] = ab.alloc("rmw_slot1_w3", slot_bytes);
        s.rmw_slot[2] = ab.alloc("rmw_slot2_w2_b0", slot_bytes);
        s.rmw_slot[3] = ab.alloc("rmw_slot3_w2_b1", slot_bytes);
        if (s.rmw_slot[1] != s.rmw_slot[0] + slot_bytes) {
            if (err != nullptr) *err = "RMW-MoE rmw_slot[0..1] must be strictly contiguous for w13";
            return false;
        }
        s.x_tile[0]   = ab.alloc("x_tile_0", C * d.hidden_size * 1ULL);
        s.x_tile[1]   = ab.alloc("x_tile_1", C * d.hidden_size * 1ULL);
        s.xs_tile[0]  = ab.alloc("xs_tile_0", C * 4ULL);
        s.xs_tile[1]  = ab.alloc("xs_tile_1", C * 4ULL);
        s.hq_tile[0]  = ab.alloc("hq_tile_0", C * I * 1ULL);
        s.hq_tile[1]  = ab.alloc("hq_tile_1", C * I * 1ULL);
        s.hs_tile[0]  = ab.alloc("hs_tile_0", C * 4ULL);
        s.hs_tile[1]  = ab.alloc("hs_tile_1", C * 4ULL);
        s.gu_raw[0]   = ab.alloc("gu_raw_0", C * (2ULL * I) * 2ULL);
        s.gu_raw[1]   = ab.alloc("gu_raw_1", C * (2ULL * I) * 2ULL);
        s.out_raw[0]  = ab.alloc("out_raw_0", C * d.hidden_size * 2ULL);
        s.out_raw[1]  = ab.alloc("out_raw_1", C * d.hidden_size * 2ULL);

        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

} // namespace banz::core::direct
