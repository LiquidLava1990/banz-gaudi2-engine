// SPDX-License-Identifier: Apache-2.0
// Where a layer's rows of a chat slot sit (banz/core/session/chat_places.hpp): addresses equal to dsv41_views.cpp for every
// slot, writes into one slot leave its neighbours alone, and rows or slots out of bounds have no address.
#include "banz/core/session/chat_places.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failed;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

using banz::core::session::LayerKvTarget;

void test_multislot_kv_stride_parity_and_bounds() {
    constexpr uint32_t kSlots       = 8u;
    constexpr uint32_t kKvRow       = 512u;
    constexpr uint32_t kIdxDim      = 128u;
    constexpr uint32_t kRing        = 2176u;
    constexpr uint32_t kBlockToks   = 128u;
    constexpr uint32_t kRatio       = 2u;
    constexpr uint32_t kBlkRows     = kBlockToks / kRatio; // 64
    constexpr uint32_t kCompBlocks   = 64u;     // 4096 compressed rows -> 8192 tokens
    constexpr uint32_t kPoolRowsSlot = 16384u;  // Multiple of 128 & 64

    // Verify per_slot_pool_rows reverses dw::page_slots scaling (`slots * r.pool.rows -> r.pool.rows`).
    CHECK(LayerKvTarget::per_slot_pool_rows(kPoolRowsSlot * kSlots, kSlots) == kPoolRowsSlot,
          "per_slot_pool_rows normalizes page_slots-scaled pool_rows");
    CHECK(LayerKvTarget::per_slot_pool_rows(kPoolRowsSlot, 1u) == kPoolRowsSlot,
          "per_slot_pool_rows preserves single-slot pool_rows");

    // Backing host buffers representing multi-slot HBM slabs with canary sentinel 0xBEEF.
    constexpr uint32_t kTestSlots   = 5u;
    constexpr uint32_t kSmallPoolR  = 512u; // 256 ring rows + 4 compressed blocks (256 rows) per slot
    constexpr uint32_t kSmallRing   = 256u;
    constexpr uint32_t kSmallKvRow  = 16u;
    constexpr uint32_t kSmallIdxDim = 8u;
    constexpr uint32_t kSmallIdxBlk = 4u;   // 4 * 64 = 256 compressed index key rows per slot
    constexpr uint32_t kSmallTailR  = 36u;

    std::vector<uint16_t> pool_mem(size_t(kTestSlots) * kSmallPoolR * kSmallKvRow, 0xBEEFu);
    std::vector<uint16_t> idx_mem(size_t(kTestSlots) * kSmallIdxBlk * kBlkRows * kSmallIdxDim, 0xBEEFu);
    std::vector<float>    ks_mem(size_t(kTestSlots) * kSmallTailR * kSmallKvRow, -99.0f);
    std::vector<float>    ss_mem(size_t(kTestSlots) * kSmallTailR * kSmallKvRow, -88.0f);

    LayerKvTarget kv{};
    kv.layer               = 8;
    kv.kv_source           = 8;
    kv.kv_row              = kSmallKvRow;
    kv.window              = 128u;
    kv.ring                = kSmallRing;
    kv.ratio               = kRatio;
    kv.read_ratio          = kRatio;
    kv.pool_rows_per_slot  = kSmallPoolR;
    kv.kv_block_tokens     = kBlockToks;
    kv.pool_va             = reinterpret_cast<uint64_t>(pool_mem.data());
    kv.cache_va            = kv.pool_va; // Ring at row 0 of each slot
    kv.write_block_table   = {4, 5, 6, 7}; // Compressed blocks at rows [256..512) of slot 0
    kv.idx_head_dim        = kSmallIdxDim;
    kv.idx_blocks_per_slot = kSmallIdxBlk;
    kv.idx_keys_va         = reinterpret_cast<uint64_t>(idx_mem.data());
    kv.idx_key_source      = 8;
    kv.idx_ratio           = kRatio;
    kv.tail_ring           = kSmallTailR;
    kv.kv_state_va         = reinterpret_cast<uint64_t>(ks_mem.data());
    kv.score_state_va      = reinterpret_cast<uint64_t>(ss_mem.data());
    kv.max_slots           = kTestSlots;

    // 2a. Exact address formula parity vs dsv41_views.cpp for every slot_id in [0 .. kTestSlots - 1].
    for (uint32_t sl = 0u; sl < kTestSlots; ++sl) {
        const uint64_t slot_pool_off = uint64_t(sl) * kSmallPoolR * kSmallKvRow * 2ULL;
        CHECK(kv.slot_pool_base_va(sl) == kv.pool_va + slot_pool_off, "slot_pool_base_va matches slot stride");
        for (uint32_t pos : {0u, 127u, 255u, 511u, 1023u}) {
            const uint64_t exp_win = kv.cache_va + slot_pool_off + uint64_t(pos % kSmallRing) * kSmallKvRow * 2ULL;
            CHECK(kv.window_ring_row_va(sl, pos) == exp_win, "window_ring_row_va matches dsv41_views::ring_view");
        }
        for (uint32_t ci : {0u, 63u, 64u, 191u, 255u}) {
            const uint32_t lb     = ci / kBlkRows;
            const uint32_t in_blk = ci % kBlkRows;
            const uint64_t pblk   = uint64_t(kv.write_block_table[lb]) + uint64_t(sl) * (kSmallPoolR / kBlkRows);
            const uint64_t exp_c  = kv.pool_va + (pblk * kBlkRows + in_blk) * kSmallKvRow * 2ULL;
            CHECK(kv.compressed_kv_row_va(sl, ci) == exp_c, "compressed_kv_row_va matches dsv41_views::slot_table");

            const uint64_t idx_slot_rows = uint64_t(kSmallIdxBlk) * kBlkRows;
            const uint64_t exp_i         = kv.idx_keys_va + (uint64_t(sl) * idx_slot_rows + ci) * kSmallIdxDim * 2ULL;
            CHECK(kv.index_key_row_va(sl, ci) == exp_i, "index_key_row_va matches dsv41_views::key_slot_table");
        }
        const uint64_t tail_off = uint64_t(sl) * kSmallTailR * kSmallKvRow * sizeof(float);
        CHECK(kv.kv_state_slot_va(sl) == kv.kv_state_va + tail_off, "kv_state_slot_va matches provide_tails");
        CHECK(kv.score_state_slot_va(sl) == kv.score_state_va + tail_off, "score_state_slot_va matches provide_tails");
    }

    // 2b. Write exclusively into slot_id = 3 and verify ZERO corruption of canary bytes in slots 0, 1, 2, 4!
    constexpr uint32_t kTargetSlot = 3u;
    for (uint32_t p = 0u; p < kSmallRing; ++p) {
        auto* dst = reinterpret_cast<uint16_t*>(kv.window_ring_row_va(kTargetSlot, p));
        for (uint32_t j = 0u; j < kSmallKvRow; ++j) dst[j] = static_cast<uint16_t>(0x3000u + p);
    }
    for (uint32_t ci = 0u; ci < kSmallIdxBlk * kBlkRows; ++ci) {
        auto* c_dst = reinterpret_cast<uint16_t*>(kv.compressed_kv_row_va(kTargetSlot, ci));
        for (uint32_t j = 0u; j < kSmallKvRow; ++j) c_dst[j] = static_cast<uint16_t>(0x4000u + ci);
        auto* i_dst = reinterpret_cast<uint16_t*>(kv.index_key_row_va(kTargetSlot, ci));
        for (uint32_t j = 0u; j < kSmallIdxDim; ++j) i_dst[j] = static_cast<uint16_t>(0x5000u + ci);
    }
    auto* ks3 = reinterpret_cast<float*>(kv.kv_state_slot_va(kTargetSlot));
    auto* ss3 = reinterpret_cast<float*>(kv.score_state_slot_va(kTargetSlot));
    for (uint32_t i = 0u; i < kSmallTailR * kSmallKvRow; ++i) {
        ks3[i] = 3.25f;
        ss3[i] = 3.75f;
    }

    for (uint32_t sl = 0u; sl < kTestSlots; ++sl) {
        if (sl == kTargetSlot) continue;
        const size_t p_beg = size_t(sl) * kSmallPoolR * kSmallKvRow;
        for (size_t i = 0u; i < size_t(kSmallPoolR) * kSmallKvRow; ++i) {
            CHECK(pool_mem[p_beg + i] == 0xBEEFu, "neighboring KV/window slot must remain 100% untouched");
        }
        const size_t i_beg = size_t(sl) * kSmallIdxBlk * kBlkRows * kSmallIdxDim;
        for (size_t i = 0u; i < size_t(kSmallIdxBlk) * kBlkRows * kSmallIdxDim; ++i) {
            CHECK(idx_mem[i_beg + i] == 0xBEEFu, "neighboring index-key slot must remain 100% untouched");
        }
        const size_t t_beg = size_t(sl) * kSmallTailR * kSmallKvRow;
        for (size_t i = 0u; i < size_t(kSmallTailR) * kSmallKvRow; ++i) {
            CHECK(ks_mem[t_beg + i] == -99.0f && ss_mem[t_beg + i] == -88.0f,
                  "neighboring compressor tail slot must remain 100% untouched");
        }
    }

    // 2c. Fail-closed bounds checks (preventing cross-slot overflow and slot-0 aliasing!).
    CHECK(kv.index_key_row_va(0u, kSmallIdxBlk * kBlkRows) == 0ULL,
          "comp_idx == slot_rows must fail closed instead of overflowing into slot 1");
    CHECK(kv.window_ring_row_va(kTestSlots, 0u) == 0ULL, "slot_id >= max_slots must fail closed (window)");
    CHECK(kv.compressed_kv_row_va(kTestSlots, 0u) == 0ULL, "slot_id >= max_slots must fail closed (compressed KV)");
    CHECK(kv.index_key_row_va(kTestSlots, 0u) == 0ULL, "slot_id >= max_slots must fail closed (index keys)");
    CHECK(kv.kv_state_slot_va(kTestSlots) == 0ULL && kv.score_state_slot_va(kTestSlots) == 0ULL,
          "slot_id >= max_slots must fail closed (compressor tails)");

    LayerKvTarget bad_stride = kv;
    bad_stride.pool_rows_per_slot = 0u;
    CHECK(bad_stride.window_ring_row_va(1u, 0u) == 0ULL, "slot_id > 0 with pool_rows_per_slot == 0 must fail closed");
    CHECK(bad_stride.compressed_kv_row_va(1u, 0u) == 0ULL, "slot_id > 0 with pool_rows_per_slot == 0 must fail closed");
    CHECK(bad_stride.slot_pool_base_va(1u) == 0ULL, "slot_pool_base_va with pool_rows_per_slot == 0 must fail closed");

    bad_stride.pool_rows_per_slot = kSmallPoolR + 17u; // Not a multiple of block_rows=64
    CHECK(bad_stride.compressed_kv_row_va(1u, 0u) == 0ULL,
          "misaligned pool_rows_per_slot % block_rows != 0 must fail closed for slot_id > 0");

    bad_stride = kv;
    bad_stride.tail_ring = 0u;
    CHECK(bad_stride.kv_state_slot_va(1u) == 0ULL && bad_stride.score_state_slot_va(1u) == 0ULL,
          "slot_id > 0 with tail_ring == 0 must fail closed instead of aliasing slot 0");

    // 2d. Non-KV-source indexer layer (L24..L36) inheriting L20 (ratio=1) via idx_ratio.
    LayerKvTarget l24{};
    l24.layer               = 24;
    l24.kv_source           = 20;
    l24.ratio               = 0u; // Not a KV-source layer
    l24.idx_key_source      = 20;
    l24.idx_ratio           = 1u;
    l24.kv_block_tokens     = kBlockToks;
    l24.idx_head_dim        = kIdxDim;
    l24.idx_blocks_per_slot = kCompBlocks; // 64 * 128 = 8192 rows/slot
    l24.idx_keys_va         = 0x0000100700000000ULL;
    l24.max_slots           = kSlots;
    CHECK(l24.index_key_rows_per_slot() == 8192u, "L24 inherits exact 8192 index key rows/slot from L20");
    CHECK(l24.index_key_row_va(3u, 8191u) == l24.idx_keys_va + (3ULL * 8192ULL + 8191ULL) * kIdxDim * 2ULL,
          "L24 multi-slot index key VA matches L20 pool");
    CHECK(l24.index_key_row_va(3u, 8192u) == 0ULL, "L24 out-of-bounds comp_idx fails closed");
    (void)kKvRow;
    (void)kRing;
}

}  // namespace

int main() {
    test_multislot_kv_stride_parity_and_bounds();
    std::printf("test_dsv41_kv_targets: %s\n", g_failed == 0 ? "passed" : "FAILED");
    return g_failed == 0 ? 0 : 1;
}
