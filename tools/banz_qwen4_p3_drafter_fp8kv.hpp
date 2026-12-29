// Copyright 2026 Banz F1 Engine Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Host helpers of the Qwen4 runners' DFlash2 drafter: its ring and block sizes, the position check before a draft, the
// record of the static upload, and the split of the vocabulary scan over the vector cores.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace banz_qwen4_p3_phase3 {

inline constexpr uint32_t kDf2BlockSize           = 8u;
inline constexpr uint32_t kDf2MaxBlockSize        = 16u;
inline constexpr uint32_t kDf2RingBlocks          = 18u; // 18 * 128 = 2304 >= 2048 + 16 + 128
inline constexpr uint32_t kDf2RingBlockTokens     = 128u;
inline constexpr uint32_t kDf2RingCap             = kDf2RingBlocks * kDf2RingBlockTokens;
inline constexpr uint32_t kDf2TopkIn              = 64u;
inline constexpr uint32_t kDf2TopkSel             = 16u;
inline constexpr uint32_t kGaudi2NumTpcs          = 24u;

inline constexpr uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return (a <= 1u) ? v : (((v + a - 1u) / a) * a);
}

inline bool validate_df2_draft_positions(uint32_t batch,
                                         const int32_t* cur_pos_b,
                                         uint32_t df2_max_pos,
                                         std::string* err = nullptr,
                                         uint32_t block_size = kDf2BlockSize) noexcept {
    if (batch == 0u || !cur_pos_b || block_size == 0u || block_size > kDf2MaxBlockSize) {
        if (err) *err = "empty batch, null cur_pos_b, or invalid block_size";
        return false;
    }
    for (uint32_t b = 0u; b < batch; ++b) {
        if (cur_pos_b[b] < 0 ||
            static_cast<uint64_t>(cur_pos_b[b]) + block_size >= df2_max_pos) {
            if (err) {
                *err = "DFlash2 C3 OOB cur_pos[" + std::to_string(b) + "]=" +
                       std::to_string(cur_pos_b[b]) + " blk=" + std::to_string(block_size) +
                       " max_pos=" + std::to_string(df2_max_pos);
            }
            return false;
        }
    }
    return true;
}

// Tracks whether static `[blk_seq, tk_lim]` slab is already uploaded on device.
struct Df2StaticSlabState {
    uint32_t batch        = 0u;
    uint32_t active_vocab = 0u;
    uint32_t block_size   = kDf2BlockSize;
    bool     compact_topk = false;
    bool     valid        = false;

    bool needs_upload(uint32_t B, uint32_t vocab, bool compact,
                      uint32_t blk = kDf2BlockSize) const noexcept {
        return !valid || batch != B || active_vocab != vocab ||
               compact_topk != compact || block_size != blk;
    }
    void mark_uploaded(uint32_t B, uint32_t vocab, bool compact,
                       uint32_t blk = kDf2BlockSize) noexcept {
        batch = B;
        active_vocab = vocab;
        compact_topk = compact;
        block_size = blk;
        valid = true;
    }
    void invalidate() noexcept { valid = false; }
};

// Balanced 128-aligned column-split Top-K shard plan (`7 -> 21` active TPCs for `B=1`!).
// Because `dflash2_selector_bf16` mode 1 selects top-16 descending (tie-break: lowest token ID)
// from ANY unsorted `K_in <= 64` buffer, splitting `V=248320` across `3` TPCs emitting `16`
// local winners each (`3 * 16 = 48 <= 64`) is 100% mathematically lossless and exact!
struct Df2TopkShard {
    uint32_t col_start = 0u;
    uint32_t col_len   = 0u;
    uint32_t out_off   = 0u;
};

struct Df2TopkShardPlan {
    bool                     valid            = false;
    uint32_t                 active_vocab     = 0u;
    uint32_t                 m_lm             = 0u;
    uint32_t                 splits_per_row   = 1u;
    uint32_t                 active_tpcs      = 0u;
    uint32_t                 k_per_shard      = kDf2TopkSel;
    uint32_t                 total_k_in       = kDf2TopkIn;
    std::vector<Df2TopkShard> shards{};
};

inline Df2TopkShardPlan plan_df2_split_topk(uint32_t active_vocab,
                                            uint32_t m_lm,
                                            uint32_t num_tpcs = kGaudi2NumTpcs,
                                            uint32_t k_per_shard = kDf2TopkSel,
                                            uint32_t max_k_in = kDf2TopkIn) {
    Df2TopkShardPlan p{};
    if (active_vocab == 0u || m_lm == 0u || num_tpcs == 0u ||
        k_per_shard < kDf2TopkSel || k_per_shard > max_k_in) {
        return p;
    }
    const uint32_t max_by_tpc = std::max(1u, num_tpcs / m_lm);
    const uint32_t max_by_k   = std::max(1u, max_k_in / k_per_shard);
    const uint32_t splits     = std::min(max_by_tpc, max_by_k);
    const uint32_t raw_chunk  = (active_vocab + splits - 1u) / splits;
    const uint32_t chunk_128  = align_up_u32(raw_chunk, 128u);

    p.active_vocab = active_vocab;
    p.m_lm = m_lm;
    p.k_per_shard = k_per_shard;
    uint32_t cur = 0u;
    for (uint32_t s = 0u; s < splits && cur < active_vocab; ++s) {
        const uint32_t len = std::min(chunk_128, active_vocab - cur);
        p.shards.push_back(Df2TopkShard{cur, len, s * k_per_shard});
        cur += len;
    }
    p.splits_per_row = static_cast<uint32_t>(p.shards.size());
    p.active_tpcs = std::min(num_tpcs, p.m_lm * p.splits_per_row);
    p.total_k_in = (p.splits_per_row == 1u) ? max_k_in : (p.splits_per_row * k_per_shard);
    p.valid = (cur == active_vocab) && (p.total_k_in <= max_k_in);
    return p;
}

}  // namespace banz_qwen4_p3_phase3
