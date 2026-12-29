// SPDX-License-Identifier: Apache-2.0
#pragma once
// The stage counts (banz/core/stage_counts.hpp) of an expert ping pong chain: every layer reads its own copy of the
// chain's config with the count block behind the words the kernels read (from word 198), and the latch tensor grows: row 0
// stays the overflow latch, the slots' count and log rows follow. The check reads the rows and the experts' hits back
// after a step and compares them with the host's own counts. Off, nothing of the chain changes.
#include "banz/core/stage_counts.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core::direct {

inline constexpr uint32_t    kPingPongCountCfgBase      = 198u;  // first config word past the early fetch stages (197)
inline constexpr uint32_t    kPingPongCountCfgWords     = 256u;  // one layer's config copy
inline constexpr uint32_t    kPingPongCountRowBase      = 64u;   // row 0 of the latch tensor stays the overflow latch
inline constexpr uint32_t    kPingPongCountLatchWords   = 64u;   // the latch tensor with the switch off

struct PingPongCounts {
    bool                    on            = false;  // the counting build is loaded and every layer has its copy
    bool                    check         = false;  // rows and exp_cnt read back after every step
    uint64_t                cfg_copies_va = 0ULL;   // layer l's config at + l * 1 KiB
    uint64_t                region_va     = 0ULL;   // the latch tensor with the rows
    uint32_t                region_words  = kPingPongCountLatchWords;
    uint64_t                exp_cnt_va    = 0ULL;   // I32 [64, k_sram] of the pack launch (for the check)
    uint32_t                k_sram        = 0u;
    ::banz::core::CountLayout layout{};
    uint64_t                steps_checked = 0ULL;
    uint64_t                steps_bad     = 0ULL;
};

// One layer's list sections in lane order, as the ping pong chain emits its stages (pingpong_step.hpp, the W13 and W2
// loops): TPC W13 stages 0 to wave A + 1 (the wave A SwiGLU follows them on the TPC queue), TPC W13 rest,
// TPC W2 stages 0 and 1 (the wave B SwiGLU follows), TPC W2 rest, matrix W13, matrix W2. W13 stages take 1 routed
// expert, W2 stages 2.
inline std::vector<::banz::core::StageSection> pingpong_count_sections(uint32_t n_w13, uint32_t n_w2, uint32_t wave_a) {
    std::vector<::banz::core::StageSection> s;
    const uint32_t w13_head = (wave_a + 2u < n_w13) ? wave_a + 2u : n_w13;
    const uint32_t w2_head  = (n_w2 > 2u) ? 2u : n_w2;
    if (w13_head > 0u) s.push_back({0u, 1u, w13_head});
    if (n_w13 > w13_head) s.push_back({w13_head, 1u, n_w13 - w13_head});
    if (w2_head > 0u) s.push_back({0u, 2u, w2_head});
    if (n_w2 > w2_head) s.push_back({w2_head, 2u, n_w2 - w2_head});
    if (n_w13 > 0u) s.push_back({0u, 1u, n_w13});
    if (n_w2 > 0u) s.push_back({0u, 2u, n_w2});
    return s;
}

inline ::banz::core::CountLayout pingpong_count_layout(uint32_t layers, uint32_t n_w13, uint32_t n_w2, uint32_t wave_a) {
    ::banz::core::CountLayout l;
    l.slots    = layers;
    l.row_base = kPingPongCountRowBase;
    l.sections = pingpong_count_sections(n_w13, n_w2, wave_a);
    return l;
}

// Layer l's config = the shared config with the block for slot l; one 1 KiB copy per layer, back to back.
inline bool pingpong_count_cfg_copies(const std::vector<uint32_t>& cfg, const ::banz::core::CountLayout& l,
                                 std::vector<uint32_t>& out, std::string* err) {
    if (cfg.size() != kPingPongCountCfgWords) {
        if (err != nullptr) *err = "stage counts: the shared config has " + std::to_string(cfg.size()) + " words";
        return false;
    }
    for (uint32_t i = kPingPongCountCfgBase; i < kPingPongCountCfgWords; ++i) {
        if (cfg[i] == 0u) continue;
        if (err != nullptr) *err = "stage counts: shared config word " + std::to_string(i) + " is in use";
        return false;
    }
    out.assign(size_t(l.slots) * kPingPongCountCfgWords, 0u);
    for (uint32_t slot = 0u; slot < l.slots; ++slot) {
        uint32_t* copy = out.data() + size_t(slot) * kPingPongCountCfgWords;
        std::memcpy(copy, cfg.data(), kPingPongCountCfgWords * sizeof(uint32_t));
        if (!::banz::core::write_count_block(l, slot, copy, kPingPongCountCfgWords, kPingPongCountCfgBase, err)) return false;
    }
    return true;
}

// The latch tensor before the first step: latch 0, every count row full, every log row 0.
inline std::vector<uint32_t> pingpong_count_region_fill(const ::banz::core::CountLayout& l) {
    std::vector<uint32_t> region(::banz::core::region_words(l), 0u);
    ::banz::core::fill_full(l, region.data());
    return region;
}

// One step's check: the last layer's rows against the host's counts from exp_cnt (its active = the leading slots
// with hits), every other layer's count row full and its log row the counts of its own active value.
inline bool pingpong_count_check(const PingPongCounts& c, const std::vector<uint32_t>& region,
                            const std::vector<int32_t>& exp_cnt, uint32_t* active, std::string* why) {
    if (region.size() < c.region_words || exp_cnt.size() < size_t(64u) * c.k_sram || c.layout.slots == 0u) {
        if (why != nullptr) *why = "stage counts: short read back";
        return false;
    }
    *active = ::banz::core::active_from_hits(exp_cnt.data(), c.k_sram, 64u);
    return ::banz::core::check_rows(c.layout, region.data(), c.layout.slots - 1u, *active, why);
}

}  // namespace banz::core::direct
