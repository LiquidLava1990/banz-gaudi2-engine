// SPDX-License-Identifier: Apache-2.0
#pragma once
// Shared-Prefix Swarm KV Batching & Cascade Prefix Attention planner.
//
// Provides (shared KV prefix pages with copy on write are the core page pool's: KvSlotPool::share_prefix):
//   2. `detect_shared_prefix_groups(...)`:
//      Exact physical-block trie + DP detector identifying maximal disjoint shared-prefix
//      slot groups (`>= BANZ_DSV41_CASCADE_MIN_SLOTS`, `shared_tokens >= BANZ_DSV41_CASCADE_MIN_TOKENS`)
//      across homogeneous or mixed concurrent agent batches.
//   3. `cascade_lse_merge_ref(...)`:
//      Exact FP32-accumulator / BF16-output log-sum-exp merge reference matching
//      `kernels/src/cascade_prefix_attn_bf16.c` Modes 4 & 5.

#include "banz/core/switch_text.hpp"
#include "banz/core/scalar.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::attention {

inline bool cascade_prefix_attn_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_DSV41_CASCADE_PREFIX_ATTN");
    return on;
}

inline uint32_t cascade_min_slots() noexcept {
    static const uint32_t v = ::banz::core::sw::in_range<uint32_t>("BANZ_DSV41_CASCADE_MIN_SLOTS", 2ul, 256ul, 4u);
    return v;
}

inline uint32_t cascade_min_tokens() noexcept {
    static const uint32_t v = ::banz::core::sw::in_range<uint32_t>("BANZ_DSV41_CASCADE_MIN_TOKENS", 64ul, 65536ul,
        128u);
    return v;
}

// ---------------------------------------------------------------------------
// 2. Shared-Prefix Group Detector (Exact Physical-Block Trie + Savings DP)
// ---------------------------------------------------------------------------

struct SlotPrefixView {
    int32_t        slot_id   = -1;
    const int32_t* bt_row    = nullptr;
    uint32_t       bt_blocks = 0u; // Number of valid physical prefix blocks available in bt_row
};

struct CascadePrefixGroup {
    uint32_t             shared_blocks   = 0u;
    uint32_t             shared_tokens   = 0u;
    uint64_t             saved_kv_tokens = 0ULL; // (slot_ids.size() - 1) * shared_tokens
    std::vector<int32_t> phys_blocks;            // [0 .. shared_blocks - 1]
    std::vector<int32_t> slot_ids;               // Unique active slots in this group
    std::vector<uint32_t> row_indices;           // Query row indices belonging to this group
};

struct CascadeBatchPlan {
    std::vector<CascadePrefixGroup> groups;
    std::vector<int32_t>            row_to_group; // -1 if ungrouped, else index into `groups`
    uint64_t                        total_saved_kv_tokens = 0ULL;

    bool has_cascade() const noexcept { return !groups.empty(); }
};

inline CascadeBatchPlan detect_shared_prefix_groups(const std::vector<SlotPrefixView>& slots,
                                                    uint32_t block_tokens,
                                                    uint32_t min_slots = 4u,
                                                    uint32_t min_tokens = 128u,
                                                    const int32_t* row_slots = nullptr,
                                                    uint32_t num_rows = 0u) {
    CascadeBatchPlan plan{};
    if (num_rows > 0u) {
        plan.row_to_group.assign(num_rows, -1);
    }
    if (block_tokens == 0u || min_slots < 2u || slots.size() < min_slots) {
        return plan;
    }
    const uint32_t min_blocks = std::max<uint32_t>(1u, (min_tokens + block_tokens - 1u) / block_tokens);

    struct TrieNode {
        int32_t                            parent   = -1;
        int32_t                            phys_blk = -1;
        uint32_t                           depth    = 0u;
        std::vector<std::pair<int32_t, uint32_t>> children; // (phys_blk, child_node_idx)
        std::vector<int32_t>               slots_here;      // All slots passing through this node
    };

    std::vector<TrieNode> trie;
    trie.reserve(256u);
    trie.push_back(TrieNode{-1, -1, 0u, {}, {}});

    // Deduplicate slots by slot_id (keep shortest valid prefix if duplicate ever supplied).
    std::unordered_map<int32_t, size_t> seen_slot;
    seen_slot.reserve(slots.size() * 2u);
    std::vector<SlotPrefixView> uniq_slots;
    uniq_slots.reserve(slots.size());
    for (const auto& sv : slots) {
        if (sv.slot_id < 0 || sv.bt_row == nullptr || sv.bt_blocks < min_blocks) continue;
        if (seen_slot.emplace(sv.slot_id, uniq_slots.size()).second) {
            uniq_slots.push_back(sv);
        }
    }
    if (uniq_slots.size() < min_slots) {
        return plan;
    }

    for (const auto& sv : uniq_slots) {
        uint32_t cur = 0u;
        trie[0].slots_here.push_back(sv.slot_id);
        for (uint32_t b = 0u; b < sv.bt_blocks; ++b) {
            const int32_t pb = sv.bt_row[b];
            if (pb < 0) break;
            uint32_t nxt = 0u;
            bool found   = false;
            for (const auto& ch : trie[cur].children) {
                if (ch.first == pb) {
                    nxt   = ch.second;
                    found = true;
                    break;
                }
            }
            if (!found) {
                nxt = static_cast<uint32_t>(trie.size());
                trie[cur].children.emplace_back(pb, nxt);
                trie.push_back(TrieNode{static_cast<int32_t>(cur), pb, b + 1u, {}, {}});
            }
            cur = nxt;
            trie[cur].slots_here.push_back(sv.slot_id);
        }
    }

    // Bottom-up DP on trie nodes (reverse creation order is strictly post-order!).
    struct DpNodeResult {
        uint64_t                            saved_tokens = 0ULL;
        std::vector<std::pair<uint32_t, std::vector<int32_t>>> chosen; // (node_idx, slot_ids)
    };
    std::vector<DpNodeResult> dp(trie.size());

    for (size_t idx = trie.size(); idx > 0u; --idx) {
        const uint32_t u     = static_cast<uint32_t>(idx - 1u);
        const auto&    node  = trie[u];
        if (node.slots_here.size() < min_slots) continue;

        // Fast O(1) path on non-branching prefix chains: all slots at `u` also pass through `only_ch`.
        if (node.children.size() == 1u) {
            const uint32_t ch_idx = node.children[0].second;
            if (trie[ch_idx].slots_here.size() == node.slots_here.size()) {
                if (dp[ch_idx].saved_tokens > 0ULL) {
                    dp[u] = std::move(dp[ch_idx]);
                    continue;
                }
                if (node.depth >= min_blocks) {
                    dp[u].saved_tokens =
                        uint64_t(node.slots_here.size() - 1u) * uint64_t(node.depth) * uint64_t(block_tokens);
                    dp[u].chosen.emplace_back(u, node.slots_here);
                }
                continue;
            }
        }

        // Option 1: Take best disjoint groups from children + optionally form a residual group at `u`.
        uint64_t child_saved = 0ULL;
        std::vector<std::pair<uint32_t, std::vector<int32_t>>> child_chosen;
        size_t covered_cnt = 0u;
        for (const auto& ch : node.children) {
            auto& cd = dp[ch.second];
            if (cd.saved_tokens > 0ULL) {
                child_saved += cd.saved_tokens;
                for (auto& g : cd.chosen) {
                    covered_cnt += g.second.size();
                    child_chosen.push_back(std::move(g));
                }
            }
        }
        if (node.depth >= min_blocks && (node.slots_here.size() - covered_cnt) >= min_slots) {
            std::unordered_map<int32_t, uint8_t> covered;
            covered.reserve(covered_cnt * 2u + 1u);
            for (const auto& g : child_chosen) {
                for (int32_t sid : g.second) covered[sid] = 1u;
            }
            std::vector<int32_t> residual;
            residual.reserve(node.slots_here.size() - covered_cnt);
            for (int32_t sid : node.slots_here) {
                if (covered.find(sid) == covered.end()) residual.push_back(sid);
            }
            if (residual.size() >= min_slots) {
                const uint64_t res_saved =
                    uint64_t(residual.size() - 1u) * uint64_t(node.depth) * uint64_t(block_tokens);
                child_saved += res_saved;
                child_chosen.emplace_back(u, std::move(residual));
            }
        }

        // Option 2: Merge all slots passing through `u` into one single group at depth `node.depth`.
        uint64_t self_saved = 0ULL;
        if (node.depth >= min_blocks && node.slots_here.size() >= min_slots) {
            self_saved =
                uint64_t(node.slots_here.size() - 1u) * uint64_t(node.depth) * uint64_t(block_tokens);
        }

        if (self_saved > child_saved) {
            dp[u].saved_tokens = self_saved;
            dp[u].chosen.clear();
            dp[u].chosen.emplace_back(u, node.slots_here);
        } else {
            dp[u].saved_tokens = child_saved;
            dp[u].chosen       = std::move(child_chosen);
        }
    }

    const auto& root_dp = dp[0];
    if (root_dp.chosen.empty()) {
        return plan;
    }

    plan.groups.reserve(root_dp.chosen.size());
    for (const auto& item : root_dp.chosen) {
        const uint32_t node_idx = item.first;
        CascadePrefixGroup grp{};
        grp.shared_blocks   = trie[node_idx].depth;
        grp.shared_tokens   = grp.shared_blocks * block_tokens;
        grp.slot_ids        = item.second;
        std::sort(grp.slot_ids.begin(), grp.slot_ids.end());
        grp.saved_kv_tokens =
            uint64_t(grp.slot_ids.size() - 1u) * uint64_t(grp.shared_tokens);
        grp.phys_blocks.resize(grp.shared_blocks);
        int32_t walk = static_cast<int32_t>(node_idx);
        for (uint32_t d = grp.shared_blocks; d > 0u; --d) {
            grp.phys_blocks[d - 1u] = trie[static_cast<size_t>(walk)].phys_blk;
            walk                    = trie[static_cast<size_t>(walk)].parent;
        }
        plan.total_saved_kv_tokens += grp.saved_kv_tokens;
        plan.groups.push_back(std::move(grp));
    }

    // Sort groups deterministically by highest KV token savings first (tie-break by shared_tokens, first slot).
    std::sort(plan.groups.begin(), plan.groups.end(),
              [](const CascadePrefixGroup& a, const CascadePrefixGroup& b) {
                  if (a.saved_kv_tokens != b.saved_kv_tokens) return a.saved_kv_tokens > b.saved_kv_tokens;
                  if (a.shared_tokens != b.shared_tokens) return a.shared_tokens > b.shared_tokens;
                  return a.slot_ids.front() < b.slot_ids.front();
              });

    if (row_slots != nullptr && num_rows > 0u) {
        std::unordered_map<int32_t, int32_t> slot_to_grp;
        for (size_t gi = 0u; gi < plan.groups.size(); ++gi) {
            for (int32_t sid : plan.groups[gi].slot_ids) {
                slot_to_grp[sid] = static_cast<int32_t>(gi);
            }
        }
        for (uint32_t q = 0u; q < num_rows; ++q) {
            auto it = slot_to_grp.find(row_slots[q]);
            if (it != slot_to_grp.end()) {
                plan.row_to_group[q] = it->second;
                plan.groups[static_cast<size_t>(it->second)].row_indices.push_back(q);
            }
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------
// 3. Exact FP32/BF16 LSE Cascade Merge Reference (matches TPC kernel Mode 4/5)
// ---------------------------------------------------------------------------

inline uint16_t float_to_bf16_rne(float f) noexcept { return ::banz::core::scalar::f32_to_bf16_keep_nan(f); }

inline float bf16_to_float(uint16_t b) noexcept { return ::banz::core::scalar::bf16_to_f32(b); }

// Merges precomputed normalized prefix `(o_prefix, lse_prefix)` and suffix `(o_suffix, lse_suffix)`
// in FP32 accumulators (`O = w_p * O_p + w_s * O_s`) with optional `attn_sink` (natural-log space),
// writing BF16 `out_bf16` (and optional FP32 `out_f32` / `out_lse`).
inline void cascade_lse_merge_ref(const float* o_prefix,
                                  float lse_prefix,
                                  const float* o_suffix,
                                  float lse_suffix,
                                  uint32_t dim,
                                  uint16_t* out_bf16,
                                  float* out_f32 = nullptr,
                                  float* out_lse = nullptr,
                                  bool use_sink = false,
                                  float attn_sink = 0.0f,
                                  float lse_scale = 1.0f) noexcept {
    constexpr float kNegInf   = -1.0e30f;
    constexpr float kValidThr = -1.0e20f;
    const float sc            = (lse_scale > 0.0f) ? lse_scale : 1.0f;

    const bool vp  = (lse_prefix > kValidThr);
    const bool vs  = (lse_suffix > kValidThr);
    const bool any = vp || vs;

    const float lp_e = lse_prefix * sc;
    const float ls_e = lse_suffix * sc;

    float mx = vp ? lp_e : kNegInf;
    if (vs) mx = std::max(mx, ls_e);
    if (use_sink && any) mx = std::max(mx, attn_sink);

    const float ep    = vp ? std::exp(lp_e - mx) : 0.0f;
    const float es    = vs ? std::exp(ls_e - mx) : 0.0f;
    const float ek    = (use_sink && any) ? std::exp(attn_sink - mx) : 0.0f;
    const float denom = ep + es + ek;
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const float wp    = ep * inv_d;
    const float ws    = es * inv_d;

    for (uint32_t d = 0u; d < dim; ++d) {
        const float op = (o_prefix != nullptr) ? o_prefix[d] : 0.0f;
        const float os = (o_suffix != nullptr) ? o_suffix[d] : 0.0f;
        const float v  = wp * op + ws * os;
        if (out_f32 != nullptr) out_f32[d] = v;
        if (out_bf16 != nullptr) out_bf16[d] = float_to_bf16_rne(v);
    }
    if (out_lse != nullptr) {
        *out_lse = (denom > 0.0f) ? ((mx + std::log(denom)) / sc) : kNegInf;
    }
}

} // namespace banz::core::attention
