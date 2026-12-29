// SPDX-License-Identifier: Apache-2.0
#pragma once
// Frozen copies (40e275e) of the slot planners and the row scatter the core replaced, for test_core_slot_plan only:
// build_tight_m_plan (core/experts/tight_m_plan.hpp:481), plan_qwen4_moe_buckets_fast (tools/banz_qwen4_p3_helpers.hpp:1841)
// and scatter_tight_m_tokens_span (core/experts/tight_m_plan.hpp:612).
#include "banz/core/experts/mme_dispatch.hpp"
#include "banz/core/experts/tight_m_plan.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace frozen {
using namespace banz::core::experts;

struct FastMoeBucketScratch {
    struct RawGrp { uint32_t e, off, cnt, mp; };
    std::vector<uint32_t> counts;
    std::vector<RawGrp>   grps;
    std::vector<RawGrp>   sorted_grps;
};

inline bool build_tight_m_plan(uint32_t n_slots,
                               uint32_t cap,
                               uint8_t avail_mask,
                               const uint32_t* counts,
                               TightMPackPlan& out,
                               uint32_t n_local = 0u) {
    out.fits              = false;
    out.total_packed_rows = 0u;
    out.active_experts    = 0u;
    out.skipped_experts   = 0u;
    out.groups.clear();
    out.chunks.clear();

    const uint32_t max_b = tight_m_max_bucket_for_mask(avail_mask);
    if (max_b == 0u) return false;
    if (n_slots > 0u && counts == nullptr) return false;

    // O(E) counting pass: when EPLB replicas exist (n_local > 0 && n_local < n_slots), order all
    // primary experts (e < n_local) before replica experts (e >= n_local), each descending by
    // (first_m, total_rows), so primary experts ALWAYS coalesce into ONE single batched rescale run.
    const bool split_replicas = (n_local > 0u && n_local < n_slots);
    const int max_bi = tight_m_bucket_idx(max_b);
    uint32_t bkt_cnt[2][kTightMBucketCount] = {};
    uint64_t total_rows_sum = 0ULL;
    bool top_has_multichunk[2] = {false, false};

    for (uint32_t e = 0u; e < n_slots; ++e) {
        const uint32_t cnt = counts[e];
        if (cnt == 0u) {
            ++out.skipped_experts;
            continue;
        }
        uint64_t e_padded = 0ULL;
        uint32_t first_m  = 0u;
        const uint32_t cls = (split_replicas && e >= n_local) ? 1u : 0u;
        if (cnt <= max_b) {
            first_m  = tight_m_bucket_for_mask(cnt, avail_mask);
            e_padded = static_cast<uint64_t>(first_m);
        } else {
            first_m                 = max_b;
            top_has_multichunk[cls] = true;
            const uint32_t full_chunks = cnt / max_b;
            const uint32_t rem         = cnt - full_chunks * max_b;
            e_padded = static_cast<uint64_t>(full_chunks) * static_cast<uint64_t>(max_b) +
                       (rem > 0u ? static_cast<uint64_t>(tight_m_bucket_for_mask(rem, avail_mask)) : 0ULL);
        }
        total_rows_sum += e_padded;
        if (total_rows_sum > static_cast<uint64_t>(cap)) {
            out.total_packed_rows = static_cast<uint32_t>(std::min<uint64_t>(total_rows_sum, 0xFFFFFFFFULL));
            return false;
        }
        const int bi = tight_m_bucket_idx(first_m);
        if (bi < 0) return false;
        ++bkt_cnt[cls][bi];
        TightMExpertGroup eg{};
        eg.local_e    = e;
        eg.total_rows = static_cast<uint32_t>(e_padded);
        eg.first_m    = first_m;
        eg.real_cnt   = cnt;
        out.groups.push_back(eg);
    }

    const uint32_t n_act = static_cast<uint32_t>(out.groups.size());
    if (n_act > 1u) {
        uint32_t bkt_off[2][kTightMBucketCount] = {};
        uint32_t cls_top_beg[2] = {0u, 0u};
        uint32_t pos = 0u;
        for (uint32_t cls = 0u; cls < (split_replicas ? 2u : 1u); ++cls) {
            cls_top_beg[cls] = pos;
            for (int b = static_cast<int>(kTightMBucketCount) - 1; b >= 0; --b) {
                bkt_off[cls][b] = pos;
                pos += bkt_cnt[cls][b];
            }
        }
        // Small stack staging buffer for up to 256 active slots (zero heap allocation in normal MoE).
        TightMExpertGroup stack_tmp[256];
        std::vector<TightMExpertGroup> heap_tmp;
        TightMExpertGroup* dst = stack_tmp;
        if (n_act > 256u) {
            heap_tmp.resize(n_act);
            dst = heap_tmp.data();
        }
        for (uint32_t i = 0u; i < n_act; ++i) {
            const uint32_t cls = (split_replicas && out.groups[i].local_e >= n_local) ? 1u : 0u;
            const int bi = tight_m_bucket_idx(out.groups[i].first_m);
            dst[bkt_off[cls][bi]++] = out.groups[i];
        }
        std::memcpy(out.groups.data(), dst, static_cast<size_t>(n_act) * sizeof(TightMExpertGroup));
        for (uint32_t cls = 0u; cls < (split_replicas ? 2u : 1u); ++cls) {
            if (top_has_multichunk[cls] && max_bi >= 0 && bkt_cnt[cls][max_bi] > 1u) {
                const uint32_t beg   = cls_top_beg[cls];
                const uint32_t top_n = bkt_cnt[cls][max_bi];
                for (uint32_t i = 1u; i < top_n; ++i) {
                    const TightMExpertGroup key = out.groups[beg + i];
                    uint32_t j = i;
                    while (j > 0u && out.groups[beg + j - 1u].total_rows < key.total_rows) {
                        out.groups[beg + j] = out.groups[beg + j - 1u];
                        --j;
                    }
                    out.groups[beg + j] = key;
                }
            }
        }
    }

    uint32_t cursor = 0u;
    for (TightMExpertGroup& eg : out.groups) {
        eg.row_off   = cursor;
        eg.chunk_beg = static_cast<uint32_t>(out.chunks.size());
        uint32_t rem = eg.real_cnt;
        while (rem > 0u) {
            const uint32_t take = std::min(rem, max_b);
            const uint32_t m_e  = tight_m_bucket_for_mask(take, avail_mask);
            out.chunks.push_back(TightMChunk{eg.local_e, cursor, m_e, take});
            cursor += m_e;
            rem    -= take;
        }
        eg.chunk_end  = static_cast<uint32_t>(out.chunks.size());
        eg.total_rows = cursor - eg.row_off;
    }

    out.total_packed_rows = cursor;
    out.active_experts    = n_act;
    out.fits              = (cursor <= cap);
    return out.fits;
}

// Scatter routed tokens from `[r_ptr, r_ptr + r_cnt)` into tightly packed `bkt_tok[0..total_packed_rows-1]`,
// `bkt_w[0..total_packed_rows-1]`, `slot_row[0..n_tk-1]`, and optional `bkt_exp[0..total_packed_rows-1]`.
// Only clears the unwritten padding tails `[write_cursor[eg.local_e], eg.row_off + eg.total_rows)` per
// active group (skipping redundant full-array memset over real rows, 100% bit-exact).

inline void plan_qwen4_moe_buckets_fast(uint32_t num_tokens,
                                        uint32_t top_k,
                                        uint32_t num_experts,
                                        const int32_t* route_expert,
                                        const float* route_weight,
                                        bool allow_m1_m2,
                                        uint32_t max_bucket_m,
                                        bool sort_by_mpad,
                                        FastMoeBucketScratch& sc,
                                        banz_moe_mme::MoeBucketPlan& out) {
    out.num_tokens = num_tokens;
    out.top_k      = top_k;
    out.buckets.clear();
    const size_t total_r = static_cast<size_t>(num_tokens) * top_k;
    out.tok_slot.resize(total_r);
    out.tok_w.resize(total_r);
    out.slot_tok.clear();
    out.slot_exp.clear();
    out.slot_rw.clear();
    out.m_tot = 0u;
    if (num_tokens == 0u || top_k == 0u || num_experts == 0u || !route_expert || !route_weight) return;

    sc.counts.assign(num_experts, 0u);
    for (size_t r = 0u; r < total_r; ++r) {
        const int32_t e = route_expert[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            ++sc.counts[static_cast<uint32_t>(e)];
        }
    }
    // [Q4.12C] Single sequential scatter pass (zero route_idx, zero random tok_slot/tok_w RMW, pad-only fill!)
    sc.grps.clear();
    if (sc.grps.capacity() < num_experts) sc.grps.reserve(num_experts);
    bool std_pow2 = true;
    uint32_t bin_cnt[9]{};
    auto mp_bin = [](uint32_t mp) noexcept -> int {
        switch (mp) {
            case 256u: return 0;
            case 128u: return 1;
            case 64u:  return 2;
            case 32u:  return 3;
            case 16u:  return 4;
            case 8u:   return 5;
            case 4u:   return 6;
            case 2u:   return 7;
            case 1u:   return 8;
            default:   return -1;
        }
    };
    for (uint32_t e = 0u; e < num_experts; ++e) {
        uint32_t rem = sc.counts[e];
        uint32_t part = 0u;
        while (rem > 0u) {
            const uint32_t take = std::min(rem, max_bucket_m);
            const uint32_t mp = banz_moe_mme::pick_bucket_m(take, allow_m1_m2, max_bucket_m);
            sc.grps.push_back(FastMoeBucketScratch::RawGrp{e, part, take, mp});
            const int bi = mp_bin(mp);
            if (bi >= 0) ++bin_cnt[bi];
            else         std_pow2 = false;
            ++part;
            rem -= take;
        }
    }
    const std::vector<FastMoeBucketScratch::RawGrp>* ordered = &sc.grps;
    if (sort_by_mpad && sc.grps.size() > 1u) {
        if (std_pow2) {
            uint32_t bin_off[9]{};
            for (int b = 1; b < 9; ++b) bin_off[b] = bin_off[b - 1] + bin_cnt[b - 1];
            sc.sorted_grps.resize(sc.grps.size());
            for (const auto& g : sc.grps) {
                sc.sorted_grps[bin_off[mp_bin(g.mp)]++] = g;
            }
            ordered = &sc.sorted_grps;
        } else {
            std::stable_sort(sc.grps.begin(), sc.grps.end(),
                             [](const auto& a, const auto& b) noexcept {
                                 return (a.mp != b.mp) ? (a.mp > b.mp) : ((a.e != b.e) ? (a.e < b.e) : (a.off < b.off));
                             });
        }
    }

    const size_t n_grp = ordered->size();
    out.buckets.resize(n_grp);
    thread_local std::vector<int32_t> e_head, e_tail, g_next;
    thread_local std::vector<uint32_t> e_cur_sl, e_cur_rem, e_cur_g;
    e_head.assign(num_experts, -1);
    e_tail.assign(num_experts, -1);
    g_next.assign(n_grp, -1);
    e_cur_sl.resize(num_experts);
    e_cur_rem.resize(num_experts);
    e_cur_g.resize(num_experts);

    uint32_t m_tot = 0u;
    for (size_t gi = 0u; gi < n_grp; ++gi) {
        const auto& g = (*ordered)[gi];
        banz_moe_mme::ExpertBucket eb{};
        eb.expert_id  = g.e;
        eb.slot_start = m_tot;
        eb.count      = g.cnt;
        eb.m_pad      = g.mp;
        out.buckets[gi] = eb;
        if (e_head[g.e] < 0) {
            e_head[g.e]    = int32_t(gi);
            e_tail[g.e]    = int32_t(gi);
            e_cur_g[g.e]   = uint32_t(gi);
            e_cur_sl[g.e]  = m_tot;
            e_cur_rem[g.e] = g.cnt;
        } else {
            g_next[size_t(e_tail[g.e])] = int32_t(gi);
            e_tail[g.e] = int32_t(gi);
        }
        m_tot += g.mp;
    }
    out.m_tot = m_tot;
    out.slot_tok.resize(m_tot);
    out.slot_exp.resize(m_tot);
    out.slot_rw.resize(m_tot);
    // Fill ONLY padding slots [base + cnt .. base + mp - 1]
    for (size_t gi = 0u; gi < n_grp; ++gi) {
        const auto& eb = out.buckets[gi];
        if (eb.count < eb.m_pad) {
            const uint32_t p0 = eb.slot_start + eb.count;
            const uint32_t pn = eb.m_pad - eb.count;
            std::fill_n(out.slot_tok.data() + p0, pn, -1);
            std::fill_n(out.slot_exp.data() + p0, pn, -1);
            std::fill_n(out.slot_rw.data()  + p0, pn, 0.0f);
        }
    }
    // Sequential pass over r = 0..total_r-1 (fast tok_idx tracking avoids integer divide!)
    int32_t* __restrict__ sl_tok_p = out.slot_tok.data();
    int32_t* __restrict__ sl_exp_p = out.slot_exp.data();
    float*   __restrict__ sl_rw_p  = out.slot_rw.data();
    int32_t* __restrict__ tk_sl_p  = out.tok_slot.data();
    float*   __restrict__ tk_w_p   = out.tok_w.data();
    uint32_t tok_i = 0u, k_i = 0u;
    for (size_t r = 0u; r < total_r; ++r) {
        const int32_t e = route_expert[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            const uint32_t eu = static_cast<uint32_t>(e);
            uint32_t rem = e_cur_rem[eu];
            if (rem == 0u) {
                const int32_t ng = g_next[e_cur_g[eu]];
                e_cur_g[eu] = uint32_t(ng);
                e_cur_sl[eu] = out.buckets[size_t(ng)].slot_start;
                rem = out.buckets[size_t(ng)].count;
            }
            const uint32_t sl = e_cur_sl[eu]++;
            e_cur_rem[eu] = rem - 1u;
            const float w = route_weight[r];
            sl_tok_p[sl] = int32_t(tok_i);
            sl_exp_p[sl] = e;
            sl_rw_p[sl]  = w;
            tk_sl_p[r]   = int32_t(sl);
            tk_w_p[r]    = w;
        } else {
            tk_sl_p[r] = -1;
            tk_w_p[r]  = 0.0f;
        }
        if (++k_i == top_k) { k_i = 0u; ++tok_i; }
    }
}


inline void scatter_tight_m_tokens_span(const TightMPackPlan& plan,
                                        uint32_t n_slots,
                                        const TightMRoutedItem* r_ptr,
                                        size_t r_cnt,
                                        std::vector<uint32_t>& write_cursor,
                                        int32_t* bkt_tok,
                                        float* bkt_w,
                                        int32_t* slot_row,
                                        size_t n_tk,
                                        bool clear_slot_row = true,
                                        int32_t* bkt_exp = nullptr,
                                        uint32_t n_local = 0u) {
    if (clear_slot_row && n_tk > 0u) {
        std::memset(slot_row, 0xFF, n_tk * sizeof(int32_t));
    }
    if (write_cursor.size() < n_slots) write_cursor.resize(n_slots);
    uint32_t* const wc = write_cursor.data();
    for (const TightMExpertGroup& eg : plan.groups) {
        wc[eg.local_e] = eg.row_off;
        if (bkt_exp != nullptr && eg.total_rows > 0u) {
            const int32_t ev = (n_local == 0u || eg.local_e < n_local)
                                   ? static_cast<int32_t>(eg.local_e)
                                   : -1;
            const uint32_t real_rows = std::min(eg.real_cnt, eg.total_rows);
            if (real_rows > 0u) {
                std::fill_n(bkt_exp + eg.row_off, real_rows, ev);
            }
            if (eg.total_rows > real_rows) {
                std::fill_n(bkt_exp + eg.row_off + real_rows, eg.total_rows - real_rows, -1);
            }
        }
    }
    for (size_t i = 0u; i < r_cnt; ++i) {
        const TightMRoutedItem& it = r_ptr[i];
        const uint32_t row = wc[it.local_slot]++;
        bkt_tok[row]       = it.tok;
        bkt_w[row]         = it.w;
        slot_row[it.tk]    = static_cast<int32_t>(row);
    }
    for (const TightMExpertGroup& eg : plan.groups) {
        const uint32_t end_row = eg.row_off + eg.total_rows;
        const uint32_t written = std::min(wc[eg.local_e], end_row);
        if (written < end_row) {
            const size_t pad = static_cast<size_t>(end_row - written);
            std::memset(bkt_tok + written, 0xFF, pad * sizeof(int32_t));
            std::memset(bkt_w + written, 0, pad * sizeof(float));
        }
    }
}

}  // namespace frozen
