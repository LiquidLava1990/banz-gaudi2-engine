// Frozen copies (40e275e / ca4ef45) of the expert job code the core job program replaces, on plain inputs, for
// tests/test_core_job_program.cpp only. Logic kept line for line; only the chain op writers became records.
//   1. DeepSeek many row loop, single tile path: up tiles (compact_loop.hpp 4660-4687), down tiles (5149-5171),
//      emit_single_tiles (3677-3735) and the address lambdas up_a_va, up_c_va, dn_a_va, dn_c_va (3634-3648).
//   2. The grouped matrix MoE decode builder op loop (mme_dispatch.hpp 1226-1267), the Qwen4 4 card decode step:
//      template lookup made a parameter, everything else as it was.
//   3. The grouped prefill builder op loop without split K (mme_dispatch.hpp 1138-1164 at 1ed5bd4).
#pragma once

#include "banz/core/experts/slot_plan.hpp"
#include "banz/core/experts/mme_dispatch.hpp"
#include "banz/core/experts/tight_m_plan.hpp"

#include <cstdint>
#include <vector>

namespace frozen_jobs {

using banz::core::experts::TightMChunk;
using banz::core::experts::TightMExpertGroup;
using banz::core::experts::TightMPackPlan;
using banz::core::experts::tight_m_bucket_idx;

using Exps = std::vector<int>;  // stands for std::vector<ge::TpcLaunchParams>: identity and length matter

struct Rep {
    Exps     w1_expands, w3_expands, w2_expands;
    uint64_t up_w1_bank_va = 0u, up_w3_bank_va = 0u, dn_w2_bank_va = 0u;
};
struct Hot {
    bool     on    = false;
    uint64_t w1_va = 0u, w3_va = 0u, w2_va = 0u;
};

struct DsLayer {
    uint32_t              n_local = 0u, hidden = 0u, inter = 0u;
    bool                  use_fp8 = true;
    std::vector<uint64_t> up_bank_vas, down_bank_vas;
    std::vector<Exps>     up_expands, down_expands;
    std::vector<Rep>      reps;
    std::vector<Hot>      hot;  // per slot id (primary and replica)
    uint64_t x_f8_va = 0u, x_bkt_va = 0u, moe_gu_va = 0u, act_f8_va = 0u, moe_act_va = 0u, moe_rout_va = 0u;
};

// One launch as the chain op writer saw it: kind 0 = unpack (TPC copy with SRAM destination patch), 1 = matrix job.
struct Launch {
    uint8_t     kind = 0u;
    const void* exps = nullptr;
    size_t      j    = 0u;
    uint64_t    orig = 0u, dst = 0u;
    uint8_t     pipe = 0u, bank = 0u;
    int         tmpl = 0;  // bucket index * 4 + hot * 2 + up
    uint64_t    a = 0u, b = 0u, c = 0u;
};
inline bool operator==(const Launch& x, const Launch& y) {
    return x.kind == y.kind && x.exps == y.exps && x.j == y.j && x.orig == y.orig && x.dst == y.dst &&
           x.pipe == y.pipe && x.bank == y.bank && x.tmpl == y.tmpl && x.a == y.a && x.b == y.b && x.c == y.c;
}

enum class TilePipe : uint8_t { kOff = 0u, kExpandLead, kExpandSibling, kMmeSibling, kMmeLead };

struct TightSingleTile {
    const Exps* expands      = nullptr;
    uint64_t    bank_va      = 0ULL;
    uint64_t    orig_bank_va = 0ULL;
    uint32_t    c_beg        = 0u;
    uint32_t    c_end        = 0u;
    bool        is_up        = false;
    bool        is_w3        = false;
    bool        is_hot_hbm   = false;
};

struct DsFrozen {
    const DsLayer&        lp;
    const TightMPackPlan& plan;
    std::vector<Launch>&  out;
    bool                  tm_pipe_on;

    uint64_t h_row_bytes() const { return uint64_t(lp.hidden) * 2ULL; }
    uint64_t up_row_bytes() const { return uint64_t(2u * lp.inter) * 2ULL; }
    uint64_t act_row_bytes() const { return uint64_t(lp.inter) * 2ULL; }
    uint64_t up_a_va(const TightMChunk& ch) const {
        return lp.use_fp8 ? (lp.x_f8_va + uint64_t(ch.row_off) * lp.hidden)
                          : (lp.x_bkt_va + uint64_t(ch.row_off) * h_row_bytes());
    }
    uint64_t up_c_va(const TightMChunk& ch, bool is_w3) const {
        return lp.moe_gu_va + uint64_t(ch.row_off) * up_row_bytes() + (is_w3 ? uint64_t(lp.inter) * 2ULL : 0ULL);
    }
    uint64_t dn_a_va(const TightMChunk& ch) const {
        return lp.use_fp8 ? (lp.act_f8_va + uint64_t(ch.row_off) * lp.inter)
                          : (lp.moe_act_va + uint64_t(ch.row_off) * act_row_bytes());
    }
    uint64_t dn_c_va(const TightMChunk& ch) const { return lp.moe_rout_va + uint64_t(ch.row_off) * h_row_bytes(); }

    void get_up_exp(uint32_t e_id, bool is_w3, const Exps*& exps, uint64_t& orig_va) const {
        if (e_id < lp.n_local) {
            const uint32_t ti = e_id * 2u + (is_w3 ? 1u : 0u);
            exps    = &lp.up_expands[ti];
            orig_va = lp.up_bank_vas[ti];
        } else {
            const Rep& rs = lp.reps[e_id - lp.n_local];
            exps    = is_w3 ? &rs.w3_expands : &rs.w1_expands;
            orig_va = is_w3 ? rs.up_w3_bank_va : rs.up_w1_bank_va;
        }
    }
    void get_dn_exp(uint32_t e_id, const Exps*& exps, uint64_t& orig_va) const {
        if (e_id < lp.n_local) {
            exps    = &lp.down_expands[e_id];
            orig_va = lp.down_bank_vas[e_id];
        } else {
            const Rep& rs = lp.reps[e_id - lp.n_local];
            exps    = &rs.w2_expands;
            orig_va = rs.dn_w2_bank_va;
        }
    }

    void emit_single_tiles(const std::vector<TightSingleTile>& tiles) {
        const auto& chunks = plan.chunks;
        auto emit_x = [&](const TightSingleTile& t, TilePipe lead, uint8_t bank) {
            if (t.is_hot_hbm || t.expands == nullptr) return;
            const auto& exps = *t.expands;
            for (size_t j = 0u; j < exps.size(); ++j) {
                const TilePipe p = j == 0u ? lead : TilePipe::kExpandSibling;
                out.push_back(Launch{0u, &exps, j, t.orig_bank_va, t.bank_va, uint8_t(p), bank, 0, 0u, 0u, 0u});
            }
        };
        auto emit_t = [&](const TightSingleTile& t, TilePipe lead, uint8_t bank) {
            for (uint32_t ci = t.c_beg; ci < t.c_end; ++ci) {
                const TightMChunk& ch = chunks[ci];
                const int bi = tight_m_bucket_idx(ch.m_rows);
                const int tmpl = bi * 4 + (t.is_hot_hbm ? 2 : 0) + (t.is_up ? 1 : 0);
                const uint64_t a_va = t.is_up ? up_a_va(ch) : dn_a_va(ch);
                const uint64_t c_va = t.is_up ? up_c_va(ch, t.is_w3) : dn_c_va(ch);
                const TilePipe p = ci == t.c_beg ? lead : TilePipe::kMmeSibling;
                out.push_back(Launch{1u, nullptr, 0u, 0u, 0u, uint8_t(p), bank, tmpl, a_va, t.bank_va, c_va});
            }
        };
        for (size_t s = 0u; s < tiles.size();) {
            size_t e = s + 1u;
            if (tm_pipe_on && !tiles[s].is_hot_hbm && tiles[s].bank_va != 0ULL &&
                tiles[s].expands != nullptr && !tiles[s].expands->empty()) {
                while (e < tiles.size() && !tiles[e].is_hot_hbm && tiles[e].bank_va != 0ULL &&
                       tiles[e].expands != nullptr && !tiles[e].expands->empty() &&
                       tiles[e].bank_va != tiles[e - 1u].bank_va) {
                    ++e;
                }
            }
            const size_t n = e - s;
            if (n < 2u) {
                emit_x(tiles[s], TilePipe::kOff, 0u);
                emit_t(tiles[s], TilePipe::kOff, 0u);
            } else {
                auto bank_of = [](size_t i) noexcept -> uint8_t { return static_cast<uint8_t>((i & 1u) + 1u); };
                emit_x(tiles[s], TilePipe::kOff, bank_of(0u));
                emit_x(tiles[s + 1u], TilePipe::kExpandLead, bank_of(1u));
                for (size_t i = 0u; i < n; ++i) {
                    emit_t(tiles[s + i], i + 1u == n ? TilePipe::kMmeLead : TilePipe::kMmeSibling, bank_of(i));
                    if (i + 2u < n) emit_x(tiles[s + i + 2u], TilePipe::kExpandLead, bank_of(i + 2u));
                }
            }
            s = e;
        }
    }

    // compact_loop.hpp 4660-4687 (can_hot_up_s stands for use_hot_fp8_tight_m and the mask test).
    uint32_t up(uint32_t eg_beg, uint32_t eg_end, bool can_hot_up_s) {
        const auto& groups = plan.groups;
        const bool up_banks_ok = lp.up_bank_vas.size() >= 2u && lp.up_bank_vas[0] != 0ULL &&
                                 lp.up_bank_vas[1] != 0ULL && lp.up_bank_vas[0] != lp.up_bank_vas[1];
        uint32_t built_hot_hits = 0u;
        std::vector<TightSingleTile> up_tiles;
        up_tiles.reserve(size_t(eg_end - eg_beg) * 2u);
        for (uint32_t gi = eg_beg; gi < eg_end; ++gi) {
            const TightMExpertGroup& eg = groups[gi];
            if (can_hot_up_s) {
                const Hot& hot = lp.hot[eg.local_e];
                if (hot.on) {
                    up_tiles.push_back(TightSingleTile{nullptr, hot.w1_va, hot.w1_va,
                                                       eg.chunk_beg, eg.chunk_end, true, false, true});
                    up_tiles.push_back(TightSingleTile{nullptr, hot.w3_va, hot.w3_va,
                                                       eg.chunk_beg, eg.chunk_end, true, true, true});
                    ++built_hot_hits;
                    continue;
                }
            }
            const Exps* e1 = nullptr;
            const Exps* e3 = nullptr;
            uint64_t o1 = 0ULL, o3 = 0ULL;
            get_up_exp(eg.local_e, false, e1, o1);
            get_up_exp(eg.local_e, true, e3, o3);
            const uint64_t w1_va = up_banks_ok ? lp.up_bank_vas[0] : o1;
            const uint64_t w3_va = up_banks_ok ? lp.up_bank_vas[1] : o3;
            up_tiles.push_back(TightSingleTile{e1, w1_va, o1, eg.chunk_beg, eg.chunk_end, true, false, false});
            up_tiles.push_back(TightSingleTile{e3, w3_va, o3, eg.chunk_beg, eg.chunk_end, true, true, false});
        }
        emit_single_tiles(up_tiles);
        return built_hot_hits;
    }

    // compact_loop.hpp 5149-5171.
    void down(uint32_t dn_eg_beg, uint32_t dn_eg_end, bool can_hot_dn_s) {
        const auto& groups = plan.groups;
        const bool dn_banks_ok = lp.down_bank_vas.size() >= 2u && lp.down_bank_vas[0] != 0ULL &&
                                 lp.down_bank_vas[1] != 0ULL && lp.down_bank_vas[0] != lp.down_bank_vas[1];
        std::vector<TightSingleTile> dn_tiles;
        dn_tiles.reserve(dn_eg_end - dn_eg_beg);
        for (uint32_t gi = dn_eg_beg; gi < dn_eg_end; ++gi) {
            const TightMExpertGroup& eg = groups[gi];
            if (can_hot_dn_s) {
                const Hot& hot = lp.hot[eg.local_e];
                if (hot.on) {
                    dn_tiles.push_back(TightSingleTile{nullptr, hot.w2_va, hot.w2_va,
                                                       eg.chunk_beg, eg.chunk_end, false, false, true});
                    continue;
                }
            }
            const Exps* de = nullptr;
            uint64_t orig_va = 0ULL;
            get_dn_exp(eg.local_e, de, orig_va);
            const uint64_t want_va = (dn_banks_ok && orig_va != 0ULL)
                                         ? ((dn_tiles.size() & 1u) ? lp.down_bank_vas[1] : lp.down_bank_vas[0])
                                         : orig_va;
            dn_tiles.push_back(TightSingleTile{de, want_va, orig_va, eg.chunk_beg, eg.chunk_end, false, false, false});
        }
        emit_single_tiles(dn_tiles);
    }
};

// mme_dispatch.hpp 1226-1267 (mme_grouped_moe_decode op loop, the Qwen4 4 card decode step and GLM): template
// lookup by the caller's function, same keys, same order.
template <class TmplOf>
inline bool decode_ops(TmplOf&& tmpl_of, const banz_moe_mme::MoeGeometry& geom,
                       const banz_moe_mme::MoeBucketPlan& plan, const banz_moe_mme::GroupedMoeLayerAddrs& va,
                       ge::MmeDType mme_dt, bool rmw_down_direct, bool dual_out_down,
                       std::vector<banz_moe_mme::MmeOpItem>& gu_ops, std::vector<banz_moe_mme::MmeOpItem>& dn_ops) {
    using banz_moe_mme::MmeOpItem;
    const uint32_t H = geom.hidden_size;
    const uint32_t I = geom.inter_size;
    const uint32_t gu_n = geom.separate_gate_up ? I : (2u * I);
    const uint32_t in_eb = (mme_dt == ge::MmeDType::BF16) ? 2u : 1u;
    uint64_t gu_stride = 0ULL;
    uint64_t dn_stride = 0ULL;
    banz_moe_mme::compute_grouped_moe_weight_strides(geom, mme_dt, gu_stride, dn_stride);
    gu_ops.clear();
    dn_ops.clear();
    for (const auto& b : plan.buckets) {
        const ge::MmeShapeKey gk{b.m_pad, H, gu_n, mme_dt, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
        const auto* gt = tmpl_of(gk);
        const ge::MmeShapeKey dk{b.m_pad, I, H, mme_dt, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
        const auto* dt = tmpl_of(dk);
        if (!gt || !dt) return false;
        const uint64_t xa = va.x_bkt_va + static_cast<uint64_t>(b.slot_start) * H * in_eb;
        const uint64_t gc = va.gu_bkt_va + static_cast<uint64_t>(b.slot_start) * gu_n * 2ULL;
        gu_ops.push_back(MmeOpItem{gt, xa, va.w_gate_va + b.expert_id * gu_stride, gc, 0ULL, false, false});
        if (geom.separate_gate_up) {
            const uint64_t uc = va.up_bkt_va + static_cast<uint64_t>(b.slot_start) * gu_n * 2ULL;
            gu_ops.push_back(MmeOpItem{gt, xa, va.w_up_va + b.expert_id * gu_stride, uc, 0ULL, false, false});
        }
        const uint64_t ma = va.mid_bkt_va + static_cast<uint64_t>(b.slot_start) * I * in_eb;
        bool use_rmw = false;
        uint64_t dc = va.dn_bkt_va + static_cast<uint64_t>(b.slot_start) * H * 2ULL;
        if (rmw_down_direct && b.m_pad == 1u && b.count == 1u) {
            const int32_t tok = plan.slot_tok[b.slot_start];
            if (tok >= 0) {
                dc = va.out_va + static_cast<uint64_t>(tok) * H * 2ULL;
                use_rmw = true;
            }
        }
        const uint64_t c1 = dual_out_down ? (va.cout1_va + static_cast<uint64_t>(b.slot_start) * H * 2ULL) : 0ULL;
        dn_ops.push_back(MmeOpItem{dt, ma, va.w_down_va + b.expert_id * dn_stride, dc, c1, use_rmw, dual_out_down});
    }
    return true;
}

// mme_dispatch.hpp mme_grouped_moe_prefill at 1ed5bd4 (lines 1138 to 1164): the op loop without split K, verbatim.
template <class TmplOf>
inline bool prefill_ops(TmplOf&& tmpl_of, const banz_moe_mme::MoeGeometry& geom,
                        const banz_moe_mme::MoeBucketPlan& plan, const banz_moe_mme::GroupedMoeLayerAddrs& va,
                        ge::MmeDType mme_dt, std::vector<banz_moe_mme::MmeOpItem>& gu_ops,
                        std::vector<banz_moe_mme::MmeOpItem>& dn_ops) {
    using banz_moe_mme::MmeOpItem;
    const uint32_t H = geom.hidden_size;
    const uint32_t I = geom.inter_size;
    const uint32_t gu_n = geom.separate_gate_up ? I : (2u * I);
    const uint32_t in_eb = (mme_dt == ge::MmeDType::BF16) ? 2u : 1u;
    uint64_t gu_stride = 0ULL;
    uint64_t dn_stride = 0ULL;
    banz_moe_mme::compute_grouped_moe_weight_strides(geom, mme_dt, gu_stride, dn_stride);
    for (const auto& b : plan.buckets) {
        const ge::MmeShapeKey gk{b.m_pad, H, gu_n, mme_dt, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
        const auto* gt = tmpl_of(gk);
        if (!gt) return false;
        const ge::MmeShapeKey dk{b.m_pad, I, H, mme_dt, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
        const auto* dt = tmpl_of(dk);
        if (!dt) return false;
        const uint64_t xa = va.x_bkt_va + static_cast<uint64_t>(b.slot_start) * H * in_eb;
        const uint64_t gc = va.gu_bkt_va + static_cast<uint64_t>(b.slot_start) * gu_n * 2ULL;
        gu_ops.push_back(MmeOpItem{gt, xa, va.w_gate_va + b.expert_id * gu_stride, gc, 0ULL, false, false});
        if (geom.separate_gate_up) {
            const uint64_t uc = va.up_bkt_va + static_cast<uint64_t>(b.slot_start) * gu_n * 2ULL;
            gu_ops.push_back(MmeOpItem{gt, xa, va.w_up_va + b.expert_id * gu_stride, uc, 0ULL, false, false});
        }
        const uint64_t ma = va.mid_bkt_va + static_cast<uint64_t>(b.slot_start) * I * in_eb;
        const uint64_t dc = va.dn_bkt_va + static_cast<uint64_t>(b.slot_start) * H * 2ULL;
        dn_ops.push_back(MmeOpItem{dt, ma, va.w_down_va + b.expert_id * dn_stride, dc, 0ULL, false, false});
    }
    return true;
}

}  // namespace frozen_jobs
