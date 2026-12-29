// Planted faults for the list route simulator check: every one must end in the error count.
#pragma once

#include "list_route_gen.hpp"

namespace lrcase {

inline constexpr uint32_t kPickFaults = 10, kVariantFaults = 9, kParamFaults = 19;
inline constexpr uint32_t kFaultKinds = kPickFaults + kVariantFaults + kParamFaults;

// 1 to 5 picks get an id at or above the expert count, or this card's first pick and up to 4 others a weight that
// is not finite. Negative ids are empty picks, not faults.
inline void pick_fault(Rng& g, lrref::Launch& l, uint32_t kind) {
    const int32_t ids[] = {l.n_experts, l.n_experts + 1, std::numeric_limits<int32_t>::max(), 0x40000000};
    const uint32_t ws[] = {0x7FC00000u, 0x7F800001u, 0xFFC00000u, 0x7F800000u, 0xFF800000u};
    for (uint32_t n = 1 + pick(g, 5); n > 0; --n) {
        const bool first = n == 1;
        const size_t r = first ? 0 : pick(g, uint32_t(l.step_rows)), k = first ? 0 : pick(g, uint32_t(l.top_k));
        const uint32_t sub = kind == 9 ? pick(g, 9) : kind;
        if (sub < 4) l.ids[r * l.d.ids0 + k] = ids[sub];
        else l.w[r * l.d.w0 + k] = ws[sub - 4];
    }
}

// Picks of the busiest local expert among the step's rows.
inline uint32_t busiest_count(const lrref::Launch& l) {
    const std::vector<int32_t> map = local_of(l);
    std::vector<uint32_t> n(size_t(l.n_local), 0);
    for (uint32_t r = 0; r < uint32_t(l.step_rows); ++r)
        for (uint32_t k = 0; k < uint32_t(l.top_k); ++k) {
            const int32_t id = l.ids[size_t(r) * l.d.ids0 + k];
            const int32_t e = (id < 0 || id >= l.n_experts) ? -1 : map[size_t(id)];
            if (e >= 0) ++n[size_t(e)];
        }
    return *std::max_element(n.begin(), n.end());
}

// One variant one row short of the busiest expert's count, or one malformed variant entry.
inline void variant_fault(Rng& g, lrref::Launch& l, uint32_t kind) {
    const uint32_t nv = l.d.var1, v = pick(g, nv);
    int32_t* f = &l.variants[size_t(v) * l.d.var0];
    const int32_t cap = int32_t(std::min<uint32_t>(lrref::kMaxM, lrref::m_max(l)));
    switch (kind) {
    case 0: place_variants(l, {int32_t(busiest_count(l)) - 1}, (g() & 1u) != 0, 0); break;
    case 1: f[0] = 0; break;
    case 2: l.variants[size_t(nv - 1) * l.d.var0] = nv > 1 ? l.variants[size_t(nv - 2) * l.d.var0] : cap + 1; break;
    case 3: l.variants[size_t(nv - 1) * l.d.var0] = cap + 1; break;
    case 4: f[1] = int32_t(lrref::n_jobs(l)); break;
    case 5: f[2] = -1; break;
    case 6: f[3] = int32_t(lrref::kRowLimit); break;
    case 7: f[3] = -1; break;
    default: f[2] = 0; break;  // every expert on one job (n_local is at least 2 in the fault frames)
    }
}

// A parameter, a tensor size or the step's rows out of its range.
inline void param_fault(lrref::Launch& l, uint32_t kind) {
    lrref::Dims& d = l.d;
    switch (kind) {
    case 0: l.rows = 0; break;
    case 1: l.rows = int32_t(lrref::kMaxRows) + 1; break;
    case 2: l.top_k = 0; break;
    case 3: l.rows = 128, l.top_k = 17; break;
    case 4: l.stride = 3; break;
    case 5: l.n_local = 0; break;
    case 6: l.n_local = int32_t(lrref::kMaxLocal) + 1; break;
    case 7: l.base = -1; break;
    case 8: l.n_experts = 0; break;
    case 9: d.list0 = 15 + (lrref::n_jobs(l) + 1) / 2; break;
    case 10: d.var1 = lrref::kMaxVariants + 1; break;
    case 11: d.tok1 = d.tw1 = lrref::kMaxJobs + 1; break;
    case 12: d.ids1 = uint32_t(l.rows) - 1; break;
    case 13: d.sr0 = uint32_t(l.top_k) - 1; break;
    case 14: d.var0 = 4; break;
    case 15: l.step_rows = l.rows + 1; break;
    case 16: l.step_rows = -1; break;
    case 17: d.live0 = 0; break;
    default: l.stride = 2 * lrref::kMaxStride; break;
    }
}

// A routing with fault `kind` planted; `name` gets the fault's name.
inline Routing fault_routing(Rng& g, uint32_t kind, std::string& name) {
    static const char* const names[kFaultKinds] = {
        "id_end", "id_end1", "id_max", "id_big", "w_nan", "w_snan", "w_neg_nan", "w_inf", "w_neg_inf", "mixed",
        "over_m", "var_m0", "var_m_order", "var_m_over", "var_job_end", "var_job_stride_neg", "var_row_big",
        "var_row_neg", "var_job_stride0", "rows0", "rows257", "top_k0", "picks2176", "stride3", "local0", "local513",
        "base_neg", "experts0", "list_short", "variants9", "jobs4097", "ids_short", "slot_row_short",
        "variants_four_wide", "step_rows_over", "step_rows_neg", "step_rows_missing", "stride8192"};
    name = names[kind];
    Routing rt;
    do {  // two rows, two picks and two local experts or more, so a size one short is never 0
        rt = frame(g, kModels[pick(g, 8)], false, (g() & 1u) != 0);
    } while (rt.l.rows < 2 || rt.l.top_k < 2 || rt.l.n_local < 2);
    lrref::Launch& l = rt.l;
    l.step_rows = l.rows;
    one_expert_picks(g, l);
    l.ids[0] = l.ids[l.d.ids0] = l.base;  // local expert 0 has two picks, so weight and M faults have a target
    if (kind < kPickFaults) pick_fault(g, l, kind);
    else if (kind < kPickFaults + kVariantFaults) variant_fault(g, l, kind - kPickFaults);
    else param_fault(l, kind - kPickFaults - kVariantFaults);
    return rt;
}

}  // namespace lrcase
