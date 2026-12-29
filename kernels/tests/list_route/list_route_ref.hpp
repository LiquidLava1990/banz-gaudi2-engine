// CPU reference of the list route kernel (kernels/src/banz_list_route_i32.c), written from its contract, not from
// its code: what one step's expert picks make of the firmware job list's count, the ascending job order, the per
// job token tables and the slot row the combine reads. The test builds the expected bytes of every output region
// from this and compares them with the simulator's, bytes the kernel must not write included.
//
// Contract (one TPC, index space {1}):
//   picks       ids I32 and weights F32 [K, R]: pick k of row r; rows at or past the step's rows (step_rows I32 [1],
//               0..R) are not read; a negative id is an empty pick
//   placement   global expert g is local expert l on this card when g == base + l * stride, 0 <= l < n_local
//               (TP: base 0, stride 1, every expert local; EP blocked: base rank * n_local, stride 1;
//               EP strided: base rank, stride world); stride a power of 2 up to 4096
//   variants    I32 [5, V], V 1..8, the superset chain's M variants: M (ascending, 1..256 and at most M max), job
//               base, job stride, first row base, first row stride; local expert e in variant v is job
//               j = job base + e * job stride (< n_jobs) and its rows in the combine start at
//               first = row base + e * row stride (< 2^24); both strides at least 1 when n_local > 1
//   a routed local expert runs its variant of the smallest M that holds its count; its picks keep row order
//   (row r, then pick k)
//   list        I32 [16 + ceil(n_jobs / 2)]: count at element 0, ascending u16 job indices from byte 64; an odd
//               count leaves 0xFFFF in the u16 after the last index
//   tables      [M max, n_jobs]: for an active job j positions 0..M - 1: tok = row and w = weight bits of the
//               expert's picks in order, -1 and 0.0f past its count; inactive jobs are not written
//   slot_row    [k, r] for every r < R, k < top_k: first row of the pick's job + its position, -1 for a pick of
//               another card, an empty pick or a row at or past the step's rows
//   errors      the count is 0x80000000 | reason << 16 | min(n, 0xFFFF):
//               1 bad scalar, tensor size or step rows, 16 malformed variant table (n 0), 2 expert ids at or above
//               n_experts (n of them), 8 routed experts above the largest M (n of them): nothing else is written;
//               4 weights of this card's picks that are not finite (n of them): everything else is written as
//               without the error. A list shorter than one element gets nothing.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace lrref {

inline constexpr uint32_t kMaxRows = 256, kMaxK = 64, kMaxPicks = 2048, kMaxLocal = 512, kMaxJobs = 4096;
inline constexpr uint32_t kMaxVariants = 8;
inline constexpr int32_t kMaxStride = 4096;
inline constexpr uint32_t kMaxM = 256, kOrderByte = 64, kRowLimit = 1u << 24;
inline constexpr uint32_t kErrParam = 1, kErrId = 2, kErrWeight = 4, kErrTable = 8, kErrVariants = 16;

struct Dims {  // element counts of the tensors as the launch gives them
    uint32_t ids0 = 0, ids1 = 0, w0 = 0, w1 = 0, var0 = 5, var1 = 0, list0 = 0, tok0 = 0, tok1 = 0, tw0 = 0, tw1 = 0;
    uint32_t sr0 = 0, sr1 = 0, live0 = 1;
};

struct Launch {
    int32_t rows = 0, top_k = 0, n_experts = 0, n_local = 0, base = 0, stride = 1;
    int32_t step_rows = 0;          // the step_rows tensor's word
    Dims d;
    std::vector<int32_t> ids;       // [ids1][ids0]
    std::vector<uint32_t> w;        // weight bits [w1][w0]
    std::vector<int32_t> variants;  // [var1][var0]
};

struct Expected {  // byte images of the four output regions, pre-filled by the caller
    std::vector<uint8_t> list, tok, w, slot_row;
    uint32_t count_word = 0;
};

struct Variant {
    int64_t m, job_base, job_stride, row_base, row_stride;
};

inline uint32_t err_word(uint32_t reason, uint32_t n) { return 0x80000000u | (reason << 16) | std::min(n, 0xFFFFu); }
inline void put32(std::vector<uint8_t>& b, size_t at, uint32_t v) { std::memcpy(b.data() + at, &v, 4); }
inline bool pow2(int32_t v) { return v > 0 && (v & (v - 1)) == 0; }
inline uint32_t n_jobs(const Launch& l) { return std::min(l.d.tok1, l.d.tw1); }
inline uint32_t m_max(const Launch& l) { return std::min(l.d.tok0, l.d.tw0); }

inline bool params_ok(const Launch& l) {
    const Dims& d = l.d;
    if (l.rows < 1 || uint32_t(l.rows) > kMaxRows || l.top_k < 1 || uint32_t(l.top_k) > kMaxK) return false;
    if (uint32_t(l.rows) * uint32_t(l.top_k) > kMaxPicks) return false;
    if (l.n_experts < 1 || l.n_local < 1 || uint32_t(l.n_local) > kMaxLocal || l.base < 0) return false;
    if (!pow2(l.stride) || l.stride > kMaxStride) return false;
    const uint32_t k = uint32_t(l.top_k), r = uint32_t(l.rows), jobs = n_jobs(l);
    if (d.ids0 < k || d.ids1 < r || d.w0 < k || d.w1 < r || d.sr0 < k || d.sr1 < r || d.live0 < 1) return false;
    if (d.var0 < 5 || d.var1 < 1 || d.var1 > kMaxVariants || m_max(l) < 1) return false;
    if (jobs < 1 || jobs > kMaxJobs || d.list0 < 16 + (jobs + 1) / 2) return false;
    return l.step_rows >= 0 && l.step_rows <= l.rows;
}

inline std::vector<Variant> variants_of(const Launch& l) {
    std::vector<Variant> v;
    for (uint32_t i = 0; i < l.d.var1; ++i) {
        const int32_t* f = &l.variants[size_t(i) * l.d.var0];
        v.push_back({f[0], f[1], f[2], f[3], f[4]});
    }
    return v;
}

inline bool variants_ok(const Launch& l) {
    const std::vector<Variant> vs = variants_of(l);
    const int64_t last_e = l.n_local - 1, cap = std::min<int64_t>(kMaxM, m_max(l));
    for (size_t i = 0; i < vs.size(); ++i) {
        const Variant& v = vs[i];
        if (v.m < 1 || v.m > cap || (i > 0 && v.m <= vs[i - 1].m)) return false;
        if (v.job_base < 0 || v.job_stride < 0 || v.row_base < 0 || v.row_stride < 0) return false;
        if (last_e > 0 && (v.job_stride < 1 || v.row_stride < 1)) return false;
        if (v.job_base + last_e * v.job_stride >= int64_t(n_jobs(l))) return false;
        if (v.row_base + last_e * v.row_stride >= int64_t(kRowLimit)) return false;
    }
    return true;
}

// Global expert id -> local index on this card, -1 when another card holds it.
inline std::vector<int32_t> local_of(const Launch& l) {
    std::vector<int32_t> map(size_t(std::max(l.n_experts, 0)), -1);
    for (int64_t i = 0; i < l.n_local; ++i) {
        const int64_t g = int64_t(l.base) + i * int64_t(l.stride);
        if (g < l.n_experts) map[size_t(g)] = int32_t(i);
    }
    return map;
}

struct Pick {
    uint32_t k, r;
    int32_t local;  // -1: another card's or an empty pick
    uint32_t wbits;
};

// Picks of the step's rows in row order; returns how many ids are at or above n_experts.
inline uint32_t read_picks(const Launch& l, std::vector<Pick>& out) {
    const std::vector<int32_t> map = local_of(l);
    uint32_t bad = 0;
    for (uint32_t r = 0; r < uint32_t(l.step_rows); ++r) {
        for (uint32_t k = 0; k < uint32_t(l.top_k); ++k) {
            const int32_t g = l.ids[size_t(r) * l.d.ids0 + k];
            bad += g >= l.n_experts ? 1u : 0u;
            const int32_t loc = (g < 0 || g >= l.n_experts) ? -1 : map[size_t(g)];
            out.push_back({k, r, loc, l.w[size_t(r) * l.d.w0 + k]});
        }
    }
    return bad;
}

struct Chosen {
    uint32_t job, first, m;
};

// Writes the active jobs' columns and the slot row; returns the bad weight count.
inline uint32_t write_tables(const Launch& l, const std::vector<Pick>& picks,
                             const std::map<int32_t, std::vector<size_t>>& by_expert,
                             const std::map<int32_t, Chosen>& chosen, Expected& x) {
    uint32_t bad_w = 0;
    for (uint32_t r = 0; r < uint32_t(l.rows); ++r)
        for (uint32_t k = 0; k < uint32_t(l.top_k); ++k) put32(x.slot_row, (size_t(r) * l.d.sr0 + k) * 4, 0xFFFFFFFFu);
    for (const auto& [e, idx] : by_expert) {
        const Chosen& c = chosen.at(e);
        for (uint32_t pos = 0; pos < c.m; ++pos) {
            const bool real = pos < idx.size();
            const Pick* p = real ? &picks[idx[pos]] : nullptr;
            put32(x.tok, (size_t(c.job) * l.d.tok0 + pos) * 4, real ? p->r : 0xFFFFFFFFu);
            put32(x.w, (size_t(c.job) * l.d.tw0 + pos) * 4, real ? p->wbits : 0u);
            if (!real) continue;
            bad_w += (p->wbits & 0x7F800000u) == 0x7F800000u ? 1u : 0u;
            put32(x.slot_row, (size_t(p->r) * l.d.sr0 + p->k) * 4, c.first + pos);
        }
    }
    return bad_w;
}

inline void write_order(const std::map<int32_t, Chosen>& chosen, Expected& x) {
    std::vector<uint16_t> jobs;
    for (const auto& [e, c] : chosen) jobs.push_back(uint16_t(c.job));
    std::sort(jobs.begin(), jobs.end());
    if (jobs.size() % 2 != 0) jobs.push_back(0xFFFFu);
    std::memcpy(x.list.data() + kOrderByte, jobs.data(), jobs.size() * 2);
}

// The count word of sound picks and variants: chooses, writes everything, returns the count or an error word.
inline uint32_t route_sound(const Launch& l, const std::vector<Pick>& picks, Expected& x) {
    std::map<int32_t, std::vector<size_t>> by_expert;
    for (size_t i = 0; i < picks.size(); ++i)
        if (picks[i].local >= 0) by_expert[picks[i].local].push_back(i);
    const std::vector<Variant> vs = variants_of(l);
    std::map<int32_t, Chosen> chosen;
    uint32_t over = 0;
    for (const auto& [e, idx] : by_expert) {
        const auto it = std::find_if(vs.begin(), vs.end(), [&](const Variant& v) { return v.m >= int64_t(idx.size()); });
        if (it == vs.end()) ++over;
        else chosen[e] = {uint32_t(it->job_base + e * it->job_stride), uint32_t(it->row_base + e * it->row_stride),
                          uint32_t(it->m)};
    }
    if (over != 0) return err_word(kErrTable, over);
    const uint32_t bad_w = write_tables(l, picks, by_expert, chosen, x);
    write_order(chosen, x);
    return bad_w != 0 ? err_word(kErrWeight, bad_w) : uint32_t(chosen.size());
}

// Fills `x` (output images already holding the fill bytes) with every byte the kernel writes.
inline void route(const Launch& l, Expected& x) {
    std::vector<Pick> picks;
    if (!params_ok(l)) {
        x.count_word = err_word(kErrParam, 0);
    } else if (!variants_ok(l)) {
        x.count_word = err_word(kErrVariants, 0);
    } else {
        const uint32_t bad = read_picks(l, picks);
        x.count_word = bad != 0 ? err_word(kErrId, bad) : route_sound(l, picks, x);
    }
    if (l.d.list0 >= 1) put32(x.list, 0, x.count_word);
}

}  // namespace lrref
