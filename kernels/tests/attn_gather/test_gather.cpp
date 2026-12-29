// Bit-exact simulator test of the common gather attention kernel (banz_attn_gather_int4_bf16) in every card layout.
// Runs kernel A (reference) and kernel B (candidate) box by box on the same inputs in the vendor TPC functional
// simulator and compares every byte of out_bf16, out_part, m_part and l_part, including bytes no box may write.
// Prints bundles per box and per TPC (boxes dealt to 24 TPCs in index-space order, dim 0 fastest).
// The case list began as the engine lane's test_skv.cpp; the layouts (heads per KV head, KV heads a card) and the
// positions up to 262,144 a chat are new.
//
// usage: test_gather <libtpcsim.so> <A.o> [B.o|-] [case-filter] [close]
// close: B is compared by its error against a double precision result instead of byte by byte
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>

#include "tpcsim.hpp"

namespace {

constexpr uint32_t kD = 256;

struct Case {
    std::string name;
    uint32_t B = 8, S = 3, k_sparse = 2048, max_seq = 49152, max_batch = 2, flags = 5;
    std::vector<int32_t> seq_lens;  // per row
    int32_t slot = 1;
    uint32_t seed = 1;
    bool junk_idx = false;          // -1 and out-of-range entries in idx_table
    bool finalize = false;          // also run the mode-1 cross-split finalize on the partials
    std::vector<int32_t> slots;     // per row slot ids; empty: every row uses `slot`
    bool special = false;           // engine lane: signed zero scales and Q heads, so outputs carry -0 and +0
    float peak = 1.0f;              // factor on the K scales: 0 gives equal weights, 1 nearly flat ones, 40 sharp ones
    bool infinite = false;          // K scale of row 0's last position is +inf: some of its heads have no finite result
    uint32_t gqa = 8, hkv = 2;      // query heads per KV head and KV heads of one card
    uint32_t hq() const { return gqa * hkv; }
};

// Engine lane (cut 1, loads ahead): K and V scales of -0 and +0 on a spread of slab rows, and one Q head of each
// row all -0 (so its logits are signed zeros), next to normal values.
void add_special(tsim::Memory& m, int r_q, int r_ks, int r_vs, const Case& c) {
    auto* q = reinterpret_cast<uint16_t*>(m.regions[size_t(r_q)].data());
    for (uint32_t b = 0; b < c.B; ++b)
        for (uint32_t d = 0; d < kD; ++d) q[(size_t(b) * c.hq() + (3u + (b % 2u) * 8u) % c.hq()) * kD + d] = 0x8000u;
    auto* ks = reinterpret_cast<float*>(m.regions[size_t(r_ks)].data());
    auto* vs = reinterpret_cast<float*>(m.regions[size_t(r_vs)].data());
    const size_t n = m.regions[size_t(r_ks)].bytes / 4;
    for (size_t i = 0; i < n; i += 7) ks[i] = (i % 2 == 0) ? -0.0f : 0.0f;
    for (size_t i = 3; i < n; i += 5) vs[i] = (i % 2 == 0) ? 0.0f : -0.0f;
}

struct Bench {
    tsim::Memory mem;
    tsim::Launch launch;
    std::vector<int> outs;  // regions compared between kernels
};

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

int add_f32(tsim::Memory& m, size_t n, std::mt19937& g, float lo, float hi) {
    const int r = m.add(n * 4, false, 0);
    std::uniform_real_distribution<float> d(lo, hi);
    auto* p = reinterpret_cast<float*>(m.regions[size_t(r)].data());
    for (size_t i = 0; i < n; ++i) p[i] = d(g);
    return r;
}

// Each row picks k distinct positions below its seq_len: a shared recent window plus random older
// tokens, in random order (the kernel must not rely on any order); optional junk entries.
std::vector<int32_t> make_idx(const Case& c, std::mt19937& g) {
    std::vector<int32_t> idx(size_t(c.k_sparse) * c.B, -1);
    for (uint32_t b = 0; b < c.B; ++b) {
        const int32_t sl = c.seq_lens[b];
        std::vector<int32_t> pick;
        for (int32_t p = std::max(0, sl - 512); p < sl; ++p) pick.push_back(p);
        while (pick.size() < c.k_sparse && int32_t(pick.size()) < sl) {
            const int32_t p = int32_t(g() % uint32_t(sl));
            if (std::find(pick.begin(), pick.end(), p) == pick.end()) pick.push_back(p);
        }
        std::shuffle(pick.begin(), pick.end(), g);
        for (size_t i = 0; i < pick.size() && i < c.k_sparse; ++i) idx[size_t(b) * c.k_sparse + i] = pick[i];
        if (c.junk_idx) {
            idx[size_t(b) * c.k_sparse + 7] = -1;
            idx[size_t(b) * c.k_sparse + 300] = sl + 5;
        }
    }
    return idx;
}

tsim::Tensor ten(int region, tsim::Dt dt, std::initializer_list<uint32_t> dims) {
    tsim::Tensor t;
    t.region = region;
    t.dt = dt;
    t.rank = uint32_t(dims.size());
    size_t i = 0;
    for (uint32_t d : dims) t.size[i++] = d;
    return t;
}

void build(Bench& bn, const Case& c) {
    std::mt19937 g(c.seed);
    auto& m = bn.mem;
    const uint32_t rows = c.max_seq * c.max_batch;
    const int r_q = m.add(size_t(kD) * c.hq() * c.B * 2, false, 0);
    auto* q = reinterpret_cast<uint16_t*>(m.regions[size_t(r_q)].data());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < size_t(kD) * c.hq() * c.B; ++i) q[i] = to_bf16(nd(g));
    int r_kv[2];
    for (int& r : r_kv) {
        r = m.add(size_t(128) * c.hkv * rows, false, 0);
        for (size_t i = 0; i < size_t(128) * c.hkv * rows; ++i) m.regions[size_t(r)].data()[i] = uint8_t(g());
    }
    const int r_ks = add_f32(m, size_t(c.hkv) * rows, g, 0.002f * c.peak, 0.05f * c.peak);
    const int r_vs = add_f32(m, size_t(c.hkv) * rows, g, 0.002f, 0.05f);
    if (c.special) add_special(m, r_q, r_ks, r_vs, c);
    if (c.infinite)
        reinterpret_cast<float*>(m.regions[size_t(r_ks)].data())[(size_t(c.slot) * c.max_seq + size_t(c.seq_lens[0]) - 1) * c.hkv] =
            std::numeric_limits<float>::infinity();
    if (c.seq_lens.size() != c.B || (!c.slots.empty() && c.slots.size() != c.B)) {
        std::printf("case %s: seq_lens and slots need one entry per row (B=%u)\n", c.name.c_str(), c.B);
        std::exit(2);
    }
    const size_t meta_bytes = std::max<size_t>(64, size_t(4) * c.B);
    const int r_slot = m.add(meta_bytes, false, 0), r_sl = m.add(meta_bytes, false, 0);
    for (uint32_t b = 0; b < c.B; ++b) {
        reinterpret_cast<int32_t*>(m.regions[size_t(r_slot)].data())[b] = c.slots.empty() ? c.slot : c.slots[b];
        reinterpret_cast<int32_t*>(m.regions[size_t(r_sl)].data())[b] = c.seq_lens[b];
    }
    const uint32_t ks = c.k_sparse > 0 ? c.k_sparse : 16u;
    const int r_idx = m.add(size_t(ks) * c.B * 4, false, 0);
    if (c.k_sparse > 0) {
        const auto idx = make_idx(c, g);
        std::memcpy(m.regions[size_t(r_idx)].data(), idx.data(), idx.size() * 4);
    }
    const int r_out = m.add(size_t(kD) * c.hq() * c.B * 2, true, 0x5A);
    const int r_part = m.add(size_t(kD) * c.S * c.hq() * c.B * 4, true, 0x5A);
    const int r_m = m.add(size_t(c.S) * c.hq() * c.B * 4, true, 0x5A);
    const int r_l = m.add(size_t(c.S) * c.hq() * c.B * 4, true, 0x5A);
    using tsim::Dt;
    bn.launch.tensors = {ten(r_q, Dt::BF16, {kD, c.hq(), c.B}), ten(r_kv[0], Dt::U8, {128, c.hkv, rows}),
                         ten(r_ks, Dt::F32, {c.hkv, rows}), ten(r_kv[1], Dt::U8, {128, c.hkv, rows}),
                         ten(r_vs, Dt::F32, {c.hkv, rows}), ten(r_slot, Dt::I32, {c.B}),
                         ten(r_sl, Dt::I32, {c.B}),
                         c.k_sparse > 0 ? ten(r_idx, Dt::I32, {c.k_sparse, c.B}) : ten(r_idx, Dt::I32, {16}),
                         ten(r_out, Dt::BF16, {kD, c.hq(), c.B}), ten(r_part, Dt::F32, {kD, c.S, c.hq(), c.B}),
                         ten(r_m, Dt::F32, {c.S, c.hq(), c.B}), ten(r_l, Dt::F32, {c.S, c.hq(), c.B})};
    uint32_t scale_bits;
    const float scale = 0.0625f;
    std::memcpy(&scale_bits, &scale, 4);
    bn.launch.srfs = {scale_bits, 0u, c.S, c.gqa, c.max_seq, c.k_sparse, c.flags};
    bn.launch.grid = {c.hkv, c.S, c.B, 1, 1};
    bn.outs = {r_out, r_part, r_m, r_l};
}

struct BoxRun {
    std::vector<uint64_t> per_box;
    uint64_t tpc_max = 0;
};

// Mode 1 (cross-split finalize) over the partials of a mode-0 run: grid {H_q, 1, B}.
void to_mode1(Bench& bn, const Case& c) {
    bn.launch.srfs[1] = 1u;
    bn.launch.srfs[5] = 0u;
    bn.launch.grid = {c.hq(), 1, bn.launch.grid[2], 1, 1};
}

// Every box once; per-TPC totals use the 24-way deal of the linear box order.
BoxRun run_boxes(const tsim::Api& api, Bench& bn, const std::vector<uint8_t>& text) {
    BoxRun br;
    bn.mem.text = &text;
    const auto& gr = bn.launch.grid;
    for (uint32_t b = 0; b < gr[2]; ++b)
        for (uint32_t s = 0; s < gr[1]; ++s)
            for (uint32_t h = 0; h < gr[0]; ++h)
                br.per_box.push_back(tsim::run_box(api, bn.mem, text, bn.launch, {int(h), int(s), int(b), 0, 0},
                                                   {1, 1, 1, 1, 1}, nullptr));
    bn.mem.text = nullptr;
    const size_t n = br.per_box.size(), tpcs = 24;
    for (size_t t = 0; t < tpcs && t < n; ++t) {
        uint64_t sum = 0;
        for (size_t i = n * t / std::min(n, tpcs); i < n * (t + 1) / std::min(n, tpcs); ++i) sum += br.per_box[i];
        br.tpc_max = std::max(br.tpc_max, sum);
    }
    return br;
}

size_t diff_bytes(const Bench& a, const Bench& b, size_t* first) {
    size_t n = 0;
    *first = SIZE_MAX;
    for (int r : a.outs) {
        const auto& ra = a.mem.regions[size_t(r)];
        const auto& rb = b.mem.regions[size_t(r)];
        for (size_t i = 0; i < ra.bytes; ++i) {
            if (ra.data()[i] == rb.data()[i]) continue;
            if (*first == SIZE_MAX) *first = (size_t(r) << 32) | i;
            ++n;
        }
    }
    return n;
}

bool clean(const Bench& bn) {
    bool ok = bn.mem.violations.empty();
    for (const auto& r : bn.mem.regions) ok = ok && r.guards_ok();
    for (const auto& v : bn.mem.violations) std::printf("    VIOLATION %s\n", v.c_str());
    return ok;
}

std::vector<Case> cases() {
    auto rows = [](uint32_t b, int32_t base) {
        std::vector<int32_t> v(b);
        std::iota(v.begin(), v.end(), base);
        return v;
    };
    std::vector<Case> cs;
    cs.push_back({"b8_sparse_swz", 8, 3, 2048, 49152, 2, 5, rows(8, 40000), 1, 11, false, true});
    cs.push_back({"b4_sparse_swz", 4, 3, 2048, 49152, 2, 5, rows(4, 40000), 1, 12, false, true});
    cs.push_back({"b1_sparse_swz", 1, 12, 2048, 49152, 2, 5, rows(1, 40000), 1, 13, false, true});
    // Direct decode passes flags 1 (no slot ids) for one row: the row reads slot 0.
    cs.push_back({"b1_direct_decode_flags1", 1, 12, 2048, 49152, 2, 1, rows(1, 40000), 1, 24, false, true});
    cs.push_back({"b8_sparse_swz_junk", 8, 3, 2048, 49152, 2, 5, rows(8, 30000), 0, 19, true, false});
    cs.push_back({"b8_sparse_lin_junk", 8, 3, 2048, 49152, 2, 4, rows(8, 30000), 0, 14, true, false});
    cs.push_back({"b2_sparse_short", 2, 6, 2048, 49152, 2, 5, {1500, 1501}, 1, 15, false, true});
    cs.push_back({"b8_dense_1k", 8, 3, 0, 49152, 2, 5, rows(8, 1000), 1, 16, false, false});
    cs.push_back({"b1_dense_s12", 1, 12, 0, 49152, 2, 5, {2000}, 1, 20, false, true});
    cs.push_back({"b4_sparse_zero_row", 4, 3, 2048, 49152, 2, 5, {40000, 0, 40002, 5}, 1, 17, false, false});
    cs.push_back({"b16_direct", 16, 1, 2048, 49152, 2, 5, rows(16, 40000), 1, 18, false, false});
    cs.push_back({"b1_force_partial", 1, 1, 2048, 49152, 2, 13, {40000}, 1, 21, false, false});
    cs.push_back({"b2_no_slot_ids", 2, 6, 2048, 49152, 2, 1, {40000, 30000}, 0, 22, false, false});
    cs.push_back({"b2_negative_slot", 2, 6, 2048, 49152, 2, 5, {40000, 40001}, -1, 23, false, false});
    // Verify of 8 users with 4 tokens each (B=8 K=4): 32 rows, one split, dense (the runner passes
    // k_sparse 0 when B > 1), the 4 rows of a user share its slot and see lengths L+1 .. L+4.
    // A negative L is a padded user (length 0).
    auto verify = [](const char* name, const std::vector<int32_t>& lens, const std::vector<int32_t>& slots,
                     uint32_t seed) {
        Case c{name, 32, 1, 0, 2048, 8, 5, {}, 0, seed, false, false, {}};
        for (uint32_t r = 0; r < 32; ++r) {
            c.seq_lens.push_back(lens[r / 4] < 0 ? 0 : lens[r / 4] + 1 + int32_t(r % 4));
            c.slots.push_back(slots[r / 4]);
        }
        return c;
    };
    // Five fresh chats of 30 to 44 tokens on slots 3 to 7 next to three longer ones, as in the
    // release hang (web GW_QWEN4_RC_HANG_8USERS).
    cs.push_back(verify("b32_verify_dense", {30, 31, 43, 44, 1500, 1520, 610, 1019}, {6, 7, 4, 3, 5, 0, 1, 2}, 25));
    // A padded user, a negative slot, lengths around the 32-token chunk rule, and a user ending on
    // the last row of the KV slab.
    cs.push_back(verify("b32_verify_edges", {-1, 28, 29, 2044, 0, 1, 2, 31}, {0, 1, -1, 7, 2, 3, 4, 5}, 26));
    // 32 users in one decode step at a sparse length: 32 rows, one split, every row its own slot.
    Case b32{"b32_sparse_s1", 32, 1, 2048, 4096, 32, 5, rows(32, 3000), 0, 27, false, false, {}};
    for (int32_t r = 0; r < 32; ++r) b32.slots.push_back(31 - r);
    cs.push_back(b32);
    // Engine lane (cut 1, loads ahead): signed zeros; lists shorter than 8 tokens a box; widths around the
    // 32-token chunk rule; a pick count that is no multiple of 8 (the last tokens of each box); dense odd lengths.
    Case special{"b8_ahead_signed_zeros", 8, 3, 2048, 49152, 2, 5, rows(8, 40000), 1, 31, false, true, {}};
    special.special = true;
    cs.push_back(special);
    cs.push_back({"b6_ahead_short_lists", 6, 3, 2048, 49152, 2, 5, {1, 2, 3, 5, 7, 9}, 1, 32, false, true, {}});
    cs.push_back({"b6_ahead_box_edges", 6, 3, 2048, 49152, 2, 5, {95, 96, 97, 103, 104, 105}, 1, 33, false, true, {}});
    cs.push_back({"b8_ahead_k2045_tail", 8, 3, 2045, 49152, 2, 5, rows(8, 40000), 1, 34, false, true, {}});
    cs.push_back({"b4_ahead_dense_odd", 4, 3, 0, 49152, 2, 5, {1, 17, 1001, 2047}, 1, 35, false, true, {}});
    // Every card layout: one KV head a card with 8 (TP2), 4 (TP4, EP4) and 2 (TP8, EP8) query heads, and 1 for the
    // smallest share the kernel takes; one chat, four chats, merged splits, signed zeros and skipped keys.
    for (const uint32_t gqa : {8u, 4u, 2u, 1u}) {
        const std::string h = "layout_1x" + std::to_string(gqa);
        const auto add = [&](Case c, bool special) {
            c.name = h + c.name;
            c.gqa = gqa, c.hkv = 1, c.special = special;
            cs.push_back(c);
        };
        add({"_b1_s24", 1, 24, 2048, 49152, 2, 5, rows(1, 40000), 1, 40 + gqa, false, true, {}}, false);
        add({"_b4_s6_zeros", 4, 6, 2048, 49152, 2, 5, rows(4, 40000), 1, 50 + gqa, false, true, {}}, true);
        add({"_b4_junk_direct", 4, 1, 2048, 49152, 2, 5, rows(4, 30000), 0, 60 + gqa, true, false, {}}, false);
        add({"_b3_dense", 3, 8, 0, 4096, 2, 5, {1, 400, 2047}, 1, 70 + gqa, false, true, {}}, false);
    }
    // Sharp weights: a few keys carry the sum, so an error in a logit shows in the output.
    for (const uint32_t gqa : {8u, 4u, 2u}) {
        Case c{"sharp_1x" + std::to_string(gqa), 4, 6, 2048, 49152, 2, 5, rows(4, 40000), 1, 90 + gqa, false, true, {}};
        c.gqa = gqa, c.hkv = 1, c.peak = 40.0f;
        cs.push_back(c);
    }
    // Equal weights (every logit 0), and one infinite logit in row 0 that no other row picks.
    for (const uint32_t gqa : {8u, 4u, 2u}) {
        Case c{"even_1x" + std::to_string(gqa), 4, 6, 2048, 49152, 2, 5, rows(4, 40000), 1, 100 + gqa, false, true, {}};
        c.gqa = gqa, c.hkv = 1, c.peak = 0.0f;
        cs.push_back(c);
        c.name = "inf_1x" + std::to_string(gqa), c.peak = 1.0f, c.infinite = true;
        c.seq_lens = {40000, 39000, 38000, 37000};
        cs.push_back(c);
    }
    // 8 chats of 262,144 positions each, the last chat's picks at the very end of a 2,097,152 row cache.
    for (const uint32_t gqa : {8u, 4u, 2u}) {
        Case c{"far_1x" + std::to_string(gqa), 2, 12, 2048, 262144, 8, 5, {262144, 262143}, 0, 80 + gqa, false, true, {7, 3}};
        c.gqa = gqa, c.hkv = 1;
        cs.push_back(c);
    }
    return cs;
}

// A filter is a comma list of name parts; a part starting with '!' drops matching cases. Empty keeps every case.
bool selected(const std::string& name, const std::string& filter) {
    bool any_keep = false, kept = false;
    size_t at = 0;
    while (at <= filter.size() && !filter.empty()) {
        const size_t end = std::min(filter.find(',', at), filter.size());
        const std::string part = filter.substr(at, end - at);
        at = end + 1;
        if (part.empty()) continue;
        const bool drop = part[0] == '!';
        const bool hit = name.find(drop ? part.substr(1) : part) != std::string::npos;
        if (drop && hit) return false;
        any_keep = any_keep || !drop;
        kept = kept || (!drop && hit);
    }
    return !any_keep || kept;
}

float from_bf16(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <typename T>
const T* data_of(const Bench& bn, size_t tensor) {
    return reinterpret_cast<const T*>(bn.mem.regions[size_t(bn.launch.tensors[tensor].region)].data());
}

// Attention of one row and head in double precision from the launch's own inputs: the 256 output values.
// Byte i of a packed row holds dimension i in its low nibble and dimension 128 + i in its high one.
std::vector<double> exact_head(const Bench& bn, const Case& c, uint32_t b, uint32_t h) {
    const uint16_t* q = data_of<uint16_t>(bn, 0) + (size_t(b) * c.hq() + h) * kD;
    const uint32_t kv_h = h / c.gqa;
    const int64_t slot = (c.flags & 4u) != 0u ? data_of<int32_t>(bn, 5)[b] : int64_t(b), len = c.seq_lens[b];
    std::vector<std::array<double, 2>> keys;  // slab row, logit
    const int64_t entries = c.k_sparse > 0 ? int64_t(c.k_sparse) : len;
    const auto value = [&](size_t tensor, int64_t row, uint32_t d) {
        const uint8_t raw = data_of<uint8_t>(bn, tensor)[(size_t(row) * c.hkv + kv_h) * 128 + d % 128];
        const int nibble = d < 128 ? raw & 15 : raw >> 4;
        return double(nibble < 8 ? nibble : nibble - 16);
    };
    double top = -1e300;
    for (int64_t i = 0; i < entries; ++i) {
        const int64_t pos = c.k_sparse > 0 ? data_of<int32_t>(bn, 7)[size_t(b) * c.k_sparse + size_t(i)] : i;
        if (pos < 0 || pos >= len || slot < 0) continue;
        const int64_t row = slot * c.max_seq + pos;
        double dot = 0;
        for (uint32_t d = 0; d < kD; ++d) dot += double(from_bf16(q[d])) * value(1, row, d);
        keys.push_back({double(row), dot * data_of<float>(bn, 2)[size_t(row) * c.hkv + kv_h] * 0.0625});
        top = std::max(top, keys.back()[1]);
    }
    std::vector<double> out(kD, 0.0);
    double sum = 0;
    for (const auto& key : keys) {
        const int64_t row = int64_t(key[0]);
        const double w = std::exp(key[1] - top), wv = w * data_of<float>(bn, 4)[size_t(row) * c.hkv + kv_h];
        sum += w;
        for (uint32_t d = 0; d < kD; ++d) out[d] += wv * value(3, row, d);
    }
    for (double& v : out) v = keys.empty() ? 0.0 : v / sum;
    return out;
}

struct Error { double mean = 0, worst = 0; };

// Relative error (length of the difference over length of the exact output) of the BF16 outputs over rows and heads.
Error error_of(const Bench& bn, const Case& c) {
    Error e;
    for (uint32_t b = 0; b < c.B; ++b) {
        for (uint32_t h = 0; h < c.hq(); ++h) {
            const auto want = exact_head(bn, c, b, h);
            const uint16_t* got = data_of<uint16_t>(bn, 8) + (size_t(b) * c.hq() + h) * kD;
            if (!std::isfinite(want[0])) {  // no finite result: the kernel must not make one up
                e.worst = std::isfinite(from_bf16(got[0])) ? 1e300 : e.worst;
                continue;
            }
            double diff = 0, size = 0;
            for (uint32_t d = 0; d < kD; ++d) {
                diff += std::pow(double(from_bf16(got[d])) - want[d], 2);
                size += want[d] * want[d];
            }
            const double rel = size > 0 ? std::sqrt(diff / size) : std::sqrt(diff);
            e.mean += rel / (c.B * c.hq());
            e.worst = std::max(e.worst, rel == rel ? rel : 1e300);
        }
    }
    return e;
}

// The block form may differ from the reference in rounding only: its error against the exact result stays within twice
// the reference's own (both end in BF16).
bool close_enough(const Bench& a, const Bench& b, const Case& c) {
    const Error ea = error_of(a, c), eb = error_of(b, c);
    const bool ok = eb.mean <= 2.0 * ea.mean + 1e-9 && eb.worst <= 2.0 * ea.worst + 1e-9;
    std::printf("    error to exact, mean and worst: A %.6g %.6g  B %.6g %.6g %s\n", ea.mean, ea.worst, eb.mean, eb.worst,
                ok ? "CLOSE" : "FAR");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_gather <libtpcsim.so> <A.o> [B.o|-] [filter] [close]\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto text_a = tsim::elf_text(argv[2]);
    const bool have_b = argc > 3 && std::string(argv[3]) != "-";
    const auto text_b = have_b ? tsim::elf_text(argv[3]) : std::vector<uint8_t>{};
    const std::string filter = argc > 4 ? argv[4] : "";
    const bool by_error = argc > 5 && std::string(argv[5]) == "close";
    int failures = 0;
    for (Case c : cases()) {
        if (!selected(c.name, filter)) continue;
        c.finalize = c.finalize || (by_error && (c.S > 1 || (c.flags & 8u) != 0u));
        Bench a, b;
        build(a, c);
        const BoxRun ra = run_boxes(api, a, text_a);
        if (c.finalize) {
            to_mode1(a, c);
            run_boxes(api, a, text_a);
        }
        std::printf("case %s B=%u S=%u k=%u flags=%u\n  A: tpc_max=%llu box0=%llu clean=%d\n", c.name.c_str(), c.B,
                    c.S, c.k_sparse, c.flags, (unsigned long long)ra.tpc_max, (unsigned long long)ra.per_box[0],
                    int(clean(a)));
        failures += clean(a) ? 0 : 1;
        std::fflush(stdout);
        if (!have_b) continue;
        build(b, c);
        const BoxRun rb = run_boxes(api, b, text_b);
        if (c.finalize) {
            to_mode1(b, c);
            run_boxes(api, b, text_b);
        }
        if (by_error) {
            const bool ok = close_enough(a, b, c) && clean(b);
            std::printf("  B: tpc_max=%llu box0=%llu %s\n", (unsigned long long)rb.tpc_max,
                        (unsigned long long)rb.per_box[0], ok ? "OK" : "WRONG");
            failures += ok ? 0 : 1;
            std::fflush(stdout);
            continue;
        }
        size_t first = 0;
        const size_t nd = diff_bytes(a, b, &first);
        std::printf("  B: tpc_max=%llu box0=%llu clean=%d diff_bytes=%zu %s\n", (unsigned long long)rb.tpc_max,
                    (unsigned long long)rb.per_box[0], int(clean(b)), nd, nd == 0 ? "EXACT" : "MISMATCH");
        if (nd != 0) std::printf("    first diff region=%zu byte=%zu\n", first >> 32, first & 0xffffffffu);
        failures += (nd == 0 && clean(b)) ? 0 : 1;
        std::fflush(stdout);
    }
    std::printf("RESULT %s failures=%d\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
