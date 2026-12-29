// Simulator check of one position of the drafter pair walk over the whole vocabulary on one card:
// banz_pair_walk_part_f32 (each box's best word of the card's part after the word before) then
// banz_pair_walk_slot_f32 (the card's exchange slot), byte for byte against the core host form
// (engine/src/core/drafts/full_walk.cpp: pick_slot, part_best, the slot), at 1, 2, 4 and 8 cards, 1 to 24 chats,
// step 0 (anchor or no anchor) and later steps (winner, ties, a stopped chat), parts not a multiple of 64 words,
// words without a finite logit and words that tie on score (the lower id wins). The whole box space as one box
// (seed 0) and one box a part (seed 1). Form fp8: banz_pair_walk_part_fp8 and banz_pair_walk_slot_fp8 on the FP8_143
// tables (core quantize_pairs_fp8, codes in the FP8 card order of core fp8_card_rows, one FP32 scale a word) against
// the core FP8 host form; the tables hold values that code as 0x80 (minus zero) and as FP8 subnormals.
// Form wide: banz_pair_walk_part_wide (words across the lanes, core wide_card_rows) with the fp8 slot kernel, same core form.
// usage: test_pair_walk <libtpcsim.so> <part.o> <slot.o> <case> <seed> [bf16|fp8|wide]   (no arguments: the case names)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "../sim_ab.hpp"
#include "banz/core/drafts/full_walk.hpp"

namespace {

namespace fw = banz::core::drafts;
constexpr uint32_t kRank = 256u, kSlot = 258u, kRowsPerChat = 5u;
constexpr float    kInf  = std::numeric_limits<float>::infinity();

struct Case {
    const char* name;
    uint32_t    vocab, world, card, chats, step, parts;
    bool        flat = false;  // every finite logit 0: a score is the pair term itself, so its last bits show
};

const Case kCases[] = {
    {"w4_c1_s0", 4000u, 4u, 1u, 1u, 0u, 16u},   {"w4_c3_s0", 4000u, 4u, 0u, 3u, 0u, 16u},
    {"w4_c3_s1", 4000u, 4u, 2u, 3u, 1u, 16u},   {"w4_c24_s4", 4000u, 4u, 3u, 24u, 4u, 16u},
    {"w1_c2_s1", 1500u, 1u, 0u, 2u, 1u, 24u},   {"w2_c12_s2", 2000u, 2u, 1u, 12u, 2u, 24u},
    {"w8_c5_s1", 4000u, 8u, 7u, 5u, 1u, 8u},    {"w8_c16_s3", 4000u, 8u, 0u, 16u, 3u, 8u},
    {"w4_c8_flat", 4000u, 4u, 2u, 8u, 1u, 8u, true}, {"w2_c4_flat", 4000u, 2u, 1u, 4u, 3u, 24u, true}};

float bf16_round(float f) {
    const uint32_t b = uint32_t(simab::to_bf16(f)) << 16;
    float          o;
    std::memcpy(&o, &b, 4);
    return o;
}

struct Data {
    std::vector<float> pred, succ, logits, prev;  // tables [V][256]; logits [R][P]; prev [C][W][258]
    fw::VocabPart      part;
    banz::spec::PairTables tables() const { return {pred.data(), succ.data(), kRank, uint32_t(pred.size() / kRank)}; }
};

// Twin words 3 and 9 of the part score the same after any word (equal succ rows, equal logits).
Data make_data(const Case& c, uint32_t seed) {
    std::mt19937 g(4242u + seed * 977u + c.chats * 31u + c.world);
    Data         d;
    d.part = fw::vocab_part(c.vocab, c.world, c.card);
    d.pred.resize(size_t(c.vocab) * kRank), d.succ.resize(size_t(c.vocab) * kRank);
    auto rnd = [&g](int lo) { return bf16_round(std::ldexp(std::uniform_real_distribution<float>(-1.f, 1.f)(g), std::uniform_int_distribution<int>(lo, 0)(g))); };
    for (float& x : d.pred) x = rnd(-3);
    for (float& x : d.succ) x = rnd(-3);
    for (size_t i = 5u; i < d.pred.size(); i += 997u) d.pred[i] = d.succ[i] = -bf16_round(1.0e-9f);  // FP8 code 0x80
    std::memcpy(&d.succ[size_t(d.part.first + 9u) * kRank], &d.succ[size_t(d.part.first + 3u) * kRank], kRank * 4u);
    const uint32_t rows = c.chats * kRowsPerChat;
    d.logits.resize(size_t(rows) * d.part.count);
    for (uint32_t r = 0u; r < rows; ++r) {
        float* row = &d.logits[size_t(r) * d.part.count];
        for (uint32_t w = 0u; w < d.part.count; ++w) row[w] = std::uniform_real_distribution<float>(-2.f, 2.f)(g);
        row[3] = row[9] = 9.0f;
        if (c.flat) std::fill(row, row + d.part.count, 0.0f);
        row[(r * 37u) % d.part.count] = -kInf;
        row[(r * 53u + 1u) % d.part.count] = std::numeric_limits<float>::quiet_NaN();
        row[(r * 71u + 2u) % d.part.count] = kInf;
    }
    return d;
}

void put_slot(Data& d, uint32_t at, float score, int32_t id) {
    float* s = &d.prev[size_t(at) * kSlot];
    s[0] = score, s[1] = float(id);
    if (id >= 0) std::memcpy(s + 2, &d.pred[size_t(id) * kRank], kRank * 4u);
}

// prev: step 0, slot 0 the anchor (chat 1: none); later steps a word in every slot from a few scores (ties), chat 2
// stopped (no slot holds a word).
void make_prev(const Case& c, Data& d, uint32_t seed) {
    std::mt19937 g(77u + seed + c.step * 13u);
    d.prev.assign(size_t(c.chats) * c.world * kSlot, 0.0f);
    for (uint32_t ch = 0u; ch < c.chats; ++ch) {
        for (uint32_t w = 0u; w < c.world; ++w) {
            const uint32_t at  = ch * c.world + w;
            const bool     none = c.step == 0u ? (w != 0u || ch == 1u) : ch == 2u;
            const int32_t  id   = none ? -1 : int32_t(std::uniform_int_distribution<uint32_t>(0u, c.vocab - 1u)(g));
            put_slot(d, at, none ? -kInf : float(std::uniform_int_distribution<int>(0, 2)(g)), id);
            // Full FP32 mantissas, as a live row (code x scale) has: BF16 values sum exactly in any order.
            for (uint32_t k = 0u; c.flat && k < kRank; ++k) d.prev[size_t(at) * kSlot + 2u + k] *= 1.0f / 3.0f;
        }
    }
}

// The core host form's exchange buffer of this card: [C][W][258], over `tables` (exact or FP8).
template <typename Tables>
std::vector<float> host_xout(const Case& c, const Data& d, const Tables& tables) {
    std::vector<float> out(size_t(c.chats) * c.world * kSlot, 0.0f);
    for (uint32_t ch = 0u; ch < c.chats; ++ch) {
        const float*  slots = &d.prev[size_t(ch) * c.world * kSlot];
        const int32_t win   = fw::pick_slot(slots, c.world, kRank);
        float*        mine  = &out[(size_t(ch) * c.world + c.card) * kSlot];
        if (c.step > 0u && win < 0) {
            mine[0] = -kInf, mine[1] = -1.0f;
            continue;
        }
        const float* u   = win < 0 ? nullptr : slots + size_t(win) * kSlot + 2u;
        const float* row = &d.logits[size_t(ch * kRowsPerChat + c.step) * d.part.count];
        fw::part_best(tables, d.part, row, u, mine);
    }
    return out;
}

// The core host form of every box's {score, id}: [C][parts][2], box p over the kernel's span of the part.
template <typename Tables>
std::vector<float> host_parts(const Case& c, const Data& d, const Tables& tables, uint32_t load) {
    const uint32_t     span = ((d.part.count + c.parts - 1u) / c.parts + load - 1u) / load * load;
    std::vector<float> out(size_t(c.chats) * c.parts * 2u), slot(kSlot);
    for (uint32_t ch = 0u; ch < c.chats; ++ch) {
        const float*  slots = &d.prev[size_t(ch) * c.world * kSlot];
        const int32_t win   = fw::pick_slot(slots, c.world, kRank);
        const float*  u     = win < 0 ? nullptr : slots + size_t(win) * kSlot + 2u;
        const float*  row   = &d.logits[size_t(ch * kRowsPerChat + c.step) * d.part.count];
        for (uint32_t p = 0u; p < c.parts; ++p) {
            const uint32_t lo = std::min(p * span, d.part.count), hi = std::min(lo + span, d.part.count);
            const bool     stopped = c.step > 0u && win < 0;
            fw::part_best(tables, fw::VocabPart{d.part.first + lo, stopped ? 0u : hi - lo}, row + lo, u, slot.data());
            out[(size_t(ch) * c.parts + p) * 2u] = slot[0], out[(size_t(ch) * c.parts + p) * 2u + 1u] = slot[1];
        }
    }
    return out;
}

// Floats of `got` that differ from `want` bit for bit; the first index goes to `at`.
size_t diff_floats(const std::vector<float>& want, const std::vector<float>& got, size_t& at) {
    size_t n = 0u;
    for (size_t i = 0u; i < want.size() && i < got.size(); ++i) {
        if (std::memcmp(&want[i], &got[i], 4) == 0) continue;
        at = std::min(at, i), ++n;
    }
    return n;
}

// The rank index k that card order element e of a row holds (banz_pair_walk.h).
uint32_t card_k(uint32_t e) noexcept {
    const uint32_t half = e / 128u, j = (e % 128u) / 2u;
    return half * 128u + ((e % 2u) == 0u ? j : 64u + j);
}

// The part's rows [P][256] of `t` as BF16 in the card order.
std::vector<uint16_t> card_order(const std::vector<float>& t, fw::VocabPart part) {
    std::vector<uint16_t> out(size_t(part.count) * kRank);
    for (uint32_t w = 0u; w < part.count; ++w) {
        for (uint32_t e = 0u; e < kRank; ++e) out[size_t(w) * kRank + e] = simab::to_bf16(t[size_t(part.first + w) * kRank + card_k(e)]);
    }
    return out;
}

// The part's FP8 codes in the FP8 card order as the boot upload writes them (core fp8_card_rows) and its scales [P].
std::vector<uint8_t> card_order_fp8(const std::vector<uint8_t>& codes, fw::VocabPart part) {
    std::vector<uint8_t> out;
    std::string          err;
    if (!fw::fp8_card_rows(codes.data(), codes.size(), kRank, part, out, &err)) std::printf("    fp8_card_rows: %s\n", err.c_str());
    return out;
}

std::vector<float> part_scales(const std::vector<float>& s, fw::VocabPart part) {
    return std::vector<float>(s.begin() + part.first, s.begin() + part.first + part.count);
}

// The succ part with words across the lanes (core wide_card_rows), then its scale vector.
void add_wide(simab::Bench& b, std::vector<tsim::Tensor>& ts, const Data& d, const fw::Fp8Pairs& q) {
    using tsim::Dt;
    std::vector<uint16_t> rows;
    std::string           err;
    if (!fw::wide_card_rows(q.succ.data(), q.succ.size(), kRank, d.part, rows, &err)) std::printf("    wide_card_rows: %s\n", err.c_str());
    const uint32_t blocks = uint32_t(rows.size() / (128u * kRank));
    ts.push_back(simab::ten(simab::add_vec(b, rows, false), Dt::BF16, {128u, kRank, blocks}));
    ts.push_back(simab::ten(simab::add_vec(b, part_scales(q.succ_scale, d.part), false), Dt::F32, {d.part.count}));
}

// One table of the part as kernel tensors: BF16 rows, or FP8 rows then their scale vector.
void add_table(simab::Bench& b, std::vector<tsim::Tensor>& ts, const Data& d, const fw::Fp8Pairs* q, bool succ) {
    using tsim::Dt;
    if (q == nullptr) {
        const int r = simab::add_vec(b, card_order(succ ? d.succ : d.pred, d.part), false);
        ts.push_back(simab::ten(r, Dt::BF16, {kRank, d.part.count}));
        return;
    }
    const int r = simab::add_vec(b, card_order_fp8(succ ? q->succ : q->pred, d.part), false);
    const int s = simab::add_vec(b, part_scales(succ ? q->succ_scale : q->pred_scale, d.part), false);
    ts.push_back(simab::ten(r, Dt::I32, {kRank / 4u, d.part.count}));
    ts.push_back(simab::ten(s, Dt::F32, {d.part.count}));
}

std::vector<float> region_floats(const simab::Bench& b, int r) {
    const auto&        rg = b.mem.regions[size_t(r)];
    std::vector<float> v(rg.bytes / 4u);
    std::memcpy(v.data(), rg.data(), v.size() * 4u);
    return v;
}

bool run_case(const tsim::Api& api, const std::vector<uint8_t>& ta, const std::vector<uint8_t>& tb, const Case& c,
              uint32_t seed, const std::string& form) {
    const bool wide = form == "wide", fp8 = wide || form == "fp8";
    using tsim::Dt;
    Data d = make_data(c, seed);
    make_prev(c, d, seed);
    fw::Fp8Pairs q;
    std::string  qerr;
    if (fp8 && !fw::quantize_pairs_fp8(d.tables(), q, &qerr)) {
        std::printf("case %s seed %u FP8 tables: %s DIFF\n", c.name, seed, qerr.c_str());
        return false;
    }
    const fw::Fp8Pairs* qp = fp8 ? &q : nullptr;
    simab::Bench a;
    const int lg = simab::add_vec(a, d.logits, false);
    a.launch.tensors = {simab::ten(lg, Dt::F32, {d.part.count, c.chats * kRowsPerChat})};
    if (wide) add_wide(a, a.launch.tensors, d, q);
    else add_table(a, a.launch.tensors, d, qp, true);
    const int pv = simab::add_vec(a, d.prev, false), po = simab::add_out(a, size_t(2u) * c.parts * c.chats * 4u);
    a.launch.tensors.push_back(simab::ten(pv, Dt::F32, {kSlot, c.world, c.chats}));
    a.launch.tensors.push_back(simab::ten(po, Dt::F32, {2u, c.parts, c.chats}));
    a.launch.srfs = {c.step, kRowsPerChat, d.part.first, c.parts};
    a.launch.grid = {c.parts, c.chats, 1u, 1u, 1u};
    uint64_t cycles = 0u;
    for (uint32_t p = 0u; p < c.parts; p += seed == 0u ? c.parts : 1u) cycles += simab::run_box(api, a, ta, p, seed == 0u ? c.parts : 1u);
    simab::Bench b;
    const int pi = simab::add_vec(b, region_floats(a, po), false);
    b.launch.tensors = {simab::ten(pi, Dt::F32, {2u, c.parts, c.chats})};
    add_table(b, b.launch.tensors, d, qp, false);
    const int xo = simab::add_out(b, size_t(kSlot) * c.world * c.chats * 4u);
    b.launch.tensors.push_back(simab::ten(xo, Dt::F32, {kSlot, c.world, c.chats}));
    b.launch.srfs = {c.card, d.part.first, c.parts};
    b.launch.grid = {c.chats, 1u, 1u, 1u, 1u};
    cycles += simab::run_box(api, b, tb, 0u, c.chats);
    const std::vector<float> want = fp8 ? host_xout(c, d, q) : host_xout(c, d, d.tables());
    const std::vector<float> want_parts = fp8 ? host_parts(c, d, q, wide ? 128u : 64u) : host_parts(c, d, d.tables(), 64u);
    const std::vector<float> got = region_floats(b, xo);
    size_t       at = SIZE_MAX, at_parts = SIZE_MAX;
    const size_t n = diff_floats(want, got, at), n_parts = diff_floats(want_parts, region_floats(a, po), at_parts);
    const bool   ok = n == 0u && n_parts == 0u && simab::clean(a) && simab::clean(b);
    std::printf("case %s seed %u form %s cycles=%llu diff=%zu first=%zx box_diff=%zu %s\n", c.name, seed,
                form.c_str(), (unsigned long long)cycles, n, at, n_parts, ok ? "EQUAL" : "DIFF");
    if (n != 0u && at < want.size()) std::printf("    at %zu want %.9g got %.9g\n", at, want[at], got[at]);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    const std::string form = argc == 7 ? argv[6] : "bf16";
    if ((argc != 6 && argc != 7) || (form != "bf16" && form != "fp8" && form != "wide")) {
        std::fprintf(stderr, "usage: test_pair_walk <libtpcsim.so> <part.o> <slot.o> <case> <seed> [bf16|fp8|wide]\n");
        return 2;
    }
    const Case* c = nullptr;
    for (const Case& k : kCases) c = std::strcmp(k.name, argv[4]) == 0 ? &k : c;
    if (c == nullptr) {
        std::fprintf(stderr, "unknown case %s\n", argv[4]);
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto ta = tsim::elf_text(argv[2]), tb = tsim::elf_text(argv[3]);
    return run_case(api, ta, tb, *c, uint32_t(std::atoi(argv[5])), form) ? 0 : 1;
}
