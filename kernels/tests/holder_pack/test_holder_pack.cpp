// Simulator test of the second holder build of the EP4 pack kernel (BANZ_PACK_HOLDER=1, kernels/common/
// banz_holder_pick_tpc.h) against the host's own choice and route (banz/core/experts/holder_plan.hpp, holder_route.hpp)
// and the plain build. One layer a launch, 1 to 6 rows of 6 picks, skewed ids with padding, ids out of range and weights
// at 0, below 0, NaN and +inf (+inf counts, as the pack counts it), inactive tokens; lists of 0 to 16 copies; fixed work
// on card 0 or none.
//   1 card: no list; the holder build with unused words equals the plain build.
//   2, 4, 8 cards: on every rank exp_meta (both rows), tok_em and exp_cnt equal the host model; a copy is named as record
//   n_local + k; every counted pick lands on exactly one rank; without copies the holder build equals the plain one.
// usage: test_holder_pack <libtpcsim.so> <plain.o> <holder.o> <cards> <seed>
// Prints "case ... EQUAL" or "DIFFER" a step. Simulator bundles are not a speed result; a step whose longest slice passes
// the plain build's by more than kBundleBudget DIFFERs (the choice must stay cheap).
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "banz/core/experts/holder_device.hpp"
#include "banz/core/sha256.hpp"
#include "tpcsim.hpp"

namespace {

namespace ex = banz::core::experts;

constexpr uint32_t kH = 5120u, kM = 8u, kJ = 6u, kLocal = 96u, kKsram = 18u, kCfg = 256u, kQ = 84u * 64u;
constexpr uint64_t kBundleBudget = 6000u;  // stops the choice from growing: 3,500 on the mean 6 row step now, 7,099 in its first form

struct Step {
    uint32_t             rows = 1u;
    std::vector<int32_t> ids;     // [rows * kJ], row major = tensor [J, R] dim 0 fastest
    std::vector<float>   w;
    std::vector<int32_t> active;  // [rows]
    uint32_t             use_active = 0u;
};

struct Out {
    std::vector<int32_t> meta, em, cnt;
    bool                 clean = true;
    bool                 full  = false;  // host model: a slot or hit cap was reached (picks dropped)
    uint64_t             bundles = 0u;   // longest slice of the launch (not part of the equality)
    bool operator==(const Out& o) const { return meta == o.meta && em == o.em && cnt == o.cnt; }
};

std::vector<uint32_t> make_cfg(uint32_t rank, uint32_t cards) {
    std::vector<uint32_t> c(kCfg, 0u);
    for (uint32_t i = 0; i < 108u; ++i) c[i] = uint32_t(-1);
    for (uint32_t s = 0; s < 18u; ++s) c[s] = (2u * s) * 64u, c[36u + s] = (2u * s + 1u) * 64u;
    for (uint32_t p = 0; p < 9u; ++p) c[72u + p] = (36u + 2u * p) * 64u, c[90u + p] = (37u + 2u * p) * 64u;
    for (uint32_t i = 140u; i <= 195u; ++i) c[i] = uint32_t(-1);
    c[110] = kH * kM, c[113] = 4608u * kM * 2u, c[116] = 2304u * kM, c[119] = kH * kM * 2u;
    c[122] = kH * 4608u, c[125] = 18u, c[128] = 2304u * kH, c[131] = 9u;
    c[132] = kKsram, c[133] = kLocal, c[134] = rank, c[135] = cards, c[136] = 1u, c[137] = 0u, c[196] = 12u;
    return c;
}

tsim::Tensor ten(int region, tsim::Dt dt, std::initializer_list<uint32_t> dims) {
    tsim::Tensor t;
    t.region = region, t.dt = dt, t.rank = uint32_t(dims.size());
    size_t i = 0u;
    for (const uint32_t d : dims) t.size[i++] = d;
    return t;
}

template <typename T>
void put(tsim::Memory& m, int region, const std::vector<T>& v) {
    std::memcpy(m.regions[size_t(region)].data(), v.data(), v.size() * sizeof(T));
}

const int32_t* i32_of(const tsim::Memory& m, int region) {
    return reinterpret_cast<const int32_t*>(m.regions[size_t(region)].data());
}

// One launch of a pack build on one rank; `words` empty = the plain build (14 tensors).
Out run_pack(const tsim::Api& api, const std::vector<uint8_t>& text, const Step& s, uint32_t rank, uint32_t cards,
             const std::vector<uint32_t>& words) {
    tsim::Memory m;
    const uint32_t R = s.rows;
    const int x = m.add(size_t(kH) * R, false, 0x11), idx = m.add(kJ * 4u * R, false, 0);
    const int tw = m.add(kJ * 4u * R, false, 0), sx = m.add(R * 4u, false, 0), act = m.add(R * 4u, false, 0);
    const int xe = m.add(size_t(kH) * kM * kKsram, true, 0), cnt = m.add(64u * 4u * kKsram, true, 0);
    const int etw = m.add(64u * 4u * kKsram, true, 0), esx = m.add(64u * 4u * kKsram, true, 0);
    const int em = m.add(64u * 4u * kJ * R, true, 0), meta = m.add(64u * 4u * 2u, true, 0);
    const int code = m.add(size_t(kQ) * 4u, true, 0xEE), cfg = m.add(kCfg * 4u, false, 0);
    const int ovf = m.add(64u * 4u, true, 0);
    put(m, idx, s.ids), put(m, tw, s.w), put(m, act, s.active), put(m, cfg, make_cfg(rank, cards));
    put(m, sx, std::vector<float>(R, 1.0f));
    tsim::Launch l;
    using tsim::Dt;
    l.tensors = {ten(x, Dt::U8, {kH, R}),          ten(idx, Dt::I32, {kJ, R}),          ten(tw, Dt::F32, {kJ, R}),
                 ten(sx, Dt::F32, {R}),             ten(act, Dt::I32, {R}),              ten(xe, Dt::U8, {kH, kM, kKsram}),
                 ten(cnt, Dt::I32, {64u, kKsram}),  ten(etw, Dt::F32, {64u, kKsram}),    ten(esx, Dt::F32, {64u, kKsram}),
                 ten(em, Dt::I32, {64u, kJ, R}),    ten(meta, Dt::I32, {64u, 2u}),       ten(code, Dt::I32, {kQ}),
                 ten(cfg, Dt::I32, {kCfg}),         ten(ovf, Dt::I32, {64u})};
    if (!words.empty()) {
        const int hold = m.add(words.size() * 4u, false, 0);
        put(m, hold, words);
        l.tensors.push_back(ten(hold, Dt::I32, {uint32_t(words.size())}));
    }
    l.srfs = {0u, s.use_active};
    l.grid = {24u, 1, 1, 1, 1};
    const tsim::RunStats rs = tsim::run_grid(api, m, text, l, 24u);
    Out o;
    o.bundles = rs.max_instr;
    const int32_t* mp = i32_of(m, meta);
    o.meta.assign(mp, mp + 128);
    for (uint32_t i = 0; i < kJ * R; ++i) o.em.push_back(i32_of(m, em)[size_t(i) * 64u]);
    for (uint32_t k = 0; k < kKsram; ++k) o.cnt.push_back(i32_of(m, cnt)[size_t(k) * 64u]);
    o.clean = m.violations.empty();
    for (const auto& r : m.regions) o.clean = o.clean && r.guards_ok();
    for (const auto& v : m.violations) std::printf("    VIOLATION %s\n", v.c_str());
    return o;
}

// The ids of the picks that count, -1 for the others.
std::vector<int32_t> counted_ids(const Step& s, uint32_t experts) {
    std::vector<int32_t> ids = s.ids;
    for (size_t i = 0; i < ids.size(); ++i) {
        const bool on = (!s.use_active || s.active[i / kJ] != 0) && s.w[i] > 0.0f;
        if (!on || ids[i] < 0 || uint32_t(ids[i]) >= experts) ids[i] = -1;
    }
    return ids;
}

// The host model: the engine's own choice (with the fixed work planned first) and slots, then the plain pack's dedup.
Out host_pack(const Step& s, uint32_t rank, uint32_t cards, const ex::HolderTable& t, const std::vector<uint32_t>& fixed) {
    const uint32_t             experts = kLocal * cards;
    const std::vector<int32_t> ids     = counted_ids(s, experts);
    ex::HolderStep             st;
    if (cards > 1u) {
        ex::holder_begin(t.list, 0u, st);
        for (uint32_t c = 0; c < cards; ++c) st.planned[c] = fixed[c];
        ex::holder_add_rows(t.list, ids.data(), s.rows, kJ, st);
        ex::holder_decide(t.list, ex::HolderLoad::kExperts, st);
    }
    Out o;
    o.meta.assign(128, -1), o.cnt.assign(kKsram, 0);
    std::vector<int32_t> e2s(128, -1), uniq_e, uniq_cnt;
    uint32_t hits = 0u;
    for (const int32_t gid : ids) {
        int32_t        em   = -1;
        const uint32_t e    = uint32_t(gid);
        const bool     mine = gid >= 0 && (cards > 1u ? ex::card_of(t.list, 0u, e, st) : 0u) == rank;
        if (mine) {
            const uint32_t le = cards > 1u ? ex::holder_slot(t, 0u, e, rank) : e;
            int32_t        k  = e2s[le];
            if (k < 0 && uniq_e.size() < kKsram) {
                k = int32_t(uniq_e.size()), e2s[le] = k, uniq_e.push_back(int32_t(le)), uniq_cnt.push_back(0);
            }
            if (k >= 0 && uniq_cnt[size_t(k)] < int32_t(kM) && hits < 64u) {
                em = (k << 8) | uniq_cnt[size_t(k)]++;
                ++hits;
            } else {
                o.full = true;
            }
        }
        o.em.push_back(em);
    }
    for (size_t k = 0; k < uniq_e.size(); ++k) o.meta[k] = uniq_e[k], o.meta[64u + k] = int32_t(k), o.cnt[k] = uniq_cnt[k];
    return o;
}

void show_diff(const char* what, uint32_t rank, const Out& a, const Out& b) {
    auto first = [&](const char* name, const std::vector<int32_t>& x, const std::vector<int32_t>& y) {
        for (size_t i = 0; i < x.size() && i < y.size(); ++i) {
            if (x[i] == y[i]) continue;
            std::printf("    first difference %s rank %u %s[%zu]: %d against %d\n", what, rank, name, i, x[i], y[i]);
            return;
        }
    };
    first("meta", a.meta, b.meta), first("tok_em", a.em, b.em), first("exp_cnt", a.cnt, b.cnt);
}

Step random_step(std::mt19937& rng, uint32_t cards) {
    Step s;
    s.rows = (rng() % 2u) ? 6u : 1u + rng() % 6u;
    s.use_active = rng() % 4u == 0u ? 1u : 0u;
    const uint32_t experts = kLocal * cards;
    for (uint32_t t = 0; t < s.rows; ++t) {
        s.active.push_back(rng() % 6u == 0u ? 0 : 1);
        for (uint32_t j = 0; j < kJ; ++j) {
            const uint32_t kind = rng() % 40u;
            int32_t id = kind < 22u ? int32_t(rng() % (3u * cards)) : int32_t(rng() % experts);
            float   w  = 0.1f + 0.01f * float(rng() % 50u);
            if (kind == 30u) id = -1;
            if (kind == 31u) id = int32_t(experts + rng() % 5u);
            if (kind == 32u) w = 0.0f;
            if (kind == 33u) w = -0.5f;
            if (kind == 34u) w = std::numeric_limits<float>::quiet_NaN();
            if (kind == 35u) w = std::numeric_limits<float>::infinity();
            s.ids.push_back(id), s.w.push_back(w);
        }
    }
    return s;
}

// A copy list of up to `r` entries for one layer among the hot ids.
std::string random_list(std::mt19937& rng, uint32_t cards, uint32_t r) {
    std::string text = "holders 1 " + std::to_string(kLocal * cards) + " " + std::to_string(cards) + "\n";
    std::vector<uint32_t> per(cards, 0u);
    std::vector<bool>     used(kLocal * cards, false);
    for (uint32_t placed = 0, tries = 0; placed < r && tries < 2000u; ++tries) {
        const uint32_t e = rng() % (rng() % 8u == 0u ? kLocal * cards : 4u * cards), extra = rng() % cards;
        if (used[e] || extra == e % cards || per[extra] >= ex::kHolderSlotCap) continue;
        used[e] = true, ++per[extra], ++placed;
        text += "0 " + std::to_string(e) + " " + std::to_string(extra) + "\n";
    }
    return text;
}

struct Builds {
    std::vector<uint8_t> plain, hold;
};

// One step on every rank; false when an output differs, a pick lands on no or two ranks, or the choice costs too much.
bool run_step(const tsim::Api& api, const Builds& b, const Step& s, uint32_t cards, const ex::HolderTable& t,
              const std::vector<uint32_t>& fixed, const std::string& name) {
    const bool            none  = cards == 1u || t.list.entries.empty();
    std::vector<uint32_t> words = none ? std::vector<uint32_t>(ex::kHolderDeviceWords, ~0u)
                                       : ex::holder_device_words(t, ex::kHolderWholeList, fixed);
    std::vector<int> landed(s.ids.size(), 0);
    bool     ok = true, full = false;
    uint64_t hold_most = 0u, plain_most = 0u;
    for (uint32_t rank = 0; rank < cards; ++rank) {
        const Out got = run_pack(api, b.hold, s, rank, cards, words), want = host_pack(s, rank, cards, t, fixed);
        const Out pl  = run_pack(api, b.plain, s, rank, cards, {});
        ok = ok && got.clean && pl.clean && got == want && (!none || pl == got);
        if (!(got == want)) show_diff("holder build against the host model", rank, got, want);
        if (none && !(pl == got)) show_diff("plain build against the holder build", rank, pl, got);
        full       = full || want.full;
        hold_most  = std::max(hold_most, got.bundles);
        plain_most = std::max(plain_most, pl.bundles);
        for (size_t i = 0; i < got.em.size(); ++i) landed[i] += got.em[i] >= 0 ? 1 : 0;
    }
    const std::vector<int32_t> ids = counted_ids(s, kLocal * cards);
    for (size_t i = 0; i < ids.size(); ++i) ok = ok && (full || landed[i] == (ids[i] >= 0 ? 1 : 0));
    const bool cheap = hold_most <= plain_most + kBundleBudget;
    std::printf("case %s rows=%u copies=%zu fixed0=%u full=%d bundles holder=%llu plain=%llu%s %s\n", name.c_str(), s.rows,
                t.list.entries.size(), fixed[0], full ? 1 : 0, (unsigned long long)hold_most, (unsigned long long)plain_most,
                cheap ? "" : " OVER the budget", ok && cheap ? "EQUAL" : "DIFFER");
    return ok && cheap;
}

int run_cards(const tsim::Api& api, const Builds& b, uint32_t cards, uint32_t seed) {
    std::mt19937 rng(seed * 7919u + cards);
    int          fails = 0;
    for (uint32_t step = 0; step < 6u; ++step) {
        const std::string name = "c" + std::to_string(cards) + "_s" + std::to_string(seed) + "_step" + std::to_string(step);
        const uint32_t    r    = cards == 1u || step == 0u ? 0u : 1u + rng() % std::min(16u, ex::kHolderSlotCap * (cards - 1u));
        const std::string text = random_list(rng, cards, r);
        ex::HolderTable   t;
        std::string       why;
        if (cards > 1u && ex::holder_table_from_text(text, banz::core::sha256_hex(text), 1u, kLocal * cards, cards, t, why) !=
                              ex::HolderState::kOn) {
            std::printf("case %s list refused: %s DIFFER\n", name.c_str(), why.c_str());
            ++fails;
            continue;
        }
        std::vector<uint32_t> fixed(8u, 0u);
        fixed[0] = r == 0u ? 0u : rng() % 2u;
        fails += run_step(api, b, random_step(rng, cards), cards, t, fixed, name) ? 0 : 1;
    }
    return fails;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: test_holder_pack <libtpcsim.so> <plain.o> <holder.o> <cards> <seed>\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const Builds   b{tsim::elf_text(argv[2]), tsim::elf_text(argv[3])};
    const uint32_t cards = uint32_t(std::atoi(argv[4])), seed = uint32_t(std::atoi(argv[5]));
    if (cards < 1u || cards > 8u) return 2;
    return run_cards(api, b, cards, seed) == 0 ? 0 : 1;
}
