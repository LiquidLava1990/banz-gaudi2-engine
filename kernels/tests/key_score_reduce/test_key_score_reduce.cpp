// A/B of the key score reduce in the vendor TPC simulator: the live index matrix reduce kernel against
// banz_key_score_reduce_bf16 (BANZ_TPC_VARIANTS) on the same dots, weights, positions and candidate lists, one launch
// as the prompt key search builds it (grid r_tile * s_tile / 128, box ceil(grid / 24), 24 slices). The whole scores
// buffer (0x5A filled, or a prior BF16 score for ACCUM_BF16) must be equal byte for byte, rows the kernel skips
// untouched, no access outside a region. Bundles: the slowest slice of each build (a simulator count, guidance only).
//   test_key_score_reduce                                   prints the case names
//   test_key_score_reduce <sim .so> <live.o> <v2.o> <case> <seed>
// Case h<H>_r<r_tile>_s<s_tile>_q<ratio>_<mode>_<data>: mode dense, cand, nvalid, fill, accum, f32dots, f32w, outer;
// data norm (FP4 like values, signs), spec (NaN, infinity, zero signs, subnormals, huge values in dots and weights),
// pad (rows of position -1 and a short last chat). Suffix _t<tokens> (131,072 or 262,144): the last slot tile of a
// context at that length with r_tile = 1 to 24 rows (the decode rows of 1 to 24 chats). Suffix _k<k>_t<tokens>: a key
// index window of one chat (BANZ_DSV41_IDX_RUNS), k whole row tiles, r_start the last tile, slot steps 128 to 1024.
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kMc = 2048u, kTpcs = 24u;
constexpr uint32_t kHeadOuter = 1u, kDotsF32 = 2u, kWF32 = 4u, kNvalid = 8u, kFill = 16u, kAccum = 32u;

struct Case {
    uint32_t    H = 0u, r_tile = 0u, s_tile = 0u, ratio = 1u, tokens = 0u, k = 0u;
    std::string mode, data;
};

std::vector<std::string> names() {
    std::vector<std::string> out;
    const char* modes[] = {"dense", "cand", "nvalid", "fill", "accum", "f32dots", "f32w", "outer"};
    for (uint32_t H : {8u, 16u, 32u, 12u, 6u}) {
        for (uint32_t rt : {64u, 128u, 256u}) {
            if (H * rt > 4096u) continue;  // the dots tile [s_tile, H * r_tile] the matrix job writes
            for (uint32_t st : {128u, 512u, 1024u}) {
                for (uint32_t q : {1u, 2u, 4u}) {
                    for (const char* m : modes) {
                        const std::string ms(m);
                        if (q != 2u && ms != "dense" && ms != "cand") continue;  // ratio matters to the reach only
                        for (const char* d : {"norm", "spec", "pad"}) {
                            out.push_back("h" + std::to_string(H) + "_r" + std::to_string(rt) + "_s" + std::to_string(st) +
                                          "_q" + std::to_string(q) + "_" + m + "_" + d);
                        }
                    }
                }
            }
        }
    }
    // Long contexts at the live limit (262,144 tokens) and the decode row counts of 1 to 24 chats: one launch over the
    // last slot tile of the context, rows = r_tile, case suffix _t<tokens>.
    for (uint32_t H : {8u, 16u, 32u}) {
        for (uint32_t rows : {1u, 2u, 4u, 8u, 12u, 16u, 24u}) {
            for (uint32_t tok : {131072u, 262144u}) {
                for (uint32_t q : {1u, 2u, 4u}) {
                    for (const char* m : {"dense", "cand", "nvalid", "fill", "accum", "outer"}) {
                        const std::string ms(m);
                        if (q != 2u && ms != "dense" && ms != "cand") continue;
                        for (const char* d : {"norm", "spec", "pad"}) {
                            out.push_back("h" + std::to_string(H) + "_r" + std::to_string(rows) + "_s1024_q" +
                                          std::to_string(q) + "_" + m + "_" + d + "_t" + std::to_string(tok));
                        }
                    }
                }
            }
        }
    }
    // Key index windows of one chat (BANZ_DSV41_IDX_RUNS, run_windows.hpp): a launch over k whole row tiles moved to
    // the window (rows = k * r_tile, r_start the last tile), every slot step the indexer picks (128, 256, 512, 1024),
    // the last slot tile of a 4K (k 1, 3, 8) or 40K (k 1) context; case suffix _k<k>_t<tokens>.
    for (uint32_t H : {8u, 16u, 32u}) {
        for (uint32_t rt : {64u, 128u, 256u}) {
            if (H * rt > 4096u) continue;
            for (uint32_t st : {128u, 256u, 512u, 1024u}) {
                for (uint32_t kt : {1004096u, 3004096u, 8004096u, 1040960u}) {
                    for (uint32_t q : {1u, 2u, 4u}) {
                        for (const char* m : {"dense", "cand", "nvalid", "fill", "accum", "outer"}) {
                            const std::string ms(m);
                            if (q != 2u && ms != "dense" && ms != "cand") continue;
                            for (const char* d : {"norm", "spec", "pad"}) {
                                out.push_back("h" + std::to_string(H) + "_r" + std::to_string(rt) + "_s" +
                                              std::to_string(st) + "_q" + std::to_string(q) + "_" + m + "_" + d +
                                              "_k" + std::to_string(kt / 1000000u) + "_t" +
                                              std::to_string(kt % 1000000u));
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

bool parse(const std::string& n, Case& c) {
    char mode[16] = {0}, data[16] = {0};
    int got = std::sscanf(n.c_str(), "h%u_r%u_s%u_q%u_%15[a-z0-9]_%15[a-z]_k%u_t%u", &c.H, &c.r_tile, &c.s_tile,
                          &c.ratio, mode, data, &c.k, &c.tokens);
    if (got == 8) {
        got = c.k >= 1u && c.k <= 8u ? 7 : 0;
    } else {
        c.k   = 0u;
        got   = std::sscanf(n.c_str(), "h%u_r%u_s%u_q%u_%15[a-z0-9]_%15[a-z]_t%u", &c.H, &c.r_tile, &c.s_tile,
                            &c.ratio, mode, data, &c.tokens);
    }
    if (got != 6 && got != 7) return false;
    if (got == 7 && (c.ratio == 0u || c.tokens / c.ratio < c.s_tile || (c.tokens / c.ratio) % 128u != 0u)) return false;
    c.mode = mode;
    c.data = data;
    return c.H >= 1u && c.H <= 32u && c.r_tile > 0u && c.s_tile >= 128u;
}

uint16_t special_bf16(std::mt19937& g) {
    static const uint16_t kS[] = {0x7FC0u, 0xFFC1u, 0x7F80u, 0xFF80u, 0x0000u, 0x8000u, 0x0001u, 0x807Fu,
                                  0x7F7Fu, 0xFF7Fu, 0x0080u, 0x3F80u, 0xBF80u, 0x7F81u};
    return kS[g() % (sizeof(kS) / sizeof(kS[0]))];
}

float value(std::mt19937& g, float scale) {
    static const float kV[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float x = kV[g() % 8u] * scale * std::ldexp(1.0f, int(g() % 7u) - 3);
    return (g() & 1u) != 0u ? -x : x;
}

uint32_t f32_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    return u;
}

struct Inputs {
    uint32_t              R = 0u, r_start = 0u, s_start = 0u, s_act = 0u, flags = 0u, use_cand = 0u;
    float                 w_scale = 0.0f;
    std::vector<uint16_t> dots16, w16, prior;
    std::vector<float>    dots32, w32;
    std::vector<int32_t>  pos, cand;
};

uint32_t mode_flags(const std::string& m) {
    if (m == "nvalid") return kNvalid;
    if (m == "fill") return kFill;
    if (m == "accum") return kAccum;
    if (m == "f32dots") return kDotsF32;
    if (m == "f32w") return kWF32;
    if (m == "outer") return kHeadOuter;
    return 0u;
}

// Positions of a prompt piece whose causal reach (pos + 1) / ratio crosses the launch's slot tile.
void positions(const Case& c, std::mt19937& g, Inputs& in) {
    in.pos.assign(in.R, -1);
    const uint32_t mid  = in.s_start + c.s_tile / 2u;               // reach of the middle row near the tile middle
    const int32_t  base = int32_t(mid * c.ratio) - int32_t(in.R / 2u) - int32_t(g() % 64u);
    for (uint32_t r = 0u; r < in.R; ++r) in.pos[r] = std::max<int32_t>(0, base + int32_t(r));
    if (c.mode == "nvalid") {
        for (uint32_t r = 0u; r < in.R; ++r) in.pos[r] = int32_t(in.s_start) + int32_t(g() % (c.s_tile + 64u)) - 32;
    }
    if (c.data == "pad") {
        for (uint32_t r = 1u; r < in.R; r += 7u) in.pos[r] = -1;
        // A short last chat; a window (k) holds real rows of one chat only, and its launch serves the last tile, so
        // a padded tail there would leave the launch nothing to write (want_equal needs written bytes).
        for (uint32_t r = in.R - in.R / 5u; r < in.R && c.k == 0u; ++r) in.pos[r] = -1;
    }
}

// Ascending candidate blocks under ceil(reach / 8), at most MC, -1 after (the candidate source's list).
void candidates(const Case& c, std::mt19937& g, Inputs& in) {
    in.cand.assign(size_t(kMc) * in.R, -1);
    for (uint32_t r = 0u; r < in.R; ++r) {
        if (in.pos[r] < 0) continue;
        const uint32_t reach = uint32_t(in.pos[r] + 1) / c.ratio;
        const uint32_t nb = (reach + 7u) / 8u, take = std::min(nb, kMc);
        std::vector<int32_t> b;
        for (uint32_t k = 0u; k < nb; ++k) b.push_back(int32_t(k));
        if (take < nb) {
            std::shuffle(b.begin(), b.end() - 1, g);
            std::swap(b[take - 1u], b[nb - 1u]);
        }
        std::sort(b.begin(), b.begin() + take);
        for (uint32_t j = 0u; j < take; ++j) in.cand[size_t(r) * kMc + j] = b[j];  // dims {MC, R}: cand[r][j]
    }
}

Inputs make_inputs(const Case& c, uint32_t seed) {
    std::mt19937 g(seed * 7919u + uint32_t(std::hash<std::string>{}(c.mode + c.data)) + c.H * 131u + c.r_tile);
    Inputs in;
    in.R        = c.r_tile * 2u;
    in.r_start  = (g() & 1u) != 0u ? c.r_tile : 0u;
    in.s_start  = 128u * (1u + g() % 24u);
    in.s_act    = in.s_start + c.s_tile + 128u * (g() % 3u);
    if (c.tokens != 0u) {  // last slot tile of a long context, decode rows: R = r_tile from row 0
        const uint32_t slots = c.tokens / c.ratio;
        const uint32_t back  = 128u * (g() % 2u);
        in.R       = c.k == 0u ? c.r_tile : c.k * c.r_tile;     // a window of k whole tiles: r_start its last tile
        in.r_start = c.k == 0u ? 0u : (c.k - 1u) * c.r_tile;
        in.s_start = slots - c.s_tile - (slots - c.s_tile >= back ? back : 0u);
        in.s_act   = slots;
    }
    in.flags    = mode_flags(c.mode);
    in.use_cand = c.mode == "cand" ? 1u : 0u;
    in.w_scale  = 1.0f / std::sqrt(128.0f) / 8.0f;
    const bool   spec = c.data == "spec";
    const size_t nd   = size_t(c.s_tile) * c.H * c.r_tile;
    in.dots16.resize(nd);
    in.dots32.resize(nd);
    for (size_t i = 0; i < nd; ++i) {
        const float v = value(g, 4.0f);
        in.dots32[i]  = spec && g() % 23u == 0u ? std::ldexp(value(g, 1.0f), int(g() % 260u) - 140) : v;
        in.dots16[i]  = spec && g() % 19u == 0u ? special_bf16(g) : simab::to_bf16(v);
    }
    if (spec) in.dots32[g() % nd] = std::numeric_limits<float>::infinity();
    if (spec) in.dots32[g() % nd] = std::numeric_limits<float>::quiet_NaN();
    in.w16.resize(size_t(c.H) * in.R);
    in.w32.resize(size_t(c.H) * in.R);
    for (size_t i = 0; i < in.w16.size(); ++i) {
        const float v = value(g, 1.0f);
        in.w32[i] = spec && g() % 17u == 0u ? std::ldexp(1.0f, int(g() % 250u) - 125) * ((g() & 1u) ? -1.0f : 1.0f) : v;
        in.w16[i] = spec && g() % 13u == 0u ? special_bf16(g) : simab::to_bf16(v);
    }
    positions(c, g, in);
    if (in.use_cand != 0u) candidates(c, g, in);
    in.prior.resize(size_t(in.s_act) * in.R);
    for (auto& p : in.prior) p = simab::to_bf16(value(g, 2.0f));
    return in;
}

// One launch of a kernel build over the 24 slices; returns the slowest slice's bundles and the scores bytes.
uint64_t run(const tsim::Api& api, const Case& c, const Inputs& in, const std::vector<uint8_t>& text,
             std::vector<uint8_t>& scores, bool& clean) {
    simab::Bench b;
    const bool f32d = (in.flags & kDotsF32) != 0u, f32w = (in.flags & kWF32) != 0u;
    const int  rd   = f32d ? simab::add_vec(b, in.dots32, false) : simab::add_vec(b, in.dots16, false);
    // Both builds read a BF16 weight as 4 bytes (2 past the last one, harmless in the card arena): 2 slack elements.
    std::vector<uint16_t> w16s = in.w16;
    w16s.push_back(0u);
    w16s.push_back(0u);
    const int  rw   = f32w ? simab::add_vec(b, in.w32, false) : simab::add_vec(b, w16s, false);
    const int  rp   = simab::add_vec(b, in.pos, false);
    std::vector<int32_t> cand = in.cand.empty() ? std::vector<int32_t>(kMc, -1) : in.cand;
    const int rc = simab::add_vec(b, cand, false);
    const int ro = (in.flags & kAccum) != 0u ? simab::add_vec(b, in.prior, true)
                                             : simab::add_out(b, size_t(in.s_act) * in.R * 2u);
    b.launch.tensors = {
        simab::ten(rd, f32d ? tsim::Dt::F32 : tsim::Dt::BF16, {c.s_tile, c.H * c.r_tile}),
        simab::ten(rw, f32w ? tsim::Dt::F32 : tsim::Dt::BF16, {c.H, in.R}),
        simab::ten(rp, tsim::Dt::I32, {in.R}),
        simab::ten(rc, tsim::Dt::I32, {kMc, in.cand.empty() ? 1u : in.R}),
        simab::ten(ro, tsim::Dt::BF16, {in.s_act, in.R}),
    };
    b.launch.srfs = {c.H, in.r_start, c.r_tile, in.R, in.s_start, c.s_tile, c.ratio, in.use_cand,
                     f32_bits(in.w_scale), in.flags};
    const uint32_t items = c.r_tile * (c.s_tile / 128u);
    const uint32_t box   = std::max(1u, (items + kTpcs - 1u) / kTpcs);
    b.launch.grid        = {items, 1u, 1u, 1u, 1u};
    uint64_t slow        = 0u;
    for (uint32_t first = 0u; first < items; first += box) {
        const uint64_t n = simab::run_box(api, b, text, first, std::min(box, items - first));
        slow             = std::max(slow, n);
    }
    clean = simab::clean(b);
    const auto& reg = b.mem.regions[size_t(ro)];
    scores.assign(reg.data(), reg.data() + reg.bytes);
    return slow;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const auto& n : names()) std::printf("%s\n", n.c_str());
        return 0;
    }
    Case c;
    if (argc != 6 || !parse(argv[4], c)) {
        std::fprintf(stderr, "usage: test_key_score_reduce <sim> <live.o> <v2.o> <case> <seed>\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto    live = tsim::elf_text(argv[2]), v2 = tsim::elf_text(argv[3]);
    const Inputs  in   = make_inputs(c, uint32_t(std::atoi(argv[5])));
    std::vector<uint8_t> sa, sb;
    bool          ca = false, cb = false;
    const uint64_t na = run(api, c, in, live, sa, ca), nb = run(api, c, in, v2, sb, cb);
    size_t diff = sa.size() == sb.size() ? 0u : sa.size() + sb.size(), first = SIZE_MAX, written = 0u;
    for (size_t i = 0u; i < sa.size() && i < sb.size(); ++i) {
        if (sa[i] != sb[i] && first == SIZE_MAX) first = i;
        diff += sa[i] != sb[i] ? 1u : 0u;
        written += sa[i] != 0x5A ? 1u : 0u;
    }
    const bool ok = diff == 0u && ca && cb && v2.size() < 65536u && written > 0u;
    std::printf("case %s seed %s live %llu v2 %llu text %zu written %zu diff %zu first %lld %s\n", argv[4], argv[5],
                (unsigned long long)na, (unsigned long long)nb, v2.size(), written, diff,
                first == SIZE_MAX ? -1LL : (long long)first, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}
