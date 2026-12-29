// CPU test of the common core's whole vocabulary drafter walk (banz/core/drafts/full_walk.hpp): the switch, the
// vocabulary parts, the pair dot in the host walk's order (bit for bit against the runner's AVX-512 dot), and the
// card form's walk (each card's best word, the slot pick) against the host greedy walk over every word at 1, 2, 4 and
// 8 cards and 1 to 24 chats, with ties across cards, words without a finite logit and anchors outside the tables.
#include "banz/core/drafts/full_walk.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz_dsv41_mtp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace fw  = banz::core::drafts;
namespace mtp = banz::dsv41::mtp;
static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

static uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static void lever() {
    bool        on = true;
    std::string err;
    check(fw::resolve_full_walk(nullptr, on, &err) && !on, "unset: off");
    check(fw::resolve_full_walk("", on, &err) && !on, "empty: off");
    check(fw::resolve_full_walk("0", on, &err) && !on, "0: off");
    check(fw::resolve_full_walk("1", on, &err) && on, "1: on");
    check(!fw::resolve_full_walk("yes", on, &err) && err.find(fw::kFullWalkLever) != std::string::npos,
          "other text refused with the lever's name: " + err);
    check(!fw::resolve_full_walk("10", on, &err), "10 refused");
    check(fw::resolve_full_walk("2", on, &err) && on, "2: on");
    check(fw::full_walk_wide("2") && !fw::full_walk_wide("1") && !fw::full_walk_wide("0") && !fw::full_walk_wide("") &&
              !fw::full_walk_wide(nullptr), "the words across the lanes form at 2 only");
}

static void parts() {
    bool ok = true;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        uint32_t next = 0u;
        for (uint32_t c = 0u; c < world; ++c) {
            const fw::VocabPart p = fw::vocab_part(129280u, world, c);
            ok = ok && p.first == next && p.count == 129280u / world;
            next += p.count;
        }
        ok = ok && next == 129280u;
    }
    check(ok, "129,280 words: V / world a card, contiguous, at 1, 2, 4, 8 cards");
    const fw::VocabPart a = fw::vocab_part(10u, 3u, 0u), b = fw::vocab_part(10u, 3u, 1u), c = fw::vocab_part(10u, 3u, 2u);
    check(a.first == 0u && a.count == 4u && b.first == 4u && b.count == 3u && c.first == 7u && c.count == 3u,
          "10 words on 3 cards: 4, 3, 3");
    check(fw::vocab_part(10u, 0u, 0u).count == 0u && fw::vocab_part(10u, 3u, 3u).count == 0u,
          "world 0 and a card outside the world: no words");
}

static float rnd(std::mt19937& g, int lo, int hi) {
    return std::ldexp(std::uniform_real_distribution<float>(-1.0f, 1.0f)(g), std::uniform_int_distribution<int>(lo, hi)(g));
}

// Sums of 256 terms over many magnitudes, so another order rounds differently.
static void dot_order() {
    std::mt19937 g(17u);
    uint32_t     same = 0u, plain_diff = 0u, cases = 0u;
    for (uint32_t n : {64u, 128u, 256u, 272u, 320u}) {
        std::vector<float> a(n), b(n);
        for (uint32_t k = 0u; k < 4000u; ++k, ++cases) {
            for (uint32_t i = 0u; i < n; ++i) a[i] = rnd(g, -12, 12), b[i] = rnd(g, -12, 12);
            const float want = banz::core::drafts::detail::dot_f32_avx512(a.data(), b.data(), n);
            same += bits(fw::pair_dot_ordered(a.data(), b.data(), n)) == bits(want);
            float plain = 0.0f;
            for (uint32_t i = 0u; i < n; ++i) plain += a[i] * b[i];
            plain_diff += bits(plain) != bits(want);
        }
    }
    check(same == cases, "ordered dot equals the runner's AVX-512 dot bit for bit: " + std::to_string(same) + " of " +
                             std::to_string(cases));
    check(plain_diff > cases / 10u, "a left to right sum differs often (the check sees the order): " +
                                        std::to_string(plain_diff));
}

struct World {
    uint32_t           vocab = 0u, rank = 0u;
    std::vector<float> pred, succ;
    banz::spec::PairTables tables() const { return banz::spec::PairTables{pred.data(), succ.data(), rank, vocab}; }
};

// Tables with two words that score the same after every word (equal succ rows, on different cards at 2 cards and up)
// and logits with equal unary values for them, -inf and NaN words, and whole -inf rows.
static World make_world(uint32_t vocab, uint32_t rank, uint32_t seed) {
    std::mt19937 g(seed);
    World        w{vocab, rank, std::vector<float>(size_t(vocab) * rank), std::vector<float>(size_t(vocab) * rank)};
    for (float& x : w.pred) x = rnd(g, -3, 0);
    for (float& x : w.succ) x = rnd(g, -3, 0);
    const uint32_t twin = vocab / 2u + 3u;
    std::memcpy(&w.succ[size_t(twin) * rank], &w.succ[7u * size_t(rank)], rank * 4u);
    return w;
}

static std::vector<float> make_logits(uint32_t vocab, uint32_t rows, uint32_t seed) {
    std::mt19937       g(seed);
    std::vector<float> l(size_t(rows) * vocab);
    const float        inf = std::numeric_limits<float>::infinity();
    for (uint32_t r = 0u; r < rows; ++r) {
        float* row = &l[size_t(r) * vocab];
        for (uint32_t v = 0u; v < vocab; ++v) row[v] = std::uniform_real_distribution<float>(-4.0f, 4.0f)(g);
        row[7] = 6.0f, row[vocab / 2u + 3u] = 6.0f;  // the twins: equal scores, the lower id must win
        row[(r * 31u) % vocab] = -inf;
        row[(r * 57u + 5u) % vocab] = std::numeric_limits<float>::quiet_NaN();
        if (r % 11u == 10u) std::fill(row, row + vocab, -inf);
    }
    return l;
}

// The host greedy walk over every word (the runner's walk at width = vocabulary).
static std::vector<int32_t> host_walk(const World& w, const float* rows, uint32_t steps, int32_t anchor) {
    std::vector<int32_t> ids(w.vocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> unary(size_t(steps) * w.vocab);
    for (uint32_t s = 0u; s < steps; ++s) {
        std::memcpy(&unary[size_t(s) * w.vocab], rows + size_t(s) * w.vocab, w.vocab * 4u);
    }
    std::vector<int32_t> cand(size_t(steps) * w.vocab);
    for (uint32_t s = 0u; s < steps; ++s) std::memcpy(&cand[size_t(s) * w.vocab], ids.data(), w.vocab * 4u);
    mtp::MtpConfig cfg{};
    cfg.block_size = steps;
    return mtp::greedy_markov_walk_candidates(cfg, w.tables(), cand.data(), unary.data(), w.vocab, steps, anchor).tokens;
}

// Card c's logits [chats * steps][part count] cut from the whole rows.
static std::vector<std::vector<float>> split(const std::vector<float>& l, uint32_t vocab, uint32_t rows, uint32_t world) {
    std::vector<std::vector<float>> out(world);
    for (uint32_t c = 0u; c < world; ++c) {
        const fw::VocabPart p = fw::vocab_part(vocab, world, c);
        out[c].resize(size_t(rows) * p.count);
        for (uint32_t r = 0u; r < rows; ++r) std::memcpy(&out[c][size_t(r) * p.count], &l[size_t(r) * vocab + p.first], p.count * 4u);
    }
    return out;
}

static void walks() {
    const World    w     = make_world(1000u, 256u, 5u);
    const uint32_t steps = 5u;
    uint32_t       cases = 0u, equal = 0u, twin_wins = 0u;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        for (uint32_t chats = 1u; chats <= 24u; ++chats) {
            const std::vector<float> l = make_logits(w.vocab, chats * steps, 100u + chats);
            const auto               cards = split(l, w.vocab, chats * steps, world);
            std::vector<const float*> rows;
            for (const auto& c : cards) rows.push_back(c.data());
            std::vector<int32_t> anchors(chats);
            for (uint32_t i = 0u; i < chats; ++i) anchors[i] = i == 3u ? -1 : (i == 5u ? 5000 : int32_t((i * 97u) % w.vocab));
            const auto got = fw::full_walk_chats(w.tables(), world, rows, anchors, steps);
            for (uint32_t i = 0u; i < chats; ++i, ++cases) {
                const auto want = host_walk(w, &l[size_t(i) * steps * w.vocab], steps, anchors[i]);
                equal += i < got.size() && got[i] == want;
                for (int32_t t : want) twin_wins += t == 7;
            }
        }
    }
    check(equal == cases, "card form equals the host walk over every word at 1, 2, 4, 8 cards, 1 to 24 chats: " +
                              std::to_string(equal) + " of " + std::to_string(cases));
    check(twin_wins > 0u, "the tie across cards came up and went to the lower id: " + std::to_string(twin_wins));
}

// The walk over the top 64 words of each row picks other words on some rows: the check sees the width.
static void width_matters() {
    const World    w     = make_world(1000u, 256u, 9u);
    const uint32_t steps = 5u, chats = 24u;
    std::vector<float> l = make_logits(w.vocab, chats * steps, 77u);
    for (float& x : l) x = std::isfinite(x) ? x * 0.05f : x;  // the pair term weighs more than the unary spread
    const auto                cards = split(l, w.vocab, chats * steps, 1u);
    std::vector<const float*> rows{cards[0].data()};
    std::vector<int32_t>      anchors(chats, 11);
    const auto                got = fw::full_walk_chats(w.tables(), 1u, rows, anchors, steps);
    uint32_t                  diff = 0u;
    for (uint32_t i = 0u; i < chats; ++i) {
        std::vector<int32_t> ids;
        std::vector<float>   vals, unary;
        std::vector<int32_t> cand;
        for (uint32_t s = 0u; s < steps; ++s) {
            const float* row = &l[(size_t(i) * steps + s) * w.vocab];
            banz::dsv41::top_candidates(std::span<const float>(row, w.vocab), 64u, ids, vals);
            cand.insert(cand.end(), ids.begin(), ids.end());
            unary.insert(unary.end(), vals.begin(), vals.end());
        }
        mtp::MtpConfig cfg{};
        cfg.block_size = steps;
        const auto top = mtp::greedy_markov_walk_candidates(cfg, w.tables(), cand.data(), unary.data(), 64u, steps, 11).tokens;
        diff += i >= got.size() || top != got[i];
    }
    check(diff > 0u, "the top 64 walk differs from the whole vocabulary walk on " + std::to_string(diff) + " of 24 chats");
}

// FP8 tables: codes within 240, every row's peak at 240, values within half a step of FP8 (relative 1/16 of the row
// peak at worst), and the FP8 walk equal to a plain host walk over the decoded tables written here, at every world.
// FP8_143 by its definition (sign, 4 exponent bits with bias 7, 3 mantissa bits, exponent 15 NaN, 0 subnormal), and
// the nearest code by search (ties to the even code), as references for the core codec.
static float fp8_value(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const float mag = e == 15 ? std::nanf("") : (e == 0 ? m / 512.0f : (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7));
    return (c & 0x80) ? -mag : mag;
}

static uint8_t fp8_nearest(float x) {
    const float ax = std::min(std::fabs(x), 240.0f);
    uint8_t best = 0u;
    for (uint32_t c = 1u; c <= 0x77u; ++c) {
        const float e = std::fabs(ax - fp8_value(uint8_t(c))), b = std::fabs(ax - fp8_value(best));
        if (e < b || (e == b && (c & 1u) == 0u)) best = uint8_t(c);
    }
    return uint8_t((std::signbit(x) ? 0x80u : 0u) | best);
}

static std::vector<int32_t> fp8_plain_walk(const fw::Fp8Pairs& q, const float* rows, uint32_t steps, int32_t anchor) {
    std::vector<int32_t> out;
    std::vector<float>   u(q.rank), s(q.rank);
    bool                 has = anchor >= 0 && uint32_t(anchor) < q.vocab;
    for (uint32_t k = 0u; has && k < q.rank; ++k) u[k] = fp8_value(q.pred[size_t(anchor) * q.rank + k]) * q.pred_scale[anchor];
    for (uint32_t st = 0u; st < steps; ++st) {
        float   best = 0.0f;
        int32_t id   = -1;
        for (uint32_t w = 0u; w < q.vocab; ++w) {
            for (uint32_t k = 0u; k < q.rank; ++k) s[k] = fp8_value(q.succ[size_t(w) * q.rank + k]);
            const float z = rows[size_t(st) * q.vocab + w] + (has ? fw::pair_dot_ordered(u.data(), s.data(), q.rank) * q.succ_scale[w] : 0.0f);
            if (std::isfinite(z) && (id < 0 || z > best)) best = z, id = int32_t(w);
        }
        if (id < 0) break;
        out.push_back(id);
        for (uint32_t k = 0u; k < q.rank; ++k) u[k] = fp8_value(q.pred[size_t(id) * q.rank + k]) * q.pred_scale[id];
        has = true;
    }
    return out;
}

// The core FP8 codec against FP8_143 by its definition: every code's value, and the code of values over all
// magnitudes, the midpoints between codes (ties to even) and values past 240.
static void fp8_codec() {
    uint32_t bad = 0u, n = 0u;
    for (uint32_t c = 0u; c < 256u; ++c) {
        const float a = fw::fp8_143_value(uint8_t(c)), b = fp8_value(uint8_t(c));
        bad += !((std::isnan(a) && std::isnan(b)) || (a == b && std::signbit(a) == std::signbit(b)));
    }
    std::mt19937 g(3u);
    std::vector<float> xs;
    for (uint32_t c = 1u; c < 0x77u; ++c) xs.push_back(0.5f * (fp8_value(uint8_t(c)) + fp8_value(uint8_t(c + 1u))));
    for (uint32_t i = 0u; i < 200000u; ++i) xs.push_back(rnd(g, -14, 9));
    xs.insert(xs.end(), {0.0f, -0.0f, 240.0f, 241.0f, -1000.0f, 1e-30f});
    for (float x : xs) {
        for (float s : {1.0f, -1.0f}) {
            const bool diff = fw::fp8_143_code(s * x) != fp8_nearest(s * x);
            if (diff && bad < 3u) std::printf("    fp8 code of %.9g: core %u, definition %u\n", s * x, fw::fp8_143_code(s * x), fp8_nearest(s * x));
            bad += diff, ++n;
        }
    }
    check(bad == 0u, "FP8 codec equals FP8_143 by its definition on 256 codes and " + std::to_string(n) +
                         " values: " + std::to_string(bad) + " differ");
}

static void fp8_tables() {
    const World    w = make_world(1000u, 256u, 13u);
    fw::Fp8Pairs   q;
    std::string    err;
    check(fw::quantize_pairs_fp8(w.tables(), q, &err) && q.ready(), "FP8 tables built: " + err);
    uint32_t bad = 0u, peaks = 0u;
    for (uint32_t v = 0u; v < w.vocab; ++v) {
        float top = 0.0f;
        for (uint32_t k = 0u; k < w.rank; ++k) {
            const size_t at = size_t(v) * w.rank + k;
            const float  d  = fp8_value(q.succ[at]);
            top = std::max(top, std::fabs(d));
            bad += !(std::fabs(d) <= 240.0f) || std::fabs(d * q.succ_scale[v] - w.succ[at]) > q.succ_scale[v] * 8.0f;
        }
        peaks += top == 240.0f;
    }
    check(bad == 0u && peaks == w.vocab, "FP8 codes finite, within one step of the value, every row peak 240: bad " +
                                             std::to_string(bad) + ", peaks " + std::to_string(peaks));
    uint32_t cases = 0u, equal = 0u, moved = 0u;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        const uint32_t chats = 6u, steps = 5u;
        const std::vector<float> l = make_logits(w.vocab, chats * steps, 300u + world);
        const auto               cards = split(l, w.vocab, chats * steps, world);
        std::vector<const float*> rows;
        for (const auto& c : cards) rows.push_back(c.data());
        std::vector<int32_t> anchors{1, 2, -1, 40, 999, 7};
        const auto got = fw::full_walk_chats(q, world, rows, anchors, steps);
        const auto exact = fw::full_walk_chats(w.tables(), world, rows, anchors, steps);
        for (uint32_t i = 0u; i < chats; ++i, ++cases) {
            equal += got[i] == fp8_plain_walk(q, &l[size_t(i) * steps * w.vocab], steps, anchors[i]);
            moved += got[i] != exact[i];
        }
    }
    check(equal == cases, "FP8 card form equals the plain FP8 walk at 1, 2, 4, 8 cards: " + std::to_string(equal) +
                              " of " + std::to_string(cases) + " (" + std::to_string(moved) + " differ from exact)");
}

// The FP8 card order by its definition (byte 4l + b of a row is k = 64b + l, banz_pair_walk.h) and the upload's rows.
static void fp8_card_order() {
    std::vector<uint32_t> seen(256u, 0u);
    for (uint32_t l = 0u; l < 64u; ++l) {
        for (uint32_t b = 0u; b < 4u; ++b) seen[fw::fp8_card_k(4u * l + b)] += fw::fp8_card_k(4u * l + b) == 64u * b + l;
    }
    check(std::count(seen.begin(), seen.end(), 1u) == 256, "FP8 card order: byte 4l + b holds k = 64b + l, each k once");
    const uint32_t       vocab = 50u, rank = 256u;
    std::vector<uint8_t> codes(size_t(vocab) * rank), out;
    for (size_t i = 0u; i < codes.size(); ++i) codes[i] = uint8_t((i * 131u + 7u) & 0xFFu);
    std::string          err;
    const fw::VocabPart  part{13u, 20u};
    bool                 same = fw::fp8_card_rows(codes.data(), codes.size(), rank, part, out, &err) &&
                out.size() == size_t(part.count) * rank;
    for (uint32_t w = 0u; same && w < part.count; ++w) {
        for (uint32_t e = 0u; e < rank; ++e) same = same && out[size_t(w) * rank + e] == codes[size_t(part.first + w) * rank + fw::fp8_card_k(e)];
    }
    check(same, "fp8_card_rows: 20 words from word 13 in the FP8 card order: " + err);
    check(!fw::fp8_card_rows(codes.data(), codes.size(), 128u, part, out, &err), "rank 128 refused: " + err);
    check(!fw::fp8_card_rows(codes.data(), codes.size(), rank, fw::VocabPart{40u, 20u}, out, &err),
          "a part past the codes refused: " + err);
}

// The card chain on the host (zero padded slots, rank order FP32 sum as the exchange, one read of the heads at the
// end) against the FP8 card form's walk and the plain FP8 walk, at 1, 2, 4, 8 cards and 1 to 24 chats, with tables
// whose codes include 0x80 (minus zero) and FP8 subnormals; and the counts of one draft.
static void card_chain() {
    World w = make_world(1000u, 256u, 21u);
    for (size_t i = 3u; i < w.pred.size(); i += 389u) w.pred[i] = w.succ[i] = -1.0e-9f;  // FP8 code 0x80
    fw::Fp8Pairs q;
    std::string  err;
    check(fw::quantize_pairs_fp8(w.tables(), q, &err), "FP8 tables for the chain: " + err);
    const size_t minus_zero = size_t(std::count(q.pred.begin(), q.pred.end(), uint8_t(0x80u)));
    size_t       subnormal  = 0u;
    for (uint8_t c : q.succ) subnormal += (c & 0x78u) == 0u && (c & 0x07u) != 0u;
    const uint32_t steps = 5u;
    uint32_t       cases = 0u, equal = 0u, plain = 0u;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        for (uint32_t chats : {1u, 2u, 3u, 4u, 8u, 24u}) {
            const std::vector<float> l = make_logits(w.vocab, chats * steps, 500u + chats + world);
            const auto               cards = split(l, w.vocab, chats * steps, world);
            std::vector<const float*> rows;
            for (const auto& c : cards) rows.push_back(c.data());
            std::vector<int32_t> anchors(chats);
            for (uint32_t i = 0u; i < chats; ++i) anchors[i] = i == 1u ? -1 : (i == 2u ? 7000 : int32_t((i * 61u + 3u) % w.vocab));
            const auto got  = fw::card_walk_host(q, world, rows, anchors, steps);
            const auto want = fw::full_walk_chats(q, world, rows, anchors, steps);
            for (uint32_t i = 0u; i < chats; ++i, ++cases) {
                equal += i < got.size() && got[i] == want[i];
                plain += i < got.size() && got[i] == fp8_plain_walk(q, &l[size_t(i) * steps * w.vocab], steps, anchors[i]);
            }
        }
    }
    check(equal == cases && plain == cases && minus_zero > 0u && subnormal > 0u,
          "card chain on the host equals the FP8 card form and the plain FP8 walk: " + std::to_string(equal) + " and " +
              std::to_string(plain) + " of " + std::to_string(cases) + " (codes 0x80 " + std::to_string(minus_zero) +
              ", subnormal " + std::to_string(subnormal) + ")");
    const fw::CardWalkCounts n = fw::card_walk_counts(4u, 1u, 5u, 256u);
    check(n.exchanges == 5u && n.exchange_bytes == 4128u && n.read_bytes == 160u,
          "one draft at 4 cards, 1 chat: 5 exchanges of 4,128 B, one read of 160 B");
    std::vector<float> heads(size_t(2u) * 1u * 2u * 2u, 0.0f);  // 2 positions, 1 chat, 2 cards
    heads[0] = 1.0f, heads[1] = 9.0f, heads[2] = 1.0f, heads[3] = 4.0f;  // a tie: the lower id
    heads[4] = -std::numeric_limits<float>::infinity(), heads[5] = -1.0f, heads[6] = 0.0f, heads[7] = -1.0f;
    const auto d = fw::drafts_from_heads(heads, 2u, 1u, 2u);
    check(d.size() == 1u && d[0] == std::vector<int32_t>{4}, "drafts from the heads: a tie to the lower id, a stop");
}

// The launch shape of one card: the refusals, the buffer bytes and the SRFs at 4 cards, 1 and 4 chats.
static void card_launch() {
    std::string     err;
    fw::CardWalkShape s{129280u, 4u, 2u, 1u, 5u, 5u};
    check(fw::card_walk_shape_ok(s, &err), "4 cards, card 2, 1 chat, 5 rows, 5 positions: ok " + err);
    const fw::CardWalkBytes b = fw::card_walk_bytes(s);
    check(b.codes == 32320u * 256u && b.scales == 32320u * 4u && b.exchange == 4u * 258u * 4u && b.boxes == 24u * 2u * 4u,
          "bytes: 8,273,920 codes, 129,280 scales, 4,128 an exchange, 192 boxes");
    const auto p = fw::card_walk_part_srfs(s, 3u);
    const auto q = fw::card_walk_slot_srfs(s);
    check(p == std::array<uint32_t, 4>{3u, 5u, 64640u, 24u} && q == std::array<uint32_t, 3>{2u, 64640u, 24u},
          "SRFs: part {step 3, 5 rows, first 64,640, 24 boxes}, slot {card 2, 64,640, 24}");
    check(fw::card_walk_bytes(s).wide_codes == 253u * 256u * 128u * 2u, "bytes: 16,580,608 of the words across the lanes form");
    fw::CardWalkShape four = s;
    four.chats = 4u, four.rows = 20u;
    check(fw::card_walk_shape_ok(four, &err) && fw::card_walk_bytes(four).exchange == 4u * 4u * 258u * 4u,
          "4 chats in 20 rows: ok, 16,512 B an exchange");
    four.chats = 5u, four.rows = 25u;
    check(!fw::card_walk_shape_ok(four, &err), "5 chats refused (kernel v1 serves 1 to 4): " + err);
    four.chats = 4u, four.rows = 19u;
    check(!fw::card_walk_shape_ok(four, &err), "rows short of 4 chats x 5 refused: " + err);
    fw::CardWalkShape bad = s;
    bad.card = 4u;
    check(!fw::card_walk_shape_ok(bad, &err), "a card outside the world refused: " + err);
    bad = s, bad.steps = 6u;
    check(!fw::card_walk_shape_ok(bad, &err), "6 positions refused: " + err);
}

// The chat limit of the card walk (BANZ_CORE_WALK_CHATS): 4 unless set, 1 to 16, and the shapes and buffers of a limit.
static void chat_limit() {
    uint32_t n = 0u;
    check(fw::walk_chats() == 4u && fw::walk_chats_room() == 4u, "switch unset: 4 chats, room for 4");
    check(fw::parse_walk_chats("1", n) && n == 1u && fw::parse_walk_chats("16", n) && n == 16u, "1 and 16 are taken");
    for (const char* bad : {"0", "17", "", "x", "4x", "-1", " 4"}) {
        check(!fw::parse_walk_chats(bad, n), std::string("refused: \"") + bad + "\"");
    }
    std::string       err;
    fw::CardWalkShape s{129280u, 4u, 2u, 16u, 80u, 5u};
    check(!fw::card_walk_shape_ok(s, &err), "16 chats at the limit 4 refused: " + err);
    s.max_chats = 16u;
    check(fw::card_walk_shape_ok(s, &err), "16 chats in 80 rows at the limit 16: ok " + err);
    check(fw::card_walk_bytes(s).exchange == 16u * 4u * 258u * 4u && fw::card_walk_bytes(s).boxes == 16u * 24u * 8u,
          "16 chats: 66,048 B an exchange, 3,072 B of box results");
    s.chats = 17u, s.rows = 85u;
    check(!fw::card_walk_shape_ok(s, &err), "17 chats refused: " + err);
    s.max_chats = 17u;
    check(!fw::card_walk_shape_ok(s, &err), "a limit above 16 refused: " + err);
}

// The words across the lanes form: row r of a block of 128 words holds rank index wide_card_k(r), word 64h + l of the
// block at element 2l + h, each code as the BF16 of its value; words past the part are zeros.
static void wide_card_order() {
    std::vector<uint32_t> seen(256u, 0u);
    for (uint32_t r = 0u; r < 256u; ++r) ++seen[fw::wide_card_k(r)];
    check(std::count(seen.begin(), seen.end(), 1u) == 256, "wide card order: every rank index once");
    const uint32_t       rank = 256u, vocab = 300u;
    std::vector<uint8_t> codes(size_t(vocab) * rank);
    for (size_t i = 0u; i < codes.size(); ++i) codes[i] = uint8_t(((i * 31u + i / 256u) % 120u) | (i % 3u == 0u ? 0x80u : 0u));
    const fw::VocabPart   part{13u, 200u};
    std::vector<uint16_t> out;
    std::string           err;
    bool same = fw::wide_card_rows(codes.data(), codes.size(), rank, part, out, &err) && out.size() == 2u * 256u * 128u;
    for (uint32_t w = 0u; same && w < 256u; ++w) {
        for (uint32_t r = 0u; r < rank; ++r) {
            const uint32_t bits = uint32_t(out[(size_t(w / 128u) * rank + r) * 128u + 2u * (w % 64u) + (w % 128u) / 64u]) << 16;
            const float    want = w < part.count ? fw::fp8_143_value(codes[size_t(part.first + w) * rank + fw::wide_card_k(r)]) : 0.0f;
            same = same && std::memcmp(&bits, &want, 4) == 0;
        }
    }
    check(same, "wide_card_rows: 200 words from word 13, two blocks: " + err);
    check(!fw::wide_card_rows(codes.data(), codes.size(), 128u, part, out, &err), "rank 128 refused: " + err);
    check(!fw::wide_card_rows(codes.data(), codes.size(), rank, fw::VocabPart{200u, 101u}, out, &err), "past the end refused: " + err);
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    card_launch();
    chat_limit();
    fp8_codec();
    fp8_tables();
    fp8_card_order();
    wide_card_order();
    card_chain();
    lever();
    parts();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
        dot_order();
    } else {
        check(false, "this CPU has no AVX-512: the host walk's order cannot be checked here");
    }
    walks();
    width_matters();
    std::printf("SUMMARY test_core_full_walk failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
