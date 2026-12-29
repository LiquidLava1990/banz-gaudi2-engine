// CPU test of the common core's step chain rules: the greedy pick (banz/core/pick_rule.hpp) on the six card layouts
// against the host rule restated here, its card records through a BF16 exchange sum, the card draft check's
// certificate (banz/core/spec_accept.hpp) against the host's greedy check restated here, and the discard rule
// (banz/core/step_chain.hpp) on a fake card of ring rows and parity copies. Planted controls must fail.
#include "banz/core/parts_registry.hpp"
#include "banz/core/pick_rule.hpp"
#include "banz/core/spec_accept.hpp"
#include "banz/core/step_chain.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace pk = banz::core::pick;
namespace sc = banz::core::step_chain;
namespace sp = banz::spec;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

static constexpr float kInf = std::numeric_limits<float>::infinity();

// The host's greedy pick over a whole row, restated from the live host path at 5314254: the first index of
// the greatest finite value (-0 equals +0), -1 when a NaN or +inf is anywhere or no value is finite.
static int32_t host_pick(const std::vector<float>& row) {
    float   best = -kInf;
    int32_t id   = -1;
    bool    bad  = false;
    for (size_t i = 0u; i < row.size(); ++i) {
        const float v = row[i];
        if (std::isnan(v) || v == kInf) bad = true;
        if (!std::isfinite(v)) continue;
        if (id < 0 || v > best) {
            best = v;
            id   = static_cast<int32_t>(i);
        }
    }
    return bad ? -1 : id;
}

// Rank r's share of `vocab` over `ways` shards: the first vocab % ways shards take one more.
static void shard_range(uint32_t vocab, uint32_t ways, uint32_t r, uint32_t& base, uint32_t& count) {
    const uint32_t q = vocab / ways, extra = vocab % ways;
    base  = r * q + std::min(r, extra);
    count = q + (r < extra ? 1u : 0u);
}

// The six layouts of CORE_RULES.md; the head's vocabulary split is the tensor ways of the layout.
static const banz::core::LayoutKey kLayouts[] = {
    {banz::core::LayoutKind::kTensor, 1u}, {banz::core::LayoutKind::kTensor, 2u},
    {banz::core::LayoutKind::kTensor, 4u}, {banz::core::LayoutKind::kTensor, 8u},
    {banz::core::LayoutKind::kExpert, 4u}, {banz::core::LayoutKind::kExpert, 8u}};

static uint32_t head_ways(banz::core::LayoutKey key) {
    banz::core::CardLayout l{};
    return banz::core::make_layout(key, 0u, l, nullptr) ? l.tensor_ways : 0u;
}

// A row of kind `kind` (0 random, 1 ties at the max across shards, 2 NaN in one shard, 3 +inf, 4 all -inf, 5 signed
// zeros at the max, 6 the max on shard edges, 7 -inf mixed in).
static std::vector<float> make_row(std::mt19937& rng, uint32_t vocab, uint32_t ways, uint32_t kind) {
    std::uniform_real_distribution<float> val(-30.0f, 30.0f);
    std::uniform_int_distribution<uint32_t> pos(0u, vocab - 1u);
    std::vector<float> row(vocab);
    for (float& v : row) v = kind == 5u ? -std::fabs(val(rng)) - 1.0f : val(rng);
    if (kind == 1u) for (uint32_t k = 0u; k < 4u; ++k) row[pos(rng)] = 31.0f;
    if (kind == 2u) row[pos(rng)] = std::numeric_limits<float>::quiet_NaN();
    if (kind == 3u) row[pos(rng)] = kInf;
    if (kind == 4u) std::fill(row.begin(), row.end(), -kInf);
    if (kind == 5u) {
        row[pos(rng)] = -0.0f;
        row[pos(rng)] = 0.0f;
    }
    if (kind == 6u) {
        uint32_t base = 0u, count = 0u;
        shard_range(vocab, ways, ways - 1u, base, count);
        row[base] = 40.0f;
        row[base > 0u ? base - 1u : 0u] = 40.0f;
    }
    if (kind == 7u) for (uint32_t k = 0u; k < vocab / 3u; ++k) row[pos(rng)] = -kInf;
    return row;
}

// The pick through the core host path (the live vector scan, then the rank order merge); -2 when the
// shares miss the vocabulary.
static int32_t core_host_pick(const std::vector<float>& row, uint32_t ways, std::vector<pk::ShardPick>& picks) {
    picks.assign(ways, pk::ShardPick{});
    for (uint32_t r = 0u; r < ways; ++r) {
        uint32_t base = 0u, count = 0u;
        shard_range(static_cast<uint32_t>(row.size()), ways, r, base, count);
        pk::scan_shard_fast(row.data() + base, count, picks[r].best_val, picks[r].best_local_id, picks[r].any_nan);
        picks[r].shard_elems = count;
    }
    size_t        seen = 0u;
    const int32_t tok  = pk::merge_in_rank_order(picks.data(), ways, seen);
    return seen == row.size() ? tok : -2;
}

// BF16 with round to nearest even, written here apart from the core (the exchange sums in FP32 and rounds once).
static uint16_t bf16_rne(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t lsb = (bits >> 16u) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16u);
}

static float bf16_value(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16u;
    float          f    = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// The card path: every rank puts its record's pieces in its own place of a zeroed BF16 table, the exchange adds the
// tables in rank order in FP32 and rounds once, and every card merges the bytes it reads back. -3 if a piece is lost.
static int32_t card_pick(const std::vector<float>& row, uint32_t ways, const std::vector<pk::ShardPick>& picks) {
    const size_t          n = static_cast<size_t>(ways) * pk::kRecordPieces;
    std::vector<float>    sum(n, 0.0f);
    std::vector<uint8_t>  want(n, 0u);
    for (uint32_t r = 0u; r < ways; ++r) {
        uint32_t base = 0u, count = 0u;
        shard_range(static_cast<uint32_t>(row.size()), ways, r, base, count);
        const pk::Record rec = pk::encode_record(picks[r], base);
        for (size_t e = 0u; e < n; ++e) {
            const bool    own   = e / pk::kRecordPieces == r;
            const uint8_t piece = own ? rec[e % pk::kRecordPieces] : 0u;
            if (own) want[e] = piece;
            sum[e] += bf16_value(pk::piece_bf16(piece));
        }
    }
    std::vector<uint8_t> got(n, 0u);
    for (size_t e = 0u; e < n; ++e) {
        if (!pk::piece_from_bf16(bf16_rne(sum[e]), got[e]) || got[e] != want[e]) return -3;
    }
    return pk::merge_records(got.data(), ways);
}

// The core host path and the card path equal the restated host rule on every row kind, vocabulary and layout.
static void check_pick_layouts() {
    std::mt19937 rng(20261223u);
    for (const banz::core::LayoutKey key : kLayouts) {
        const uint32_t ways = head_ways(key);
        size_t rows = 0u, host_bad = 0u, card_bad = 0u, minus_one = 0u;
        for (const uint32_t vocab : {1u * ways, 37u * ways + 3u, 1031u}) {
            for (uint32_t kind = 0u; kind < 8u; ++kind) {
                for (uint32_t t = 0u; t < 40u; ++t) {
                    const std::vector<float> row = make_row(rng, vocab, ways, kind);
                    std::vector<pk::ShardPick> picks;
                    const int32_t want = host_pick(row);
                    host_bad += core_host_pick(row, ways, picks) != want;
                    card_bad += card_pick(row, ways, picks) != want;
                    minus_one += want == -1;
                    ++rows;
                }
            }
        }
        char what[160];
        std::snprintf(what, sizeof(what), "%s%u: %zu rows (%zu give -1): host path %zu off, card records %zu off",
                      key.kind == banz::core::LayoutKind::kTensor ? "TP" : "EP", key.world, rows, minus_one, host_bad,
                      card_bad);
        check(ways == key.world && host_bad == 0u && card_bad == 0u && minus_one > 0u, what);
    }
}

static bool same_pick(float v0, int32_t i0, bool n0, float v1, int32_t i1, bool n1) {
    return i0 == i1 && n0 == n1 && std::memcmp(&v0, &v1, sizeof(v0)) == 0;
}

// Every scan path this CPU has gives the scalar rule's result on `row`.
static bool same_scans(const std::vector<float>& row, uint32_t& paths) {
    float   v0 = 0.0f, v1 = 0.0f;
    int32_t i0 = 0, i1 = 0;
    bool    n0 = false, n1 = false;
    pk::scan_shard(row.data(), row.size(), v0, i0, n0);
    pk::scan_shard_fast(row.data(), row.size(), v1, i1, n1);
    bool same = same_pick(v0, i0, n0, v1, i1, n1);
    paths     = 1u;
#ifdef BANZ_CORE_PICK_X86
    if (pk::isa_level() >= 1) {
        pk::scan_shard_avx2(row.data(), row.size(), v1, i1, n1);
        same  = same && same_pick(v0, i0, n0, v1, i1, n1);
        paths = 2u;
    }
    if (pk::isa_level() >= 2) {
        pk::scan_shard_avx512(row.data(), row.size(), v1, i1, n1);
        same  = same && same_pick(v0, i0, n0, v1, i1, n1);
        paths = 3u;
    }
#endif
    return same;
}

// The vector scans equal the scalar rule on every row kind, with NaN, +inf, ties and -inf in vector blocks and tails.
static void check_vector_scans() {
    std::mt19937 rng(99u);
    size_t       shards = 0u, off = 0u;
    uint32_t     paths  = 0u;
    for (const uint32_t n : {1u, 7u, 8u, 15u, 16u, 31u, 33u, 63u, 64u, 65u, 127u, 129u, 1000u, 32320u}) {
        for (uint32_t kind = 0u; kind < 8u; ++kind) {
            for (uint32_t t = 0u; t < 6u; ++t) {
                off += !same_scans(make_row(rng, n, 1u, kind), paths);
                ++shards;
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof(what), "scans: %zu shards, %u paths on this CPU (scalar, AVX2, AVX-512), %zu off",
                  shards, paths, off);
    check(off == 0u, what);
}

// Signed zeros and the order key: -0 and +0 share a key, so the lower id wins as on the host; a key from the raw bits
// (the planted control) takes +0 over a lower id -0 and must differ.
static void check_signed_zero_key() {
    check(pk::order_key(-0.0f) == pk::order_key(0.0f), "order key: -0 and +0 share one key");
    const float vals[] = {-30.5f, -1.0f, -1e-30f, 0.0f, 1e-30f, 1.0f, 30.5f};
    bool        mono   = true;
    for (size_t i = 1u; i < sizeof(vals) / sizeof(vals[0]); ++i) {
        mono = mono && pk::order_key(vals[i - 1u]) < pk::order_key(vals[i]);
    }
    check(mono, "order key: the unsigned order of keys is the order of the values");
    std::vector<float> row = {-1.0f, -0.0f, -2.0f, 0.0f};
    std::vector<pk::ShardPick> picks;
    check(host_pick(row) == 1 && core_host_pick(row, 2u, picks) == 1 && card_pick(row, 2u, picks) == 1,
          "a -0 at id 1 beats a +0 at id 3 on the host path and the card path");
    uint32_t raw_neg = 0u, raw_pos = 0u;
    const float nz = -0.0f, pz = 0.0f;
    std::memcpy(&raw_neg, &nz, sizeof(raw_neg));
    std::memcpy(&raw_pos, &pz, sizeof(raw_pos));
    const uint32_t naive_neg = ~raw_neg, naive_pos = raw_pos | 0x80000000u;
    check(naive_pos > naive_neg, "control: a raw bit key orders +0 above -0, so it would pick id 3 (planted, caught)");
}

// One draft check on the card's CPU twin (cpu_verify_reference, greedy, eos id `eos`): accept count, bonus, hit eos.
static void card_check(const std::vector<int32_t>& drafts, const std::vector<int32_t>& greedy, int32_t eos,
                       int32_t& cnt, int32_t& bonus, int32_t& hit_eos) {
    const uint32_t k = static_cast<uint32_t>(drafts.size());
    const int32_t  meta[4] = {100, static_cast<int32_t>(k), eos, static_cast<int32_t>(sp::kOnDevSpecSlotFlagActive)};
    int32_t        out_meta[4] = {0, 0, 0, 0};
    std::vector<int32_t> emitted(k + 1u, -1);
    sp::OnDevSpecCpuRefInput in{};
    in.batch_size = 1u;
    in.max_k      = k;
    in.draft_ids  = k > 0u ? drafts.data() : nullptr;
    in.target_ids = greedy.data();
    in.slot_meta  = meta;
    sp::OnDevSpecCpuRefOutput out{};
    out.out_slot_meta = out_meta;
    out.out_emitted   = emitted.data();
    cnt = bonus = hit_eos = -9;
    if (!sp::cpu_verify_reference(in, out, nullptr)) return;
    cnt     = out_meta[1];
    bonus   = out_meta[2];
    hit_eos = out_meta[3];
}

// The host's greedy check restated from the live serve loop (accept_greedy, chain path): false where it fails the step.
static bool host_check(const std::vector<int32_t>& drafts, const std::vector<int32_t>& greedy, uint32_t& kept,
                       int32_t& bonus) {
    uint32_t a = 0u;
    while (a < drafts.size()) {
        if (greedy[a] < 0) return false;
        if (greedy[a] != drafts[a]) break;
        ++a;
    }
    if (greedy[a] < 0) return false;
    kept  = a;
    bonus = greedy[a];
    return true;
}

// Random checks with -1 picks planted: the certificate is 1 exactly where the host check passes, and then the card's
// count and bonus equal the host's; an eos stop always gives certificate 0.
static void check_accept_certificate() {
    std::mt19937 rng(7u);
    std::uniform_int_distribution<int32_t> tok(0, 9);
    std::uniform_int_distribution<uint32_t> pct(0u, 99u), len(0u, 5u);
    size_t cases = 0u, host_fail = 0u, wrong = 0u, eos_cert = 0u;
    for (uint32_t t = 0u; t < 20000u; ++t) {
        std::vector<int32_t> drafts(len(rng));
        for (int32_t& d : drafts) d = pct(rng) < 2u ? -1 : tok(rng);
        std::vector<int32_t> greedy(drafts.size() + 1u);
        for (size_t j = 0u; j < greedy.size(); ++j) {
            greedy[j] = (j < drafts.size() && pct(rng) < 70u) ? drafts[j] : tok(rng);
            if (pct(rng) < 8u) greedy[j] = -1;
        }
        int32_t  cnt = 0, bonus = 0, eos = 0, host_bonus = 0;
        uint32_t kept = 0u;
        card_check(drafts, greedy, -1, cnt, bonus, eos);
        const bool host_ok = host_check(drafts, greedy, kept, host_bonus);
        const bool cert    = sp::greedy_matches_host(cnt, bonus, eos);
        wrong += cert != host_ok || (host_ok && (cnt != static_cast<int32_t>(kept) + 1 || bonus != host_bonus));
        host_fail += !host_ok;
        card_check(drafts, greedy, drafts.empty() ? 3 : drafts[0], cnt, bonus, eos);
        eos_cert += eos != 0 && sp::greedy_matches_host(cnt, bonus, eos);
        ++cases;
    }
    char what[160];
    std::snprintf(what, sizeof(what), "draft check: %zu cases, %zu the host fails; certificate or result off in %zu",
                  cases, host_fail, wrong);
    check(wrong == 0u && host_fail > 0u && host_fail < cases, what);
    check(eos_cert == 0u, "draft check: a stop at an eos draft always gives certificate 0");
}

// A fake card ring: the position each row holds; a reader at q reads the newest `window` positions up to q.
struct FakeRing {
    uint32_t             rows = 0u, window = 0u;
    std::vector<int64_t> held;
    void write(int64_t first, int64_t n) {
        for (int64_t p = first; p < first + n; ++p) held[static_cast<size_t>(p % rows)] = p;
    }
    size_t misses(int64_t q) const {
        size_t bad = 0u;
        for (int64_t p = std::max<int64_t>(0, q - window + 1); p <= q; ++p) {
            bad += held[static_cast<size_t>(p % rows)] != p;
        }
        return bad;
    }
};

// Reader misses after: c committed, a queued chain of n rows thrown away (when `queue`), then the real step's m rows.
static size_t ring_run(uint32_t rows, uint32_t window, int64_t c, int64_t n, int64_t m, bool queue) {
    FakeRing ring{rows, window, std::vector<int64_t>(rows, -1)};
    ring.write(0, c);
    if (queue) ring.write(c, n);
    ring.write(c, m);
    size_t bad = 0u;
    for (int64_t q = c; q < c + m; ++q) bad += ring.misses(q);
    return bad;
}

// Every queued chain the rule allows leaves the readers as without it; every one it refuses is caught by a reader.
static void check_discard_rings() {
    size_t allowed = 0u, refused = 0u, allowed_bad = 0u, refused_unseen = 0u;
    for (const uint32_t rows : {128u, 144u, 160u}) {
        const uint32_t window = 128u;
        for (const int64_t c : {200, 1000, 4097}) {
            for (int64_t n = 1; n <= 40; ++n) {
                const sc::StateRegion r{sc::StateKind::kRing, rows, window};
                bool                  ok = true;
                for (int64_t x = c; x < c + n; ++x) {
                    const sc::QueuedWrite w{static_cast<uint64_t>(x), 0u};
                    ok = ok && sc::check_write(r, w, static_cast<uint64_t>(c), 0u) == sc::Verdict::kAllowed;
                }
                for (int64_t m = 1; m <= std::min<int64_t>(6, rows - window + 1); ++m) {
                    const size_t base = ring_run(rows, window, c, n, m, false);
                    const size_t with = ring_run(rows, window, c, n, m, true);
                    allowed += ok;
                    refused += !ok;
                    allowed_bad += ok && (with != base || base != 0u);
                    refused_unseen += !ok && with == base;
                }
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof(what),
                  "discard rings: %zu allowed runs, %zu with a reader change; %zu refused, %zu unseen", allowed,
                  allowed_bad, refused, refused_unseen);
    check(allowed > 0u && refused > 0u && allowed_bad == 0u && refused_unseen == 0u, what);
}

// The other verdicts: rows below the committed length, parity copies, scratch, other state, a ring under its window.
static void check_discard_verdicts() {
    const sc::StateRegion ring{sc::StateKind::kRing, 144u, 128u}, rows{sc::StateKind::kRows, 0u, 0u};
    const sc::StateRegion parity{sc::StateKind::kParity, 0u, 0u}, scratch{sc::StateKind::kScratch, 0u, 0u};
    check(sc::ring_write_end(144u, 128u, 1000u) == 1017u,
          "ring of 144 over 128 with 1000 kept: positions 1000 to 1016");
    check(sc::check_write(ring, {999u, 0u}, 1000u, 0u) == sc::Verdict::kBelowCommitted &&
              sc::check_write(ring, {1017u, 0u}, 1000u, 0u) == sc::Verdict::kRingOverrun,
          "ring: below the committed length and past the reuse bound are refused");
    check(sc::check_write({sc::StateKind::kRing, 100u, 128u}, {1000u, 0u}, 1000u, 0u) == sc::Verdict::kBadRegion,
          "ring smaller than its window is refused");
    check(sc::check_write(rows, {999u, 0u}, 1000u, 0u) == sc::Verdict::kBelowCommitted &&
              sc::check_write(rows, {5000u, 0u}, 1000u, 0u) == sc::Verdict::kAllowed,
          "rows without reuse: any position at or past the committed length");
    check(sc::check_write(parity, {0u, 1u}, 0u, 0u) == sc::Verdict::kAllowed &&
              sc::check_write(parity, {0u, 0u}, 0u, 0u) == sc::Verdict::kLiveCopy &&
              sc::check_write(parity, {0u, 2u}, 0u, 0u) == sc::Verdict::kLiveCopy,
          "parity: only the copy readers do not use");
    check(sc::check_write(scratch, {0u, 0u}, 9u, 0u) == sc::Verdict::kAllowed &&
              sc::check_write(sc::StateRegion{}, {0u, 0u}, 0u, 0u) == sc::Verdict::kNotAllowed,
          "scratch is free; any other state (an accumulator) is refused");
}

int main() {
    check_vector_scans();
    check_pick_layouts();
    check_signed_zero_key();
    check_accept_certificate();
    check_discard_rings();
    check_discard_verdicts();
    if (failures == 0) {
        std::printf("PASS: test_core_step_chain (all checks green)\n");
        return 0;
    }
    std::printf("FAIL: test_core_step_chain (%d failure(s))\n", failures);
    return 1;
}
