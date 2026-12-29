// Core host row sampler (banz/core/sampling/host_row.hpp): the full row sampler of the host path (penalties,
// vocabulary mask, FP8 logit scale, seeded draws) and the sampled verify block. The golden rows were written by the
// same cases run against the sampler before it moved into the core (tools p3 helpers, cand3 f0df470), so a move or a
// later cleanup that changes one bit of a pick, its probability or log probability fails here.
// `test_core_host_row --print` prints the rows in table form.
#include "banz/core/sampling/host_row.hpp"

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace hs = banz::rows;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

uint16_t bf16_of(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16u);
}

uint64_t bits_of(double d) {
    uint64_t u = 0u;
    std::memcpy(&u, &d, sizeof(u));
    return u;
}

// A row of `vocab` logits with a few peaks, the same on every build.
std::vector<uint16_t> make_row(uint32_t vocab, uint32_t salt) {
    std::vector<uint16_t> row(vocab);
    for (uint32_t v = 0u; v < vocab; ++v) {
        const uint32_t h = (v * 2654435761u) ^ (salt * 40503u);
        const float base = static_cast<float>(h % 1000u) / 250.0f - 2.0f;
        const float peak = (v % 97u == salt % 97u) ? 6.0f : ((v % 31u == 3u) ? 2.5f : 0.0f);
        row[v] = bf16_of(base + peak);
    }
    return row;
}

hs::SamplingParams params(float temp, int32_t top_k, float top_p, float min_p, uint64_t seed) {
    hs::SamplingParams sp{};
    sp.temperature = temp;
    sp.top_k = top_k;
    sp.top_p = top_p;
    sp.min_p = min_p;
    sp.seed = seed;
    sp.has_seed = true;
    return sp;
}

struct Row {
    int32_t tok;
    uint64_t prob_bits;
    uint64_t logprob_bits;
    bool nan;
};

Row row_of(const hs::HostSampleResult& r) { return Row{r.tok, bits_of(r.prob), bits_of(r.logprob), r.score_nan}; }

// Every case: greedy, masked, the fast path without top_k and top_p, min_p, top_k with top_p, penalties, a logit
// scale, +inf and an all NaN row, on a short row (scalar loop) and long rows (vector loop).
std::vector<Row> run_cases() {
    std::vector<Row> out;
    const std::vector<uint16_t> small = make_row(8u, 5u);
    const std::vector<uint16_t> big = make_row(4099u, 11u);
    const std::vector<uint16_t> big2 = make_row(129280u, 23u);
    out.push_back(row_of(hs::host_sample_bf16_logits(small.data(), 8u, params(0.0f, 0, 1.0f, 0.0f, 0u))));
    hs::VocabBitmaskPayload bm{};
    bm.active_cols = 8u;
    bm.mask_words = 1u;
    bm.words = {0x5Au};
    out.push_back(row_of(hs::host_sample_bf16_logits(small.data(), 8u, params(0.0f, 0, 1.0f, 0.0f, 0u), nullptr, &bm)));
    out.push_back(row_of(hs::host_sample_bf16_logits(small.data(), 8u, params(0.7f, 0, 1.0f, 0.0f, 9u), nullptr, &bm, 42u)));
    for (uint64_t nonce = 0u; nonce < 4u; ++nonce) {
        out.push_back(row_of(hs::host_sample_bf16_logits(big.data(), 4099u, params(1.0f, 0, 1.0f, 0.0f, 77u), nullptr,
                                                         nullptr, nonce)));
        out.push_back(row_of(hs::host_sample_bf16_logits(big.data(), 4099u, params(0.8f, 0, 1.0f, 0.05f, 77u), nullptr,
                                                         nullptr, nonce)));
        out.push_back(row_of(hs::host_sample_bf16_logits(big.data(), 4099u, params(0.6f, 40, 0.9f, 0.0f, 5u), nullptr,
                                                         nullptr, nonce)));
        out.push_back(row_of(hs::host_sample_bf16_logits(big2.data(), 129280u, params(1.0f, 0, 0.95f, 0.0f, 3u),
                                                         nullptr, nullptr, nonce, 0.5f)));
        out.push_back(row_of(hs::host_sample_bf16_logits(big2.data(), 129280u, params(0.9f, 0, 1.0f, 0.0f, 3u),
                                                         nullptr, nullptr, nonce, 1.25f)));
    }
    std::vector<int32_t> counts(4099u, 0);
    for (uint32_t v = 0u; v < 4099u; v += 97u) counts[v] = static_cast<int32_t>(1u + v % 3u);
    hs::SamplingParams pen = params(0.0f, 0, 1.0f, 0.0f, 0u);
    pen.rep_penalty = 1.3f;
    pen.pres_penalty = 0.4f;
    pen.freq_penalty = 0.2f;
    out.push_back(row_of(hs::host_sample_bf16_logits(big.data(), 4099u, pen, &counts)));
    pen.temperature = 0.9f;
    pen.seed = 12u;
    out.push_back(row_of(hs::host_sample_bf16_logits(big.data(), 4099u, pen, &counts, nullptr, 6u)));
    std::vector<uint16_t> inf_row = small;
    inf_row[6] = 0x7F80u;
    out.push_back(row_of(hs::host_sample_bf16_logits(inf_row.data(), 8u, params(0.0f, 0, 1.0f, 0.0f, 0u))));
    const std::vector<uint16_t> nan_row(8u, 0x7FC0u);
    out.push_back(row_of(hs::host_sample_bf16_logits(nan_row.data(), 8u, params(0.0f, 0, 1.0f, 0.0f, 0u))));
    return out;
}

// The golden rows (tok, prob bits, logprob bits, nan) from the sampler before the move.
const Row kGolden[] = {
    {5, 0x3fe900d576ed127cULL, 0xbfcf94d78eaa7057ULL, false},
    {3, 0x3fe858368c1e9351ULL, 0xbfd17fd227bd626cULL, false},
    {3, 0x3fec18adc3dd850cULL, 0xbfc0a6eee6811992ULL, false},
    {819, 0x3f243438f6b3e3b2ULL, 0xc0218e2470343943ULL, false},
    {884, 0x3f88bdca79c17681ULL, 0xc011aa212f308136ULL, false},
    {3406, 0x3fc1e7f51c510dd1ULL, 0xbfff78615d6b9a6cULL, false},
    {72814, 0x3ee65da0ef664517ULL, 0xc026e5a9bc55880fULL, false},
    {6231, 0x3f670d38734bf8c7ULL, 0xc0177e21eeb965b1ULL, false},
    {981, 0x3f833a63fbcadbe9ULL, 0xc012ac48e72a0099ULL, false},
    {1078, 0x3f860163f6449051ULL, 0xc01222212c9b1f50ULL, false},
    {690, 0x3fa0a9595f44d1f2ULL, 0xc00b66db30843e7aULL, false},
    {123507, 0x3eddcc2e83805da4ULL, 0xc027b5a9bd30e13bULL, false},
    {93434, 0x3f3a27c4bb1eea7aULL, 0xc01f4e21ed69058dULL, false},
    {11, 0x3fa26d5cf5504a87ULL, 0xc00a9891c85f9397ULL, false},
    {11, 0x3faa3ed9c026fe88ULL, 0xc007c4425bcf44abULL, false},
    {2824, 0x3fa0a9595f44d1f2ULL, 0xc00b66db30843e7aULL, false},
    {16661, 0x3ee6a11ed2b5d52dULL, 0xc026dfa9bd3277f4ULL, false},
    {48135, 0x3f69245e77376b46ULL, 0xc017253e6d2bfb6eULL, false},
    {787, 0x3f73f367c6628b8dULL, 0xc0154c48e46f9eb6ULL, false},
    {690, 0x3fa1c233949b721fULL, 0xc00ae44262921196ULL, false},
    {2048, 0x3f95f7c7e9ce9a28ULL, 0xc00ebc30b49b7b2fULL, false},
    {83359, 0x3ee6b7cb50708ef7ULL, 0xc026dda9bc443b00ULL, false},
    {58029, 0x3f327b8d8d221b48ULL, 0xc02058d8157eb2beULL, false},
    {2242, 0x3fb13dab66d556e7ULL, 0xc005954903e69db4ULL, false},
    {1078, 0x3f850442b6bcf8c8ULL, 0xc0125135282812c0ULL, false},
    {6, 0x3ff0000000000000ULL, 0x0000000000000000ULL, false},
    {-1, 0x0000000000000000ULL, 0xc6293e5939a08ceaULL, true},
};

void check_golden(const std::vector<Row>& got) {
    const size_t n = sizeof(kGolden) / sizeof(kGolden[0]);
    check(got.size() == n, "case count " + std::to_string(got.size()) + " against golden " + std::to_string(n));
    for (size_t i = 0u; i < got.size() && i < n; ++i) {
        const Row& a = got[i];
        const Row& b = kGolden[i];
        check(a.tok == b.tok && a.prob_bits == b.prob_bits && a.logprob_bits == b.logprob_bits && a.nan == b.nan,
              "case " + std::to_string(i) + " tok " + std::to_string(a.tok) + " golden " + std::to_string(b.tok));
    }
}

// A verify block whose drafts are the serial draws keeps every row, one wrong draft stops there, an end of text
// token stops it, and the penalty counts come back as they were.
void check_verify_block() {
    constexpr uint32_t kV = 4099u;
    constexpr uint32_t kN = 6u;
    std::vector<uint16_t> logits;
    for (uint32_t r = 0u; r < kN; ++r) {
        const std::vector<uint16_t> row = make_row(kV, 40u + r);
        logits.insert(logits.end(), row.begin(), row.end());
    }
    hs::SamplingParams sp = params(0.8f, 20, 0.9f, 0.0f, 31u);
    sp.freq_penalty = 0.3f;
    std::vector<int32_t> counts(kV, 0);
    std::vector<int32_t> serial_counts = counts;
    std::vector<int32_t> blk(kN, 0);
    blk[0] = 1;
    for (uint32_t r = 0u; r + 1u < kN; ++r) {
        const auto sr = hs::host_sample_bf16_logits(logits.data() + size_t(r) * kV, kV, sp, &serial_counts, nullptr,
                                                    100u + r);
        blk[r + 1u] = sr.tok;
        if (sr.tok >= 0) ++serial_counts[static_cast<uint32_t>(sr.tok)];
    }
    const auto all = hs::evaluate_sampled_verify_block(blk.data(), kN, logits.data(), kV, sp, &counts, 100u);
    check(all.accept_cnt == kN, "verify block of serial draws keeps " + std::to_string(all.accept_cnt) + " of 6");
    check(counts == std::vector<int32_t>(kV, 0), "verify block puts the penalty counts back");
    std::vector<int32_t> bad = blk;
    bad[3] = (bad[3] + 1) % static_cast<int32_t>(kV);
    const auto mid = hs::evaluate_sampled_verify_block(bad.data(), kN, logits.data(), kV, sp, &counts, 100u);
    check(mid.accept_cnt == 3u, "a wrong third draft stops at 3, got " + std::to_string(mid.accept_cnt));
    const int32_t eos = blk[2];
    const auto stop = hs::evaluate_sampled_verify_block(blk.data(), kN, logits.data(), kV, sp, &counts, 100u, nullptr,
                                                        [eos](int32_t t) { return t == eos; });
    check(stop.accept_cnt == 2u, "an end of text draw stops at 2, got " + std::to_string(stop.accept_cnt));
}

void check_helpers() {
    std::vector<uint16_t> staging = {1u, 2u, 3u, 4u};
    std::vector<uint16_t> copy;
    hs::safe_copy_bf16_logits(staging.data(), 4u, copy);
    staging[0] = 9u;
    check(copy == std::vector<uint16_t>({1u, 2u, 3u, 4u}), "safe copy keeps the staging bytes of its time");
    check(hs::splitmix64_hash(0u) == 0xE220A8397B1DCDAFULL, "splitmix64 of 0");
    check(hs::generate_unseeded_nonce() != 0u && hs::generate_unseeded_nonce() != hs::generate_unseeded_nonce(),
          "unseeded nonces are nonzero and differ");
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<Row> rows = run_cases();
    if (argc > 1 && std::string(argv[1]) == "--print") {
        for (const Row& r : rows) {
            std::printf("    {%d, 0x%016" PRIx64 "ULL, 0x%016" PRIx64 "ULL, %s},\n", r.tok, r.prob_bits,
                        r.logprob_bits, r.nan ? "true" : "false");
        }
        return 0;
    }
    check_golden(rows);
    check_verify_block();
    check_helpers();
    std::printf("[CORE-HOST-ROW] %s fails=%d cases=%zu\n", g_fail == 0 ? "PASS" : "FAIL", g_fail, rows.size());
    return g_fail == 0 ? 0 : 1;
}
