// SPDX-License-Identifier: Apache-2.0
// test_core_masked_pick: the serve loop's greedy pick under a request's vocabulary mask (serve/guided_draw.hpp
// masked_row and best_of) is the host's rule over the allowed ids. Rows with NaN, +inf, -inf, ties and signed zeros;
// random masks with and without the tail masked, an all allowed mask, no mask. The rule is restated here: the first
// index of the largest finite allowed value, -1 if an allowed value is NaN or +inf or none is finite; a disallowed NaN
// is ignored.
#include "banz/core/serve/guided_draw.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace cs = banz::core::serve;
namespace gd = banz::core::serve::guided_draw;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

constexpr float kInf = std::numeric_limits<float>::infinity();

std::vector<float> make_row(std::mt19937& rng, uint32_t vocab, uint32_t kind) {
    std::uniform_real_distribution<float>   val(-30.0f, 30.0f);
    std::uniform_int_distribution<uint32_t> pos(0u, vocab - 1u);
    std::vector<float>                      row(vocab);
    for (float& v : row) v = kind == 5u ? -std::fabs(val(rng)) - 1.0f : val(rng);
    if (kind == 1u) for (uint32_t k = 0u; k < 6u; ++k) row[pos(rng)] = 31.0f;
    if (kind == 2u) row[pos(rng)] = std::numeric_limits<float>::quiet_NaN();
    if (kind == 3u) row[pos(rng)] = kInf;
    if (kind == 4u) for (float& v : row) v = -kInf;
    if (kind == 5u) {
        row[pos(rng)] = -0.0f;
        row[pos(rng)] = 0.0f;
    }
    if (kind == 6u) for (uint32_t k = 0u; k < vocab / 2u; ++k) row[pos(rng)] = -kInf;
    return row;
}

// kind 0 none, 1 random bits with the tail masked, 2 random bits with the tail allowed, 3 every active bit set.
bool make_mask(std::mt19937& rng, uint32_t vocab, uint32_t kind, cs::VocabMask& m) {
    if (kind == 0u) return false;
    std::uniform_int_distribution<uint32_t> cols(1u, vocab);
    m             = cs::VocabMask{};
    m.active_cols = kind == 3u ? vocab : cols(rng);
    m.mask_tail   = kind != 2u;
    m.present     = true;
    m.words.assign((m.active_cols + 31u) / 32u, kind == 3u ? 0xFFFFFFFFu : 0u);
    if (kind != 3u) for (uint32_t& w : m.words) w = static_cast<uint32_t>(rng()) & static_cast<uint32_t>(rng());
    return true;
}

int32_t restated_pick(const std::vector<float>& row, const cs::VocabMask* m) {
    float   best    = -kInf;
    int32_t best_id = -1;
    for (uint32_t i = 0u; i < row.size(); ++i) {
        if (m != nullptr && !m->is_allowed(i)) continue;
        const float v = row[i];
        if (std::isnan(v) || v == kInf) return -1;
        if (std::isfinite(v) && (best_id < 0 || v > best)) {
            best    = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

int32_t pick(const std::vector<float>& row, const cs::VocabMask* m) {
    return gd::best_of(m == nullptr ? row : gd::masked_row(*m, row));
}

bool refuses_one(const cs::VocabMask& m, uint32_t vocab) {
    for (uint32_t t = 0u; t < vocab; ++t) {
        if (!m.is_allowed(t)) return true;
    }
    return false;
}

void check_masked_picks() {
    std::mt19937 rng(7u);
    size_t       rows = 0u, off = 0u, minus_one = 0u, binds = 0u;
    for (const uint32_t vocab : {40u, 97u, 1031u, 4099u}) {
        for (uint32_t kind = 0u; kind < 7u; ++kind) {
            for (uint32_t mk = 0u; mk < 4u; ++mk) {
                for (uint32_t t = 0u; t < 12u; ++t) {
                    const std::vector<float> row = make_row(rng, vocab, kind);
                    cs::VocabMask         m;
                    const cs::VocabMask*  mp  = make_mask(rng, vocab, mk, m) ? &m : nullptr;
                    off += pick(row, mp) != restated_pick(row, mp);
                    binds += mp != nullptr && gd::mask_binds(*mp, vocab) != refuses_one(*mp, vocab);
                    minus_one += restated_pick(row, mp) == -1;
                    ++rows;
                }
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof(what), "masked picks: %zu rows (%zu give -1), %zu off, %zu masks judged wrong", rows, minus_one,
                  off, binds);
    check(off == 0u && minus_one > 0u && binds == 0u, what);
}

// A disallowed NaN or +inf does not fail the pick; an allowed one does.
void check_masked_nan() {
    std::vector<float> row(64u, 1.0f);
    row[3]  = std::numeric_limits<float>::quiet_NaN();
    row[40] = kInf;
    row[50] = 2.0f;
    cs::VocabMask m;
    m.active_cols = 64u;
    m.words       = {0xFFFFFFF7u, 0xFFFFFEFFu};
    check(pick(row, &m) == 50, "a disallowed NaN and +inf leave the allowed best (id 50)");
    check(pick(row, nullptr) == -1, "with no mask the NaN fails the pick (-1)");
}

}  // namespace

int main() {
    check_masked_picks();
    check_masked_nan();
    if (g_failures != 0) {
        std::printf("FAIL: test_core_masked_pick (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_core_masked_pick (all checks green)\n");
    return 0;
}
