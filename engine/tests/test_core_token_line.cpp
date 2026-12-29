// SPDX-License-Identifier: Apache-2.0
// The serve loops' token line (banz/core/stdio/frames.hpp) against the same line made by a stream: the same bytes for
// plain and v2 frames, text, thinking, a NaN score, and values from the smallest to the largest double.
#include "banz/core/stdio/frames.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace io = banz::core::stdio;

std::string by_stream(uint64_t id,
                      int32_t tok,
                      std::string_view text,
                      bool is_thinking,
                      double prob,
                      double logprob,
                      bool score_nan,
                      bool v2_frame) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(6);
    oss << "{";
    if (v2_frame) oss << "\"event\":\"token\",\"req_id\":" << id << ",";
    oss << "\"id\":" << id
        << ",\"tok\":" << tok;
    if (!text.empty()) {
        oss << ",\"text\":\"" << io::json_escape_str(text) << "\"";
    }
    oss << ",\"is_thinking\":" << (is_thinking ? "true" : "false");
    if (std::isfinite(prob) && !score_nan) {
        oss << ",\"prob\":" << prob;
    }
    if (std::isfinite(logprob) && !score_nan) {
        oss << ",\"logprob\":" << logprob;
    }
    if (score_nan || !std::isfinite(prob)) {
        oss << ",\"score_nan\":true";
    }
    oss << ",\"done\":false}";
    return oss.str();
}

std::vector<double> values() {
    using L = std::numeric_limits<double>;
    std::vector<double> v = {0.0, -0.0, 1.0, -1.0, 0.5, 0.0000005, 0.0000015, 0.0000025, 0.1234565, 0.9999995, 0.99999949999, -1e-9,
                             123456.7890625, -17.25, 1e22, L::max(), L::lowest(), L::min(), L::denorm_min(), L::infinity(), -L::infinity(), L::quiet_NaN()};
    std::mt19937_64                        rng(7u);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (int i = 0; i < 100000; ++i) v.push_back(unit(rng));
    for (int i = 0; i < 100000; ++i) v.push_back(std::log(unit(rng)));
    for (int i = 0; i < 100000; ++i) v.push_back(std::bit_cast<double>(rng()));
    return v;
}

}  // namespace

int main() {
    const std::vector<double> v = values();
    size_t                    bad = 0u;
    for (size_t i = 0u; i < v.size(); ++i) {
        const double      p = v[i], q = v[(i * 7u + 3u) % v.size()];
        const uint64_t    id = i % 5u == 0u ? ~uint64_t(i) : i;
        const int32_t     tok = i % 11u == 0u ? -int32_t(i) : int32_t(i);
        const std::string text = i % 3u == 0u ? "a\"\\\n" + std::to_string(i) : "";
        const bool        think = i % 2u == 0u, nan = i % 13u == 0u, v2 = i % 4u == 0u;
        const std::string want = by_stream(id, tok, text, think, p, q, nan, v2);
        const std::string got  = io::format_token_jsonl(id, tok, text, think, p, q, nan, v2);
        if (want != got && bad++ < 5u) std::printf("FAIL %s\n  is %s\n", want.c_str(), got.c_str());
    }
    std::printf("%s test_core_token_line: %zu of %zu lines differ\n", bad == 0u ? "PASS" : "FAIL", bad, v.size());
    return bad == 0u ? 0 : 1;
}
