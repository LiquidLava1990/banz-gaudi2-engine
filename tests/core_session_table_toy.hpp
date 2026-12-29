// SPDX-License-Identifier: Apache-2.0
#pragma once
// A made up table of rows for the tests of banz/core/session: 2 layers (2 and 5) of 6 values a row, looked up by a
// token's class and the two classes before it.
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tabletoy {

constexpr uint32_t kWidth = 6u;

struct Tables {
    std::vector<uint32_t> layer_ids = {2u, 5u}, token_map;
    uint32_t              max_ngram = 3u;
    uint32_t layers() const { return uint32_t(layer_ids.size()); }
    uint32_t cols() const { return 2u; }
    uint32_t width() const { return kWidth; }
};

inline uint16_t value(uint32_t li, int64_t a, int64_t b,
                      uint32_t k) { return uint16_t(1 + li * 7 + a * 31 + b * 3 + k); }

struct Table {
    Tables                        t;
    mutable std::atomic<uint32_t> gathered{0u};  // rows read by all ranks
    bool                          broken = false;
    const Tables& tables() const { return t; }
    bool gather(uint32_t li, const int64_t* ids, size_t n, uint32_t, uint32_t, uint16_t* out, std::string* err) const {
        if (broken) return (*err = "toy table is broken", false);
        gathered += uint32_t(n);
        for (size_t j = 0; j < n; ++j) {
            const int64_t* id = ids + j * t.layers() * 2u + li * 2u;
            for (uint32_t k = 0; k < kWidth; ++k) out[j * kWidth + k] = value(li, id[0], id[1], k);
        }
        return true;
    }
};

struct State {
    std::array<int64_t, 4> recent{};
    uint64_t               seen = 0u;
    bool operator==(const State&) const = default;
};

struct Rows {
    using Host  = Table;
    using State = tabletoy::State;
    static bool hash(const Tables& t, State& s, const int64_t* tok, size_t n, int64_t* out, std::string*) {
        for (size_t j = 0; j < n; ++j) {
            const int64_t c = t.token_map[size_t(tok[j])];
            for (uint32_t li = 0; li < t.layers(); ++li) {
                *out++ = c + li;
                *out++ = s.recent[0] * 5 + s.recent[1];
            }
            s.recent[1] = s.recent[0], s.recent[0] = c, ++s.seen;
        }
        return true;
    }
};

}  // namespace tabletoy
