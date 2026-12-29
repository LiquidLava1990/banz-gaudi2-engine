// SPDX-License-Identifier: Apache-2.0
// The serve loop's host pick: a drawn token (Pick, the core Drawn) and the `k` best ids of a logit row (best_ids, the
// candidate set of the sampled draw and the reduced top k rows), the same for every model.
#pragma once

#include "banz/core/serve/model_facts.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace banz::core::serve {

inline constexpr uint32_t kSampleTopK = 64u;  // the sampler's candidate set (banz_topk)

// A sampled token with its probability under the sampler (greedy: the softmax of the whole vocab).
using Pick = Drawn;

// The `k` best ids of `logits`, best first, the lower id on ties.
// Fast AVX2 threshold-filtered min-heap scan (0 vocab-sized allocs, 100% bit-exact tie-breaking).
inline std::vector<int32_t> best_ids(const std::vector<float>& logits, size_t k) {
    const size_t n = logits.size();
    k = std::min(k, n);
    if (k == 0u) return {};
    if (k * 8u >= n) {
        std::vector<int32_t> ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(k), ids.end(), [&](int32_t a, int32_t b) {
            return logits[size_t(a)] > logits[size_t(b)] || (logits[size_t(a)] == logits[size_t(b)] && a < b);
        });
        ids.resize(k);
        return ids;
    }
    struct Cand {
        float   val;
        int32_t id;
    };
    const auto worse = [](const Cand& a, const Cand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    std::vector<Cand> heap;
    heap.reserve(k);
    const float* data = logits.data();
    size_t i = 0u;
    for (; i < n && heap.size() < k; ++i) {
        const float x = data[i];
        if (x != x) continue; // skip NaN (loses to every non-NaN in partial_sort)
        heap.push_back(Cand{x, static_cast<int32_t>(i)});
    }
    if (heap.size() < k) {
        // Pathological all-NaN tail: fall back to exact partial_sort.
        std::vector<int32_t> ids(n);
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + std::ptrdiff_t(k), ids.end(), [&](int32_t a, int32_t b) {
            return logits[size_t(a)] > logits[size_t(b)] || (logits[size_t(a)] == logits[size_t(b)] && a < b);
        });
        ids.resize(k);
        return ids;
    }
    std::make_heap(heap.begin(), heap.end(), worse);
    float min_val = heap.front().val;
#if defined(__AVX2__)
    __m256 vmin = _mm256_set1_ps(min_val);
    for (; i + 8u <= n; i += 8u) {
        const __m256 v = _mm256_loadu_ps(data + i);
        // Ordered >= (GE_OQ) skips x < min_val and NaN (~99.9% of vocab).
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, vmin, _CMP_GE_OQ));
        while (mask != 0) {
            const int bit = __builtin_ctz(static_cast<unsigned>(mask));
            mask &= (mask - 1);
            const size_t idx = i + static_cast<size_t>(bit);
            const float x = data[idx];
            const int32_t id = static_cast<int32_t>(idx);
            const Cand& worst = heap.front();
            if (x > worst.val || (x == worst.val && id < worst.id)) {
                std::pop_heap(heap.begin(), heap.end(), worse);
                heap.back() = Cand{x, id};
                std::push_heap(heap.begin(), heap.end(), worse);
                min_val = heap.front().val;
                vmin = _mm256_set1_ps(min_val);
            }
        }
    }
#endif
    for (; i < n; ++i) {
        const float x = data[i];
        if (!(x >= min_val)) continue;
        const int32_t id = static_cast<int32_t>(i);
        const Cand& worst = heap.front();
        if (x > worst.val || (x == worst.val && id < worst.id)) {
            std::pop_heap(heap.begin(), heap.end(), worse);
            heap.back() = Cand{x, id};
            std::push_heap(heap.begin(), heap.end(), worse);
            min_val = heap.front().val;
        }
    }
    std::sort(heap.begin(), heap.end(), worse);
    std::vector<int32_t> ids(k);
    for (size_t j = 0u; j < k; ++j) ids[j] = heap[j].id;
    return ids;
}

// Whether the first largest value of `row` (std::max_element) is finite, read off its best ids where they hold no NaN:
// then they are the row's true best, and a NaN of the row counts only in the first place, where nothing compares above it.
inline bool has_finite_best(const std::vector<float>& row, const std::vector<int32_t>& best) {
    if (row.empty()) return false;
    const bool true_best = best.size() * 8u < row.size() &&
                           std::none_of(best.begin(), best.end(), [&](int32_t id) { return std::isnan(row[size_t(id)]); });
    if (!true_best || best.empty()) return std::isfinite(*std::max_element(row.begin(), row.end()));
    return !std::isnan(row[0]) && std::isfinite(row[size_t(best[0])]);
}

}  // namespace banz::core::serve
