// Evenly spaced expert tables (core/experts/even_spacing.hpp) against the loop it replaces, over table lists that are
// even, off by one table, falling, equal, a step past 32 bits, and random.
#include "banz/core/experts/even_spacing.hpp"

#include <cstdio>
#include <random>
#include <vector>

namespace {

using banz::core::experts::even_spacing;
using banz::core::experts::EvenSpacing;

EvenSpacing old_loop(const std::vector<uint64_t>& va) {
    uint64_t first = 0ULL, step = 0ULL;
    bool     even = true;
    for (uint32_t l = 0u; l < va.size(); ++l) {
        if (l == 0u) {
            first = va[l];
        } else if (l == 1u) {
            if (va[l] <= first) {
                even = false;
            } else {
                step = va[l] - first;
                if (step > std::numeric_limits<uint32_t>::max()) even = false;
            }
        } else if (even) {
            if (va[l] != first + uint64_t(l) * step) even = false;
        }
    }
    return {first, even ? static_cast<uint32_t>(step) : 0u, even};
}

}  // namespace

int main() {
    std::vector<std::vector<uint64_t>> lists{{}, {0u}, {77u}, {5u, 5u}, {9u, 5u}, {5u, 9u}, {0u, 0xFFFFFFFFull}, {0u, 0x100000000ull}};
    std::mt19937_64                    r(3u);
    for (int i = 0; i < 20000; ++i) {
        const uint64_t        base = r() >> 16u, step = 1u + r() % (i % 7 == 0 ? 0x200000000ull : 0x100000u);
        std::vector<uint64_t> v(1u + r() % 40u);
        for (size_t l = 0u; l < v.size(); ++l) v[l] = base + l * step;
        if (i % 3 == 0) v[r() % v.size()] += (i % 2 == 0) ? 1u : ~0ull;
        lists.push_back(std::move(v));
    }
    int bad = 0, even = 0;
    for (const auto& v : lists) {
        const EvenSpacing a = old_loop(v), b = even_spacing(v.data(), static_cast<uint32_t>(v.size()));
        bad += a.first == b.first && a.step == b.step && a.even == b.even ? 0 : 1;
        even += a.even ? 1 : 0;
    }
    std::printf("core_even_spacing: %zu lists, %d even, %d differ\n", lists.size(), even, bad);
    return bad == 0 && even > 5000 && even < 19000 ? 0 : 1;
}
