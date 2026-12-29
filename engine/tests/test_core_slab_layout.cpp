// The buffers of one card allocation (core/room_list.hpp, no room under 256 bytes) against the cursor rule the models wrote by hand.
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "banz/core/room_list.hpp"

namespace {

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1ULL) / a * a; }

// The hand written rule: every buffer starts on 256 bytes and takes at least 256.
uint64_t bump(uint64_t& cursor, uint64_t bytes) {
    const uint64_t off = align_up(cursor, 256ULL);
    cursor             = align_up(off + (bytes > 256ULL ? bytes : 256ULL), 256ULL);
    return off;
}

int differ_of(std::mt19937_64& rng) {
    const size_t          n = 1u + rng() % 48u;
    std::vector<uint64_t> va(n, 7ULL), want(n);
    banz::core::RoomList  slab(256u, 256u);
    uint64_t              cur = 0ULL;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t kind  = rng() % 4u;
        const uint64_t bytes = kind == 0u ? rng() % 3u : kind == 1u ? 255u + rng() % 3u : kind == 2u ? rng() % 5000u
                                                                                                     : rng() % (1ULL << 33);
        want[i] = bump(cur, bytes);
        slab.add(bytes, va[i]);
    }
    int differ = slab.bytes() == cur ? 0 : 1;
    for (const uint64_t v : va) differ += v == 7ULL ? 0 : 1;  // nothing is written before place()
    const uint64_t base = 0x1001000000000000ULL + (rng() % 4096u) * 256ULL;
    slab.place(base);
    for (size_t i = 0; i < n; ++i) differ += va[i] == base + want[i] ? 0 : 1;
    return differ;
}

}  // namespace

int main() {
    std::mt19937_64 rng(3);
    int             differ = 0;
    for (int i = 0; i < 20000; ++i) differ += differ_of(rng);
    std::printf("core_slab_layout: 20000 layouts, %d differ\n", differ);
    return differ == 0 ? 0 : 1;
}
