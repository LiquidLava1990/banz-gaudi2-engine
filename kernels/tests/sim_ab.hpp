// Shared pieces of the kernel A/B simulator checks (kernels/tests/*/test_*.cpp): one bench of tensors and regions a
// kernel build runs on, the byte compare of every writable region, the guards and out-of-region accesses, and the
// written check. Uses tpcsim.hpp (kernels/tests/flash_rows4) for the simulator itself.
#pragma once

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "tpcsim.hpp"

namespace simab {

struct Bench {
    tsim::Memory mem;
    tsim::Launch launch;
    std::vector<int> outs;   // regions compared between the two builds (every writable region)
    std::vector<int> fresh;  // output regions that start as 0x5A fill
};

// Round to nearest even BF16 bits.
inline uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline tsim::Tensor ten(int region, tsim::Dt dt, std::initializer_list<uint32_t> dims) {
    tsim::Tensor t;
    t.region = region;
    t.dt = dt;
    t.rank = uint32_t(dims.size());
    size_t i = 0;
    for (uint32_t d : dims) t.size[i++] = d;
    return t;
}

// A region holding v; a writable one joins the compare.
template <typename T>
int add_vec(Bench& b, const std::vector<T>& v, bool writable) {
    const int r = b.mem.add(v.size() * sizeof(T), writable, 0);
    std::memcpy(b.mem.regions[size_t(r)].data(), v.data(), v.size() * sizeof(T));
    if (writable) b.outs.push_back(r);
    return r;
}

// A writable output region filled with 0x5A, compared and checked for being written.
inline int add_out(Bench& b, size_t bytes) {
    const int r = b.mem.add(bytes, true, 0x5A);
    b.outs.push_back(r);
    b.fresh.push_back(r);
    return r;
}

// Bytes that differ over the compared regions; first = (region << 32) | byte of the first difference.
inline size_t diff_bytes(const Bench& a, const Bench& b, size_t* first) {
    size_t n = 0;
    *first = SIZE_MAX;
    for (int r : a.outs) {
        const auto& ra = a.mem.regions[size_t(r)];
        const auto& rb = b.mem.regions[size_t(r)];
        for (size_t i = 0; i < ra.bytes; ++i) {
            if (ra.data()[i] == rb.data()[i]) continue;
            if (*first == SIZE_MAX) *first = (size_t(r) << 32) | i;
            ++n;
        }
    }
    return n;
}

// Bytes of the fresh output regions that a run changed from the 0x5A fill.
inline size_t written_bytes(const Bench& b) {
    size_t n = 0;
    for (int r : b.fresh) {
        const auto& rg = b.mem.regions[size_t(r)];
        for (size_t i = 0; i < rg.bytes; ++i) n += rg.data()[i] != 0x5A ? 1u : 0u;
    }
    return n;
}

// No access left its region and every guard band is whole; prints each violation.
inline bool clean(const Bench& b) {
    bool ok = b.mem.violations.empty();
    for (const auto& r : b.mem.regions) ok = ok && r.guards_ok();
    for (const auto& v : b.mem.violations) std::printf("    VIOLATION %s\n", v.c_str());
    return ok;
}

// One TPC box [first, first + count) along dim 0 of b's launch with the kernel text; returns the simulator's cycles.
inline uint64_t run_box(const tsim::Api& api, Bench& b, const std::vector<uint8_t>& text, uint32_t first,
                        uint32_t count) {
    b.mem.text = &text;
    const uint64_t n = tsim::run_slice(api, b.mem, text, b.launch, first, count, nullptr);
    b.mem.text = nullptr;
    return n;
}

}  // namespace simab
