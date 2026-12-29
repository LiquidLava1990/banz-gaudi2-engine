// The page launches the fp4_pages checks share, shaped as tools/banz_dsv41_kv_oracle.hpp shapes them on the card: 128
// tokens of BF16 rows written into one FP4 page block, and the block's rows gathered back.
#pragma once
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "tpcsim.hpp"

namespace page_sim {

constexpr uint32_t kTokens = 128u, kLine = 256u, kTpcs = 24u;

template <typename T>
int add_vec(tsim::Memory& mem, const std::vector<T>& v, bool writable) {
    const int r = mem.add(v.size() * sizeof(T), writable, 0);
    std::memcpy(mem.regions[size_t(r)].data(), v.data(), v.size() * sizeof(T));
    return r;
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

// One page block and the launches' lists: positions (also the row slots) and a page table of zeros.
struct Block {
    uint32_t width = 0u, rows = 0u, lines = 0u;
    int page = -1, pos = -1, tab = -1;
};

inline Block add_block(tsim::Memory& mem, uint32_t width, uint32_t rows, uint32_t lines) {
    std::vector<int32_t> iota(kTokens), zeros(kTokens, 0);
    for (uint32_t i = 0; i < kTokens; ++i) iota[i] = int32_t(i);
    Block b{width, rows, lines};
    b.pos = add_vec(mem, iota, false);
    b.tab = add_vec(mem, zeros, false);
    b.page = mem.add(size_t(lines) * kLine, true, 0);
    return b;
}

inline tsim::Tensor page_view(const Block& b) { return ten(b.page, tsim::Dt::U8, {kLine, b.lines, 1, 1}); }

inline tsim::Launch write_launch(const Block& b, int src) {
    tsim::Launch l;
    l.tensors = {ten(src, tsim::Dt::BF16, {b.width, kTokens}), ten(b.pos, tsim::Dt::I32, {kTokens, 1}),
                 ten(b.pos, tsim::Dt::I32, {kTokens, 1}), ten(b.tab, tsim::Dt::I32, {1, kTokens}), page_view(b)};
    l.srfs = {1u, kTokens / b.rows};
    l.grid = {1, kTokens, 1, 1, 1};
    return l;
}

// 512 wide rows are latents (banz_dsv4_kv_gather_fp4), 128 wide ones index keys (banz_dsv41_idx_k_gather_fp4).
inline tsim::Launch gather_launch(const Block& b, int out) {
    const tsim::Tensor page = page_view(b), to = ten(out, tsim::Dt::BF16, {b.width, b.rows});
    tsim::Launch l;
    if (b.width == 512u) {
        l.tensors = {page, page, ten(b.tab, tsim::Dt::I32, {b.rows, 1}), ten(b.pos, tsim::Dt::I32, {b.rows, 1}), to};
        l.srfs = {b.rows, 0u};
    } else {
        l.tensors = {page, ten(b.tab, tsim::Dt::I32, {1, 1}), ten(b.tab, tsim::Dt::I32, {1, 1}), to};
        l.srfs = {0u, 0u, b.rows, b.rows, 0u, 0u};
    }
    l.grid = {b.rows, 1, 1, 1, 1};
    return l;
}

inline uint64_t run(const tsim::Api& api, tsim::Memory& mem, const std::vector<uint8_t>& text, const tsim::Launch& l) {
    return tsim::run_grid(api, mem, text, l, kTpcs).sum_instr;
}

inline bool clean(const tsim::Memory& mem) {
    bool ok = mem.violations.empty();
    for (const auto& r : mem.regions) ok = ok && r.guards_ok();
    return ok;
}

}  // namespace page_sim
