// SPDX-License-Identifier: Apache-2.0
// Host test of the check mode readback (banz/core/key_search/idx_score_mme_readback.hpp): idx_score launches laid out in a fake card
// memory with padded strides, read back through the callback, must give the same spreads as the spreads taken
// straight from the host arrays over the same scored rows and the keys they read. Keys planted with a wide spread in
// slots a row reads must show; planted in pool rows no row reads they must not. Each key block is read once a launch,
// no read leaves the tensors, and launches that are not idx_score shaped are refused with a message.
#include "banz/core/key_search/idx_score_mme_readback.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    g_fail += ok ? 0 : 1;
}

constexpr uint64_t kBase = 0x2000000000ull;

// Fake card memory: regions at fixed addresses; reads outside a region fail.
struct Card {
    std::map<uint64_t, std::vector<uint8_t>> regions;
    uint64_t                                 next  = kBase;
    uint64_t                                 reads = 0u;

    uint64_t add(size_t bytes) {
        const uint64_t va = next;
        regions[va].assign(bytes, 0xEEu);
        next += (bytes + 0xFFFFu) & ~uint64_t(0xFFFFu);
        return va;
    }
    uint8_t* at(uint64_t va) {
        auto it = std::prev(regions.upper_bound(va));
        return it->second.data() + (va - it->first);
    }
    bool read(uint64_t va, void* dst, uint64_t bytes, std::string* err) {
        ++reads;
        auto it = regions.upper_bound(va);
        if (it == regions.begin() || va - std::prev(it)->first + bytes > std::prev(it)->second.size()) {
            *err = "read outside a tensor";
            return false;
        }
        std::memcpy(dst, at(va), bytes);
        return true;
    }
};

uint64_t va_of(const ::ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low; }

// A descriptor with the given sizes and element strides at va.
::ge::BlockTpcTensor desc(uint64_t va, std::vector<uint32_t> size, std::vector<uint32_t> stride) {
    size.resize(5u, 0u);  // dims a kernel does not use: 0, as some binders leave them
    stride.resize(5u, 0u);
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = uint32_t(va);
    t.base_addr_high = uint32_t(va >> 32u);
    t.dim_0_size = size[0], t.dim_1_size = size[1], t.dim_2_size = size[2], t.dim_3_size = size[3];
    t.dim_0_stride = stride[0], t.dim_1_stride = stride[1], t.dim_2_stride = stride[2], t.dim_3_stride = stride[3];
    return t;
}

uint16_t value(std::mt19937& g, int e) {
    const float x = float(1 + int(g() % 6u)) * std::ldexp(1.0f, e - 1) * (g() % 2u ? -1.0f : 1.0f);
    uint32_t    u = 0u;
    std::memcpy(&u, &x, 4u);
    return uint16_t(u >> 16u);
}

// 128 values in four blocks of exponents base .. base + spread.
void vec(std::mt19937& g, uint16_t* out, int base, int spread) {
    for (uint32_t b = 0u; b < 4u; ++b) {
        const int e = base + (b == 0u ? 0 : b == 1u ? spread : int(g() % uint32_t(spread + 1)));
        for (uint32_t d = 0u; d < 32u; ++d) out[32u * b + d] = value(g, e);
    }
}

struct Shape {
    uint32_t ratio, block_rows, rows, heads, tokens;
    bool     cand, pad;
};

// Host side of one launch: plan inputs, q heads [R][H][128] and the pool [N][B][128].
struct Host {
    Shape                 sh;
    banz::IdxMmeLaunch    l;
    uint32_t              blocks = 0u;
    std::vector<uint16_t> q, pool;
};

void tables(std::mt19937& g, Host& h) {
    const uint32_t mb = h.l.table_width;
    std::vector<int32_t> perm(h.blocks);
    for (uint32_t i = 0u; i < h.blocks; ++i) perm[i] = int32_t(i);
    std::shuffle(perm.begin(), perm.end(), g);
    h.l.block_tables.assign(size_t(mb) * h.sh.rows, -1);
    for (uint32_t r = 0u; r < h.sh.rows; ++r) {
        const uint32_t chat = r % 2u, used = (idx_row_compressed(h.l, r) + h.l.block_rows - 1u) / h.l.block_rows;
        for (uint32_t b = 0u; b < used && b < mb; ++b) h.l.block_tables[size_t(r) * mb + b] = perm[chat * mb + b];
    }
}

void cands(std::mt19937& g, Host& h) {
    h.l.cand_blocks = h.sh.cand ? 64u : 0u;
    h.l.cand.assign(size_t(h.l.cand_blocks) * h.sh.rows, -1);
    for (uint32_t r = 0u; r < h.sh.rows && h.sh.cand; ++r) {
        const uint32_t nb = (idx_row_compressed(h.l, r) + 7u) / 8u;
        for (uint32_t c = 0u; c < std::min(nb, h.l.cand_blocks); ++c) {
            h.l.cand[size_t(r) * 64u + c] = c > 0u && g() % 5u == 0u ? -1 : int32_t(g() % nb);  // holes: valid stops
        }
    }
}

Host make_host(const Shape& sh, uint32_t seed) {
    std::mt19937 g(seed);
    Host         h{sh, {}, 0u, {}, {}};
    h.l.ratio      = sh.ratio;
    h.l.block_rows = sh.block_rows;
    h.l.use_cand   = sh.cand;
    const uint32_t cmax = sh.tokens / sh.ratio;
    h.l.table_width     = (cmax + sh.block_rows - 1u) / sh.block_rows + 1u;
    h.blocks            = 2u * h.l.table_width + 3u;
    for (uint32_t r = 0u; r < sh.rows; ++r) {
        const bool padding = sh.pad && r % 3u == 2u;
        h.l.positions.push_back(padding ? -1 : int32_t(sh.tokens - 1u - (r / 2u) * 7u));
    }
    cands(g, h);
    const uint32_t reach = sh.cand ? 8u * std::min((cmax + 7u) / 8u, 64u) : cmax;
    h.l.slots            = ((reach + 127u) / 128u) * 128u;
    tables(g, h);
    h.q.resize(size_t(sh.rows) * sh.heads * 128u);
    for (size_t v = 0u; v < h.q.size() / 128u; ++v) {
        const bool stale = h.l.positions[v / sh.heads] < 0;  // a padding row holds stale q: wide, never folded
        vec(g, &h.q[v * 128u], stale ? -20 : -6, stale ? 9 : 2 + int(g() % 3u));
    }
    h.pool.resize(size_t(h.blocks) * sh.block_rows * 128u);
    for (size_t v = 0u; v < h.pool.size() / 128u; ++v) vec(g, &h.pool[v * 128u], -3, 3 + int(g() % 3u));
    return h;
}

// Lays the launch out in the card with padded strides and returns the bound tensors.
std::vector<::ge::BlockTpcTensor> lay_out(Card& c, const Host& h) {
    const uint32_t R = h.sh.rows, H = h.sh.heads, B = h.sh.block_rows, mb = h.l.table_width;
    const uint32_t qs1 = 136u, qs2 = H * qs1 + 64u, ks1 = 144u, ks3 = B * ks1 + 32u, ts = mb + 5u, cs = 64u + 3u;
    std::vector<::ge::BlockTpcTensor> t(7u);
    t[0] = desc(c.add(size_t(R) * qs2 * 2u), {128u, H, R}, {1u, qs1, qs2});
    t[1] = desc(c.add(size_t(R) * H * 2u), {H, R}, {1u, H});
    t[2] = desc(c.add(size_t(R) * 4u), {R}, {1u});
    t[3] = desc(c.add(size_t(R) * ts * 4u), {mb, R}, {1u, ts});
    t[4] = desc(c.add(size_t(h.blocks) * ks3 * 2u), {128u, B, 1u, h.blocks}, {1u, ks1, ks1 * B, ks3});
    t[5] = desc(c.add(size_t(R) * cs * 4u), {h.sh.cand ? 64u : 16u, R}, {1u, cs});
    t[6] = desc(c.add(size_t(R) * h.l.slots * 2u), {h.l.slots, R}, {1u, h.l.slots});
    for (uint32_t r = 0u; r < R; ++r) {
        for (uint32_t hd = 0u; hd < H; ++hd)
            std::memcpy(c.at(va_of(t[0]) + (size_t(r) * qs2 + size_t(hd) * qs1) * 2u), &h.q[(size_t(r) * H + hd) * 128u], 256u);
        std::memcpy(c.at(va_of(t[2]) + r * 4u), &h.l.positions[r], 4u);
        std::memcpy(c.at(va_of(t[3]) + size_t(r) * ts * 4u), &h.l.block_tables[size_t(r) * mb], mb * 4u);
        if (h.sh.cand) std::memcpy(c.at(va_of(t[5]) + size_t(r) * cs * 4u), &h.l.cand[size_t(r) * 64u], 256u);
    }
    for (uint32_t n = 0u; n < h.blocks; ++n) {
        for (uint32_t o = 0u; o < B; ++o)
            std::memcpy(c.at(va_of(t[4]) + (size_t(n) * ks3 + size_t(o) * ks1) * 2u), &h.pool[(size_t(n) * B + o) * 128u], 256u);
    }
    return t;
}

// Spreads straight from the host arrays; touched gets the pool rows the scored rows read.
banz::IdxMmeSpread host_spread(const Host& h, std::vector<bool>* touched = nullptr) {
    banz::IdxMmeSpread s;
    for (uint32_t r = 0u; r < h.sh.rows; ++r) {
        if (!banz::idx_row_scored(h.l, r)) continue;
        for (uint32_t hd = 0u; hd < h.sh.heads; ++hd) banz::idx_mme_spread_add(s, &h.q[(size_t(r) * h.sh.heads + hd) * 128u], true);
        for (uint32_t slot = 0u; slot < banz::idx_row_valid(h.l, r); ++slot) {
            const int64_t pr = banz::idx_slot_pool_row(h.l, r, slot);
            if (pr < 0) continue;
            banz::idx_mme_spread_add(s, &h.pool[size_t(pr) * 128u], false);
            if (touched != nullptr) (*touched)[size_t(pr)] = true;
        }
    }
    return s;
}

bool same(const banz::IdxMmeSpread& a, const banz::IdxMmeSpread& b) {
    return a.q == b.q && a.k == b.k && a.q_lo == b.q_lo && a.q_hi == b.q_hi && a.k_lo == b.k_lo && a.k_hi == b.k_hi &&
           a.bad == b.bad;
}

bool read_back(const Host& h, banz::IdxMmeSpread& s, uint64_t* reads, std::string* err) {
    Card                                    c;
    const std::vector<::ge::BlockTpcTensor> t    = lay_out(c, h);
    const banz::IdxMmeRead                  read = [&c](uint64_t va, void* d, uint64_t n, std::string* e) {
        return c.read(va, d, n, e);
    };
    const bool ok = banz::idx_mme_check_spread(t, {h.sh.ratio, h.sh.cand ? 1u : 0u}, va_of, read, s, err);
    *reads        = c.reads;
    return ok;
}

std::vector<Shape> shapes() {
    std::vector<Shape> out;
    for (uint32_t tokens : {300u, 4096u, 55329u}) {
        for (uint32_t rows : {1u, 6u, 48u}) {
            out.push_back({4u, 64u, rows, 8u, tokens, true, rows > 1u});
            out.push_back({4u, 64u, rows, 32u, tokens, false, false});
            out.push_back({128u, 2u, rows, 8u, tokens, false, rows > 1u});
        }
    }
    return out;
}

void test_equal() {
    uint32_t cases = 0u, equal = 0u, once = 0u;
    for (const Shape& sh : shapes()) {
        for (uint32_t seed = 0u; seed < 3u; ++seed) {
            const Host         h = make_host(sh, 1000u * seed + sh.rows + sh.tokens);
            banz::IdxMmeSpread s;
            uint64_t           reads = 0u;
            std::string        err;
            std::vector<bool>  touched(size_t(h.blocks) * sh.block_rows, false);
            const bool         ok = read_back(h, s, &reads, &err);
            const banz::IdxMmeSpread want = host_spread(h, &touched);
            std::vector<bool> blk(h.blocks, false);
            for (size_t p = 0u; p < touched.size(); ++p) blk[p / sh.block_rows] = blk[p / sh.block_rows] || touched[p];
            const uint64_t key_reads = uint64_t(std::count(blk.begin(), blk.end(), true));
            ++cases;
            equal += ok && same(s, want) ? 1u : 0u;
            once += ok && reads == key_reads + 3u + (sh.cand ? 1u : 0u) ? 1u : 0u;
            if (!ok) std::printf("     refused: %s\n", err.c_str());
        }
    }
    check(equal == cases, "readback spreads equal to host spreads: " + std::to_string(equal) + "/" + std::to_string(cases));
    check(once == cases, "each key block read once, q/pos/tables/cand once: " + std::to_string(once) + "/" + std::to_string(cases));
}

// Pool rows at the edges of the runs the scored rows read: the last read row of a run (in) and the first unread row
// after one in the same block (out), where a reader off by a row or reading whole blocks goes wrong.
void edges(const std::vector<bool>& touched, uint32_t B, std::vector<size_t>& in, std::vector<size_t>& out) {
    for (size_t p = 0u; p < touched.size(); ++p) {
        const bool next = p + 1u < touched.size() && (p + 1u) % B != 0u && touched[p + 1u];
        if (touched[p] && !next) in.push_back(p);
        if (!touched[p] && p % B != 0u && touched[p - 1u]) out.push_back(p);
    }
}

struct Plants {
    uint32_t shown = 0u, hidden = 0u, in = 0u, out = 0u;
};

// Plants a key of spread 12 at pool row p and reads the launch back.
banz::IdxMmeSpread planted(const Host& h, size_t p, std::mt19937& g) {
    Host w = h;
    vec(g, &w.pool[p * 128u], -3, 12);
    banz::IdxMmeSpread s;
    uint64_t           n = 0u;
    std::string        err;
    if (!read_back(w, s, &n, &err)) s.bad = true;
    return s;
}

// A wide key in a pool row a scored row reads shows in k; in a row no scored row reads it does not.
void test_planted() {
    Plants       t;
    std::mt19937 g(7u);
    for (const Shape& sh : shapes()) {
        const Host               h = make_host(sh, sh.rows * 31u + sh.tokens);
        std::vector<bool>        touched(size_t(h.blocks) * sh.block_rows, false);
        const banz::IdxMmeSpread base = host_spread(h, &touched);
        std::vector<size_t>      in, out;
        edges(touched, sh.block_rows, in, out);
        for (uint32_t k = 0u; k < 4u && !in.empty(); ++k, ++t.in) {
            const banz::IdxMmeSpread s = planted(h, in[g() % in.size()], g);
            t.shown += !s.bad && s.k == 12 && !s.ok() ? 1u : 0u;
        }
        for (uint32_t k = 0u; k < 4u && !out.empty(); ++k, ++t.out) {
            t.hidden += same(planted(h, out[g() % out.size()], g), base) ? 1u : 0u;
        }
    }
    check(t.in > 80u && t.shown == t.in, "wide key at the end of a read run shows: " + std::to_string(t.shown) + "/" +
                                             std::to_string(t.in));
    check(t.out > 40u && t.hidden == t.out, "wide key just past a read run stays out: " + std::to_string(t.hidden) +
                                                "/" + std::to_string(t.out));
}

bool refused(const Host& h, void (*edit)(std::vector<::ge::BlockTpcTensor>&), const std::string& want) {
    Card                              c;
    std::vector<::ge::BlockTpcTensor> t = lay_out(c, h);
    edit(t);
    const banz::IdxMmeRead read = [&c](uint64_t va, void* d, uint64_t n, std::string* e) { return c.read(va, d, n, e); };
    banz::IdxMmeSpread     s;
    std::string            err;
    const bool             ok = banz::idx_mme_check_spread(t, {h.sh.ratio, h.sh.cand ? 1u : 0u}, va_of, read, s, &err);
    std::printf("     %s\n", err.c_str());
    return !ok && err.find(want) != std::string::npos;
}

void test_refusals() {
    const Host h = make_host({4u, 64u, 6u, 8u, 4096u, false, false}, 5u);
    check(refused(h, [](std::vector<::ge::BlockTpcTensor>& t) { t.resize(6u); }, "not an idx_score launch"),
          "a launch with six tensors is refused");
    check(refused(h, [](std::vector<::ge::BlockTpcTensor>& t) { t[4].dim_0_stride = 2u; }, "contiguous"),
          "keys with dim 0 stride 2 are refused");
    check(refused(h, [](std::vector<::ge::BlockTpcTensor>& t) { t[2].dim_0_size = 5u; }, "disagree"),
          "positions with a row short are refused");
    check(refused(h, [](std::vector<::ge::BlockTpcTensor>& t) { t[4].dim_3_size = 1u; }, "past the key pool"),
          "a block table past the key pool is refused");
}

}  // namespace

int main() {
    test_equal();
    test_planted();
    test_refusals();
    std::printf("%s: %d failed\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
