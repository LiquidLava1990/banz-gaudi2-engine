// CTest core_host_key_lists: the matrix attention's key lists written by the host (banz/core/session/host_key_lists.hpp)
// against the rule said a second time from a key's point of view, on random made up chats, and the BF16 sum over the ranks
// by the host (sum_bf16, rank_sums.hpp): a refused copy on either side stops the peers.
#include "banz/core/session/host_key_lists.hpp"
#include "banz/core/session/rank_sums.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

namespace cs = banz::core::session;
int g_fail = 0, g_checks = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fail, std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

struct Kv {
    int32_t  layer = 3;
    uint32_t window = 0u, ring = 0u, slots = 0u, read_blocks = 0u, pool_rows = 0u, list_width = 0u, block_rows = 0u;
    uint64_t block_va = 0x100u, mask_va = 0x200u;
};
bool     reads_compressed(const Kv& k) { return k.read_blocks > 0u; }
uint32_t read_block_rows(const Kv& k) { return k.block_rows; }

struct Slab {
    struct Slice { size_t seq_meta_offset = 0u, seq_meta_bytes = 0u, mask_offset = 0u, mask_bytes = 0u; };
    std::vector<uint8_t> bytes;
    Slice                at;
    const uint8_t* data() const { return bytes.data(); }
    const Slice&   slice(size_t) const { return at; }
};
struct Plan {
    struct { std::vector<Kv> kv; } views;
    std::unique_ptr<Slab>  slab = std::make_unique<Slab>();
    std::vector<uint64_t>  table_vas;
    std::vector<uint32_t>  table_per_row;
    std::vector<uint64_t>  table_offsets;
    struct { const void* host = nullptr; bool ready() const { return false; } } table_host;
    struct Buf { std::vector<int32_t> values; };
    std::vector<Buf>       table_bufs;
    bool                   host_stale = false;
};
struct Lists {
    uint32_t rows, keys;
    int32_t *blocks, *slots;
    uint32_t* mask;
    static int32_t ring_block(uint32_t slot) { return ~static_cast<int32_t>(slot); }
    bool set_row(uint32_t q, const int32_t* b, const int32_t* r, uint32_t n) const {
        for (uint32_t i = 0u; i < keys; ++i) blocks[q * keys + i] = i < n ? b[i] : 0, slots[q * keys + i] = i < n ? r[i] : -1;
        return n <= keys;
    }
};
struct Put {
    std::vector<int32_t> blocks, rows;
};
struct Rank {
    struct Cfg { bool indexer = false; uint32_t world = 4u; };
    const Cfg*          cfg = nullptr;
    std::vector<size_t> list_slice{0u};
    struct Card {
        std::vector<int32_t> picked;
        Put                  put;
        bool get(uint64_t, void* p, size_t n, std::string&) { return std::memcpy(p, picked.data(), n), true; }
        bool put_batch(const std::vector<cs::Card::PutSlice>& s, std::string&) {
            const auto ints = [](const cs::Card::PutSlice& x) { const auto* p = static_cast<const int32_t*>(x.src); return std::vector<int32_t>(p, p + x.bytes / 4u); };
            return put = {ints(s[0]), ints(s[1])}, true;
        }
    } card;
};

void check_lists(uint32_t seed) {
    std::mt19937      g(seed);
    const std::string name = "seed " + std::to_string(seed) + ": ";
    const auto        below = [&g](uint32_t n) { return static_cast<uint32_t>(g() % n); };
    Kv k{};
    k.window = 2u + below(6u), k.ring = k.window + below(5u), k.slots = 1u + below(4u), k.read_blocks = below(4u);
    k.block_rows = 1u + below(4u), k.pool_rows = k.block_rows * (1u + below(6u)), k.list_width = k.window + 1u + below(8u);
    const uint32_t   rows = 1u + below(4u), keys = 32u;
    Rank::Cfg        cfg{below(2u) == 0u};
    Rank             r;
    Plan             bp;
    r.cfg = &cfg, bp.views.kv.push_back(k), bp.table_vas = {k.block_va}, bp.table_per_row = {4u}, bp.table_offsets = {0u};
    std::vector<int32_t> table(rows * 4u), listed(size_t(rows) * k.list_width), meta(rows * 4u), slots(rows);
    for (auto& v : table) v = int32_t(below(9u)) - 1;
    for (auto& v : listed) v = int32_t(below(30u)) - 1;
    for (uint32_t q = 0u; q < rows; ++q) {
        const int32_t pos = below(6u) == 0u ? -1 : int32_t(below(25u));
        meta[q * 4u] = pos < 0 ? 0 : int32_t(below(26u)), meta[q * 4u + 1u] = pos, meta[q * 4u + 3u] = int32_t(below(k.list_width + 3u));
        slots[q] = int32_t(below(k.slots + 2u)) - 1;
    }
    bp.table_bufs.push_back({table});
    bp.slab->at = {0u, meta.size() * 4u, meta.size() * 4u, listed.size() * 4u};
    bp.slab->bytes.resize((meta.size() + listed.size()) * 4u);
    std::memcpy(bp.slab->bytes.data(), meta.data(), meta.size() * 4u);
    std::memcpy(bp.slab->bytes.data() + meta.size() * 4u, listed.data(), listed.size() * 4u);
    r.card.picked = listed;
    const cs::KeyListShape shape{rows, keys, false, false};
    check(cs::key_lists_fit(bp, shape, 16u), name + "the lists hold every key");
    check(!cs::key_lists_fit(bp, shape, 17u), name + "short metadata is refused");
    cs::HostKeyLists out;
    std::string      err;
    check(out.stage<Lists>(r, bp, shape, {1u, 2u, 3u}, 3u, slots.data(), &err), name + "staged (" + err + ")");
    std::vector<int32_t> blocks(size_t(rows) * keys, 0), at(size_t(rows) * keys, -1);
    for (uint32_t q = 0u; q < rows; ++q) {
        const int32_t held = meta[q * 4u], pos = meta[q * 4u + 1u], n = std::min(meta[q * 4u + 3u], int32_t(k.list_width)), w = int32_t(k.window);
        size_t        i = size_t(q) * keys;
        if (pos < 0 || held <= 0 || n <= 0) continue;
        if (slots[q] >= 0 && slots[q] < int32_t(k.slots)) {
            for (int32_t s = 0; s < std::min(w, n); ++s) {
                // list entry e is the newest position with that place in the window; the ring keeps it at its position
                const int32_t e = (pos % w + 1 + s) % w;
                if (e > pos || e >= held) continue;
                int32_t p = pos;
                while (p % w != e) --p;
                blocks[i] = ~slots[q], at[i++] = p % int32_t(k.ring);
            }
        }
        if (k.read_blocks == 0u || held <= w || n <= w) continue;
        for (int32_t s = w; s < n; ++s) {
            const int32_t e = listed[size_t(q) * k.list_width + size_t(s)];
            if (e < w || e >= held || (e - w) / int32_t(k.block_rows) >= int32_t(k.read_blocks)) continue;
            const int32_t b = table[q * 4u + uint32_t(e - w) / k.block_rows];
            if (b < 0 || b >= int32_t(k.pool_rows / k.block_rows)) continue;
            blocks[i] = b, at[i++] = (e - w) % int32_t(k.block_rows);
        }
    }
    check(r.card.put.blocks == blocks && r.card.put.rows == at, name + "every key in its block and row");
}

// A rank that sums through the host: copy number `refuse` says no.
struct HostRank {
    struct Cfg { uint32_t world = 4u; } own;
    const Cfg* cfg = &own;
    uint32_t   rank = 0u;
    struct { bool ready() const { return false; } bool bf16_wire_ready() const { return false; } bool supports_payload(size_t) const { return false; }
             bool allreduce_bf16(uint64_t, uint64_t, size_t, double, std::string*) { return false; } } roce_ksob;
    banz::RoceOrShmCollective* roce = nullptr;
    struct Reduce {
        uint32_t sums = 0u, stops = 0u;
        bool all_reduce(uint32_t, void*, size_t, banz::ReduceDtype, std::string*) { return ++sums, true; }
        void abort() { ++stops; }
    } host;
    Reduce* reduce = &host;
    struct Dev {
        int      copies = 0, refuse = -1;
        uint64_t room = 0u, last = 0u;
        char     bytes[8] = {};
        void*    scratch_host_ptr() { return bytes; }
        uint64_t scratch_bytes() const { return room; }
        uint64_t scratch_dev_va() const { return 0x50u; }
        bool memcpy_d2h(uint64_t to, uint64_t, size_t, void*, std::string*) { return last = to, copies++ != refuse; }
        bool memcpy_h2d(uint64_t, uint64_t from, size_t, void*, std::string*) { return last = from, copies++ != refuse; }
    };
    struct { Dev d; Dev& dev() { return d; } } card;
};
struct Wide {
    uint64_t bytes = 64u, dev_va = 0x90u;
    void*    host = nullptr;
    template <class Dev> bool ensure(Dev&) { return true; }
};

void check_sum() {
    for (const uint64_t room : {0u, 64u}) {
        for (const int refuse : {-1, 0, 1}) {
            HostRank    r;
            Wide        wide;
            std::string err;
            r.card.d.room = room, r.card.d.refuse = refuse;
            const bool        ok  = cs::sum_bf16(r, 0x1000u, 16u, wide, &err);
            const std::string tag = "host sum, room " + std::to_string(room) + ", copy refused " + std::to_string(refuse);
            check(ok == (refuse < 0) && r.host.stops == (refuse < 0 ? 0u : 1u) && r.host.sums == (refuse == 0 ? 0u : 1u), tag);
            check(r.card.d.last == (room >= 32u ? 0x50u : 0x90u), tag + ": the scratch while it fits, else the wide buffer");
        }
    }
    HostRank    r;
    Wide        wide;
    std::string err;
    check(!cs::sum_bf16(r, 0x1000u, 4096u, wide, &err) && err.find("exceeds host staging buffer") != std::string::npos, "too large for both is refused");
}

}  // namespace

int main() {
    for (uint32_t s = 1u; s <= 20000u; ++s) check_lists(s);
    check_sum();
    std::printf("SUMMARY core_host_key_lists checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
