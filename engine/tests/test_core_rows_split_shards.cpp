// CPU test of the head shards of a key index layer (banz/core/key_search/rows_split_shards.hpp): every card holds every
// head group's index weights, its own group aliased in place and the peers' groups gathered into slots taken in rank
// order (one take a tensor, zero copies of its own). World 1 never gathers.
#include "banz/core/key_search/rows_split_shards.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace ks = banz::core::key_search;

struct Bump {
    uint64_t next  = 0x100000ULL;
    uint64_t limit = ~0ULL;
    int      takes = 0;
    uint64_t take(uint64_t bytes) {
        if (next + bytes > limit) return 0ULL;
        const uint64_t at = next;
        next += (bytes + 4095ULL) & ~4095ULL;
        ++takes;
        return at;
    }
};

struct GatherLog {
    int                   calls = 0;
    uint64_t              src   = 0ULL;
    uint64_t              bytes = 0ULL;
    std::vector<uint64_t> dst;
};

void test_gather_slots() {
    for (uint32_t world : {2u, 4u, 8u}) {
        for (uint32_t rank = 0u; rank < world; ++rank) {
            Bump      bump;
            GatherLog log;
            const uint64_t local = 0xA0000000ULL;
            const uint64_t shard = 5000ULL;
            std::vector<uint64_t> slots;
            std::string err;
            const bool ok = ks::gather_head_shards(
                world, rank, local, shard, [&](uint64_t b) { return bump.take(b); },
                [&](uint32_t r, uint64_t s, const std::vector<uint64_t>& d, uint64_t b, std::string*) {
                    REQUIRE(r == rank);
                    ++log.calls;
                    log.src = s;
                    log.dst = d;
                    log.bytes = b;
                    return true;
                },
                slots, &err);
            REQUIRE(ok);
            REQUIRE(err.empty());
            REQUIRE(slots.size() == world);
            REQUIRE(slots[rank] == local);
            REQUIRE(bump.takes == 1);
            REQUIRE(log.calls == 1 && log.src == local && log.bytes == shard);
            REQUIRE(log.dst.size() == world && log.dst[rank] == 0ULL);
            uint64_t expect = 0x100000ULL;
            for (uint32_t g = 0u; g < world; ++g) {
                if (g == rank) continue;
                REQUIRE(slots[g] == expect);
                REQUIRE(log.dst[g] == expect);
                expect += shard;
            }
        }
    }
}

void test_gather_edges() {
    Bump bump;
    std::vector<uint64_t> slots;
    std::string err;
    int calls = 0;
    auto take = [&](uint64_t b) { return bump.take(b); };
    auto gather = [&](uint32_t, uint64_t, const std::vector<uint64_t>&, uint64_t, std::string*) {
        ++calls;
        return true;
    };
    // World 1: its own slot only, no take, no gather.
    REQUIRE(ks::gather_head_shards(1u, 0u, 0xA0ULL, 64ULL, take, gather, slots, &err));
    REQUIRE(slots.size() == 1u && slots[0] == 0xA0ULL && calls == 0 && bump.takes == 0);
    // A tensor the model does not have (no bytes or no source): all slots 0, nothing taken.
    REQUIRE(ks::gather_head_shards(4u, 1u, 0ULL, 64ULL, take, gather, slots, &err));
    REQUIRE(slots.size() == 4u && slots[0] == 0ULL && slots[1] == 0ULL && calls == 0);
    REQUIRE(ks::gather_head_shards(4u, 1u, 0xA0ULL, 0ULL, take, gather, slots, &err));
    REQUIRE(slots[1] == 0ULL && calls == 0);
    // Refusals name the reason.
    REQUIRE(!ks::gather_head_shards(4u, 4u, 0xA0ULL, 64ULL, take, gather, slots, &err));
    REQUIRE(err.find("rank") != std::string::npos);
    err.clear();
    REQUIRE(!ks::gather_head_shards(0u, 0u, 0xA0ULL, 64ULL, take, gather, slots, &err));
    REQUIRE(err.find("world") != std::string::npos);
    err.clear();
    Bump full;
    full.limit = full.next + 100ULL;
    REQUIRE(!ks::gather_head_shards(4u, 0u, 0xA0ULL, 64ULL, [&](uint64_t b) { return full.take(b); }, gather, slots,
                                    &err));
    REQUIRE(err.find("no room") != std::string::npos);
    err.clear();
    REQUIRE(!ks::gather_head_shards(
        4u, 0u, 0xA0ULL, 64ULL, take,
        [&](uint32_t, uint64_t, const std::vector<uint64_t>&, uint64_t, std::string* e) {
            if (e != nullptr) *e = "link down";
            return false;
        },
        slots, &err));
    REQUIRE(err.find("link down") != std::string::npos);
}

}  // namespace

int main() {
    test_gather_slots();
    test_gather_edges();
    std::printf("PASS test_core_rows_split_shards\n");
    return 0;
}
