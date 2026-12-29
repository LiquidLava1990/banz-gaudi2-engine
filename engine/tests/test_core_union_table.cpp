// SPDX-License-Identifier: Apache-2.0
// test_core_union_table: the core key to id table of a matrix attention union (banz/core/union_table.hpp) holds the
// worst union a query chunk can build (DeepSeek V4.1: 128 rows x 640 entries, 8 chats, 262,144 positions), refuses
// the key past its bound instead of handing out a wrong id, ends every probe, and hands out the same ids as an
// insertion-ordered reference. The old fixed table (65,536 slots) is modelled to show what it did with that union.

#include "banz/core/union_table.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using banz::core::UnionTable;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

uint64_t key_of(int32_t pb, int32_t sl) { return (uint64_t(uint32_t(pb)) << 32u) | uint64_t(uint32_t(sl)); }

constexpr uint32_t kRows = 128u, kWidth = 640u, kChats = 8u, kWindow = 128u, kBlockTokens = 64u;
constexpr uint32_t kCompressed = 262144u / 4u;  // compressed rows of one chat at 262,144 positions, ratio 4

// The worst chunk: 8 chats of 16 rows; each row reads its window (ring rows, slot ~chat) and 512 compressed rows that
// no other row reads (pages of chat c from c x 1,024, spread over its 65,536 rows). Every key is distinct.
std::vector<uint64_t> worst_chunk() {
    std::vector<uint64_t> keys;
    keys.reserve(size_t(kRows) * kWidth);
    for (uint32_t r = 0u; r < kRows; ++r) {
        const uint32_t chat = r / (kRows / kChats), local = r % (kRows / kChats);
        for (uint32_t s = 0u; s < kWindow; ++s) keys.push_back(key_of(~int32_t(chat), int32_t(local * kWindow + s)));
        for (uint32_t s = 0u; s < kWidth - kWindow; ++s) {
            const uint32_t ci = (local * (kWidth - kWindow) + s) % kCompressed;
            keys.push_back(key_of(int32_t(chat * 1024u + ci / kBlockTokens), int32_t(ci % kBlockTokens)));
        }
    }
    return keys;
}

// The table before this change (mme_attn.hpp:1229, 1565-1581): 65,536 slots, 1,024 probes, false when nothing fits.
struct OldTable {
    std::vector<uint64_t> keys = std::vector<uint64_t>(65536u, 0u);
    std::vector<uint32_t> vals = std::vector<uint32_t>(65536u, 0u);
    std::vector<uint8_t>  used = std::vector<uint8_t>(65536u, 0u);
    bool put(uint64_t key, uint32_t new_val, uint32_t& out) {
        uint32_t idx = uint32_t((key ^ (key >> 33u)) * 0xff51afd7ed558ccdULL) & 65535u;
        for (uint32_t probe = 0u; probe < 1024u; ++probe) {
            if (!used[idx]) {
                used[idx] = 1u, keys[idx] = key, vals[idx] = new_val, out = new_val;
                return true;
            }
            if (keys[idx] == key) return (out = vals[idx], false);
            idx = (idx + 1u) & 65535u;
        }
        return false;
    }
};

void test_worst_union_fits() {
    const std::vector<uint64_t> keys = worst_chunk();
    check(keys.size() == UnionTable::bound(kRows, kWidth) && keys.size() == 81920u, "worst chunk: 81,920 keys");
    UnionTable t;
    check(t.size_for(UnionTable::bound(kRows, kWidth)), "worst chunk: table sized");
    check(t.capacity() >= 2u * keys.size(), "worst chunk: at most half full");
    t.reset();
    uint32_t next = 0u, bad = 0u;
    for (const uint64_t k : keys) {
        uint32_t id = ~0u;
        const UnionTable::Put p = t.put(k, next, id);
        if (p == UnionTable::Put::kAdded && id == next) {
            ++next;
        } else {
            ++bad;
        }
    }
    check(bad == 0u && next == keys.size(), "worst chunk: every key new, ids 0 to 81,919 in order");
    uint32_t again = 0u;
    for (size_t i = 0u; i < keys.size(); ++i) {
        uint32_t id = ~0u;
        again += t.put(keys[i], 0u, id) == UnionTable::Put::kFound && id == i;
    }
    check(again == keys.size(), "worst chunk: every key found again with its id");
}

void test_old_table_broke_on_it() {
    const std::vector<uint64_t> keys = worst_chunk();
    OldTable old;
    uint32_t next = 0u, wrong = 0u;
    for (const uint64_t k : keys) {
        uint32_t id = 0u;  // the caller's initial value, used as the id when put fails
        if (old.put(k, next, id)) {
            ++next;
        } else if (id != next) {
            ++wrong;
        }
    }
    check(wrong >= keys.size() - 65536u, "old table: at least 16,384 keys of the worst chunk got a wrong id");
}

void test_full_table_refuses() {
    UnionTable t;
    check(t.size_for(1000u), "full: sized for 1,000");
    t.reset();
    uint32_t id = 0u;
    for (uint32_t i = 0u; i < 1000u; ++i) t.put(key_of(1, int32_t(i)), i, id);
    check(t.count() == 1000u, "full: 1,000 keys in");
    id = 77u;
    check(t.put(key_of(2, 0), 1000u, id) == UnionTable::Put::kFull && id == 77u,
          "full: key 1,001 refused, its id untouched");
    check(t.put(key_of(1, 999), 5u, id) == UnionTable::Put::kFound && id == 999u, "full: a stored key is still found");
    t.reset();
    check(t.put(key_of(2, 0), 0u, id) == UnionTable::Put::kAdded && id == 0u, "full: reset empties the table");
    check(!t.size_for(0u) && !t.size_for(UnionTable::kMaxKeys + 1u), "size: 0 and past the cap refused");
}

void test_same_ids_as_reference() {
    std::mt19937_64 rng(12345u);
    UnionTable      t;
    check(t.size_for(UnionTable::bound(16u, kWidth)), "reference: sized for a 16-row chunk");
    uint32_t mismatches = 0u;
    for (int chunk = 0; chunk < 200; ++chunk) {
        t.reset();
        std::unordered_map<uint64_t, uint32_t> ref;
        for (uint32_t n = 0u; n < 16u * kWidth; ++n) {
            const uint64_t k = key_of(int32_t(rng() % 64u), int32_t(rng() % 64u));  // many repeats
            const auto     it   = ref.find(k);
            const uint32_t want = it == ref.end() ? uint32_t(ref.size()) : it->second;
            if (it == ref.end()) ref.emplace(k, want);
            uint32_t id = ~0u;
            t.put(k, want, id);
            mismatches += id != want;
        }
    }
    check(mismatches == 0u, "reference: 200 chunks, ids equal to insertion order");
}

void test_bound_covers_every_chunk() {
    check(UnionTable::bound(128u, 640u) == 81920u, "bound: widest chunk 128 x 640");
    check(UnionTable::bound(128u, 640u) <= 128u * 1024u, "bound: fits the 128 tiles of 1,024 ids a chunk");
    UnionTable t;
    check(t.size_for(UnionTable::bound(16u, 640u)) && t.capacity() == UnionTable::kMinSlots,
          "bound: decode chunks keep the old 65,536 slots");
}

}  // namespace

int main() {
    test_worst_union_fits();
    test_old_table_broke_on_it();
    test_full_table_refuses();
    test_same_ids_as_reference();
    test_bound_covers_every_chunk();
    std::printf("test_core_union_table: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
