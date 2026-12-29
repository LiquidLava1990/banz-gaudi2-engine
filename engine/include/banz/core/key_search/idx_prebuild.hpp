#pragma once
// MME indexer chains built ahead (`BANZ_DSV41_IDX_PREBUILD`, "1" = on, default off).
//
// At 48 rows the card waits for the host at each compressed-attention layer: `MmeIndexerCache::run_layer` checks the
// block tables, builds the indexer chain and compiles it only when the layer is reached (dssplit RESULT section T).
// Its inputs (slots, positions, s_act) are fixed for the whole step, so with the flag on the host builds and prepares
// the chain of the next dense indexer layer while it waits for a CompactMoE route read, and `run_layer` then only
// submits it. Same ops in the same order on the card: exact. Candidate layers (use_cand) keep today's way: their
// prefix check reads the card. A chain is taken only for the same layer, slot count, row count and the same step
// inputs; anything else runs today's way. Chains are freed at the next step start, after the card finished them.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::key_search {

inline bool parse_idx_prebuild(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool idx_prebuild_on() noexcept {
    static const bool on = []() noexcept {
        const bool o = parse_idx_prebuild(std::getenv("BANZ_DSV41_IDX_PREBUILD"));
        if (o) {
            std::fprintf(stderr, "[INFO] dsv41 idx_prebuild: on (dense MME indexer chains built during the "
                                 "CompactMoE route wait)\n");
        }
        return o;
    }();
    return on;
}

// Everything a dense indexer chain is built from: the layer, its slot and row counts and the step's host inputs
// (the arrays stay put for the whole step, so equal pointers and counts mean equal contents).
struct IdxPrebuildKey {
    int32_t        lid             = -1;
    uint32_t       s_act           = 0u;
    uint32_t       r_real          = 0u;
    const int32_t* row_slots       = nullptr;
    size_t         row_slots_count = 0u;
    const int32_t* positions       = nullptr;
    size_t         positions_count = 0u;

    bool operator==(const IdxPrebuildKey&) const = default;
};

// The first dense indexer layer after `lid` with no chain yet (-1 when none): one build per route wait.
inline int32_t next_prebuild_layer(const std::vector<int32_t>& dense_sorted, int32_t lid,
                                   const std::function<bool(int32_t)>& built) {
    for (const int32_t l : dense_sorted) {
        if (l > lid && !built(l)) return l;
    }
    return -1;
}

// Chains of one step. `Chain` is ::ge::PreparedChain on the card and a stand-in in the host test.
template <class Chain>
struct IdxPrebuildStore {
    struct Entry {
        IdxPrebuildKey key{};
        Chain          chain{};
        bool           taken = false;
    };
    std::vector<Entry> entries;
    uint64_t           built_total = 0u;
    uint64_t           used_total  = 0u;
    uint64_t           said_built  = 0u;  // the totals of the last step_line
    uint64_t           said_used   = 0u;

    // One line when the totals moved since the last one ("" otherwise): the proof a built chain was really used.
    std::string step_line(uint32_t rank) {
        if (built_total == said_built && used_total == said_used) return std::string();
        const std::string line = "[IDX_PRE] r" + std::to_string(rank) + " built=" + std::to_string(built_total) +
                                 " used=" + std::to_string(used_total) + " (this step built=" +
                                 std::to_string(built_total - said_built) + " used=" +
                                 std::to_string(used_total - said_used) + ")";
        said_built = built_total, said_used = used_total;
        return line;
    }

    bool has(int32_t lid) const noexcept {
        return std::any_of(entries.begin(), entries.end(), [lid](const Entry& e) { return e.key.lid == lid; });
    }

    void put(const IdxPrebuildKey& key, Chain&& chain) {
        entries.push_back(Entry{key, std::move(chain), false});
        ++built_total;
    }

    // The chain built for exactly `key`, once; nullptr sends the layer today's way.
    const Chain* take(const IdxPrebuildKey& key) noexcept {
        for (Entry& e : entries) {
            if (e.key == key && !e.taken) {
                e.taken = true;
                ++used_total;
                return &e.chain;
            }
        }
        return nullptr;
    }

    // Frees every chain. A taken chain was submitted, so `wait_card` (the card's wait for its last chain) runs first;
    // when it fails nothing is freed (the card may still read them) and false comes back.
    bool release(const std::function<bool()>& wait_card, const std::function<void(Chain&)>& free_chain) {
        if (entries.empty()) return true;
        const bool any_taken = std::any_of(entries.begin(), entries.end(), [](const Entry& e) { return e.taken; });
        if (any_taken && !wait_card()) return false;
        for (Entry& e : entries) free_chain(e.chain);
        entries.clear();
        return true;
    }
};

}  // namespace banz::core::key_search
