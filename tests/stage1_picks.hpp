// SPDX-License-Identifier: Apache-2.0
#pragma once
// Recorded router picks (real_picks.bin) and the samplers that make layer steps of them, shared by the stage 1 tests
// (test_core_stage1_shape.cpp: how often a shape repeats; test_core_stage_store.cpp: patched against compiled images).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace stage1_picks {

struct Picks {
    uint32_t              top_k = 0u, experts = 0u;
    std::vector<uint32_t> dump_first, dump_rows;  // rows of each dump (one layer and phase of a recorded run)
    std::vector<int32_t>  ids;
};

inline bool read_picks(const char* path, Picks& p) {
    FILE* f = std::fopen(path, "rb");
    if (f == nullptr) return false;
    uint32_t head[4] = {};
    bool ok = std::fread(head, 4u, 4u, f) == 4u && head[0] == 0x3150524Cu && head[1] > 0u && head[3] > 0u;
    if (ok) {
        p.top_k = head[1];
        p.experts = head[2];
        p.dump_rows.resize(head[3]);
        ok = std::fread(p.dump_rows.data(), 4u, head[3], f) == head[3];
    }
    uint32_t first = 0u;
    for (uint32_t r : p.dump_rows) {
        p.dump_first.push_back(first);
        first += r;
    }
    p.ids.resize(size_t(first) * p.top_k);
    ok = ok && std::fread(p.ids.data(), 4u, p.ids.size(), f) == p.ids.size();
    std::fclose(f);
    return ok;
}

// Live's stage 1 size at small heights (compact_switches.hpp:545-550, KICKOFF_SCALE=1, kickoff auto).
inline uint32_t live_head(uint32_t n_eg) {
    if (n_eg < 6u) return 0u;
    const uint32_t cap  = std::min<uint32_t>(10u, n_eg - 4u) & ~1u;
    const uint32_t want = (((n_eg + 2u) / 3u) + 1u) & ~1u;
    return std::min(want, cap);
}

// kLayers: every layer step draws its chats from one long dump (one layer), the resident pair follows live's rule.
// kWindows: chats from any dump with 6 rows; kRows: rows one by one. Chats are 6 back to back rows (5 drafts).
enum class Sampler { kLayers, kWindows, kRows };
constexpr uint32_t kWorld = 4u, kChatRows = 6u, kLongDump = 100u, kRefresh = 16u;

// Ids of `rows` rows: chats of 6 back to back rows from dump `d` (or any dump with 6 rows when d < 0).
inline std::vector<int32_t> step_ids(const Picks& p, Sampler s, int d, uint32_t rows, std::mt19937& rng) {
    std::vector<int32_t> out;
    const auto total = static_cast<uint32_t>(p.ids.size() / p.top_k);
    while (out.size() < size_t(rows) * p.top_k) {
        uint32_t r0 = rng() % total, n = 1u;
        if (s != Sampler::kRows) {
            uint32_t dd = d >= 0 ? uint32_t(d) : rng() % uint32_t(p.dump_rows.size());
            while (p.dump_rows[dd] < kChatRows) dd = rng() % uint32_t(p.dump_rows.size());
            r0 = p.dump_first[dd] + rng() % (p.dump_rows[dd] - kChatRows + 1u);
            n  = kChatRows;
        }
        out.insert(out.end(), p.ids.begin() + size_t(r0) * p.top_k, p.ids.begin() + size_t(r0 + n) * p.top_k);
    }
    out.resize(size_t(rows) * p.top_k);
    return out;
}

// The 2 experts with the highest score (ties: lower id), among scores above 0, as resident flags.
template <typename T>
void top2(const std::vector<T>& score, std::vector<uint8_t>& res) {
    std::fill(res.begin(), res.end(), uint8_t(0u));
    for (int k = 0; k < 2; ++k) {
        size_t best = score.size();
        for (size_t e = 0u; e < score.size(); ++e) {
            if (score[e] > 0 && res[e] == 0u && (best == score.size() || score[e] > score[best])) best = e;
        }
        if (best < score.size()) res[best] = 1u;
    }
}

// Card r's local expert counts of the ids (expert e on card e % world as local e / world).
inline std::vector<uint32_t> card_counts(const std::vector<int32_t>& ids, uint32_t r, uint32_t n_local) {
    std::vector<uint32_t> counts(n_local, 0u);
    for (int32_t e : ids) counts[static_cast<uint32_t>(e) / kWorld] += (static_cast<uint32_t>(e) % kWorld == r);
    return counts;
}

// Live's resident pair of one layer and card (hot_set.hpp): presence per step, top 2 every 16 steps, then halved.
struct LivePair {
    std::vector<uint64_t> presence;
    std::vector<uint8_t>  res;
    uint32_t              steps = 0u;

    void note(const std::vector<uint32_t>& counts) {
        if (presence.empty()) {
            presence.assign(counts.size(), 0u);
            res.assign(counts.size(), 0u);
        }
        for (size_t e = 0u; e < counts.size(); ++e) presence[e] += counts[e] > 0u ? 1u : 0u;
        if (++steps % kRefresh != 0u) return;
        top2(presence, res);
        for (auto& v : presence) v >>= 1u;
    }
};

}  // namespace stage1_picks
