// Host test of banz/core/kept_lookup.hpp and of its use: a chain used in every step outlives the eviction, and no cache
// of the Qwen4 runner launches an entry it found without counting the use. Argument: the source root.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "banz/core/kept_lookup.hpp"

namespace {
int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

// The order of use as the runner keeps it (oldest first).
struct UseOrder {
    std::deque<uint64_t> keys;
    void erase(uint64_t k) { keys.erase(std::remove(keys.begin(), keys.end(), k), keys.end()); }
    void touch(uint64_t k) { erase(k); keys.push_back(k); }
    uint64_t pop_oldest() { const uint64_t k = keys.front(); keys.pop_front(); return k; }
};

struct Cache {
    size_t cap;
    std::unordered_map<uint64_t, int> kept;
    UseOrder order;
    int builds = 0;

    void insert(uint64_t key) {
        while (kept.size() >= cap) kept.erase(order.pop_oldest());
        kept.emplace(key, 1);
        order.touch(key);
    }
    // One launch of `key`: from the cache, or built and kept.
    void use(uint64_t key) {
        if (banz::core::find_used(kept, order, key) != kept.end()) return;
        ++builds;
        insert(key);
    }
};

// 80 chains every step uses, next to 40 chains a step that no other step uses again (a prompt's own positions).
void used_chains_survive() {
    Cache c{512, {}, {}, 0};
    const uint64_t hot = 80, own = 40, steps = 200;
    for (uint64_t s = 0; s < steps; ++s) {
        for (uint64_t k = 0; k < hot; ++k) c.use(k);
        for (uint64_t k = 0; k < own; ++k) c.use(1000000u + s * own + k);
    }
    const uint64_t want = hot + steps * own;
    check(uint64_t(c.builds) == want, "chains used in every step are built once: " + std::to_string(c.builds) +
                                          " builds, expected " + std::to_string(want));
}

void miss_adds_nothing() {
    Cache c{4, {}, {}, 0};
    c.insert(1);
    check(banz::core::find_used(c.kept, c.order, 9u) == c.kept.end(), "a miss is the map's end");
    check(c.order.keys.size() == 1u, "a miss adds no key to the order");
}

// A line of the runner that finds an entry of a chain cache and, within the next lines, launches it.
void runner_sites_count_the_use(const std::string& root) {
    const std::string path = root + "/tools/banz_qwen4_runner.cpp";
    std::ifstream f(path);
    std::vector<std::string> lines;
    for (std::string l; std::getline(f, l);) lines.push_back(l);
    check(lines.size() > 1000u, "read " + path);
    int through = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        through += lines[i].find("core::find_used(") != std::string::npos ? 1 : 0;
        // run_kept_ccb is one find_used for several launches: each call counts, its own text does not.
        if (lines[i].find("run_kept_ccb(") != std::string::npos) through += lines[i].find("bool run_kept_ccb(") != std::string::npos ? -1 : 1;
        if (lines[i].find("ccb_cache.find(") == std::string::npos && lines[i].find("seg_plan_cache.find(") == std::string::npos) continue;
        bool evicts = false;
        for (size_t k = i; k < std::min(lines.size(), i + 25u); ++k) evicts = evicts || lines[k].find("_cache.erase(") != std::string::npos;
        check(evicts, "line " + std::to_string(i + 1) + " launches a kept chain it did not look up through core::find_used: " + lines[i]);
    }
    check(through >= 12, "the runner's chain launches go through core::find_used: " + std::to_string(through) + " of 12");
}
}  // namespace

int main(int argc, char** argv) {
    used_chains_survive();
    miss_adds_nothing();
    if (argc > 1) runner_sites_count_the_use(argv[1]);
    std::printf(g_failed == 0 ? "kept lookup: all checks passed\n" : "kept lookup: %d checks failed\n", g_failed);
    return g_failed == 0 ? 0 : 1;
}
