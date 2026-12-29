// CTest core_short_lists: which index layers of a step need no search and the list tails the host writes for them
// (banz/core/key_search/short_lists.hpp), on random made up models: the layers against the rule said a second time, layer by
// layer as the first caller had it, with numbers on both sides of every bound; every tail word for word.
#include "banz/core/key_search/short_lists.hpp"

#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ks = banz::core::key_search;
int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fail, std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

struct Spec {
    struct Search {
        uint32_t topk_tokens = 0u, candidate_topk_blocks = 0u, candidate_block_size = 0u;
        int32_t  candidate_source_layer = -1;
    };
    struct Attention {
        uint32_t sliding_window_size = 0u;
        Search   sparse_indexer{};
    } attention;
    std::vector<uint32_t> ratio, source, reads;
    bool     is_index_source_layer(uint32_t li) const { return li < source.size() && source[li] != 0u; }
    bool     uses_candidates(uint32_t li) const { return li < reads.size() && reads[li] != 0u; }
    uint32_t compress_ratio(uint32_t li) const { return ratio[li]; }
};
struct View {
    int32_t  layer = -1;
    uint64_t list_va = 0u;
    uint32_t list_width = 0u;
};

bool no_search(const Spec& s, const View& v, int32_t max_pos) {
    const uint32_t li = static_cast<uint32_t>(v.layer), window = s.attention.sliding_window_size, ratio = s.ratio[li] == 0u ? 1u : s.ratio[li];
    const auto&    ix = s.attention.sparse_indexer;
    if (v.list_va == 0u || v.list_width <= window || s.source[li] == 0u) return false;
    const uint32_t keys = max_pos < 0 ? 0u : uint32_t(max_pos + 1) / ratio, block = ix.candidate_block_size == 0u ? 1u : ix.candidate_block_size;
    uint32_t       blocks = 0u;
    while (blocks * block < keys) ++blocks;
    if (keys > ix.topk_tokens || keys > v.list_width - window) return false;
    return v.layer != ix.candidate_source_layer || blocks <= ix.candidate_topk_blocks;
}

void check_seed(uint32_t seed) {
    std::mt19937 g(seed);
    const auto   coin = [&g](uint32_t n) { return g() % n == 0u; };
    const std::string name = "seed " + std::to_string(seed) + ": ";
    Spec          s;
    const uint32_t n = 1u + g() % 12u;
    s.attention.sliding_window_size = 4u + g() % 20u;
    s.attention.sparse_indexer = {coin(9u) ? 0u : 1u + uint32_t(g() % 12u), uint32_t(g() % 5u), uint32_t(g() % 5u), coin(4u) ? -1 : int32_t(g() % n)};
    std::vector<View> views;
    for (uint32_t li = 0u; li < n; ++li) {
        s.ratio.push_back(uint32_t(g() % 4u)), s.source.push_back(coin(4u) ? 0u : 1u), s.reads.push_back(coin(3u) ? 1u : 0u);
        views.push_back({int32_t(li), coin(9u) ? 0u : 0x10000u * (li + 1u), s.attention.sliding_window_size + uint32_t(g() % 14u)});
    }
    if (coin(3u)) views.push_back({-1, 1u, 99u});
    const uint32_t       rows = 1u + g() % 6u;
    std::vector<int32_t> pos(rows);
    int32_t              top = -1;
    for (int32_t& p : pos) p = coin(4u) ? -1 : int32_t(g() % 30u), top = std::max(top, p);

    uint64_t want = 0u;
    for (const View& v : views) if (v.layer >= 0 && s.attention.sparse_indexer.topk_tokens > 0u && no_search(s, v, top)) want |= 1ull << v.layer;
    const int32_t picker = s.attention.sparse_indexer.candidate_source_layer;
    bool          read   = false;  // a layer still searching reads the picker's blocks
    for (uint32_t li = 0u; li < n; ++li) read = read || (s.source[li] != 0u && s.reads[li] != 0u && ((want >> li) & 1u) == 0u);
    if (picker >= 0 && read) want &= ~(1ull << picker);
    const uint64_t got = ks::short_list_layers(s, views, n, top);
    check(got == want, name + "the layers without a search");

    std::map<uint64_t, std::vector<int32_t>> put, words;
    ks::ShortListTails tails;
    tails.fill(s, views, got, pos, rows, [&](uint64_t va, const int32_t* p, uint64_t bytes) { put[va] = std::vector<int32_t>(p, p + bytes / 4u); });
    for (const View& v : views) {
        if (v.layer < 0 || !ks::has_layer(got, uint32_t(v.layer))) continue;
        const uint32_t window = s.attention.sliding_window_size, ratio = s.ratio[size_t(v.layer)] == 0u ? 1u : s.ratio[size_t(v.layer)];
        for (uint32_t j = 0u; j < rows; ++j) {
            if (pos[j] < 0) continue;
            std::vector<int32_t> w(v.list_width - window, -1);
            for (uint32_t k = 0u; k < w.size() && k < uint32_t(pos[j] + 1) / ratio; ++k) w[k] = int32_t(window + k);
            words[v.list_va + (uint64_t(j) * v.list_width + window) * 4u] = w;
        }
    }
    check(put == words, name + "every row in use has its tail");
}

}  // namespace

int main() {
    for (uint32_t s = 1u; s <= 40000u; ++s) check_seed(s);
    std::printf("SUMMARY core_short_lists checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
