// Cross-chat suffix drafts (engine/include/banz/core/drafts/suffix_draft.hpp): continuation found across chats, frequency and
// score drive the draft, bounded memory, and sampled proposals stay lossless through verify_chain (chi-square at
// p = 0.001 over 200,000 seeds).
#include "banz/core/drafts/suffix_draft.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <span>
#include <vector>

namespace sv = banz::spec;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

static double chi2_crit(double dof) {
    const double z = 3.090, h = 2.0 / (9.0 * dof);
    return dof * std::pow(1.0 - h + z * std::sqrt(h), 3.0);
}

static void test_cross_chat_continuation() {
    sv::SuffixDrafter d;
    const std::vector<int32_t> a = {5, 9, 1, 2, 3, 4, 6, 7};
    d.observe(100u, a);
    const std::vector<int32_t> tail = {42, 1, 2};
    const sv::SuffixProposal p = d.propose(tail, nullptr, 0u);
    check(p.drafts == std::vector<int32_t>({3, 4, 6, 7}), "other chat's continuation drafted");
    check(p.q_rows.empty() && std::fabs(p.expected_kept - 4.0) < 1e-12, "greedy: point mass, every share 1");
    check(d.propose(std::vector<int32_t>{42, 43}, nullptr, 0u).drafts.empty(), "no match: no draft");
    check(d.propose(std::vector<int32_t>{3}, nullptr, 0u).drafts.empty(), "tail under min_match: no draft");
}

static void test_frequency_and_score() {
    sv::SuffixConfig cfg;
    cfg.min_score = 0.5;
    sv::SuffixDrafter d(cfg);
    for (uint64_t c = 0u; c < 3u; ++c) d.observe(c, std::vector<int32_t>{1, 2, 3, 8, 9});
    d.observe(7u, std::vector<int32_t>{1, 2, 4, 8, 9});
    const sv::SuffixProposal p = d.propose(std::vector<int32_t>{1, 2}, nullptr, 0u);
    check(!p.drafts.empty() && p.drafts[0] == 3, "most counted child first");
    check(p.drafts.size() == 3u && std::fabs(p.expected_kept - 3 * 0.75) < 1e-12, "path score 0.75 keeps 3 guesses");
    cfg.min_score = 0.8;
    sv::SuffixDrafter strict(cfg);
    for (uint64_t c = 0u; c < 3u; ++c) strict.observe(c, std::vector<int32_t>{1, 2, 3, 8, 9});
    strict.observe(7u, std::vector<int32_t>{1, 2, 4, 8, 9});
    check(strict.propose(std::vector<int32_t>{1, 2}, nullptr, 0u).drafts.empty(), "score under min: no draft");
}

static void test_incremental_and_bounds() {
    sv::SuffixConfig cfg;
    cfg.max_nodes = 64u;
    cfg.max_depth = 4u;
    sv::SuffixDrafter d(cfg);
    d.observe(1u, std::vector<int32_t>{10, 11});
    d.observe(1u, std::vector<int32_t>{12, 13}); // same chat, written later: suffixes continue across calls
    check(d.propose(std::vector<int32_t>{10, 11}, nullptr, 0u).drafts == std::vector<int32_t>({12, 13}),
          "suffixes continue across observe calls");
    d.forget(1u);
    d.observe(1u, std::vector<int32_t>{50});
    check(d.propose(std::vector<int32_t>{13, 50}, nullptr, 0u).drafts.empty(), "forget ends the chat's suffixes");
    for (int32_t t = 0; t < 400; ++t) d.observe(2u, std::vector<int32_t>{t});
    check(d.node_count() <= 64u, "trie stays under max_nodes");
}

// Sampled proposals: the written token after `tail` follows p whatever the trie holds.
static void test_sampled_lossless() {
    sv::SuffixDrafter d;
    for (uint64_t c = 0u; c < 4u; ++c) d.observe(c, std::vector<int32_t>{1, 2, int32_t(3 + c % 2), 6});
    sv::SparseDist p;
    p.ids = {3, 4, 5, 6};
    p.probs = {0.1, 0.2, 0.3, 0.4};
    std::map<int32_t, uint64_t> counts;
    const uint32_t n = 200000u;
    for (uint32_t s = 0u; s < n; ++s) {
        const sv::DrawKey key{s, 9u};
        const sv::SuffixProposal pr = d.propose(std::vector<int32_t>{1, 2}, &key, 0u);
        const std::vector<sv::SparseDist> p_rows(pr.drafts.size() + 1u, p);
        const sv::ChainResult r = sv::verify_chain(p_rows, pr.q_rows, pr.drafts, key, 0u);
        ++counts[r.kept > 0u ? pr.drafts[0] : r.next];
    }
    double chi = 0.0;
    for (size_t i = 0u; i < p.ids.size(); ++i) {
        const double want = n * p.probs[i], got = double(counts[p.ids[i]]);
        chi += (got - want) * (got - want) / want;
    }
    check(counts.size() == 4u && chi < chi2_crit(3.0), "sampled suffix drafts: first token follows p");
}

// A long copy: a 200 token text seen once, then its tokens 50 onward written again. Paths hold at most 24 tokens and
// the longest tail match goes first, so by default a 23 token match leaves 1 guess (today's counts below); with
// max_match 16 every match of 2 to 23 tokens keeps 7, a 1 token tail is under min_match.
static void test_long_copy_match_cap() {
    std::vector<int32_t> text;
    for (int32_t i = 0; i < 200; ++i) text.push_back(1000 + i);
    sv::SuffixConfig capped;
    capped.max_match = 16u;
    sv::SuffixDrafter today, cap(capped);
    today.observe(1u, text);
    cap.observe(1u, text);
    const size_t want_today[24] = {0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 5, 4, 3, 2, 1};
    bool today_same = true, cap_ok = true;
    for (size_t len = 1u; len <= 23u; ++len) {
        const std::vector<int32_t> tail(text.begin() + 50, text.begin() + 50 + static_cast<std::ptrdiff_t>(len));
        const sv::SuffixProposal a = today.propose(tail, nullptr, 0u), b = cap.propose(tail, nullptr, 0u);
        today_same = today_same && a.drafts.size() == want_today[len];
        const bool right = std::equal(b.drafts.begin(), b.drafts.end(), text.begin() + 50 + static_cast<std::ptrdiff_t>(len));
        cap_ok = cap_ok && right && (len < 2u ? b.drafts.empty() : b.drafts.size() == 7u);
        std::printf("match %2zu: default %zu guesses, max_match 16: %zu\n", len, a.drafts.size(), b.drafts.size());
    }
    check(today_same, "default: today's guess counts (1 guess left at a 23 token match)");
    check(cap_ok, "max_match 16: 7 right guesses at every match of 2 to 23 tokens inside a copy");
}

// Prompt like token stream: a few thousand distinct tokens, a skewed spread, and repeated runs (code, JSON) so the
// trie gets wide nodes, deep shared paths and children found again.
static std::vector<int32_t> prompt_like(uint32_t n, uint32_t seed) {
    std::vector<int32_t> out;
    uint64_t s = 0x9E3779B97F4A7C15ULL ^ seed;
    auto next = [&s]() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    };
    while (out.size() < n) {
        const uint64_t r = next();
        if (r % 16u == 0u && out.size() > 64u) { // a copy of 8 to 39 earlier tokens
            const size_t len = 8u + size_t(r >> 8) % 32u, from = size_t(r >> 20) % (out.size() - len);
            for (size_t i = 0u; i < len && out.size() < n; ++i) out.push_back(out[from + i]);
            continue;
        }
        const uint64_t u = (r >> 16) % 4096u;
        out.push_back(int32_t((u * u) / 4096u)); // more small ids than large ones
    }
    return out;
}

static bool same_proposal(const sv::SuffixProposal& a, const sv::SuffixProposal& b) {
    if (a.drafts != b.drafts || a.expected_kept != b.expected_kept || a.q_rows.size() != b.q_rows.size()) return false;
    for (size_t i = 0u; i < a.q_rows.size(); ++i) {
        if (a.q_rows[i].ids != b.q_rows[i].ids || a.q_rows[i].probs != b.q_rows[i].probs) return false;
    }
    return true;
}

// Feeds both drafters the same chats (interleaved pieces of 3 chats, a forget in between) and compares the whole
// trie and the greedy and sampled proposals after 400 tails.
static bool child_index_matches(sv::SuffixConfig cfg, uint32_t tokens) {
    cfg.child_index = false;
    sv::SuffixDrafter walk(cfg);
    cfg.child_index = true;
    sv::SuffixDrafter indexed(cfg);
    const std::vector<int32_t> chats[3] = {prompt_like(tokens, 1u), prompt_like(tokens, 2u), prompt_like(tokens / 4u, 3u)};
    for (size_t at = 0u; at < tokens; at += 2048u) {
        for (uint64_t c = 0u; c < 3u; ++c) {
            const std::vector<int32_t>& t = chats[c];
            if (at >= t.size()) continue;
            const std::span<const int32_t> piece(t.data() + at, std::min<size_t>(2048u, t.size() - at));
            walk.observe(c, piece);
            indexed.observe(c, piece);
        }
        if (at == 4096u) {
            walk.forget(1u);
            indexed.forget(1u);
        }
    }
    bool ok = walk.node_count() == indexed.node_count() && walk.trie_digest() == indexed.trie_digest();
    for (uint32_t i = 0u; i < 400u && ok; ++i) {
        const std::vector<int32_t>& t = chats[i % 3u];
        const size_t end = 24u + (size_t(i) * 7919u) % (t.size() - 24u);
        const std::span<const int32_t> tail(t.data() + end - 24u, 24u);
        const sv::DrawKey key{i, 5u};
        ok = same_proposal(walk.propose(tail, nullptr, i), indexed.propose(tail, nullptr, i)) &&
             same_proposal(walk.propose(tail, &key, i), indexed.propose(tail, &key, i));
    }
    return ok;
}

// The child index (BANZ_CORE_SUFFIX_INDEX) finds children by a hash of (node, token) instead of walking the child
// list; the list stays for the shares' order, so the trie and every proposal are the list walk's, byte for byte.
static void test_child_index_same_trie() {
    sv::SuffixConfig cfg;
    check(child_index_matches(cfg, 20000u), "child index: same trie and proposals, default bounds");
    cfg.max_nodes = 6000u; // starts over many times inside a chat
    check(child_index_matches(cfg, 12000u), "child index: same trie and proposals across trie restarts");
    cfg = sv::SuffixConfig{};
    cfg.max_depth = 4u;
    cfg.max_match = 2u;
    check(child_index_matches(cfg, 9000u), "child index: same trie and proposals, depth 4, match 2");
    sv::SuffixConfig plain;
    check(!plain.child_index, "child index off by default");
    sv::SuffixDrafter a, b, twice; // control: the digest sees a changed token and a changed count
    a.observe(1u, std::vector<int32_t>{1, 2, 3});
    b.observe(1u, std::vector<int32_t>{1, 2, 4});
    twice.observe(1u, std::vector<int32_t>{1, 2, 3});
    twice.observe(2u, std::vector<int32_t>{1, 2, 3});
    check(a.trie_digest() != b.trie_digest() && a.trie_digest() != twice.trie_digest(), "digest control");
}

static void test_child_index_switch() {
    unsetenv("BANZ_CORE_SUFFIX_INDEX");
    check(!sv::suffix_child_index_from_env(), "switch unset: list walk");
    setenv("BANZ_CORE_SUFFIX_INDEX", "1", 1);
    check(sv::suffix_child_index_from_env(), "switch 1: child index");
    setenv("BANZ_CORE_SUFFIX_INDEX", "0", 1);
    check(!sv::suffix_child_index_from_env(), "switch 0: list walk");
    setenv("BANZ_CORE_SUFFIX_INDEX", "yes", 1);
    check(!sv::suffix_child_index_from_env(), "switch with a bad value: list walk");
    unsetenv("BANZ_CORE_SUFFIX_INDEX");
}

int main() {
    test_cross_chat_continuation();
    test_frequency_and_score();
    test_incremental_and_bounds();
    test_sampled_lossless();
    test_long_copy_match_cap();
    test_child_index_same_trie();
    test_child_index_switch();
    if (g_failures == 0) std::printf("test_suffix_draft: all checks passed\n");
    return g_failures == 0 ? 0 : 1;
}
