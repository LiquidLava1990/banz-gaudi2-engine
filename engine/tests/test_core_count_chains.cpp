// CTest core_count_chains: exact count chains of a made up model on a made up card. On random tiers and counts every
// item runs once and in order, only the last chain of a layer ends it, no image is patched while a chain that reads it is
// queued, a warm copy only follows its own kernel, and a wait happens only when the copies run out. A refusal anywhere
// stops the layer. Model free.
#include "banz/core/chain/count_chains.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

namespace cc = banz::core::chain;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

struct Chain {
    uint32_t k = 0u, id = 0u;
    bool     ends = false, valid = false, warm_entry = false;
    uint64_t uniform_isa = 0ULL;
    size_t   image_bytes() const noexcept { return 100u; }
};
struct Run : cc::CountTierRun<Chain> {
    uint32_t tier = 0u;
};
struct Sent {
    uint32_t tier, first, count, id;
    bool     ends;
};

// A card that remembers which images are queued.
struct Card {
    std::vector<uint32_t> queued;
    std::vector<Sent>     sent;
    Sent                  patched{};
    uint64_t              kernel = 0ULL;
    uint32_t              waits  = 0u;
    int                   calls = 0, refuse = -1;
    bool                  tracked = true, broken = false;

    bool go() { return calls++ != refuse; }
    uint64_t last_kernel() const { return kernel; }
    bool wait_for_reuse() { return ++waits, queued.clear(), go(); }
    bool may_be_queued(const Chain& c) const { return tracked && holds(c); }
    bool holds(const Chain& c) const { return std::find(queued.begin(), queued.end(), c.id) != queued.end(); }
    bool patch(const Run& r, Chain& c, uint32_t first, uint32_t count) {
        broken  = broken || holds(c) || c.k != count || !c.valid;
        patched = {r.tier, first, count, c.id, c.ends};
        return go();
    }
    bool launch(Chain& c) {
        broken = broken || (c.warm_entry && c.uniform_isa != kernel);
        if (!go()) return false;
        kernel = c.uniform_isa;
        queued.push_back(c.id);
        sent.push_back(patched);
        return true;
    }
};

struct Tier {
    cc::CountTierShape         shape{};
    cc::CountTierChains<Chain> chains;
};

Tier make_tier(std::mt19937& rng, uint32_t& next_id, size_t budget) {
    Tier t;
    t.shape.max_k     = 1u + rng() % 9u;
    t.shape.max_items = 1u + rng() % 60u;
    t.shape.followed  = rng() % 2u == 0u;
    const uint64_t isa = rng() % 3u == 0u ? 0ULL : 0x1000ULL + rng() % 2u;
    std::string    err;
    const bool     ok = cc::stage_count_tier(
        t.shape,
        [&](uint32_t k, bool ends, bool cold, Chain& c, std::string*) {
            c = Chain{k, next_id++, ends, true, !cold, isa};
            return true;
        },
        [&](size_t bytes) { return (budget >= bytes) && (budget -= bytes, true); }, t.chains, &err);
    check(ok && t.chains.fin.size() == t.shape.max_k + 1u && t.chains.mid.size() == t.shape.max_k + 1u, "a tier's chains");
    return t;
}

void check_random(uint32_t seed) {
    std::mt19937      rng(seed);
    const std::string name = "seed " + std::to_string(seed) + ": ";
    uint32_t          id   = 1u;
    const bool        rich = rng() % 2u == 0u;  // copies for every full mid chunk
    std::vector<Tier> tiers;
    for (uint32_t i = 0u, n = 1u + rng() % 3u; i < n; ++i) tiers.push_back(make_tier(rng, id, rich ? 1u << 20u : 100u * (rng() % 3u)));
    for (uint32_t i = 0u; i + 1u < tiers.size(); ++i) tiers[i].shape.followed = true;
    const bool twice = rng() % 3u == 0u;  // the same images serve the tiers of a second part of the layer
    std::vector<Run> runs;
    for (uint32_t part = 0u; part < (twice ? 2u : 1u); ++part) {
        for (uint32_t i = 0u; i < tiers.size(); ++i) {
            Run r{};
            r.chains = &tiers[i].chains, r.max_k = tiers[i].shape.max_k, r.tier = static_cast<uint32_t>(runs.size());
            r.items  = rng() % 3u == 0u ? 0u : 1u + rng() % tiers[i].shape.max_items;
            runs.push_back(r);
        }
    }
    Card card;
    card.tracked = twice;
    bool ran     = false;
    check(cc::launch_count_tiers(runs.data(), runs.size(), card, ran), name + "sent");
    uint32_t want = 0u, last = 0u;
    for (const Run& r : runs) want += r.items, last = r.items > 0u ? r.tier : last;
    check(ran == (want > 0u) && !card.broken, name + "no queued image patched, every warm copy behind its kernel");
    std::vector<uint32_t> at(runs.size(), 0u);
    bool order = true, ends = true;
    for (size_t i = 0u; i < card.sent.size(); ++i) {
        const Sent& s = card.sent[i];
        order = order && s.first == at[s.tier] && (i == 0u || card.sent[i - 1u].tier <= s.tier);
        ends  = ends && s.ends == (i + 1u == card.sent.size());
        at[s.tier] += s.count;
    }
    for (const Run& r : runs) order = order && at[r.tier] == r.items;
    check(order, name + "every item once and in order");
    check(ends && (card.sent.empty() || card.sent.back().tier == last), name + "only the last chain ends the layer");
}

void check_shape_and_waits() {
    check(cc::CountTierShape{22u, 96u, true}.full_mid_chunks() == 4u && cc::CountTierShape{8u, 64u, false}.full_mid_chunks() == 7u &&
              cc::CountTierShape{8u, 0u, false}.full_mid_chunks() == 0u, "full mid chunks");
    uint32_t id = 1u;
    Tier     t;
    t.shape = {4u, 16u, true};
    std::vector<bool> cold;
    const auto stage = [&](uint32_t k, bool e, bool c, Chain& ch, std::string*) { return cold.push_back(c), ch = Chain{k, id++, e, true, !c, 7ULL}, true; };
    check(cc::stage_count_tier(t.shape, stage, [](size_t) { return true; }, t.chains, nullptr) && t.chains.ring.size() == 3u &&
              cold[7] && !cold[8] && !cold[10], "three warm copies");
    Run  r{};
    r.chains = &t.chains, r.max_k = 4u;
    bool ran = false;
    for (const auto& c : {std::pair<uint32_t, uint32_t>{16u, 0u}, {20u, 0u}, {21u, 1u}, {40u, 2u}}) {
        Card card;
        card.tracked = false;
        r.items      = c.first;
        check(cc::launch_count_tiers(&r, 1u, card, ran) && card.waits == c.second && !card.broken,
              std::to_string(c.first) + " items: " + std::to_string(card.waits) + " waits");
    }
    r.items = 21u;
    for (int refuse = 0; refuse < 13; ++refuse) {
        Card card;
        card.refuse = refuse;
        check(!cc::launch_count_tiers(&r, 1u, card, ran) && card.calls == refuse + 1, "a refusal stops the layer");
    }
    int n = 0;
    cc::CountTierChains<Chain> out;
    check(!cc::stage_count_tier(t.shape, [&](uint32_t, bool, bool, Chain&, std::string*) { return ++n < 9; },
                                [](size_t) { return true; }, out, nullptr) && n == 9, "a refused copy");
}

void check_uniform_kernel() {
    std::vector<ge::ChainOpSpec> ops(3u);
    for (auto& op : ops) op.engine_group = ge::kScalGroupTpc, op.tpc.kernel_text_hbm_va = 0x100u, op.tpc.grid_size[0] = 47u, op.tpc.box_size[0] = 2u;
    ops[1].engine_group = ge::kScalGroupMme;
    ops[1].tpc.kernel_text_hbm_va = 0x999u;
    check(cc::tpc_launch_boxes(ops[0].tpc) == 24u && cc::uniform_kernel(ops, 24u) == 0x100u && cc::uniform_kernel(ops, 25u) == 0u, "one kernel on every engine");
    auto two = ops;
    two[2].tpc.kernel_text_hbm_va = 0x200u;
    auto pinned = ops;
    pinned[2].flags |= ge::kChainOpExplicitTpcStart;
    auto sibling = ops;
    sibling[2].flags |= ge::kChainOpSameGroupAsPrev;
    check(cc::uniform_kernel(two, 24u) == 0u && cc::uniform_kernel(pinned, 24u) == 0u && cc::uniform_kernel(sibling, 24u) == 0u &&
              cc::uniform_kernel({}, 24u) == 0u, "two kernels, a pinned start, a sibling and no launch are refused");
}

}  // namespace

int main() {
    for (uint32_t s = 1u; s <= 4000u; ++s) check_random(s);
    check_shape_and_waits();
    check_uniform_kernel();
    std::printf("core_count_chains: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
