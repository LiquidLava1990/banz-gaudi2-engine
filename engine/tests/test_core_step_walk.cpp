// CTest core_step_walk: the core's walk of a step (banz/core/chain/step_walk.hpp, counted_layer.hpp) on a made up card.
// Random layers, rules and faults: every card call and hook in the order the plain words of the header give, written here
// a second time as a list; a fault ends the step with one wait for what is in flight; published counts are refused past
// their tables; a counted layer sends every item once, in order, and never patches a queued image.
#include "banz/core/chain/counted_layer.hpp"
#include "banz/core/chain/patched_chain.hpp"

#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

namespace cc = banz::core::chain;
int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fail, std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

struct NoTable {
    bool apply(uint8_t*, size_t, uint8_t*, size_t, int, size_t*) noexcept { return true; }
};
using Chain = banz::core::PatchedHostChain<NoTable, int>;

// The card, the hooks and the sums write one list; call number `refuse` says no.
struct Log {
    std::vector<std::string> calls;
    int                      refuse = -1;
    bool go(const std::string& s) { return calls.push_back(s), int(calls.size()) - 1 != refuse; }
};

struct Rig {
    Log                         log;
    cc::ChainBackend            card;
    cc::ChainQueue              queue;
    std::map<const void*, std::string> names;

    Rig() {
        card.launch_async_fn = [this](const ge::PreparedChain& c, std::string*) { return log.go("launch " + names[&c]); };
        card.wait_chain_fn   = [this](double, std::string*) { return log.go("wait"); };
    }
    void name(const Chain& c, const std::string& n) { names[&c.prepared] = n; }
};

struct Model {
    Rig&                           rig;
    std::vector<cc::SumChainLayer> layers;
    std::vector<Chain>             attn, rest, feed;

    Model(Rig& r, std::mt19937& g, uint32_t n) : rig(r), layers(n), attn(n), rest(n), feed(n) {
        for (uint32_t i = 0u; i < n; ++i) {
            const std::string at = std::to_string(i);
            r.name(attn[i], "a" + at), r.name(rest[i], "r" + at), r.name(feed[i], "f" + at);
            layers[i].starts_segment = g() % 3u == 0u, layers[i].split_attn = g() % 3u == 0u;
            layers[i].hook_after_attn = g() % 2u == 0u, layers[i].hook_after_sum = g() % 3u == 0u;
            attn[i].uniform_isa = g() % 2u, attn[i].warm_entry = g() % 4u == 0u;
        }
    }
    cc::SumChainLayer layer(uint32_t li) const { return layers[li]; }
    bool hook(cc::StepWalk& w, const cc::SumChainHookEvent& h, std::string* err) {
        const std::function<bool(uint32_t, std::string*)> fn = [&](uint32_t li, std::string*) {
            return rig.log.go("hook " + std::to_string(int(h.kind)) + " " + std::to_string(li));
        };
        const bool ok = w.hook(fn, err, h.layer_id);
        check(!ok || w.last_kernel() == 0ULL, "behind a hook no kernel is known");
        return ok;
    }
    bool         patch_attention(uint32_t li, bool split, std::string*) { return rig.log.go("patch " + std::to_string(li) + (split ? "s" : "")); }
    const Chain& attention(uint32_t li) const { return attn[li]; }
    const Chain& attention_rest(uint32_t li) const { return rest[li]; }
    void         attention_ran(uint32_t) {}
    bool         feed_forward(cc::StepWalk& w, uint32_t li, std::string* err) {
        check(w.last_kernel() == 0ULL, "nor behind a sum");
        return w.launch(feed[li], err);
    }
    bool         sum(std::string*) { return rig.log.go("sum"); }
};

// The same step said a second time: what is in flight is waited for before a hook or a sum unless the rules order it.
std::vector<std::string> said(const Model& m, const cc::StepWalkRules& r) {
    std::vector<std::string> out;
    bool                     flying = false;
    const auto wait   = [&] { if (flying) out.push_back("wait"); flying = false; };
    const auto launch = [&](const std::string& n) { out.push_back("launch " + n), flying = true; };
    const auto hook   = [&](const std::string& n) { if (!r.hooks_ordered) wait(); out.push_back("hook " + n); flying = flying || r.hooks_ordered; };
    const auto sum    = [&] { if (!r.sums_ordered) wait(); out.push_back("sum"); };
    hook("before");
    for (uint32_t i = 0u; i < m.layers.size(); ++i) {
        const auto&       l  = m.layers[i];
        const std::string at = std::to_string(i);
        if (l.starts_segment) hook(std::to_string(int(cc::SumChainHookKind::kLayerStart)) + " " + at);
        out.push_back("patch " + at + (l.split_attn ? "s" : "")), launch("a" + at);
        if (l.hook_after_attn) hook(std::to_string(int(cc::SumChainHookKind::kAfterAttn)) + " " + at);
        if (l.split_attn) launch("r" + at);
        sum();
        if (l.hook_after_sum) hook(std::to_string(int(cc::SumChainHookKind::kAfterSum)) + " " + at);
        launch("f" + at), sum();
    }
    hook("after"), wait();
    return out;
}

void check_layers(uint32_t seed) {
    std::mt19937      g(seed);
    const std::string name = "seed " + std::to_string(seed) + ": ";
    Rig               rig;
    Model             m(rig, g, 1u + g() % 7u);
    cc::StepWalkRules rules{};
    rules.sums_ordered = g() % 2u == 0u, rules.hooks_ordered = g() % 2u == 0u, rules.timed = g() % 2u == 0u;
    std::vector<std::string> want = said(m, rules);
    const bool               bad  = g() % 2u == 0u;
    rig.log.refuse = bad ? int(g() % want.size()) : -1;
    cc::StepWalk w(rig.card, rig.queue, rules);
    const std::function<bool(std::string*)> before = [&](std::string*) { return rig.log.go("hook before"); };
    const std::function<bool(std::string*)> after  = [&](std::string*) { return rig.log.go("hook after"); };
    std::string err;
    const bool  ran = cc::walk_step(w, before, [&](std::string* e) { return cc::walk_layers(w, m, uint32_t(m.layers.size()), e); }, after, &err);
    if (!bad) {
        uint32_t waits = 0u, warm = 0u;
        for (const auto& c : want) waits += c == "wait";
        for (const auto& c : m.attn) warm += c.warm_entry;
        check(ran && rig.log.calls == want, name + "every call in order");
        check(w.counts.layers == m.layers.size() && w.counts.sums == 2u * m.layers.size() && w.counts.waits == waits && w.counts.warm == warm,
              name + "layers, sums, waits and warm chains counted");
        return;
    }
    std::vector<std::string>& got  = rig.log.calls;
    const size_t              stop = size_t(rig.log.refuse) + 1u;
    check(!ran && std::vector<std::string>(got.begin(), got.begin() + long(stop)) == std::vector<std::string>(want.begin(), want.begin() + long(stop)),
          name + "the calls up to the refused one");
    check(got.size() <= stop + 1u && (got.size() == stop || got.back() == "wait") && rig.queue.pending() == 0u,
          name + "a failed step waits once for what is in flight");
}

struct ItemRun : cc::CountTierRun<Chain> {
    uint32_t set = 0u;
    bool     large = false;
};

struct Counted {
    Rig&                       rig;
    cc::StepWalk&              w;
    cc::LayerCounts            counts{};
    cc::CountTierChains<Chain> small, large;
    Chain                      plan, empty;
    std::map<std::string, uint32_t> sent;
    bool                       broken = false;

    const Chain& plan_chain(uint32_t) const { return plan; }
    bool read_counts(const cc::CountedRead&, cc::LayerCounts& out, std::string*) { broken = broken || rig.queue.pending() != 0u; return (out = counts, rig.log.go("read")); }
    ItemRun tier(uint32_t set, bool big, uint32_t items) {
        ItemRun r{};
        r.chains = big ? &large : &small, r.items = items, r.max_k = 3u, r.set = set, r.large = big;
        return r;
    }
    bool patch_items(uint32_t, const ItemRun& r, Chain& c, uint32_t first, uint32_t count, std::string*) {
        uint32_t& done = sent[std::to_string(r.set) + (r.large ? "l" : "s")];
        broken = broken || first != done || w.is_queued(&c);
        done += count;
        return true;
    }
    Chain* empty_chain(uint32_t, std::string*) { return &empty; }
};

void check_counted(uint32_t seed) {
    std::mt19937      g(seed);
    const std::string name = "counted " + std::to_string(seed) + ": ";
    Rig               rig;
    cc::StepWalk      w(rig.card, rig.queue, {});
    Counted           p{rig, w, {}, {}, {}, {}, {}, {}, false};
    for (auto* t : {&p.small, &p.large}) t->fin.resize(4u), t->mid.resize(4u);
    for (auto* t : {&p.small, &p.large}) for (auto* v : {&t->fin, &t->mid}) for (Chain& c : *v) c.valid = true;
    const cc::CountedRead   rq{g() % 2u == 0u, false, uint32_t(1u + g() % 4u)};
    const cc::CountedLimits lim{"planner", "too old", 7u, 9u, 6u};
    uint32_t                items = 0u;
    for (uint32_t s = 0u; s < rq.sets; ++s) {
        p.counts[s] = {g() % 3u == 0u ? 0u : uint32_t(g() % 10u), uint32_t(g() % 7u), 7u};
        items += p.counts[s].small + (rq.two_tier ? p.counts[s].large : 0u);
    }
    cc::LayerCounts parsed{};
    uint8_t         block[cc::kCountedMaxSets * cc::kCountedSetBytes] = {};
    for (uint32_t s = 0u; s < rq.sets; ++s) std::memcpy(block + s * cc::kCountedSetBytes, &p.counts[s], sizeof(cc::SetCounts));
    cc::parse_layer_counts(block, rq.sets, parsed);
    bool same = rq.count_bytes() <= sizeof(block);
    for (uint32_t s = 0u; s < rq.sets; ++s) same = same && std::memcmp(&parsed[s], &p.counts[s], sizeof(cc::SetCounts)) == 0;
    check(same, name + "published words read back");
    cc::CountedStats stats{};
    std::string      err;
    check(cc::run_counted_layer(w, p, rq, lim, 3u, stats, &err) && !p.broken, name + "sent, no queued image patched (" + err + ")");
    bool all = stats.reads == 1u && stats.sum_items == items && stats.min_items == items && stats.max_items == items;
    for (uint32_t s = 0u; s < rq.sets; ++s) {
        all = all && p.sent[std::to_string(s) + "s"] == p.counts[s].small && p.sent[std::to_string(s) + "l"] == (rq.two_tier ? p.counts[s].large : 0u);
    }
    check(all && (items > 0u || stats.chains == 1u), name + "every item once; the empty chain for none");
    const uint32_t set = g() % rq.sets;
    const auto refused = [&](cc::SetCounts c, const char* why) {
        p.counts[set] = c, err.clear();
        check(!cc::run_counted_layer(w, p, rq, lim, 3u, stats, &err) && err.find(why) != std::string::npos &&
                  err.find("at L3 route set " + std::to_string(set)) != std::string::npos, name + "refused: " + why);
    };
    refused({uint32_t(-3), 0u, 7u}, "refused its launch");
    refused({10u, 0u, 7u}, "out-of-range");
    if (rq.two_tier) refused({1u, 7u, 7u}, "out-of-range"), refused({1u, 1u, 0u}, "too old");
}

}  // namespace

int main() {
    for (uint32_t s = 1u; s <= 3000u; ++s) check_layers(s), check_counted(s);
    std::printf("SUMMARY core_step_walk checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
