// SPDX-License-Identifier: Apache-2.0
// The in place BF16 sum of banz/core/session/card_sums.hpp on 1 to 8 made up cards: every way gives the rank order sum
// of the host, the mesh is taken only by the vote of all ranks, a fault on it leaves the block whole and the sum goes
// over the host, a lost copy ends the crew on every rank, and an arena without huge pages still starts.
#include "banz/core/session/card_sums.hpp"
#include "core_card_sums_toy.hpp"

#include <cstdio>
#include <memory>
#include <thread>

namespace cs = banz::core::session;
using namespace toy_sums;
using Sums = cs::CardSums<Chain, Arena, Mesh>;

namespace {

int g_bad = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_bad;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

constexpr uint64_t kDst = 1u << 20, kSrc = 2u << 20;

struct Crew {
    uint32_t                                  world;
    std::vector<Card>                         cards;
    std::array<Own, kCards>                   own{};
    std::array<cs::SumTimes, kCards>          times{};
    std::array<bool, kCards>                  ok{};
    std::array<std::vector<uint16_t>, kCards> part{};
    std::vector<uint16_t>                     want;
    Meet                                      chain;
    Sums                                      sums;
    Mesh*                                     mesh = nullptr;

    explicit Crew(uint32_t n) : world(n), cards(n) {
        check(sums.init_arena(n, 0, false, nullptr), "arena");
        for (uint32_t r = 0u; r < n; ++r) {
            cards[r].arena       = sums.arena.mem.data();
            cards[r].arena_bytes = sums.arena.mem.size();
            own[r].card          = &cards[r];
            sums.roce_dst_vas[r] = cards[r].base() + kDst;
            sums.roce_src_vas[r] = cards[r].base() + kSrc;
        }
    }
    void with_mesh(bool hook) {
        auto m = std::make_unique<Mesh>();
        mesh   = m.get();
        m->meet.reset(world);
        m->cards       = cards.data();
        sums.roce_coll = std::move(m);
        sums.roce_active              = true;
        sums.roce_det_hook_registered = hook;
        sums.sync_deterministic_mode(true);
    }
    void with_chain() {
        chain.reset(world);
        for (uint32_t r = 0u; r < world; ++r) {
            sums.ksob[r].meet  = &chain;
            sums.ksob[r].cards = cards.data();
            sums.ksob[r].rank  = r;
        }
        sums.ksob_ready = true;
    }
    // One sum of n values at `at`, the parts new each time; whether every rank answered yes.
    bool run(uint64_t at, size_t n, const cs::SumWays& w, bool copies = true) {
        const uint16_t* parts[kCards]{};
        want.assign(n, 0u);
        for (uint32_t r = 0u; r < world; ++r) {
            part[r].resize(n);
            for (size_t i = 0u; i < n; ++i) part[r][i] = static_cast<uint16_t>(0x3E00u + ((i * 37u + r * 911u) & 0x3FFu) + ((i + r) % 3u == 0u ? 0x8000u : 0u));
            std::memcpy(&cards[r].mem[at], part[r].data(), n * 2u);
            parts[r] = part[r].data();
            cards[r].log.clear();
            cards[r].calls = 0;
        }
        check(banz::core::host_sum_bf16(parts, world, n, want.data()), "host sum");
        std::vector<std::thread> t;
        for (uint32_t r = 0u; r < world; ++r) t.emplace_back([&, r] {
            const cs::CardCopy cp = [this, r](uint64_t d, uint64_t s, uint32_t b) { return cards[r].copy("copy", d, s, b); };
            ok[r] = sums.allreduce_bf16(r, cards[r], own[r], cards[r].base() + at, n, w, &times[r], copies ? &cp : nullptr);
        });
        for (std::thread& x : t) x.join();
        return std::all_of(ok.begin(), ok.begin() + world, [](bool x) { return x; });
    }
    bool holds(uint32_t r, uint64_t at, const std::vector<uint16_t>& v) const { return std::memcmp(&cards[r].mem[at], v.data(), v.size() * 2u) == 0; }
    bool summed(uint64_t at) const {
        for (uint32_t r = 0u; r < world; ++r) if (!holds(r, at, want)) return false;
        return true;
    }
    size_t lines(uint32_t r, const std::string& head) const {
        return size_t(std::count_if(cards[r].log.begin(), cards[r].log.end(), [&](const std::string& s) { return s.rfind(head, 0) == 0; }));
    }
};

std::string name(const char* way, uint32_t world, size_t n) { return std::string(way) + ", " + std::to_string(world) + " cards, " + std::to_string(n) + " values"; }

void over_the_host() {
    for (uint32_t world : {1u, 2u, 3u, 4u, 5u, 8u}) {
        Crew c(world);
        for (size_t n : {size_t(1), size_t(2048), size_t(2049), size_t(4096), size_t(262144), size_t(300000)}) {
            check(c.run(0u, n, {}) && (world == 1u || c.summed(0u)), name("whole", world, n));
            check(world == 1u || c.lines(0u, "tx") == (n + 262143u) / 262144u, name("one copy back a chunk", world, n));
            check(c.run(256u, n, {false, true, 512u}) && (world == 1u || c.summed(256u)), name("halves", world, n));
            if (world > 1u && n == 4096u) check(c.lines(0u, "rx") == 2u && c.lines(0u, "tx") == 2u, "two halves are two copies each way");
        }
        for (Own& o : c.own) o.ready = false;
        check(c.run(0u, 5000u, {}) && (world == 1u || (c.summed(0u) && c.lines(0u, "out") == 1u)), name("the card's own copies", world, 5000u));
    }
    Crew c(2u);
    check(c.run(0u, 2048u, {false, true, 4096u}) && c.summed(0u) && c.lines(0u, "rx") == 2u, "a sum of exactly the floor goes in halves");
    check(c.run(0u, 2047u, {false, true, 512u}) && c.summed(0u) && c.lines(0u, "rx") == 1u, "no halves off the 512 byte grid");
    check(c.run(0u, 768u, {false, true, 512u}) && c.summed(0u) && c.cards[0].log[0].find(" bytes 768") != std::string::npos, "the first half ends on 256 bytes");
}

void add_in_the_copy() {
    Crew c(2u);
    const cs::SumWays add{true, false}, both{true, true, 512u};
    check(c.run(0u, 4096u, add) && c.summed(0u) && c.lines(0u, "tx dir 1 kind 1 red 0") == c.lines(0u, "tx"), "no probe, no add");
    c.sums.pdma_add_probe_ok = true;
    check(c.run(0u, 4096u, add) && c.summed(0u) && c.cards[0].log[2].find(" red 97 ") != std::string::npos, "the copy adds the peer's part");
    check(c.run(0u, 4096u, both) && c.summed(0u), "both halves add");
    Crew four(4u);
    four.sums.pdma_add_probe_ok = true;
    check(four.run(0u, 4096u, add) && four.summed(0u), "four cards never add in the copy");
}

void over_the_mesh() {
    const cs::SumWays ordered{false, false, 0u, true, 4096u, true}, network{false, false, 0u, true, 4096u, false};
    for (uint32_t world : {2u, 4u, 8u}) {
        Crew c(world);
        c.with_mesh(true);
        check(c.run(0u, 4096u, ordered) && c.summed(0u) && c.lines(0u, "mesh") == 1u && c.lines(0u, "copy") == 1u, name("in order", world, 4096u));
        check(c.times[0].roce_ar_calls == 1u && c.times[0].ar_calls == 1u, "a mesh sum is counted");
        check(c.run(kSramAt, 4096u, ordered) && c.summed(kSramAt) && c.lines(0u, "copy") == 2u, name("from SRAM", world, 4096u));
        check(c.run(0u, 4096u, network) && c.summed(0u) && c.lines(0u, "copy") == 2u, name("the network's add", world, 4096u));
        check(c.run(0u, 2048u, ordered) && c.summed(0u) && c.lines(0u, "mesh") == 1u, "a sum of exactly the floor takes the mesh");
        check(c.run(0u, 2047u, ordered) && c.summed(0u) && c.lines(0u, "mesh") == 0u, "under the floor over the host");
        check(c.sums.det_hook_route(0u, c.cards[0], c.cards[0].base(), 4096u, 4096u) && !c.sums.det_hook_route(0u, c.cards[0], c.cards[0].base(), 2047u, 4096u), "the caller can ask ahead");
        c.with_chain();
        check(c.run(0u, 4096u, network) && c.summed(0u) && c.lines(0u, "chain") == 1u && c.lines(0u, "copy") == 1u, name("in chain", world, 4096u));
        check(!c.sums.det_hook_route(0u, c.cards[0], c.cards[0].base(), 4096u, 4096u), "the chain has no hook");
        c.sums.shutdown_direct_roce();
        check(!c.sums.ksob_ready && !c.sums.roce_active && c.run(0u, 4096u, ordered) && c.summed(0u) && c.lines(0u, "rx") == 1u, "after the stop over the host");
    }
}

void faults() {
    const cs::SumWays ordered{false, false, 0u, true, 4096u, true};
    Crew no_hook(4u);
    no_hook.with_mesh(false);
    check(no_hook.run(0u, 4096u, ordered) && no_hook.summed(0u) && no_hook.lines(0u, "mesh") == 0u, "no hook: never the network's add");
    Crew one_no(4u);
    one_no.with_mesh(true);
    one_no.sums.roce_dst_vas[2] = 0u;
    check(one_no.run(0u, 4096u, ordered) && one_no.summed(0u) && one_no.lines(0u, "mesh") == 0u && one_no.sums.roce_runtime_failed, "one no keeps all off the mesh");
    Crew fails(4u);
    fails.with_mesh(true);
    fails.mesh->fail_rank = 1;
    check(fails.run(0u, 4096u, ordered) && fails.summed(0u) && fails.lines(0u, "mesh") == 1u && fails.lines(0u, "rx") == 1u, "a mesh fault: over the host");
    check(fails.run(0u, 4096u, ordered) && fails.summed(0u) && fails.lines(0u, "mesh") == 0u, "and the mesh is not asked again");
    Crew back(4u);
    back.with_mesh(true);
    back.cards[3].fail_at = 0;
    check(!back.run(0u, 4096u, ordered) && std::none_of(back.ok.begin(), back.ok.begin() + 4, [](bool x) { return x; }), "a failed write back ends every rank");
    for (int at : {0, 1}) {
        Crew lost(3u);
        lost.cards[1].fail_at = at;
        check(!lost.run(0u, 4096u, {}) && !lost.ok[1] && lost.sums.bar.aborted(), "a lost copy ends the crew");
        lost.cards[1].fail_at = -1;
        lost.sums.bar.reset(3u);
        check(lost.run(0u, 4096u, {}) && lost.summed(0u), "after the reset it sums again");
    }
}

// No rank passes a meeting before the last has come to it, over many meetings in a row.
void gate(uint32_t ranks) {
    cs::RankGate             g;
    std::atomic<uint32_t>    came{0u}, early{0u}, left{0u};
    std::vector<std::thread> t;
    g.reset(ranks);
    for (uint32_t r = 0u; r < ranks; ++r) t.emplace_back([&, r] {
        for (uint32_t i = 1u; i <= 300u; ++i) {
            came.fetch_add(1u);
            if (!g.wait(r)) ++left;
            if (came.load() < i * ranks) ++early;
        }
        if (r + 1u == ranks) g.abort();  // right behind the last meeting: the others still pass it, and no other
        left += g.wait(r) ? 1u : 0u;
    });
    for (std::thread& x : t) x.join();
    check(early == 0u && left == 0u && g.aborted(), "the gate, " + std::to_string(ranks) + " ranks");
    g.reset(ranks);
    check(!g.aborted(), "open again");
}

void small_parts() {
    Sums s;
    s.arena.refuse_huge = true;
    check(s.init_arena(2u, 0, true, nullptr) && s.arena.inits == 2, "no huge pages: a plain arena");
    s.world_size = 4u;
    s.bar.reset(4u);
    std::array<bool, 4> all{}, went{};
    for (uint32_t no : {9u, 2u}) {
        std::vector<std::thread> t;
        for (uint32_t r = 0u; r < 4u; ++r) t.emplace_back([&, r] { went[r] = s.vote(r, r != no, all[r]); });
        for (std::thread& x : t) x.join();
        for (uint32_t r = 0u; r < 4u; ++r) check(went[r] && all[r] == (no == 9u), "the vote is every rank's yes");
    }
    for (uint32_t ranks : {1u, 2u, 4u, 8u}) gate(ranks);
    s.bar.abort();
    bool a = true;
    check(!s.vote(0u, true, a), "no vote after one gave up");
}

}  // namespace

int main() {
    over_the_host();
    add_in_the_copy();
    over_the_mesh();
    faults();
    small_parts();
    std::printf("%s: card sums\n", g_bad == 0 ? "PASS" : "FAIL");
    return g_bad == 0 ? 0 : 1;
}
