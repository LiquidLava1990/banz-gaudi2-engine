// SPDX-License-Identifier: Apache-2.0
// C++20, no test framework. Build against the patched engine/include.
// For the partial snapshot see EP4_SKEW_BALANCE_LIVE_NOTES.md.
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef BANZ_TEST_SNAPSHOT
// Only the four non-staged dependencies. The parser and telemetry are never called.
namespace banz::core {
struct Sha256 {
    void update(const void*, size_t) { std::abort(); }
    std::string hex() const { std::abort(); }
};
namespace scalar {
constexpr uint64_t align_up_256(uint64_t n) { return (n + 255u) & ~uint64_t(255u); }
}
namespace hot_budget {
inline std::string gib(uint64_t) { std::abort(); }
}
namespace ab {
inline bool parse_u32(const std::string& s, uint32_t& n) {
    const auto end = s.data() + s.size();
    const auto r = std::from_chars(s.data(), end, n);
    return r.ec == std::errc{} && r.ptr == end;
}
template<class T> struct Live {
    Live(const char*, bool (*)(const std::string&, T&)) {}
    T pick(T own) const { return own; }
};
}
}
#endif
#include "banz/core/experts/holder_copies.hpp"

using namespace banz::core::experts;
using Counts = std::array<uint32_t, 4>;
using Ids = std::vector<int32_t>;
using Entries = std::vector<HolderEntry>;
using holder_detail::paired_service_ns;

#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::to_string(__LINE__) + " failed: " #x); } while (false)

static HolderTable table(uint32_t cards, const Entries& entries) {
    HolderTable t;
    t.list.layers = 2;
    t.list.cards = cards;
    t.list.experts = 384;
    t.n_local = t.list.experts / cards;
    t.list = holder_list_of(t.list, entries);
    holder_detail::fill_slots(t);
    return t;
}

static HolderStep pick(const HolderTable& t, const Ids& ids, uint32_t depth = kHolderWholeList,
                       HolderLoad load = HolderLoad::kPairedExperts) {
    HolderStep st;
    choose_holders(t.list, 1, ids.data(), static_cast<uint32_t>(ids.size()), 1, load, st, depth);
    return st;
}

static Ids active(Counts counts) {
    Ids ids;
    for (uint32_t c = 0; c < 4; ++c)
        for (uint32_t i = 0; i < counts[c]; ++i) ids.push_back(int32_t(4*i + c));
    return ids;
}

static void cases() {
    static_assert(paired_service_ns(0) == 0 && paired_service_ns(1) == 8580);
    static_assert(paired_service_ns(2) == 13940 && paired_service_ns(3) == 22520);
    // Both destinations achieve peak 4. Rank 2 closes a pair despite rank 1 being lighter.
    auto t = table(4, {{0,0,3}, {1,0,1}, {1,4,2}});
    const auto ids = active({5,2,3,4});
    auto st = pick(t, ids);
    CHECK(st.moved == 1 && st.most_after == 4 && st.planned[2] == 4);
    CHECK(card_of(t.list,1,4,st) == 2 && card_of(t.list,1,0,st) == 0);
    CHECK(card_of(t.list,0,0,st) == 0 && pick(t,ids,0).moved == 0);
    CHECK(pick(t,ids,1).planned[1] == 3);
    CHECK(pick(table(4,{}),ids).moved == 0);
    CHECK(pick(t,active({4,1,1,4})).moved == 0); // one of two peak ranks is pinned
    CHECK(pick(t,active({3,3,3,3})).moved == 0);
    CHECK(pick(t,{-1,384,1000}).n_seen == 0);
    CHECK(pick(table(4,{{1,0,4}}),ids).moved == 0);
    // The only path to a better peak is 0 -> 1 -> 2.
    auto chain = table(4,{{1,0,1},{1,1,2}});
    st = pick(chain,active({5,4,3,4}));
    CHECK(st.moved == 2 && st.most_after == 4);
    // A tied peak requires undoing the first destination via a reverse edge.
    auto reverse = table(4,{{1,0,2},{1,4,3},{1,1,2}});
    st = pick(reverse,active({5,5,3,3}));
    CHECK(st.moved == 2 && st.most_after == 4 && card_of(reverse.list,1,4,st) == 3);
    for (bool swap : {false,true}) {
        Entries list{{1,8,2},{1,4,1},{1,0,1}};
        if (swap) std::reverse(list.begin(),list.end());
        auto tie = table(4,list);
        st = pick(tie,active({5,3,3,4}));
        CHECK(st.moved == 1 && card_of(tie.list,1,0,st) == 1);
    }
    // Every copy is present at the production layer cap. Reuse slots on the next call.
    Entries full;
    for (unsigned i = 0; i < 16; ++i) full.push_back({1,i,(i+1)%4});
    auto cap = table(4,full);
    auto all = active({10,6,5,4});
    st = pick(cap,all);
    CHECK(st.present == 16 && st.most_after == 7);
    HolderSlots slots;
    for (unsigned rank = 0; rank < 4; ++rank) {
        auto base = pick(cap,all,0);
        for (const auto* step : {&st,&base}) {
            const auto n = holder_route(cap,*step,slots,rank,all.data(),nullptr,uint32_t(all.size()),1,
                [&](unsigned,unsigned,unsigned e,unsigned slot,float w) {
                    CHECK(card_of(cap.list,1,e,*step) == rank && w == 1.0f);
                    CHECK(slot == holder_slot(cap,1,e,rank));
                });
            CHECK(n == step->planned[rank]);
        }
    }
    CHECK(holder_load_for(256) == HolderLoad::kRows);
    auto row = pick(t,{0,0,0,0,0,1},1,HolderLoad::kRows);
    CHECK(row.most_before == 5 && row.most_after == 5 && row.moved == 0);
}

static std::shared_ptr<EplbReplicaPlan> plan_for(const HolderTable& t) {
    EplbGeometry geom{t.list.layers,t.list.experts,t.list.cards,t.n_local,5120,2304};
    return std::make_shared<EplbReplicaPlan>(eplb_plan_from_holders(t,geom));
}

// Drive the production router independently on every rank, including held chunks.
// Track (row, pick), not just a total, to catch a loss hidden by a duplicate.
static void route_check(const HolderTable& t, const Ids& ids, uint32_t k, const HolderStep& want,
                        bool chunks = false, bool stale = false) {
    CHECK(ids.size() % k == 0 && !ids.empty());
    const uint32_t rows = uint32_t(ids.size()/k);
    std::vector<float> w(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) w[i] = (i == 0 ? -0.0f : float(i+1)/127.0f);
    std::vector<unsigned> hits(ids.size());
    std::vector<int> owner(t.list.experts,-1);
    const auto shared = std::make_shared<HolderTable>(t);
    auto plan = plan_for(t);
    if (!chunks) plan->holders = shared; // bank-installed table or router-supplied table
    if (stale) {
        if (chunks) plan->copies.pop_back();
        else ++plan->copies[0].dst_local_slot;
    }
    CHECK(plan->active);
    for (uint32_t r = 0; r < t.list.cards; ++r) {
        EplbRouter router;
        if (r % 2) router.install_holders(shared);
        router.install_plan(plan);
        if (!(r % 2)) router.install_holders(shared);
        CHECK(router.holders_on());
        uint32_t prev = 0, offloaded = 0;
        const uint32_t width = chunks ? rows/2 : rows;
        const uint32_t active_rows[] = {width,width};
        if (chunks) router.begin_holder_chunks(1,ids.data(),2,width,active_rows,k);
        for (uint32_t offset = 0; offset < rows; offset += width) {
            const uint32_t base = offset*k;
            router.route_layer(1,r,ids.data()+base,w.data()+base,width,k,
                [&](uint32_t at,uint32_t row,uint32_t e,uint32_t slot,float weight) {
                    const uint32_t i = base+at;
                    CHECK(i < ids.size() && i >= prev && row == at/k);
                    prev = i+1;
                    CHECK(e == uint32_t(ids[i]) && ++hits[i] == 1);
                    CHECK(std::bit_cast<uint32_t>(weight) == std::bit_cast<uint32_t>(w[i]));
                    CHECK(r == card_of(t.list,1,e,want));
                    CHECK(owner[e] < 0 || owner[e] == int(r));
                    owner[e] = int(r);
                    CHECK(slot == holder_slot(t,1,e,r) && slot != kHolderNoSlot);
                    offloaded += slot >= t.n_local;
                });
        }
        if (chunks) router.end_holder_chunks();
        CHECK(router.offloaded_tokens() == offloaded);
    }
    for (size_t i = 0; i < ids.size(); ++i) CHECK(hits[i] == unsigned(uint32_t(ids[i]) < t.list.experts));
}

static void router_cases(bool enabled, uint32_t depth) {
    for (uint32_t n : {4u,8u}) {
        auto t = table(n,{{0,1,2},{1,0,1},{1,n,2},{1,2*n,3}});
        const int32_t c = int32_t(n);
        Ids ids{0,c,2*c,3*c,4*c,1,2,3,-1,384,0,2*c,0,1,0,2,0,3};
        auto want = pick(t,ids,depth,enabled ? HolderLoad::kPairedExperts : HolderLoad::kExperts);
        route_check(t,ids,3,want);
        route_check(t,ids,3,want,true);
        if (enabled) {
            route_check(t,ids,3,pick(t,ids,0),true,true);
            route_check(t,ids,3,pick(t,ids,0),false,true);
        }
        Ids many(300,0);
        std::copy(ids.begin(),ids.end(),many.begin());
        route_check(t,many,3,pick(t,many,depth,enabled ? HolderLoad::kPairedExperts : HolderLoad::kExperts));
    }
}

// Independently enumerate all legal destinations for small random graphs.
static void oracle() {
    std::mt19937 gen(2504);
    for (uint32_t cards : {4u,8u}) {
        for (int round = 0; round < 1500; ++round) {
            Entries list;
            Ids ids;
            std::array<unsigned,8> base{}, slots{};
            for (unsigned c = 0; c < cards; ++c) {
                base[c] = gen()%9;
                for (unsigned j = 0; j < base[c]; ++j) ids.push_back(int(c+j*cards));
            }
            if (ids.empty()) ids.push_back(-1);
            const size_t count = 1 + gen()%10;
            for (size_t i = 0; i < ids.size() && list.size() < count; ++i) {
                const uint32_t e = uint32_t(ids[i]);
                if (e >= 384 || gen()%2) continue;
                const uint32_t dst = (e + 1 + gen()%(cards-1)) % cards;
                if (slots[dst] == kHolderSlotCap) continue;
                ++slots[dst];
                list.push_back({1,e,dst});
            }
            auto t = table(cards,list);
            const auto st = pick(t,ids);
            uint64_t optimum = UINT64_MAX;
            for (unsigned bits = 0; bits < (1u << list.size()); ++bits) {
                auto loads = base;
                for (unsigned i = 0; i < list.size(); ++i) if (bits & (1u<<i)) {
                    --loads[list[i].expert%cards];
                    ++loads[list[i].extra];
                }
                const uint64_t n = *std::max_element(loads.begin(),loads.end());
                optimum = std::min(optimum,6970*n+1610*(n%2));
            }
            CHECK(paired_service_ns(st.most_after) == optimum);
            CHECK(st.most_after < st.most_before || st.moved == 0);
            std::array<uint64_t,8> actual{};
            for (int id : ids) if (id >= 0) ++actual[card_of(t.list,1,id,st)];
            CHECK(actual == st.planned);
            std::reverse(ids.begin(),ids.end());
            CHECK(pick(t,ids).choice == st.choice);
            std::reverse(list.begin(),list.end());
            auto reversed = table(cards,list);
            const auto alt = pick(reversed,ids);
            for (int id : ids) if (id >= 0)
                CHECK(card_of(t.list,1,id,st) == card_of(reversed.list,1,id,alt));
        }
    }
}

// Use the exact histogram of maxima. Fit free coordinates to the rounded
// aggregate sums without changing a maximum or exceeding 34 active experts.
static std::vector<Counts> distribution() {
    constexpr unsigned hist[] = {6,11,21,43,85,72,36,21,6,6,1};
    std::mt19937 gen(25041);
    std::vector<Counts> steps;
    int min_left = 1219, middle_left = 3766;
    for (unsigned hi = 4; hi <= 14; ++hi) {
        for (unsigned j = 0; j < hist[hi-4]; ++j) {
            unsigned lo = std::clamp(int(hi/2)+int(gen()%5)-2,1,int(std::min(hi,(34-hi)/3)));
            if (j == 0 && (hi == 7 || hi == 8)) lo = 0;
            if (hi == 14) lo = 3;
            steps.push_back({hi,lo,lo,lo});
            min_left -= int(lo);
        }
    }
    CHECK(steps.size() == 308);
    for (int tries = 0; min_left && tries < 10000; ++tries) {
        auto& a = steps[gen()%steps.size()];
        if (!a[1] || a[0] == 14) continue;
        const int dir = min_left > 0 ? 1 : -1;
        const int v = int(a[1])+dir;
        if (v < 1 || v > int(a[0]) || 3*v+int(a[0]) > 34 || int(a[0])-v > 11) continue;
        a[1] = a[2] = a[3] = uint32_t(v);
        min_left -= dir;
    }
    CHECK(min_left == 0);
    for (auto& a : steps) {
        for (int i : {2,3}) {
            a[i] += gen()%(1+a[0]-a[1]);
            a[i] = std::min(a[i],34-a[0]-a[1]-a[5-i]);
            middle_left -= int(a[i]);
        }
    }
    for (int tries = 0; middle_left && tries < 10000; ++tries) {
        auto& a = steps[gen()%steps.size()];
        const unsigned i = 2 + gen()%2;
        if (middle_left > 0 && a[i] < a[0] && std::accumulate(a.begin(),a.end(),0u) < 34) {
            ++a[i];
            --middle_left;
        } else if (middle_left < 0 && a[i] > a[1]) {
            --a[i];
            ++middle_left;
        }
    }
    CHECK(middle_left == 0);
    for (auto& a : steps)
        for (unsigned j = 3; j; --j) std::swap(a[j],a[gen()%(j+1)]);
    return steps;
}

static void replay() {
    const auto steps = distribution();
    std::mt19937 gen(25042);
    std::vector<Ids> routes;
    uint64_t total = 0, peak = 0, gap = 0, before_ns = 0, all_ns = 0;
    for (const auto& counts : steps) {
        const auto [lo,hi] = std::minmax_element(counts.begin(),counts.end());
        total += std::accumulate(counts.begin(),counts.end(),0u);
        peak += *hi;
        gap += *hi-*lo;
        before_ns += paired_service_ns(*hi);
        Ids ids;
        for (unsigned rank = 0; rank < 4; ++rank) {
            all_ns += paired_service_ns(counts[rank]);
            // A fixed hot expert per owner, active with probability 3/4 on nonempty ranks.
            if (!counts[rank]) continue;
            const unsigned hot = gen()%4 != 0;
            if (hot) ids.push_back(int(rank));
            const unsigned start = gen()%95;
            for (unsigned i = hot; i < counts[rank]; ++i)
                ids.push_back(int(rank+4*(1+(start+i)%95)));
        }
        for (size_t i = ids.size()-1; i; --i) std::swap(ids[i],ids[gen()%(i+1)]);
        while (ids.size() < 36) ids.push_back(-1);
        routes.push_back(ids);
    }
    CHECK(total == 7574 && peak == 2589 && gap == 1370);
    const double n = double(steps.size());
    std::cout << std::fixed << std::setprecision(8)
              << "synthetic steps=" << n << " mean=" << total/(4*n)
              << " max_active=" << peak/n << " gap=" << gap/n << " baseline_ns=" << before_ns << " all_ranks_ns=" << all_ns << '\n';
    uint64_t last = peak;
    for (unsigned copies : {1u,2u,4u}) {
        Entries list;
        for (unsigned e = 0; e < copies; ++e) list.push_back({1,e,(e+1)%4});
        const auto t = table(4,list);
        uint64_t after = 0, legacy = 0, after_ns = 0, legacy_ns = 0, improvements = 0;
        for (const auto& ids : routes) {
            const auto st = pick(t,ids);
            CHECK(st.most_after <= st.most_before);
            CHECK(st.most_after < st.most_before || st.moved == 0);
            route_check(t,ids,6,st);
            after += st.most_after;
            const auto old = pick(t,ids,kHolderWholeList,HolderLoad::kExperts);
            legacy += old.most_after;
            legacy_ns += paired_service_ns(old.most_after);
            after_ns += paired_service_ns(st.most_after);
            improvements += st.most_before > st.most_after;
        }
        CHECK(after < peak && after <= last && after_ns < before_ns);
        last = after;
        std::cout << "copies=" << copies << " sum_max=" << after << " max_active=" << after/n
                  << " legacy_max=" << legacy/n << " improved=" << improvements
                  << " saved_ns=" << before_ns-after_ns
                  << " modeled_ms/step/layer=" << (before_ns-after_ns)/(1e6*n)
                  << " vs_legacy_ns=" << int64_t(legacy_ns)-int64_t(after_ns)
                  << " scaled_1.74ms_scenario=" << 1.74*(before_ns-after_ns)/(before_ns-all_ns/4.0) << '\n';
    }
}

int main(int argc, char** argv) try {
    const bool enabled = argc == 1;
    const bool depth_test = argc == 2 && std::string(argv[1]) == "depth";
    if (enabled) {
#ifdef _WIN32
        CHECK(_putenv_s("BANZ_CORE_EP4_SKEW_BALANCE","1") == 0);
#else
        CHECK(setenv("BANZ_CORE_EP4_SKEW_BALANCE","1",1) == 0);
#endif
    }
    CHECK(holder_skew_balance() == (enabled || depth_test));
    CHECK(holder_route_depth() == (depth_test ? 0u : kHolderWholeList));
    cases();
    router_cases(enabled || depth_test,holder_route_depth());
    if (enabled) {
        oracle();
        replay();
    }
    std::cout << "PASS " << (enabled ? "EP4/EP8, 3000 exhaustive comparisons, replay" :
                             depth_test ? "depth zero" : "legacy") << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
