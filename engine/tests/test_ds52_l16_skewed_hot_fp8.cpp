// CPU test of the skewed hot expert slots (BANZ_CORE_HOT_SKEW_ALLOC=1): the card's FP8 slots are one pool that the
// refresh shares between the layers by use, 0 to 6 a layer, placed beside the chat floor, the start's scratch and 2.2 GiB
// that stay free. No card: a stand in counts its memory, runs the unpack launches the cache makes, and keeps what each
// address holds, so a hot read is compared with the uncached unpack of the same expert. It stands for the card's memory
// and launch order, not for the matrix engine: test_dsv41_hot_cold_mme holds the hot and cold matrix jobs together.
// One part a run (choice, packing, reserve, serve, failure, list, even, off): the switches are read once a process.

#include "banz_dsv41_experts.hpp"
#include "banz/core/experts/hot_budget.hpp"
#include "banz/core/experts/hot_set.hpp"
#include "banz_dsv41_serve.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ex  = banz::core::experts;
namespace hb  = banz::core::experts::hot_budget;
namespace dsv = banz::dsv41;

constexpr uint64_t kMiB    = 1024ull * 1024ull;
constexpr uint32_t kLayers = 40u;
constexpr uint32_t kLocal  = 96u;
constexpr uint32_t kHidden = 5120u;
constexpr uint32_t kInter  = 2304u;
constexpr uint64_t kSlot   = 3ull * kHidden * kInter;  // 33.75 MiB

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (cond) return;
    ++g_fails;
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
}

// ---- The stand in card ----

uint64_t weights_of(uint64_t src) { return (src ^ (src >> 29u)) * 0xBF58476D1CE4E5B9ull; }  // the unpack of one matrix

::ge::BlockTpcTensor tensor_at(uint64_t va) {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFull);
    t.base_addr_high = static_cast<uint32_t>(va >> 32u);
    return t;
}

struct FakeCard {
    uint64_t                     free_bytes = 0u;
    uint32_t                     blocks     = 0u;
    uint32_t                     fail_chain = 0u;  // 1 based, 0 never
    uint32_t                     chains     = 0u;
    uint32_t                     waits      = 0u;
    uint32_t                     ops_run    = 0u;
    uint64_t                     next_va    = 0x2000000000ull;
    std::map<uint64_t, uint64_t> holds;  // address -> matrix unpacked there

    ::ge::HbmAlloc alloc_hbm(uint64_t bytes, std::string*) {
        ::ge::HbmAlloc a{};
        if (bytes == 0u || bytes > free_bytes) return a;
        free_bytes -= bytes;
        ++blocks;
        a.dev_va = next_va;
        a.bytes  = bytes;
        next_va += bytes;
        return a;
    }
    void free_hbm(::ge::HbmAlloc& a) {
        free_bytes += a.bytes;
        --blocks;
        a = ::ge::HbmAlloc{};
    }
    bool wait_chain(std::string*, double) { return ++waits, true; }
    void run(const ::ge::TpcLaunchParams& p) {
        holds[dsv::tpc_tensor_va(p.tensors[1])] = weights_of(dsv::tpc_tensor_va(p.tensors[0]));
        ++ops_run;
    }
    bool launch_temp_chain_sync(const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions&, std::string*,
                                double) {
        const bool ok = ++chains != fail_chain;
        for (const ::ge::ChainOpSpec& op : ops) {
            if (ok) run(op.tpc);
            else holds[dsv::tpc_tensor_va(op.tpc.tensors[1])] = 0u;  // a broken copy leaves junk
        }
        return ok;
    }
};

// ---- The model: every matrix has an address of its own in the pack and is unpacked to one of a few staging slots ----

uint64_t pack_va(uint32_t layer, uint32_t matrix) { return 0x100000000ull + (uint64_t(layer) * 4096u + matrix) * 0x1000ull; }
uint64_t staging_va(uint32_t matrix) { return 0x1000000000ull + uint64_t(matrix % 4u) * 0x100000ull; }

std::vector<::ge::TpcLaunchParams> unpack_launch(uint32_t layer, uint32_t matrix) {
    ::ge::TpcLaunchParams p{};
    p.tensors.push_back(tensor_at(pack_va(layer, matrix)));
    p.tensors.push_back(tensor_at(staging_va(matrix)));
    return {p};
}

ex::CompactMoePlanIndex make_plan(uint32_t layers = kLayers) {
    ex::CompactMoePlanIndex pi;
    pi.use_fp8 = true;
    pi.n_local = kLocal;
    for (uint32_t l = 0u; l < layers; ++l) {
        ex::CompactMoeLayerPlan& lp = pi.layers[static_cast<int32_t>(l)];
        lp.layer_idx                = static_cast<int32_t>(l);
        lp.n_local                  = kLocal;
        for (uint32_t m = 0u; m < 2u * kLocal; ++m) {
            lp.up_bank_vas.push_back(staging_va(m));
            lp.up_expands.push_back(unpack_launch(l, m));
        }
        for (uint32_t e = 0u; e < kLocal; ++e) {
            lp.down_bank_vas.push_back(staging_va(2u * kLocal + e));
            lp.down_expands.push_back(unpack_launch(l, 2u * kLocal + e));
        }
    }
    return pi;
}

// ---- Routing: layer `l` draws its experts with p ~ 1 / rank^a, `a` rising with the layer; the last 4 layers get none ----

constexpr uint32_t kIdleLayers = 4u;

double steepness(uint32_t layer) { return 0.2 + 1.8 * double(layer) / double(kLayers - kIdleLayers - 1u); }

struct Traffic {
    std::mt19937                       rng{20261229u};
    std::vector<std::vector<uint32_t>> order;  // [layer]: experts, busiest first

    Traffic() : order(kLayers) {
        for (std::vector<uint32_t>& o : order) {
            for (uint32_t e = 0u; e < kLocal; ++e) o.push_back(e);
            shuffle(o);
        }
    }
    void shuffle(std::vector<uint32_t>& v) {
        for (size_t i = v.size(); i > 1u; --i) std::swap(v[i - 1u], v[rng() % i]);
    }
    std::vector<uint32_t> counts(uint32_t layer, uint32_t picks) {
        std::vector<uint32_t> out(kLocal, 0u);
        if (layer >= kLayers - kIdleLayers) return out;
        std::vector<double> sum(kLocal, 0.0);
        for (uint32_t r = 0u; r < kLocal; ++r) sum[r] = (r > 0u ? sum[r - 1u] : 0.0) + std::pow(r + 1.0, -steepness(layer));
        for (uint32_t i = 0u; i < picks; ++i) {
            const double at = double(rng()) / 4294967296.0 * sum.back();
            const size_t r  = size_t(std::upper_bound(sum.begin(), sum.end(), at) - sum.begin());
            ++out[order[layer][std::min<size_t>(r, kLocal - 1u)]];
        }
        return out;
    }
};

// ---- Invariants of the cache's tables ----

// Both tables agree, no slot is given twice, none is empty after a good refresh, 0 to 6 a layer.
std::string table_fault(const ex::HotExpertFp8Cache& set, bool empties_ok = false) {
    std::map<uint64_t, uint32_t> seen;
    uint32_t                     slots = 0u;
    for (uint32_t l = 0u; l < kLayers; ++l) {
        const ex::HotFp8LayerState* st = set.layer_state(static_cast<int32_t>(l));
        if (st == nullptr) return "layer " + std::to_string(l) + " has no state";
        if (st->slots.size() > ex::kHotSkewMaxPerLayer) return "layer " + std::to_string(l) + " is over the cap";
        slots += static_cast<uint32_t>(st->slots.size());
        for (size_t s = 0u; s < st->slots.size(); ++s) {
            const ex::HotFp8ExpertSlot& sl = st->slots[s];
            if (++seen[sl.w1_va] != 1u) return "a slot is held twice";
            if (sl.w1_va < set.slab_va() || sl.w1_va + kSlot > set.slab_va() + set.slab_bytes()) return "a slot is outside the slab";
            if ((sl.w1_va - set.slab_va()) % kSlot != 0u || sl.w3_va != sl.w1_va + kSlot / 3u || sl.w2_va != sl.w1_va + 2u * (kSlot / 3u)) {
                return "a slot's matrices are misplaced";
            }
            if (sl.local_e < 0 && !empties_ok) return "a slot of a layer is empty";
            if (sl.local_e >= 0 && st->slot_of_expert[size_t(sl.local_e)] != int16_t(s)) return "slot and expert disagree";
        }
        for (uint32_t e = 0u; e < kLocal; ++e) {
            const int16_t s = st->slot_of_expert[e];
            if (s >= 0 && (size_t(s) >= st->slots.size() || st->slots[size_t(s)].local_e != int32_t(e))) return "expert and slot disagree";
        }
    }
    return slots <= set.total_slots() ? "" : "more slots held than placed";
}

struct ReadCount {
    uint64_t active = 0u, hot = 0u, wrong = 0u, gate = 0u;
};

// One layer of a step as the loop reads it: every routed expert's matrices from its slot, or unpacked anew.
void read_layer(FakeCard& card, const ex::HotExpertFp8Cache& set, const ex::CompactMoePlanIndex& pi, uint32_t l,
                const std::vector<uint32_t>& counts, ReadCount& n) {
    uint32_t total = 0u, hits = 0u;
    for (uint32_t c : counts) total += c;
    const ex::CompactMoeLayerPlan& lp = pi.layers.at(static_cast<int32_t>(l));
    for (uint32_t e = 0u; e < kLocal; ++e) {
        if (counts[e] == 0u) continue;
        ++n.active;
        ex::HotFp8ExpertSlot sl{};
        if (!set.lookup_slot(static_cast<int32_t>(l), e, sl)) continue;
        ++hits;
        const uint64_t hot[3]  = {card.holds[sl.w1_va], card.holds[sl.w3_va], card.holds[sl.w2_va]};
        const uint32_t part[3] = {2u * e, 2u * e + 1u, 2u * kLocal + e};
        for (uint32_t i = 0u; i < 3u; ++i) {
            card.run(i < 2u ? lp.up_expands[part[i]][0] : lp.down_expands[e][0]);  // the uncached path
            n.wrong += card.holds[staging_va(part[i])] != hot[i] ? 1u : 0u;
        }
    }
    n.hot += hits;
    const bool gate = set.layer_hot_eligible(static_cast<int32_t>(l), kLocal, counts.data(), total);
    n.gate += gate != (hits > 0u) ? 1u : 0u;  // on with a hit, off without one
}

ReadCount serve(FakeCard& card, ex::HotExpertFp8Cache& set, const ex::CompactMoePlanIndex& pi, Traffic& traffic,
                uint32_t steps, uint32_t picks) {
    ReadCount   n;
    std::string err;
    for (uint32_t s = 0u; s < steps; ++s) {
        check(set.refresh_if_due(card, pi, 1u, &err), "the refresh of step " + std::to_string(s));
        for (uint32_t l = 0u; l < kLayers; ++l) {
            const std::vector<uint32_t> c = traffic.counts(l, picks);
            set.record_layer_counts(static_cast<int32_t>(l), c.data(), kLocal);
            read_layer(card, set, pi, l, c, n);
        }
        set.on_step_complete();
        const std::string fault = table_fault(set);
        check(fault.empty(), "step " + std::to_string(s) + ": " + fault);
    }
    return n;
}

// ---- Parts ----

std::string spread(const ex::HotExpertFp8Cache& set) {
    std::vector<ex::HotFp8LayerState> layers;
    for (uint32_t l = 0u; l < kLayers; ++l) layers.push_back(*set.layer_state(static_cast<int32_t>(l)));
    return ex::hot_skew_spread(layers);
}

ex::HotSkewLayer view(const std::vector<uint64_t>& score, const std::vector<int16_t>& slot) {
    return ex::HotSkewLayer{score.data(), nullptr, slot.data()};
}

void test_choice() {
    const std::vector<int16_t> none(8u, int16_t(-1));
    std::vector<uint64_t>      a(8u, 100u), b(8u, 0u);
    b[3] = 5u;
    auto moves = ex::hot_skew_moves({view(a, none), view(b, none)}, 8u, 12u, 12u);
    check(moves.size() == 7u, "the cap holds a busy layer at 6, the other gets its one routed expert");
    check(moves.back().to.layer == 1u && moves.back().to.expert == 3u && !moves.back().evicts, "coldest last, into a free slot");

    // One slot, held by (0, 0) at 100: 124 stays out, 125 (1.25 times) takes it across layers.
    std::vector<int16_t> held(8u, int16_t(-1));
    held[0] = 0;
    a.assign(8u, 0u), a[0] = 100u;
    b[3] = 124u;
    check(ex::hot_skew_moves({view(a, held), view(b, none)}, 8u, 1u, 0u).empty(), "under 1.25 times nothing moves");
    b[3]  = 125u;
    moves = ex::hot_skew_moves({view(a, held), view(b, none)}, 8u, 1u, 0u);
    check(moves.size() == 1u && moves[0].evicts && moves[0].from.layer == 0u && moves[0].to.layer == 1u, "at 1.25 times the slot changes layer");

    // A layer at the cap swaps inside itself though another layer holds a colder expert.
    std::vector<uint64_t> full(8u, 10u), cold(8u, 0u);
    std::vector<int16_t>  full_held{0, 1, 2, 3, 4, 5, -1, -1}, cold_held(8u, int16_t(-1));
    full[7]      = 100u;
    cold[0]      = 1u;
    cold_held[0] = 0;
    moves        = ex::hot_skew_moves({view(full, full_held), view(cold, cold_held)}, 8u, 7u, 0u);
    check(moves.size() == 1u && moves[0].from.layer == 0u && moves[0].to.expert == 7u, "a layer at the cap gives up its own coldest");
    check(ex::hot_skew_moves({}, 8u, 4u, 4u).empty() && ex::hot_skew_moves({view(full, none)}, 0u, 4u, 4u).empty() &&
              ex::hot_skew_moves({view(full, none)}, 8u, 0u, 0u).empty() && ex::hot_skew_moves({ex::HotSkewLayer{}}, 8u, 4u, 4u).empty(),
          "nothing to choose from: no moves, no reads");
}

// Slots a layer gets, and the active experts they would serve, over `steps` of the same traffic: skewed, and even slots.
struct Packed {
    std::vector<uint32_t> k;
    double                skewed = 0.0, even = 0.0;
    uint32_t              better_left_out = 0u;  // experts without a slot that beat one with a slot they could have had
};

// For every expert without a slot: a full layer could only trade inside itself, any other layer with the whole card.
uint32_t better_left_out(const std::vector<std::vector<uint64_t>>& score, const std::vector<ex::HotSkewMove>& given,
                         const std::vector<uint32_t>& k) {
    std::vector<std::vector<uint8_t>> has(kLayers, std::vector<uint8_t>(kLocal, 0u));
    std::vector<uint64_t>             least(kLayers, UINT64_MAX);
    uint64_t                          least_all = UINT64_MAX;
    for (const ex::HotSkewMove& m : given) {
        has[m.to.layer][m.to.expert] = 1u;
        least[m.to.layer]            = std::min(least[m.to.layer], m.to.score);
        least_all                    = std::min(least_all, m.to.score);
    }
    uint32_t n = 0u;
    for (uint32_t l = 0u; l < kLayers; ++l) {
        const uint64_t bar = k[l] >= ex::kHotSkewMaxPerLayer ? least[l] : least_all;
        for (uint32_t e = 0u; e < kLocal; ++e) n += has[l][e] == 0u && score[l][e] > bar ? 1u : 0u;
    }
    return n;
}

Packed pack(uint32_t slots) {
    Traffic                            traffic;
    std::vector<std::vector<uint64_t>> score(kLayers, std::vector<uint64_t>(kLocal, 0u));
    for (uint32_t s = 0u; s < 64u; ++s) {
        for (uint32_t l = 0u; l < kLayers; ++l) ex::add_hot_presence(score[l].data(), traffic.counts(l, 48u).data(), kLocal);
    }
    const std::vector<int16_t>    none(kLocal, int16_t(-1));
    std::vector<ex::HotSkewLayer> views;
    for (const auto& s : score) views.push_back(view(s, none));
    Packed   p{std::vector<uint32_t>(kLayers, 0u)};
    uint64_t all = 0u, got = 0u, even = 0u;
    const std::vector<ex::HotSkewMove> given = ex::hot_skew_moves(views, kLocal, slots, slots);
    for (const ex::HotSkewMove& m : given) ++p.k[m.to.layer], got += m.to.score;
    p.better_left_out = better_left_out(score, given, p.k);
    for (auto s : score) {
        std::sort(s.rbegin(), s.rend());
        for (uint32_t e = 0u; e < kLocal; ++e) all += s[e], even += e < slots / kLayers ? s[e] : 0u;
    }
    p.skewed = 100.0 * double(got) / double(all);
    p.even   = 100.0 * double(even) / double(all);
    return p;
}

void test_packing() {
    struct Budget {
        uint32_t mib, slots;
    };
    for (const Budget b : {Budget{1350u, 40u}, Budget{3584u, 106u}, Budget{4096u, 121u}, Budget{4400u, 130u}}) {
        const uint32_t slots = ex::hot_skew_most_slots(b.mib, kSlot, kLayers, kLocal);
        const std::string at = std::to_string(b.mib) + " MiB: ";
        check(slots == b.slots && slots * kSlot <= b.mib * kMiB && (slots + 1u) * kSlot > b.mib * kMiB, at + std::to_string(slots) + " slots");
        const Packed p = pack(slots);
        uint32_t     sum = 0u, low = 0u, high = 0u, most = 0u;
        std::string  text;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            sum += p.k[l], most = std::max(most, p.k[l]);
            text += (l > 0u ? "," : "") + std::to_string(p.k[l]);
            if (l < 12u) low += p.k[l];
            if (l >= kLayers - kIdleLayers - 12u && l < kLayers - kIdleLayers) high += p.k[l];
            if (l >= kLayers - kIdleLayers) check(p.k[l] == 0u, at + "a layer without hits holds a slot");
        }
        check(sum == slots && most <= 6u, at + "every slot is used, at most 6 a layer");
        check(p.better_left_out == 0u, at + "no expert without a slot is busier than one with a slot");
        check(high > low, at + "steep layers hold more: " + std::to_string(high) + " against " + std::to_string(low));
        check(p.skewed > p.even, at + "skewed slots serve more than even ones");
        std::printf("packing %u MiB: %u experts, %.2f MiB, a layer [%s], active experts served %.1f%% (even %u a layer: %.1f%%)\n",
                    b.mib, slots, double(slots * kSlot) / double(kMiB), text.c_str(), p.skewed, slots / kLayers, p.even);
    }
    check(ex::hot_skew_most_slots(ex::kHotExpertFp8BudgetAuto, kSlot, kLayers, kLocal) == 240u, "auto: 6 in every layer");
    check(ex::hot_skew_most_slots(33u, kSlot, kLayers, kLocal) == 0u && ex::hot_skew_most_slots(4096u, 0u, kLayers, kLocal) == 0u,
          "a budget under one slot, or no slot size: none");
}

void test_reserve() {
    uint32_t placed = 0u, refused = 0u;
    for (const char* text : {"1792", "2304", "3072", "3712", "4096"}) {
        for (uint64_t held : {4680u * kMiB, 7629u * kMiB}) {  // below the chat floor, and past it
            hb::Card    c = hb::card(dsv::core_kv::layout(4u), dsv::core_kv::shape(), 8u, held);
            std::string why;
            check(hb::scratch_from(text, c.scratch, why) && c.free_floor == hb::kSkewFreeFloor, std::string("the scratch as given: ") + text);
            const uint64_t keep = hb::chat_owed(c) + c.scratch + hb::kSkewFreeFloor;
            check(hb::guard(c) == keep && ex::hot_skew_reserve_bytes(true, hb::guard(c)) == keep, "owed, scratch and floor add up");
            for (uint64_t free = 0u; free <= 14336u * kMiB; free += 61u * kMiB) {
                FakeCard       card;
                ::ge::HbmAlloc slab{};
                card.free_bytes       = free;
                const uint32_t slots  = ex::hot_skew_place(card, keep, kSlot, 240u, slab, why);
                const uint64_t expect = free > keep ? std::min<uint64_t>((free - keep) / kSlot, 240u) : 0u;
                const bool     fits   = slots == expect && slab.valid() == (slots > 0u) && card.blocks == (slots > 0u ? 1u : 0u);
                check(fits, "slots placed, nothing else held");
                check(slots == 0u || card.free_bytes >= keep, "the reserve is still free beside the slots");
                // The start then takes the chat memory owed and all of its scratch.
                check(slots == 0u || card.free_bytes - hb::chat_owed(c) - c.scratch >= hb::kSkewFreeFloor, "2.2 GiB free after the start");
                check(slots > 0u || (card.free_bytes == free && !why.empty()), "a refusal takes nothing and says why");
                ++(slots > 0u ? placed : refused);
                why.clear();
            }
        }
    }
    check(hb::kSkewFreeFloor * 10u >= 22u * 1024u * kMiB, "the floor is 2.2 GiB or more");
    check(ex::hot_skew_reserve_bytes(true, 0u) == (4096u + 2253u) * kMiB && ex::hot_skew_reserve_bytes(false, 0u) == (3584u + 2253u) * kMiB &&
              ex::hot_skew_reserve_bytes(true, 1u) == hb::kSkewFreeFloor,
          "no chat guard: the even reserve plus the floor; never under the floor");
    std::printf("reserve: %u placements, %u refusals\n", placed, refused);
}

void test_serve() {
    FakeCard card;
    card.free_bytes = (4096u + 2253u + 4096u) * kMiB;
    const ex::CompactMoePlanIndex pi = make_plan();
    ex::HotExpertFp8Cache         set;
    std::string                   err;
    check(set.ensure_skewed(card, pi, kHidden, kInter, 0u, 1u, 4096u, &err) && set.active() && set.skewed(), "placed: " + err);
    check(set.total_slots() == 121u && set.slab_bytes() == 121u * kSlot && set.populated_slots() == 0u, "121 empty slots at 4 GiB");
    check(set.slot_missing().empty() && set.want_hot_fp8_for_tight_m(kLocal), "the loop's gates see the set");

    Traffic   traffic;
    ReadCount n = serve(card, set, pi, traffic, 200u, 48u);
    check(set.populated_slots() == 121u, "every slot in use");
    for (std::vector<uint32_t>& o : traffic.order) traffic.shuffle(o);  // other experts get busy: slots must follow
    const ReadCount moved = serve(card, set, pi, traffic, 200u, 48u);
    n.active += moved.active, n.hot += moved.hot, n.wrong += moved.wrong, n.gate += moved.gate;
    check(n.hot > 1000u && n.wrong == 0u, "every hot matrix is the uncached unpack's: " + std::to_string(n.wrong) + " are not");
    check(n.gate == 0u, "a layer takes the hot path exactly when it has a hit");
    check(card.waits > 0u && set.refill_stats().failures == 0u, "the card is drained before slots are written");
    for (uint32_t l = kLayers - kIdleLayers; l < kLayers; ++l) check(set.layer_k_slots(int32_t(l)) == 0u, "an idle layer holds none");
    std::printf("serve: 400 steps, %llu active experts, %llu hot (%.1f%%), %llu matrix mismatches, %llu gate mismatches, layers by slots %s\n",
                static_cast<unsigned long long>(n.active), static_cast<unsigned long long>(n.hot), 100.0 * double(n.hot) / double(n.active),
                static_cast<unsigned long long>(n.wrong), static_cast<unsigned long long>(n.gate), spread(set).c_str());
}

void test_failure() {
    const ex::CompactMoePlanIndex pi = make_plan();
    for (uint32_t fail = 1u; fail <= 14u; ++fail) {
        FakeCard card;
        card.free_bytes = 12288u * kMiB;
        ex::HotExpertFp8Cache set;
        std::string           err;
        Traffic               traffic;
        check(set.ensure_skewed(card, pi, kHidden, kInter, 1u, 1u, 4096u, &err), "placed");
        card.fail_chain = fail;
        bool failed     = false;
        ReadCount n;
        for (uint32_t s = 0u; s < 40u; ++s) {
            const bool ok = set.refresh_if_due(card, pi, 1u, &err);
            failed        = failed || !ok;
            const std::string fault = table_fault(set, failed);  // its slots stay empty until the next refresh
            check(fault.empty(), "chain " + std::to_string(fail) + ": " + fault);
            for (uint32_t l = 0u; l < kLayers; ++l) {
                const std::vector<uint32_t> c = traffic.counts(l, 48u);
                set.record_layer_counts(static_cast<int32_t>(l), c.data(), kLocal);
                read_layer(card, set, pi, l, c, n);
            }
            set.on_step_complete();
        }
        check(failed && set.refill_stats().failures == 1u, "the failed chain " + std::to_string(fail) + " is said once");
        check(n.wrong == 0u && n.gate == 0u, "no step reads a slot whose copy failed");
        check(set.populated_slots() == 121u && table_fault(set).empty(),
              "the slots it left empty are filled again: " + std::to_string(set.populated_slots()) + " " + table_fault(set));
    }
}

void test_list() {
    ex::HolderState state = ex::HolderState::kOff;
    std::string     why;
    const auto      table = ex::shared_holder_table(kLayers, 4u * kLocal, 4u, state, why);
    check(table != nullptr, "the list loads: " + why);
    if (table == nullptr) return;
    const ex::CompactMoePlanIndex pi = make_plan();
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        FakeCard card;
        card.free_bytes = 12288u * kMiB;
        ex::HotExpertFp8Cache set;
        std::string           err;
        check(set.ensure_skewed(card, pi, kHidden, kInter, rank, 4u, 4096u, &err), "placed");
        const uint64_t start = set.populated_slots();
        uint32_t       named = 0u, strange = 0u;
        for (const ex::HolderEntry& e : table->list.entries) named += e.expert % 4u == rank ? 1u : 0u;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            for (const ex::HotFp8ExpertSlot& sl : set.layer_state(int32_t(l))->slots) {
                const auto in_list = [&](const ex::HolderEntry& e) { return e.layer == l && e.expert == uint32_t(sl.local_e) * 4u + rank; };
                strange += std::any_of(table->list.entries.begin(), table->list.entries.end(), in_list) ? 0u : 1u;
            }
        }
        check(strange == 0u && set.populated_slots() > 90u && set.populated_slots() <= std::min(121u, named),
              "warm-up 0: the slots start with the list's experts of this card, " + std::to_string(set.populated_slots()) + " of " + std::to_string(named));
        Traffic         traffic;
        const ReadCount n = serve(card, set, pi, traffic, 64u, 48u);
        check(n.wrong == 0u && n.gate == 0u && set.populated_slots() == 121u, "and follow the routing from there");
        std::printf("list: card %u starts with %llu of the %u experts the list names on it\n", rank,
                    static_cast<unsigned long long>(start), named);
    }
}

// The real entry on a card that is not open gives no memory: the reason says which way it went.
std::string reason_on_closed_card(uint32_t layers, uint64_t guard) {
    ::ge::DirectScalCard          dev;
    const ex::CompactMoePlanIndex pi = make_plan(layers);
    ex::HotExpertFp8Cache         set;
    std::string                   err;
    set.set_chat_guard(guard, 1638400u);
    check(!set.ensure_initialized(dev, pi, kHidden, kInter, 0u, &err) && !set.active() && !set.skewed() && set.total_slots() == 0u, "no card, no set");
    check(set.kept_free() == (guard > 0u ? guard : 4096u * kMiB), "what later parts must keep");
    return set.slot_missing();
}

constexpr const char* kEvenReason = "insufficient HBM headroom for the chat owed plus the fixed scratch";

void test_even() {
    check(hb::skew_on(), "the switch is on");
    check(reason_on_closed_card(kLayers, 3712u * kMiB) == kEvenReason, "without the per layer choice even slots stay");
}

void test_drafter() {
    check(reason_on_closed_card(kLayers, 3712u * kMiB).find("must stay free") != std::string::npos, "on: the skewed way");
    check(reason_on_closed_card(3u, 3712u * kMiB) == kEvenReason, "the drafter's few layers keep even slots");
}

void test_off() {
    check(!hb::skew_on(), "the switch is off");
    hb::Card c = hb::card(dsv::core_kv::layout(4u), dsv::core_kv::shape(), 8u, 7629u * kMiB);
    c.scratch  = 3712u * kMiB;
    c.free     = 8069u * kMiB;  // the live start line: 7.88 GiB free, 4.25 GiB of room
    check(c.free_floor == 0u && hb::guard(c) == 3712u * kMiB, "no floor in the guard");
    check(hb::plan_line(c).find("kept free") == std::string::npos && hb::plan_line(c).find("then the fixed scratch 3.62 GiB; hot set room 4.25 GiB of 7.88 GiB free") != std::string::npos,
          "the start line as live prints it: " + hb::plan_line(c));
    check(reason_on_closed_card(kLayers, 3712u * kMiB) == kEvenReason, "even slots");
    check(reason_on_closed_card(kLayers, 0u) == "insufficient HBM headroom (<4.0 GiB free for auto backbone hot_fp8)", "even slots, no chat guard");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string what = argc == 2 ? argv[1] : "";
    if (what == "choice") test_choice(), test_drafter();
    else if (what == "packing") test_packing();
    else if (what == "reserve") test_reserve();
    else if (what == "serve") test_serve();
    else if (what == "failure") test_failure();
    else if (what == "list") test_list();
    else if (what == "even") test_even();
    else if (what == "off") test_off();
    else return std::fprintf(stderr, "usage: %s choice|packing|reserve|serve|failure|list|even|off\n", argv[0]), 2;
    std::printf("test_ds52_l16_skewed_hot_fp8 %s: %d checks, %d failures\n", what.c_str(), g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
