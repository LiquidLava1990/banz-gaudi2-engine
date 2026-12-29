// CPU unit test for the hot FP8 slot refill (HotExpertFp8Cache::refresh_all_layers): a slot leaves its old expert
// before the chain that overwrites its bytes is launched and takes the new expert only after that chain completed.
// A failed chain leaves its slots empty (the cold path serves those experts) and is counted; chains that completed
// before it stay published. No step may ever read a slot whose copy was not seen to finish.

#include "banz_dsv41_experts.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace dsv = banz::dsv41;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

constexpr uint32_t kLocal   = 16u;
constexpr uint32_t kSlots   = 8u;
constexpr uint64_t kBankVa  = 0x100000ULL;
constexpr uint64_t kSlotVa  = 0x90000000ULL;
constexpr uint64_t kMatStep = 0x1000ULL;

std::vector<::ge::TpcLaunchParams> one_launch(uint64_t va) {
    ::ge::TpcLaunchParams p{};
    ::ge::BlockTpcTensor  t{};
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32u);
    p.tensors.push_back(t);
    return {p};
}

dsv::CompactMoeLayerPlan layer_plan(int32_t lid) {
    dsv::CompactMoeLayerPlan lp{};
    lp.layer_idx = lid;
    lp.n_local   = kLocal;
    for (uint32_t i = 0u; i < 2u * kLocal; ++i) {
        lp.up_bank_vas.push_back(kBankVa + i * 0x10ULL);
        lp.up_expands.push_back(one_launch(lp.up_bank_vas.back()));
    }
    for (uint32_t e = 0u; e < kLocal; ++e) {
        lp.down_bank_vas.push_back(kBankVa + 0x8000ULL + e * 0x10ULL);
        lp.down_expands.push_back(one_launch(lp.down_bank_vas.back()));
    }
    return lp;
}

struct Rig {
    dsv::CompactMoePlanIndex           pi{};
    std::vector<dsv::HotFp8LayerState> layers;
};

Rig make_rig() {
    Rig r;
    const int32_t lids[2] = {3, 7};
    uint64_t      va      = kSlotVa;
    for (int32_t lid : lids) {
        r.pi.layers.emplace(lid, layer_plan(lid));
        dsv::HotFp8LayerState st{};
        st.layer_idx = lid;
        st.slot_of_expert.assign(kLocal, static_cast<int16_t>(-1));
        st.hit_counts.assign(kLocal, 0ULL);
        st.decode_score.assign(kLocal, 0ULL);
        st.slots.resize(kSlots);
        for (dsv::HotFp8ExpertSlot& sl : st.slots) {
            sl.w1_va = va;
            sl.w3_va = va + kMatStep;
            sl.w2_va = va + 2ULL * kMatStep;
            va += 3ULL * kMatStep;
        }
        r.layers.push_back(st);
    }
    return r;
}

// Every layer wants experts [first, first + kSlots) the most.
void want_experts(Rig& r, uint32_t first, uint64_t count) {
    for (dsv::HotFp8LayerState& st : r.layers) {
        for (uint32_t e = 0u; e < kLocal; ++e) st.hit_counts[e] = (e >= first && e < first + kSlots) ? count : 1ULL;
    }
}

// The slot and the expert tables agree both ways.
bool tables_agree(const Rig& r) {
    for (const dsv::HotFp8LayerState& st : r.layers) {
        for (uint32_t s = 0u; s < kSlots; ++s) {
            const int32_t e = st.slots[s].local_e;
            if (e >= 0 && st.slot_of_expert[static_cast<uint32_t>(e)] != static_cast<int16_t>(s)) return false;
        }
        for (uint32_t e = 0u; e < kLocal; ++e) {
            const int16_t s = st.slot_of_expert[e];
            if (s >= 0 && st.slots[static_cast<uint32_t>(s)].local_e != static_cast<int32_t>(e)) return false;
        }
    }
    return true;
}

// The slot whose bytes an op writes, as (layer index, slot), or (-1, -1).
std::pair<int32_t, int32_t> written_slot(const Rig& r, const ::ge::ChainOpSpec& op) {
    for (const ::ge::BlockTpcTensor& t : op.tpc.tensors) {
        const uint64_t va = dsv::tpc_tensor_va(t);
        for (size_t li = 0u; li < r.layers.size(); ++li) {
            for (uint32_t s = 0u; s < kSlots; ++s) {
                const dsv::HotFp8ExpertSlot& sl = r.layers[li].slots[s];
                if (va == sl.w1_va || va == sl.w3_va || va == sl.w2_va) return {int32_t(li), int32_t(s)};
            }
        }
    }
    return {-1, -1};
}

// A fake chain launcher: fails chain `fail_at` (1 based, 0 never), notes what each chain wrote and whether any
// slot it writes was mapped to an expert while its copy was in flight.
struct FakeLaunch {
    const Rig*                                   rig     = nullptr;
    uint32_t                                     fail_at = 0u;
    uint32_t                                     chains  = 0u;
    std::vector<size_t>                          sizes;
    std::vector<std::pair<int32_t, int32_t>>     failed_slots;
    bool                                         mapped_in_flight = false;

    explicit FakeLaunch(const Rig* r = nullptr, uint32_t fail = 0u) : rig(r), fail_at(fail) {}

    bool operator()(const std::vector<::ge::ChainOpSpec>& ops) {
        ++chains;
        sizes.push_back(ops.size());
        for (const ::ge::ChainOpSpec& op : ops) {
            const auto ls = written_slot(*rig, op);
            if (ls.first < 0) continue;
            if (rig->layers[size_t(ls.first)].slots[uint32_t(ls.second)].local_e >= 0) mapped_in_flight = true;
            if (chains == fail_at) failed_slots.push_back(ls);
        }
        return chains != fail_at;
    }
};

void test_all_complete() {
    Rig r = make_rig();
    want_experts(r, 0u, 100u);
    FakeLaunch launch(&r);
    const dsv::HotFp8RefillResult res =
        dsv::hot_fp8_refill_layers(r.layers, r.pi, kLocal, kSlots, true, false, launch);
    check(res.ok && res.published == 16u && res.dropped == 0u, "fill: 16 slots published");
    check(launch.chains == 2u && launch.sizes[0] == 36u && launch.sizes[1] == 12u, "fill: chains of 36 and 12 ops");
    check(!launch.mapped_in_flight, "fill: no slot is mapped while its copy runs");
    check(dsv::hot_fp8_populated(r.layers) == 16u && tables_agree(r), "fill: every slot mapped, tables agree");
    check(r.layers[0].slot_of_expert[0] >= 0 && r.layers[1].slot_of_expert[7] >= 0, "fill: the hot experts map");
}

// A full table, then a refresh that replaces every slot with chain `fail_at` failing.
Rig refresh_with_failure(uint32_t fail_at, FakeLaunch& launch, dsv::HotFp8RefillResult& res) {
    Rig r = make_rig();
    want_experts(r, 0u, 100u);
    FakeLaunch fill(&r);
    (void)dsv::hot_fp8_refill_layers(r.layers, r.pi, kLocal, kSlots, true, false, fill);
    want_experts(r, 8u, 1000u);
    launch = FakeLaunch(&r, fail_at);
    res    = dsv::hot_fp8_refill_layers(r.layers, r.pi, kLocal, kSlots, false, false, launch);
    return r;
}

// No slot written by the failed chain maps to any expert after the refresh.
bool failed_slots_empty(const Rig& r, const FakeLaunch& launch) {
    for (const auto& ls : launch.failed_slots) {
        const dsv::HotFp8LayerState& st = r.layers[size_t(ls.first)];
        if (st.slots[uint32_t(ls.second)].local_e >= 0) return false;
        for (int16_t s : st.slot_of_expert) {
            if (s == static_cast<int16_t>(ls.second)) return false;
        }
    }
    return !launch.failed_slots.empty();
}

void test_first_chain_fails() {
    FakeLaunch launch;
    dsv::HotFp8RefillResult res;
    const Rig r = refresh_with_failure(1u, launch, res);
    check(!res.ok && res.published == 0u && res.dropped == 12u, "first chain fails: 12 dropped, none published");
    check(launch.chains == 1u, "first chain fails: nothing launched after it");
    check(failed_slots_empty(r, launch), "first chain fails: its slots map to no expert (old or new)");
    check(dsv::hot_fp8_populated(r.layers) == 4u && tables_agree(r), "first chain fails: 4 untouched slots kept");
    check(r.layers[1].slot_of_expert[4] >= 0 && r.layers[1].slot_of_expert[12] < 0,
          "first chain fails: an untouched slot keeps its old expert, no new expert maps");
    check(!launch.mapped_in_flight, "first chain fails: no slot mapped while its copy runs");
}

void test_second_chain_fails() {
    FakeLaunch launch;
    dsv::HotFp8RefillResult res;
    const Rig r = refresh_with_failure(2u, launch, res);
    check(!res.ok && res.published == 12u && res.dropped == 4u, "second chain fails: 12 published, 4 dropped");
    check(failed_slots_empty(r, launch), "second chain fails: its slots map to no expert");
    check(dsv::hot_fp8_populated(r.layers) == 12u && tables_agree(r), "second chain fails: 12 slots, tables agree");
    check(r.layers[0].slot_of_expert[8] >= 0 && r.layers[0].slot_of_expert[0] < 0,
          "second chain fails: the completed chain's new experts map");
}

void test_failures_counted() {
    dsv::HotFp8RefillStats stats;
    dsv::HotFp8RefillResult bad;
    bad.ok      = false;
    bad.dropped = 4u;
    stats.note(bad);
    stats.note(dsv::HotFp8RefillResult{});
    stats.note(bad);
    check(stats.failures == 2u && stats.dropped_slots == 8u, "failed refreshes and dropped slots are counted");
}

void test_scores() {
    Rig r = make_rig();
    dsv::HotFp8LayerState& st = r.layers[0];
    check(dsv::hot_fp8_scores(st, false) == st.hit_counts.data(), "token counts unless decode");
    check(dsv::hot_fp8_scores(st, true) == st.decode_score.data(), "presence under decode");
    st.decode_score.clear();
    check(dsv::hot_fp8_scores(st, true) == st.hit_counts.data(), "token counts when presence is missing");
}

}  // namespace

int main() {
    test_all_complete();
    test_first_chain_fails();
    test_second_chain_fails();
    test_failures_counted();
    test_scores();
    std::printf("test_dsv41_cm_hot_publish: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
