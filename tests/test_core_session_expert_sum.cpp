// SPDX-License-Identifier: Apache-2.0
// The experts' sum of a step (banz/core/session/expert_sum_hooks.hpp, deferred_sums.hpp) and a part that takes over
// whole layers (layer_hooks.hpp) on a made up model: layers 1 and 2 have experts ("pick", "blend"), a shared expert
// ("up", "down") and two sums a layer ("mix_sum", "sum"), each with a reader right behind it.
#include "core_expert_sum_fakes.hpp"
#include "core_session_toy.hpp"

#include <algorithm>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

// The made up model's names for the switches of the logits read (the step hooks share its header).
inline const banz::core::LogitsReadSwitches& banz::core::logits_read_switches() noexcept {
    static const LogitsReadSwitches k{"TOY_PIPE", "TOY_CHUNK", "TOY_TEAM"};
    return k;
}

namespace fk = expert_sum_fakes;
namespace cs = banz::core::session;
using toy::check;

namespace {

constexpr cs::ExpertOps    kOps{"pick", "blend", "up", "sum"};
constexpr cs::DeferredLane kMix{"mix_sum", {"mix_read", "mix_read_too"}};

struct Readers {
    struct Form { uint64_t key = 0u; };
    Form form(const fk::Rec&, size_t lane, const fk::Parts&) const { return {lane == 0u ? 1u : 2u}; }
    const ::ge::TpcLaunchParams* whole(const Form&) const { return nullptr; }
    void aim(const fk::Rec&, size_t lane, const fk::Parts& parts, const Form&, ::ge::TpcLaunchParams& tp) const {
        fk::ev("aim", lane, parts.active, parts.rank_va[0], tp.tensors.size());
        if (parts.active) cs::add_rank_parts(tp, tp.tensors[1], parts);
        fk::ev("aimed", tp.tensors.size(), banz::core::chain::tpc_tensor_va(tp.tensors.back()));
    }
};

uint64_t count(const std::string& what) {
    return static_cast<uint64_t>(std::count_if(fk::events().begin(), fk::events().end(),
                                               [&](const std::string& s) { return s.rfind(what, 0u) == 0u; }));
}
size_t first(const std::string& what) {
    const auto it = std::find_if(fk::events().begin(), fk::events().end(),
                                 [&](const std::string& s) { return s.rfind(what, 0u) == 0u; });
    return static_cast<size_t>(it - fk::events().begin());
}
std::string num(uint64_t v) { return std::to_string(v); }

struct Bench {
    using Rank = fk::RankOf<fk::Token, fk::Parts>;
    using Step = cs::ExpertSumStep<Rank, fk::Driver, fk::Token, fk::Parts>;
    fk::Driver                 d;
    fk::Driver*                plan = &d;  // the plan a step runs
    Rank                       r;
    cs::ExpertSumFacts         f;
    const ::ge::TpcKernelSlot* halver = nullptr;
    bool                       moved = false, split = false, by_route = false;
    std::string                lost;  // a sum of layer 1 that never comes to its record
    bool                       ok = false, chain_done = false, mesh_done = false;
    std::string                err;

    Bench() {
        const size_t bytes = size_t(fk::knobs().rows) * fk::knobs().hidden * 4u;
        for (int32_t l = 0; l < 3; ++l) {
            d.add(l, "mix_sum", bytes / 2u, ::ge::kTpcDtBf16), d.add(l, "mix_read");
            if (l != 0) for (const char* op : {"pick", "blend"}) d.add(l, op);
            d.add(l, "up"), d.add(l, "down"), d.add(l, "sum", bytes), d.add(l, "sum_read");
        }
        f.chain_min = 1u << 20u;
        f.by_wire = f.early = f.chain_async = true;
        r.set();
    }
    uint64_t sum_va(uint32_t layer) const { return fk::kArena + (layer * 2u + 2u) * 0x100000u; }
    void step() {
        fk::events().clear();
        err.clear();
        banz::LiveStepBuffers b;
        b.tpc_params_cb = [](const fk::Rec& rec, ::ge::TpcLaunchParams& p, std::string* e) { return fk::bind(rec, p, 6u, e); };
        b.op_hooks.skip = [this](const fk::Rec& rec) { return rec.op_name == lost && rec.layer_idx == 1; };
        cs::CollectiveCb cb = [](const fk::Rec& rec, uint64_t, std::string*) { return fk::ev("inner", rec.layer_idx), true; };
        banz::StepOpHooks saved;
        bool              wrapped = false;
        Step              s(r, *plan, fk::kArena, kOps, f, kMix, "sum_read");
        s.halver = halver;
        s.halve(cb);
        const std::array<uint8_t, 128> none{};
        s.sum_undrained(b, none, none, saved, wrapped);
        s.start_early(b, cb, moved, split, by_route, saved, wrapped);
        s.leave_to_readers(b, cb, Readers{}, saved, wrapped);
        ok         = fk::walk(*plan, b, cb, &err);
        chain_done = s.end_chain_sum(), mesh_done = s.end_mesh_sum();
        cs::put_hooks_back(b, saved, wrapped);
        check(b.op_hooks.skip && !b.op_hooks.after && !b.op_hooks.replace_pred, "the buffers have their own hooks again");
    }
};

void test_on_the_mesh() {
    fk::knobs() = {};
    Bench b;
    b.step();
    const std::string n = num(8u * 256u);
    check(b.ok && count("mesh.kick32 0 " + num(b.sum_va(1)) + " " + num(b.sum_va(1)) + " " + n) == 1u && count("mesh.kick32") == 2u &&
              count("mesh.finish32") == 2u, "the sums of both expert layers start early");
    check(first("blend 1 0 1") < first("mesh.kick32") && first("mesh.kick32") < first("up 1") && first("down 1") < first("mesh.finish32"),
          "behind the experts, while the shared expert runs");
    check(count("inner") == 4u, "layer 0 has no experts: its sum and every other stay with the step's collective");
    b.moved = true;
    b.step();
    check(b.ok && count("mesh.kick") == 0u && count("inner") == 6u, "nothing to overlap with: no early sum");
    b.moved       = false;
    b.f.early_min = 8u * 256u * 4u + 1u;
    b.r.expert_sum_plans.clear();
    b.step();
    check(b.ok && count("mesh.kick") == 0u, "a sum under the least size stays");
    fk::knobs().fp32_hook = false;
    b.f.early_min         = 0u;
    b.step();
    check(b.ok && count("mesh.kick") == 0u, "no FP32 sum kernel: none starts");
}

void test_half_the_bytes() {
    fk::knobs() = {};
    Bench b;
    static uint32_t said = 0u;
    b.halver       = b.d.reg.find("k_blend");
    b.f.say_halved = [](uint32_t rows, uint32_t hidden, size_t elems, bool early) { said += rows == 8u && hidden == 256u && elems == 2048u && early; };
    b.step();
    check(b.ok && count("cast.run") == 6u && count("mesh.kick16") == 2u && count("mesh.finish16") == 2u, "cast, sum, cast back in each layer");
    check(count("chain.sum16") == 1u && count("inner") == 3u, "the layer without experts halves its sum at its record");
    check(said == 0u && b.r.sum_cast.logged_active, "said once, by the first sum, which stood in its place");
    fk::trouble() = {2u, 0u};
    b.step();
    fk::trouble() = {};
    check(!b.ok && b.err == "made to fail: cast" && count("reduce.abort") == 1u, "a failed cast frees the other ranks");
}

void test_in_the_chain() {
    fk::knobs() = {};
    Bench b;
    b.f.chain_min = 0u, b.split = true;
    b.step();
    const std::string bytes = num(8u * 256u * 4u);
    check(b.ok && count("mesh.kick") == 0u && count("chain.kick " + num(b.sum_va(1)) + " " + num(b.sum_va(1)) + " " + bytes + " 1 0") == 1u &&
              count("chain.finish 0 0") == 2u, "the chain exchange takes them from its least size on");
    check(first("blend 1 0 0 1") < first("chain.kick") && first("chain.kick") < first("up 1"), "behind the experts, with no drain");
    check(count("sum 0 0 0 0 0 0 0 1") == 1u, "no sum it takes needs a drain");
    b.by_route             = true;
    fk::knobs().second_hop = true;
    b.step();
    check(b.ok && first("pick 1 0 0 1") < first("chain.kick") && first("chain.kick") < first("blend 1"), "or behind the route");
    check(count("chain.hop2 1") == 2u && first("up 1 0 0 1") < first("chain.hop2") && first("chain.hop2") < first("down 1"),
          "the second hop goes out behind the shared expert's first op");
    b.f.step_times = true;
    b.step();
    check(b.ok && count("chain.kick") == 0u && count("inner") == 6u, "a timed step overlaps nothing");
}

void test_readers_add() {
    fk::knobs()       = {};
    fk::knobs().fused = true;
    Bench b;
    b.f.chain_min = 0u;
    b.step();
    check(b.ok && count("inner") == 0u && count("chain.sum16d") == 3u && count("chain.sum32d") == 3u, "every sum ends at the wire");
    check(count("mix_read 1 0 0 0 1 1 0") == 1u && count("sum_read 1 0 0 0 1 1 0") == 1u, "its reader runs in a launch of its own");
    check(count("aim 1 1 " + num(b.sum_va(2)) + " 6") == 1u && count("aimed 9") == 6u, "which reads the parts of all four ranks");
    check(count("prepare_chain") == 6u && count("launch_chain") == 6u, "six readers, six chains");
    b.step();
    b.step();
    b.step();
    check(b.ok && count("prepare_chain") == 0u && count("launch_chain") == 6u, "the chains are kept for each bank");
    fk::knobs().epoch = 8u;
    b.step();
    check(b.ok && count("free_chain") > 0u && count("prepare_chain") == 6u, "new kernels: every chain is built anew");
    fk::knobs().staged = false;
    b.step();
    check(b.ok && count("chain.sum32d") == 3u && count("chain.sum32d " + num(b.sum_va(2)) + " " + num(b.sum_va(2)) + " 2048 0") == 1u,
          "the plan's last sum waits for its own sends unless they come from a copy");
    b.split = true;
    b.step();
    check(b.ok && count("chain.kick") == 2u && count("chain.finish 1 1") == 1u && count("chain.sum32d") == 1u, "early and at the wire");
    b.d.reg.slots.erase("k_sum_read");
    fk::knobs().epoch = 9u;
    b.step();
    check(!b.ok && b.err == "direct_rx: missing loaded kernel slot for k_sum_read", "a missing kernel is named: " + b.err);
}

// Two plans of one rank on one arena, as two row buckets are, at addresses that differ by one layer's bit of a kept
// chain's key: a reader must never launch the chain built for the other plan, whatever the banks and the addresses.
void test_readers_of_two_plans() {
    fk::knobs()       = {};
    fk::knobs().fused = true;
    constexpr size_t kLayerBit = 1u << 16u;
    static_assert(sizeof(fk::Driver) < kLayerBit);
    Bench b;
    b.f.chain_min = 0u;
    void* const room = std::aligned_alloc(2u * kLayerBit, 2u * kLayerBit);
    fk::Driver* plans[2];
    for (size_t i = 0u; i < 2u; ++i) plans[i] = new (static_cast<char*>(room) + i * kLayerBit) fk::Driver(b.d);
    uint64_t built = 0u;
    for (uint32_t bank = 0u; bank < 3u; ++bank) {
        for (fk::Driver* d : plans) {
            b.plan = d, b.r.roce_ksob.bank = bank;
            b.step();
            built += count("prepare_chain");
            check(b.ok && count("launch_chain") == 6u, "all six readers run");
        }
    }
    check(built == 36u, "two plans, three banks, six readers: 36 chains, built " + num(built));
    for (fk::Driver* d : plans) d->~Driver();
    std::free(room);
}

// No two of a rank's readers share a key: plans at addresses one bit apart or a page apart, on one arena or two.
void test_reader_keys() {
    std::vector<uint64_t> keys;
    for (uint32_t bit = 4u; bit < 40u; ++bit) {
        const auto* plan = reinterpret_cast<const void*>(uintptr_t(0x7f0000000010ull) ^ (uintptr_t(1u) << bit));
        for (uint64_t arena : {0x1001600200000000ull, 0x1001600200010000ull}) {
            for (int32_t layer = -1; layer < 48; ++layer) {
                for (uint32_t at = 0u; at < 2u * 17u; ++at) {
                    const uint32_t bank = at / 2u;  // 16: the whole sum
                    for (uint64_t form : {0x0000ull, 0x0100ull, 0x1000ull}) {
                        keys.push_back(cs::ReaderChain{plan, arena, layer, at % 2u, bank % 16u, bank < 16u, at % 2u != 0u, form}.key());
                    }
                }
            }
        }
    }
    const size_t all = keys.size();
    std::sort(keys.begin(), keys.end());
    check(size_t(std::unique(keys.begin(), keys.end()) - keys.begin()) == all, num(all) + " readers, each with a key of its own");
}

void test_lost() {
    fk::knobs() = {};
    Bench b;
    b.lost = "sum";
    b.step();
    check(!b.ok && b.err == "async ffn_allreduce: overlapping inflight handle" && count("mesh.abort32") == 1u, "two at once are refused: " + b.err);
    b.lost.clear();
    fk::knobs().lose_buffer = true;
    b.step();
    fk::knobs().lose_buffer = false;
    check(!b.ok && b.err == "async ffn_allreduce: VA/count mismatch at finish" && count("mesh.finish") == 0u, "a sum from elsewhere is not taken");
    b.lost        = "sum";
    b.f.chain_min = 0u, b.split = true;
    b.r.expert_sum_plans.clear();
    b.step();
    check(!b.ok && b.err == "ksob split ffn_allreduce: overlapping inflight token" && count("chain.abort") == 1u, "in the chain too: " + b.err);
    fk::knobs() = {};
    Bench last;
    last.lost = "sum";
    last.d.t.ops.resize(16u);  // layer 2 ends before its experts
    last.step();
    check(last.ok && !last.mesh_done && last.chain_done && count("mesh.abort32") == 1u, "a sum nobody finished is given up and said");
}

void test_layers_taken() {
    fk::events().clear();
    const std::vector<uint8_t> mine{0u, 1u, 1u}, no_drain{0u, 0u, 1u};
    banz::StepOpHooks h;
    h.after = [](const fk::Rec& rec, std::string*) { return fk::ev("own", rec.layer_idx), true; };
    cs::LayerPart part{mine, no_drain, [](const std::string& op) { return op == "blend"; }, [](const std::string& op) { return op == "pick"; }};
    const auto run = [](const fk::Rec& rec, std::string*) { return fk::ev("run", rec.layer_idx), true; };
    banz::StepOpHooks alone = h;
    cs::take_layers(h, part, run);
    const auto rec = [](int32_t l, const char* op) { fk::Rec r; r.layer_idx = l, r.op_name = op; return r; };
    check(!h.skip(rec(0, "blend")) && h.skip(rec(1, "blend")) && !h.skip(rec(1, "pick")) && !h.skip(rec(9, "blend")) && !h.skip(rec(-2, "blend")),
          "its ops go on its layers only");
    check(h.sync_after(rec(1, "pick")) && !h.async_after(rec(1, "pick")) && !h.sync_after(rec(2, "pick")) && h.async_after(rec(2, "pick")),
          "each layer waits for the op before it or not");
    std::string e;
    check(h.after(rec(1, "pick"), &e) && h.after(rec(1, "blend"), &e) && count("own 1") == 2u && count("run 1") == 1u && first("own") < first("run"),
          "the hooks before it come first");
    part.alone = true;
    cs::take_layers(alone, part, run);
    fk::events().clear();
    check(alone.after(rec(1, "pick"), &e) && alone.after(rec(0, "pick"), &e) && count("own 1") == 0u && count("own 0") == 1u && count("run") == 1u,
          "alone: they are not asked behind its op");
}

// The pairs of a sum and its reader: in plan order, only where the reader stands right behind, kept until the plan moves.
void test_sum_pairs() {
    fk::Driver d;
    for (int32_t l = 0; l < 3; ++l) d.add(l, "mix_sum", 64u), d.add(l, l == 1 ? "blend" : "mix_read"), d.add(l, "sum", 64u);
    cs::SumPairs pairs;
    check(pairs.of(d, kMix) == std::vector<uint32_t>{0u, 6u}, "two layers read right behind their sum");
    check(pairs.of(d, cs::DeferredLane{"sum", {"next", {}}}).empty(), "a sum nobody reads right behind");
    d.t.ops[4].op_name = "mix_read_too";
    check(pairs.of(d, kMix).size() == 2u, "the same plan is not searched again");
    ++d.gen;
    check(pairs.of(d, kMix) == std::vector<uint32_t>{0u, 3u, 6u}, "a new plan is");
}

}  // namespace

int main() {
    test_sum_pairs();
    test_on_the_mesh();
    test_half_the_bytes();
    test_in_the_chain();
    test_readers_add();
    test_readers_of_two_plans();
    test_reader_keys();
    test_lost();
    test_layers_taken();
    return toy::done("core_session_expert_sum");
}
