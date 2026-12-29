// SPDX-License-Identifier: Apache-2.0
// The key index of a step (banz/core/session/key_index_hooks.hpp) on a made up rank and card (core_key_index_fakes.hpp):
// which slots its launches run on, where a layer's sum starts, who takes a score, what a failed or lost sum leaves.
// Layers 1, 2 and 3 have an index over 4,096 slots and 8 rows, layer 1 searches in the block list, layer 3 has one slot a
// token and nothing between score and sum.
#include "core_key_index_fakes.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

// The made up model's names for the switches of the logits read (the step hooks share its header).
inline const banz::core::LogitsReadSwitches& banz::core::logits_read_switches() noexcept {
    static const LogitsReadSwitches k{"TOY_PIPE", "TOY_CHUNK", "TOY_TEAM"};
    return k;
}

namespace fk = key_index_fakes;
namespace cs = banz::core::session;
namespace ks = banz::core::key_search;

namespace {

using Rank = fk::RankOf<ks::ActiveIdxCache>;
using Step = cs::KeyIndexStep<Rank, fk::Driver, fk::ChainToken, fk::NoWide>;

int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
    for (const std::string& s : fk::events()) std::fprintf(stderr, "    %s\n", s.c_str());
}

struct Bench {
    fk::Driver                          d;
    Rank                                r;
    std::string                         err;
    bool                                ok = false, hung = false, chain_done = true, mesh_done = true;
    std::array<uint8_t, 128>            handled{};
    std::pair<uint32_t, uint32_t>       cut{};
    std::function<bool(const fk::Rec&)> skip;

    Bench() { fk::build_plan(d), fk::set_rank(r); }

    // One step whose 8 rows end at position `last`.
    void step(int32_t last, cs::KeyIndexFacts f = {}) {
        fk::events().clear();
        err.clear();
        std::vector<int32_t> pos(8u), slots(8u, 2);
        for (int32_t j = 0; j < 8; ++j) pos[static_cast<size_t>(j)] = last - 7 + j;
        const fk::Inputs      in{{"step.positions", fk::ints(pos)}, {"step.row_slots", fk::ints(slots)}};
        banz::LiveStepBuffers bufs;
        bufs.tpc_params_cb = fk::bind;
        bufs.op_hooks.skip = skip;
        banz::StepOpHooks saved{};
        cs::CollectiveCb  cb = [](const fk::Rec& rec, uint64_t, std::string*) { return fk::ev("inner", rec.layer_idx), true; };
        Step              s(r, d, fk::kArena, bufs);
        bool              wrapped = false;
        f.split                   = fk::knobs().split;
        s.plan(in, bufs);
        hung = s.install(in, bufs, fk::knobs().cut, [&f] { return f; }, saved, wrapped, cb);
        check(hung == wrapped, "the hooks are kept exactly when they are replaced");
        ok         = fk::walk(d, bufs, cb, &err);
        chain_done = s.end_chain_sum();
        mesh_done  = s.end_mesh_sum();
        handled    = s.handled;
        cut        = {s.cut_from, s.cut_to};
        cs::put_hooks_back(bufs, saved, wrapped);
        check((bufs.op_hooks.skip != nullptr) == (skip != nullptr), "the buffers' own hooks are back");
        r.compact_moe.on_route_wait = nullptr;
    }
};

size_t count(const std::string& head) {
    const auto& e = fk::events();
    return static_cast<size_t>(std::count_if(e.begin(), e.end(), [&](const std::string& s) { return s.rfind(head, 0u) == 0u; }));
}
size_t first(const std::string& head) {
    const auto& e = fk::events();
    return static_cast<size_t>(std::find_if(e.begin(), e.end(), [&](const std::string& s) { return s.rfind(head, 0u) == 0u; }) - e.begin());
}
std::string num(uint64_t v) { return std::to_string(v); }
uint64_t    scores(uint32_t layer) { return fk::kArena + layer * 0x100000u; }

// Position 1,599: 400 slots of layers 1 and 2 (512 in the launch), 1,600 of layer 3 (2,048).
void test_cut_and_kept() {
    fk::knobs() = {};
    Bench b;
    b.step(1599);
    check(b.ok && b.hung && b.cut.second < 4096u && b.cut.first == 4096u, "the step is cut");
    check(b.handled[1] == 1u && b.handled[2] == 1u && b.handled[3] == 1u && b.handled[0] == 0u, "the sums are made here");
    check(count("inner") == 0u, "the step's own collective sees no score sum");
    for (uint32_t l = 1u; l <= 3u; ++l) {
        const uint32_t slots = l == 3u ? 2048u : 512u;
        check(count("mesh.sum 0 " + num(scores(l)) + " " + num(scores(l)) + " " + num(slots * 8u)) == 1u, "the sum of the slots in use");
    }
    check(count("prepare") == 7u, "three scores, three selects and one block list select are prepared");
    check(count("launch_sync") == 3u && count("launch_async") == 4u, "a score before its sum is waited for, a select is not");
    b.step(1590);
    check(b.ok && count("prepare") == 0u && count("launch_") == 7u, "the same slots run the kept launches");
    b.step(16383);
    check(b.ok && count("mesh.sum 0 " + num(scores(1)) + " " + num(scores(1)) + " " + num(512u * 8u)) == 1u,
          "a block list layer needs no more slots than its list has");
    check(count("inner 2") == 1u && count("inner 3") == 1u, "a layer with all slots in use stays as planned");
}

void test_nothing_to_do() {
    fk::knobs() = {};
    Bench b;
    fk::knobs().cut = false;
    b.step(1599);
    check(b.ok && !b.hung && count("inner") == 3u && count("prepare") == 0u, "off: the plan runs as it is");
    fk::knobs() = {};
    fk::knobs().open = false;
    b.step(1599);
    check(b.ok && !b.hung && count("inner") == 3u, "no card: the plan runs as it is");
}

void test_sum_ways() {
    fk::knobs() = {};
    Bench             b;
    cs::KeyIndexFacts f;
    f.shm_max        = 9000u;
    fk::knobs().shm  = true;
    fk::knobs().chain_busy = true;
    b.step(1599, f);
    check(b.ok && count("shm.sum") == 2u && count("mesh.sum") == 1u, "small sums over the shared memory, larger on the mesh");
    check(count("chain.wait") == 3u, "each waits for a chain sum under way");
    fk::knobs()           = {};
    fk::knobs().bf16_hook = false;
    fk::knobs().scratch   = 16384u;
    b.step(1599);
    check(b.ok && count("reduce.sum") == 2u && count("d2h") == 2u && count("h2d") == 2u && count("inner 3") == 1u,
          "without the mesh a cut layer goes over the host when it has room for it");
    fk::knobs() = {};
    f           = {};
    f.chain = f.chain_async = true;
    f.chain_min             = 9000u;
    b.step(1599, f);
    check(b.ok && count("chain.sum") == 1u && count("mesh.sum") == 2u && b.handled[3] == 0u && b.handled[1] == 1u,
          "a sum from the chain's least size on goes over the chain");
}

// A sum behind its score: started before the rotary, finished at its record, the selects after it.
void test_early_sums() {
    fk::knobs() = {};
    fk::knobs().split[2] = 1u;
    Bench             b;
    cs::KeyIndexFacts f;
    f.mesh_early = true;
    b.step(1599, f);
    check(b.ok && count("mesh.kick") == 1u && count("mesh.finish") == 1u && count("mesh.sum") == 2u, "one sum starts early");
    check(first("idx_wproj 2") < first("mesh.kick") && first("mesh.kick") < first("q_rope 2") &&
              first("q_rope 2") < first("mesh.finish"), "it runs while the rotary runs");
    f       = {};
    f.chain = f.chain_split = true;
    b.step(1599, f);
    check(b.ok && count("chain.kick " + num(scores(2)) + " " + num(scores(2)) + " " + num(512u * 16u)) == 1u &&
              count("chain.finish") == 1u && count("chain.sum") == 2u, "the same on the chain");
    b.step(16383, f);
    check(b.ok && count("chain.kick " + num(scores(2)) + " " + num(scores(2)) + " " + num(4096u * 16u)) == 1u &&
              count("idx_score 2 0 0 1 0") == 1u && count("inner") == 1u && count("inner 3") == 1u,
          "whole scores: the record's own score runs, only its sum moves up behind it");
    fk::knobs().cut = false;
    b.step(1599, f);
    check(b.ok && !b.hung && count("inner") == 3u, "off, and no matrix plan: the sums stay where they are");
}

void test_lost_and_failed() {
    fk::knobs() = {};
    fk::knobs().split[2] = 1u;
    Bench             b;
    cs::KeyIndexFacts f;
    f.mesh_early = true;
    b.skip       = [](const fk::Rec& rec) { return rec.op_name == "idx_allreduce" && rec.layer_idx == 2; };
    b.step(1599, f);
    check(b.ok && !b.mesh_done && b.chain_done && count("mesh.abort") == 1u, "a mesh sum nobody finished is given up and said");
    f       = {};
    f.chain = f.chain_split = true;
    b.step(1599, f);
    check(b.ok && !b.chain_done && b.mesh_done && count("chain.abort") == 1u, "so is a chain sum");
    fk::knobs().split[1] = 1u;
    b.skip               = [](const fk::Rec& rec) { return rec.op_name == "idx_allreduce" && rec.layer_idx == 1; };
    b.step(1599, f);
    check(!b.ok && b.err.find("overlapping") != std::string::npos && count("chain.kick") == 1u, "two sums at once are refused");
    b.skip        = nullptr;
    fk::knobs()   = {};
    fk::trouble() = {1u, 0u};
    Bench fresh;
    fresh.step(1599);
    fk::trouble() = {};
    check(!fresh.ok && fresh.err == "made to fail: bind" && count("reduce.abort") == 1u, "a failed launch frees the other ranks");
}

void test_matrix_paths() {
    fk::knobs() = {};
    fk::knobs().mmi = true;
    Bench b;
    b.step(1599);
    check(b.ok && count("mmi.begin") == 1u && count("mmi.run") == 0u, "the matrix index over chats runs behind the projection");
    fk::knobs().split[1] = 1u;
    b.step(1599);
    check(b.ok && count("mmi.run 1 512 7 8 2 8 1592 0 1") == 1u && count("mmi.check") == 2u, "a score it takes launches no kernel");
    fk::knobs().slow = true;
    b.step(1599);
    check(b.ok && count("prepare") == 2u, "the rows it leaves run as two range launches");
    fk::knobs()    = {};
    fk::knobs().mi = true;
    Bench m;
    m.step(1599);
    check(m.ok && count("mi.run 1 512 6 0 0 0") == 1u && count("mi.run 2 512 6 0 0 1") == 1u, "the projection of layer 2 is fused");
    check(count("mi.post") == 2u && count("idx_emit 2 1") == 1u, "selects and emits run in one chain, their records do not");
    fk::knobs().mi_takes = false;
    m.step(1599);
    check(m.ok && count("launch_mme 160 176 192") == 1u && count("prepare") == 3u, "a refused fused score runs its projection first");
}

// The least used launch goes when the card has no room, behind one wait.
void test_no_room() {
    fk::knobs() = {};
    fk::knobs().room = 3u;
    Bench b;
    b.step(1599);
    check(b.ok && b.r.active_idx.launches.size() == 3u && count("free") == 4u && b.r.active_idx.keep.throw_outs == 4u, "three are kept");
    fk::knobs().room = 0u;
    Bench none;
    none.step(1599);
    check(none.ok && count("launch_tpc") == 7u && none.r.active_idx.launches.empty(), "no room at all: each launch goes out at once");
    fk::events().clear();
    b.r.active_idx.clear(b.r.card.dev());
    check(count("free") == 3u && b.r.card.d.kept == 0u, "clear frees every kept launch");
}

}  // namespace

int main() {
    ::setenv("BANZ_DSV41_MME_IDX", "1", 1);
    ::setenv("BANZ_DSV41_MME_INDEXER", "1", 1);
    test_cut_and_kept();
    test_nothing_to_do();
    test_sum_ways();
    test_early_sums();
    test_lost_and_failed();
    test_matrix_paths();
    test_no_room();
    if (failures == 0) std::printf("test_core_session_key_index: PASS\n");
    return failures == 0 ? 0 : 1;
}
