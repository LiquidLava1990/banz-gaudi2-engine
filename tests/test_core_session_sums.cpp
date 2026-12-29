// SPDX-License-Identifier: Apache-2.0
// The ranks' sums of banz/core/session/rank_sums.hpp on four made up ranks: the shared memory arena adds in rank order,
// a disagreement stops every rank, each payload takes the way its size and the caller's route say, the vote of a mesh
// that no card can open ends with no mesh on every rank.
#include "banz/core/session/rank_sums.hpp"
#include "core_session_toy.hpp"

#include <array>
#include <atomic>
#include <thread>

namespace cs = banz::core::session;
using banz::ReduceDtype;
using toy::check;

namespace {

constexpr uint32_t kRanks = 4u;

struct ToyConfig {
    uint32_t world = kRanks;
};

// The in chain exchange and the mesh as counters.
struct ChainSum {
    std::array<uint32_t, 2> calls{};
    bool has_inflight() const { return false; }
    bool wait_inflight(double, std::string*) { return true; }
    bool supports_op(const std::string&, uint32_t, size_t) const { return true; }
    bool allreduce_bf16(uint64_t, uint64_t, size_t, double, std::string*) { return ++calls[0] > 0u; }
    bool allreduce_fp32(uint64_t, uint64_t, size_t, double, std::string*) { return ++calls[1] > 0u; }
};
struct MeshSum {
    uint32_t calls = 0u;
    bool has_deterministic_reduce_hook() const { return true; }
    bool allreduce_device_bf16_deterministic_rank(uint32_t, uint64_t, uint64_t, size_t, double, std::string*) { return ++calls > 0u; }
    bool allreduce_device_fp32_deterministic_rank(uint32_t, uint64_t, uint64_t, size_t, double, std::string*) { return ++calls > 0u; }
};

// The arena seen from a card: its addresses are the host's own.
struct ShmCard : toy::Dev {
    bool     maps = true;
    uint32_t unmapped = 0u;
    uint64_t map_host(void* p, uint64_t, std::string* why) {
        return maps ? reinterpret_cast<uint64_t>(p) : (*why = "toy", 0u);
    }
    void unmap_host(uint64_t) { ++unmapped; }
    bool memcpy_d2h(uint64_t dst, uint64_t src, uint64_t n, std::nullptr_t, std::string*) {
        return (std::memcpy(reinterpret_cast<void*>(dst), at(src), n), true);
    }
    bool memcpy_h2d(uint64_t dst, uint64_t src, uint64_t n, std::nullptr_t, std::string*) {
        return (std::memcpy(at(dst), reinterpret_cast<const void*>(src), n), true);
    }
};

struct ToyRank {
    struct {
        ShmCard  d;
        ShmCard& dev() { return d; }
    } card;
    const ToyConfig*                 cfg = nullptr;
    uint32_t                         rank = 0u;
    std::shared_ptr<cs::ShmSums>     shm_sums;
    banz::RankOrderReduce*           reduce = nullptr;
    ChainSum                         roce_ksob;
    MeshSum*                         roce = nullptr;
};

template <class Fn>
void on_all(std::array<ToyRank, kRanks>& ranks, const Fn& fn) {
    std::vector<std::thread> t;
    for (ToyRank& r : ranks) t.emplace_back([&fn, &r] { fn(r); });
    for (std::thread& x : t) x.join();
}

void open(std::array<ToyRank, kRanks>& ranks, const ToyConfig& cfg, banz::RankOrderReduce& reduce) {
    for (uint32_t i = 0; i < kRanks; ++i) {
        ToyRank& r      = ranks[i];
        r.cfg           = &cfg;
        r.rank          = i;
        r.reduce        = &reduce;
        check(!cs::shm_sum_ready(r), "not before every rank is in");
        cs::shm_sum_attach(r, 4096u, false);
        auto& arena = r.shm_sums->arena;
        check(r.shm_sums == ranks[0].shm_sums && arena.rank_in_dev_va(i, i) == reinterpret_cast<uint64_t>(arena.rank_in_ptr(i)) &&
                  arena.out_dev_va(i) == reinterpret_cast<uint64_t>(arena.out_ptr()), "its place in the crew's one arena");
    }
}

// One FP32 sum of n values over the arena on every rank, against the plain sum in rank order.
void sums_right(std::array<ToyRank, kRanks>& ranks, size_t kN) {
    std::vector<float> want(kN);
    for (ToyRank& r : ranks) {
        std::vector<float> part(kN);
        for (size_t i = 0; i < kN; ++i) part[i] = float(i % 17u) * (r.rank == 0u ? 1e6f : 0.37f) + float(r.rank);
        for (size_t i = 0; i < kN; ++i) want[i] = r.rank == 0u ? part[i] : want[i] + part[i];
        std::memcpy(r.card.d.mem.data(), part.data(), kN * 4u);
    }
    std::atomic<uint32_t> ok{0u};
    on_all(ranks, [&](ToyRank& r) {
        std::string err;
        ok += cs::shm_all_reduce(r, toy::Dev::kBase, kN * 4u, ReduceDtype::Fp32, &err) ? 1u : 0u;
    });
    check(ok == kRanks, "every rank's sum of " + std::to_string(kN));
    for (ToyRank& r : ranks) check(std::memcmp(r.card.d.mem.data(), want.data(), kN * 4u) == 0, "in rank order, bit for bit");
}

void sums_right_bf16(std::array<ToyRank, kRanks>& ranks, size_t n) {
    std::vector<std::vector<uint16_t>> part(kRanks, std::vector<uint16_t>(n));
    std::vector<uint16_t>              want(n);
    const uint16_t*                    parts[kRanks]{};
    for (ToyRank& r : ranks) {
        for (size_t i = 0; i < n; ++i) part[r.rank][i] = uint16_t(0x3E00u + ((i * 37u + r.rank * 911u) & 0x3FFu));
        parts[r.rank] = part[r.rank].data();
        std::memcpy(r.card.d.mem.data(), part[r.rank].data(), n * 2u);
    }
    check(banz::core::host_sum_bf16(parts, kRanks, n, want.data()), "host sum");
    std::atomic<uint32_t> ok{0u};
    on_all(ranks, [&](ToyRank& r) { ok += cs::shm_all_reduce(r, toy::Dev::kBase, n * 2u, ReduceDtype::Bf16, nullptr) ? 1u : 0u; });
    check(ok == kRanks, "every rank's BF16 sum");
    for (ToyRank& r : ranks) check(std::memcmp(r.card.d.mem.data(), want.data(), n * 2u) == 0, "BF16, rounded once");
}

void shared_memory() {
    const ToyConfig              cfg;
    banz::RankOrderReduce        reduce(kRanks);
    std::array<ToyRank, kRanks>  ranks;
    open(ranks, cfg, reduce);
    for (size_t n : {size_t(1), size_t(1003), size_t(2048), size_t(2049), size_t(98304)}) sums_right(ranks, n);
    for (size_t n : {size_t(3), size_t(2049), size_t(196608)}) sums_right_bf16(ranks, n);
    std::string why;
    check(!cs::shm_all_reduce(ranks[0], toy::Dev::kBase, cs::kShmSlotBytes + 4u, ReduceDtype::Fp32, &why) && cs::shm_sum_ready(ranks[0]), "past a slot: refused, the crew goes on");
    std::atomic<uint32_t> ok{0u};
    on_all(ranks, [&](ToyRank& r) {
        std::string err;
        ok += cs::shm_all_reduce(r, toy::Dev::kBase, r.rank == 2u ? 64u : 128u, ReduceDtype::Fp32, &err) ? 1u : 0u;
    });
    check(ok == 0u && !cs::shm_sum_ready(ranks[0]), "ranks that disagree all stop, for good");
}

void apart() {  // a card that cannot map the arena, a crew of another size, the arena given back
    const ToyConfig             cfg, pair{2u};
    banz::RankOrderReduce       reduce(kRanks);
    std::array<ToyRank, kRanks> ranks;
    ranks[1].card.d.maps = false;
    for (uint32_t i = 0; i < kRanks; ++i) {
        ranks[i].cfg = &cfg, ranks[i].rank = i, ranks[i].reduce = &reduce;
        cs::shm_sum_attach(ranks[i], 4096u, true);
    }
    check(ranks[1].shm_sums == nullptr && !cs::shm_sum_ready(ranks[0]) && !cs::shm_sum_ready(ranks[3]), "off for all");
    cs::shm_sum_detach(ranks[0]);
    cs::shm_sum_detach(ranks[0]);
    check(ranks[0].card.d.unmapped == 1u && ranks[0].shm_sums == nullptr, "given back");
    ToyRank two;
    two.cfg = &pair, two.reduce = &reduce;
    cs::shm_sum_attach(two, 4096u, true);
    check(two.shm_sums == nullptr, "two ranks have no arena");
}

banz::act::ActivationPlan sum_plan(size_t bytes, ge::TpcTensorDataType dtype) {
    banz::act::ActivationPlan plan;
    banz::act::PlannedBuffer  x;
    x.name = "x", x.bytes = bytes, x.dtype = dtype;
    plan.buffers = {x};
    plan.records.resize(1u);
    plan.records[0].params.resize(1u);
    plan.records[0].params[0].param  = "X";
    plan.records[0].params[0].buffer = 0u;
    return plan;
}

void routes() {
    ToyRank                r;
    MeshSum                mesh;
    banz::OpDispatchRecord rec;
    rec.op_name       = "toy_sum";
    rec.dispatch_idx  = 0u;
    uint32_t     host = 0u;
    std::string  err;
    cs::SumRoute route;
    route.chain_min = 4096u, route.mesh_min = 256u, route.no_mesh = "toy mesh is shut";
    route.chain_takes = [](const std::string& op) { return op != "small_only"; };
    const auto run = [&](size_t bytes, ge::TpcTensorDataType dtype) {
        const banz::act::ActivationPlan plan = sum_plan(bytes, dtype);
        return cs::mesh_collective(r, plan, 0u, route, [&](const banz::OpDispatchRecord&, uint64_t, std::string*) {
            return ++host > 0u;
        })(rec, 0u, &err);
    };
    check(run(8192u, ge::kTpcDtFp32) && r.roce_ksob.calls[1] == 1u, "large: in the chain");
    check(run(128u, ge::kTpcDtFp32) && host == 1u, "small: on the host");
    check(!run(1024u, ge::kTpcDtFp32) && err.find("toy_sum: toy mesh is shut on rank 0") != std::string::npos, "no mesh: closed");
    check(run(1024u, ge::kTpcDtBf16) && host == 2u, "BF16 without a mesh: the host");
    r.roce = &mesh;
    check(run(1024u, ge::kTpcDtFp32) && run(1024u, ge::kTpcDtBf16) && mesh.calls == 2u, "with the mesh: both on it");
    rec.op_name = "small_only";
    check(run(8192u, ge::kTpcDtFp32) && mesh.calls == 3u, "an op kept off the chain");
    rec.dispatch_idx = 5u;
    check(run(8192u, ge::kTpcDtFp32) && host == 3u, "a record without a planned buffer");
}

void votes() {
    int                   key = 0;
    std::atomic<uint32_t> yes{0u}, opened{0u};
    std::vector<std::thread> t;
    for (uint32_t i = 0; i < kRanks; ++i) {
        t.emplace_back([&, i] {
            const auto  mesh = cs::card_mesh_of(&key, kRanks);
            std::string why;
            opened += cs::mesh_arrive(*mesh, i, nullptr, i != 1u, false) ? 1u : 0u;
            yes += cs::mesh_vote(*mesh, i, mesh->coll != nullptr, why) ? 1u : 0u;
            check(i == 1u || why.find("rank 1 is not ready") == 0u, "the first reason: " + why);
        });
    }
    for (std::thread& x : t) x.join();
    check(opened == kRanks && yes == 0u, "all come back, none with a mesh");
    check(cs::rank_mesh_of(nullptr, kRanks) == nullptr && cs::rank_mesh_of(&key, kRanks) != nullptr, "the crew's vote");
}

}  // namespace

int main() {
    shared_memory();
    apart();
    routes();
    votes();
    return toy::done("core session sums");
}
