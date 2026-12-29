// CTest test_core_exchange_probe: the core exchange probe on the CPU synthetic mesh of 2, 4 and 8 ranks, through the
// same run code the card program uses. Checks the rank order sum against fixed values, the size list, the time
// summary, both all-reduce forms and the all-gather at 2 to 8 ranks, and that planted faults are caught: a byte
// changed on the wire, a lost write (must end on its time limit, not hang) and a changed byte in one rank's output.
// The synthetic reduce hook is the engine's canonical host reduce, not the probe's own sum, and it keeps the card rule
// that a rank's launches come from the thread that opened its card (each rank "opens" on its worker thread first);
// RankWorkers itself is checked too. No card.
#include "banz/core/exchange_probe.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace core = banz::core;
using Algo     = banz::DeterministicArAlgorithm;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

// Host memory addressed by pointer value; `flip_rank` changes the first byte of every read of that rank.
class HostMemory : public core::ExchangeMemory {
public:
    int32_t flip_rank = -1;
    bool    put(uint32_t, uint64_t va, const uint8_t* data, size_t bytes, std::string*) override {
        std::memcpy(reinterpret_cast<void*>(va), data, bytes);
        return true;
    }
    bool get(uint32_t rank, uint64_t va, uint8_t* out, size_t bytes, std::string*) override {
        std::memcpy(out, reinterpret_cast<const void*>(va), bytes);
        if (static_cast<int32_t>(rank) == flip_rank && bytes > 0u) out[0] ^= 0x01u;
        return true;
    }
};

enum class Wire { kClean, kFlipByte, kDropWrite };

// The synthetic mesh of `ways` ranks with a wire that copies each write and posts both completions, or plants a
// fault on the first write from rank 0 to the last rank.
struct Mesh {
    banz::RoceOrShmCollective              coll;
    std::vector<std::vector<uint8_t>>      mem;
    HostMemory                             host;
    core::ExchangeRun                      run;
    Wire                                   wire = Wire::kClean;
    std::atomic<bool>                      fault_done{false};
    std::unique_ptr<core::RankWorkers>     workers;
    std::vector<std::thread::id>           opener;      // thread that "opened" each rank's card
    std::atomic<int>                       foreign{0};  // reduce launches from another thread than the opener
};

void wire_write(Mesh& m, uint32_t src_r, uint32_t dst_r, uint32_t src_nic, uint32_t dst_nic, uint32_t src_qpn,
                uint32_t dst_qpn, const banz::G2NicSqWqe& wqe) {
    const bool target = !m.fault_done && src_r == 0u && dst_r + 1u == m.coll.world_size() && wqe.size > 0u;
    if (target && m.wire == Wire::kDropWrite) return (void)(m.fault_done = true);
    const uint64_t lva = (uint64_t(wqe.local_address_hi) << 32) | wqe.local_address_lo;
    const uint64_t rva = (uint64_t(wqe.remote_address_hi) << 32) | wqe.remote_address_lo;
    std::memcpy(reinterpret_cast<void*>(rva), reinterpret_cast<const void*>(lva), wqe.size);
    if (target && m.wire == Wire::kFlipByte) {
        reinterpret_cast<uint8_t*>(rva)[1] ^= 0x40u;
        m.fault_done = true;
    }
    banz::G2NicCqeRaw rcqe{}, tcqe{};
    rcqe.data[0] = (1u << 24) | (src_qpn & 0x00FFFFFFu);
    rcqe.data[1] = static_cast<uint32_t>(wqe.wqe_index);
    rcqe.data[3] = static_cast<uint32_t>(wqe.size);
    tcqe.data[0] = (dst_qpn & 0x00FFFFFFu);
    tcqe.data[2] = wqe.tag;
    tcqe.data[3] = static_cast<uint32_t>(wqe.size);
    (void)m.coll.roce_card(src_r)->push_synthetic_cqe_for_test(src_nic, rcqe);
    (void)m.coll.roce_card(dst_r)->push_synthetic_cqe_for_test(dst_nic, tcqe);
}

// Like DirectScalCard::launch_tpc_sync, the reduce refuses a launch from a thread that did not open the rank's card.
void install_reduce(Mesh& m) {
    Mesh* raw = &m;
    m.coll.set_deterministic_reduce_hook(
        [raw](const banz::DeterministicReduceDesc& d, std::string* err) -> bool {
            if (d.local_rank >= raw->opener.size() || raw->opener[d.local_rank] != std::this_thread::get_id()) {
                ++raw->foreign;
                if (err != nullptr) *err = "reduce launched off the thread that opened rank " + std::to_string(d.local_rank);
                return false;
            }
            const uint16_t* ptrs[ge::kMaxWorldSize]{};
            for (uint32_t r = 0u; r < d.world_size; ++r) ptrs[r] = reinterpret_cast<const uint16_t*>(d.slot_hbm_vas[r]);
            banz::deterministic_reduce_bf16_canonical(ptrs, d.world_size, d.numel,
                                                      reinterpret_cast<uint16_t*>(d.dst_hbm_va), nullptr);
            return true;
        },
        {}, {}, /*hooks_are_synchronous=*/true);
}

std::unique_ptr<Mesh> make_mesh(uint32_t ways, uint32_t max_bytes, Wire wire, double timeout_ms) {
    auto m  = std::make_unique<Mesh>();
    m->wire = wire;
    banz::RoceCollectiveConfig cfg{};
    cfg.roce_scratch_bytes        = max_bytes;
    cfg.links_per_peer            = 3u;
    cfg.deterministic_fixed_order = true;
    Mesh*       raw = m.get();
    std::string err;
    auto        fn = [raw](uint32_t s, uint32_t d, uint32_t, uint32_t sn, uint32_t dn, uint32_t sq, uint32_t dq,
                    const banz::G2NicSqWqe& w) { wire_write(*raw, s, d, sn, dn, sq, dq, w); };
    if (!m->coll.init_synthetic_mesh_for_cpu_test(cfg, ways, fn, nullptr, nullptr, &err)) {
        check(false, "synthetic mesh of " + std::to_string(ways) + ": " + err);
        return nullptr;
    }
    m->workers = std::make_unique<core::RankWorkers>(ways);
    m->opener.assign(ways, std::thread::id{});
    m->workers->all([raw](uint32_t r) { raw->opener[r] = std::this_thread::get_id(); });
    install_reduce(*m);
    m->mem.resize(ways * 3u);
    m->run = {&m->coll, &m->host, {}, 3u, timeout_ms, m->workers.get()};
    for (uint32_t r = 0u; r < ways; ++r) {
        auto& b = m->mem;
        b[3u * r].assign(max_bytes, 0u);
        b[3u * r + 1u].assign(max_bytes, 0u);
        b[3u * r + 2u].assign(size_t(ways) * max_bytes, 0u);
        m->run.bufs.push_back({reinterpret_cast<uint64_t>(b[3u * r].data()),
                               reinterpret_cast<uint64_t>(b[3u * r + 1u].data()),
                               reinterpret_cast<uint64_t>(b[3u * r + 2u].data())});
    }
    return m;
}

void check_sum_values() {
    std::vector<uint16_t> out;
    core::rank_order_sum_bf16({{0x4B80u}, {0x3F80u}, {0xCB80u}}, out);  // 2^24 + 1 rounds to 2^24, minus 2^24 is 0
    check(out == std::vector<uint16_t>{0x0000u}, "rank order: (2^24 + 1) - 2^24 = 0, not 1");
    core::rank_order_sum_bf16({{0xCB80u}, {0x4B80u}, {0x3F80u}}, out);
    check(out == std::vector<uint16_t>{0x3F80u}, "other order: (-2^24 + 2^24) + 1 = 1");
    core::rank_order_sum_bf16({{0x3F80u}, {0x3B80u}}, out);
    check(out == std::vector<uint16_t>{0x3F80u}, "1 + 2^-8 ties to even 1");
    core::rank_order_sum_bf16({{0x3F80u}, {0x3B80u}, {0x3B80u}, {0x3B80u}}, out);
    check(out == std::vector<uint16_t>{0x3F82u}, "1 + 3 x 2^-8 ties to even 0x3F82");
    std::vector<uint16_t> a, b;
    core::fill_exchange_input(0u, 4096u, a);
    core::fill_exchange_input(1u, 4096u, b);
    bool finite = a.size() == 4096u && a != b;
    for (uint16_t v : a) finite = finite && (v & 0x7F80u) != 0x7F80u;
    check(finite, "inputs finite and different per rank");
}

void check_sizes_and_times() {
    std::vector<uint32_t> s;
    std::string           err;
    check(core::parse_exchange_sizes("4096,65536,2097152", s, &err) && s.size() == 3u && s[2] == 2097152u, "sizes");
    for (const char* bad : {"", "0", "100", "4194304", "4096,,8192", "x"}) {
        err.clear();
        check(!core::parse_exchange_sizes(bad, s, &err) && err.find("\"" + std::string(bad) + "\"") != std::string::npos,
              std::string("size list \"") + bad + "\" refused and named (" + err + ")");
    }
    const core::CallTimes t = core::summarize_times({5.0, 1.0, 4.0, 2.0, 3.0, 10.0, 6.0, 7.0, 8.0, 9.0});
    check(t.calls == 10u && t.min_us == 1.0 && t.p50_us == 5.0 && t.p90_us == 9.0 && t.max_us == 10.0, "times");
    check(core::summarize_times({}).calls == 0u, "no samples");
}

void check_clean(uint32_t ways) {
    const std::string at = " at " + std::to_string(ways);
    for (uint32_t bytes : {4096u, 65536u, 262144u}) {
        auto m = make_mesh(ways, 262144u, Wire::kClean, 2000.0);
        if (!m) return;
        const std::string sz = " " + std::to_string(bytes) + " B" + at;
        for (Algo a : {Algo::DirectFullMesh, Algo::FullMeshScatterGather}) {
            const core::ExchangeOutcome o = core::run_allreduce_case(m->run, bytes, a);
            check(o.called && o.equal && o.times.calls == 3u, std::string("all-reduce ") +
                                                                 banz::deterministic_ar_algo_name(a) + sz + " " + o.err);
        }
        const core::ExchangeOutcome g = core::run_allgather_case(m->run, bytes);
        check(g.called && g.equal && g.times.calls == 3u, "all-gather" + sz + " " + g.err);
        check(m->foreign == 0, "every reduce launch on its opener's thread" + sz);
    }
}

// Each rank keeps one thread of its own for every job; ranks differ; a job's false and cause come back; no workers,
// no run.
void check_workers() {
    core::RankWorkers w(4u);
    std::vector<std::thread::id> first(4u), again(4u);
    w.all([&first](uint32_t r) { first[r] = std::this_thread::get_id(); });
    std::string err;
    bool        same = w.size() == 4u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        same = same && w.on(r, [&again, r](std::string*) { return (again[r] = std::this_thread::get_id(), true); }, &err);
        same = same && again[r] == first[r] && w.thread_of(r) == first[r] && first[r] != std::this_thread::get_id();
    }
    check(same, "rank jobs stay on one lasting thread a rank " + err);
    bool apart = true;
    for (uint32_t r = 1u; r < 4u; ++r) apart = apart && first[r] != first[0];
    check(apart, "each rank has its own thread");
    const bool ok = w.on(2u, [](std::string* e) { return (*e = "planted", false); }, &err);
    check(!ok && err == "planted", "a job's failure and cause come back (" + err + ")");
    check(!w.on(4u, [](std::string*) { return true; }, &err) && !err.empty(), "rank outside the group refused");
    auto m = make_mesh(2u, 4096u, Wire::kClean, 2000.0);
    if (!m) return;
    m->run.workers = nullptr;
    check(!core::run_allreduce_case(m->run, 4096u, Algo::DirectFullMesh).called, "a run without workers refused");
}

void check_faults(uint32_t ways) {
    const std::string at = " at " + std::to_string(ways);
    for (Algo a : {Algo::DirectFullMesh, Algo::FullMeshScatterGather}) {
        auto m = make_mesh(ways, 65536u, Wire::kFlipByte, 2000.0);
        if (!m) return;
        const core::ExchangeOutcome o = core::run_allreduce_case(m->run, 65536u, a);
        check(m->fault_done && !o.equal && o.bad_rank >= 0, "changed wire byte caught" + at);
    }
    auto       m  = make_mesh(ways, 65536u, Wire::kDropWrite, 100.0);
    const auto t0 = std::chrono::steady_clock::now();
    const core::ExchangeOutcome o = m ? core::run_allreduce_case(m->run, 65536u, Algo::DirectFullMesh)
                                      : core::ExchangeOutcome{};
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    check(m && m->fault_done && !o.called && !o.equal && s < 5.0, "lost write ends on the limit" + at +
                                                                       " in " + std::to_string(s) + " s: " + o.err);
    auto g = make_mesh(ways, 65536u, Wire::kClean, 2000.0);
    if (!g) return;
    g->host.flip_rank                = static_cast<int32_t>(ways - 1u);
    const core::ExchangeOutcome go = core::run_allgather_case(g->run, 65536u);
    check(go.called && !go.equal && go.bad_rank == static_cast<int32_t>(ways - 1u), "all-gather output byte" + at);
}

}  // namespace

int main() {
    check_sum_values();
    check_sizes_and_times();
    check_workers();
    for (uint32_t w : {2u, 4u, 8u}) {
        check_clean(w);
        check_faults(w);
    }
    std::printf("test_core_exchange_probe: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
