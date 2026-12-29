// Core exchange probe: see banz/core/exchange_probe.hpp.
#include "banz/core/exchange_probe.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>

namespace banz::core {

namespace {

using Clock = std::chrono::steady_clock;

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Round to nearest even; the probe's values are finite, so no NaN case.
uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

bool refuse_sizes(const std::string& list, const std::string& why, std::vector<uint32_t>& out, std::string* err) {
    out.clear();
    if (err != nullptr) *err = "size list \"" + list + "\" refused: " + why;
    return false;
}

// What every rank thread of one case shares: start barrier, failure flag and per call stamps.
struct CaseState {
    explicit CaseState(uint32_t ways, uint32_t iters)
        : sync(static_cast<std::ptrdiff_t>(ways)), t0(size_t(ways) * iters), t1(size_t(ways) * iters) {}
    std::barrier<>          sync;
    std::atomic<bool>       failed{false};
    std::atomic<bool>       timed_out{false};
    std::vector<Clock::time_point> t0, t1;
    std::string             err;  // first failing rank's message, written once under the flag
    std::atomic<bool>       err_taken{false};
};

using RankCall = std::function<bool(uint32_t rank, std::string* err)>;

void note_failure(CaseState& st, uint32_t rank, const std::string& err) {
    st.failed.store(true);
    if (err.find("time") != std::string::npos) st.timed_out.store(true);
    if (!st.err_taken.exchange(true)) st.err = "rank " + std::to_string(rank) + ": " + err;
}

// One rank's iterations: all ranks start each call together and stop together after the first failure anywhere.
void rank_loop(CaseState& st, const RankCall& call, uint32_t rank, uint32_t ways, uint32_t iters) {
    for (uint32_t it = 0u; it < iters; ++it) {
        st.sync.arrive_and_wait();
        if (st.failed.load()) return st.sync.arrive_and_drop();
        std::string err;
        st.t0[size_t(it) * ways + rank] = Clock::now();
        const bool ok                   = call(rank, &err);
        st.t1[size_t(it) * ways + rank] = Clock::now();
        if (!ok) note_failure(st, rank, err);
    }
    st.sync.arrive_and_drop();
}

// Runs `call` on every rank `iters` times, each rank on its own lasting worker thread, and adds each call's time
// (first start to last return) to `us`; true when every call returned true.
bool run_ranks(const ExchangeRun& run, uint32_t iters, const RankCall& call, std::vector<double>& us,
               ExchangeOutcome& out) {
    const uint32_t ways = run.workers->size();
    CaseState      st(ways, iters);
    run.workers->all([&st, &call, ways, iters](uint32_t r) { rank_loop(st, call, r, ways, iters); });
    out.timed_out = st.timed_out.load();
    out.err       = st.err;
    if (st.failed.load()) return false;
    for (uint32_t it = 0u; it < iters; ++it) {
        const auto first = std::min_element(st.t0.begin() + it * ways, st.t0.begin() + (it + 1u) * ways);
        const auto last  = std::max_element(st.t1.begin() + it * ways, st.t1.begin() + (it + 1u) * ways);
        us.push_back(std::chrono::duration<double, std::micro>(*last - *first).count());
    }
    return true;
}

// Compares every rank's `bytes` at `va(rank)` with `want(rank)`; the first difference goes into `out`.
bool outputs_equal(const ExchangeRun& run, const std::function<uint64_t(uint32_t)>& va,
                   const std::function<const uint8_t*(uint32_t)>& want, size_t bytes, ExchangeOutcome& out) {
    std::vector<uint8_t> got(bytes);
    for (uint32_t r = 0u; r < run.bufs.size(); ++r) {
        if (!run.mem->get(r, va(r), got.data(), bytes, &out.err)) return false;
        const uint8_t* w = want(r);
        for (size_t i = 0u; i < bytes; ++i) {
            if (got[i] == w[i]) continue;
            out.bad_rank = static_cast<int32_t>(r);
            out.bad_byte = static_cast<int64_t>(i);
            return false;
        }
    }
    return true;
}

bool put_bytes(const ExchangeRun& run, uint32_t rank, uint64_t va, const void* data, size_t bytes, std::string* err) {
    return run.mem->put(rank, va, static_cast<const uint8_t*>(data), bytes, err);
}

// Puts every rank's input at src and zeroes `zero_bytes` at `zero_va(rank)`; returns the inputs.
bool stage_inputs(const ExchangeRun& run, size_t numel, const std::function<uint64_t(uint32_t)>& zero_va,
                  size_t zero_bytes, std::vector<std::vector<uint16_t>>& in, std::string* err) {
    const uint32_t       ways = static_cast<uint32_t>(run.bufs.size());
    std::vector<uint8_t> zero(zero_bytes, 0u);
    in.assign(ways, {});
    for (uint32_t r = 0u; r < ways; ++r) {
        fill_exchange_input(r, numel, in[r]);
        if (!put_bytes(run, r, run.bufs[r].src, in[r].data(), numel * 2u, err) ||
            !put_bytes(run, r, zero_va(r), zero.data(), zero_bytes, err)) {
            return false;
        }
    }
    return true;
}

// The case: stage, one call on every rank, compare, the remaining calls, compare again.
ExchangeOutcome run_case(const ExchangeRun& run, const RankCall& call, const std::function<uint64_t(uint32_t)>& out_va,
                         const std::function<const uint8_t*(uint32_t)>& want, size_t out_bytes) {
    ExchangeOutcome     o{};
    std::vector<double> us;
    if (!run_ranks(run, 1u, call, us, o)) return o;
    o.times = summarize_times(us);
    if (!outputs_equal(run, out_va, want, out_bytes, o)) return (o.called = true, o);
    if (run.iters > 1u && !run_ranks(run, run.iters - 1u, call, us, o)) return o;
    o.called = true;
    o.times  = summarize_times(us);
    o.equal  = outputs_equal(run, out_va, want, out_bytes, o);
    return o;
}

bool run_ok(const ExchangeRun& run, uint32_t bytes, ExchangeOutcome& o) {
    const bool ok = run.coll != nullptr && run.mem != nullptr && run.bufs.size() == run.coll->world_size() &&
                    run.workers != nullptr && run.workers->size() == run.bufs.size() &&
                    run.bufs.size() >= 2u && bytes >= 128u && bytes <= kExchangeProbeMaxBytes && bytes % 128u == 0u &&
                    run.iters >= 1u && run.timeout_ms > 0.0;
    if (!ok) o.err = "exchange probe: bad run (" + std::to_string(run.bufs.size()) + " ranks, " + std::to_string(bytes) + " B)";
    return ok;
}

}  // namespace

// One thread and a one job slot: post waits for a free slot, wait for the job's end.
struct RankWorkers::Worker {
    std::mutex              mu;
    std::condition_variable cv;
    std::function<void()>   job;
    bool                    busy = false, stop = false;
    std::thread             th;

    void loop() {
        for (;;) {
            std::function<void()> j;
            {
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [this] { return stop || job != nullptr; });
                if (job == nullptr) return;
                j = std::move(job);
                job = nullptr;
            }
            j();
            {
                std::lock_guard<std::mutex> l(mu);
                busy = false;
            }
            cv.notify_all();
        }
    }
    void post(std::function<void()> j) {
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [this] { return !busy; });
        job  = std::move(j);
        busy = true;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [this] { return !busy; });
    }
};

RankWorkers::RankWorkers(uint32_t ways) {
    for (uint32_t r = 0u; r < ways; ++r) {
        workers_.push_back(std::make_unique<Worker>());
        Worker* w = workers_.back().get();
        w->th     = std::thread([w] { w->loop(); });
    }
}

RankWorkers::~RankWorkers() {
    for (auto& w : workers_) {
        {
            std::lock_guard<std::mutex> l(w->mu);
            w->stop = true;
        }
        w->cv.notify_all();
        w->th.join();
    }
}

uint32_t RankWorkers::size() const { return static_cast<uint32_t>(workers_.size()); }

std::thread::id RankWorkers::thread_of(uint32_t rank) const {
    return rank < workers_.size() ? workers_[rank]->th.get_id() : std::thread::id{};
}

bool RankWorkers::on(uint32_t rank, const std::function<bool(std::string*)>& job, std::string* err) {
    if (rank >= workers_.size()) {
        if (err != nullptr) *err = "rank " + std::to_string(rank) + " outside a group of " + std::to_string(size());
        return false;
    }
    bool        ok = false;
    std::string why;
    workers_[rank]->post([&] { ok = job(&why); });
    workers_[rank]->wait();
    if (!ok && err != nullptr) *err = why;
    return ok;
}

void RankWorkers::all(const std::function<void(uint32_t)>& job) {
    for (uint32_t r = 0u; r < size(); ++r) workers_[r]->post([&job, r] { job(r); });
    for (auto& w : workers_) w->wait();
}

void fill_exchange_input(uint32_t rank, size_t numel, std::vector<uint16_t>& out) {
    out.resize(numel);
    for (size_t i = 0u; i < numel; ++i) {
        const int   step = static_cast<int>((i * 7u + rank * 13u) % 61u) - 30;
        const float v    = 0.375f * static_cast<float>(rank + 1u) + static_cast<float>(step) * 0.0107421875f;
        out[i]           = f32_to_bf16_bits(v * ((i & 1u) != 0u ? -1.0f : 1.0f));
    }
}

void rank_order_sum_bf16(const std::vector<std::vector<uint16_t>>& in, std::vector<uint16_t>& out) {
    const size_t n = in.empty() ? 0u : in[0].size();
    out.assign(n, 0u);
    for (size_t i = 0u; i < n; ++i) {
        float acc = bf16_bits_to_f32(in[0][i]);
        for (size_t r = 1u; r < in.size(); ++r) acc += bf16_bits_to_f32(in[r][i]);
        out[i] = f32_to_bf16_bits(acc);
    }
}

bool parse_exchange_sizes(const std::string& list, std::vector<uint32_t>& out, std::string* err) {
    out.clear();
    if (list.empty()) return refuse_sizes(list, "empty", out, err);
    size_t pos = 0u;
    while (pos <= list.size()) {
        const size_t end = std::min(list.find(',', pos), list.size());
        if (end == pos || end - pos > 8u) return refuse_sizes(list, "not a list of sizes", out, err);
        uint64_t v = 0u;
        for (size_t i = pos; i < end; ++i) {
            if (list[i] < '0' || list[i] > '9') return refuse_sizes(list, "not a number", out, err);
            v = v * 10u + uint64_t(list[i] - '0');
        }
        if (v == 0u || v % 128u != 0u || v > kExchangeProbeMaxBytes) {
            return refuse_sizes(list, "each size is 128 B to 2 MiB in steps of 128", out, err);
        }
        out.push_back(static_cast<uint32_t>(v));
        pos = end + 1u;
    }
    return true;
}

CallTimes summarize_times(std::vector<double> us) {
    CallTimes t{};
    if (us.empty()) return t;
    std::sort(us.begin(), us.end());
    const auto at = [&us](double q) {  // nearest rank: the ceil(q n)-th smallest
        const size_t k = static_cast<size_t>(std::ceil(q * static_cast<double>(us.size())));
        return us[std::clamp<size_t>(k, 1u, us.size()) - 1u];
    };
    t.calls  = static_cast<uint32_t>(us.size());
    t.min_us = us.front();
    t.p50_us = at(0.5);
    t.p90_us = at(0.9);
    t.max_us = us.back();
    return t;
}

ExchangeOutcome run_allreduce_case(const ExchangeRun& run, uint32_t bytes, DeterministicArAlgorithm algo) {
    ExchangeOutcome o{};
    if (!run_ok(run, bytes, o)) return o;
    const size_t                       numel = bytes / 2u;
    std::vector<std::vector<uint16_t>> in;
    if (!stage_inputs(run, numel, [&run](uint32_t r) { return run.bufs[r].dst; }, bytes, in, &o.err)) return o;
    std::vector<uint16_t> want;
    rank_order_sum_bf16(in, want);
    std::vector<uint64_t> dsts;
    for (const auto& b : run.bufs) dsts.push_back(b.dst);
    const RankCall call = [&run, &dsts, numel, algo](uint32_t r, std::string* err) {
        return run.coll->allreduce_device_bf16_deterministic_rank(r, run.bufs[r].src, run.bufs[r].dst, numel,
                                                                  run.timeout_ms, err, nullptr, dsts.data(), 0ULL, algo);
    };
    const auto* w = reinterpret_cast<const uint8_t*>(want.data());
    return run_case(run, call, [&run](uint32_t r) { return run.bufs[r].dst; }, [w](uint32_t) { return w; }, bytes);
}

ExchangeOutcome run_allgather_case(const ExchangeRun& run, uint32_t bytes) {
    ExchangeOutcome o{};
    if (!run_ok(run, bytes, o)) return o;
    const uint32_t                     ways  = static_cast<uint32_t>(run.bufs.size());
    const size_t                       total = size_t(ways) * bytes;
    std::vector<std::vector<uint16_t>> in;
    if (!stage_inputs(run, bytes / 2u, [&run](uint32_t r) { return run.bufs[r].gather; }, total, in, &o.err)) return o;
    std::vector<uint8_t> want(total);
    for (uint32_t r = 0u; r < ways; ++r) {
        std::memcpy(want.data() + size_t(r) * bytes, in[r].data(), bytes);
        if (!put_bytes(run, r, run.bufs[r].gather + uint64_t(r) * bytes, in[r].data(), bytes, &o.err)) return o;
    }
    const RankCall call = [&run, ways, bytes](uint32_t r, std::string* err) {
        uint64_t send[ge::kMaxWorldSize]{}, peer_dst[ge::kMaxWorldSize]{}, recv_va[ge::kMaxWorldSize]{};
        uint32_t send_b[ge::kMaxWorldSize]{}, recv_b[ge::kMaxWorldSize]{};
        for (uint32_t p = 0u; p < ways; ++p) {
            send[p]     = run.bufs[r].src;
            send_b[p]   = p == r ? 0u : bytes;
            peer_dst[p] = run.bufs[p].gather + uint64_t(r) * bytes;
        }
        return run.coll->alltoall_roce_rank(r, send, send_b, peer_dst, recv_b, recv_va, run.timeout_ms, err);
    };
    const uint8_t* w = want.data();
    return run_case(run, call, [&run](uint32_t r) { return run.bufs[r].gather; }, [w](uint32_t) { return w; }, total);
}

}  // namespace banz::core
