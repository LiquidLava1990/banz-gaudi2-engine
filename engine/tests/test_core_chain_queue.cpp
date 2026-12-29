// core chain/chain_queue.hpp against the launch and drain code both step chains had (oracle: the old bodies word for
// word, in OldQueueA (one step's chain_pending bool, drain on demand, abandon) and OldQueueB (pending count up to two,
// sticky fault)). Same card calls in the same order with the same answers over scripted card results; the submit gate
// table; buckets found alike. Then a host bench: launch plus drain cycles, old against core (printed, M).
#include "banz/core/chain/chain_queue.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

namespace cq = banz::core::chain;

static int g_fail = 0, g_checks = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(c)) {                                                             \
            ++g_fail;                                                           \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c);    \
        }                                                                       \
    } while (0)

struct FakeCard {
    std::vector<std::string> calls;
    std::deque<bool>         answers;  // next results of launch or wait calls; empty = true
    bool next() {
        if (answers.empty()) return true;
        const bool a = answers.front();
        answers.pop_front();
        return a;
    }
    cq::ChainBackend backend() {
        cq::ChainBackend b{};
        b.launch_async_fn = [this](const ::ge::PreparedChain&, std::string* e) {
            calls.push_back("async");
            const bool ok = next();
            if (!ok && e) *e = "card async";
            return ok;
        };
        b.launch_sync_fn = [this](const ::ge::PreparedChain&, double t, std::string* e) {
            calls.push_back("sync " + std::to_string(int(t)));
            const bool ok = next();
            if (!ok && e) *e = "card sync";
            return ok;
        };
        b.wait_chain_fn = [this](double t, std::string* e) {
            calls.push_back("wait " + std::to_string(int(t)));
            const bool ok = next();
            if (!ok && e) *e = "card wait";
            return ok;
        };
        return b;
    }
};

// ---- oracle A: the layered engine's StepRun chain_pending, launch_chain, drain_chains, abandon_step, run_hook mark.
struct OldQueueA {
    const cq::ChainBackend& b;
    double                  t;
    bool                    chain_pending = false;
    int                     host_drains   = 0;
    bool launch(const ::ge::PreparedChain& ch, std::string* err) {
        if (!b.launch_async_fn(ch, err)) return false;
        chain_pending = true;
        return true;
    }
    bool drain(std::string* err) {
        if (!chain_pending) return true;
        if (!b.wait_chain_fn(t, err)) return false;
        chain_pending = false;
        ++host_drains;
        return true;
    }
    void abandon() {
        if (!chain_pending) return;
        std::string drain_err;
        (void)b.wait_chain_fn(t, &drain_err);
        chain_pending = false;
    }
    void mark() { chain_pending = true; }
};

struct NewQueueA {
    const cq::ChainBackend& b;
    double                  t;
    cq::ChainQueue          q{};
    int                     host_drains = 0;
    bool launch(const ::ge::PreparedChain& ch, std::string* err) { return q.launch_async(b, ch, err); }
    bool drain(std::string* err) {
        if (!q.pending()) return true;
        if (!q.drain(b, t, err)) return false;
        ++host_drains;
        return true;
    }
    void abandon() { q.abandon(b, t); }
    void mark() { q.mark_pending(); }
};

// ---- oracle B: the one chain a step engine's wait_steps, submit gate and launches (pending_ up to two, failed_).
struct OldQueueB {
    const cq::ChainBackend& b;
    double                  t;
    unsigned                pending_ = 0;
    bool                    failed_  = false;
    bool wait_steps(std::string* err) {
        if (err) err->clear();
        if (!pending_) return !failed_;
        if (!b.wait_chain_fn(t, err)) {
            failed_ = true;
            if (err && err->empty()) *err = "Direct completion failed after submission";
            return false;
        }
        pending_ = 0;
        return !failed_;
    }
    bool gate(bool defer, std::string* err) const {
        if (failed_ || pending_ >= 2 || (!defer && pending_)) {
            if (err) *err = failed_ ? "Direct queue faulted" : "Drain outstanding Direct steps first";
            return false;
        }
        return true;
    }
    bool launch_async(const ::ge::PreparedChain& ch, std::string* err) {
        if (!b.launch_async_fn(ch, err)) {
            failed_ = true;
            if (err && err->empty()) *err = "Direct asynchronous launch failed";
            return false;
        }
        ++pending_;
        return true;
    }
    bool launch_sync(const ::ge::PreparedChain& ch, std::string* err) {
        if (!b.launch_sync_fn(ch, t, err)) {
            if (err && err->empty()) *err = "Block launch failed after submission";
            return false;
        }
        return true;
    }
    void clear() {
        if (pending_) (void)wait_steps(nullptr);
        pending_ = 0;
        failed_  = false;
    }
};

struct NewQueueB {
    const cq::ChainBackend& b;
    double                  t;
    cq::ChainQueue          q{};
    bool wait_steps(std::string* err) {
        if (err) err->clear();
        if (!q.pending()) return !q.faulted();
        if (!q.wait_all(b, t, err)) {
            q.fault();
            if (err && err->empty()) *err = "Direct completion failed after submission";
            return false;
        }
        return !q.faulted();
    }
    bool gate(bool defer, std::string* err) const {
        if (!q.may_submit(2u, defer)) {
            if (err) *err = q.faulted() ? "Direct queue faulted" : "Drain outstanding Direct steps first";
            return false;
        }
        return true;
    }
    bool launch_async(const ::ge::PreparedChain& ch, std::string* err) {
        if (!q.launch_async(b, ch, err)) {
            q.fault();
            if (err && err->empty()) *err = "Direct asynchronous launch failed";
            return false;
        }
        return true;
    }
    bool launch_sync(const ::ge::PreparedChain& ch, std::string* err) {
        if (!q.launch_sync(b, ch, t, err)) {
            if (err && err->empty()) *err = "Block launch failed after submission";
            return false;
        }
        return true;
    }
    void clear() {
        if (q.pending()) (void)wait_steps(nullptr);
        q.reset();
    }
};

// Every program of ops (0 launch, 1 drain, 2 abandon, 3 mark) over every answer pattern of 4 card calls.
static void test_layered_equal() {
    const ::ge::PreparedChain ch{};
    for (unsigned prog = 0; prog < 256u; ++prog) {
        for (unsigned pat = 0; pat < 16u; ++pat) {
            FakeCard fo, fn;
            for (unsigned k = 0; k < 4u; ++k) fo.answers.push_back(((pat >> k) & 1u) == 0u);
            fn.answers = fo.answers;
            const auto bo = fo.backend(), bn = fn.backend();
            OldQueueA o{bo, 4000.0};
            NewQueueA n{bn, 4000.0};
            bool      diverged = false;
            for (unsigned s = 0; s < 4u; ++s) {
                std::string eo, en;
                bool ro = true, rn = true;
                switch ((prog >> (2u * s)) & 3u) {
                    case 0: ro = o.launch(ch, &eo); rn = n.launch(ch, &en); break;
                    case 1: ro = o.drain(&eo); rn = n.drain(&en); break;
                    case 2: o.abandon(); n.abandon(); break;
                    default: o.mark(); n.mark(); break;
                }
                CHECK(ro == rn);
                CHECK(eo == en);
                // Review 4: an abandon whose wait failed keeps its chains counted and faults the queue (the old body
                // cleared them); the step that abandoned ends there, so the oracle stops at that point.
                if (n.q.faulted()) {
                    diverged = true;
                    CHECK(n.q.pending() != 0u && !n.q.may_submit(8u, true));
                    break;
                }
                CHECK(o.chain_pending == (n.q.pending() != 0u));
            }
            if (!diverged) {
                CHECK(fo.calls == fn.calls);
                CHECK(o.host_drains == n.host_drains);
            }
        }
    }
}

// Every program of ops (0 gate+async keep, 1 gate+async now, 2 wait, 3 sync, 4 clear) of length 4 over answers.
static void test_one_chain_equal() {
    const ::ge::PreparedChain ch{};
    for (unsigned prog = 0; prog < 625u; ++prog) {
        for (unsigned pat = 0; pat < 16u; ++pat) {
            FakeCard fo, fn;
            for (unsigned k = 0; k < 4u; ++k) fo.answers.push_back(((pat >> k) & 1u) == 0u);
            fn.answers = fo.answers;
            const auto bo = fo.backend(), bn = fn.backend();
            OldQueueB o{bo, 5000.0};
            NewQueueB n{bn, 5000.0};
            unsigned p = prog;
            for (unsigned s = 0; s < 4u; ++s, p /= 5u) {
                std::string eo, en;
                bool ro = true, rn = true;
                switch (p % 5u) {
                    case 0:
                    case 1: {
                        const bool keep = (p % 5u) == 0u;
                        ro = o.gate(keep, &eo) && o.launch_async(ch, &eo);
                        rn = n.gate(keep, &en) && n.launch_async(ch, &en);
                        break;
                    }
                    case 2: ro = o.wait_steps(&eo); rn = n.wait_steps(&en); break;
                    case 3: ro = o.launch_sync(ch, &eo); rn = n.launch_sync(ch, &en); break;
                    default: o.clear(); n.clear(); break;
                }
                CHECK(ro == rn);
                CHECK(eo == en);
                CHECK(o.pending_ == n.q.pending());
                CHECK(o.failed_ == n.q.faulted());
            }
            CHECK(fo.calls == fn.calls);
        }
    }
}

static void test_gate_table() {
    cq::ChainQueue q{};
    CHECK(q.may_submit(2u, false) && q.may_submit(2u, true));
    q.mark_pending();
    CHECK(q.pending() == 1u && !q.may_submit(2u, false) && q.may_submit(2u, true) && !q.may_submit(1u, true));
    q.mark_pending();
    CHECK(q.pending() == 1u);
    q.fault();
    CHECK(!q.may_submit(2u, true) && q.faulted());
    q.reset();
    CHECK(q.pending() == 0u && !q.faulted() && q.may_submit(1u, false));
}

struct S {
    bool ready = false;
};

static void test_find_bucket() {
    cq::BucketMap<uint32_t, S> m;
    m[8] = std::make_unique<S>(S{true});
    m[16] = std::make_unique<S>(S{false});
    m[24] = nullptr;
    const auto ready = [](const S& s) { return s.ready; };
    const auto any = [](const S&) { return true; };
    CHECK(cq::find_bucket(m, 8u, ready) == m[8].get());
    CHECK(cq::find_bucket(m, 16u, ready) == nullptr);
    CHECK(cq::find_bucket(m, 16u, any) == m[16].get());
    CHECK(cq::find_bucket(m, 24u, any) == nullptr);
    CHECK(cq::find_bucket(m, 32u, any) == nullptr);
}

template <typename Fn>
static double ns_per(Fn&& fn, int n) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) fn();
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / n;
}

// Host bench: one launch plus one drain a cycle through a card that answers at once (best of 5 runs each).
static void bench() {
    cq::ChainBackend b{};
    b.launch_async_fn = [](const ::ge::PreparedChain&, std::string*) { return true; };
    b.wait_chain_fn = [](double, std::string*) { return true; };
    const ::ge::PreparedChain ch{};
    constexpr int kN = 2000000;
    double best_old_a = 1e9, best_new_a = 1e9, best_old_b = 1e9, best_new_b = 1e9;
    for (int r = 0; r < 5; ++r) {
        OldQueueA oa{b, 1.0};
        NewQueueA na{b, 1.0};
        OldQueueB ob{b, 1.0};
        NewQueueB nb{b, 1.0};
        best_old_a = std::min(best_old_a, ns_per([&] { (void)oa.launch(ch, nullptr); (void)oa.drain(nullptr); }, kN));
        best_new_a = std::min(best_new_a, ns_per([&] { (void)na.launch(ch, nullptr); (void)na.drain(nullptr); }, kN));
        best_old_b = std::min(best_old_b, ns_per([&] {
            (void)(ob.gate(true, nullptr) && ob.launch_async(ch, nullptr)); (void)ob.wait_steps(nullptr); }, kN));
        best_new_b = std::min(best_new_b, ns_per([&] {
            (void)(nb.gate(true, nullptr) && nb.launch_async(ch, nullptr)); (void)nb.wait_steps(nullptr); }, kN));
    }
    std::printf("BENCH layered launch+drain ns: old %.2f core %.2f\n", best_old_a, best_new_a);
    std::printf("BENCH one chain gate+launch+wait ns: old %.2f core %.2f\n", best_old_b, best_new_b);
}

// Review 4: a failed abandon keeps the chain counted, faults the queue (no new step may go) and says so; a later drain
// waits for the stuck chain again; a good abandon clears it as before.
static void test_abandon_fault() {
    const ::ge::PreparedChain ch{};
    FakeCard                  f;
    f.answers = {true, false, true};
    const auto     b = f.backend();
    cq::ChainQueue q{};
    CHECK(q.launch_async(b, ch, nullptr));
    CHECK(!q.abandon(b, 10.0));
    CHECK(q.pending() == 1u && q.faulted() && !q.may_submit(8u, true));
    CHECK(q.drain(b, 10.0, nullptr) && q.pending() == 0u && q.faulted());
    CHECK(f.calls == std::vector<std::string>({"async", "wait 10", "wait 10"}));
    FakeCard g;
    const auto     gb = g.backend();
    cq::ChainQueue ok{};
    CHECK(ok.launch_async(gb, ch, nullptr) && ok.abandon(gb, 10.0) && ok.pending() == 0u && !ok.faulted());
}

// q4attn: work another part puts on the same ordered queue with a known completion target (a resident attention plan's
// packets, a KV write group CCB) is in flight like a chain: the next drain waits for the chains and then for that
// target, once; a hook only queue still waits; a card without a target wait refuses (stays pending, says why); a failed
// ordered submit marks nothing; abandon waits for the target too. mark_pending without a target (DeepSeek's elided hook
// drain) never asks the target wait.
static cq::ChainBackend ordered_backend(FakeCard& f, bool with_target_wait) {
    cq::ChainBackend b = f.backend();
    b.submit_ccb_fn    = [&f](const std::vector<uint8_t>& pkt, uint64_t* target, std::string* e) {
        f.calls.push_back("ccb " + std::to_string(pkt.size()));
        const bool ok = f.next();
        if (!ok && e) *e = "card ccb";
        if (ok && target) *target = 100u + f.calls.size();
        return ok;
    };
    if (with_target_wait) {
        b.wait_target_fn = [&f](uint64_t t, double ms, std::string* e) {
            f.calls.push_back("target " + std::to_string(t) + " " + std::to_string(int(ms)));
            const bool ok = f.next();
            if (!ok && e) *e = "card target";
            return ok;
        };
    }
    return b;
}

static void test_ordered_hook() {
    const ::ge::PreparedChain ch{};
    const std::vector<uint8_t> pkt(256u, 0u);
    {
        FakeCard       f;
        const auto     b = ordered_backend(f, true);
        cq::ChainQueue q{};
        CHECK(q.launch_async(b, ch, nullptr) && q.launch_ordered_ccb(b, pkt, nullptr) && q.launch_async(b, ch, nullptr));
        CHECK(q.pending() == 2u && q.hook_target() == 102u);
        CHECK(q.drain(b, 10.0, nullptr) && q.pending() == 0u && q.hook_target() == 0u);
        CHECK(f.calls == std::vector<std::string>({"async", "ccb 256", "async", "wait 10", "target 102 10"}));
        CHECK(q.drain(b, 10.0, nullptr) && f.calls.size() == 5u);
    }
    {
        FakeCard       f;
        const auto     b = ordered_backend(f, true);
        cq::ChainQueue q{};
        CHECK(q.launch_ordered_ccb(b, pkt, nullptr) && q.pending() == 1u);
        CHECK(q.drain(b, 10.0, nullptr) && f.calls == std::vector<std::string>({"ccb 256", "wait 10", "target 101 10"}));
    }
    {
        FakeCard       f;
        const auto     b = ordered_backend(f, false);
        cq::ChainQueue q{};
        std::string    err;
        CHECK(q.launch_ordered_ccb(b, pkt, nullptr));
        CHECK(!q.drain(b, 10.0, &err) && q.pending() == 1u && err.find("wait_target_fn") != std::string::npos);
    }
    {
        FakeCard f;
        f.answers = {false};
        const auto     b = ordered_backend(f, true);
        cq::ChainQueue q{};
        std::string    err;
        CHECK(!q.launch_ordered_ccb(b, pkt, &err) && q.pending() == 0u && q.hook_target() == 0u && err == "card ccb");
        cq::ChainBackend none = f.backend();
        CHECK(!q.launch_ordered_ccb(none, pkt, &err) && err.find("submit_ccb_fn") != std::string::npos);
    }
    {
        FakeCard f;
        f.answers = {true, true, false};
        const auto     b = ordered_backend(f, true);
        cq::ChainQueue q{};
        CHECK(q.launch_ordered_ccb(b, pkt, nullptr));
        CHECK(!q.abandon(b, 10.0) && q.faulted() && q.pending() == 1u);
        CHECK(f.calls == std::vector<std::string>({"ccb 256", "wait 10", "target 101 10"}));
    }
    {
        FakeCard       f;
        const auto     b = ordered_backend(f, true);
        cq::ChainQueue q{};
        q.mark_pending();
        CHECK(q.drain(b, 10.0, nullptr) && f.calls == std::vector<std::string>({"wait 10"}));
    }
}

int main() {
    test_ordered_hook();
    test_abandon_fault();
    test_layered_equal();
    test_one_chain_equal();
    test_gate_table();
    test_find_bucket();
    bench();
    std::printf("SUMMARY core_chain_queue checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
