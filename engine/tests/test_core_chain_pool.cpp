// Core chain pool budget (engine/include/banz/core/chain_pool_budget.hpp) on fake cards, no card needed.
//
// The live fault (web GW_DSV41_CHAIN_POOL_EXHAUSTED): an attention-like cache (count cap, frees only on its own
// failed prepare), an indexer-like cache (cap 1,024), an uncapped hook cache with no evict path and the executor's
// cache share one host pool; after it fills, the hook's prepare fails mid-step on one rank and the others wait.
// Each fake card has a pool that counts size classes (as the allocator does), a launch counter whose launches finish
// a step late unless waited for, and a budget. Every check below names what it proves:
//   fill:        four ranks run far past the fill point (images 43 KB to 407 KB) with no refused hook prepare and no
//                step failure, the pool freed before it is full (no allocation refused at all).
//   in flight:   no chain is freed while in flight on its card or held by the running step, on any rank; a holder
//                shared by all four cards frees only chains of the card that asked.
//   classes:     the bound counts the pool's size classes, not image bytes.
//   planted:     one refused allocation on rank 0 only is retried after freeing; all ranks finish every step.
//   exhausted:   a step that needs more than the pool on rank 0 only: its hook runs without a kept chain, one error
//                line, no rank waits past the bound, and the next steps run on every rank.
//   drainers:    with every idle chain gone, the step's room maker (drain, then free) gives the room.
//   no step:     before any step opens, nothing is freed (as without the budget).
//   chain map:   a keyed cache tied with tie_chain_map (as the model caches) is freed by the budget, hot chain kept.
//   keep or temp: a hook prepare on a full pool runs its ops once with no kept image, any other failure stays one.
//   step cost:   host microseconds of a step of 600 kept chain uses, without and with the budget.
// Usage: test_core_chain_pool [steps]
#include "banz/core/chain_pool_budget.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using banz::core::ChainHolder;
using banz::core::ChainHolderLink;
using banz::core::ChainPoolBudget;
using banz::core::IdleChain;
using Clock = std::chrono::steady_clock;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    } else {
        std::printf("[ok] %s\n", what.c_str());
    }
    std::fflush(stdout);
}

constexpr uint64_t kKiB = 1024u;
constexpr uint64_t kMiB = 1024u * kKiB;

// The allocator's size class: 4 KiB granules up to 64 KiB, then quarter steps of the power of two below.
uint64_t size_class(uint64_t b) {
    if (b <= 64u * kKiB) return (b + 4u * kKiB - 1u) / (4u * kKiB) * (4u * kKiB);
    uint64_t p = 64u * kKiB;
    while (p * 2u <= b) p *= 2u;
    const uint64_t q = p / 4u;
    return (b + q - 1u) / q * q;
}

// A chain image of 43 KB to 407 KB from its key.
uint64_t image_bytes(uint64_t key) {
    const uint64_t h = (key * 0x9E3779B97F4A7C15ull) >> 20u;
    return 43u * 1000u + h % (364u * 1000u + 1u);
}

class FakePool final : public banz::core::PoolGauge {
public:
    explicit FakePool(uint64_t total) : total_(total) {}
    bool read(uint64_t& t, uint64_t& f) const noexcept override {
        t = total_;
        f = total_ - used_;
        return true;
    }
    bool alloc(uint64_t cls) {
        if (refuse_next > 0) {
            --refuse_next;
            ++refused;
            return false;
        }
        if (used_ + cls > total_) {
            ++refused;
            return false;
        }
        used_ += cls;
        peak = std::max(peak, used_);
        return true;
    }
    void     free(uint64_t cls) { used_ -= cls; }
    uint64_t used() const { return used_; }
    uint64_t total() const { return total_; }

    int      refuse_next = 0;  // planted refusals, whatever the room
    uint64_t refused     = 0u;
    uint64_t peak        = 0u;

private:
    uint64_t total_;
    uint64_t used_ = 0u;
};

// Launches finish one step late unless waited for (async chains).
class FakeClock final : public banz::core::DeviceClock {
public:
    uint64_t submitted() const noexcept override { return sub; }
    bool     wait_done(uint64_t t) noexcept override {
        if (t > sub) return false;
        done = std::max(done, t);
        return true;
    }
    uint64_t sub  = 0u;
    uint64_t done = 0u;
};

struct Chain {
    uint64_t cls      = 0u;
    uint64_t target   = 0u;  // the launch that last ran it
    uint64_t use_step = 0u;
    bool     in_hand  = false;
};

// One card: pool, clock, budget, and the checks every drop runs.
struct FakeCard {
    explicit FakeCard(uint64_t pool_bytes, int rank)
        : pool(pool_bytes),
          budget(std::make_shared<ChainPoolBudget>(&pool, &clock, banz::core::ChainPoolLimits{},
                                                   "fake card " + std::to_string(rank))) {}
    FakePool                         pool;
    FakeClock                        clock;
    std::shared_ptr<ChainPoolBudget> budget;
    uint64_t                         dropped_in_flight = 0u;
    uint64_t                         dropped_in_hand   = 0u;
    uint64_t                         steps_done        = 0u;

    bool new_chain(uint64_t key, Chain& out) {
        const uint64_t cls = size_class(image_bytes(key));
        if (!budget->place(cls, [&] { return pool.alloc(cls); })) return false;
        out = Chain{cls, 0u, budget->step(), true};
        return true;
    }
    void use(Chain& c) {
        c.use_step = budget->step();
        c.in_hand  = true;
        c.target   = ++clock.sub;
    }
    void free_chain(const Chain& c) {
        dropped_in_flight += c.target > clock.done ? 1u : 0u;
        dropped_in_hand += c.in_hand ? 1u : 0u;
        pool.free(c.cls);
    }
};

// A cache of kept chains with today's own policy: an optional count cap and, optionally, its own least recently used
// eviction when its prepare fails (attention-like); without it a failed prepare is the step's failure (hook-like).
class FakeCache {
public:
    FakeCache(FakeCard& card, size_t cap, bool self_evict) : card_(card), cap_(cap), self_evict_(self_evict) {
        link_.attach(card.budget, [this](uint64_t before, std::vector<IdleChain>& out) { list(before, out); },
                     [this](uint64_t key) { return drop(key); });
    }
    // The chain of `key`, kept or new; false when it could not be prepared.
    bool use(uint64_t key) {
        auto it = chains_.find(key);
        if (it == chains_.end()) {
            if (cap_ > 0u && chains_.size() >= cap_) evict_own();
            Chain c{};
            while (!card_.new_chain(key, c)) {
                if (!self_evict_ || !evict_own()) return false;
            }
            it = chains_.emplace(key, c).first;
        }
        card_.use(it->second);
        return true;
    }
    void end_step() {
        for (auto& [k, c] : chains_) c.in_hand = false;
    }
    size_t size() const { return chains_.size(); }

private:
    void list(uint64_t before, std::vector<IdleChain>& out) {
        for (const auto& [k, c] : chains_) {
            if (c.use_step < before) out.push_back(IdleChain{c.use_step, k, nullptr, nullptr});
        }
    }
    bool drop(uint64_t key) {
        const auto it = chains_.find(key);
        if (it == chains_.end()) return false;
        card_.free_chain(it->second);
        chains_.erase(it);
        return true;
    }
    // Today's own eviction: its least recently used chain not held by the step, after waiting for the card.
    bool evict_own() {
        auto victim = chains_.end();
        for (auto it = chains_.begin(); it != chains_.end(); ++it) {
            const bool older = victim == chains_.end() || it->second.use_step < victim->second.use_step;
            if (!it->second.in_hand && older) victim = it;
        }
        if (victim == chains_.end()) return false;
        card_.clock.done = card_.clock.sub;
        return drop(victim->first);
    }

    FakeCard&                    card_;
    size_t                       cap_;
    bool                         self_evict_;
    std::map<uint64_t, Chain>    chains_;
    ChainHolderLink              link_;
};

// The executor-like holder: one for every card (as the executor's cache spans cards), chains held while a step
// references them (refs), freed only on their own card.
class SharedExecHolder final : public ChainHolder {
public:
    struct Entry {
        FakeCard* card = nullptr;
        Chain     c;
        int       refs = 0;
    };
    void add_card(FakeCard& card) { card.budget->add_holder(this); }
    // The chain of `key` on `card`, referenced by the step; prepared outside the lock (the budget may call back).
    bool use(FakeCard& card, uint64_t key) {
        const uint64_t k = key ^ (reinterpret_cast<uintptr_t>(&card) << 8u);
        std::unique_lock<std::mutex> lock(mu_);
        auto it = entries_.find(k);
        if (it == entries_.end()) {
            lock.unlock();
            Chain      c{};
            const bool ok = card.new_chain(key, c);
            lock.lock();
            if (!ok) return false;
            it = entries_.emplace(k, Entry{&card, c, 0}).first;
        }
        card.use(it->second.c);
        it->second.refs = 1;
        return true;
    }
    // The step lets go of its references on `card`.
    void end_step(FakeCard& card) {
        const std::lock_guard<std::mutex> lock(mu_);
        for (auto& [k, e] : entries_) {
            if (e.card != &card) continue;
            e.refs      = 0;
            e.c.in_hand = false;
        }
    }
    // The room maker after a drain: every chain on `card` no step references, whatever its last step.
    uint64_t free_unreferenced(FakeCard& card) {
        const std::lock_guard<std::mutex> lock(mu_);
        uint64_t n = 0u;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second.card != &card || it->second.refs != 0) {
                ++it;
                continue;
            }
            card.free_chain(it->second.c);
            it = entries_.erase(it);
            ++n;
        }
        return n;
    }
    void list_idle(const ChainPoolBudget& b, uint64_t before, std::vector<IdleChain>& out) override {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const auto& [k, e] : entries_) {
            const bool idle = e.refs == 0 && e.c.use_step < before;
            if (e.card->budget.get() == &b && idle) out.push_back(IdleChain{e.c.use_step, k, e.card, this});
        }
    }
    bool drop(const IdleChain& c) noexcept override {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = entries_.find(c.key);
        if (it == entries_.end() || it->second.refs != 0) return false;
        wrong_card += it->second.card != c.scope ? 1u : 0u;
        it->second.card->free_chain(it->second.c);
        entries_.erase(it);
        return true;
    }
    uint64_t wrong_card = 0u;

private:
    std::mutex                 mu_;
    std::map<uint64_t, Entry>  entries_;
};

// The ranks' end of step: every rank waits for the others, at most `bound`; a rank that never comes is a hang.
class StepBarrier {
public:
    explicit StepBarrier(int ranks) : ranks_(ranks) {}
    bool arrive(std::chrono::milliseconds bound, double& waited_ms) {
        const auto t0 = Clock::now();
        std::unique_lock<std::mutex> lock(mu_);
        const uint64_t gen = gen_;
        if (++in_ == ranks_) {
            in_ = 0;
            ++gen_;
            cv_.notify_all();
            waited_ms = 0.0;
            return true;
        }
        const bool ok = cv_.wait_for(lock, bound, [&] { return gen_ != gen; });
        waited_ms     = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return ok;
    }

private:
    std::mutex              mu_;
    std::condition_variable cv_;
    int                     ranks_;
    int                     in_  = 0;
    uint64_t                gen_ = 0u;
};

// One rank's caches over its card, as the live engine has them.
struct RankWorld {
    RankWorld(FakeCard& c, SharedExecHolder& e)
        : card(c), exec(e), attn(c, 16384u, true), idx(c, 1024u, true), hook(c, 0u, false) {}
    FakeCard&         card;
    SharedExecHolder& exec;
    FakeCache         attn;
    FakeCache         idx;
    FakeCache         hook;
    uint64_t          hook_failures = 0u;  // hook prepares refused: the live fault
    uint64_t          fallbacks     = 0u;  // hook ops run without a kept chain
    uint64_t          step_failures = 0u;

    // One step: long-prompt attention tiles (mostly new), an index chain, a combine hook chain, executor segments.
    bool step(uint64_t s, uint32_t extra_hook) {
        banz::core::StepScope scope(card.budget.get());
        bool ok = true;
        for (uint64_t i = 0u; i < 4u; ++i) ok = attn.use(s * 4u + i) && ok;
        ok = idx.use(1000000u + s / 2u) && ok;
        for (uint64_t i = 0u; i <= extra_hook; ++i) {
            if (hook.use(2000000u + s * 1000u + i)) continue;
            ++hook_failures;  // live: the step fails here; the fix's hook runs the op without a kept chain
            ++fallbacks;
        }
        for (uint64_t i = 0u; i < 3u; ++i) ok = exec.use(card, (s * 3u + i) % 50u) && ok;
        attn.end_step();
        idx.end_step();
        hook.end_step();
        exec.end_step(card);
        card.steps_done += 1u;
        step_failures += ok ? 0u : 1u;
        return ok;
    }
};

struct World {
    explicit World(uint64_t pool_bytes) {
        for (int r = 0; r < 4; ++r) cards.push_back(std::make_unique<FakeCard>(pool_bytes, r));
        for (auto& c : cards) exec.add_card(*c);
        for (auto& c : cards) ranks.push_back(std::make_unique<RankWorld>(*c, exec));
    }
    std::vector<std::unique_ptr<FakeCard>>  cards;
    SharedExecHolder                        exec;
    std::vector<std::unique_ptr<RankWorld>> ranks;
};

// Runs `steps` steps on four rank threads with a step barrier; `plant(rank, step)` returns extra hook chains.
struct RunResult {
    double   max_wait_ms = 0.0;
    uint64_t timeouts    = 0u;
};
template <typename Plant>
RunResult run_ranks(World& w, uint64_t steps, Plant&& plant) {
    StepBarrier             bar(4);
    std::vector<RunResult>  res(4);
    std::vector<std::thread> th;
    for (int r = 0; r < 4; ++r) {
        th.emplace_back([&, r] {
            for (uint64_t s = 0u; s < steps; ++s) {
                (void)w.ranks[size_t(r)]->step(s, plant(r, s));
                double waited = 0.0;
                if (!bar.arrive(std::chrono::milliseconds(2000), waited)) ++res[size_t(r)].timeouts;
                res[size_t(r)].max_wait_ms = std::max(res[size_t(r)].max_wait_ms, waited);
            }
        });
    }
    for (auto& t : th) t.join();
    RunResult all{};
    for (const auto& x : res) {
        all.max_wait_ms = std::max(all.max_wait_ms, x.max_wait_ms);
        all.timeouts += x.timeouts;
    }
    return all;
}

uint64_t sum(const World& w, uint64_t (*f)(const RankWorld&)) {
    uint64_t n = 0u;
    for (const auto& r : w.ranks) n += f(*r);
    return n;
}

void check_fill(uint64_t steps) {
    World           w(16u * kMiB);
    const RunResult rr = run_ranks(w, steps, [](int, uint64_t) { return 0u; });
    uint64_t placed = 0u, evicted = 0u, refused = 0u, peak = 0u;
    for (const auto& c : w.cards) {
        const auto st = c->budget->stats();
        placed += st.placed;
        evicted += st.evicted;
        refused += c->pool.refused;
        peak = std::max(peak, c->pool.peak);
    }
    check(placed > 20u * 4u * (16u * kMiB) / (407u * 1000u),
          "fill: " + std::to_string(placed) + " images placed on 4 cards of 16 MiB, far past the fill point");
    check(sum(w, [](const RankWorld& r) { return r.hook_failures; }) == 0u,
          "fill: no hook prepare refused (the live fault): " +
              std::to_string(sum(w, [](const RankWorld& r) { return r.hook_failures; })));
    check(sum(w, [](const RankWorld& r) { return r.step_failures; }) == 0u && rr.timeouts == 0u,
          "fill: every step finished on every rank, no barrier wait timed out");
    check(refused == 0u && evicted > 0u && peak <= 16u * kMiB,
          "fill: the pool was freed before it was full (" + std::to_string(evicted) + " chains freed, " +
              std::to_string(refused) + " allocations refused, peak " + std::to_string(peak / kKiB) + " KiB)");
    uint64_t in_flight = 0u, in_hand = 0u;
    for (const auto& c : w.cards) {
        in_flight += c->dropped_in_flight;
        in_hand += c->dropped_in_hand;
    }
    check(in_flight == 0u && in_hand == 0u && w.exec.wrong_card == 0u,
          "in flight: no chain freed in flight (" + std::to_string(in_flight) + ") or held by the step (" +
              std::to_string(in_hand) + "), none on another card (" + std::to_string(w.exec.wrong_card) + ")");
}

// Images of 65 KiB + 1 B take an 80 KiB class: at 80 % of the pool in image bytes the classes already pass 85 %.
// A holder of fixed-size chains, so the first eviction point is exact.
class FixedHolder final : public ChainHolder {
public:
    FixedHolder(FakeCard& card, uint64_t img) : card_(card), cls_(size_class(img)) { card.budget->add_holder(this); }
    bool add() {
        banz::core::StepScope s(card_.budget.get());
        if (!card_.budget->place(cls_, [&] { return card_.pool.alloc(cls_); })) return false;
        held_.emplace(next_++, card_.budget->step());
        return true;
    }
    void list_idle(const ChainPoolBudget&, uint64_t before, std::vector<IdleChain>& out) override {
        for (const auto& [k, st] : held_) {
            if (st < before) out.push_back(IdleChain{st, k, nullptr, this});
        }
    }
    bool drop(const IdleChain& c) noexcept override {
        if (held_.erase(c.key) == 0u) return false;
        card_.pool.free(cls_);
        return true;
    }
    size_t held() const { return held_.size(); }

private:
    FakeCard&                    card_;
    uint64_t                     cls_;
    uint64_t                     next_ = 0u;
    std::map<uint64_t, uint64_t> held_;
};

void check_classes() {
    FakeCard       card(2u * kMiB, 0);
    const uint64_t img = 65u * kKiB + 1u, cls = size_class(img);
    FixedHolder    h(card, img);
    uint64_t       held_at_first = 0u;
    for (int k = 0; k < 40 && held_at_first == 0u; ++k) {
        const uint64_t before = h.held(), passes = card.budget->stats().room_passes;
        if (!h.add()) break;
        if (card.budget->stats().room_passes > passes) held_at_first = before;
    }
    const uint64_t img_share = held_at_first * img * 100u / (2u * kMiB);
    check(cls == 80u * kKiB && held_at_first > 0u && img_share < 75u && card.pool.refused == 0u,
          "classes: chains freed at " + std::to_string(held_at_first) + " images of 65 KiB, " +
              std::to_string(img_share) + " % of the pool in image bytes, as their 80 KiB classes pass 85 %");
}

void check_planted() {
    World w(16u * kMiB);
    (void)run_ranks(w, 400u, [](int, uint64_t) { return 0u; });
    w.cards[0]->pool.refuse_next = 1;
    const RunResult rr = run_ranks(w, 50u, [](int, uint64_t) { return 0u; });
    const auto st0 = w.cards[0]->budget->stats();
    const auto st1 = w.cards[1]->budget->stats();
    check(st0.retries >= 1u && st1.retries == 0u && w.ranks[0]->hook_failures == 0u &&
              w.ranks[0]->step_failures == 0u && rr.timeouts == 0u,
          "planted: one refusal on rank 0 only is retried after freeing (retries " + std::to_string(st0.retries) +
              "), every rank finishes every step");
}

void check_exhausted() {
    World w(16u * kMiB);
    (void)run_ranks(w, 100u, [](int, uint64_t) { return 0u; });
    const uint64_t   fall0 = w.ranks[0]->fallbacks;
    const RunResult  rr    = run_ranks(w, 1u, [](int r, uint64_t) { return r == 0 ? 120u : 0u; });
    const auto       st    = w.cards[0]->budget->stats();
    check(st.exhausted > 0u && w.ranks[0]->fallbacks > fall0 && w.ranks[1]->fallbacks == 0u,
          "exhausted: rank 0's step needs more than its pool; " + std::to_string(w.ranks[0]->fallbacks - fall0) +
              " hook ops run without a kept chain (error lines at the 1st, 2nd, 4th ... time only), other ranks none");
    check(rr.timeouts == 0u && rr.max_wait_ms < 1000.0,
          "exhausted: no rank waited past the bound (most " + std::to_string(rr.max_wait_ms) + " ms)");
    const uint64_t   ex0   = st.exhausted;
    const uint64_t   fail0 = sum(w, [](const RankWorld& r) { return r.step_failures + r.hook_failures; });
    const RunResult  rr2   = run_ranks(w, 100u, [](int, uint64_t) { return 0u; });
    const uint64_t   ex1   = w.cards[0]->budget->stats().exhausted;
    const uint64_t   fail1 = sum(w, [](const RankWorld& r) { return r.step_failures + r.hook_failures; });
    check(ex1 == ex0 && rr2.timeouts == 0u && fail1 == fail0,
          "exhausted: the next 100 steps run on every rank with no refusal (" + std::to_string(ex1 - ex0) +
              " more full pools, " + std::to_string(fail1 - fail0) + " more failures)");
}

void check_drainer() {
    FakeCard  card(1u * kMiB, 0);
    SharedExecHolder exec;
    exec.add_card(card);
    bool                  drained = false;
    banz::core::StepScope s(card.budget.get());
    const uint64_t        tok = card.budget->add_drainer([&] {
        drained         = true;
        card.clock.done = card.clock.sub;  // the drain: every launch of the step finished
        exec.end_step(card);               // ... so the step references none of them any more
        return exec.free_unreferenced(card) > 0u;
    });
    uint64_t ok = 0u;
    for (uint64_t k = 0u; k < 12u; ++k) ok += exec.use(card, k) ? 1u : 0u;
    card.budget->remove_drainer(tok);
    check(drained && ok == 12u && card.dropped_in_flight == 0u,
          "drainers: with no idle chain the step's room maker drains and frees (" + std::to_string(ok) + " of 12)");
}

void check_no_step() {
    FakeCard  card(1u * kMiB, 0);
    FakeCache c(card, 0u, false);
    uint64_t  ok = 0u;
    for (uint64_t k = 0u; k < 12u; ++k) ok += c.use(k) ? 1u : 0u;
    check(card.budget->stats().evicted == 0u && ok < 12u,
          "no step: nothing freed before a step opens (" + std::to_string(ok) + " of 12 placed)");
}

// A keyed chain cache as the attention, indexer and Direct-RX caches keep theirs, tied with tie_chain_map.
struct MapChain {
    uint64_t cls = 0u;
    bool     valid() const { return cls != 0u; }
};
struct MapEntry {
    MapChain ch{};
    uint64_t use_step = 0u;
};

void check_chain_map() {
    FakeCard                               card(2u * kMiB, 0);
    std::unordered_map<uint64_t, MapEntry> chains;
    ChainHolderLink                        link;
    uint64_t                               freed = 0u;
    banz::core::tie_chain_map(link, card.budget, chains, [&](MapChain& ch) {
        card.pool.free(ch.cls);
        ch.cls = 0u;
        ++freed;
    });
    const uint64_t cls = size_class(100u * kKiB);
    uint64_t       placed = 0u, lost_hot = 0u;
    for (uint64_t s = 0u; s < 200u; ++s) {
        banz::core::StepScope scope(card.budget.get());
        chains[0u].use_step = link.step();  // the hot chain: used every step, held by pointer across the step
        const MapEntry* hot = &chains[0u];
        if (!hot->ch.valid() && card.budget->place(cls, [&] { return card.pool.alloc(cls); })) chains[0u].ch.cls = cls;
        const uint64_t key = 1u + s;
        if (card.budget->place(cls, [&] { return card.pool.alloc(cls); })) {
            chains[key] = MapEntry{MapChain{cls}, link.step()};
            ++placed;
        }
        lost_hot += (chains.count(0u) == 0u || &chains[0u] != hot) ? 1u : 0u;
    }
    const bool tied = link.attached_to(card.budget.get());
    check(tied && placed == 200u && freed > 0u && lost_hot == 0u && card.pool.refused == 0u,
          "chain map: a keyed cache tied with tie_chain_map places " + std::to_string(placed) +
              " of 200 in room for " +
              std::to_string(2u * kMiB / cls) + ", " + std::to_string(freed) + " idle freed, the hot chain kept");
}

// A hook cache's prepare on a full pool (nothing idle to free) through keep_or_run_temp: the ops run once with no kept
// image; a failure that is not a full pool, or no budget, stays a failure; a failed temp run says both.
void check_keep_or_temp() {
    using banz::core::ChainPlacement;
    FakeCard              card(1u * kMiB, 0);
    banz::core::StepScope s(card.budget.get());
    const uint64_t        cls  = size_class(400u * kKiB);
    int                   temp = 0;
    std::string           err;
    const auto prep = [&] { return card.budget->place(cls, [&] { return card.pool.alloc(cls); }); };
    const auto run  = [&] { ++temp; return true; };
    const ChainPlacement k1 = banz::core::keep_or_run_temp(card.budget.get(), prep, run, &err);
    const ChainPlacement k2 = banz::core::keep_or_run_temp(card.budget.get(), prep, run, &err);
    const ChainPlacement full = banz::core::keep_or_run_temp(card.budget.get(), prep, run, &err);
    check(k1 == ChainPlacement::kKept && k2 == ChainPlacement::kKept && full == ChainPlacement::kTemp && temp == 1,
          "keep or temp: on a full pool with nothing idle the hook's ops run once with no kept image (" +
              std::to_string(temp) + " temp runs)");
    const ChainPlacement other = banz::core::keep_or_run_temp(card.budget.get(), [] { return false; }, run, &err);
    const ChainPlacement none  = banz::core::keep_or_run_temp(nullptr, prep, run, &err);
    check(other == ChainPlacement::kFailed && none == ChainPlacement::kFailed && temp == 1,
          "keep or temp: a failure that is not a full pool, or no budget, stays a failure and runs nothing");
    err = "ring refused";
    const ChainPlacement both = banz::core::keep_or_run_temp(card.budget.get(), prep, [] { return false; }, &err);
    check(both == ChainPlacement::kFailed && err.find("chain pool full on fake card 0") != std::string::npos &&
              err.find("ring refused") != std::string::npos,
          "keep or temp: when the run with no kept image fails too, the error names the full pool and the cause: " +
              err);
}

// 600 kept chain uses a step, stamped with the step (the budget's cost on the normal path) or not.
double step_us(ChainPoolBudget* budget, uint64_t steps) {
    std::vector<Chain> chains(600u);
    const auto         t0 = Clock::now();
    for (uint64_t s = 0u; s < steps; ++s) {
        banz::core::StepScope scope(budget);
        for (Chain& c : chains) c.use_step = budget != nullptr ? budget->step() : c.use_step + 1u;
    }
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / double(steps);
}

void check_step_cost() {
    FakeCard     card(1u * kMiB, 0);
    const double off = step_us(nullptr, 20000u);
    const double on  = step_us(card.budget.get(), 20000u);
    std::printf("[measure] host us a step of 600 chain uses: without budget %.3f, with budget %.3f (tested on host)\n",
                off, on);
    check(on < off + 2.0, "step cost: the budget adds under 2 us to a step of 600 chain uses");
}

}  // namespace

int main(int argc, char** argv) {
    const uint64_t steps = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 4000u;
    check_fill(steps);
    check_classes();
    check_planted();
    check_exhausted();
    check_drainer();
    check_no_step();
    check_chain_map();
    check_keep_or_temp();
    check_step_cost();
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
