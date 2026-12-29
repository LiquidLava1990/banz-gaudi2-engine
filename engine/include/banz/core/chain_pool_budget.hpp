// Core chain pool budget: one bound in bytes over every chain cache that stages chain images in a card's host pool.
//
// The fault it closes (web GW_DSV41_CHAIN_POOL_EXHAUSTED, 12-23): each chain cache kept its own count cap or none, and
// freed a chain only when its own prepare failed, so after about 8,000 images the host pool was full and a cache
// with no evict path (the combine hook) failed its prepare mid-step while the other ranks waited on it.
//
// What it does, per card:
// - The pool is read as the allocator counts it (PoolGauge: total and free bytes, size classes included), never as
//   the sum of image bytes. There is no second count beside it.
// - Before a new image goes to the pool (place), when the pool after it would pass the high mark, the least
//   recently used idle chains of ALL registered holders are freed until it is at or under the low mark.
// - Idle means: last used in an earlier step than the current one (nothing a step holds in hand), after the card
//   finished every launch submitted before the current step began (DeviceClock: nothing in flight). A holder may
//   refuse more (the executor keeps every chain a step still references).
// - When the allocation still fails, idle chains are freed further and the step's own room makers (drainers: they
//   drain the step's chains in flight first) are asked, then the allocation runs again; when nothing is left to free
//   it returns false once with one clear error line, and the caller runs its ops without a kept chain.
// - Steps are counted by StepScope (nested scopes are one step). With no step ever opened every chain counts as in
//   use, so the budget frees nothing: callers behave as without it.
//
// Threading: one card's chains are prepared, launched and freed on that card's rank thread. The budget's own state is
// under a mutex; step() is a relaxed atomic read, so stamping a use costs one load and one store.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace banz::core {

class ChainPoolBudget;
class ChainHolder;

// The pool as its allocator counts it. read() is false when the pool cannot be read (the card is closed).
class PoolGauge {
public:
    virtual bool read(uint64_t& total_bytes, uint64_t& free_bytes) const noexcept = 0;

protected:
    ~PoolGauge() = default;
};

// The card's launch counter: submitted() is the target of the last launch, wait_done(t) returns once every launch up
// to t has finished (false on a card error or timeout).
class DeviceClock {
public:
    virtual uint64_t submitted() const noexcept       = 0;
    virtual bool     wait_done(uint64_t target) noexcept = 0;

protected:
    ~DeviceClock() = default;
};

// One kept chain a holder offers for eviction.
struct IdleChain {
    uint64_t     last_step = 0u;       // the budget step of its last use
    uint64_t     key       = 0u;       // the holder's key
    const void*  scope     = nullptr;  // the holder's second key (the executor's cache), else nullptr
    ChainHolder* holder    = nullptr;
};

// A chain cache as the budget sees it.
class ChainHolder {
public:
    // Appends every kept chain on `budget`'s card last used before `before_step` that the holder holds in no step.
    virtual void list_idle(const ChainPoolBudget& budget, uint64_t before_step, std::vector<IdleChain>& out) = 0;
    // Frees `c` through its card if it is still kept and idle; false when it is gone or held.
    virtual bool drop(const IdleChain& c) noexcept = 0;

protected:
    ~ChainHolder() = default;
};

struct ChainPoolLimits {
    uint32_t high_pct = 85u;  // place() frees chains when the pool after the image would pass this share
    uint32_t low_pct  = 75u;  // ... down to this share
};

struct ChainPoolStats {
    uint64_t placed       = 0u;  // images placed through place()
    uint64_t evicted      = 0u;  // chains freed by the budget
    uint64_t room_passes  = 0u;  // place() calls that freed chains before the pool was full
    uint64_t retries      = 0u;  // allocations run again after a refusal
    uint64_t drainer_runs = 0u;  // room makers asked
    uint64_t exhausted    = 0u;  // place() calls that failed with nothing left to free
    uint64_t settle_fails = 0u;  // waits for the earlier steps' launches that failed (no eviction then)
};

class ChainPoolBudget {
public:
    // `gauge` and `clock` must outlive the budget or be cut with detach(). `label` names the card in log lines.
    ChainPoolBudget(const PoolGauge* gauge, DeviceClock* clock, ChainPoolLimits limits, std::string label);
    ChainPoolBudget(const ChainPoolBudget&)            = delete;
    ChainPoolBudget& operator=(const ChainPoolBudget&) = delete;

    // The card closes: no more reads, waits or evictions (holders keep their pointer until they detach).
    void detach() noexcept;

    void add_holder(ChainHolder* h);
    void remove_holder(ChainHolder* h) noexcept;

    // The step a use is stamped with. A chain stamped with the current step is held.
    uint64_t step() const noexcept { return step_.load(std::memory_order_relaxed); }
    void     open_step() noexcept;
    void     close_step() noexcept;

    // A room maker of the running step (drains the step's chains in flight, frees what it may): true when it freed
    // anything. Returns a token for remove_drainer.
    uint64_t add_drainer(std::function<bool()> fn);
    void     remove_drainer(uint64_t token) noexcept;

    // Frees idle chains when `bytes` more would pass the high mark, runs `try_alloc`, and on a refusal frees more
    // and runs it again; false (one error line) when nothing is left to free.
    bool place(uint64_t bytes, const std::function<bool()>& try_alloc);

    ChainPoolStats   stats() const;
    const std::string& label() const noexcept { return label_; }

private:
    struct Reading {
        uint64_t total = 0u;
        uint64_t used  = 0u;
    };
    bool     read(Reading& r) const noexcept;
    uint64_t mark(const Reading& r, uint32_t pct) const noexcept { return r.total / 100u * pct; }
    void     make_room(uint64_t bytes);
    bool     free_more(uint64_t bytes);
    bool     settle() noexcept;
    size_t   collect_idle();
    size_t   evict_until(uint64_t bytes, uint64_t used_target, size_t at_least);
    bool     run_drainers();
    void     note_exhausted(uint64_t bytes) noexcept;
    void     note_evicted(uint64_t before, uint64_t after) const noexcept;

    mutable std::mutex   mu_;
    const PoolGauge*     gauge_;
    DeviceClock*         clock_;
    ChainPoolLimits      limits_;
    std::string          label_;
    std::atomic<uint64_t> step_{0u};
    uint32_t             depth_          = 0u;
    uint64_t             open_target_    = 0u;  // the card's last launch when the current step opened
    uint64_t             settled_step_   = 0u;  // the step whose earlier launches were waited for (0: none)
    std::vector<ChainHolder*> holders_;
    std::vector<std::pair<uint64_t, std::function<bool()>>> drainers_;
    uint64_t             next_drainer_   = 1u;
    std::vector<IdleChain> idle_;               // scratch of collect_idle
    ChainPoolStats       stats_{};
};

// Opens a step on `budget` (nullptr: nothing) for the scope's life.
class StepScope {
public:
    explicit StepScope(ChainPoolBudget* budget) noexcept : b_(budget) {
        if (b_ != nullptr) b_->open_step();
    }
    ~StepScope() {
        if (b_ != nullptr) b_->close_step();
    }
    StepScope(const StepScope&)            = delete;
    StepScope& operator=(const StepScope&) = delete;

private:
    ChainPoolBudget* b_;
};

// A cache's tie to its card's budget, for caches that are not a ChainHolder themselves: the two holder calls as
// callbacks. Attach once per card; the link detaches when it is destroyed or attached to another budget.
class ChainHolderLink final : public ChainHolder {
public:
    using ListFn = std::function<void(uint64_t before_step, std::vector<IdleChain>& out)>;
    using DropFn = std::function<bool(uint64_t key)>;

    ChainHolderLink() = default;
    ~ChainHolderLink() { detach(); }
    ChainHolderLink(const ChainHolderLink&)            = delete;
    ChainHolderLink& operator=(const ChainHolderLink&) = delete;

    void attach(std::shared_ptr<ChainPoolBudget> budget, ListFn list, DropFn drop);
    void detach() noexcept;
    bool attached_to(const ChainPoolBudget* b) const noexcept { return budget_.get() == b && b != nullptr; }
    // The step to stamp a use with: the budget's, else 0.
    uint64_t step() const noexcept { return budget_ != nullptr ? budget_->step() : 0u; }

    void list_idle(const ChainPoolBudget& budget, uint64_t before_step, std::vector<IdleChain>& out) override;
    bool drop(const IdleChain& c) noexcept override;

private:
    std::shared_ptr<ChainPoolBudget> budget_;
    ListFn                           list_;
    DropFn                           drop_;
};

// Ties a keyed chain cache to `budget` through `link` (no-op when `budget` is null or already tied). `chains` maps a
// key to an entry with `ch` (valid()) and `use_step` (the step of its last use); `free_chain(ch)` frees an image.
// Erasing a map entry keeps the other entries in place, so chains a step holds by pointer stay valid.
template <typename Map, typename FreeFn>
void tie_chain_map(ChainHolderLink& link, const std::shared_ptr<ChainPoolBudget>& budget, Map& chains,
                   FreeFn free_chain) {
    if (budget == nullptr || link.attached_to(budget.get())) return;
    link.attach(
        budget,
        [&chains](uint64_t before, std::vector<IdleChain>& out) {
            for (const auto& [key, e] : chains) {
                if (!e.ch.valid() || e.use_step >= before) continue;
                out.push_back(IdleChain{e.use_step, key, nullptr, nullptr});
            }
        },
        [&chains, free_chain](uint64_t key) {
            const auto it = chains.find(key);
            if (it == chains.end()) return false;
            if (it->second.ch.valid()) free_chain(it->second.ch);
            chains.erase(it);
            return true;
        });
}

// How a chain cache ran its ops: as a kept chain, once with no kept image, or not at all.
enum class ChainPlacement : uint8_t { kKept, kTemp, kFailed };

// The one way a chain cache prepares a kept chain under the budget: `prepare()` (its allocations go through place(),
// which frees idle chains and retries); when that fails because the budget found the pool full during it, the ops run
// once with no kept image (`run_temp()`) so the step goes on. kFailed: `prepare()` failed for another reason (no
// budget: every failure), or the run with no kept image failed too, then `err` says both.
template <typename Prepare, typename RunTemp>
ChainPlacement keep_or_run_temp(ChainPoolBudget* budget, Prepare&& prepare, RunTemp&& run_temp, std::string* err) {
    const uint64_t full_before = budget != nullptr ? budget->stats().exhausted : 0u;
    if (prepare()) return ChainPlacement::kKept;
    if (budget == nullptr || budget->stats().exhausted == full_before) return ChainPlacement::kFailed;
    if (run_temp()) return ChainPlacement::kTemp;
    if (err != nullptr) {
        *err = "chain pool full on " + budget->label() + " and the ops' run with no kept chain failed too: " + *err;
    }
    return ChainPlacement::kFailed;
}

// BANZ_CHAIN_POOL_BUDGET=1 turns the budget on (off by default); BANZ_CHAIN_POOL_HIGH_PCT (50 to 95, default 85)
// sets the high mark, the low mark 10 below it.
bool            chain_pool_budget_on() noexcept;
ChainPoolLimits chain_pool_limits_from_env() noexcept;

}  // namespace banz::core
