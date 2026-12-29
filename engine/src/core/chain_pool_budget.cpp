// Core chain pool budget (chain_pool_budget.hpp): one bound in bytes over every chain cache of a card's host pool.
#include "banz/core/chain_pool_budget.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace banz::core {

namespace {

constexpr size_t   kRecheckEvery = 8u;   // gauge read again after this many evictions
constexpr uint32_t kMaxRetries   = 64u;  // place(): allocation attempts after the first, each after something freed

bool first_or_power_of_two(uint64_t n) noexcept { return n == 1u || (n & (n - 1u)) == 0u; }

}  // namespace

ChainPoolBudget::ChainPoolBudget(const PoolGauge* gauge, DeviceClock* clock, ChainPoolLimits limits, std::string label)
    : gauge_(gauge), clock_(clock), limits_(limits), label_(std::move(label)) {
    limits_.high_pct = std::clamp(limits_.high_pct, 1u, 100u);
    limits_.low_pct  = std::min(limits_.low_pct, limits_.high_pct);
}

void ChainPoolBudget::detach() noexcept {
    const std::lock_guard<std::mutex> lock(mu_);
    gauge_ = nullptr;
    clock_ = nullptr;
    drainers_.clear();
}

void ChainPoolBudget::add_holder(ChainHolder* h) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (h != nullptr && std::find(holders_.begin(), holders_.end(), h) == holders_.end()) holders_.push_back(h);
}

void ChainPoolBudget::remove_holder(ChainHolder* h) noexcept {
    const std::lock_guard<std::mutex> lock(mu_);
    std::erase(holders_, h);
}

void ChainPoolBudget::open_step() noexcept {
    const std::lock_guard<std::mutex> lock(mu_);
    if (depth_++ > 0u) return;
    open_target_ = clock_ != nullptr ? clock_->submitted() : 0u;
    step_.fetch_add(1u, std::memory_order_relaxed);
}

void ChainPoolBudget::close_step() noexcept {
    const std::lock_guard<std::mutex> lock(mu_);
    if (depth_ > 0u) --depth_;
}

uint64_t ChainPoolBudget::add_drainer(std::function<bool()> fn) {
    const std::lock_guard<std::mutex> lock(mu_);
    drainers_.emplace_back(next_drainer_, std::move(fn));
    return next_drainer_++;
}

void ChainPoolBudget::remove_drainer(uint64_t token) noexcept {
    const std::lock_guard<std::mutex> lock(mu_);
    std::erase_if(drainers_, [token](const auto& d) { return d.first == token; });
}

ChainPoolStats ChainPoolBudget::stats() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

bool ChainPoolBudget::read(Reading& r) const noexcept {
    uint64_t total = 0u, free_b = 0u;
    if (gauge_ == nullptr || !gauge_->read(total, free_b) || total == 0u || free_b > total) return false;
    r.total = total;
    r.used  = total - free_b;
    return true;
}

// The earlier steps' launches finished, once a step: only then is a chain they used free of the card.
bool ChainPoolBudget::settle() noexcept {
    const uint64_t now = step_.load(std::memory_order_relaxed);
    if (settled_step_ == now) return true;
    if (clock_ == nullptr) return false;
    if (!clock_->wait_done(open_target_)) {
        ++stats_.settle_fails;
        return false;
    }
    settled_step_ = now;
    return true;
}

// Every holder's idle chains, least recently used first.
size_t ChainPoolBudget::collect_idle() {
    idle_.clear();
    const uint64_t before = step_.load(std::memory_order_relaxed);
    for (ChainHolder* h : holders_) h->list_idle(*this, before, idle_);
    std::stable_sort(idle_.begin(), idle_.end(),
                     [](const IdleChain& a, const IdleChain& b) { return a.last_step < b.last_step; });
    return idle_.size();
}

// Frees idle chains oldest first until `bytes` more fit with the pool at or under `used_target`, and at least
// `at_least` of them (when there are). Returns how many it freed.
size_t ChainPoolBudget::evict_until(uint64_t bytes, uint64_t used_target, size_t at_least) {
    if (collect_idle() == 0u || !settle()) return 0u;
    size_t  freed = 0u;
    Reading r{};
    for (const IdleChain& c : idle_) {
        if (freed >= at_least && freed % kRecheckEvery == 0u && read(r) && r.used + bytes <= used_target) break;
        if (c.holder->drop(c)) ++freed;
    }
    note_evicted(stats_.evicted, stats_.evicted + freed);
    stats_.evicted += freed;
    return freed;
}

// One stats line each time the evictions pass a power of two from 256 on (a soak's proof that the budget works).
void ChainPoolBudget::note_evicted(uint64_t before, uint64_t after) const noexcept {
    uint64_t mark = 256u;
    while (mark <= after / 2u) mark *= 2u;
    if (after < 256u || mark <= before) return;
    Reading r{};
    const bool known = read(r);
    std::fprintf(stderr, "[STATS] chain pool budget on %s: evicted=%llu placed=%llu room_passes=%llu pool %llu of %llu "
                         "MiB in use\n", label_.c_str(), static_cast<unsigned long long>(after),
                 static_cast<unsigned long long>(stats_.placed), static_cast<unsigned long long>(stats_.room_passes),
                 static_cast<unsigned long long>(known ? r.used >> 20u : 0u),
                 static_cast<unsigned long long>(known ? r.total >> 20u : 0u));
}

void ChainPoolBudget::make_room(uint64_t bytes) {
    Reading r{};
    if (!read(r) || r.used + bytes <= mark(r, limits_.high_pct)) return;
    if (evict_until(bytes, mark(r, limits_.low_pct), 0u) > 0u) ++stats_.room_passes;
}

// After a refusal: idle chains first (at least kRecheckEvery, the refusal may be a split pool), then the step's room
// makers. True when anything was freed.
bool ChainPoolBudget::free_more(uint64_t bytes) {
    Reading r{};
    const uint64_t target = read(r) ? mark(r, limits_.low_pct) : 0u;
    if (evict_until(bytes, target, kRecheckEvery) > 0u) return true;
    return run_drainers();
}

bool ChainPoolBudget::run_drainers() {
    const auto drainers = drainers_;  // a drainer may remove itself
    bool       freed    = false;
    for (const auto& d : drainers) {
        ++stats_.drainer_runs;
        freed = d.second() || freed;
    }
    return freed;
}

void ChainPoolBudget::note_exhausted(uint64_t bytes) noexcept {
    const uint64_t n = ++stats_.exhausted;
    if (!first_or_power_of_two(n)) return;
    Reading r{};
    const bool known = read(r);
    std::fprintf(stderr,
                 "[ERROR] chain pool full on %s: %llu B (a chain image or slab) do not fit (pool %llu of %llu B "
                 "in use), no idle chain left to free; refused: chains run once with no kept image, slabs fail "
                 "with the reason (%llu times so far)\n",
                 label_.c_str(), static_cast<unsigned long long>(bytes),
                 static_cast<unsigned long long>(known ? r.used : 0u),
                 static_cast<unsigned long long>(known ? r.total : 0u), static_cast<unsigned long long>(n));
}

bool ChainPoolBudget::place(uint64_t bytes, const std::function<bool()>& try_alloc) {
    std::unique_lock<std::mutex> lock(mu_);
    make_room(bytes);
    for (uint32_t attempt = 0u; attempt <= kMaxRetries; ++attempt) {
        lock.unlock();
        const bool ok = try_alloc();
        lock.lock();
        if (ok) {
            ++stats_.placed;
            return true;
        }
        if (attempt == kMaxRetries || !free_more(bytes)) break;
        ++stats_.retries;
    }
    note_exhausted(bytes);
    return false;
}

// ---- ChainHolderLink ----

void ChainHolderLink::attach(std::shared_ptr<ChainPoolBudget> budget, ListFn list, DropFn drop) {
    detach();
    if (budget == nullptr) return;
    list_   = std::move(list);
    drop_   = std::move(drop);
    budget_ = std::move(budget);
    budget_->add_holder(this);
}

void ChainHolderLink::detach() noexcept {
    if (budget_ != nullptr) budget_->remove_holder(this);
    budget_.reset();
}

void ChainHolderLink::list_idle(const ChainPoolBudget& budget, uint64_t before_step, std::vector<IdleChain>& out) {
    if (budget_.get() != &budget || !list_) return;
    const size_t from = out.size();
    list_(before_step, out);
    for (size_t i = from; i < out.size(); ++i) out[i].holder = this;
}

bool ChainHolderLink::drop(const IdleChain& c) noexcept {
    return drop_ ? drop_(c.key) : false;
}

// ---- switches ----

bool chain_pool_budget_on() noexcept {
    const char* v = std::getenv("BANZ_CHAIN_POOL_BUDGET");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

ChainPoolLimits chain_pool_limits_from_env() noexcept {
    ChainPoolLimits l{};
    const char*     v = std::getenv("BANZ_CHAIN_POOL_HIGH_PCT");
    if (v == nullptr || v[0] == '\0') return l;
    char*               end = nullptr;
    const unsigned long pct = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0' || pct < 50ul || pct > 95ul) {
        std::fprintf(stderr, "[WARN] BANZ_CHAIN_POOL_HIGH_PCT=%s is not a whole percent from 50 to 95; using %u\n", v,
                     l.high_pct);
        return l;
    }
    l.high_pct = static_cast<uint32_t>(pct);
    l.low_pct  = l.high_pct - 10u;
    return l;
}

}  // namespace banz::core
