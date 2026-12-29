#include "banz/core/split_exchange.hpp"

#include <algorithm>
#include <limits>

namespace banz::core {

namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr && err->empty()) *err = "split exchange: " + why;
    return false;
}

std::vector<uint64_t> plan_key(const std::vector<SwapItem>& items) {
    std::vector<uint64_t> key;
    key.reserve(items.size() * 2u);
    for (const SwapItem& it : items) {
        key.push_back((uint64_t(it.form) << 56) | (uint64_t(it.reach) << 40) | (uint64_t(it.root) << 32) | it.bytes);
        key.push_back(it.stride);
    }
    return key;
}

bool fits_u32(uint64_t bytes) { return bytes > 0u && bytes <= std::numeric_limits<uint32_t>::max(); }

}  // namespace

// A world above kSwapMaxWorld is held at it: such an object never binds (the collective's size differs), so never runs.
SplitExchange::SplitExchange(uint32_t world, double timeout_ms)
    : world_(std::min(world, kSwapMaxWorld)), timeout_ms_(timeout_ms), gate_(std::make_unique<SwapGate>(world_)) {
    for (SwapAddrs& t : table_) {
        t.src.assign(kSplitMaxItems, {});
        t.dst.assign(kSplitMaxItems, {});
        t.out.assign(kSplitMaxItems, {});
    }
}

bool SplitExchange::bind(RoceOrShmCollective& coll, std::string* err) {
    if (coll.world_size() != world_ || world_ < 2u) {
        return fail(err, "a collective of " + std::to_string(coll.world_size()) + " cards for " +
                             std::to_string(world_) + " ranks");
    }
    bound_ = runner_.bind(coll, err);
    coll_  = bound_ ? &coll : nullptr;
    links_ = bound_ ? coll.active_links_per_peer() : 0u;
    return bound_;
}

bool SplitExchange::refuse(const std::string& why, std::string* err) {
    abort();  // the peers waiting at this set's gate wake and fail too
    return fail(err, why);
}

const SwapPlan* SplitExchange::plan_for(uint32_t rank, const std::vector<SwapItem>& items, std::string* err) {
    auto&                       cache = plans_[rank];
    const std::vector<uint64_t> key   = plan_key(items);
    const auto                  it    = cache.find(key);
    if (it != cache.end()) return &it->second;
    SwapPlan plan;
    if (!plan_swap(items, world_, links_, SwapCut{}, swap_all_pairs(world_), plan, err)) return nullptr;
    return &cache.emplace(key, std::move(plan)).first->second;
}

bool SplitExchange::run(uint32_t rank, const Call& call, const SwapReduceFn& reduce, std::string* err) {
    if (!bound_ || rank >= world_) return refuse("not bound, or rank " + std::to_string(rank), err);
    if (call.items.empty() || call.items.size() > kSplitMaxItems) {
        return refuse(std::to_string(call.items.size()) + " items in one set", err);
    }
    const SwapPlan* plan = plan_for(rank, call.items, err);
    if (plan == nullptr) return refuse("no plan", err);
    const uint64_t n  = sets_[rank]++;
    SwapAddrs&     at = table_[n & 1u];
    for (size_t i = 0u; i < call.items.size(); ++i) {
        at.src[i][rank] = call.src[i];
        at.dst[i][rank] = call.dst[i];
        at.out[i][rank] = call.out[i];
    }
    if (!run_swap_set(runner_, *gate_, rank, *plan, at, static_cast<uint8_t>(n), timeout_ms_, reduce, {}, err)) {
        dirty_ = true;
        (void)coll_->drain_rank_cqs_nonblocking(rank);  // what a failed post left, on the rank's own thread
        return false;
    }
    counts_[rank].sets += 1u;
    counts_[rank].bytes_out += plan->bytes_out[rank];
    return true;
}

bool SplitExchange::gather(uint32_t rank, const std::vector<SplitGather>& parts, const SplitCopyFn& copy,
                           std::string* err) {
    if (rank >= world_) return refuse("rank " + std::to_string(rank), err);
    Call call;
    for (const SplitGather& g : parts) {
        if (g.bytes == 0u) continue;  // every rank skips the same parts
        if (!fits_u32(g.bytes) || g.src == 0u || g.dst == 0u) return refuse("a gather without bytes or address", err);
        if (call.items.size() == kSplitMaxItems) return refuse("more gathers than one set holds", err);
        const uint64_t own = g.dst + uint64_t(rank) * g.bytes;
        if (own != g.src && (!copy || !copy(rank, own, g.src, g.bytes, err))) return refuse("own block copy", err);
        counts_[rank].copies += own != g.src ? 1u : 0u;
        const size_t i = call.items.size();
        call.items.push_back(SwapItem{SwapForm::kGather, uint32_t(g.bytes), uint32_t(g.bytes), 1u, 0u});
        call.src[i] = g.src;
        call.dst[i] = g.dst;
    }
    return call.items.empty() || run(rank, call, {}, err);
}

bool SplitExchange::sum_scatter(uint32_t rank, uint64_t src, uint64_t rx, uint64_t out, uint64_t bytes,
                                const SwapReduceFn& reduce, std::string* err) {
    if (bytes == 0u) return true;
    if (!fits_u32(bytes) || bytes % 2u != 0u || src == 0u || rx == 0u || out == 0u || !reduce) {
        return refuse("a sum without even bytes, addresses or reduce", err);
    }
    Call call;
    call.items.push_back(SwapItem{SwapForm::kSum, uint32_t(bytes), uint32_t(bytes), 1u, 0u});
    call.src[0] = src;
    call.dst[0] = rx;
    call.out[0] = out;
    return run(rank, call, reduce, err);
}

bool SplitExchange::bcast(uint32_t rank, uint32_t root, uint64_t src, uint64_t dst, uint64_t bytes,
                          const SplitCopyFn& copy, std::string* err) {
    if (bytes == 0u) return true;
    if (!fits_u32(bytes) || root >= world_ || dst == 0u || (rank == root && src == 0u)) {
        return refuse("a broadcast without bytes, root or address", err);
    }
    if (rank == root && dst != src) {
        if (!copy || !copy(rank, dst, src, bytes, err)) return refuse("root copy", err);
        counts_[rank].copies += 1u;
    }
    Call call;
    call.items.push_back(SwapItem{SwapForm::kBcast, uint32_t(bytes), uint32_t(bytes), 1u, root});
    call.src[0] = src;
    call.dst[0] = dst;
    return run(rank, call, {}, err);
}

void SplitExchange::abort() {
    const std::lock_guard<std::mutex> lock(mu_);
    dirty_ = true;
    gate_->abort();
}

void SplitExchange::reset() {
    const std::lock_guard<std::mutex> lock(mu_);
    if (!dirty_) return;
    gate_                = std::make_unique<SwapGate>(world_);
    const uint64_t first = *std::max_element(sets_.begin(), sets_.begin() + world_);
    std::fill(sets_.begin(), sets_.begin() + world_, first);
    dirty_ = false;
}

SplitCounts SplitExchange::counts(uint32_t rank) const { return rank < world_ ? counts_[rank] : SplitCounts{}; }

}  // namespace banz::core
