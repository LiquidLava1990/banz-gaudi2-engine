// SPDX-License-Identifier: Apache-2.0
#pragma once
// The host's part of a crew's sums, for 1 to 8 ranks and any model: where the ranks meet, one pinned arena with a slot a
// rank and one for the sum, and the adding, a stripe a rank with the card's own arithmetic (exchange_host_sum.hpp).
// CardSums (card_sums.hpp) sends its BF16 blocks through it over copy streams of its own, rank_sums.hpp whole BF16 or
// FP32 payloads over the card's. `Arena` is the engine's, a test's its own.
#include "banz/core/exchange_host_sum.hpp"
#include "banz/core/scalar.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/rank_reduce.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>

namespace banz::core::session {

// What every rank of crew `key` shares, made by the first rank to ask; alive while a rank holds it.
template <class T, class Make>
inline std::shared_ptr<T> shared_by_crew(const void* key, const Make& make) {
    static std::mutex                                        mu;
    static std::unordered_map<const void*, std::weak_ptr<T>> all;
    const std::lock_guard<std::mutex>                        lock(mu);
    std::shared_ptr<T>                                       one = all[key].lock();
    if (one == nullptr) all[key] = one = make();
    return one;
}

// The ranks' meeting point. Each rank counts its meetings on a cache line only it writes, so a meeting moves one line a
// peer and no rank waits for another's write. Once a rank gave up, wait() is false until reset(); a meeting all ranks
// came to is passed by all, also when one gives up right behind it.
class RankGate {
public:
    void reset(uint32_t ranks) noexcept {  // while no rank waits
        ranks_ = std::clamp(ranks, 1u, kHostSumMaxCards);
        for (Seat& s : seats_) s.met.store(0u, std::memory_order_relaxed);
        aborted_.store(false, std::memory_order_release);
    }
    bool wait(uint32_t r) noexcept {
        if (aborted()) return false;
        const uint64_t mine = seats_[r].met.load(std::memory_order_relaxed) + 1u;
        seats_[r].met.store(mine, std::memory_order_release);
        for (uint32_t k = 0u; k < ranks_; ++k) {
            for (uint32_t spins = 0u; seats_[k].met.load(std::memory_order_acquire) < mine; ++spins) {
                if (aborted() && seats_[k].met.load(std::memory_order_acquire) < mine) return false;  // read again: it may have come and then given up
                if (spins < kSpins) scalar::cpu_relax();
                else std::this_thread::yield();
            }
        }
        return true;
    }
    void abort() noexcept { aborted_.store(true, std::memory_order_release); }
    bool aborted() const noexcept { return aborted_.load(std::memory_order_acquire); }

private:
    static constexpr uint32_t kSpins = 131072u;  // then the core is offered to others
    struct alignas(64) Seat {
        std::atomic<uint64_t> met{0u};
    };
    Seat                          seats_[kHostSumMaxCards];
    alignas(64) std::atomic<bool> aborted_{false};
    uint32_t                      ranks_ = 1u;
};

// Where one rank's sums spent their time, in us; a caller's own timers may derive from it.
struct SumTimes {
    double   ar_d2h_us     = 0.0;  // this rank's part to the host
    double   ar_bar1_us    = 0.0;  // the wait for the peers' parts
    double   ar_red_us     = 0.0;
    double   ar_bar2_us    = 0.0;
    double   ar_h2d_us     = 0.0;
    double   ar_total_us   = 0.0;
    uint64_t ar_calls      = 0ULL;
    uint64_t roce_ar_calls = 0ULL;  // of them over the mesh
};

// Adds the time since the last lap to a field; without timers it never reads the clock.
class SumLap {
public:
    explicit SumLap(SumTimes* t) noexcept : t_(t), start_(now()), last_(start_) {}
    void operator()(double SumTimes::*field) noexcept {
        if (t_ == nullptr) return;
        const double at = now();
        if (field != nullptr) t_->*field += at - last_;
        last_ = at;
    }
    bool done(bool mesh) noexcept {
        if (t_ == nullptr) return true;
        t_->ar_total_us += now() - start_;
        ++t_->ar_calls;
        t_->roce_ar_calls += mesh ? 1u : 0u;
        return true;
    }

private:
    double now() const noexcept {
        return t_ == nullptr ? 0.0 : std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    SumTimes* t_;
    double    start_, last_;
};

template <class Arena = FastArShmArena>
class HostSums {
public:
    static constexpr uint32_t kMaxCards = kHostSumMaxCards;

    uint32_t world_size = 1u;
    Arena    arena{};
    RankGate bar;

    // One rank's sum of `bytes` at `va` of its card, over the card's own copies. False: the crew gave up, `err` says why.
    template <class Card>
    bool by_card_copies(uint32_t r, Card& card, uint64_t va, size_t bytes, ReduceDtype dtype, SumTimes* times, std::string* err) noexcept {
        SumLap lap(times);
        if (!card.memcpy_d2h(arena.rank_in_dev_va(r, r), va, bytes, nullptr, err)) return give_up();
        lap(&SumTimes::ar_d2h_us);
        asks_[r] = {bytes, dtype};
        if (!bar.wait(r)) return peer_left(err);
        lap(&SumTimes::ar_bar1_us);
        if (!std::all_of(asks_, asks_ + world_size, [&](const Ask& a) { return a.bytes == bytes && a.dtype == dtype; })) {
            if (err != nullptr) *err = "host sum: the ranks disagree on the payload's size or type";
            return give_up();
        }
        if (dtype == ReduceDtype::Bf16) add_stripe<uint16_t>(r, 0u, bytes / sizeof(uint16_t));
        else add_stripe<float>(r, 0u, bytes / sizeof(float));
        lap(&SumTimes::ar_red_us);
        if (!bar.wait(r)) return peer_left(err);
        lap(&SumTimes::ar_bar2_us);
        if (!card.memcpy_h2d(va, arena.out_dev_va(r), bytes, nullptr, err)) return give_up();
        lap(&SumTimes::ar_h2d_us);
        return lap.done(false);
    }

protected:
    bool give_up() noexcept {
        bar.abort();
        return false;
    }

    // This rank's part of adding values [at, at + n) of every slot into the arena's sum: up to 2,048 values rank 0 alone.
    template <class T>
    void add_stripe(uint32_t r, size_t at, size_t n) noexcept {
        const size_t per = n <= 2048u ? n : ((n + world_size - 1u) / world_size + 31u) & ~size_t(31u);
        const size_t lo = std::min(n, r * per), hi = std::min(n, lo + per);
        if (hi <= lo) return;
        const T* parts[kMaxCards]{};
        for (uint32_t k = 0u; k < world_size; ++k) parts[k] = reinterpret_cast<const T*>(arena.rank_in_ptr(k)) + at + lo;
        T* const out = reinterpret_cast<T*>(arena.out_ptr()) + at + lo;
        if constexpr (std::is_same_v<T, float>) (void)host_sum_fp32(parts, world_size, hi - lo, out);  // never refused
        else (void)host_sum_bf16(parts, world_size, hi - lo, out);
    }

private:
    struct alignas(64) Ask {  // what a rank brought, read by its peers behind the first meeting
        size_t      bytes = 0u;
        ReduceDtype dtype = ReduceDtype::Bf16;
    };

    static bool peer_left(std::string* err) noexcept {
        if (err != nullptr) *err = "host sum: a peer rank gave up";
        return false;
    }

    Ask asks_[kMaxCards]{};
};

}  // namespace banz::core::session
