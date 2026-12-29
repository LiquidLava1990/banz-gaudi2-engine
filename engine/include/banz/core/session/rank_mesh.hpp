// SPDX-License-Identifier: Apache-2.0
#pragma once
// The host rendezvous of a crew's rank threads: a vote every rank must pass, a checked exchange of one 64 bit value, an
// abort that wakes every waiter and a clear all ranks come to. A step may vote on it every time it runs.

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

namespace banz::core::session {

inline constexpr uint32_t kMeshRanks = 4u;

// Reusable 4-rank host thread synchronization & unanimous consensus mesh (keyed by session Config*).
class RankMesh {
public:
    explicit RankMesh(uint32_t world = kMeshRanks, uint64_t timeout_ms = 20000ULL) noexcept
        : world_(world), timeout_ms_(timeout_ms) {}

    uint32_t world_size() const noexcept { return world_; }

    void set_timeout_ms(uint64_t timeout_ms) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        timeout_ms_ = (timeout_ms > 0ULL) ? timeout_ms : 1ULL;
    }

    bool is_aborted() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return aborted_;
    }

    // Unanimous barrier of all `world_` ranks: returns true iff every rank passed `local_ok == true`.
    bool barrier_all_ok(uint32_t rank, bool local_ok, std::string* err = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        if (rank >= world_) {
            aborted_ = true;
            cv_.notify_all();
            if (err != nullptr && err->empty()) *err = "RankMesh: invalid rank";
            return false;
        }
        if (aborted_) {
            if (err != nullptr && err->empty()) *err = "RankMesh: aborted by peer rank";
            return false;
        }
        const uint64_t gen = gen_;
        if (!local_ok) phase_ok_ = false;
        if (++arrived_ == world_) {
            last_ok_ = phase_ok_;
            arrived_ = 0u;
            phase_ok_ = true;
            cleared_aborts_ = 0u;  // every rank came: the mesh works
            ++gen_;
            cv_.notify_all();
        } else {
            const auto dur = std::chrono::milliseconds(timeout_ms_);
            if (!cv_.wait_for(lk, dur, [&]() { return gen_ != gen || aborted_; })) {
                aborted_ = true;
                cv_.notify_all();
                if (err != nullptr && err->empty()) {
                    *err = "RankMesh: barrier_all_ok timeout (" + std::to_string(timeout_ms_) + " ms)";
                }
                return false;
            }
            if (aborted_ && gen_ == gen) {
                if (err != nullptr && err->empty()) *err = "RankMesh: aborted while waiting in barrier";
                return false;
            }
        }
        if (!last_ok_ && err != nullptr && err->empty()) {
            *err = "RankMesh: peer rank declined or failed consensus";
        }
        return last_ok_;
    }

    // Checked 64-bit value exchange across all `world_` ranks: returns false on abort or timeout so callers
    // never dereference zeroed peer VAs into a local copy or RDMA write.
    bool exchange_u64_checked(uint32_t rank,
                              uint64_t val,
                              std::array<uint64_t, kMeshRanks>& out,
                              std::string* err = nullptr) {
        out.fill(0ULL);
        std::unique_lock<std::mutex> lk(mu_);
        if (rank >= world_ || rank >= kMeshRanks) {
            aborted_ = true;
            cv_.notify_all();
            if (err != nullptr && err->empty()) *err = "RankMesh::exchange_u64_checked: invalid rank";
            return false;
        }
        if (aborted_) {
            if (err != nullptr && err->empty()) *err = "RankMesh::exchange_u64_checked: aborted by peer rank";
            return false;
        }
        const uint64_t gen = ex_gen_;
        ex_vals_[rank] = val;
        if (++ex_arrived_ == world_) {
            ex_snapshot_ = ex_vals_;
            ex_arrived_  = 0u;
            cleared_aborts_ = 0u;  // every rank came: the mesh works
            ++ex_gen_;
            cv_.notify_all();
        } else {
            const auto dur = std::chrono::milliseconds(timeout_ms_);
            if (!cv_.wait_for(lk, dur, [&]() { return ex_gen_ != gen || aborted_; })) {
                aborted_ = true;
                cv_.notify_all();
                std::fprintf(stderr, "[MESH_ERR] rank=%u RankMesh::exchange_u64 timeout (%llu ms)\n",
                             rank, static_cast<unsigned long long>(timeout_ms_));
                std::fflush(stderr);
                if (err != nullptr && err->empty()) {
                    *err = "RankMesh::exchange_u64 timeout (" + std::to_string(timeout_ms_) + " ms)";
                }
                return false;
            }
            if (aborted_ && ex_gen_ == gen) {
                if (err != nullptr && err->empty()) *err = "RankMesh::exchange_u64 aborted while waiting";
                return false;
            }
        }
        out = ex_snapshot_;
        return true;
    }

    // Exchanges one 64-bit value (e.g. device VA) across all `world_` ranks synchronously.
    std::array<uint64_t, kMeshRanks> exchange_u64(uint32_t rank, uint64_t val) {
        std::array<uint64_t, kMeshRanks> snap{};
        (void)exchange_u64_checked(rank, val, snap, nullptr);
        return snap;
    }

    void abort() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        aborted_ = true;
        cv_.notify_all();
    }

    // Ends the mesh for every rank with a reason (a rank whose card may still write: no peer may run again): ranks
    // waiting in a barrier or an exchange wake at once, every later one returns false until a reset, and the first
    // reason is kept. Any number of ranks.
    void abort(const std::string& why) {
        std::lock_guard<std::mutex> lk(mu_);
        if (abort_why_.empty()) abort_why_ = why;
        aborted_ = true;
        cv_.notify_all();
    }

    std::string abort_reason() const {
        std::lock_guard<std::mutex> lk(mu_);
        return abort_why_;
    }

    // How many aborts sync_clear_abort lifted since a vote or an exchange of every rank last completed: a caller
    // bounds the reruns that follow an abort with no reason on it. Every rank reads the same
    // number before its own clear, since a clear completes only when all of them have come.
    uint32_t cleared_aborts_in_a_row() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cleared_aborts_;
    }

    // For tests only: clears an abort and a stop with its reason. The runner never calls it: a stop is final for the
    // process (sync_clear_abort refuses while its reason is set).
    void reset_abort() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        aborted_    = false;
        abort_why_.clear();
        cleared_aborts_ = 0u;
        arrived_    = 0u;
        ex_arrived_ = 0u;
        phase_ok_   = true;
        last_ok_    = true;
        ex_vals_.fill(0ULL);
        ex_snapshot_.fill(0ULL);
    }

    // Rendezvous of all `world_` ranks that clears an earlier aborted state before the ranks go on. A stop (an
    // abort with a reason) is final for the process: while its reason is set every rank refuses at once, also one
    // already waiting here, and nothing is cleared.
    bool sync_clear_abort(uint32_t rank, std::string* err = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        if (rank >= world_) {
            if (err != nullptr && err->empty()) *err = "RankMesh::sync_clear_abort: invalid rank";
            return false;
        }
        if (!abort_why_.empty()) return refuse_stopped(err);
        const uint64_t cgen = clear_gen_;
        if (++clear_arrived_ == world_) {
            if (aborted_) ++cleared_aborts_;
            aborted_       = false;
            arrived_       = 0u;
            ex_arrived_    = 0u;
            phase_ok_      = true;
            last_ok_       = true;
            ex_vals_.fill(0ULL);
            ex_snapshot_.fill(0ULL);
            clear_arrived_ = 0u;
            ++clear_gen_;
            cv_.notify_all();
            return true;
        }
        const auto dur = std::chrono::milliseconds(timeout_ms_);
        if (!cv_.wait_for(lk, dur, [&]() { return clear_gen_ != cgen || !abort_why_.empty(); })) {
            clear_arrived_ = 0u;
            ++clear_gen_;
            aborted_ = true;
            cv_.notify_all();
            if (err != nullptr && err->empty()) {
                *err = "RankMesh::sync_clear_abort timeout (" + std::to_string(timeout_ms_) + " ms)";
            }
            return false;
        }
        if (!abort_why_.empty()) {
            if (clear_gen_ == cgen) --clear_arrived_;  // stopped before the rendezvous completed: this rank leaves it
            return refuse_stopped(err);
        }
        return !aborted_;
    }

    // Checked broadcast of one 64-bit value from `root` to all ranks synchronously.
    bool broadcast_u64_checked(uint32_t rank, uint32_t root, uint64_t val, uint64_t& out, std::string* err = nullptr) {
        out = 0ULL;
        std::array<uint64_t, kMeshRanks> all{};
        if (!exchange_u64_checked(rank, val, all, err)) return false;
        if (root >= world_ || root >= kMeshRanks) {
            if (err != nullptr && err->empty()) *err = "RankMesh::broadcast_u64_checked: invalid root";
            return false;
        }
        out = all[root];
        return true;
    }

private:
    // Called with mu_ held.
    bool refuse_stopped(std::string* err) const {
        if (err != nullptr && err->empty()) {
            *err = "RankMesh: the mesh is stopped (" + abort_why_ + "); a stop is final for the process";
        }
        return false;
    }

    uint32_t                            world_      = kMeshRanks;
    uint64_t                            timeout_ms_ = 20000ULL;
    mutable std::mutex                  mu_;
    std::condition_variable             cv_;
    uint32_t                            arrived_    = 0u;
    uint64_t                            gen_        = 0ULL;
    bool                                phase_ok_   = true;
    bool                                last_ok_    = true;
    uint32_t                            ex_arrived_    = 0u;
    uint64_t                            ex_gen_        = 0ULL;
    uint32_t                            clear_arrived_ = 0u;
    uint64_t                            clear_gen_     = 0ULL;
    bool                                aborted_       = false;
    // aborts lifted by sync_clear_abort since a vote completed
    uint32_t                            cleared_aborts_ = 0u;
    std::string                         abort_why_;  // the first reason given to abort(why)
    std::array<uint64_t, kMeshRanks> ex_vals_{};
    std::array<uint64_t, kMeshRanks> ex_snapshot_{};
};

}  // namespace banz::core::session
