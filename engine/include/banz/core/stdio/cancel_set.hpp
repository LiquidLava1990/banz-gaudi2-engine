// SPDX-License-Identifier: Apache-2.0
// The bounded cancel set of the stdio protocol: ids of cancelled requests, oldest dropped first past the cap, so a
// server that runs for weeks keeps no late cancels of long finished requests.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_set>

namespace banz::core::stdio {

// Bounded FIFO cancel-ID set preventing unbounded growth from late cancels on finished IDs ([A-P2-3]).
// Named setting `tidy`: on, ids no longer in the set leave the front of the queue after every insert and erase and a
// queue past twice the cap is compacted then too; off, only an erase compacts a queue past twice the cap. The two
// differ in which id goes first when an erased id comes back (its older queue entry evicts it early when off).
class BoundedCancelSet {
public:
    explicit BoundedCancelSet(size_t max_entries = 4096u, bool tidy = false) noexcept
        : max_entries_(std::max<size_t>(1u, max_entries)), tidy_(tidy) {}

    void insert(uint64_t id) {
        if (set_.find(id) != set_.end()) return;
        while (set_.size() >= max_entries_ && !fifo_.empty()) {
            const uint64_t old = fifo_.front();
            fifo_.pop_front();
            set_.erase(old);
            ++evictions_;
        }
        fifo_.push_back(id);
        set_.insert(id);
        if (tidy_) tidy_queue();
    }

    bool contains(uint64_t id) const noexcept {
        return set_.find(id) != set_.end();
    }

    // True when `id` was in the set.
    bool erase(uint64_t id) noexcept {
        if (set_.erase(id) == 0u) return false;
        if (tidy_) {
            tidy_queue();
        } else if (fifo_.size() > max_entries_ * 2u) {
            compact();  // stale FIFO tombstones go lazily when the deque outgrows 2x the cap
        }
        return true;
    }

    size_t size() const noexcept { return set_.size(); }
    size_t capacity() const noexcept { return max_entries_; }
    uint64_t evictions() const noexcept { return evictions_; }
    void clear() noexcept { set_.clear(); fifo_.clear(); }

private:
    void tidy_queue() noexcept {
        while (!fifo_.empty() && set_.find(fifo_.front()) == set_.end()) fifo_.pop_front();
        if (fifo_.size() > max_entries_ * 2u) compact();
    }

    void compact() noexcept {
        std::deque<uint64_t> fresh;
        for (uint64_t v : fifo_) {
            if (set_.find(v) != set_.end()) fresh.push_back(v);
        }
        fifo_.swap(fresh);
    }

    size_t                       max_entries_ = 4096u;
    bool                         tidy_        = false;
    std::unordered_set<uint64_t> set_;
    std::deque<uint64_t>         fifo_;
    uint64_t                     evictions_ = 0ULL;
};

}  // namespace banz::core::stdio
