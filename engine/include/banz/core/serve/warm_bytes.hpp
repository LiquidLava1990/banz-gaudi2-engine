// SPDX-License-Identifier: Apache-2.0
// Byte buffers for a saved chat state, touched before they are asked for. A state of tens of MiB is read from the card
// into fresh memory, and the first touch of fresh memory is a page fault every 4 KiB: with 63 MiB about 50 to 70 ms on
// the loop's thread, between a chat's first and second token, with every other chat waiting. Here one thread keeps
// `spares` buffers ready of every size asked for so far (or prepared), so take() hands one over and makes the next
// behind the loop. The caller overwrites the whole buffer. With 0 spares there is no thread and take() is a fresh zero
// filled buffer, as before. Make it before the loop's thread is pinned: its thread takes over the cores of its maker.
#pragma once

#include "banz/core/jobs_behind.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

namespace banz::core::serve {

inline constexpr const char* kWarmSavesEnv     = "BANZ_CORE_WARM_SAVES";  // spare buffers a size, 0 (default) to 8
inline constexpr uint32_t    kWarmSavesMost    = 8u;
inline constexpr size_t      kWarmSizesTracked = 8u;  // sizes kept ready; any further size is always fresh

class WarmBytes {
public:
    struct Counts {
        uint64_t ready = 0u, fresh = 0u;  // buffers handed over touched, and made on the asking thread
    };

    explicit WarmBytes(uint32_t spares)
        : keep_(spares), behind_(spares > 0u ? std::make_unique<JobsBehind>() : nullptr) {}
    WarmBytes(const WarmBytes&)            = delete;
    WarmBytes& operator=(const WarmBytes&) = delete;

    bool on() const noexcept { return behind_ != nullptr; }

    // From now on `n` bytes come ready.
    void prepare(size_t n) {
        if (!on() || n == 0u) return;
        const std::lock_guard<std::mutex> lock(mu_);
        order(n);
    }

    // A buffer of `n` bytes; what is in it is not said (a ready one is zero filled too).
    std::vector<uint8_t> take(size_t n) {
        std::vector<uint8_t> out;
        if (n == 0u) return out;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            const auto                        at = sizes_.find(n);
            if (at != sizes_.end() && !at->second.ready.empty()) {
                out = std::move(at->second.ready.back());
                at->second.ready.pop_back();
            }
            ++(out.empty() ? counts_.fresh : counts_.ready);
            if (on()) order(n);
        }
        if (out.empty()) out.resize(n);
        return out;
    }

    // Returns when every spare ordered so far is there.
    void settle() {
        if (on()) behind_->join();
    }

    Counts counts() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return counts_;
    }

    size_t spare_bytes() const {
        const std::lock_guard<std::mutex> lock(mu_);
        size_t                            sum = 0u;
        for (const auto& [n, s] : sizes_) sum += n * s.ready.size();
        return sum;
    }

private:
    struct Spares {
        std::vector<std::vector<uint8_t>> ready;
        uint32_t                          coming = 0u;
    };

    // Under the lock: orders what `n` lacks.
    void order(size_t n) {
        if (sizes_.size() >= kWarmSizesTracked && !sizes_.contains(n)) return;
        Spares& s = sizes_[n];
        for (; s.ready.size() + s.coming < keep_; ++s.coming) behind_->post([this, n] { make(n); });
    }

    void make(size_t n) {
        std::vector<uint8_t> fresh;
        try {
            fresh.resize(n);
        } catch (const std::bad_alloc&) {
            fresh = {};  // no spare then: take() makes its own, and says so if it cannot
        }
        const std::lock_guard<std::mutex> lock(mu_);
        Spares&                           s = sizes_[n];
        --s.coming;
        if (!fresh.empty()) s.ready.push_back(std::move(fresh));
    }

    uint32_t                    keep_;
    mutable std::mutex          mu_;
    std::map<size_t, Spares>    sizes_;
    Counts                      counts_;
    std::unique_ptr<JobsBehind> behind_;  // last: its jobs use all of the above
};

}  // namespace banz::core::serve
