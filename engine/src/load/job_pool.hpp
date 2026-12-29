// A fixed set of worker threads that run a batch of independent jobs and wait for them (internal to the loader).
//
// run() is called from one thread at a time; the calling thread takes jobs too, so a pool of N threads has N-1 workers
// and a pool of 1 runs every job in the caller. The workers are created once and sleep between batches, so a batch of a
// few hundred microseconds of work (one staging chunk) is not slowed by thread start-up.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace banz::load {

class JobPool {
public:
    // `on_start(i)` runs once at the head of worker i (0 is the first), so a caller can place its workers on cores: they
    // start with the caller's own set, which may be a single core.
    explicit JobPool(uint32_t threads, const std::function<void(uint32_t)>& on_start = {}) {
        for (uint32_t t = 1u; t < threads; ++t) {
            workers_.emplace_back([this, on_start, t] {
                if (on_start) on_start(t - 1u);
                serve();
            });
        }
    }
    ~JobPool() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& w : workers_) w.join();
    }
    JobPool(const JobPool&)            = delete;
    JobPool& operator=(const JobPool&) = delete;

    uint32_t threads() const noexcept { return static_cast<uint32_t>(workers_.size()) + 1u; }

    // Calls job(0) .. job(count - 1), each once, in any order and on any thread, and returns when all have returned.
    void run(size_t count, const std::function<void(size_t)>& job) {
        if (workers_.empty() || count < 2u) {
            for (size_t i = 0; i < count; ++i) job(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            job_     = &job;
            count_   = count;
            next_    = 0u;
            waiting_ = workers_.size();
            ++batch_;
        }
        wake_.notify_all();
        take_jobs();
        std::unique_lock<std::mutex> lock(m_);
        finished_.wait(lock, [this] { return waiting_ == 0u; });
        job_ = nullptr;
    }

private:
    void take_jobs() {
        for (size_t i = next_.fetch_add(1u); i < count_; i = next_.fetch_add(1u)) (*job_)(i);
    }

    void serve() {
        uint64_t seen = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(m_);
                wake_.wait(lock, [&] { return stop_ || batch_ != seen; });
                if (stop_) return;
                seen = batch_;
            }
            take_jobs();
            std::lock_guard<std::mutex> lock(m_);
            if (--waiting_ == 0u) finished_.notify_one();
        }
    }

    std::vector<std::thread>                 workers_;
    std::mutex                               m_;
    std::condition_variable                  wake_, finished_;
    const std::function<void(size_t)>*       job_     = nullptr;
    size_t                                   count_   = 0u;
    std::atomic<size_t>                      next_{0u};
    size_t                                   waiting_ = 0u; // workers that have not yet finished the current batch
    uint64_t                                 batch_   = 0u;
    bool                                     stop_    = false;
};

} // namespace banz::load
