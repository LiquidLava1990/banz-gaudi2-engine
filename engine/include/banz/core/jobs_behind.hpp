// SPDX-License-Identifier: Apache-2.0
// Host work behind the loop: one thread runs the jobs handed to it in their order, so the loop goes on (the next
// launch, the first word) while a job runs. join() returns when every job handed over has run; a job that threw is
// rethrown there. A caller joins before it reads anything a job writes, so what it reads is what it would have read had
// each job run at its post. The jobs own their inputs. First user: the serve loop's draft index (spec_decoder.hpp,
// BANZ_CORE_SUFFIX_BEHIND).
#pragma once

#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace banz::core {

class JobsBehind {
public:
    JobsBehind() : thread_([this] { run(); }) {}
    ~JobsBehind() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        work_.notify_one();
        thread_.join();
    }
    JobsBehind(const JobsBehind&)            = delete;
    JobsBehind& operator=(const JobsBehind&) = delete;

    void post(std::function<void()> job) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            jobs_.push_back(std::move(job));
            ++open_;
        }
        work_.notify_one();
    }

    // Whether every job handed over has run (the caller may then do the next one itself, in order).
    bool idle() const {
        const std::lock_guard<std::mutex> lock(mu_);
        return open_ == 0u && error_ == nullptr;
    }

    void join() {
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [this] { return open_ == 0u; });
        if (error_ != nullptr) std::rethrow_exception(std::exchange(error_, nullptr));
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            work_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
            if (jobs_.empty()) return;  // stopped, and every job ran
            std::function<void()> job = std::move(jobs_.front());
            jobs_.pop_front();
            lock.unlock();
            std::exception_ptr error;
            try {
                job();
            } catch (...) {
                error = std::current_exception();
            }
            job = nullptr;
            lock.lock();
            if (error != nullptr && error_ == nullptr) error_ = error;
            if (--open_ == 0u) done_.notify_all();
        }
    }

    mutable std::mutex                mu_;
    std::condition_variable           work_, done_;
    std::deque<std::function<void()>> jobs_;
    size_t                            open_ = 0u;  // jobs handed over that have not run to their end
    std::exception_ptr                error_;      // the first one a job threw since the last join
    bool                              stop_ = false;
    std::thread                       thread_;     // last: it uses all of the above
};

}  // namespace banz::core
