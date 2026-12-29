// SPDX-License-Identifier: Apache-2.0
// Lines written behind the loop: add() takes a line and returns, one thread writes all lines that wait as one text, in
// their order (whole lines, a line end between two). So a step that says forty tokens costs the loop no write, and the
// client one read. drain() returns when every line added before it is written; the end of the object writes the rest.
// The text that waits has a limit: a client that stops reading holds the loop, as it does without the thread.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace banz::core::serve {

inline constexpr size_t kWaitingTextLimit = size_t{1} << 20;  // bytes

class LinesBehind {
public:
    using Sink = std::function<void(const std::string&)>;  // the text without its last line end

    explicit LinesBehind(Sink sink, size_t limit = kWaitingTextLimit)
        : sink_(std::move(sink)), limit_(limit), thread_([this] { run(); }) {}
    ~LinesBehind() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        work_.notify_one();
        thread_.join();
    }
    LinesBehind(const LinesBehind&)            = delete;
    LinesBehind& operator=(const LinesBehind&) = delete;

    void add(const std::string& line) {
        bool wake = false;
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (full(line.size())) room_.wait(lock, [&] { return !full(line.size()); });
            wake = text_.empty() && !writing_;  // else the thread is awake and looks again
            if (!text_.empty()) text_.push_back('\n');
            text_ += line;
        }
        if (wake) work_.notify_one();
    }

    void drain() {
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [this] { return text_.empty() && !writing_; });
    }

private:
    bool full(size_t more) const { return !text_.empty() && text_.size() + 1u + more > limit_; }

    void run() {
        std::string                  out;
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            work_.wait(lock, [this] { return stop_ || !text_.empty(); });
            if (text_.empty()) return;  // stopped, and every line is written
            out.clear();
            out.swap(text_);
            writing_ = true;
            lock.unlock();
            room_.notify_one();
            sink_(out);
            lock.lock();
            writing_ = false;
            if (text_.empty()) done_.notify_all();
        }
    }

    Sink                    sink_;
    size_t                  limit_;            // most bytes that wait (one line alone may be longer)
    std::mutex              mu_;
    std::condition_variable work_, done_, room_;
    std::string             text_;             // the lines that wait
    bool                    writing_ = false;  // the thread is in the sink
    bool                    stop_    = false;
    std::thread             thread_;           // last: it uses all of the above
};

}  // namespace banz::core::serve
