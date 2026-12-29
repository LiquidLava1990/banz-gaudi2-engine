// The wait to the first token and the writers' speed while prompts read, measured on a running serve loop (a core
// scheduler shadow or switch feeds it). Model free: chats are request ids, time is whatever clock the caller reads.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::core::sched {

class WaitMeter {
public:
    void arrive(uint64_t req, double ms) { arrived_[req] = ms; }

    // True for the chat's first token (its wait is kept); false for later tokens and unknown chats.
    bool first_token(uint64_t req, double ms) {
        const auto it = arrived_.find(req);
        if (it == arrived_.end()) return false;
        waits_ms_.push_back(ms - it->second);
        arrived_.erase(it);
        return true;
    }

    // A step starts at `ms` with `writers` writing and `readers` reading chats; it closes the step before, whose
    // time and writer tokens count when it had both.
    void step(double ms, uint32_t writers, uint32_t readers) {
        if (open_ && reading_ && writers_ > 0u) {
            writer_ms_ += (ms - start_ms_) * writers_;
            writer_tokens_ += step_tokens_;
        }
        open_        = true;
        start_ms_    = ms;
        writers_     = writers;
        reading_     = readers > 0u;
        step_tokens_ = 0u;
    }

    // A token a writing chat kept in the current step.
    void writer_token() { ++step_tokens_; }

    const std::vector<double>& waits_ms() const noexcept { return waits_ms_; }  // in the order the waits ended

    // Writer tokens a second per writing chat over the closed steps with a reader.
    double writer_rate() const noexcept {
        return writer_ms_ > 0.0 ? double(writer_tokens_) / (writer_ms_ / 1000.0) : 0.0;
    }

    // First, middle and last wait (in the order they ended), the count, and the writer rate.
    std::string summary() const {
        const size_t n  = waits_ms_.size();
        const auto   at = [this](size_t i) { return waits_ms_.empty() ? 0.0 : waits_ms_[i] / 1000.0; };
        char         buf[200];
        std::snprintf(buf, sizeof buf,
                      "first_token_s first=%.2f middle=%.2f last=%.2f chats=%zu writer_tok_s_while_reading=%.1f",
                      at(0u), at(n / 2u), at(n == 0u ? 0u : n - 1u), n, writer_rate());
        return buf;
    }

private:
    std::unordered_map<uint64_t, double> arrived_;
    std::vector<double>                  waits_ms_;
    bool                                 open_          = false;
    bool                                 reading_       = false;
    uint32_t                             writers_       = 0u;
    double                               start_ms_      = 0.0;
    double                               writer_ms_     = 0.0;  // step ms times writers, closed steps with a reader
    uint64_t                             writer_tokens_ = 0u;
    uint64_t                             step_tokens_   = 0u;
};

}  // namespace banz::core::sched
