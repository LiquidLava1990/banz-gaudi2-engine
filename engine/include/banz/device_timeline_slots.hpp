#pragma once
// Slot accounting for the 50 MHz device timeline (trace builds only, BANZ_DEVICE_TIMELINE).
//
// Each traced chain op owns one slot: two timestamp writes (start, end) into a device buffer. Persistent chains
// (compiled once, replayed every step) take slots from 0 upward and keep them for the life of the process. Temp
// chains (compiled again on every launch) take slots from the top downward, and only while a capture window is open;
// closing the window gives them all back, so per-step chains can never fill the buffer. A chain that does not fit is
// skipped and counted; it never disables the timeline for the chains that do fit. Each row also names every
// queue its op runs on (queue mask), since the probe stamps only the first of them.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace banz::trace {

struct SlotRange {
    size_t first = 0u;
    size_t count = 0u;
    bool   temp  = false;
    bool   valid() const noexcept { return count > 0u; }
};

class TimelineSlots {
public:
    static constexpr size_t kDefaultSlots = 65536u;
    static constexpr size_t kMinSlots     = 4096u;
    static constexpr size_t kMaxSlots     = size_t{1} << 20u;

    // Parses BANZ_DEVICE_PROBE_SLOTS; empty, malformed or out-of-range values give the default or the nearest bound.
    static size_t slots_from_text(const char* text) noexcept {
        if (text == nullptr || *text == '\0') return kDefaultSlots;
        size_t value = 0u;
        for (const char* p = text; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') return kDefaultSlots;
            value = value * 10u + static_cast<size_t>(*p - '0');
            if (value > kMaxSlots) return kMaxSlots;
        }
        return value < kMinSlots ? kMinSlots : value;
    }

    void configure(size_t slots) noexcept {
        slots_      = slots;
        persistent_ = 0u;
        temp_begin_ = slots;
        capture_    = false;
    }

    // Persistent ranges grow up from 0; temp ranges grow down from the top and exist only inside a capture window.
    SlotRange reserve(size_t count, bool temp) noexcept {
        if (count == 0u || slots_ == 0u || (temp && !capture_)) return {};
        if (count > temp_begin_ - persistent_) {
            ++skipped_chains_;
            skipped_ops_ += count;
            return {};
        }
        if (temp) {
            temp_begin_ -= count;
            return {temp_begin_, count, true};
        }
        const SlotRange r{persistent_, count, false};
        persistent_ += count;
        return r;
    }

    // Gives back a range whose chain failed to compile. Only the newest range of each kind can be returned.
    bool release(const SlotRange& r) noexcept {
        if (!r.valid()) return false;
        if (r.temp && r.first == temp_begin_) {
            temp_begin_ += r.count;
            return true;
        }
        if (!r.temp && r.first + r.count == persistent_) {
            persistent_ = r.first;
            return true;
        }
        return false;
    }

    // Counts a chain that ran untraced after all (its probe packets did not fit its launch buffer).
    void note_skipped(size_t count) noexcept {
        ++skipped_chains_;
        skipped_ops_ += count;
    }

    // Opens a capture window and returns how many persistent slots must be cleared so that only ops of this window
    // show non-zero timestamps.
    size_t capture_begin() noexcept {
        temp_begin_            = slots_;
        capture_               = true;
        capture_skipped_start_ = skipped_chains_;
        return persistent_;
    }

    void capture_end() noexcept {
        temp_begin_ = slots_;
        capture_    = false;
    }

    size_t slots() const noexcept { return slots_; }
    size_t persistent() const noexcept { return persistent_; }
    size_t temp_begin() const noexcept { return temp_begin_; }
    size_t temp_count() const noexcept { return slots_ - temp_begin_; }
    bool   capturing() const noexcept { return capture_; }
    size_t skipped_chains() const noexcept { return skipped_chains_; }
    size_t skipped_ops() const noexcept { return skipped_ops_; }
    size_t skipped_in_capture() const noexcept { return skipped_chains_ - capture_skipped_start_; }

private:
    size_t slots_                 = 0u;
    size_t persistent_            = 0u;
    size_t temp_begin_            = 0u;
    size_t skipped_chains_        = 0u;
    size_t skipped_ops_           = 0u;
    size_t capture_skipped_start_ = 0u;
    bool   capture_               = false;
};

// The queues an op runs on, one bit a queue of its engine group (TPC core t, MME engine e). The probe stamps only one
// of them (the row's lane); without the mask a matrix job on both engines read as one busy and one idle engine.
constexpr uint32_t queue_bit(unsigned queue) noexcept { return queue < 32u ? (1u << queue) : 0u; }
inline void note_queue(uint32_t& mask, unsigned queue) noexcept { mask |= queue_bit(queue); }

// The tail of a tick row: name,lane,start,stop,0x<mask> (readers take a row without the mask as the lane's bit).
inline std::string tick_row_tail(const char* name, unsigned lane, uint32_t start, uint32_t stop, uint32_t mask) {
    char row[128];
    std::snprintf(row, sizeof(row), "%s,%u,%u,%u,0x%x", name ? name : "", lane, unsigned(start), unsigned(stop),
                  unsigned(mask));
    return row;
}

} // namespace banz::trace
