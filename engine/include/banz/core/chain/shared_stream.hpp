// One command stream for all cores of a chain (core, any model; BANZ_CORE_SHARED_STREAM, off by default).
//
// An op that runs one box on every core gives all cores the same private bytes but for two things: the core's box and
// the address of its own wait monitor. Today's compiler still encodes them once a core, into a buffer a core, and copies
// every buffer into the ring. Here a run of such ops is encoded once; the places that differ are kept as sites, and
// write_core() puts a core's own words into the one stream just before it is copied out. The image is byte for byte the
// same; the host touches one short stream instead of one a core.
//
// A core's command bytes are: its own bytes up to the first run's cut, the run, its own bytes up to the next cut, ...
// A run holds closed segments only (whole lines of 64 bytes); its last, still open segment is handed back by end_run(),
// so what follows it goes on in the cores' own buffers exactly as without a run.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "banz/core/ab_switch.hpp"

namespace banz::core::chain {

// One entry of a core's list: byte offset, and length with the flags of the caller (any flag: offset is not private).
struct StreamStep {
    uint32_t off;
    uint32_t len_and_flag;
};
inline constexpr uint32_t kStepFlags = 0xC0000000u;

inline constexpr const char* kSharedStreamEnv = "BANZ_CORE_SHARED_STREAM";
inline ab::Live<bool>        g_shared_stream{kSharedStreamEnv, ab::parse_01};

inline bool shared_stream_on() noexcept {
    static const bool own = [] {
        const char* v = std::getenv(kSharedStreamEnv);
        return v != nullptr && v[0] == '1';
    }();
    return g_shared_stream.pick(own);
}

// Said once a start: the proof that the switch is taken.
inline void say_shared_stream(uint32_t shared, size_t ops) noexcept {
    static std::atomic_flag said = ATOMIC_FLAG_INIT;
    // Read before it is written: every card's thread comes by in every chain, and a write takes the line from the others.
    if (shared == 0u || said.test(std::memory_order_relaxed) || said.test_and_set(std::memory_order_relaxed)) return;
    std::fprintf(stderr, "[INFO] BANZ_CORE_SHARED_STREAM: first chain with one stream for all cores, %u of %zu ops\n",
                 shared, ops);
}

class SharedStream {
public:
    static constexpr uint32_t kCores    = 24u;
    static constexpr uint32_t kBoxBytes = 80u;  // the longest encoding of a box
    static constexpr uint32_t kLine     = 64u;
    static constexpr uint32_t kKeptSets = 64u;  // more than that at the start of a chain: begin anew
    using PerCore                       = std::array<uint32_t, kCores>;

    // What decides every core's box: grid, box size and first coordinate in five dimensions, and the first core.
    using BoxKey = std::array<uint32_t, 16>;
    using BoxSet = std::array<std::array<uint8_t, kBoxBytes>, kCores>;  // every core's box, encoded

    // A new chain. The box sets stay: the same few grids come back in every chain.
    void clear(uint32_t box_bytes) noexcept {
        size_ = 0u, ops_ = 0u, open_ = in_run_ = false;
        sites_.clear(), steps_.clear(), runs_.clear();
        if (box_bytes != box_bytes_ || n_sets_ >= kKeptSets) n_sets_ = 0u;
        box_bytes_ = box_bytes;
    }

    bool     in_run() const noexcept { return in_run_; }
    bool     empty() const noexcept { return runs_.empty(); }
    uint32_t ops() const noexcept { return ops_; }

    // From here on ops go into the shared stream. `bytes` and `steps`: what each core's own buffer and list hold now,
    // every segment closed.
    void begin_run(const PerCore& bytes, const PerCore& steps) {
        runs_.push_back(Run{bytes, steps, size_, size_, count(sites_), count(sites_), count(steps_), count(steps_)});
        in_run_ = true;
    }

    // The next op: closes the segment before it, lists the op's common bytes (`common`) and gives `most` bytes of room.
    uint8_t* begin_op(StreamStep common, uint32_t most) {
        close_segment();
        steps_.push_back(common);
        seg_beg_ = size_, open_ = true, ++ops_;
        if (bytes_.size() < size_t(size_) + most + kLine) bytes_.resize((size_t(size_) + most + kLine) * 2u);
        return bytes_.data() + size_;
    }
    // The op ends at `end`; `last_ctl` is the caller's place of its last control word (SIZE_MAX: none).
    void end_op(const uint8_t* end, const uint8_t* last_ctl) noexcept {
        size_     = static_cast<uint32_t>(end - bytes_.data());
        last_ctl_ = last_ctl == nullptr ? SIZE_MAX : static_cast<size_t>(last_ctl - (bytes_.data() + seg_beg_));
    }

    // The box set of `key`, filled by `fill(code of all cores)` the first time a chain needs it.
    template <class Fill>
    uint32_t box_set(const BoxKey& key, Fill&& fill) {
        for (uint32_t i = n_sets_; i-- > 0u;) {
            if (keys_[i] == key) return i;
        }
        if (n_sets_ == sets_.size()) sets_.emplace_back(), keys_.emplace_back();
        keys_[n_sets_] = key;
        fill(sets_[n_sets_]);
        return n_sets_++;
    }
    void box_at(const uint8_t* p, uint32_t set) { sites_.push_back({offset(p), set}); }
    void monitor_at(const uint8_t* p) { sites_.push_back({offset(p), kMonitor}); }

    // The run ends: its closed part stays, the open segment is written into every core's own buffer by
    // `take(core, bytes, last_ctl)`; the bytes are valid during the call.
    template <class Take>
    void end_run(const std::array<uint64_t, kCores>& monitors, uint32_t cores, Take&& take) {
        Run&           r   = runs_.back();
        const uint32_t len = size_ - seg_beg_;
        uint32_t       first = count(sites_);
        while (first > r.site_beg && sites_[first - 1u].off >= seg_beg_) --first;
        for (uint32_t c = 0u; c < cores; ++c) {
            own_words(first, count(sites_), c, monitors[c]);
            take(c, bytes_.data() + seg_beg_, len, last_ctl_);
        }
        sites_.resize(first);
        size_ = seg_beg_, open_ = in_run_ = false;
        r.byte_end = size_, r.site_end = first, r.step_end = count(steps_);
    }

    uint32_t bytes() const noexcept { return size_; }
    uint32_t steps() const noexcept { return count(steps_); }

    // Core `c`'s whole list: its own entries and the runs' between them, private offsets counted through both.
    const std::vector<StreamStep>& core_steps(uint32_t c, const std::vector<StreamStep>& own) {
        merged_.resize(own.size() + steps_.size());
        StreamStep* out = merged_.data();
        uint32_t    at = 0u, before = 0u;
        const auto  add = [&out](const StreamStep* s, uint32_t n, uint32_t shift) {
            for (uint32_t i = 0u; i < n; ++i) {
                out[i] = {s[i].off + ((s[i].len_and_flag & kStepFlags) != 0u ? 0u : shift), s[i].len_and_flag};
            }
            out += n;
        };
        for (const Run& r : runs_) {
            add(own.data() + at, r.core_steps[c] - at, before);
            add(steps_.data() + r.step_beg, r.step_end - r.step_beg, r.core_bytes[c]);
            at = r.core_steps[c], before = r.byte_end;
        }
        add(own.data() + at, static_cast<uint32_t>(own.size()) - at, before);
        return merged_;
    }

    // Core `c`'s whole private bytes, in pieces of whole lines, through `put(bytes, length)`.
    template <class Put>
    void write_core(uint32_t c, uint64_t monitor, const uint8_t* own, uint32_t own_bytes, Put&& put) {
        uint32_t at = 0u;
        for (const Run& r : runs_) {
            if (r.core_bytes[c] > at) put(own + at, r.core_bytes[c] - at);
            own_words(r.site_beg, r.site_end, c, monitor);
            if (r.byte_end > r.byte_beg) put(bytes_.data() + r.byte_beg, r.byte_end - r.byte_beg);
            at = r.core_bytes[c];
        }
        if (own_bytes > at) put(own + at, own_bytes - at);
    }

private:
    static constexpr uint32_t kMonitor = UINT32_MAX;
    struct Site {
        uint32_t off;
        uint32_t set;  // the box set, or kMonitor
    };
    struct Run {
        PerCore  core_bytes, core_steps;
        uint32_t byte_beg, byte_end, site_beg, site_end, step_beg, step_end;
    };

    template <class V>
    static uint32_t count(const V& v) noexcept { return static_cast<uint32_t>(v.size()); }
    uint32_t        offset(const uint8_t* p) const noexcept { return static_cast<uint32_t>(p - bytes_.data()); }

    void close_segment() {
        if (!open_) return;
        steps_.push_back({seg_beg_, size_ - seg_beg_});
        const uint32_t pad = (kLine - (size_ & (kLine - 1u))) & (kLine - 1u);
        std::memset(bytes_.data() + size_, 0, pad);
        size_ += pad, open_ = false;
    }

    void own_words(uint32_t beg, uint32_t end, uint32_t core, uint64_t monitor) noexcept {
        uint8_t* const p = bytes_.data();
        for (uint32_t i = beg; i < end; ++i) {
            const Site s = sites_[i];
            if (s.set == kMonitor) {
                std::memcpy(p + s.off, &monitor, sizeof(monitor));
            } else if (box_bytes_ == 56u) {
                std::memcpy(p + s.off, sets_[s.set][core].data(), 56u);
            } else {
                std::memcpy(p + s.off, sets_[s.set][core].data(), box_bytes_);
            }
        }
    }

    std::vector<uint8_t>    bytes_;
    std::vector<Site>       sites_;
    std::vector<StreamStep> steps_, merged_;
    std::vector<Run>        runs_;
    std::vector<BoxKey>     keys_;  // of sets_, side by side: a chain looks through them once an op
    std::vector<BoxSet>     sets_;
    size_t                  last_ctl_  = SIZE_MAX;
    uint32_t                n_sets_    = 0u;
    uint32_t                size_      = 0u;
    uint32_t                seg_beg_   = 0u;
    uint32_t                box_bytes_ = kBoxBytes;
    uint32_t                ops_       = 0u;
    bool                    open_      = false;
    bool                    in_run_    = false;
};

}  // namespace banz::core::chain
