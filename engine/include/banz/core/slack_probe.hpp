#pragma once
// Common core: the host slack probe of a chain cut into segments at host hooks (a measurement aid, off by default).
// On one rank a sleep of sleep_us comes before the host hooks of one segment; the segment rotates with the step over a
// chosen list plus one control step without a sleep, so one run gives the step time with the sleep before each listed
// segment and without it. A step that grows by the whole sleep had its host on the path at that segment; a step that
// does not grow had at least that much card work queued ahead of the host. Switches: BANZ_CORE_SLACK_PROBE_US (unset or
// 0: off; at most 20,000), BANZ_CORE_SLACK_PROBE_RANK (default 0), BANZ_CORE_SLACK_PROBE_SEGS (comma list of segment
// indexes, at most 32 entries; default 0 to 15). A malformed value keeps the probe off and says why once.

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

namespace banz::core::slack_probe {

inline constexpr uint32_t kMaxSegs     = 32u;
inline constexpr uint32_t kMaxSleepUs  = 20000u;
inline constexpr uint32_t kMaxSegIndex = 1023u;
inline constexpr uint32_t kMaxRank     = 63u;
inline constexpr uint32_t kDefaultSegs = 16u;

struct Config {
    uint32_t                       sleep_us = 0u;  // 0: off
    uint32_t                       rank     = 0u;  // the rank that sleeps
    uint32_t                       n_segs   = 0u;  // listed segments
    std::array<uint32_t, kMaxSegs> segs{};
};

// A whole decimal number up to `max`; false for anything else.
inline bool parse_u32(const char* text, uint32_t max, uint32_t& out) noexcept {
    if (text == nullptr || *text == '\0') return false;
    uint64_t v = 0u;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10u + static_cast<uint64_t>(*p - '0');
        if (v > max) return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

// The comma list of segment indexes into `c`; false when an entry is malformed or the list is too long.
inline bool parse_segs(const char* text, Config& c) {
    c.n_segs = 0u;
    std::string item;
    for (const char* p = text;; ++p) {
        if (*p != ',' && *p != '\0') {
            item.push_back(*p);
            continue;
        }
        uint32_t v = 0u;
        if (c.n_segs == kMaxSegs || !parse_u32(item.c_str(), kMaxSegIndex, v)) return false;
        c.segs[c.n_segs++] = v;
        item.clear();
        if (*p == '\0') return true;
    }
}

// The probe from the three switch values (nullptr: unset); off, with the reason in `why`, when a value is malformed.
inline Config parse(const char* us, const char* rank, const char* segs, std::string& why) {
    Config c;
    why.clear();
    if (us == nullptr) return c;
    if (!parse_u32(us, kMaxSleepUs, c.sleep_us)) {
        why = "BANZ_CORE_SLACK_PROBE_US is not a whole number of microseconds up to 20000";
        return Config{};
    }
    if (c.sleep_us == 0u) return Config{};
    if (rank != nullptr && !parse_u32(rank, kMaxRank, c.rank)) {
        why = "BANZ_CORE_SLACK_PROBE_RANK is not a rank from 0 to 63";
        return Config{};
    }
    if (segs == nullptr) {
        c.n_segs = kDefaultSegs;
        for (uint32_t i = 0u; i < kDefaultSegs; ++i) c.segs[i] = i;
    } else if (!parse_segs(segs, c)) {
        why = "BANZ_CORE_SLACK_PROBE_SEGS is not a comma list of at most 32 segment indexes up to 1023";
        return Config{};
    }
    return c;
}

// The segment that sleeps at `step`: the listed segments in turn, then one control step (-1) without a sleep.
inline int32_t segment_at(const Config& c, uint64_t step) noexcept {
    if (c.sleep_us == 0u || c.n_segs == 0u) return -1;
    const uint64_t slot = step % (static_cast<uint64_t>(c.n_segs) + 1u);
    return slot == c.n_segs ? -1 : static_cast<int32_t>(c.segs[slot]);
}

// The segment `rank` sleeps before at its next measured step (`counter` counts those steps), or -1; the probe rank logs
// one line a step, read beside the step time line that follows it.
inline int32_t begin_step(const Config& c, uint32_t rank, bool measured, uint64_t& counter) {
    if (c.sleep_us == 0u || rank != c.rank || !measured) return -1;
    const uint64_t step = counter++;
    const int32_t  seg  = segment_at(c, step);
    std::fprintf(stderr, "[SLACK_PROBE] step=%llu seg=%d us=%u\n", static_cast<unsigned long long>(step), seg,
                 c.sleep_us);
    return seg;
}

// Sleeps and returns true when this step's probe segment is `seg_index`.
inline bool before_segment(const Config& c, int32_t probe_seg, uint32_t seg_index) {
    if (probe_seg < 0 || static_cast<uint32_t>(probe_seg) != seg_index) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(c.sleep_us));
    return true;
}

// The probe of this process, parsed once from the switches; one line when it is on or refused.
inline const Config& from_env() {
    static const Config c = [] {
        std::string  why;
        const Config parsed = parse(std::getenv("BANZ_CORE_SLACK_PROBE_US"), std::getenv("BANZ_CORE_SLACK_PROBE_RANK"),
                                    std::getenv("BANZ_CORE_SLACK_PROBE_SEGS"), why);
        if (!why.empty()) std::fprintf(stderr, "[SLACK_PROBE] off: %s\n", why.c_str());
        if (parsed.sleep_us != 0u) {
            std::fprintf(stderr, "[SLACK_PROBE] on: %u us on rank %u before %u listed segments, then a control step\n",
                         parsed.sleep_us, parsed.rank, parsed.n_segs);
        }
        return parsed;
    }();
    return c;
}

// The hook's two calls: once a step on each rank's own thread, then before each segment's host hooks.
inline int32_t begin_step(uint32_t rank, bool measured) {
    thread_local uint64_t counter = 0u;
    return begin_step(from_env(), rank, measured, counter);
}

inline void before_segment(int32_t probe_seg, uint32_t seg_index) {
    if (probe_seg >= 0) (void)before_segment(from_env(), probe_seg, seg_index);
}

}  // namespace banz::core::slack_probe
