// Core completion watch (cg_watch.hpp): a fixed table of card streams, each with a ring of its last submits. A writer
// takes its slot with one atomic add, fills it with relaxed stores and stores the slot's end last with release; the
// timeout line reads any stream with acquire and relaxed loads. No lock, no allocation on the submit path.
#include "banz/core/cg_watch.hpp"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>

namespace banz::core::cg_watch {

namespace {

constexpr uint32_t kTaken  = 1u << 31;
constexpr uint32_t kListed = 8u;  // submits named behind the stuck one

struct Submit {
    std::atomic<uint64_t>    end{0u};  // the submit's last completion value (0: empty slot)
    std::atomic<uint64_t>    inc{0u};
    std::atomic<uint64_t>    id{0u};
    std::atomic<uint32_t>    ops{0u};
    std::atomic<const char*> kind{nullptr};
    std::atomic<int64_t>     at_ns{0};
    std::atomic<uint32_t>    pi{0u};
    std::atomic<uint32_t>    len{0u};
    std::atomic<uint32_t>    ring{0u};    // 0: place not known
    std::atomic<uint32_t>    writer{0u};  // the submitting thread's number (1, 2, ... in order of first submit)
};

struct Stream {
    std::atomic<uint32_t>                 key{0u};  // kTaken | module << 8 | cg; 0 = free
    std::atomic<uint64_t>                 submitted{0u};
    std::atomic<uint64_t>                 seen{0u};
    std::atomic<uint64_t>                 count{0u};  // submits noted
    std::atomic<const volatile uint64_t*> fence{nullptr};
    Submit                                ring[kRing];
};

struct Tag {
    const char* kind = nullptr;
    uint64_t    id   = 0u;
    uint32_t    ops  = 0u;
};

constinit Stream                g_streams[kStreams];
constinit thread_local Tag      t_tag{};
constinit thread_local uint32_t t_writer = 0u;
constinit std::atomic<uint32_t> g_writers{0u};

uint32_t writer_number() noexcept {
    if (t_writer == 0u) t_writer = g_writers.fetch_add(1u, std::memory_order_relaxed) + 1u;
    return t_writer;
}

uint32_t key_of(uint32_t module, uint32_t cg) noexcept { return kTaken | ((module & 0xFFFFu) << 8) | (cg & 0xFFu); }

int64_t now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

Stream* find(uint32_t key) noexcept {
    for (Stream& s : g_streams) {
        if (s.key.load(std::memory_order_acquire) == key) return &s;
    }
    return nullptr;
}

Stream* find_or_take(uint32_t key) noexcept {
    if (Stream* s = find(key)) return s;
    for (Stream& s : g_streams) {
        uint32_t seen = 0u;
        if (s.key.compare_exchange_strong(seen, key, std::memory_order_acq_rel) || seen == key) return &s;
    }
    return nullptr;
}

std::string fmt(const char* f, auto... args) {
    char buf[256];
    const int n = std::snprintf(buf, sizeof(buf), f, args...);
    return n <= 0 ? std::string{} : std::string(buf, static_cast<size_t>(n) < sizeof(buf) ? size_t(n) : sizeof(buf) - 1u);
}

// " at=<ring offset> len=<bytes>[ wraps] w<writer>", or " at=? w<writer>" when the place is not known.
std::string place_text(const Submit& e) {
    const uint32_t ring   = e.ring.load(std::memory_order_relaxed);
    const uint32_t writer = e.writer.load(std::memory_order_relaxed);
    if (ring == 0u) return fmt(" at=? w%u", writer);
    const uint32_t at  = e.pi.load(std::memory_order_relaxed) % ring;
    const uint32_t len = e.len.load(std::memory_order_relaxed);
    return fmt(" at=%u len=%u%s w%u", at, len, uint64_t(at) + len > ring ? " wraps" : "", writer);
}

// The ring slots of `s` from the oldest kept submit to the newest.
template <class Fn>
void each_kept(const Stream& s, Fn&& fn) {
    const uint64_t n     = s.count.load(std::memory_order_acquire);
    const uint64_t first = n > kRing ? n - kRing : 0u;
    for (uint64_t i = first; i < n; ++i) fn(s.ring[i % kRing]);
}

std::string submit_text(const Submit& e, int64_t now) {
    const uint64_t    end  = e.end.load(std::memory_order_acquire);
    const uint64_t    inc  = e.inc.load(std::memory_order_relaxed);
    const char*       kind = e.kind.load(std::memory_order_relaxed);
    const long long   age  = static_cast<long long>((now - e.at_ns.load(std::memory_order_relaxed)) / 1000000);
    return fmt("%s id=0x%" PRIx64 " ops=%u completions %" PRIu64 " to %" PRIu64,
               kind != nullptr ? kind : "ccb", e.id.load(std::memory_order_relaxed),
               e.ops.load(std::memory_order_relaxed), end - inc + 1u, end) +
           place_text(e) + fmt(" age=%lldms", age);
}

// Kept neighbours that do not follow on: ring place (when both are known) or completion range. Slots not yet filled
// (end 0) are skipped.
struct RingCheck {
    uint32_t writers = 0u;
    uint32_t breaks  = 0u;
};

bool follows(const Submit& prev, const Submit& e) noexcept {
    const uint64_t prev_end = prev.end.load(std::memory_order_acquire);
    if (e.end.load(std::memory_order_acquire) - e.inc.load(std::memory_order_relaxed) != prev_end) return false;
    if (prev.ring.load(std::memory_order_relaxed) == 0u || e.ring.load(std::memory_order_relaxed) == 0u) return true;
    return e.pi.load(std::memory_order_relaxed) ==
           prev.pi.load(std::memory_order_relaxed) + prev.len.load(std::memory_order_relaxed);
}

RingCheck ring_check(const Stream& s) {
    RingCheck     out;
    uint32_t      seen[kRing] = {};
    const Submit* prev        = nullptr;
    each_kept(s, [&](const Submit& e) {
        if (e.end.load(std::memory_order_acquire) == 0u) return;
        const uint32_t w   = e.writer.load(std::memory_order_relaxed);
        bool           old = false;
        for (uint32_t i = 0u; i < out.writers && !old; ++i) old = seen[i] == w;
        if (!old && out.writers < kRing) seen[out.writers++] = w;
        if (prev != nullptr && !follows(*prev, e)) ++out.breaks;
        prev = &e;
    });
    return out;
}

std::string stuck_text(const Stream& s, uint64_t current) {
    const uint64_t want = current + 1u;
    const int64_t  now  = now_ns();
    const Submit*  hit  = nullptr;
    each_kept(s, [&](const Submit& e) {
        const uint64_t end = e.end.load(std::memory_order_acquire);
        if (end >= want && end - e.inc.load(std::memory_order_relaxed) < want) hit = &e;
    });
    if (hit == nullptr) return fmt("stuck at %" PRIu64 ": not in the last %u submits", want, kRing);
    const uint64_t hit_end = hit->end.load(std::memory_order_acquire);
    std::string    behind;
    uint32_t       n_behind = 0u;
    each_kept(s, [&](const Submit& e) {
        if (e.end.load(std::memory_order_acquire) <= hit_end) return;
        if (n_behind++ < kListed) behind += (n_behind == 1u ? ": " : ", ") + submit_text(e, now);
    });
    return fmt("stuck at %" PRIu64 ": ", want) + submit_text(*hit, now) + fmt("; behind it %u", n_behind) + behind;
}

std::string stream_text(const Stream& s, uint32_t key) {
    const volatile uint64_t* f    = s.fence.load(std::memory_order_relaxed);
    const std::string        fval = f != nullptr ? std::to_string(*f) : std::string("none");
    const uint64_t           n    = s.count.load(std::memory_order_acquire);
    std::string out = fmt(" mod%u cg%u sub=%" PRIu64 " seen=%" PRIu64 " fence=", (key >> 8) & 0xFFFFu, key & 0xFFu,
                          s.submitted.load(std::memory_order_relaxed), s.seen.load(std::memory_order_relaxed));
    out += fval;
    const RingCheck rc = ring_check(s);
    out += fmt(" writers=%u breaks=%u", rc.writers, rc.breaks);
    if (n == 0u) return out + " last=none";
    const Submit& e    = s.ring[(n - 1u) % kRing];
    const char*   kind = e.kind.load(std::memory_order_relaxed);
    return out + fmt(" last=%s id=0x%" PRIx64 " ops=%u", kind != nullptr ? kind : "ccb",
                     e.id.load(std::memory_order_relaxed), e.ops.load(std::memory_order_relaxed));
}

std::string flat(const std::string& text) {
    std::string out;
    for (const char c : text) {
        if (c == '\n') out += " | ";
        else out += c;
    }
    return out;
}

}  // namespace

void tag(const char* kind, uint64_t id, uint32_t ops) noexcept { t_tag = Tag{kind, id, ops}; }

void note_submit(uint32_t module, uint32_t cg, uint64_t target, uint64_t inc, const volatile uint64_t* fence,
                 Place place) noexcept {
    const Tag t = t_tag;
    t_tag       = Tag{};
    Stream* s   = find_or_take(key_of(module, cg));
    if (s == nullptr) return;
    // One atomic add takes the slot, so a second writer on the same stream gets its own slot and shows as a break.
    const uint64_t n = s->count.fetch_add(1u, std::memory_order_acq_rel);
    Submit&        e = s->ring[n % kRing];
    e.end.store(0u, std::memory_order_relaxed);
    e.inc.store(inc == 0u ? 1u : inc, std::memory_order_relaxed);
    e.id.store(t.id, std::memory_order_relaxed);
    e.ops.store(t.ops, std::memory_order_relaxed);
    e.kind.store(t.kind, std::memory_order_relaxed);
    e.at_ns.store(now_ns(), std::memory_order_relaxed);
    e.pi.store(place.pi, std::memory_order_relaxed);
    e.len.store(place.len, std::memory_order_relaxed);
    e.ring.store(place.ring, std::memory_order_relaxed);
    e.writer.store(writer_number(), std::memory_order_relaxed);
    e.end.store(target, std::memory_order_release);
    s->submitted.store(target, std::memory_order_relaxed);
    s->fence.store(fence, std::memory_order_relaxed);
}

void note_seen(uint32_t module, uint32_t cg, uint64_t value) noexcept {
    if (Stream* s = find(key_of(module, cg))) s->seen.store(value, std::memory_order_relaxed);
}

std::string timeout_line(uint32_t module, uint32_t cg, uint64_t target, uint64_t current, const std::string& engines) {
    std::string out = fmt("[FAULT] cg timeout mod=%u cg=%u target=%" PRIu64 " current=%" PRIu64 " short=%" PRIu64,
                          module, cg, target, current, target > current ? target - current : 0u);
    const Stream* s = find(key_of(module, cg));
    out += s != nullptr ? "; " + stuck_text(*s, current) : std::string("; stream not watched");
    out += "; ranks:";
    for (const Stream& r : g_streams) {
        const uint32_t key = r.key.load(std::memory_order_acquire);
        if (key != 0u) out += stream_text(r, key);
    }
    return out + "; engines: " + (engines.empty() ? std::string("none") : flat(engines));
}

std::string timeout_report(uint32_t module, uint32_t cg, uint64_t target, uint64_t current, const std::string& engines,
                           const std::string& nic) {
    const std::string line = timeout_line(module, cg, target, current, engines);
    if (nic.empty()) return line;
    const std::string tail = "; nic: " + nic;
    if (line.size() + tail.size() <= kLineMax) return line + tail;
    return line + "\n" + fmt("[FAULT] nic mod=%u cg=%u: ", module, cg) + nic;
}

void reset_for_test() noexcept {
    for (Stream& s : g_streams) {
        for (Submit& e : s.ring) e.end.store(0u, std::memory_order_relaxed);
        s.submitted.store(0u, std::memory_order_relaxed);
        s.seen.store(0u, std::memory_order_relaxed);
        s.count.store(0u, std::memory_order_relaxed);
        s.fence.store(nullptr, std::memory_order_relaxed);
        s.key.store(0u, std::memory_order_release);
    }
}

}  // namespace banz::core::cg_watch
