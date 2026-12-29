// Common core: the fresh memory fill (BANZ_CORE_FRESH_FILL, a diagnostic, off unless 1 or on).
//
// A fault hunt for reads of card memory that nothing wrote since a plan got it. When a plan is built or rebuilt, the
// caller notes every card span the plan was newly handed (its buffers in the activation arena, scratch it allocated,
// caches it allocated); before the plan's first launch the spans are filled with 0xFF bytes. 0xFF is NaN in every
// type the engine reads: bf16 0xFFFF, f16 0xFFFF and f32 0xFFFFFFFF (all exponent bits, mantissa not 0) and FP8 E4M3
// and E5M2 0xFF. So any read before a write turns into a NaN that the step guard (finite_guard.hpp) or the pick rule
// refuses, every time, instead of a leftover that only sometimes is not finite. Never for live: the fill waits for
// the card to go idle and copies every span (about 10 GB/s, 1.5 GiB in about 0.15 s).
// The card comes through Port, so a host test stands in for it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace banz::core::fresh_fill {

inline constexpr uint8_t kFillByte = 0xFFu;

// "1" and "on" are on; unset, empty and anything else are off (a diagnostic is never on by accident).
inline bool parse_switch(const char* v) noexcept {
    return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0);
}

inline bool fill_on() noexcept {
    static const bool on = parse_switch(std::getenv("BANZ_CORE_FRESH_FILL"));
    return on;
}

struct Span {
    uint64_t    va    = 0u;
    uint64_t    bytes = 0u;
    std::string what;  // the first buffer noted for this span, for the log line
};

// The card: `host()` is a host buffer of `chunk` bytes the card can copy from; `copy(va, n)` copies its first n bytes
// to card address va and returns only when done; `idle()` returns once no launch still runs on the card.
struct Port {
    std::function<uint8_t*()>                                     host;
    uint64_t                                                      chunk = 0u;
    std::function<bool(uint64_t va, uint64_t n, std::string* err)> copy;
    std::function<bool(std::string* err)>                         idle;
};

struct Result {
    bool     ok     = true;
    uint32_t spans  = 0u;
    uint64_t bytes  = 0u;
    uint32_t copies = 0u;
};

// The spans noted since the last fill; overlapping and touching spans are merged, so no byte is copied twice.
class Notes {
public:
    void note(uint64_t va, uint64_t bytes, const char* what) {
        if (va == 0u || bytes == 0u || va + bytes < va) return;
        spans_.push_back(Span{va, bytes, what != nullptr ? what : "buffer"});
    }

    bool empty() const noexcept { return spans_.empty(); }
    void clear() noexcept { spans_.clear(); }

    std::vector<Span> merged() const {
        std::vector<Span> s = spans_;
        std::sort(s.begin(), s.end(), [](const Span& a, const Span& b) { return a.va < b.va; });
        std::vector<Span> out;
        for (const Span& x : s) {
            if (!out.empty() && x.va <= out.back().va + out.back().bytes) {
                out.back().bytes = std::max(out.back().bytes, x.va + x.bytes - out.back().va);
                continue;
            }
            out.push_back(x);
        }
        return out;
    }

private:
    std::vector<Span> spans_;
};

// Fills one span in copies of at most port.chunk bytes from the host buffer already holding kFillByte.
inline bool fill_span(const Port& port, const Span& s, Result& r, std::string* err) {
    for (uint64_t off = 0u; off < s.bytes; off += port.chunk) {
        const uint64_t n = std::min(port.chunk, s.bytes - off);
        if (!port.copy(s.va + off, n, err)) return false;
        ++r.copies;
    }
    r.bytes += s.bytes;
    ++r.spans;
    return true;
}

// Waits for the card, then fills every noted span with kFillByte and clears the notes (also on failure, so a later
// rebuild never fills an old plan's spans).
inline Result fill(Notes& notes, const Port& port, std::string* err) {
    Result r;
    const std::vector<Span> spans = notes.merged();
    notes.clear();
    if (spans.empty()) return r;
    uint8_t* host = port.host ? port.host() : nullptr;
    if (host == nullptr || port.chunk == 0u || !port.copy || !port.idle) {
        if (err != nullptr) *err = "fresh fill: the card port has no host buffer, chunk, copy or idle wait";
        return (r.ok = false, r);
    }
    if (!port.idle(err)) return (r.ok = false, r);
    std::memset(host, kFillByte, static_cast<size_t>(port.chunk));
    for (const Span& s : spans) {
        if (!fill_span(port, s, r, err)) return (r.ok = false, r);
    }
    return r;
}

// The log line of one fill: "[FRESH_FILL] rank 2 rows 8: 41 spans, 123456 B filled with 0xFF before the first launch".
inline std::string line(uint32_t rank, uint32_t rows, const Result& r, const std::string& err) {
    std::string s = "[FRESH_FILL] rank " + std::to_string(rank) + " rows " + std::to_string(rows) + ": " +
                    std::to_string(r.spans) + " spans, " + std::to_string(r.bytes) +
                    " B filled with 0xFF before the first launch (BANZ_CORE_FRESH_FILL)";
    if (!r.ok) s += "; FAILED: " + err;
    return s;
}

}  // namespace banz::core::fresh_fill
