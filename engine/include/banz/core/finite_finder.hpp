// Common core: the first bad tensor finder (BANZ_CORE_FINITE_FINDER, a diagnostic, off unless 1 or on).
//
// The step guard (finite_guard.hpp) says which layer's router weights were not finite, not which tensor went bad
// first. With this switch on, the rank that trips the guard reads back, at that moment, what the layer's launches up to
// the route left on the card, and some weights the caller adds, and logs how many values of each are not finite, in
// the order they were written. A step that does not trip costs nothing. The layer's own collectives are over by then;
// peers wait a few ms longer at the next one.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace banz::core::finite {

inline bool parse_finder(const char* v) noexcept {
    return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0);
}

inline bool finder_on() noexcept {
    static const bool on = parse_finder(std::getenv("BANZ_CORE_FINITE_FINDER"));
    return on;
}

// The proof line of a run with the switch on: once a process, whoever asks first.
inline void say_finder_on(std::FILE* to) {
    static const bool said = std::fprintf(to, "[FINITE_FINDER] on: reads a layer back only when the step guard trips\n") > 0;
    (void)said;
}

struct Tensor {
    std::string name;
    uint64_t    va      = 0u;
    uint64_t    bytes   = 0u;
    uint32_t    value   = 0u;  // bytes a value: 2 (bf16) or 4 (f32)
    uint32_t    written = 0u;  // place in the step of its last writer; weights: 0
};

// The tensors written before place `route` that nothing before it wrote over, in the order given.
inline std::vector<Tensor> live_tensors(const std::vector<Tensor>& all, uint32_t route) {
    std::vector<Tensor> out;
    for (const Tensor& t : all) {
        if (t.written >= route) continue;
        const bool over = std::any_of(all.begin(), all.end(), [&](const Tensor& o) {
            return o.written > t.written && o.written < route && o.va < t.va + t.bytes && t.va < o.va + o.bytes;
        });
        if (!over) out.push_back(t);
    }
    return out;
}

struct BadCount {
    uint64_t values = 0u, bad = 0u, first = 0u, last = 0u;
};

inline BadCount count_bad(const uint8_t* data, uint64_t bytes, uint32_t value) {
    BadCount c;
    if (data == nullptr || value == 0u) return c;
    c.values = bytes / value;
    for (uint64_t i = 0u; i < c.values; ++i) {
        uint16_t top = 0u;  // sign, exponent and the first mantissa bits, in both types
        std::memcpy(&top, data + i * value + (value - 2u), sizeof(top));
        if ((top & 0x7F80u) != 0x7F80u) continue;
        if (c.bad++ == 0u) c.first = i;
        c.last = i;
    }
    return c;
}

using ReadCard = std::function<bool(uint64_t va, void* dst, uint64_t bytes, std::string* err)>;

// One line a live tensor, then the verdict.
inline std::vector<std::string> find_bad(const std::vector<Tensor>& all, uint32_t route, const ReadCard& read,
                                         const std::string& where) {
    std::vector<std::string> lines;
    std::string              first;
    std::vector<uint8_t>     host;
    for (const Tensor& t : live_tensors(all, route)) {
        std::string err, line = "[FINITE_FINDER] " + where + " " + t.name + ": ";
        host.assign(t.bytes, 0u);
        if (!read(t.va, host.data(), t.bytes, &err)) {
            lines.push_back(line + "not read: " + err);
            continue;
        }
        const BadCount c = count_bad(host.data(), t.bytes, t.value);
        if (c.bad == 0u) {
            lines.push_back(line + "good, " + std::to_string(c.values) + " values");
            continue;
        }
        if (first.empty()) first = t.name;
        lines.push_back(line + "BAD, " + std::to_string(c.bad) + " of " + std::to_string(c.values) + " values, first " +
                        std::to_string(c.first) + ", last " + std::to_string(c.last));
    }
    lines.push_back("[FINITE_FINDER] " + where + " first bad: " + (first.empty() ? "none of those read" : first));
    return lines;
}

}  // namespace banz::core::finite
