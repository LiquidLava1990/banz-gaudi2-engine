// Common core: the non-finite step guard (BANZ_CORE_FINITE_GUARD, on unless 0 or off).
//
// A step's output must never be served when a real row went non-finite on the way. The pick rule
// (banz/core/pick_rule.hpp) already refuses a NaN or +inf logit, but only on the rows it reads and without saying
// where it began. This guard reads values the host already holds every layer (no extra copy or launch): a layer's
// per row values for the step's real rows only (padding rows hold leftovers by design and are never passed in).
// The first layer a rank sees bad is latched with its first bad row; the session refuses the step at its end, after
// every collective of the step finished, so no peer waits on a rank that stopped early. Cost: one OR scan of
// rows x per_row floats a layer (8 rows x 6 = 48 values; 2,048 rows x 6 about 12,000), well under 0.1 ms a step.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core::finite {

// Unset, empty, "1" and "on" are on; "0" and "off" are off; anything else stays on (the guard fails safe).
inline bool parse_switch(const char* v) noexcept {
    if (v == nullptr) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0;
}

inline bool guard_on() noexcept {
    static const bool on = parse_switch(std::getenv("BANZ_CORE_FINITE_GUARD"));
    return on;
}

// NaN, +inf and -inf: every exponent bit set.
inline bool bad_value(float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7F800000u) == 0x7F800000u;
}

// Whether any of `n` values is bad (branch free, so the compiler vectorizes it).
inline bool any_bad(const float* v, size_t n) noexcept {
    uint32_t acc = 0u;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, v + i, sizeof(bits));
        acc |= static_cast<uint32_t>((bits & 0x7F800000u) == 0x7F800000u);
    }
    return acc != 0u;
}

// The first of `rows` rows of `per_row` values holding a bad value, or -1.
inline int32_t first_bad_row(const float* v, uint32_t rows, uint32_t per_row) noexcept {
    if (v == nullptr || rows == 0u || per_row == 0u) return -1;
    if (!any_bad(v, size_t(rows) * per_row)) return -1;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (any_bad(v + size_t(r) * per_row, per_row)) return static_cast<int32_t>(r);
    }
    return -1;
}

// How many of `rows` rows hold a bad value.
inline uint32_t bad_rows(const float* v, uint32_t rows, uint32_t per_row) noexcept {
    if (v == nullptr || per_row == 0u) return 0u;
    uint32_t n = 0u;
    for (uint32_t r = 0u; r < rows; ++r) n += any_bad(v + size_t(r) * per_row, per_row) ? 1u : 0u;
    return n;
}

// One rank's finding in one step: the first layer whose values held a bad real row.
struct StepLatch {
    int32_t  layer    = -1;
    int32_t  row      = -1;
    uint32_t rows_bad = 0u;
    uint32_t rows     = 0u;

    bool tripped() const noexcept { return layer >= 0; }

    void reset() noexcept { *this = StepLatch{}; }

    // Scans layer `lid`'s values; true when this call tripped the latch (a later bad layer keeps the first).
    bool note(int32_t lid, const float* v, uint32_t n_rows, uint32_t per_row) noexcept {
        if (tripped() || lid < 0) return false;
        const int32_t first = first_bad_row(v, n_rows, per_row);
        if (first < 0) return false;
        layer    = lid;
        row      = first;
        rows_bad = bad_rows(v, n_rows, per_row);
        rows     = n_rows;
        return true;
    }

    // The same finding made on the card: layer `lid`'s first bad row (-1: none) and how many of its rows are bad.
    bool note_found(int32_t lid, int32_t first, uint32_t n_bad, uint32_t n_rows) noexcept {
        if (tripped() || lid < 0 || first < 0) return false;
        layer    = lid;
        row      = first;
        rows_bad = n_bad;
        rows     = n_rows;
        return true;
    }

    // The reason the step is refused; `what` names the values read (for example "router weights").
    std::string message(uint32_t rank, const char* what) const {
        return "non-finite " + std::string(what != nullptr ? what : "values") + " on rank " + std::to_string(rank) +
               " at layer " + std::to_string(layer) + ", row " + std::to_string(row) + " (" +
               std::to_string(rows_bad) + " of " + std::to_string(rows) +
               " rows): the input of that layer's experts is not finite, the step's output is refused "
               "(BANZ_CORE_FINITE_GUARD)";
    }
};

}  // namespace banz::core::finite
