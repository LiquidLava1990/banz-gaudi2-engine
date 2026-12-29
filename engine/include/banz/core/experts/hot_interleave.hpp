#pragma once
// Hot expert matrix launches inside the cold chain (`BANZ_DSV41_CM_HOT_INTERLEAVE=1`, default off).
//
// CompactMoE pushes the matrix launches of every resident FP8 (hot) expert of a stage first and the cold experts
// after them. The matrix engine runs its queue in order and the TPC can unpack only two experts ahead (four SRAM
// slots), so with several hot experts the TPC waits for the whole hot block. With the flag the hot launches are
// spread evenly between the cold ones: before cold unit i, hot units up to hot_units_due(i) are pushed, the rest
// after the last cold unit. Only the order in the matrix queue changes; each expert still writes its own rows and
// the scatter sums them in slot order, so the bytes are the same.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace banz::core::experts {

// "1" turns it on; unset, empty or anything else is off.
inline bool parse_cm_hot_interleave(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool cm_hot_interleave_on() noexcept {
    static const bool on = []() noexcept {
        const bool v = parse_cm_hot_interleave(std::getenv("BANZ_DSV41_CM_HOT_INTERLEAVE"));
        if (v) std::fprintf(stderr, "[INFO] cm_hot_interleave: on (hot matrix launches spread in the cold chain)\n");
        return v;
    }();
    return on;
}

// Hot units to have pushed before cold unit `cold_done` of `cold_total`: floor(cold_done * hot_total / cold_total),
// so none before the first cold unit, at most ceil(hot_total / cold_total) between two cold units, and all of them
// once every cold unit is in (the caller drains the rest after its cold loop). No cold units: all hot units.
inline uint32_t hot_units_due(uint32_t cold_done, uint32_t cold_total, uint32_t hot_total) noexcept {
    if (cold_total == 0u || cold_done >= cold_total) return hot_total;
    return static_cast<uint32_t>(static_cast<uint64_t>(cold_done) * hot_total / cold_total);
}

}  // namespace banz::core::experts
