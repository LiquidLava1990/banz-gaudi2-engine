#pragma once
// When the key gather of a tile may start in a matrix attention chain that rotates its key banks.
//   The gather of tile t writes key bank t % banks, which tile t - banks used last: its QK reads it as keys and its PV
//   reads it as values, PV after QK. The merge of that tile reads the output and the row sums only, never the bank.
//   kAfterMerge: the gather waits for the merge of tile t - banks (the form before this switch; with one O bank the
//   merge comes after that PV). kAfterMatrix: it waits for that PV, the bank's last reader, so it may run while the
//   merge still runs. A matrix job signals when its output is written, which the merge's own read of PV's output
//   already relies on. The tiles' numbers do not change, only when the gather starts.
//   Switch BANZ_CORE_ATTN_GATHER_EARLY, on only at "1" (off by default).
#include "banz/core/switch_text.hpp"
#include <cstdint>
#include <cstdlib>

namespace banz::core {

enum class GatherRelease : uint8_t {
    kNone,         // the bank was never used before in this chain
    kAfterMerge,   // waits for the merge of tile t - banks
    kAfterMatrix,  // waits for the PV of tile t - banks
};

inline bool attn_gather_early_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_CORE_ATTN_GATHER_EARLY");
    return on;
}

inline GatherRelease gather_release(uint32_t tile, uint32_t banks, bool early) noexcept {
    if (banks == 0u || tile < banks) return GatherRelease::kNone;
    return early ? GatherRelease::kAfterMatrix : GatherRelease::kAfterMerge;
}

}  // namespace banz::core
