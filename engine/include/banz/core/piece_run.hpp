// The one rule for a piece of rows that could not run as planned, for every part that lends the shared scratch region
// (banz/core/scratch_region.hpp) or keeps its weights in on-chip windows (banz/core/weight_windows.hpp):
//
//   no room in the region   the piece runs as two halves, each under this rule again
//   the windows refuse      the same rows run again on the path without windows, which takes its own, larger, room
//   anything else           ends the piece; the caller takes its slow path
#pragma once

#include <cstdint>

namespace banz::core {

enum class PieceEnd : uint8_t { kRan, kFailed, kNoRoom, kNoWindows };

// run(first, rows, windows) tries `rows` rows from row `first`. A try that ends with kNoRoom or kNoWindows has left the
// piece's output as it was. True when every row ran.
template <class Run>
bool run_piece(uint32_t first, uint32_t rows, bool windows, Run& run) {
    const PieceEnd end = run(first, rows, windows);
    if (end == PieceEnd::kNoWindows && windows) return run_piece(first, rows, false, run);
    if (end != PieceEnd::kNoRoom || rows < 2u) return end == PieceEnd::kRan;
    const uint32_t half = rows / 2u;
    return run_piece(first, half, windows, run) && run_piece(first + half, rows - half, windows, run);
}

template <class Run>
bool run_piece(uint32_t rows, bool windows, Run& run) {
    return run_piece(0u, rows, windows, run);
}

} // namespace banz::core
