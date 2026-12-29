#pragma once
// A setup a runner does once for a size it serves (host pages, launch tables, a plan) belongs before it says ready:
// done while serving, a user waits for it (the first 512 row prompt piece after a start paid 158 to 2,392 ms of launch
// table setup, 12-24). The watch counts setups by kind before and after ready for every model and layout; a setup after
// ready prints one [WARN] line with its kind, size and time, with or without any switch, so a card log shows the loss.
#include <cstdint>
#include <string>
#include <string_view>

namespace banz::core {

struct SetupCounts {
    uint64_t before    = 0u;
    uint64_t after     = 0u;
    double   before_ms = 0.0;
    double   after_ms  = 0.0;
};

// The runner says ready from here on: every later setup is late.
void setup_ready() noexcept;
bool setup_is_ready() noexcept;

// One setup of `kind` for size `size` (rows of a bucket, bytes) that took `ms`; true when it ran after ready. `say`
// prints the late line (one rank of several says it; every rank counts).
bool note_setup(std::string_view kind, uint64_t size, double ms, bool say);

SetupCounts setup_counts();

// One line for the start log: "setups before ready N (x ms), after ready M (y ms)".
std::string setup_line();

// Test seam: not ready, no counts.
void reset_setup_watch();

} // namespace banz::core
