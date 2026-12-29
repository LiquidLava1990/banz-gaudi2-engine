// BANZ_CORE_SCHED at a runner's start, the one reading every model's runner calls (DeepSeek and Qwen4 alike; no
// model names here). The value rules are mode_from_env's (banz/core/scheduler.hpp): unset, "", "0" or "off" = off,
// "shadow", "1" or "on"; anything else stops the start with the reason.
#pragma once

#include "banz/core/scheduler.hpp"

#include <cstdio>
#include <string>

namespace banz::core::sched {

inline const char* mode_name(Mode mode) noexcept {
    switch (mode) {
        case Mode::kShadow: return "shadow";
        case Mode::kOn: return "on";
        case Mode::kOff: break;
    }
    return "off";
}

// Reads the mode once and prints the one line that says which mode runs (stderr, "[INFO] <runner>: ..."). `no_core`
// says why the core cannot take part in this start (nullptr: it can); then shadow or on is refused rather than run
// without the core. `no_on` says why on is refused (nullptr: it is not); shadow still runs. False with the reason in
// `err` (that, or a value that is not one of the choices): the caller refuses the start with it. `name_off` false: no
// line when the mode is off (a runner whose logs stay as before).
inline bool read_start_mode(const char* runner, const char* no_core, Mode& mode, std::string& err,
                            bool name_off = true, const char* no_on = nullptr) {
    if (!mode_from_env(mode, err)) return false;
    if (mode == Mode::kOn && no_on != nullptr) {
        err = std::string("BANZ_CORE_SCHED=on is refused here: ") + no_on + "; set BANZ_CORE_SCHED=shadow or off";
        return false;
    }
    if (mode != Mode::kOff && no_core != nullptr) {
        err = std::string("BANZ_CORE_SCHED=") + mode_name(mode) + " but the core scheduler cannot take part here: " +
              no_core + "; set BANZ_CORE_SCHED=off";
        return false;
    }
    if (mode == Mode::kOff && !name_off) return true;
    std::fprintf(stderr, "[INFO] %s: BANZ_CORE_SCHED=%s (%s)\n", runner, mode_name(mode),
                 mode == Mode::kOff     ? "the loop's own scheduler alone"
                 : mode == Mode::kShadow ? "the core plans beside the loop, differences logged"
                                         : "the core decides the steps");
    return true;
}

} // namespace banz::core::sched
