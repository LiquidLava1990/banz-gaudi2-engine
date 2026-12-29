// SPDX-License-Identifier: Apache-2.0
#pragma once
// A switch that only runs beside some settings: what it needs, what it refuses, and the start refusals that name the
// setting at fault. The caller passes its own table and how a setting is read, so a test reads a map instead of getenv.
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>

namespace banz::core::sw {

using EnvGet = const char* (*)(const char*);

inline const char* from_getenv(const char* name) { return std::getenv(name); }

// Unset, empty or "0" is off, "1" is on; anything else is refused naming the value.
inline bool parse_zero_one(const char* name, const char* v, bool& on, std::string& err) {
    on = v != nullptr && std::strcmp(v, "1") == 0;
    if (on || v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) return true;
    err = std::string(name) + "=" + v + " is neither 0 nor 1";
    return false;
}

inline bool reads_as(EnvGet get, const char* name, const char* want) {
    const char* v = get(name);
    return v != nullptr && std::strcmp(v, want) == 0;
}

// Set to something other than "" and "0".
inline bool set_nonzero(EnvGet get, const char* name) {
    const char* v = get(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// A setting beside a switch and why it matters: one that must be "1", or one that must stay unset or "0".
struct SwitchNote {
    const char* name;
    const char* why;
};

// The first setting that keeps `env` from running, as a refusal; empty when it is off or nothing is in the way.
inline std::string switch_conflict(EnvGet get, const char* env, std::span<const SwitchNote> needs,
                                   std::span<const SwitchNote> refuses) {
    bool        on = false;
    std::string err;
    if (!parse_zero_one(env, get(env), on, err)) return err;
    if (!on) return {};
    const std::string pre = std::string(env) + "=1 ";
    for (const SwitchNote& n : needs) {
        if (!reads_as(get, n.name, "1")) return pre + "needs " + n.name + "=1 (" + n.why + ")";
    }
    for (const SwitchNote& r : refuses) {
        if (set_nonzero(get, r.name)) return pre + "refuses " + r.name + "=" + get(r.name) + ": " + r.why;
    }
    return {};
}

// The start refusal when `part` declined (`why`) while a switch that must keep it on is set; empty when none is.
inline std::string decline_refusal(EnvGet get, std::span<const char* const> keep, const char* part,
                                   const std::string& why) {
    for (const char* name : keep) {
        if (!set_nonzero(get, name)) continue;
        return std::string(part) + " declined (" + why + ") with " + name + "=" + get(name) +
               ", which must keep it on: start refused (unset " + name + " to run without it)";
    }
    return {};
}

}  // namespace banz::core::sw
