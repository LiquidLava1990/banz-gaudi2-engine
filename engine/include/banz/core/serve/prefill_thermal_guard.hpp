// SPDX-License-Identifier: Apache-2.0
// Cold prefill chunk isolation (Wall #1) and thermal/power speculative-depth policy guard (R5/R6).
// Pure C++20 header, model free, zero heap allocation, zero card dependency.
//
// Switches (both off by default):
//   BANZ_CORE_PREFILL_CHUNK_ISOLATE=1 or on: isolate cold prefill chunks (>= 4096 prompt tokens)
//     from decode steps using chunk=1024 default (safely clamped to [64, 4096]) to prevent mixed-piece
//     CPU bounce ITL spikes.
//   BANZ_CORE_THERMAL_SPEC_GUARD=1 or on: drop speculative draft depth by 1 (floor 1) when board
//     power exceeds 580 W or temperature exceeds 76 C. Depth 0 stays 0.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace banz::core::serve::prefill_thermal {

inline constexpr const char* kPrefillChunkIsolateEnv = "BANZ_CORE_PREFILL_CHUNK_ISOLATE";
inline constexpr const char* kThermalSpecGuardEnv    = "BANZ_CORE_THERMAL_SPEC_GUARD";

inline constexpr uint32_t kDefaultColdPrefillChunk    = 1024u;
inline constexpr uint32_t kMinColdPrefillChunk        = 64u;
inline constexpr uint32_t kMaxColdPrefillChunk        = 4096u;
inline constexpr uint32_t kDefaultColdPromptThreshold = 4096u;

inline constexpr float    kDefaultPowerLimitW = 580.0f;
inline constexpr float    kDefaultTempLimitC  = 76.0f;
inline constexpr uint32_t kDefaultDepthDrop   = 1u;
inline constexpr uint32_t kDefaultDepthFloor  = 1u;

inline bool parse_switch(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    std::string_view sv(raw);
    auto lower_eq = [sv](std::string_view target) noexcept {
        if (sv.size() != target.size()) return false;
        for (size_t i = 0u; i < sv.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(sv[i]);
            if (static_cast<char>(std::tolower(c)) != target[i]) return false;
        }
        return true;
    };
    return sv == "1" || lower_eq("on") || lower_eq("true") || lower_eq("yes");
}

inline bool prefill_chunk_isolate_from_env() noexcept {
    return parse_switch(std::getenv(kPrefillChunkIsolateEnv));
}

inline bool thermal_spec_guard_from_env() noexcept {
    return parse_switch(std::getenv(kThermalSpecGuardEnv));
}

inline constexpr uint32_t clamp_cold_prefill_chunk(uint32_t requested) noexcept {
    if (requested == 0u) return kDefaultColdPrefillChunk;
    return std::clamp(requested, kMinColdPrefillChunk, kMaxColdPrefillChunk);
}

struct ColdPrefillPolicy {
    bool     enabled               = false;
    uint32_t cold_chunk_tokens     = kDefaultColdPrefillChunk;
    uint32_t cold_prompt_threshold = kDefaultColdPromptThreshold;
    uint32_t decode_burst_steps    = 1u;

    constexpr uint32_t clamped_chunk() const noexcept {
        return clamp_cold_prefill_chunk(cold_chunk_tokens);
    }

    constexpr bool is_cold_prefill(uint32_t prompt_len) const noexcept {
        const uint32_t threshold = cold_prompt_threshold > 0u ? cold_prompt_threshold : kDefaultColdPromptThreshold;
        return prompt_len >= threshold;
    }
};

struct ThermalPolicyConfig {
    bool     enabled       = false;
    float    power_limit_w = kDefaultPowerLimitW;
    float    temp_limit_c  = kDefaultTempLimitC;
    uint32_t drop          = kDefaultDepthDrop;
    uint32_t floor_depth   = kDefaultDepthFloor;
};

struct ThermalReading {
    float power_w = 0.0f;
    float temp_c  = 0.0f;
    bool  valid   = false;
};

struct ThermalGuardDecision {
    uint32_t depth      = 0u;
    bool     throttled  = false;
    bool     over_power = false;
    bool     over_temp  = false;
};

inline ThermalPolicyConfig thermal_policy_from_env() noexcept {
    ThermalPolicyConfig cfg{};
    cfg.enabled = thermal_spec_guard_from_env();
    return cfg;
}

// Applies thermal/power throttling policy to a requested speculative draft depth.
// When power_w > power_limit_w (580 W) or temp_c > temp_limit_c (76 C), drops depth by
// cfg.drop (1), floored at cfg.floor_depth (1). Depth 0 remains 0 (never enables speculation).
inline ThermalGuardDecision apply_thermal_spec_guard(uint32_t requested_depth,
                                                     const ThermalReading& reading,
                                                     const ThermalPolicyConfig& cfg = {}) noexcept {
    ThermalGuardDecision out{};
    out.depth = requested_depth;
    if (!cfg.enabled || !reading.valid || requested_depth == 0u) return out;
    out.over_power = std::isfinite(reading.power_w) && reading.power_w > cfg.power_limit_w;
    out.over_temp  = std::isfinite(reading.temp_c) && reading.temp_c > cfg.temp_limit_c;
    if (!out.over_power && !out.over_temp) return out;
    out.throttled = true;
    const uint32_t floor_d = std::max(1u, cfg.floor_depth);
    if (requested_depth <= floor_d) {
        out.depth = requested_depth;
        return out;
    }
    const uint32_t dropped = requested_depth > cfg.drop ? (requested_depth - cfg.drop) : floor_d;
    out.depth = std::max(floor_d, dropped);
    return out;
}

}  // namespace banz::core::serve::prefill_thermal
