// Trace lines a serve loop writes for the core scheduler (banz/core/sched_trace.hpp reads them): one flat JSON object
// a line. Model free: each serve loop's own events header maps its calls onto these, so a recording, a live shadow
// and a replay share one format.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::sched::lines {

inline std::string join(const std::vector<int64_t>& v) {
    std::string out = "[";
    for (size_t i = 0u; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
    return out + "]";
}

// One admission call: `status` is the AdmitStatus number, 0 for a chat that got a slot; `drafts` the rows a write
// step asks for.
struct Arrival {
    uint64_t req;
    uint32_t prompt, max, hint;
    int32_t  aff;
    uint32_t resume, drafts;
    int      status;
};

inline std::string arrive_line(const Arrival& a) {
    return "{\"ev\":\"arrive\",\"req\":" + std::to_string(a.req) + ",\"prompt\":" + std::to_string(a.prompt) +
           ",\"max\":" + std::to_string(a.max) + ",\"hint\":" + std::to_string(a.hint) +
           ",\"aff\":" + std::to_string(a.aff) + ",\"resume\":" + std::to_string(a.resume) +
           ",\"drafts\":" + std::to_string(a.drafts) + ",\"status\":" + std::to_string(a.status) + "}";
}

inline std::string admitted_line(uint64_t req, uint32_t slot) {
    return "{\"ev\":\"admitted\",\"req\":" + std::to_string(req) + ",\"slot\":" + std::to_string(slot) + "}";
}

inline std::string cancel_line(uint64_t req, bool ok) {
    return "{\"ev\":\"cancel\",\"req\":" + std::to_string(req) + ",\"ok\":" + std::to_string(ok ? 1 : 0) + "}";
}

// "release" or "decode" of one slot.
inline std::string slot_line(const char* ev, uint32_t slot) {
    return std::string("{\"ev\":\"") + ev + "\",\"slot\":" + std::to_string(slot) + "}";
}

inline std::string drafts_line(uint32_t slot, uint32_t rows) {
    return "{\"ev\":\"drafts\",\"slot\":" + std::to_string(slot) + ",\"rows\":" + std::to_string(rows) + "}";
}

inline std::string piece_line(uint32_t slot, uint32_t n) {
    return "{\"ev\":\"piece\",\"slot\":" + std::to_string(slot) + ",\"n\":" + std::to_string(n) + "}";
}

// `finish` is the FinishKind number the loop saw for this token.
inline std::string token_line(uint32_t slot, bool eos, int finish) {
    return "{\"ev\":\"token\",\"slot\":" + std::to_string(slot) + ",\"eos\":" + std::to_string(eos ? 1 : 0) +
           ",\"finish\":" + std::to_string(finish) + "}";
}

}  // namespace banz::core::sched::lines
