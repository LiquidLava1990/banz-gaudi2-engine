#pragma once
// The last prompt row's scores, for proving a prompt path change bit equal on the cards: its best two tokens, the
// gap between them and an FNV-1a hash of the whole row. One stderr line a finished prompt when
// BANZ_PROMPT_LAST_PROBE=1 (read once); off, nothing runs and nothing prints.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core {

struct LastRowScores {
    int32_t  best     = -1;
    int32_t  second   = -1;
    float    best_s   = 0.0f;
    float    second_s = 0.0f;
    uint64_t row_hash = 0u;
};

// FNV-1a over the row's bytes: one changed bit of any score changes it.
inline uint64_t row_bytes_hash(const std::vector<float>& row) noexcept {
    uint64_t h = 1469598103934665603ULL;
    const auto* p = reinterpret_cast<const unsigned char*>(row.data());
    for (size_t i = 0; i < row.size() * sizeof(float); ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

// Best two tokens of the row; the first maximum wins a tie (greedy's pick).
inline LastRowScores last_row_scores(const std::vector<float>& row) {
    LastRowScores s;
    s.row_hash = row_bytes_hash(row);
    for (size_t i = 0; i < row.size(); ++i) {
        const float v = row[i];
        if (s.best < 0 || v > s.best_s) {
            s.second = s.best, s.second_s = s.best_s;
            s.best = int32_t(i), s.best_s = v;
        } else if (s.second < 0 || v > s.second_s) {
            s.second = int32_t(i), s.second_s = v;
        }
    }
    return s;
}

inline std::string last_row_line(uint64_t req_id, size_t prompt_len, const LastRowScores& s) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "[PROMPT_LAST] req=%llu len=%zu best=%d:%g second=%d:%g gap=%g hash=%016llx\n",
                  static_cast<unsigned long long>(req_id), prompt_len, s.best, double(s.best_s), s.second,
                  double(s.second_s), double(s.best_s - s.second_s), static_cast<unsigned long long>(s.row_hash));
    return buf;
}

inline bool last_row_probe_on() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("BANZ_PROMPT_LAST_PROBE");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return on;
}

// Where the line goes: stderr (the runner log); a test may point it elsewhere.
using LastRowSink = void (*)(const std::string&);
inline void last_row_to_stderr(const std::string& line) { std::fputs(line.c_str(), stderr); }
inline LastRowSink& last_row_sink() noexcept {
    static LastRowSink sink = last_row_to_stderr;
    return sink;
}

// Whether a prompt's last row brings its whole score row back (else only the greedy pick): a sampled request, or
// a chat whose end is kept for reuse. The probe needs the row, so it asks for it too when on.
inline bool last_row_probe_on() noexcept;
inline bool prompt_end_wants_logits(bool sampled, bool end_kept) noexcept {
    return sampled || end_kept || last_row_probe_on();
}

// The serving hook: prints the line when the probe is on.
inline void log_last_row(uint64_t req_id, size_t prompt_len, const std::vector<float>& row) {
    if (!last_row_probe_on()) return;
    last_row_sink()(last_row_line(req_id, prompt_len, last_row_scores(row)));
}

}  // namespace banz::core
