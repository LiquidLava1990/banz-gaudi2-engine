// SPDX-License-Identifier: Apache-2.0
// The stdio protocol's loop frames (the core loop's events out): progress, token, done, cancelled, errors, pings
// and the checkpoint events, one JSON line each. StdioStats is what a done frame reports.
#pragma once

#include "banz/core/stdio/text.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::stdio {

struct StdioStats {
    size_t   prompt_tokens          = 0u;
    size_t   cached_tokens          = 0u;
    bool     prefix_prefill_skipped = false;
    size_t   output_tokens          = 0u;
    uint32_t draft_k                = 0u;
    double   accepted_drafts        = 0.0;
    double   step_ms                = 0.0;
    double   ttft_ms                = 0.0;
    double   decode_tok_s           = 0.0;
    uint64_t free_hbm_bytes         = 0ULL;
    double   free_hbm_gib           = 0.0;
    // NDJSON Protocol v2 checkpoint telemetry (P6-01 / P6-18; checkpoint_id==0 => omitted)
    uint64_t checkpoint_id          = 0ULL;
    size_t   checkpoint_tokens      = 0u;
    uint64_t checkpoint_bytes       = 0ULL;
    int32_t  slot_id                = -1;
    bool     spec_compatible        = false;
    bool     dsa_kpool_saved        = false;
};

// The loading event: {"event":"loading"} bare, or with the stage and a progress clamped to [0, 1] (3 digits; none
// when negative or not finite).
inline std::string format_loading_jsonl(std::optional<std::string_view> stage = std::nullopt, double progress = -1.0) {
    std::ostringstream o;
    o << "{\"event\":\"loading\"";
    if (stage.has_value()) o << ",\"stage\":\"" << json_escape_str(*stage) << "\"";
    if (std::isfinite(progress) && progress >= 0.0) {
        o << std::fixed << std::setprecision(3) << ",\"progress\":" << std::clamp(progress, 0.0, 1.0);
    }
    o << "}";
    return o.str();
}

// The core loop's ready line: model, tp, protocol version (1 or 2), places; with protocol 2 the loop's caps
// (continuous batching and queued progress with more than one place, chunked prefill always, the model's prefix
// checkpoints) and the model's queue room field (`queue_room_field`, empty when it names none).
inline std::string format_loop_ready_jsonl(std::string_view model, uint32_t tp, uint32_t max_slots, bool v2,
                                           bool prefix_checkpoints, std::string_view queue_room_field) {
    std::string out = "{\"event\":\"ready\",\"model\":\"" + json_escape_str(model) + "\",\"tp\":" +
                      std::to_string(tp) + ",\"protocol_version\":" + (v2 ? "2" : "1") + ",\"max_slots\":" +
                      std::to_string(max_slots);
    if (v2) {
        const char* cb = max_slots > 1u ? "true" : "false";
        out += std::string(",\"continuous_batching\":") + cb + ",\"chunked_prefill\":true,\"prefix_checkpoints\":" +
               (prefix_checkpoints ? "true" : "false") + ",\"queued_progress\":" + cb;
        out.append(queue_room_field);
    }
    out += "}";
    return out;
}

inline std::string format_pong_jsonl(uint64_t seq) {
    std::ostringstream oss;
    oss << "{\"event\":\"pong\",\"seq\":" << seq << "}";
    return oss.str();
}

// Per-request prefill-chunk progress heartbeat (`[N-P2-C]`) consumed by server `runner_bridge.rs`.
inline std::string format_progress_jsonl(uint64_t id, size_t done_tokens) {
    std::ostringstream oss;
    oss << "{\"event\":\"progress\",\"id\":" << id << ",\"done_tokens\":" << done_tokens << "}";
    return oss.str();
}

// NDJSON Protocol v2 per-request progress frame (supports queued heartbeat contract `queued_progress`).
inline std::string format_progress_v2_jsonl(uint64_t id, size_t prefilled_tokens, bool queued) {
    std::ostringstream oss;
    oss << "{\"event\":\"progress\",\"id\":" << id
        << ",\"req_id\":" << id
        << ",\"done_tokens\":" << prefilled_tokens
        << ",\"prefilled\":" << prefilled_tokens
        << ",\"queued\":" << (queued ? "true" : "false") << "}";
    return oss.str();
}

// NDJSON Protocol v2 cancel acknowledgement (releases server `zombie_slots` immediately
// and includes saved `checkpoint_id` when non-zero so late-cancel eviction fires cleanly).
inline std::string format_cancelled_jsonl(uint64_t id, uint64_t checkpoint_id = 0ULL) {
    std::ostringstream oss;
    oss << "{\"event\":\"cancelled\",\"id\":" << id << ",\"req_id\":" << id;
    if (checkpoint_id != 0ULL) oss << ",\"checkpoint_id\":" << checkpoint_id;
    oss << "}";
    return oss.str();
}

inline std::string format_slot_evicted_jsonl(uint64_t checkpoint_id,
                                             uint64_t cmd_seq = 0ULL,
                                             bool has_cmd_seq = false) {
    std::ostringstream oss;
    oss << "{\"event\":\"slot_evicted\",\"checkpoint_id\":" << checkpoint_id;
    if (has_cmd_seq) oss << ",\"cmd_seq\":" << cmd_seq;
    oss << "}";
    return oss.str();
}

// Fable G6: Proactive runner notification for internal LRU checkpoint eviction (distinct from
// solicited `slot_evicted` command ACKs). Matches `server/src/runner_bridge.rs:2155-2179`.
// Skips id=0 and duplicate IDs; returns empty string when no non-zero IDs remain.
inline std::string format_checkpoint_evicted_jsonl(const std::vector<uint64_t>& checkpoint_ids,
                                                   const char* reason = "lru") {
    std::vector<uint64_t> uniq;
    uniq.reserve(checkpoint_ids.size());
    for (uint64_t cid : checkpoint_ids) {
        if (cid == 0ULL) continue;
        if (std::find(uniq.begin(), uniq.end(), cid) == uniq.end()) {
            uniq.push_back(cid);
        }
    }
    if (uniq.empty()) return {};
    std::ostringstream oss;
    oss << "{\"event\":\"checkpoint_evicted\",\"checkpoint_ids\":[";
    for (size_t i = 0u; i < uniq.size(); ++i) {
        if (i > 0u) oss << ",";
        oss << uniq[i];
    }
    oss << "],\"reason\":\"" << ((reason && reason[0] != '\0') ? reason : "lru") << "\"}";
    return oss.str();
}

inline std::string format_slot_offloaded_jsonl(uint64_t checkpoint_id,
                                               uint64_t checkpoint_bytes,
                                               uint64_t cmd_seq = 0ULL,
                                               bool has_cmd_seq = false) {
    std::ostringstream oss;
    oss << "{\"event\":\"slot_offloaded\",\"checkpoint_id\":" << checkpoint_id
        << ",\"checkpoint_bytes\":" << checkpoint_bytes;
    if (has_cmd_seq) oss << ",\"cmd_seq\":" << cmd_seq;
    oss << "}";
    return oss.str();
}

// Non-fatal id-less command error frame (P6-01 / Audit #38 P1-4): NEVER sets `"fatal":true` unless fatal!
inline std::string format_cmd_error_jsonl(std::string_view error_msg,
                                          uint64_t cmd_seq = 0ULL,
                                          bool has_cmd_seq = false,
                                          bool fatal = false) {
    std::ostringstream oss;
    oss << "{\"event\":\"error\"";
    if (has_cmd_seq) oss << ",\"cmd_seq\":" << cmd_seq;
    oss << ",\"error\":\"" << json_escape_str(error_msg) << "\"";
    if (fatal) oss << ",\"fatal\":true";
    oss << "}";
    return oss.str();
}

// `v` with six digits after the point, the bytes of printf's %.6f; `v` is finite.
inline void append_fixed6(std::string& out, double v) {
    char       buf[340];  // the largest double has 309 digits before its point
    const auto end = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::fixed, 6).ptr;
    out.append(buf, end);
}

// One line a token, so it is built without a stream.
inline std::string format_token_jsonl(uint64_t id,
                                      int32_t tok,
                                      std::string_view text,
                                      bool is_thinking,
                                      double prob,
                                      double logprob,
                                      bool score_nan,
                                      bool v2_frame = false) {
    const std::string who = std::to_string(id);
    std::string       out;
    out.reserve(160u + text.size());
    out += "{";
    if (v2_frame) out.append("\"event\":\"token\",\"req_id\":").append(who).append(",");
    out.append("\"id\":").append(who).append(",\"tok\":").append(std::to_string(tok));
    if (!text.empty()) out.append(",\"text\":\"").append(json_escape_str(text)).append("\"");
    out.append(",\"is_thinking\":").append(is_thinking ? "true" : "false");
    if (std::isfinite(prob) && !score_nan) {
        out += ",\"prob\":";
        append_fixed6(out, prob);
    }
    if (std::isfinite(logprob) && !score_nan) {
        out += ",\"logprob\":";
        append_fixed6(out, logprob);
    }
    if (score_nan || !std::isfinite(prob)) out += ",\"score_nan\":true";
    return out += ",\"done\":false}";
}

inline std::string format_terminal_jsonl(uint64_t id,
                                         std::optional<int32_t> tok,
                                         bool is_thinking,
                                         std::string_view finish_reason,
                                         const StdioStats& st,
                                         std::string_view effort = {},
                                         bool v2_frame = false) {
    const size_t safe_ck_toks = std::min(st.checkpoint_tokens, st.prompt_tokens);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{";
    if (v2_frame) oss << "\"event\":\"done\",\"req_id\":" << id << ",";
    oss << "\"id\":" << id;
    if (tok.has_value()) oss << ",\"tok\":" << *tok;
    oss << ",\"is_thinking\":" << (is_thinking ? "true" : "false")
        << ",\"done\":true"
        << ",\"finish_reason\":\"" << json_escape_str(finish_reason) << "\"";
    if (st.checkpoint_id > 0ULL && safe_ck_toks > 0u) {
        oss << ",\"checkpoint_id\":" << st.checkpoint_id
            << ",\"checkpoint_tokens\":" << safe_ck_toks
            << ",\"checkpoint_bytes\":" << st.checkpoint_bytes;
    }
    if (st.slot_id >= 0) {
        oss << ",\"slot_id\":" << st.slot_id;
    }
    if (v2_frame) {
        oss << ",\"cached_tokens\":" << st.cached_tokens
            << ",\"prefix_prefill_skipped\":" << (st.prefix_prefill_skipped ? "true" : "false");
    }
    if (!effort.empty()) {
        oss << ",\"reasoning_effort\":\"" << json_escape_str(effort)
            << "\",\"clear_thinking\":false";
    }
    oss << ",\"stats\":{"
        << "\"prompt_tokens\":" << st.prompt_tokens
        << ",\"cached_tokens\":" << st.cached_tokens
        << ",\"prefix_prefill_skipped\":" << (st.prefix_prefill_skipped ? "true" : "false")
        << ",\"output_tokens\":" << st.output_tokens
        << ",\"draft_k\":" << st.draft_k
        << ",\"accepted_drafts\":" << st.accepted_drafts
        << ",\"step_ms\":" << st.step_ms
        << ",\"ttft_ms\":" << st.ttft_ms
        << ",\"decode_tok_s\":" << st.decode_tok_s
        << ",\"free_hbm_bytes\":" << st.free_hbm_bytes
        << ",\"free_hbm_gib\":" << st.free_hbm_gib;
    if (st.checkpoint_id > 0ULL && safe_ck_toks > 0u) {
        oss << ",\"checkpoint_id\":" << st.checkpoint_id
            << ",\"checkpoint_tokens\":" << safe_ck_toks
            << ",\"checkpoint_bytes\":" << st.checkpoint_bytes
            << ",\"spec_compatible\":" << (st.spec_compatible ? "true" : "false")
            << ",\"dsa_kpool_saved\":" << (st.dsa_kpool_saved ? "true" : "false");
    }
    oss << "}}";
    return oss.str();
}

inline std::string format_error_jsonl(uint64_t id, std::string_view error_msg, bool v2_frame = false) {
    std::ostringstream oss;
    oss << "{";
    if (v2_frame || id == 0ULL) oss << "\"event\":\"error\",";
    if (id > 0ULL) {
        if (v2_frame) oss << "\"req_id\":" << id << ",";
        oss << "\"id\":" << id << ",\"done\":true,";
    }
    oss << "\"error\":\"" << json_escape_str(error_msg) << "\"}";
    return oss.str();
}

}  // namespace banz::core::stdio
