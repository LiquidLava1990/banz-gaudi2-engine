// SPDX-License-Identifier: Apache-2.0
// The stdio protocol's channel: stdout taken over for JSON lines (the process's own prints go to stderr), one locked
// line writer, and the frames before the serve loop's own (frames.hpp): loading and ready.
#pragma once

#include "banz/core/prefix_stops.hpp"
#include "banz/core/stdio/frames.hpp"
#include "banz/core/stdio/line_io.hpp"
#include "banz/core/stdio/text.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace banz::core::stdio {

// Redirects process fd 1 (`stdout`) -> `stderr` while preserving the original `stdout` fd
// as a dedicated `FILE*` channel so ZERO diagnostic printf/cout/SCAL output can corrupt JSONL!
class JsonlChannel {
public:
    JsonlChannel() = default;
    ~JsonlChannel() { close_owned(); }

    JsonlChannel(const JsonlChannel&) = delete;
    JsonlChannel& operator=(const JsonlChannel&) = delete;

    void bind_file(FILE* f, bool take_ownership = false) noexcept {
        close_owned();
        std::lock_guard<std::mutex> lk(mtx_);
        out_ = f;
        owned_ = take_ownership;
    }

    bool hijack_stdout_to_stderr() noexcept {
        if (out_) return true;
#if defined(__unix__)
        std::FILE* f = take_stdout(false);
        out_         = f != nullptr ? f : stdout;  // a failed take-over writes to stdout
        owned_       = f != nullptr;
        return f != nullptr;
#else
        out_   = stdout;
        owned_ = false;
        return true;
#endif
    }

    void close_owned() noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        if (out_ && owned_) {
            std::fflush(out_);
            std::fclose(out_);
        }
        out_ = nullptr;
        owned_ = false;
    }

    void send_line(std::string_view json_line) {
        const std::lock_guard<std::mutex> lk(mtx_);
        (void)write_line(out_ ? out_ : stdout, json_line);
    }

    void send_loading(std::string_view stage, double progress = -1.0) {
        send_line(format_loading_jsonl(stage, progress));
    }

    // [audit #41 P1-2 / P2-4] Only advertise sub-capabilities that are genuinely wired end-to-end.
    // `extra_fields`: the model's own fields after the effort (each ",\"key\":value").
    void send_ready(std::string_view model,
                    uint32_t tp,
                    bool preserve_thinking,
                    std::string_view effort,
                    uint32_t max_slots = 1u,
                    bool continuous_batching = true,
                    bool chunked_prefill = false,
                    bool prefix_checkpoints = false,
                    bool queued_progress = false,
                    uint32_t queue_room = 0u,
                    std::string_view extra_fields = {}) {
        std::ostringstream o;
        o << "{\"event\":\"ready\",\"protocol_version\":2"
          << ",\"max_slots\":" << std::max(1u, max_slots)
          << ",\"continuous_batching\":" << (continuous_batching ? "true" : "false")
          << ",\"chunked_prefill\":" << (chunked_prefill ? "true" : "false")
          << ",\"prefix_checkpoints\":" << (prefix_checkpoints ? "true" : "false")
          << ",\"queued_progress\":" << (queued_progress ? "true" : "false")
          << ::banz::core::stops::queue_room_field(queue_room)
          << ",\"model\":\"" << json_escape_str(model)
          << "\",\"tp\":" << tp
          << ",\"preserve_thinking\":" << (preserve_thinking ? "true" : "false")
          << ",\"reasoning_effort\":\"" << json_escape_str(effort) << "\"" << extra_fields << "}";
        send_line(o.str());
    }

private:
    std::mutex mtx_;
    FILE* out_ = nullptr;
    bool owned_ = false;
};

}  // namespace banz::core::stdio
