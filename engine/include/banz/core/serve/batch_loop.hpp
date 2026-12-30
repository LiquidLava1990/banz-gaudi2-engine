// SPDX-License-Identifier: Apache-2.0
// Serve loop, part 2: the frame writer (Wire), the command inbox (Inbox), the picks and the batch loop (BatchLoop:
// evicts, cancels, admits, plans the rows, one stepper call, applies the outputs, stops, heartbeats), the same for
// every model. Moved from the tools serve header (coreserve slice 2), in the core namespace since dsloop2. A model
// gives its stepper, its token facts (ModelFacts), its drafts (spec_decoder.hpp) and its switches through the setters;
// its ready frame and any loop of its own stay with it. The frames are the stdio protocol's (still in the tools
// protocol helpers).
#pragma once

#include "banz/core/kv_host.hpp"
#include "banz/core/prefix_stops.hpp"
#include "banz/core/prompt_last_probe.hpp"
#include "banz/core/prompt_pass.hpp"
#include "banz/core/sampling/logit_softcap.hpp"
#include "banz/core/sampling/topk64.hpp"
#include "banz/core/serve/batch_sched.hpp"
#include "banz/core/serve/batch_stepper.hpp"
#include "banz/core/serve/fresh_seed.hpp"
#include "banz/core/serve/given_text.hpp"
#include "banz/core/serve/line_reader.hpp"
#include "banz/core/serve/lines_behind.hpp"
#include "banz/core/serve/guided_draw.hpp"
#include "banz/core/serve/kv_row_events.hpp"
#include "banz/core/serve/model_facts.hpp"
#include "banz/core/serve/picture_rows.hpp"
#include "banz/core/serve/rw_hook.hpp"
#include "banz/core/serve/sched_hooks.hpp"
#include "banz/core/serve/seat_hook.hpp"
#include "banz/core/serve/seat_order.hpp"
#include "banz/core/serve/short_first.hpp"
#include "banz/core/serve/solo_piece.hpp"
#include "banz/core/serve/spec_decoder.hpp"
#include "banz/core/serve/stops.hpp"
#include "banz/core/step_rerun.hpp"
#include "banz/core/stdio/cancel_set.hpp"
#include "banz/core/stdio/frames.hpp"
#include "banz/core/stdio/request_line.hpp"
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
#include "banz/core/serve/sidecar_route.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <unistd.h>

namespace banz::core::serve {

namespace io = ::banz::core::stdio;

using Clock = std::chrono::steady_clock;

// The frame writer: one JSONL line a call through `sink`, whole lines only (the stdin thread answers pings while the
// request loop streams). With tokens_behind() a chat's token lines are written by a thread of their own, several in one
// call of `sink`; every other line first waits for the token lines before it, so the order stays.
class Wire {
public:
    using Sink = std::function<void(const std::string&)>;
    explicit Wire(Sink sink) : sink_(std::move(sink)) {}
    void tokens_behind(size_t limit = kWaitingTextLimit) {  // before the first line; limit: most bytes that wait
        behind_ = std::make_unique<LinesBehind>([this](const std::string& lines) { write(lines); }, limit);
    }
    void put(const std::string& line) {
        if (behind_ != nullptr) behind_->drain();
        write(line);
    }
    void settle() {  // every line put so far is in the sink: before the process ends without destructors
        if (behind_ != nullptr) behind_->drain();
    }
    void put_token(const std::string& line) {
        if (behind_ != nullptr) return behind_->add(line);
        write(line);
    }

private:
    void write(const std::string& text) {
        const std::lock_guard<std::mutex> lock(mu_);
        sink_(text);
    }

    Sink                         sink_;
    std::mutex                   mu_;
    std::unique_ptr<LinesBehind> behind_;  // null: off; last, its thread writes through the two above
};

// Extracts an optional top-level `parent_checkpoint_id` (u64 or numeric string; null => absent).
// Returns false only when the field is present with a malformed value (sets `err`).
inline bool parse_parent_checkpoint_id(std::string_view raw,
                                       uint64_t& out_id,
                                       bool& has_parent,
                                       std::string& err) {
    out_id     = 0ULL;
    has_parent = false;
    if (raw.find("\"parent_checkpoint_id\"") == std::string_view::npos) return true;
    io::detail::JsonCursor cur(raw);
    if (!cur.consume('{')) return true;
    if (cur.consume('}')) return true;
    for (;;) {
        std::string k;
        if (!cur.parse_string(k) || !cur.consume(':')) return true;
        if (k == "parent_checkpoint_id") {
            if (!cur.parse_null()) {
                const char pk = cur.peek();
                if (pk == '\"') {
                    std::string cs;
                    if (!cur.parse_string(cs) || cs.empty() || cs.size() > 20u ||
                        !std::isdigit(static_cast<unsigned char>(cs[0]))) {
                        err = "Invalid 'parent_checkpoint_id' string";
                        return false;
                    }
                    char* ep = nullptr;
                    errno    = 0;
                    const unsigned long long v = std::strtoull(cs.c_str(), &ep, 10);
                    if (errno == ERANGE || ep == nullptr || *ep != '\0') {
                        err = "Invalid or overflowing 'parent_checkpoint_id' string";
                        return false;
                    }
                    out_id     = static_cast<uint64_t>(v);
                    has_parent = true;
                } else if (cur.parse_u64(out_id)) {
                    has_parent = true;
                } else {
                    err = "Invalid 'parent_checkpoint_id' uint64";
                    return false;
                }
            }
        } else {
            if (!cur.skip_value()) return true;
        }
        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return true;
    }
}

// `raw` with every reasoning_effort string value as null. The 1214's effort lives in its rendered prompt and its
// server sends names the parser's effort rule refuses (low, off); null is that parser's own "keep the current effort".
inline std::string without_effort(std::string_view raw) {
    const std::string key = "\"reasoning_effort\"";
    std::string       line(raw);
    for (size_t k = line.find(key); k != std::string::npos; k = line.find(key, k + key.size())) {
        size_t v = line.find_first_not_of(" \t", k + key.size());
        if (v == std::string::npos || line[v] != ':') continue;
        v                = line.find_first_not_of(" \t", v + 1);
        const size_t end = v == std::string::npos || line[v] != '"' ? std::string::npos : line.find('"', v + 1);
        if (end == std::string::npos || line.find('\\', v + 1) < end) continue;
        line.replace(v, end - v + 1, "null");
    }
    return line;
}

// Zero-allocation fast extractor for a top-level non-empty unsigned integer `prompt_ids` array.
// Returns true and sets `[arr_open, arr_close]` (`'['` and `']'` byte indices) only on clean,
// valid, non-duplicated top-level arrays; returns false on any edge case so the caller falls
// back cleanly to `io::parse_stdio_jsonl_line`.
inline bool extract_fast_prompt_ids(std::string_view raw,
                                    std::vector<int32_t>& out_ids,
                                    size_t& arr_open,
                                    size_t& arr_close,
                                    uint32_t token_bound = io::kDefaultTokenBound) {
    const size_t n = raw.size();
    auto skip_ws = [&](size_t& p) noexcept {
        while (p < n && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\r' || raw[p] == '\n')) ++p;
    };
    auto skip_string = [&](size_t& p) noexcept -> bool {
        if (p >= n || raw[p] != '\"') return false;
        ++p;
        while (p < n) {
            const char c = raw[p++];
            if (c == '\"') return true;
            if (c == '\\') {
                if (p >= n) return false;
                ++p;
            }
        }
        return false;
    };
    auto skip_json_value = [&](size_t& p) noexcept -> bool {
        skip_ws(p);
        if (p >= n) return false;
        const char c = raw[p];
        if (c == '\"') return skip_string(p);
        if (c == '{' || c == '[') {
            int depth = 0;
            while (p < n) {
                const char ch = raw[p];
                if (ch == '\"') {
                    if (!skip_string(p)) return false;
                    continue;
                }
                if (ch == '{' || ch == '[') {
                    ++depth;
                } else if (ch == '}' || ch == ']') {
                    --depth;
                    if (depth == 0) {
                        ++p;
                        return true;
                    }
                    if (depth < 0) return false;
                }
                ++p;
            }
            return false;
        }
        while (p < n && raw[p] != ',' && raw[p] != '}' && raw[p] != ' ' &&
               raw[p] != '\t' && raw[p] != '\r' && raw[p] != '\n') {
            ++p;
        }
        return true;
    };

    size_t pos = 0u;
    skip_ws(pos);
    if (pos >= n || raw[pos] != '{') return false;
    ++pos;
    for (;;) {
        skip_ws(pos);
        if (pos >= n || raw[pos] == '}') return false;
        if (raw[pos] != '\"') return false;
        const size_t k_start = pos + 1u;
        if (!skip_string(pos)) return false;
        const size_t k_end = pos - 1u;
        const std::string_view key = raw.substr(k_start, k_end - k_start);
        skip_ws(pos);
        if (pos >= n || raw[pos] != ':') return false;
        ++pos;
        skip_ws(pos);
        if (key == "prompt_ids") {
            if (pos >= n || raw[pos] != '[') return false;
            arr_open = pos++;
            skip_ws(pos);
            if (pos >= n || raw[pos] == ']') return false;
            out_ids.clear();
            const size_t est = std::min<size_t>((n - pos) / 5u + 16u, 262144u);
            out_ids.reserve(est);
            for (;;) {
                skip_ws(pos);
                if (pos >= n) return false;
                const unsigned char first = static_cast<unsigned char>(raw[pos]);
                if (first < '0' || first > '9') return false;
                uint64_t val = static_cast<uint64_t>(first - '0');
                ++pos;
                while (pos < n) {
                    const unsigned char ch = static_cast<unsigned char>(raw[pos]);
                    if (ch < '0' || ch > '9') break;
                    val = val * 10ULL + static_cast<uint64_t>(ch - '0');
                    if (val >= static_cast<uint64_t>(token_bound)) return false;
                    ++pos;
                }
                if (val >= static_cast<uint64_t>(token_bound)) return false;
                out_ids.push_back(static_cast<int32_t>(val));
                skip_ws(pos);
                if (pos >= n) return false;
                if (raw[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (raw[pos] == ']') {
                    arr_close = pos;
                    break;
                }
                return false;
            }
            if (out_ids.empty()) return false;
            if (raw.find("\"prompt_ids\"", arr_close + 1u) != std::string_view::npos) return false;
            return true;
        }
        if (!skip_json_value(pos)) return false;
        skip_ws(pos);
        if (pos >= n) return false;
        if (raw[pos] == ',') {
            ++pos;
            continue;
        }
        return false;
    }
}

// Commands from the server: pings answered at once, cancels and evictions recorded in bounded
// queues, generate (and enqueue when allow_v2 is true) queued in order, shutdown or EOF closing it.
class Inbox {
public:
    struct PendingEvict {
        bool     is_idle       = false;
        bool     offload_ddr   = false;
        bool     has_cmd_seq   = false;
        uint64_t cmd_seq       = 0ULL;
        uint64_t checkpoint_id = 0ULL;
        int32_t  slot_affinity = -1;
    };

    // `allow_radix_checkpoints`: the loop's own prefix checkpoints (protocol v2 only).
    explicit Inbox(Wire& wire, bool allow_v2 = false, bool allow_radix_checkpoints = false)
        : wire_(wire), allow_v2_(allow_v2), allow_checkpoints_(allow_v2 && allow_radix_checkpoints) {}

    // The picture stage of a request line: true with `path` (empty: none), or false with the error its frame carries.
    using StageReader = std::function<bool(std::string_view line, std::string* path, std::string* err)>;
    // The model's picture stage reader (unset: no request names a picture stage).
    void set_stage_reader(StageReader reader) { stage_reader_ = std::move(reader); }

    bool checkpoints_enabled() const noexcept { return allow_checkpoints_; }
    // Prompt token ids at or past `bound` are refused (the model's vocabulary; default the parser's).
    void set_token_bound(uint32_t bound) noexcept { token_bound_ = bound; }
    // get_levers answered with {"event":"levers","levers":<levers()>} (unset: "unsupported command" as before).
    void set_levers(std::function<std::string()> levers) { levers_ = std::move(levers); }
    // The loop follows answer formats (BatchLoop::set_guide); without it a request that brings one is refused.
    void set_guided(bool on) noexcept { guided_ = on; }
    // A request whose top level field `key` holds a value (not null, [] or {}) is answered with error `why`.
    void refuse_field(std::string key, std::string why) { refused_.emplace_back(std::move(key), std::move(why)); }

    void line(std::string_view raw) {
        if (raw.find_first_not_of(" \t\r\n") == std::string_view::npos) return;
        if (levers_ && raw.size() < 256u && field_is(raw, "cmd", "get_levers")) {
            return wire_.put("{\"event\":\"levers\",\"levers\":" + levers_() + "}");
        }
        std::vector<int32_t> fast_ids;
        size_t               arr_open  = 0u;
        size_t               arr_close = 0u;
        const bool           used_fast =
            (raw.size() >= 128u) && extract_fast_prompt_ids(raw, fast_ids, arr_open, arr_close, token_bound_);

        std::string      scratch;
        std::string_view parse_src = raw;
        if (used_fast) {
            scratch.reserve((arr_open + 2u) + (raw.size() - arr_close));
            scratch.append(raw.data(), arr_open + 1u);
            scratch.push_back('0');
            scratch.append(raw.data() + arr_close, raw.size() - arr_close);
            if (scratch.find("\"reasoning_effort\"") != std::string::npos) {
                scratch = without_effort(scratch);
            }
            parse_src = scratch;
        } else if (raw.find("\"reasoning_effort\"") != std::string_view::npos) {
            scratch   = without_effort(raw);
            parse_src = scratch;
        }

        io::StdioCmd cmd{};
        std::string  err;
        if (!io::parse_stdio_jsonl_line(parse_src, cmd, &err, token_bound_)) {
            if (cmd.id != 0ULL) {
                wire_.put(io::format_error_jsonl(cmd.id, err, cmd.gen.is_v2_enqueue));
            } else {
                wire_.put(io::format_cmd_error_jsonl(err, cmd.cmd_seq, cmd.has_cmd_seq, false));
            }
            return;
        }
        if (used_fast && (cmd.kind == io::StdioCmdKind::Generate || cmd.kind == io::StdioCmdKind::Enqueue)) {
            cmd.gen.prompt_ids = std::move(fast_ids);
        }
        uint64_t    parent_ck    = 0ULL;
        bool        has_parent   = false;
        std::string vision_stage;
        if (cmd.kind == io::StdioCmdKind::Generate || cmd.kind == io::StdioCmdKind::Enqueue) {
            std::string perr;
            if (!parse_parent_checkpoint_id(parse_src, parent_ck, has_parent, perr)) {
                wire_.put(io::format_error_jsonl(cmd.id, perr, cmd.gen.is_v2_enqueue));
                return;
            }
            if (stage_reader_ && !stage_reader_(parse_src, &vision_stage, &perr)) {
                wire_.put(io::format_error_jsonl(cmd.id, perr, cmd.gen.is_v2_enqueue));
                return;
            }
            if (!guided_draw::read_format(cmd.gen, guided_, perr)) {
                wire_.put(io::format_error_jsonl(cmd.id, perr, cmd.gen.is_v2_enqueue));
                return;
            }
            for (const auto& [key, why] : refused_) {
                if (!field_filled(parse_src, key)) continue;
                wire_.put(io::format_error_jsonl(cmd.id, why, cmd.gen.is_v2_enqueue));
                return;
            }
        }
        take(cmd, parent_ck, has_parent, std::move(vision_stage));
    }

    void close() {
        const std::lock_guard<std::mutex> lock(mu_);
        closed_.store(true);
        cv_.notify_all();
    }

    bool closed() const noexcept { return closed_.load(); }

    // The next request in order; false once closed (requests still queued then are dropped).
    bool next(io::StdioGenerateReq& out) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return closed_.load() || !queue_.empty(); });
        if (closed_.load()) return false;
        out = std::move(queue_.front().req);
        queue_.pop_front();
        return true;
    }

    bool try_next(io::StdioGenerateReq& out,
                  uint64_t* parent_checkpoint_id = nullptr,
                  bool* has_parent_checkpoint = nullptr,
                  std::string* vision_stage = nullptr) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (closed_.load() || queue_.empty()) return false;
        out = std::move(queue_.front().req);
        if (parent_checkpoint_id != nullptr) *parent_checkpoint_id = queue_.front().parent_checkpoint_id;
        if (has_parent_checkpoint != nullptr) *has_parent_checkpoint = queue_.front().has_parent_checkpoint;
        if (vision_stage != nullptr) *vision_stage = std::move(queue_.front().vision_stage);
        queue_.pop_front();
        return true;
    }

    // Blocks only when `has_active` is false; returns false once closed.
    bool wait_activity(bool has_active) {
        if (has_active) return !closed_.load();
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] {
            return closed_.load() || !queue_.empty() || !cancel_events_.empty() || !evict_events_.empty();
        });
        return !closed_.load();
    }

    bool cancelled(uint64_t id) const {
        if (closed_.load()) return true;
        const std::lock_guard<std::mutex> lock(mu_);
        return cancels_.contains(id);
    }

    std::vector<uint64_t> drain_cancels() {
        const std::lock_guard<std::mutex> lock(mu_);
        std::vector<uint64_t>             out(cancel_events_.begin(), cancel_events_.end());
        cancel_events_.clear();
        return out;
    }

    std::vector<PendingEvict> drain_evicts() {
        const std::lock_guard<std::mutex> lock(mu_);
        std::vector<PendingEvict>         out(evict_events_.begin(), evict_events_.end());
        evict_events_.clear();
        return out;
    }

    void clear_cancel(uint64_t id) {
        const std::lock_guard<std::mutex> lock(mu_);
        cancels_.erase(id);
    }

private:
    struct QueuedItem {
        io::StdioGenerateReq req{};
        uint64_t             parent_checkpoint_id  = 0ULL;
        bool                 has_parent_checkpoint = false;
        std::string          vision_stage;
    };

    void take(io::StdioCmd& cmd, uint64_t parent_checkpoint_id, bool has_parent_checkpoint,
              std::string vision_stage = {}) {
        using K = io::StdioCmdKind;
        if (cmd.kind == K::Ping) return wire_.put(io::format_pong_jsonl(cmd.seq));
        if (cmd.kind == K::Shutdown) return close();
        if (cmd.kind == K::Cancel) {
            const std::lock_guard<std::mutex> lock(mu_);
            cancels_.insert(cmd.id);
            cancel_events_.push_back(cmd.id);
            cv_.notify_all();
            return;
        }
        if (cmd.kind == K::EvictSlot || cmd.kind == K::EvictIdleSlot) {
            if (!allow_checkpoints_) {
                return wire_.put(io::format_cmd_error_jsonl("prefix checkpoints not enabled", cmd.cmd_seq, cmd.has_cmd_seq));
            }
            PendingEvict pe{};
            pe.is_idle       = (cmd.kind == K::EvictIdleSlot);
            pe.offload_ddr   = cmd.offload_to_ddr;
            pe.has_cmd_seq   = cmd.has_cmd_seq;
            pe.cmd_seq       = cmd.cmd_seq;
            pe.checkpoint_id = cmd.checkpoint_id;
            pe.slot_affinity = cmd.slot_affinity;
            const std::lock_guard<std::mutex> lock(mu_);
            evict_events_.push_back(pe);
            cv_.notify_all();
            return;
        }
        if (cmd.kind == K::Enqueue && !allow_v2_) {
            return wire_.put(io::format_cmd_error_jsonl("the 1214 runner serves protocol v1", cmd.cmd_seq, cmd.has_cmd_seq));
        }
        if (cmd.kind != K::Generate && cmd.kind != K::Enqueue) {
            const char* msg = allow_v2_ ? "unsupported command" : "the 1214 runner serves protocol v1";
            return wire_.put(io::format_cmd_error_jsonl(msg, cmd.cmd_seq, cmd.has_cmd_seq));
        }
        ::banz::core::serve::give_fresh_seed(cmd.gen.sampling);  // kept with the chat (reruns draw the same)
        const std::lock_guard<std::mutex> lock(mu_);
        queue_.push_back(QueuedItem{std::move(cmd.gen), parent_checkpoint_id, has_parent_checkpoint,
                                    std::move(vision_stage)});
        cv_.notify_all();
    }

    // `at` is on a string's opening quote; moves it to the closing one (false: the line ends inside the string).
    static bool skip_string(std::string_view s, size_t& at) noexcept {
        for (++at; at < s.size(); ++at) {
            if (s[at] == '\\') {
                ++at;
            } else if (s[at] == '"') {
                return true;
            }
        }
        return false;
    }

    // The value at `at` (after the colon) is not null and not an empty array or object.
    static bool value_filled(std::string_view s, size_t at) noexcept {
        constexpr std::string_view kBlank = " \t\r\n";
        at = s.find_first_not_of(kBlank, at);
        if (at == std::string_view::npos || s.compare(at, 4u, "null") == 0) return false;
        if (s[at] != '[' && s[at] != '{') return true;
        const size_t next = s.find_first_not_of(kBlank, at + 1u);
        return next != std::string_view::npos && s[next] != (s[at] == '[' ? ']' : '}');
    }

    // Where the value of the object `line`'s top level field `key` starts (past the colon), npos when it has none.
    static size_t top_value(std::string_view line, std::string_view key) noexcept {
        int depth = 0;
        for (size_t i = 0u; i < line.size(); ++i) {
            const char c = line[i];
            depth += (c == '{' || c == '[') ? 1 : ((c == '}' || c == ']') ? -1 : 0);
            if (c != '"') continue;
            const size_t name = i + 1u;
            if (!skip_string(line, i)) return std::string_view::npos;
            if (depth != 1 || line.substr(name, i - name) != key) continue;
            const size_t colon = line.find_first_not_of(" \t\r\n", i + 1u);
            if (colon != std::string_view::npos && line[colon] == ':') return colon + 1u;
        }
        return std::string_view::npos;
    }

    // The object `line` has the top level field `key` with a value (value_filled).
    static bool field_filled(std::string_view line, std::string_view key) noexcept {
        const size_t at = top_value(line, key);
        return at != std::string_view::npos && value_filled(line, at);
    }

    // The top level field `key` of `line` is the plain string `want`.
    static bool field_is(std::string_view line, std::string_view key, std::string_view want) noexcept {
        size_t at = top_value(line, key);
        if (at == std::string_view::npos) return false;
        at = line.find_first_not_of(" \t\r\n", at);
        return at != std::string_view::npos && line.substr(at, want.size() + 2u) == "\"" + std::string(want) + "\"";
    }

    Wire&                     wire_;
    bool                      allow_v2_          = false;
    bool                      allow_checkpoints_ = false;
    bool                      guided_            = false;
    uint32_t                  token_bound_       = io::kDefaultTokenBound;
    std::function<std::string()>                     levers_;
    StageReader                                      stage_reader_;
    std::vector<std::pair<std::string, std::string>> refused_;
    mutable std::mutex        mu_;
    std::condition_variable   cv_;
    std::deque<QueuedItem>    queue_;
    io::BoundedCancelSet      cancels_{4096u};
    std::deque<uint64_t>      cancel_events_;
    std::deque<PendingEvict>  evict_events_;
    std::atomic<bool>         closed_{false};
};

// The request lines of stdin into `inbox` until the reader's end; end of input closes the inbox. Keep the reader after
// (so it ends before) the inbox.
[[nodiscard]] inline LineReader read_stdin(Inbox& inbox) {
    return LineReader(STDIN_FILENO, [&inbox](std::string_view line) { inbox.line(line); }, [&inbox] { inbox.close(); });
}

// Greedy: the first maximum (model.py argmax). Runner does not emit per-token logprobs, so skip the 129K exp() loop.
inline Pick greedy(const std::vector<float>& logits) {
    if (logits.empty()) return Pick{};
    const auto it = std::max_element(logits.begin(), logits.end());
    if (!std::isfinite(*it)) return Pick{};
    return Pick{int32_t(it - logits.begin()), 1.0, 0.0};
}

// The request's sampler at decode step `step`: greedy at temperature 0, else banz_topk's seeded draw over the 64
// best (BF16 logits). A token of -1 means non-finite logits.
inline Pick sample(const std::vector<float>& logits, const io::SamplingParams& sp, uint64_t step) {
    if (logits.empty()) return Pick{};
    if (!(sp.temperature > 1e-6f)) return greedy(logits);
    if (!std::isfinite(*std::max_element(logits.begin(), logits.end()))) return Pick{};
    std::vector<banz_topk::TopkCandidate> cands;
    for (const int32_t id : best_ids(logits, kSampleTopK)) {
        if (std::isinf(logits[size_t(id)])) continue;  // refused by an answer format; a final cap would lift it again
        cands.push_back({banz_topk::f32_to_bf16_rne(logits[size_t(id)]), id});
    }
    const banz_topk::TopkSamplingParams tp = topk_params(sp);
    const banz_topk::TopkSampleOutcome o = banz_topk::sample_from_topk64(cands.data(), uint32_t(cands.size()), tp, step);
    return o.token_id < 0 || o.score_nan ? Pick{} : Pick{o.token_id, o.prob, o.logprob};
}

// Zero-gather sampled pick from pre-reduced top-64 BF16 candidates (bit-exact with sample()).
inline Pick sample_from_topk(const TopkRow& tr, const io::SamplingParams& sp, uint64_t step) {
    if (!tr.valid || tr.count == 0u) return Pick{};
    const banz_topk::TopkSamplingParams tp = topk_params(sp);
    const banz_topk::TopkSampleOutcome o = banz_topk::sample_from_topk64(tr.cands.data(), tr.count, tp, step);
    return o.token_id < 0 || o.score_nan ? Pick{} : Pick{o.token_id, o.prob, o.logprob};
}

// The model's final logits cap on a chat being seated (BatchLoop::set_final_softcap); a client's value never stays.
// `mult` is the model's factor m on the head's output before the cap c. c x tanh(z x m / c) = m x (c / m) x
// tanh(z / (c / m)), so the chat takes the cap c / m, and m moves into what follows the cap: temperature / m and the
// additive penalties / m (the repetition penalty, top k, top p and min p do not see a common factor). Every draw,
// draft and check, on the host and on the card, then judges the raw head row with no pass of its own. m = 1: no bit
// changes; the greedy pick never does.
inline void stamp_final_softcap(Request& req, float cap, float mult = 1.0f) noexcept {
    Sampling& s     = req.sampling;
    s.final_softcap = ::banz::core::softcap_on(cap) ? cap : 0.0f;
    if (mult == 1.0f || !(mult > 0.0f) || !std::isfinite(mult)) return;
    s.final_softcap /= mult;
    s.temperature /= mult;
    s.presence_penalty /= mult;
    s.frequency_penalty /= mult;
}

// A refusal of a prompt at or under this many positions adds the key index note (the words of today).
inline constexpr uint32_t kShortPositions = 512u;

// Why a request cannot run (empty when it can).
inline std::string refusal(const io::StdioGenerateReq& req, uint32_t max_positions, size_t vocab) {
    if (req.prompt_ids.empty()) return "empty prompt";
    if (req.max_tokens == 0u) return "max_tokens 0";
    if (req.prompt_ids.size() >= max_positions) {
        std::string msg = "prompt of " + std::to_string(req.prompt_ids.size()) +
                          " tokens: the 1214 runner serves prompts below " + std::to_string(max_positions) + " tokens";
        if (max_positions <= kShortPositions) msg += " until the indexer lands (P9)";
        return msg;
    }
    for (const int32_t id : req.prompt_ids) {
        if (id < 0 || size_t(id) >= vocab) return "token id " + std::to_string(id) + " outside the vocab";
    }
    return {};
}

inline double elapsed_ms(Clock::time_point from, Clock::time_point to) noexcept {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

struct RequestTiming {
    uint64_t id         = 0u;
    double   prefill_ms = 0.0;
    double   decode_ms  = 0.0;
    double   step_ms    = 0.0;
};

// Updates TTFT on the first generated token and running decode rate on subsequent tokens.
inline void record_token_timing(io::StdioStats& stats, Clock::time_point start) {
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (stats.output_tokens++ == 0u) {
        stats.ttft_ms = ms;
        return;
    }
    const double decode_ms = ms - stats.ttft_ms;
    stats.step_ms          = decode_ms / double(stats.output_tokens - 1u);
    stats.decode_tok_s     = stats.step_ms > 0.0 ? 1000.0 / stats.step_ms : 0.0;
}

// Opt-in concurrent short-tail warm-prefix batch prefill configuration:
// - BANZ_SHORT_TAIL_BATCH_PREFILL ("0" default fail-closed OFF; "1" enables)
// - BANZ_SHORT_TAIL_MAX_TOKENS    (default 256, clamped [8 .. 1024])
// - BANZ_SHORT_TAIL_COALESCE_US   (default 500, clamped [0 .. 5000])
struct ShortTailBatchConfig {
    static constexpr uint32_t kDefaultMaxTokens  = 256u;
    static constexpr uint32_t kMinMaxTokens      = 8u;
    static constexpr uint32_t kMaxMaxTokens      = 1024u;
    static constexpr uint32_t kDefaultCoalesceUs = 500u;
    static constexpr uint32_t kMaxCoalesceUs     = 5000u;

    bool     enabled         = false;
    uint32_t max_tail_tokens = kDefaultMaxTokens;
    uint32_t coalesce_us     = kDefaultCoalesceUs;

    void normalize() noexcept {
        max_tail_tokens = std::clamp<uint32_t>(max_tail_tokens, kMinMaxTokens, kMaxMaxTokens);
        coalesce_us     = std::min<uint32_t>(coalesce_us, kMaxCoalesceUs);
    }

    static ShortTailBatchConfig from_env() noexcept {
        ShortTailBatchConfig cfg{};
        cfg.enabled         = SpecSwitches::parse_flag(std::getenv("BANZ_SHORT_TAIL_BATCH_PREFILL"), false);
        cfg.max_tail_tokens = parse_u32_env("BANZ_SHORT_TAIL_MAX_TOKENS", kDefaultMaxTokens);
        cfg.coalesce_us     = parse_u32_env("BANZ_SHORT_TAIL_COALESCE_US", kDefaultCoalesceUs);
        cfg.normalize();
        return cfg;
    }

private:
    static uint32_t parse_u32_env(const char* name, uint32_t fallback) noexcept {
        const char* raw = std::getenv(name);
        if (raw == nullptr || raw[0] == '\0') return fallback;
        char*               end = nullptr;
        const unsigned long v   = std::strtoul(raw, &end, 10);
        if (end == raw || *end != '\0') return fallback;
        return static_cast<uint32_t>(v);
    }
};

// Protocol v2 continuous batching loop: interleaves decode and chunked prefill across up to 32 slots.
class BatchLoop {
public:
    BatchLoop(BatchStepper& stepper, Wire& wire, Inbox& inbox, size_t vocab, sched::SchedConfig cfg)
        : stepper_(stepper),
          wire_(wire),
          inbox_(inbox),
          vocab_(vocab),
          sched_(cfg),
          active_(sched_.max_slots()),
          slot_tokens_(sched_.max_slots()),
          slot_needs_resume_(sched_.max_slots(), false),
          slot_cut_floor_(sched_.max_slots(), 0u),
          slot_resume_clear_mtp_(sched_.max_slots(), false),
          slot_cached_prompt_len_(sched_.max_slots(), 0u),
          slot_prompt_end_logits_(sched_.max_slots()),
          slot_device_len_(sched_.max_slots(), 0u),
          slot_ck_(sched_.max_slots()),
          slot_idle_seq_(sched_.max_slots(), 0ULL),
          radix_checkpoints_(inbox.checkpoints_enabled()),
          last_hb_(Clock::now()) {}

    void     set_max_batch_rows(uint32_t max_rows) noexcept { max_batch_rows_ = max_rows; }
    uint32_t max_batch_rows() const noexcept { return max_batch_rows_; }
    void     set_short_tail_batch_config(ShortTailBatchConfig cfg) noexcept {
        cfg.normalize();
        short_tail_cfg_ = cfg;
    }
    void     set_vision(::banz::core::serve::PictureTower* v) noexcept { vision_ = v; }
    // The model's seat hook (seat_hook.hpp): told the picture stage of every chat a request seats (empty: text). The
    // chats it carries skip the picture tower and are matched by their stage only (seat_hook::stage_keyed). Unset: no
    // call runs and every seat is as before.
    void     set_seat_hook(SeatFn hook) { seat_hook_ = std::move(hook); }
    uint64_t                    short_tail_coalesced_steps() const noexcept { return short_tail_coalesced_steps_; }
    void     set_radix_checkpoints(bool en) noexcept { radix_checkpoints_ = en; }
    bool     radix_checkpoints_enabled() const noexcept { return radix_checkpoints_; }
    uint64_t slot_checkpoint_id(uint32_t sid) const noexcept {
        return sid < slot_ck_.size() ? slot_ck_[sid].checkpoint_id : 0ULL;
    }
    void set_on_complete(std::function<void()> cb) { on_complete_ = std::move(cb); }
    // The model's end tokens and thinking rule (default: none; every start gives its own).
    void set_model_facts(::banz::core::serve::ModelFacts facts) {
        facts_      = std::move(facts);
        think_rule_ = think_guard::from_env(facts_.think_marks);
    }
    // BANZ_CORE_GUIDED: the model's guide (banz/core/guided/guide.hpp), which holds the chats that bring an answer format
    // to it; nullptr: off, requests with one are refused. A chat without a format is served the same either way.
    void set_guide(std::shared_ptr<::banz::core::guided::Guide> guide) {
        guide_ = std::move(guide);
        inbox_.set_guided(guide_ != nullptr);
    }
    // The spec's final logits cap (architecture.final_logit_softcap), stamped on every chat at its seat; 0: off, every
    // chat's sampling exactly as before and no line. On: prints the start line that proves it.
    // `mult`: architecture.final_logit_multiplier, the factor on the head's output before the cap (1: none).
    void set_final_softcap(float cap, float mult = 1.0f) {
        final_softcap_    = ::banz::core::softcap_on(cap) ? cap : 0.0f;
        logit_multiplier_ = mult;
        if (mult != 1.0f) std::fprintf(stderr, "[SOFTCAP] head output times %g before the cap\n", double(mult));
        if (final_softcap_ <= 0.0f) return;
        std::fprintf(stderr, "[SOFTCAP] final logits cap %g on every draw, draft and check\n", double(final_softcap_));
    }
    // DSpark verify for greedy decode slots (nullptr: off, every step exactly as before).
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    // With the block draft sidecar behind `spec` (SpecDecoder::sidecar_enabled), every step's whole greedy blocks of 8
    // verify through verify_sidecar_batch before the split proposal loop (route_sidecar); the rest decode on the target.
    void set_speculation(SpecDecoder* spec) noexcept {
        spec_    = spec;
        sidecar_ = spec != nullptr && spec->sidecar_enabled();
    }
    // Chats of one sidecar verify call (0: sidecar_route::kChats, at most kMostChats); never above the port's capacity.
    void set_sidecar_chats(uint32_t chats) noexcept { sidecar_chats_ = sidecar_route::group_chats(chats); }
#else
    void set_speculation(SpecDecoder* spec) noexcept { spec_ = spec; }
#endif
    // BANZ_CORE_GIVEN_TEXT, a measuring tool: chats that write a text of a file; nullptr: off, every chat as before.
    void set_given_texts(std::shared_ptr<const GivenTexts> given) noexcept { given_ = std::move(given); }
    // BANZ_CORE_KV_POOL=1 (L4 step 4 hook 3): told of every slot row event (nullptr: off, no call runs).
    void set_kv_events(KvRowEvents* events) noexcept { kv_events_ = events; }
    // A second scheduler beside sched_ (sched_hooks.hpp); nullptr: off, every step exactly as before.
    void set_sched_hooks(SchedHooks* hooks) noexcept { hooks_ = hooks; }
    // BANZ_CORE_RW_ORDER (rw_hook.hpp): the step kind before each plan; nullptr: off, every step as before.
    void set_rw_order(rw_hook::Hook* order) noexcept { rw_ = order; }
    // The prefix stops (stops.hpp, the model's switch); nullptr: off, every step exactly as before.
    // With the stops on, chats wait for a stop in the queue: every one gets a queued heartbeat at least every
    // prefix_stops::kHeldBeatMs, so the server keeps its wait limit over them and their clients see them live.
    void set_prefix_stops(prefix_stops::Stops* stops) noexcept {
        stops_ = stops;
        if (stops != nullptr) hb_interval_ms_ = std::min(hb_interval_ms_, prefix_stops::kHeldBeatMs);
    }
    void set_on_timing(std::function<void(const RequestTiming&)> cb) { on_timing_ = std::move(cb); }
    // The model's prefix reuse in card memory (its switch; default off).
    void set_prefix_reuse(bool on) noexcept { prefix_reuse_ = on; }
    // A new chat that finds no prefix takes an empty seat, else the one idle for longest, so that the chats that still
    // write now and then keep theirs; a prefix that drops more of an ended chat than it saves is none; and a cancelled chat
    // keeps what it read, as an ended one does. Off, the default:
    // the first free seat, unless checkpoints or a host tier ask for it, and every prefix.
    void set_keep_ended_chats(bool on) noexcept { keep_ended_ = on; }
    // No drafts in a step with at least this many prompt rows (its switch; 0, the default: no gate).
    void set_draft_prefill_gate(uint32_t rows) noexcept { draft_prefill_gate_ = rows; }

    bool run() {
        while (inbox_.wait_activity(!sched_.empty() || !pending_.empty() || !restoring_.empty() ||
                                    (host_ != nullptr && host_->pending()))) {
            if (!tick()) return false;
        }
        return true;
    }

    // Executes one scheduler iteration (evict/cancel handling, admission, one interleaved batch step).
    bool tick() {
        process_evicts();
        process_cancels();
        if (!admit_pending()) return false;
        rw_hook::Kind   kind = rw_hook::Kind::kMixed;
        sched::StepPlan plan = plan_next(kind);
        last_plan_           = plan;
        if (plan.empty()) {
            std::string host_err;
            if (host_ != nullptr && host_->pending() && !stepper_.kv_host_pump(host_err)) return fail_all(host_err);
            emit_queued_heartbeats(false);
            return true;
        }
        std::string err;
        if (!reset_new_prefills(plan, err)) return fail_all(err);
        bool joined = false;
        if (!joined_step(plan, joined)) return false;
        if (joined) return end_tick(plan);
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_) {
            if (!route_sidecar(plan)) return false;
            if (plan.decodes.empty() && plan.prefills.empty()) return end_tick(plan);  // no card step left
        }
#endif
        const bool measure_decode_step = (spec_ != nullptr && plan.prefills.empty() && !plan.decodes.empty());
        const auto decode_t0           = measure_decode_step ? Clock::now() : Clock::time_point{};
        std::vector<BatchRow>           rows;
        std::vector<size_t>             pf_logit_idx;
        if (!build_rows(plan, rows, pf_logit_idx, err)) return fail_all(err);
        ask_rows(rows, pf_logit_idx);
        next_pf_hint_rows_.clear();
        fill_next_piece_hint(plan, kind);
        stepper_.set_next_prefill_hint(next_pf_hint_rows_, 0u);
        std::vector<std::vector<float>> logits;
        std::vector<int32_t>            greedy_tokens;
        std::vector<TopkRow>            topk_rows;
        const bool stepped = dispatch_batch(plan, rows, logits, greedy_tokens, topk_rows, err);
        emit_step_reruns();
        if (!stepped) return stepper_.last_step_refused() ? fail_step(rows, err) : fail_all(err);
        if (measure_decode_step && !lanes_.empty()) {
            uint32_t extra_rows = 0u;
            for (const SpecLane& l : lanes_) extra_rows += static_cast<uint32_t>(l.drafts.size());
            spec_->observe_step_time(static_cast<uint32_t>(lanes_.size()), extra_rows,
                                     elapsed_ms(decode_t0, Clock::now()));
        }
        if (given_ != nullptr) lay_given_texts(rows, greedy_tokens);
        if (!apply_decode_outputs(rows, logits, greedy_tokens, topk_rows)) return false;
        if (!apply_prefill_outputs(plan, rows, logits, greedy_tokens, pf_logit_idx)) return false;
        return end_tick(plan);
    }

    const sched::BatchScheduler& scheduler() const noexcept { return sched_; }
    const sched::StepPlan&       last_plan() const noexcept { return last_plan_; }
    size_t                       pending_count() const noexcept { return pending_.size() + restoring_.size(); }
    uint64_t                     steps() const noexcept { return steps_; }
    uint64_t                     completed() const noexcept { return completed_; }

private:
    struct ActiveReq {
        io::StdioGenerateReq req{};
        io::StdioStats       stats{};
        Clock::time_point    start{};
        Clock::time_point    prefill_end{};
        bool                 prefill_done                = false;
        bool                 thinking                    = false;
        int32_t              pending_token               = -1;
        bool                 v2_frame                    = false;
        uint64_t                               explicit_save_checkpoint_id = 0ULL;
        FedTail                                tail{};  // kept only with speculation on
        ::banz::core::serve::PictureRows  vision{};
        std::vector<int32_t>                   match_ids{};
        std::vector<uint32_t>                  marks{};             // prefix store marks still ahead (ascending)
        bool                                   prompt_save = false;  // the store saves the prompt's end once
        think_guard::Chat                      guard{};             // a way out of endless thinking (off: empty)
        uint64_t                               verifies    = 0u;     // verifies of the chat's drafts (its done frame)
        uint64_t                               kept_rows   = 0u;     // rows those verifies kept, anchors included
        std::optional<::banz::core::guided::ChatFormat> format{};       // the answer format and where the answer stands
        bool masked = false;  // its request's mask refuses tokens and the model has no draw of its own: the loop masks
    };

    // The chat's next token is held to its answer format (its thinking is over): drawn on the host from the full row.
    bool held(const ActiveReq& ar) const noexcept { return ar.format.has_value() && !ar.thinking; }
    bool host_draw(const ActiveReq& ar) const noexcept {
        return held(ar) || ar.masked || facts_.draws_on_host(ar.req);
    }
    bool full_row_draw(const ActiveReq& ar) const noexcept {
        return held(ar) || ar.masked || (facts_.draw && facts_.draws_on_host(ar.req));
    }

    // The chat's draft counts for its done frame, as the own loop gives them: the drafts of its last verify and the
    // rows a verify kept on average (its anchor and the accepted drafts). A lane without drafts changes nothing.
    static void note_drafts(ActiveReq& ar, const SpecLane& lane) noexcept {
        if (lane.drafts.empty()) return;
        ++ar.verifies;
        ar.kept_rows += uint64_t(lane.accepted) + 1u;
        ar.stats.draft_k         = static_cast<uint32_t>(lane.drafts.size());
        ar.stats.accepted_drafts = double(ar.kept_rows) / double(ar.verifies);
    }

    struct PendingReq {
        io::StdioGenerateReq req{};
        uint64_t             parent_checkpoint_id  = 0ULL;
        bool                 has_parent_checkpoint = false;
        std::string          vision_stage;
        ::banz::core::serve::PictureRows vision{};  // prepare_ids
        std::vector<int32_t>                  match_ids{};
    };

    // A request whose chat is on its way back from host RAM into `slot`, its first `tokens` tokens.
    struct Restoring {
        PendingReq pending{};
        uint32_t   slot      = 0u;
        uint32_t   tokens    = 0u;
        bool       cancelled = false;
    };

    struct SlotCheckpoint {
        uint64_t checkpoint_id    = 0ULL;
        uint32_t prompt_tokens    = 0u;
        uint64_t checkpoint_bytes = 0ULL;
        uint64_t last_used_seq    = 0ULL;
    };

    // A cut leaves the rows of the longer chat in the window rings, over rows a deeper cut would need: the slot can go on
    // from no point more than the truncate room before the furthest token it fed. `dev_n` tokens were fed before this cut.
    void note_cut(uint32_t sid, uint32_t dev_n) noexcept {
        const uint32_t room  = stepper_.max_prefix_truncate_room();
        slot_cut_floor_[sid] = std::max(slot_cut_floor_[sid], dev_n > room ? dev_n - room : 0u);
    }

    // The serve's own rows of slot `sid` for the core pool's compare (hook 3): kept tokens, fed mark, cut floor.
    KvSlotView kv_view(uint32_t sid) const noexcept {
        return {static_cast<uint32_t>(slot_tokens_[sid].size()), slot_device_len_[sid], slot_cut_floor_[sid]};
    }

    void kv_check(KvRowEvent ev, uint32_t sid) {
        if (kv_events_ != nullptr) kv_events_->check(ev, sid, kv_view(sid));
    }

    // The rows a cancelled chat read are as good as an ended chat's.
    void drop_cancelled(uint32_t sid) {
        if (!keep_ended_) clear_slot_prefix_state(sid);
    }

    void clear_slot_prefix_state(uint32_t sid) {
        slot_tokens_[sid].clear();
        slot_cut_floor_[sid]         = 0u;
        slot_needs_resume_[sid]      = false;
        slot_resume_clear_mtp_[sid]  = false;
        slot_cached_prompt_len_[sid] = 0u;
        slot_prompt_end_logits_[sid].clear();
        slot_device_len_[sid]        = 0u;
        slot_ck_[sid]                = SlotCheckpoint{};
        if (sid < slot_turn_keep_.size()) slot_turn_keep_[sid] = 0u;
        if (stops_ != nullptr) stops_->cut(sid, 0u);
        if (host_ != nullptr) host_->release(sid, 0u);
        stepper_.kv_release(sid);
        if (kv_events_ != nullptr) kv_events_->cleared(sid, kv_view(sid));
    }

    // The next step's plan, and in `kind` the read and write order's kind for it (kMixed with the order off): the
    // writers' rows reserved within the launch rows, the core scheduler's hook, the short prompt ends packed (not on
    // a writing step). A read step that finds no piece is planned again as mixed: an empty plan never runs and never
    // reaches the order (rw_->after), so it would ask for the same read again while the writers wait. A mixed step of
    // pieces and writers that the stepper does not take whole (fit_mixed) reads its pieces alone; the writers write
    // the next step (write_owed_). The split is decided on the loop's own plan, so the hook sees each step once.
    sched::StepPlan plan_next(rw_hook::Kind& kind) {
        if (spec_ != nullptr) sched_.set_prompt_turn(spec_->asks_load() ? spec_->prompt_turn(sched_.prompt_load()) : std::nullopt);  // before the rows are shared out
        const std::vector<WriterRows> writers =
            (max_batch_rows_ > 0u || hooks_ != nullptr) ? writer_rows() : std::vector<WriterRows>{};
        uint32_t reserved_dec = 0u;
        for (const WriterRows& w : writers) reserved_dec += w.rows;
        if (max_batch_rows_ == 0u) reserved_dec = 0u;
        kind = rw_ != nullptr ? rw_->before(sched_, rw_piece_rows()) : rw_hook::Kind::kMixed;
        if (write_owed_ && kind == rw_hook::Kind::kMixed) kind = rw_hook::Kind::kWrite;
        write_owed_          = false;
        sched::StepPlan plan = sched_.plan_step(reserved_dec, max_batch_rows_, kind);
        if (kind == rw_hook::Kind::kRead && plan.prefills.empty()) {
            kind = rw_hook::Kind::kMixed;
            plan = sched_.plan_step(reserved_dec, max_batch_rows_, kind);
        }
        sched::StepPlan whole;
        uint32_t        packed = 0u;
        if (kind == rw_hook::Kind::kMixed && !take_whole(plan, kind, whole, packed)) {
            kind        = rw_hook::Kind::kRead;
            plan        = sched_.plan_step(reserved_dec, max_batch_rows_, kind);
            write_owed_ = true;
        }
        if (hooks_ != nullptr) return hooked(std::move(plan), kind, reserved_dec, writers);
        if (kind == rw_hook::Kind::kMixed) return (note_packed(packed), whole);
        pack_tail(plan, kind);
        return plan;
    }

    // The core scheduler's hook, asked once a step with the plan that runs (it may hand back another). A hook that
    // holds back every piece of a read step is asked again for the mixed step (its own choice). A plan of pieces and
    // writers it hands back that the stepper does not take whole becomes a read step over its pieces (the read
    // budget; the writers write the next step), or on a step the writers are owed, their write alone.
    sched::StepPlan hooked(sched::StepPlan plan, rw_hook::Kind& kind, uint32_t reserved_dec,
                           const std::vector<WriterRows>& writers) {
        plan = hooks_->on_plan(std::move(plan), writers, sched_);
        if (kind == rw_hook::Kind::kRead && plan.prefills.empty() && !write_owed_) {
            kind = rw_hook::Kind::kMixed;
            plan = hooks_->on_plan(sched_.plan_step(reserved_dec, max_batch_rows_, kind), writers, sched_);
        }
        sched::StepPlan whole;
        uint32_t        packed = 0u;
        if (take_whole(plan, kind, whole, packed)) return (note_packed(packed), whole);
        if (kind == rw_hook::Kind::kWrite) {
            plan.prefills.clear();
            plan.scheduled_prefill_tokens = 0u;
            return plan;
        }
        kind        = rw_hook::Kind::kRead;
        write_owed_ = true;
        plan        = read_over(plan, reserved_dec);
        pack_tail(plan, kind);
        return plan;
    }

    // The read step of the pieces of `chosen` (the same seats, each piece as a read step cuts it).
    sched::StepPlan read_over(const sched::StepPlan& chosen, uint32_t reserved_dec) {
        sched::StepPlan read = sched_.plan_step(reserved_dec, max_batch_rows_, rw_hook::Kind::kRead);
        std::erase_if(read.prefills, [&chosen](const sched::ScheduledPrefill& p) {
            return std::none_of(chosen.prefills.begin(), chosen.prefills.end(),
                                [&p](const sched::ScheduledPrefill& c) { return c.slot_id == p.slot_id; });
        });
        read.scheduled_prefill_tokens = 0u;
        for (const sched::ScheduledPrefill& p : read.prefills) read.scheduled_prefill_tokens += p.chunk_len;
        return read;
    }

    // `plan` packed (not on a writing step) and cut as the stepper takes it into `whole`, `packed` short prompt ends
    // (counted only by the caller that runs `whole`); false: the stepper does not take it as one step.
    bool take_whole(const sched::StepPlan& plan, rw_hook::Kind kind, sched::StepPlan& whole, uint32_t& packed) {
        whole  = plan;
        packed = can_pack(whole, kind) ? pack_short_tail_prefills(whole) : 0u;
        return whole.prefills.empty() || whole.decodes.empty() || stepper_.fit_mixed(whole);
    }
    bool can_pack(const sched::StepPlan& plan, rw_hook::Kind kind) const noexcept {
        return short_tail_cfg_.enabled && plan.active_prefill_count > 0u && kind != rw_hook::Kind::kWrite;
    }
    void pack_tail(sched::StepPlan& plan, rw_hook::Kind kind) {
        if (can_pack(plan, kind)) note_packed(pack_short_tail_prefills(plan));
    }
    // A step that runs with `packed` short prompt ends packed (two or more count).
    void note_packed(uint32_t packed) noexcept {
        if (packed < 2u) return;
        ++short_tail_coalesced_steps_;
        short_tail_coalesced_slots_ += packed;
    }

    // The next piece's rows for the card's look ahead (next_pf_hint_rows_): one piece that is not its prompt's last.
    // A piece read alone under the read and write order is followed by a writing step: no hint.
    void fill_next_piece_hint(const sched::StepPlan& plan, rw_hook::Kind kind) {
        if (kind == rw_hook::Kind::kRead || plan.prefills.size() != 1u || plan.prefills[0].is_final_chunk) return;
        if (prefill_batch_size_ != 0u && plan.scheduled_prefill_tokens > prefill_batch_size_) return;
        const sched::ScheduledPrefill& pf         = plan.prefills[0];
        const ActiveReq&               ar         = active_[pf.slot_id];
        const uint32_t                 next_start = pf.start_offset + pf.chunk_len;
        const uint32_t                 plen       = static_cast<uint32_t>(ar.req.prompt_ids.size());
        if (next_start >= plen) return;
        uint32_t next_len = next_piece_len(pf, next_start, plen);
        if (max_batch_rows_ > 0u) next_len = std::min<uint32_t>(next_len, max_batch_rows_);
        if (next_len < 4u) return;
        next_pf_hint_rows_.reserve(next_len);
        for (uint32_t k = 0u; k < next_len; ++k) {
            const uint32_t off = next_start + k;
            BatchRow       hr{pf.slot_id, int32_t(off), ar.req.prompt_ids[off], false, false, false, false};
            hr.embed = ar.vision.find(off);
            next_pf_hint_rows_.push_back(hr);
        }
    }

    // The rows of the piece after `pf` (from `next_start`, `plen` the prompt): as long as `pf` (today), but after a
    // short first piece (BANZ_CORE_SHORT_FIRST) or a solo piece (BANZ_CORE_SOLO_PIECE) the scheduler's next one: another solo piece where it fits, else a base piece
    // within the slot cap and the prefix stop.
    uint32_t next_piece_len(const sched::ScheduledPrefill& pf, uint32_t next_start, uint32_t plen) const noexcept {
        const uint32_t           rest = plen - next_start;
        const sched::SchedConfig& cfg = sched_.config();
        const bool solo        = cfg.solo_piece_rows > 0u && pf.chunk_len == cfg.solo_piece_rows;
        const bool short_first = pf.start_offset == 0u && pf.chunk_len == sched_.slot(pf.slot_id).first_piece;
        if (!solo && !short_first) return std::min(pf.chunk_len, rest);
        if (sched_.solo_piece_at(pf.slot_id, next_start) > 0u) return cfg.solo_piece_rows;
        uint32_t cap = cfg.solo_prefill_budget;
        if (cfg.max_slot_prefill_chunk > 0u) cap = std::min(cap, cfg.max_slot_prefill_chunk);
        const sched::SlotInfo& s = sched_.slot(pf.slot_id);
        if (s.piece_stop > next_start) cap = std::min(cap, s.piece_stop - next_start);
        return std::min(cap, rest);
    }

    // A full piece under the read and write order: the solo budget within the launch rows.
    uint32_t rw_piece_rows() const noexcept {
        const uint32_t solo = sched_.config().solo_prefill_budget;
        return max_batch_rows_ > 0u ? std::min(solo, max_batch_rows_) : solo;
    }

    // The tokens request `req` may put on the card: its prompt, its whole reply and one verify block, inside the
    // context limit. All of it is reserved at admission, so a running chat never waits for a page.
    uint32_t kv_room(const io::StdioGenerateReq& req) const noexcept {
        constexpr uint64_t kVerifyRoom = 16u;
        const uint64_t     want        = uint64_t(req.prompt_ids.size()) + uint64_t(req.max_tokens) + kVerifyRoom;
        return static_cast<uint32_t>(std::min<uint64_t>(want, sched_.max_positions()));
    }

    // The idle chat to drop next: the least recently used, one whose tokens start `prompt` last; -1 when none is idle.
    int32_t idle_victim(const std::vector<int32_t>& prompt) const noexcept {
        constexpr uint32_t        kSharedPrefix = 64u;
        int32_t                   best          = -1;
        std::pair<bool, uint64_t> best_key{};
        for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
            if (!slot_open(i) || slot_tokens_[i].empty()) continue;
            const std::pair<bool, uint64_t> key{common_prefix_len(slot_tokens_[i], prompt) >= kSharedPrefix,
                                                slot_idle_seq_[i]};
            if (best >= 0 && !(key < best_key)) continue;
            best     = static_cast<int32_t>(i);
            best_key = key;
        }
        return best;
    }

    // Room for `req` whatever slot it lands on; idle chats give their pages back until it fits. False while running
    // chats hold the rest: the request waits for one to finish.
    bool make_kv_room(const io::StdioGenerateReq& req) {
        const uint32_t need = kv_room(req);
        while (stepper_.kv_pages_short(need) > 0u) {
            const int32_t victim = idle_victim(req.prompt_ids);
            if (victim < 0) return false;
            evict_slot_checkpoint_internal(static_cast<uint32_t>(victim), "lru");
            clear_slot_prefix_state(static_cast<uint32_t>(victim));
        }
        return true;
    }

    // A finished chat keeps the pages its tokens fill for its next turn and gives back the rest of its reply room.
    void trim_kv(uint32_t sid) {
        const uint32_t len = std::max(slot_device_len_[sid], static_cast<uint32_t>(slot_tokens_[sid].size()));
        std::string    why;
        if (!stepper_.kv_reserve(sid, len, len, why)) {
            clear_slot_prefix_state(sid);
        } else if (kv_events_ != nullptr) {
            kv_events_->trimmed(sid, len, kv_view(sid));
        }
        slot_idle_seq_[sid] = ++idle_seq_;
        save_chat(sid, true);
    }

    // True when slot `i` may take another chat now: free, not being restored, and read by no copy to host RAM.
    bool slot_open(uint32_t i) const noexcept {
        return sched_.slot(i).state == sched::SlotState::kFree && !slot_restoring_[i] &&
               (host_ == nullptr || !host_->busy(i));
    }
    uint32_t open_slots() const noexcept {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < sched_.max_slots(); ++i) n += slot_open(i) ? 1u : 0u;
        return n;
    }

    // Queues what the host tier lacks of slot `sid`'s chat: its full pages and, once it `ended`, the windows it can resume
    // from: its own end, and its prompt's end for a client that sends the next turn without the reply's reasoning, and
    // (BANZ_CORE_LADDER_LAYERS 3) its last message's kept start. A rejected draft may have fed rows past the chat's end
    // into the rings.
    void save_chat(uint32_t sid, bool ended) {
        constexpr uint32_t          kRejectedRows = 16u;
        const std::vector<int32_t>& ids           = slot_tokens_[sid];
        if (host_ == nullptr || ids.empty()) return;
        host_->save_pages(sid, ids, [this, sid](uint32_t p) { return stepper_.kv_page(sid, p); });
        if (!ended) return;
        const uint32_t fed = static_cast<uint32_t>(ids.size()) + kRejectedRows;
        for (const uint32_t end : {static_cast<uint32_t>(ids.size()), slot_cached_prompt_len_[sid]}) {
            save_window_at(sid, end, fed);
        }
        if (turn_keep_of(sid) > 0u) save_window_at(sid, turn_keep_of(sid), fed);
    }

    // The window of slot `sid` before `end` (its page edge) to host RAM when the slot can go on from there and the rings
    // still hold it after `fed` rows.
    void save_window_at(uint32_t sid, uint32_t end, uint32_t fed) {
        const uint32_t at    = end / kKvHostPageTokens * kKvHostPageTokens;
        const bool     saves = at >= slot_cut_floor_[sid] && host_->window_holds(end, fed);
        if (kv_events_ != nullptr) kv_events_->window(sid, at, saves);
        if (saves) host_->save_window(sid, end, fed);
    }

    // The longest prefix of `ids` an idle chat still holds on the card.
    uint32_t card_prefix(const std::vector<int32_t>& ids) const noexcept {
        constexpr uint32_t kMinPrefix = 64u;
        uint32_t           best       = 0u;
        for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
            uint32_t lcp = 0u, trunc = 0u;
            bool     exact = false;
            if (try_match_slot(i, ids, stepper_.max_prefix_truncate_room(), kMinPrefix, lcp, trunc, exact)) {
                best = std::max(best, lcp);
            }
        }
        return best;
    }

    // Takes `pr` when host RAM holds at least two pages more of its chat than the card does: the pages come back into a
    // free slot while running chats keep stepping, and finish_restores admits it. False: admit it now.
    bool start_restore(PendingReq& pr) {
        constexpr uint32_t kMinGain = 2u * kKvHostPageTokens;
        if (host_ == nullptr) return false;
        if (!prepare_ids(pr)) return true;  // answered: its images do not encode
        const uint32_t             plen = static_cast<uint32_t>(pr.match_ids.size());
        const KvHostStore::Match m      = host_->find(pr.match_ids, plen > 0u ? plen - 1u : 0u);
        if (m.tokens < card_prefix(pr.match_ids) + kMinGain) return false;
        const int32_t picked = pick_cold_slot_affinity(pr.req.slot_affinity);
        if (picked < 0) return false;
        const uint32_t sid = static_cast<uint32_t>(picked);
        evict_slot_checkpoint_internal(sid, "lru");
        clear_slot_prefix_state(sid);
        std::string why;
        if (!stepper_.kv_reserve(sid, 0u, kv_room(pr.req), why) || !stepper_.reset_slot(sid, why)) {
            std::fprintf(stderr, "[WARN] host KV restore of request %llu: %s\n",
                         static_cast<unsigned long long>(pr.req.id), why.c_str());
            return false;
        }
        if (kv_events_ != nullptr) kv_events_->admitted(sid, 0u, kv_room(pr.req));
        host_->restore(sid, m, [this, sid](uint32_t p) { return stepper_.kv_page(sid, p); });
        slot_restoring_[sid] = true;
        restoring_.push_back(Restoring{std::move(pr), sid, m.tokens, false});
        return true;
    }

    // Admits every request whose chat is back on the card: its slot now looks like an idle chat's, so the ordinary
    // prefix match resumes it there. A cancelled one gives its pages back.
    bool finish_restores() {
        for (size_t i = 0u; i < restoring_.size();) {
            if (!host_->restored(restoring_[i].slot)) {
                ++i;
                continue;
            }
            Restoring at = std::move(restoring_[i]);
            restoring_.erase(restoring_.begin() + std::ptrdiff_t(i));
            slot_restoring_[at.slot] = false;
            if (at.cancelled) {
                clear_slot_prefix_state(at.slot);
                continue;
            }
            const std::vector<int32_t>& ids = at.pending.match_ids;
            slot_tokens_[at.slot].assign(ids.begin(), ids.begin() + std::ptrdiff_t(at.tokens));
            slot_device_len_[at.slot] = at.tokens;
            slot_cut_floor_[at.slot]  = at.tokens;  // host RAM brought back the 128 ring rows before this point alone
            slot_idle_seq_[at.slot]   = ++idle_seq_;
            if (kv_events_ != nullptr) kv_events_->restored(at.slot, at.tokens, kv_view(at.slot));
            std::fprintf(stderr, "[KV_HOST] slot=%u restored=%u/%zu\n", at.slot, at.tokens, ids.size());
            if (!admit_one(std::move(at.pending))) return false;
        }
        return true;
    }

    bool cancel_restoring(uint64_t id) {
        for (Restoring& at : restoring_) {
            if (at.cancelled || at.pending.req.id != id) continue;
            io::StdioStats st{};
            st.prompt_tokens = at.pending.req.prompt_ids.size();
            emit_cancel(id, at.pending.req.is_v2_enqueue, false, st);
            at.cancelled = true;  // copies into its pages may still run: finish_restores frees them after
            return true;
        }
        return false;
    }

    // Takes slot `sid`'s chat off the card when host RAM can bring all of it back; the host bytes it holds, else 0.
    uint64_t offload_chat(uint32_t sid) {
        if (host_ == nullptr || !slot_open(sid)) return 0u;
        const uint64_t bytes = host_->kept_bytes(sid, static_cast<uint32_t>(slot_tokens_[sid].size()));
        if (bytes == 0u) return 0u;
        evicted_ck_tombstones_.insert(slot_ck_[sid].checkpoint_id);
        clear_slot_prefix_state(sid);
        return bytes;
    }

    void evict_slot_checkpoint_internal(uint32_t sid, const char* reason) {
        const uint64_t old_ck = slot_ck_[sid].checkpoint_id;
        slot_ck_[sid]         = SlotCheckpoint{};
        if (old_ck == 0ULL) return;
        evicted_ck_tombstones_.insert(old_ck);
        const std::string frame = io::format_checkpoint_evicted_jsonl({old_ck}, reason);
        if (!frame.empty()) wire_.put(frame);
    }

    bool checkpoint_id_in_use(uint64_t ck_id) const noexcept {
        if (ck_id == 0ULL) return false;
        for (const SlotCheckpoint& sc : slot_ck_) {
            if (sc.checkpoint_id == ck_id) return true;
        }
        return false;
    }

    void process_evicts() {
        for (const Inbox::PendingEvict& pe : inbox_.drain_evicts()) {
            if (store_ != nullptr) {
                evict_stored(pe);
                continue;
            }
            if (!radix_checkpoints_) {
                wire_.put(io::format_cmd_error_jsonl(
                    "prefix checkpoints not enabled", pe.cmd_seq, pe.has_cmd_seq, false));
                continue;
            }
            if (pe.checkpoint_id == 0ULL) {
                wire_.put(io::format_cmd_error_jsonl(
                    "invalid checkpoint_id 0 (refusing wildcard eviction)",
                    pe.cmd_seq, pe.has_cmd_seq, false));
                continue;
            }
            int32_t found_sid = -1;
            for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
                if (slot_ck_[sid].checkpoint_id == pe.checkpoint_id) {
                    found_sid = static_cast<int32_t>(sid);
                    break;
                }
            }
            if (found_sid >= 0) {
                const uint32_t sid = static_cast<uint32_t>(found_sid);
                if (pe.is_idle && pe.offload_ddr) {
                    const uint64_t bytes = offload_chat(sid);
                    wire_.put(bytes > 0u
                                  ? io::format_slot_offloaded_jsonl(pe.checkpoint_id, bytes, pe.cmd_seq, pe.has_cmd_seq)
                                  : io::format_cmd_error_jsonl("checkpoint_id " + std::to_string(pe.checkpoint_id) +
                                                                   " stays on the card: host RAM does not hold all of it",
                                                               pe.cmd_seq, pe.has_cmd_seq, false));
                } else {
                    if (sched_.slot(sid).state == sched::SlotState::kFree) {
                        clear_slot_prefix_state(sid);
                    } else {
                        slot_ck_[sid] = SlotCheckpoint{};
                    }
                    evicted_ck_tombstones_.erase(pe.checkpoint_id);
                    wire_.put(io::format_slot_evicted_jsonl(pe.checkpoint_id, pe.cmd_seq, pe.has_cmd_seq));
                }
            } else if (evicted_ck_tombstones_.contains(pe.checkpoint_id)) {
                evicted_ck_tombstones_.erase(pe.checkpoint_id);
                wire_.put(io::format_slot_evicted_jsonl(pe.checkpoint_id, pe.cmd_seq, pe.has_cmd_seq));
            } else {
                wire_.put(io::format_cmd_error_jsonl(
                    "unknown checkpoint_id " + std::to_string(pe.checkpoint_id),
                    pe.cmd_seq, pe.has_cmd_seq, false));
            }
        }
    }

    // An eviction with the model's store: the store drops the states the checkpoint named and says how many.
    void evict_stored(const Inbox::PendingEvict& pe) {
        if (pe.checkpoint_id == 0ULL) {
            wire_.put(io::format_cmd_error_jsonl("invalid checkpoint_id 0 (refusing wildcard eviction)", pe.cmd_seq,
                                                 pe.has_cmd_seq, false));
            return;
        }
        const size_t n = store_->evict ? store_->evict(pe.checkpoint_id) : 0u;
        std::string  f = "{\"event\":\"slot_evicted\",\"checkpoint_id\":" + std::to_string(pe.checkpoint_id) +
                        ",\"evicted\":" + std::to_string(n);
        if (pe.has_cmd_seq) f += ",\"cmd_seq\":" + std::to_string(pe.cmd_seq);
        wire_.put(f + "}");
    }

    void emit_cancel(uint64_t id, bool v2, bool thinking, const io::StdioStats& st) {
        if (v2) {
            wire_.put(io::format_cancelled_jsonl(id, st.checkpoint_id));
        } else {
            wire_.put(io::format_terminal_jsonl(id, std::nullopt, thinking, "cancelled", st, "", false));
        }
    }

    void process_cancels() {
        for (const uint64_t id : inbox_.drain_cancels()) {
            if (cancel_pending(id) || cancel_restoring(id) || cancel_active(id)) inbox_.clear_cancel(id);
        }
    }

    bool cancel_pending(uint64_t id) {
        for (auto it = pending_.begin(); it != pending_.end(); ++it) {
            if (it->req.id != id) continue;
            io::StdioStats st{};
            st.prompt_tokens = it->req.prompt_ids.size();
            emit_cancel(it->req.id, it->req.is_v2_enqueue, false, st);
            (void)leave_queue(size_t(it - pending_.begin()));
            return true;
        }
        return false;
    }

    bool cancel_active(uint64_t id) {
        uint32_t sid = 0u;
        const bool cancelled = sched_.cancel(id, &sid);
        if (hooks_ != nullptr) hooks_->on_cancel(id, cancelled);
        if (!cancelled) return false;
        if (stops_ != nullptr) stops_->gone(sid);
        const ActiveReq& ar = active_[sid];
        emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
        if (spec_ != nullptr) spec_->forget_chat(ar.req.id);
        drop_cancelled(sid);
        active_[sid] = ActiveReq{};
        release_in_sched(sid);
        if (keep_ended_) trim_kv(sid);
        return true;
    }

    void release_in_sched(uint32_t sid) {
        sched_.release(sid);
        if (hooks_ != nullptr) hooks_->on_release(sid);
        stepper_.seat_left(sid);
        if (sched_.empty()) stepper_.all_free();
    }

    static bool writing(const sched::SlotInfo& s) noexcept {
        return s.state == sched::SlotState::kDecode && !s.cancelled && !s.eos_pending;
    }

    // Rows each writing chat reserves this step, in slot order: the anchor and its draft depth (none without
    // speculation or while the prefill gate is likely to stop drafts).
    std::vector<WriterRows> writer_rows() const {
        std::vector<WriterRows> out;
        for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
            if (writing(sched_.slot(sid))) out.push_back(WriterRows{sid, 1u});
        }
        const bool reading     = sched_.count_state(sched::SlotState::kPrefill) > 0u;
        const bool gate_likely = mtp_prefill_gate() > 0u && reading;
        if (out.empty() || spec_ == nullptr || gate_likely || (reading && spec_->fits_beside())) return out;
        const uint32_t active_dec = static_cast<uint32_t>(out.size());
        for (WriterRows& w : out) {
            const int32_t pos = sched_.slot(w.slot).last_pos + 1;
            w.rows += spec_->depth(active_dec, draft_room(w.slot, pos), active_[w.slot].req.sampling);
        }
        return out;
    }

    bool admit_pending() {
        if (!finish_restores()) return false;
        io::StdioGenerateReq incoming;
        uint64_t             parent_ck  = 0ULL;
        bool                 has_parent = false;
        std::string          vis_stage;
        bool                 had_incoming = false;
        while (inbox_.try_next(incoming, &parent_ck, &has_parent, &vis_stage)) {
            pending_.push_back(PendingReq{std::move(incoming), parent_ck, has_parent, std::move(vis_stage), {}, {}});
            vis_stage.clear();
            had_incoming = true;
        }
        if (seats_by_read_) seat_by_read();
        bool   blocked_new = false;
        size_t at          = 0u;  // past the chats held for another chat's stop (the prefix stops)
        while (at < pending_.size()) {
            io::StdioGenerateReq& r = pending_[at].req;
            if (inbox_.cancelled(r.id)) {
                io::StdioStats st{};
                st.prompt_tokens = r.prompt_ids.size();
                emit_cancel(r.id, r.is_v2_enqueue, false, st);
                inbox_.clear_cancel(r.id);
                (void)leave_queue(at);
                continue;
            }
            const std::string why = refusal(r, sched_.max_positions(), vocab_);
            if (!why.empty()) {
                wire_.put(io::format_error_jsonl(r.id, why, r.is_v2_enqueue));
                (void)leave_queue(at);
                continue;
            }
            if (open_slots() == 0u) {
                blocked_new = had_incoming;
                break;
            }
            if (holds_back(at)) {
                ++at;
                continue;
            }
            if (!make_kv_room(r)) {
                blocked_new = had_incoming;
                break;
            }
            PendingReq moved = leave_queue(at);
            if (start_restore(moved)) continue;
            if (!admit_one(std::move(moved))) return false;
        }
        if (blocked_new) emit_queued_heartbeats(true);
        return true;
    }

    // BANZ_CORE_SEATS_BY_READ (seat_order.hpp): the waiting chats that get a seat now, in the order they end their
    // prompts. Not with the prefix stops, whose chats wait for one another by arrival.
    void seat_by_read() {
        if (stops_ != nullptr) return;
        const auto rows = [](const PendingReq& p) { return p.req.prompt_ids.size(); };
        if (seat_order::by_read(pending_.begin(), pending_.end(), open_slots(), rows)) seat_order::say_once(seat_order_said_);
    }

    // Takes pending chat `at` out of the queue; what the stops kept for it while it waited goes with it.
    PendingReq leave_queue(size_t at) {
        PendingReq pr = std::move(pending_[at]);
        pending_.erase(pending_.begin() + std::ptrdiff_t(at));
        if (stops_ != nullptr) stops_->forget(pr.req.id);
        return pr;
    }

    // the prefix stops: true while pending chat `at` waits for a reader's stop; it keeps its place by arrival and
    // the chats behind it are seated past it.
    bool holds_back(size_t at) {
        if (stops_ == nullptr || sched_.empty()) return false;
        const PendingReq& pr = pending_[at];
        if (steer_ != nullptr && pr.match_ids.empty()) return stops_->waits(pr.req.id, steer_keyed(pr.req.prompt_ids, pr.req));
        return stops_->waits(pr.req.id, pr.match_ids.empty() ? pr.req.prompt_ids : pr.match_ids);
    }

    // the prefix stops: a new chat whose beginning holds a live stop starts there on a free slot other than the
    // donor's: the slot reset as a fresh one, then one crew order copies the donor's rows below the stop and the window
    // into it on every rank. Then it looks like an idle chat of the stop's tokens (cut floor at the stop: the window
    // came back alone) and is resumed there. False only when the crew failed: the loop ends as on a failed step.
    bool restore_stop(const io::StdioGenerateReq& req, const std::vector<int32_t>& ids, int32_t& affinity,
                      uint32_t& resume_pos) {
        const size_t              limit = ids.empty() ? 0u : ids.size() - 1u;
        const prefix_stops::Stop* found = stops_->find(ids, limit);
        const int32_t             picked = found != nullptr ? pick_cold_slot_affinity(-1) : -1;
        if (picked < 0 || static_cast<uint32_t>(picked) == found->donor) return true;
        const uint32_t sid = static_cast<uint32_t>(picked);
        evict_slot_checkpoint_internal(sid, "lru");
        clear_slot_prefix_state(sid);  // its own stops die, so the stop is looked up again
        prefix_stops::Stop* stop = stops_->find(ids, limit);
        prefix_stops::Order order{prefix_stops::Order::Kind::Copy, stop->donor, sid, stop->seq_len, &stop->window};
        std::string         err;
        if (!stepper_.reset_slot(sid, err) || !stepper_.prefix_stop(order, err)) {
            wire_.put(io::format_error_jsonl(req.id, "the 1214 runner's step failed: " + err, req.is_v2_enqueue));
            return fail_all(err);
        }
        slot_tokens_[sid].assign(ids.begin(), ids.begin() + std::ptrdiff_t(stop->seq_len));
        slot_device_len_[sid] = stop->seq_len;
        slot_cut_floor_[sid]  = stop->seq_len;
        slot_idle_seq_[sid]   = ++idle_seq_;
        if (kv_events_ != nullptr) kv_events_->restored(sid, stop->seq_len, kv_view(sid));
        stops_->restored(stop->checkpoint_id, req.id);
        affinity   = static_cast<int32_t>(sid);
        resume_pos = stop->seq_len;
        return true;
    }

    // the prefix stops after a step: every reader saves the stops it crossed, moves on, and leaves the board with
    // its last piece. False only when the crew failed.
    bool stops_after_step(const sched::StepPlan& plan) {
        for (const sched::ScheduledPrefill& pf : plan.prefills) {
            const uint32_t to = pf.start_offset + pf.chunk_len;
            for (const uint32_t depth : stops_->due(pf.slot_id, pf.start_offset, to)) {
                if (!save_stop(pf.slot_id, depth, pf.start_offset, to)) return false;
            }
            if (pf.is_final_chunk) {
                stops_->gone(pf.slot_id);
            } else {
                stops_->moved(pf.slot_id, to);
            }
        }
        return true;
    }

    // BANZ_PROMPT_LADDER: a fresh prompt runs the ladder (its rows before the end stop below the upper layers) and its
    // slot's windows go on only from the floor (slot_cut_floor_, which every reuse already honours). The ladder's resume
    // rows are the truncate room the reuse reaches back with, so the floor never refuses a chat the ladder off would
    // reuse, and the stops the seat picked move the end down when they lie in the part that runs every layer. A chat
    // that resumed something stored runs none (today's path).
    // BANZ_CORE_LADDER_LAYERS (core/prompt_pass.hpp): the rows also carry the ladder's start before alignment, so each
    // launch runs only the layers its rows need, and the floor is that start's (at most P - R, so no reuse the
    // switch off takes is refused under value 1). Value 3 keeps every row from the last message's start `turn` (on a
    // host page edge) when it lies within the truncate room: the floor is that point, the host tier saves its window
    // too (save_chat), and the chat's next admission drops it (a resumed chat runs no ladder).
    void note_ladder(uint32_t sid, uint32_t plen, uint32_t resume_pos, uint32_t turn) {
        if (slot_ladder_end_.size() != sched_.max_slots()) slot_ladder_end_.assign(sched_.max_slots(), 0);
        if (slot_ladder_from_.size() != sched_.max_slots()) slot_ladder_from_.assign(sched_.max_slots(), 0);
        if (slot_turn_keep_.size() != sched_.max_slots()) slot_turn_keep_.assign(sched_.max_slots(), 0u);
        slot_ladder_end_[sid]  = 0;
        slot_ladder_from_[sid] = 0;
        slot_turn_keep_[sid]   = 0u;
        if (!banz::core::prompt_ladder_on() || resume_pos > 0u) return;
        const uint32_t                 room = stepper_.max_prefix_truncate_room();
        const banz::core::PromptLadder l    = banz::core::serve_ladder(stepper_.prompt_ladder(), room, ladder_layers_,
                                                                       kKvHostPageTokens, plen, turn);
        const std::vector<uint32_t> keeps = stops_ != nullptr ? stops_->planned(sid) : std::vector<uint32_t>{};
        const uint32_t end = banz::core::ladder_end_keeping(l, plen, stepper_.prompt_piece_rows(), keeps);
        if (end == 0u) return;
        const uint32_t from = ladder_layers_ > 0u ? banz::core::ladder_from_keeping(l, plen, end, keeps) : end;
        const uint32_t floor  = banz::core::resume_floor(l, from);
        slot_ladder_end_[sid]  = static_cast<int32_t>(end);
        slot_ladder_from_[sid] = ladder_layers_ > 0u ? static_cast<int32_t>(from) : 0;
        slot_cut_floor_[sid]   = std::max(slot_cut_floor_[sid], floor);
        sched_.set_solo_until(sid, banz::core::serve::solo_piece::until_of(from, stepper_.prompt_piece_rows()));
        if (short_first::g_turns.pick(short_first_) && ladder_layers_ > 0u && keeps.empty()) note_short_first(sid, plen);
        if (kv_events_ != nullptr) kv_events_->laddered(sid, floor);
        if (ladder_layers_ == 3u) note_turn_keep(sid, plen, turn, floor);
    }

    // BANZ_CORE_SHORT_FIRST: the slot's first piece is its prompt's short one (short_first.hpp), one line a prompt. Solo
    // pieces (BANZ_CORE_SOLO_PIECE) keep their own cut edge on whole pieces from 0.
    void note_short_first(uint32_t sid, uint32_t plen) {
        if (sched_.config().solo_piece_rows > 0u) return;
        const uint32_t rows = short_first::first_rows(plen, stepper_.prompt_piece_rows(), kKvHostPageTokens);
        if (rows == 0u) return;
        sched_.set_first_piece(sid, rows);
        std::fprintf(stderr, "[SHORT_FIRST] slot=%u len=%u first=%u\n", sid, plen, rows);
    }

    // Value 3: the slot's kept start (the last message's start on a page edge, when the ladder's floor reaches it), and
    // one line a prompt so a run shows the switch acting.
    void note_turn_keep(uint32_t sid, uint32_t plen, uint32_t turn, uint32_t floor) {
        const banz::core::PromptLadder base = stepper_.prompt_ladder();
        const uint32_t rows = std::max(base.tap_rows, kKvHostPageTokens);
        const uint32_t kept = banz::core::ladder_turn_point(plen, turn, kKvHostPageTokens, rows,
                                                            stepper_.max_prefix_truncate_room());
        slot_turn_keep_[sid] = kept > 0u && floor <= kept ? kept : 0u;
        std::fprintf(stderr, "[LADDER_TURN] slot=%u len=%u turn=%u kept=%u floor=%u\n", sid, plen, turn,
                     slot_turn_keep_[sid], floor);
    }

    uint32_t turn_keep_of(uint32_t sid) const noexcept {
        return sid < slot_turn_keep_.size() ? slot_turn_keep_[sid] : 0u;
    }

    // Value 3: where the prompt's last message starts, as the client sent it, else from the model's turn tokens.
    uint32_t turn_start_of(const io::StdioGenerateReq& req) const noexcept {
        if (ladder_layers_ != 3u) return 0u;
        return req.last_turn_start > 0u ? req.last_turn_start : facts_.last_turn_start(req.prompt_ids);
    }

    int32_t ladder_end_of(uint32_t sid) const noexcept {
        return sid < slot_ladder_end_.size() ? slot_ladder_end_[sid] : 0;
    }

    int32_t ladder_from_of(uint32_t sid) const noexcept {
        return sid < slot_ladder_from_.size() ? slot_ladder_from_[sid] : 0;
    }

    // BANZ_CORE_LADDER_LAYERS of this loop, read when it is made; a value other than 0, 1, 2 or 3 is off, said once.
    static uint32_t ladder_layers_from_env() noexcept {
        const char* v   = std::getenv(banz::core::kLadderLayersEnv);
        bool        bad = false;
        const uint32_t mode = banz::core::ladder_layers_mode_of(v, &bad);
        if (bad) std::fprintf(stderr, "[WARN] %s=%s is not 0, 1, 2 or 3: off\n", banz::core::kLadderLayersEnv, v);
        return mode;
    }

    // Slot `sid`'s window at `depth` to host by one crew order, while the ring still holds it after the step that read
    // [from, to); a stop the ring lost, or whose chat left, is only counted missed. Under the ladder a stop below the
    // slot's floor is missed too: its upper windows were never written.
    bool save_stop(uint32_t sid, uint32_t depth, uint32_t from, uint32_t to) {
        const prefix_stops::Setup&  s   = stops_->setup();
        const std::vector<int32_t>& ids = slot_tokens_[sid];
        if (ladder_end_of(sid) > 0 && depth < slot_cut_floor_[sid]) {
            stops_->missed(sid, depth, "the prompt ladder left its upper windows unwritten below " +
                                           std::to_string(slot_cut_floor_[sid]));
            return true;
        }
        if (!prefix_stops::window_in_ring(depth, from, to, s.ring, s.window) || ids.size() < depth) {
            stops_->missed(sid, depth, "the step read " + std::to_string(to - std::min(to, depth)) +
                                           " rows past it (the ring keeps " + std::to_string(s.ring - s.window) +
                                           "), or the chat left with " + std::to_string(ids.size()) + " rows");
            return true;
        }
        prefix_stops::Stop  stop = stops_->make(sid, depth, ids);
        prefix_stops::Order order{prefix_stops::Order::Kind::Save, sid, sid, depth, &stop.window};
        std::string         err;
        if (!stepper_.prefix_stop(order, err)) return fail_all(err);
        stops_->keep(std::move(stop));
        return true;
    }

    bool prefix_reuse_on() const noexcept { return prefix_reuse_; }

    static uint32_t common_prefix_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
        const size_t lim = std::min(a.size(), b.size());
        size_t i = 0u;
        constexpr size_t kBlock = 256u;
        while (i + kBlock <= lim && std::memcmp(a.data() + i, b.data() + i, kBlock * sizeof(int32_t)) == 0) {
            i += kBlock;
        }
        while (i < lim && a[i] == b[i]) ++i;
        return static_cast<uint32_t>(i);
    }

    bool try_match_slot(uint32_t sid,
                        const std::vector<int32_t>& prompt,
                        uint32_t trunc_room,
                        uint32_t min_lcp,
                        uint32_t& out_lcp,
                        uint32_t& out_trunc,
                        bool& out_exact) const noexcept {
        if (sid >= sched_.max_slots() || sched_.slot(sid).state != sched::SlotState::kFree) return false;
        const std::vector<int32_t>& cached = slot_tokens_[sid];
        min_lcp = std::max(min_lcp, slot_cut_floor_[sid]);
        if (cached.size() < min_lcp || trunc_room == 0u) return false;
        const uint32_t plen    = static_cast<uint32_t>(prompt.size());
        const uint32_t dev_n   = std::max<uint32_t>(slot_device_len_[sid], static_cast<uint32_t>(cached.size()));
        const uint32_t raw_lcp = common_prefix_len(cached, prompt);
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        // Cached logits do not carry the per-rank kept tensors. Replay the
        // prompt tail below before the first draft of a resumed request.
        if (!(spec_ && spec_->linear_b8()) && raw_lcp >= plen &&
            slot_cached_prompt_len_[sid] == plen && !slot_prompt_end_logits_[sid].empty()) {
#else
        if (raw_lcp >= plen && slot_cached_prompt_len_[sid] == plen && !slot_prompt_end_logits_[sid].empty()) {
#endif
            if (plen >= min_lcp && dev_n >= plen && (dev_n - plen) <= trunc_room) {
                out_lcp   = plen;
                out_trunc = dev_n - plen;
                out_exact = true;
                return true;
            }
        }
        if (plen <= 1u) return false;
        uint32_t lcp = raw_lcp > (plen - 1u) ? (plen - 1u) : raw_lcp;
        lcp &= ~1u; // align even for ratio=2 compressor groups (bit-exact tails)
        if (lcp < min_lcp) return false;
        if (dev_n < lcp || (dev_n - lcp) > trunc_room) return false;
        if (keep_ended_ && dev_n - lcp > lcp) return false;
        out_lcp   = lcp;
        out_trunc = dev_n - lcp;
        out_exact = false;
        return true;
    }

    int32_t pick_cold_slot_affinity(int32_t requested_affinity) const noexcept {
        if (requested_affinity >= 0 && static_cast<uint32_t>(requested_affinity) < sched_.max_slots()) {
            const uint32_t idx = static_cast<uint32_t>(requested_affinity);
            if (slot_open(idx) && slot_ck_[idx].checkpoint_id == 0ULL) {
                return requested_affinity;
            }
        }
        // The slot that gives up least: an empty one, then a chat without a checkpoint, then a checkpoint; of its kind the
        // least recently used.
        int32_t                          victim_sid = -1;
        std::tuple<bool, bool, uint64_t> victim_key{};
        for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
            if (!slot_open(i)) continue;
            const bool                             pinned = slot_ck_[i].checkpoint_id != 0ULL;
            const std::tuple<bool, bool, uint64_t> key{pinned, !slot_tokens_[i].empty(),
                                                       pinned ? slot_ck_[i].last_used_seq : slot_idle_seq_[i]};
            if (victim_sid >= 0 && !(key < victim_key)) continue;
            victim_sid = static_cast<int32_t>(i);
            victim_key = key;
        }
        return victim_sid;
    }

    void save_slot_checkpoint_on_done(uint32_t sid, ActiveReq& ar) {
        if (!radix_checkpoints_) return;
        const uint32_t trunc_room = stepper_.max_prefix_truncate_room();
        if (trunc_room == 0u) return;
        const uint32_t plen = static_cast<uint32_t>(ar.req.prompt_ids.size());
        if (plen < min_checkpoint_tokens_ || slot_tokens_[sid].size() < plen) return;
        const uint32_t dev_n = std::max<uint32_t>(slot_device_len_[sid], static_cast<uint32_t>(slot_tokens_[sid].size()));
        if (dev_n < plen || (dev_n - plen) > trunc_room) return;
        uint64_t ck_id = 0ULL;
        if (ar.explicit_save_checkpoint_id != 0ULL && !checkpoint_id_in_use(ar.explicit_save_checkpoint_id)) {
            ck_id = ar.explicit_save_checkpoint_id;
            if (ck_id >= next_checkpoint_id_) next_checkpoint_id_ = ck_id + 1ULL;
        } else {
            ck_id = next_checkpoint_id_++;
            while (ck_id == 0ULL || checkpoint_id_in_use(ck_id)) {
                ck_id = next_checkpoint_id_++;
            }
        }
        evicted_ck_tombstones_.erase(ck_id);
        slot_ck_[sid]              = SlotCheckpoint{ck_id, plen, 0ULL, ++ck_lru_seq_};
        ar.stats.checkpoint_id     = ck_id;
        ar.stats.checkpoint_tokens = plen;
        ar.stats.checkpoint_bytes  = 0ULL;
        ar.stats.spec_compatible   = true;
    }

    // Encodes the request's images, once, and gives the ids its chat is matched by. Answers the request and returns false
    // when an image does not encode. A stage the seat hook carries is not encoded here (seat_pictures).
    bool prepare_ids(PendingReq& pr) {
        if (!pr.match_ids.empty()) return true;
        const auto refuse = [&](const std::string& why) {
            wire_.put(io::format_error_jsonl(pr.req.id, why, pr.req.is_v2_enqueue));
            return false;
        };
        if (!pr.vision_stage.empty() && !seat_hook_) {
            std::string verr;
            if (vision_ == nullptr) return refuse("vision tower not enabled on runner");
            if (!vision_->place(pr.vision_stage, pr.req.prompt_ids, &pr.vision, &verr)) return refuse(verr);
        }
        if (hook_carries(pr)) {
            pr.match_ids = seat_hook::stage_keyed(pr.req.prompt_ids, pr.vision_stage);
        } else {
            pr.match_ids = pr.vision.n_tokens == 0u ? pr.req.prompt_ids : pr.vision.match_ids(pr.req.prompt_ids);
        }
        if (steer_ != nullptr) pr.match_ids = steer_keyed(std::move(pr.match_ids), pr.req);
        return true;
    }

    // The seat hook carries this request's pictures (set_seat_hook), not the picture tower.
    bool hook_carries(const PendingReq& pr) const noexcept { return seat_hook_ && !pr.vision_stage.empty(); }

    // The seat hook told chat `sid`'s picture stage (empty: text); true without a hook. False with `err`: refused.
    bool seat_pictures(uint32_t sid, const std::string& stage, std::string& err) {
        if (!seat_hook_) return true;
        if (seat_hook_(static_cast<int32_t>(sid), stage, &err)) return true;
        if (err.empty()) err = "the seat hook refused the pictures of chat " + std::to_string(sid);
        return false;
    }

    // The stage the model's stepper seats a chat with: none when the seat hook carries its pictures.
    const std::string& stepper_stage(const PendingReq& pr) const noexcept {
        static const std::string kNone;
        return seat_hook_ ? kNone : pr.vision_stage;
    }

    // The ids a chat is matched by while steering is loaded: steered rows and plain rows never share a prefix.
    std::vector<int32_t> steer_keyed(std::vector<int32_t> ids, const io::StdioGenerateReq& req) const {
        steer_->key_prefix(ids, req.steer_enabled);
        return ids;
    }

    bool admit_one(PendingReq pending_req) {
        if (!prepare_ids(pending_req)) return true;
        io::StdioGenerateReq                  req       = std::move(pending_req.req);
        ::banz::core::serve::PictureRows vis_rows  = std::move(pending_req.vision);
        std::vector<int32_t>                  match_ids = std::move(pending_req.match_ids);
        const uint64_t       hint_ck   = pending_req.has_parent_checkpoint ? pending_req.parent_checkpoint_id
                                                                           : req.checkpoint_id;
        const uint64_t explicit_save_ck = (pending_req.has_parent_checkpoint && req.has_checkpoint_id &&
                                           req.checkpoint_id != 0ULL && req.checkpoint_id != pending_req.parent_checkpoint_id)
                                              ? req.checkpoint_id
                                              : 0ULL;
        int32_t  affinity   = req.slot_affinity;
        uint32_t resume_pos = 0u;
        uint32_t best_trunc = 0u;
        bool     exact_hit  = false;
        const uint32_t trunc_room = stepper_.max_prefix_truncate_room();
        const uint32_t plen       = static_cast<uint32_t>(req.prompt_ids.size());
        if (radix_checkpoints_ && hint_ck != 0ULL && trunc_room > 0u && plen >= min_checkpoint_tokens_) {
            for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
                if (sched_.slot(i).state != sched::SlotState::kFree) continue;
                if (slot_ck_[i].checkpoint_id != hint_ck) continue;
                uint32_t lcp   = 0u;
                uint32_t trunc = 0u;
                bool     exact = false;
                if (try_match_slot(i, match_ids, trunc_room, min_checkpoint_tokens_, lcp, trunc, exact)) {
                    affinity   = static_cast<int32_t>(i);
                    resume_pos = lcp;
                    best_trunc = trunc;
                    exact_hit  = exact;
                }
                break;
            }
        }
        if (resume_pos == 0u && prefix_reuse_on() && trunc_room > 0u && plen > 64u) {
            constexpr uint32_t kMinPrefixReuse = 64u;
            int32_t  best_sid   = -1;
            uint32_t best_lcp   = 0u;
            bool     best_exact = false;
            for (uint32_t i = 0u; i < sched_.max_slots(); ++i) {
                uint32_t lcp   = 0u;
                uint32_t trunc = 0u;
                bool     exact = false;
                if (!try_match_slot(i, match_ids, trunc_room, kMinPrefixReuse, lcp, trunc, exact)) continue;
                if (exact) {
                    if (!best_exact || lcp > best_lcp ||
                        (lcp == best_lcp && static_cast<int32_t>(i) == req.slot_affinity)) {
                        best_exact = true;
                        best_lcp   = lcp;
                        best_sid   = static_cast<int32_t>(i);
                        best_trunc = trunc;
                    }
                    continue;
                }
                if (best_exact) continue;
                if (lcp > best_lcp || (lcp == best_lcp && static_cast<int32_t>(i) == req.slot_affinity)) {
                    best_lcp   = lcp;
                    best_sid   = static_cast<int32_t>(i);
                    best_trunc = trunc;
                }
            }
            if (best_sid >= 0 && best_lcp >= kMinPrefixReuse) {
                affinity   = best_sid;
                resume_pos = best_lcp;
                exact_hit  = best_exact;
            }
        }
        if (resume_pos == 0u && stops_ != nullptr && !restore_stop(req, match_ids, affinity, resume_pos)) return false;
        std::string seat_err;
        const bool  from_store = resume_pos == 0u && store_ != nullptr &&
                                restore_from_store(req, keyed(match_ids, vis_rows), stepper_stage(pending_req), affinity,
                                                   resume_pos, seat_err);
        if (!seat_err.empty()) {
            wire_.put(io::format_error_jsonl(req.id, seat_err, req.is_v2_enqueue));
            return true;
        }
        if ((radix_checkpoints_ || host_ != nullptr || keep_ended_ || prefix_reuse_on()) && resume_pos == 0u && store_ == nullptr) {
            affinity = pick_cold_slot_affinity(req.slot_affinity);
        }
        uint32_t                 sid = 0u;
        const uint32_t           piece = piece_cap(req);
        const sched::AdmitStatus st = sched_.admit(req.id, plen, req.max_tokens, piece, affinity, &sid, resume_pos);
        if (hooks_ != nullptr) {
            hooks_->on_admit(AdmitCall{req.id, plen, req.max_tokens, piece, affinity, resume_pos, st, sid});
        }
        if (st != sched::AdmitStatus::kOk) {
            wire_.put(io::format_error_jsonl(req.id, "request admission rejected", req.is_v2_enqueue));
            return true;
        }
        if (steer_ != nullptr) steer_->set(sid, req.steer_enabled);  // before the chat's first row
        std::string kv_err;
        if (host_ != nullptr) host_->release(sid, resume_pos);
        if (!seat_pictures(sid, pending_req.vision_stage, kv_err) ||
            (!from_store && !stepper_.seat_chat(sid, req, stepper_stage(pending_req), kv_err)) ||
            !stepper_.kv_reserve(sid, resume_pos, kv_room(req), kv_err)) {
            clear_slot_prefix_state(sid);
            release_in_sched(sid);
            wire_.put(io::format_error_jsonl(req.id, kv_err, req.is_v2_enqueue));
            return true;
        }
        if (kv_events_ != nullptr) kv_events_->admitted(sid, resume_pos, kv_room(req));
        if (radix_checkpoints_ && slot_ck_[sid].checkpoint_id != 0ULL) {
            evict_slot_checkpoint_internal(sid, resume_pos > 0u ? "reused" : "lru");
        }
        if (from_store) {
            seat_restored(sid, match_ids, resume_pos);
        } else if (resume_pos > 0u) {
            const uint32_t dev_n        = std::max<uint32_t>(slot_device_len_[sid], static_cast<uint32_t>(slot_tokens_[sid].size()));
            const bool     truncated    = resume_pos < dev_n;
            note_cut(sid, dev_n);
            slot_resume_clear_mtp_[sid] = truncated;
            slot_tokens_[sid].resize(resume_pos);
            kv_check(KvRowEvent::kCut, sid);
            slot_needs_resume_[sid] = true;
            if (!exact_hit) {
                slot_cached_prompt_len_[sid] = 0u;
                slot_prompt_end_logits_[sid].clear();
            }
            ++prefix_reuse_hits_;
            prefix_reuse_tokens_ += resume_pos;
            std::fprintf(stderr, "[PREFIX_REUSE] slot=%u hit=%u/%u exact=%u trunc=%u total_hits=%llu\n",
                         sid, resume_pos, plen, exact_hit ? 1u : 0u, best_trunc,
                         static_cast<unsigned long long>(prefix_reuse_hits_));
        } else {
            slot_tokens_[sid].clear();
            slot_cut_floor_[sid]         = 0u;
            slot_needs_resume_[sid]      = false;
            slot_resume_clear_mtp_[sid]  = false;
            slot_cached_prompt_len_[sid] = 0u;
            slot_prompt_end_logits_[sid].clear();
            slot_device_len_[sid]        = 0u;
        }
        if (stops_ != nullptr) stops_->seat(sid, req.id, match_ids, resume_pos);
        note_ladder(sid, plen, resume_pos, turn_start_of(req));  // after the seat: the ladder keeps the stops it picked
        kv_check(KvRowEvent::kAdmit, sid);
        ActiveReq ar{};
        ar.v2_frame                    = req.is_v2_enqueue;
        ar.explicit_save_checkpoint_id = explicit_save_ck;
        ar.start                       = Clock::now();
        ar.stats.prompt_tokens         = req.prompt_ids.size();
        if (resume_pos > 0u) {
            ar.stats.cached_tokens          = resume_pos;
            ar.stats.prefix_prefill_skipped = true;
        }
        ar.stats.free_hbm_bytes = stepper_.free_hbm_bytes();
        ar.stats.free_hbm_gib   = double(ar.stats.free_hbm_bytes) / double(1ull << 30);
        ar.stats.slot_id        = int32_t(sid);
        ar.thinking             = facts_.thinking_after(req.prompt_ids);
        ar.guard                = {think_rule_, req.max_thinking_tokens, facts_.think_marks, req.prompt_ids};
        ar.vision               = std::move(vis_rows);
        ar.match_ids            = std::move(match_ids);
        ar.req                  = std::move(req);
        ar.format               = guided_draw::format_of(ar.req);
        ar.masked               = !facts_.draw && guided_draw::mask_binds(ar.req.vocab_bitmask, vocab_);
        stamp_final_softcap(ar.req, final_softcap_, logit_multiplier_);
        active_[sid]            = std::move(ar);
        if (store_ != nullptr) plan_marks(sid, resume_pos);
        if (resume_pos > 0u && spec_ != nullptr) {
            const ActiveReq& cur = active_[sid];
            spec_->observe_warm_prefix(cur.req.id, std::span<const int32_t>(cur.req.prompt_ids.data(), resume_pos));
        }
        if (exact_hit) {
            ActiveReq& cur = active_[sid];
            cur.prefill_end  = Clock::now();
            cur.prefill_done = true;
            if (cur.v2_frame) {
                wire_.put(io::format_progress_v2_jsonl(cur.req.id, plen, false));
            } else {
                wire_.put(io::format_progress_jsonl(cur.req.id, plen));
            }
            if (spec_ != nullptr) cur.tail.reset(cur.req.prompt_ids);
            if (!handle_sampled(sid, slot_prompt_end_logits_[sid])) return false;
        }
        return true;
    }

    // The most rows a piece of the chat's prompt holds: what the request asks, within the model's own piece size
    // (ModelFacts::piece_rows); 0: the scheduler's size alone.
    uint32_t piece_cap(const io::StdioGenerateReq& req) const {
        const uint32_t asked = req.prefill_budget_tokens;
        const uint32_t own   = facts_.piece_rows ? facts_.piece_rows(req.prompt_ids.size()) : 0u;
        return asked == 0u || own == 0u ? std::max(asked, own) : std::min(asked, own);
    }

    // The ids a model's prefix store keys a chat by: all of them, or those before its first picture (key_tokens).
    static std::span<const int32_t> keyed(const std::vector<int32_t>& ids, const ::banz::core::serve::PictureRows& v) {
        return std::span<const int32_t>(ids).first(std::min<size_t>(ids.size(), v.key_tokens));
    }
    std::span<const int32_t> store_ids(const ActiveReq& ar) const {
        return keyed(ar.match_ids.empty() ? ar.req.prompt_ids : ar.match_ids, ar.vision);
    }

    // The model's prefix store at admission: the seat it names (else the loop's cold pick) gets the longest saved
    // prefix of `ids` below the prompt's end, once the model took the chat there (BatchStepper::seat_chat; `err` set:
    // it did not). True with `affinity` set to that seat; `resume_pos` the tokens it holds (0: none, the seat starts
    // fresh). False: no open seat.
    bool restore_from_store(const io::StdioGenerateReq& req, std::span<const int32_t> ids, const std::string& pictures,
                            int32_t& affinity, uint32_t& resume_pos, std::string& err) {
        std::vector<uint8_t> open(sched_.max_slots(), 0u);
        for (uint32_t i = 0u; i < sched_.max_slots(); ++i) open[i] = slot_open(i) ? 1u : 0u;
        int32_t seat = store_->seat ? store_->seat(req, ids, open) : -1;
        if (seat < 0 || uint32_t(seat) >= open.size() || open[size_t(seat)] == 0u) {
            seat = pick_cold_slot_affinity(req.slot_affinity);
        }
        if (seat < 0) return false;
        const uint32_t sid   = static_cast<uint32_t>(seat);
        const uint32_t limit = static_cast<uint32_t>(std::min(ids.size(), req.prompt_ids.size() - 1u));
        clear_slot_prefix_state(sid);
        affinity = seat;
        if (!stepper_.seat_chat(sid, req, pictures, err)) {
            stepper_.seat_left(sid);
            if (err.empty()) err = "the model takes no such chat";
            return false;
        }
        resume_pos = (store_->restore && limit > 0u) ? std::min(store_->restore(sid, req, ids, limit), limit) : 0u;
        return true;
    }

    // Seat `sid` holds the first `n` tokens of `ids` from the store: the loop's view of it follows, and its first
    // piece resumes it there (resume_slot). The state cannot go back below `n`.
    void seat_restored(uint32_t sid, const std::vector<int32_t>& ids, uint32_t n) {
        slot_tokens_[sid].assign(ids.begin(), ids.begin() + std::ptrdiff_t(n));
        slot_device_len_[sid]        = n;
        slot_cut_floor_[sid]         = n;
        slot_needs_resume_[sid]      = n > 0u;
        slot_resume_clear_mtp_[sid]  = false;
        slot_cached_prompt_len_[sid] = 0u;
        slot_prompt_end_logits_[sid].clear();
        if (n == 0u) return;
        ++prefix_reuse_hits_;
        prefix_reuse_tokens_ += n;
        std::fprintf(stderr, "[PREFIX_STORE] slot=%u restored=%u/%zu total_hits=%llu\n", sid, n, ids.size(),
                     static_cast<unsigned long long>(prefix_reuse_hits_));
    }

    // The store's marks for the chat on seat `sid` past `from`; its pieces stop at the first one.
    void plan_marks(uint32_t sid, uint32_t from) {
        ActiveReq&                  ar   = active_[sid];
        const std::span<const int32_t> ids  = store_ids(ar);
        const uint32_t                 plen = static_cast<uint32_t>(ids.size());
        ar.marks.clear();
        if (store_->marks) {
            for (const uint32_t m : store_->marks(ar.req, ids, from)) {
                if (m > from && m < plen && (ar.marks.empty() || m > ar.marks.back())) ar.marks.push_back(m);
            }
        }
        sched_.set_piece_stop(sid, ar.marks.empty() ? 0u : ar.marks.front());
    }

    // After a piece of seat `sid` that read up to `done`: the store saves at a mark it reached, the pieces stop at
    // the next one.
    void save_at_marks(uint32_t sid, uint32_t done) {
        ActiveReq& ar = active_[sid];
        bool       at = false;
        while (!ar.marks.empty() && ar.marks.front() <= done) {
            at = at || ar.marks.front() == done;
            ar.marks.erase(ar.marks.begin());
        }
        sched_.set_piece_stop(sid, ar.marks.empty() ? 0u : ar.marks.front());
        if (!at || !store_->save) return;
        ::banz::core::serve::PrefixSaved saved;
        (void)store_->save(sid, ar.req, store_ids(ar), done, saved);
    }

    // The store saves the chat's prompt end once (after its first token, before the seat writes again); the done
    // frame then carries the checkpoint.
    void save_prompt(uint32_t sid) {
        ActiveReq& ar = active_[sid];
        if (!ar.prompt_save) return;
        ar.prompt_save = false;
        const std::span<const int32_t> ids = store_ids(ar);
        if (!store_->save || ids.size() < ar.req.prompt_ids.size()) return;  // a key that ends before a picture
        ::banz::core::serve::PrefixSaved saved;
        if (!store_->save(sid, ar.req, ids, static_cast<uint32_t>(ids.size()), saved)) return;
        ar.stats.checkpoint_id     = saved.checkpoint_id;
        ar.stats.checkpoint_tokens = static_cast<uint32_t>(ids.size());
        ar.stats.checkpoint_bytes  = saved.bytes;
        ar.stats.spec_compatible   = saved.spec_compatible;
    }

    // Packs ALL ready short-tail prefill slots (remaining_prefill <= short_tail_cfg_.max_tail_tokens,
    // including resumed Radix / guided-decoding slots) into ONE StepPlan up to the effective prefill
    // budget / max_batch_rows / prefill_batch_size so concurrent warm-turn tails execute in ONE
    // batched GPU step instead of serializing behind long cold prefills.
    // Returns the short-tail slots it packed (the caller that runs the plan counts them, note_packed).
    uint32_t pack_short_tail_prefills(sched::StepPlan& plan) {
        uint32_t budget = plan.effective_prefill_budget;
        if (max_batch_rows_ > 0u && plan.decodes.empty()) {
            budget = std::min<uint32_t>(budget, max_batch_rows_);
        }
        if (prefill_batch_size_ > 0u) {
            budget = std::min<uint32_t>(budget, prefill_batch_size_);
        }
        if (budget == 0u) return 0u;

        std::vector<uint32_t> short_sids;
        short_sids.reserve(plan.active_prefill_count);
        for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
            const sched::SlotInfo& s = sched_.slot(sid);
            if (s.state != sched::SlotState::kPrefill || s.cancelled || s.prefilled >= s.prompt_len) continue;
            const uint32_t rem = s.prompt_len - s.prefilled;
            if (rem <= short_tail_cfg_.max_tail_tokens) {
                short_sids.push_back(sid);
            }
        }
        if (short_sids.empty()) return 0u;

        // Prioritize resumed warm-prefix slots first, then shortest remaining tail, then slot_id.
        std::sort(short_sids.begin(), short_sids.end(), [this](uint32_t a, uint32_t b) noexcept {
            const sched::SlotInfo& sa = sched_.slot(a);
            const sched::SlotInfo& sb = sched_.slot(b);
            const bool warm_a = sa.prefilled > 0u;
            const bool warm_b = sb.prefilled > 0u;
            if (warm_a != warm_b) return warm_a;
            const uint32_t ra = sa.prompt_len - sa.prefilled;
            const uint32_t rb = sb.prompt_len - sb.prefilled;
            return ra != rb ? ra < rb : a < b;
        });

        const uint32_t                       max_slot_chunk = sched_.config().max_slot_prefill_chunk;
        std::vector<uint8_t>                 scheduled(sched_.max_slots(), 0u);
        std::vector<sched::ScheduledPrefill> packed;
        packed.reserve(plan.active_prefill_count);
        uint32_t remaining        = budget;
        uint32_t total_scheduled  = 0u;
        uint32_t packed_short_cnt = 0u;

        auto try_schedule_slot = [&](uint32_t sid, bool whole_only, bool count_short) {
            if (remaining == 0u || scheduled[sid] != 0u) return;
            const sched::SlotInfo& s = sched_.slot(sid);
            if (s.state != sched::SlotState::kPrefill || s.cancelled || s.prefilled >= s.prompt_len) return;
            const uint32_t prompt_rem = s.prompt_len - s.prefilled;
            uint32_t       slot_cap   = remaining;
            if (max_slot_chunk > 0u) slot_cap = std::min<uint32_t>(slot_cap, max_slot_chunk);
            if (s.prefill_budget_hint > 0u) slot_cap = std::min<uint32_t>(slot_cap, s.prefill_budget_hint);
            if (s.piece_stop > s.prefilled) slot_cap = std::min<uint32_t>(slot_cap, s.piece_stop - s.prefilled);
            if (slot_cap == 0u) return;
            if (whole_only && prompt_rem > slot_cap) return;
            const uint32_t chunk = std::min<uint32_t>(prompt_rem, slot_cap);
            if (chunk == 0u) return;
            const bool is_final = (s.prefilled + chunk == s.prompt_len);
            packed.push_back(sched::ScheduledPrefill{s.slot_id, s.req_id, s.prefilled, chunk, is_final, s.needs_reset});
            scheduled[sid] = 1u;
            remaining -= chunk;
            total_scheduled += chunk;
            if (count_short) ++packed_short_cnt;
        };

        // Pass 1: Pack every short-tail slot whose full uncached tail fits in this single step.
        for (const uint32_t sid : short_sids) {
            try_schedule_slot(sid, true, true);
        }
        // Pass 2: If budget remains, advance any short-tail slot larger than remaining budget.
        for (const uint32_t sid : short_sids) {
            try_schedule_slot(sid, false, true);
        }
        // Pass 3: Fill any leftover budget with existing planned prefills (preserving round-robin
        // order for long cold prefills so zero GPU rows are wasted and long prompts never starve).
        for (const sched::ScheduledPrefill& orig : plan.prefills) {
            try_schedule_slot(orig.slot_id, false, false);
        }
        for (uint32_t sid = 0u; sid < sched_.max_slots() && remaining > 0u; ++sid) {
            try_schedule_slot(sid, false, false);
        }

        if (packed.empty()) return 0u;
        plan.prefills                 = std::move(packed);
        plan.scheduled_prefill_tokens = total_scheduled;
        plan.effective_prefill_budget = budget;
        return packed_short_cnt;
    }

    // Slot `sid` goes on after its first slot_tokens_ tokens. The n-gram look back takes the prompt's own ids: slot_tokens_
    // names image positions by content (match ids below 0), which no n-gram table holds.
    bool resume(uint32_t sid, std::string& err) {
        const size_t n = slot_tokens_[sid].size(), keep = std::min(n, kTailTokens);
        const auto   tail = std::span<const int32_t>(active_[sid].req.prompt_ids).subspan(n - keep, keep);
        if (!stepper_.resume_slot(sid, tail, n, slot_resume_clear_mtp_[sid], err)) return false;
        slot_device_len_[sid]       = static_cast<uint32_t>(n);
        slot_needs_resume_[sid]     = false;
        slot_resume_clear_mtp_[sid] = false;
        kv_check(KvRowEvent::kResume, sid);
        return true;
    }

    bool reset_new_prefills(const sched::StepPlan& plan, std::string& err) {
        for (const sched::ScheduledPrefill& pf : plan.prefills) {
            if (pf.needs_reset) {
                slot_tokens_[pf.slot_id].clear();
                slot_needs_resume_[pf.slot_id]      = false;
                slot_cached_prompt_len_[pf.slot_id] = 0u;
                slot_prompt_end_logits_[pf.slot_id].clear();
                slot_device_len_[pf.slot_id]        = 0u;
                if (!stepper_.reset_slot(pf.slot_id, err)) return false;
                kv_check(KvRowEvent::kReset, pf.slot_id);
            } else if (slot_needs_resume_[pf.slot_id] && !resume(pf.slot_id, err)) {
                return false;
            }
        }
        for (const sched::ScheduledDecode& dec : plan.decodes) {
            if (slot_needs_resume_[dec.slot_id] && !resume(dec.slot_id, err)) return false;
        }
        return true;
    }

    // Drafts that fit after slot `sid`'s anchor at `position` (Loop::draft_room over the scheduler's counts).
    uint32_t draft_room(uint32_t sid, int32_t position) const {
        const sched::SlotInfo& s     = sched_.slot(sid);
        const uint64_t         left  = s.max_tokens > s.output_tokens ? s.max_tokens - s.output_tokens : 0u;
        const uint32_t         max_p = sched_.max_positions();
        const uint64_t         ahead = max_p > uint32_t(position) + 1u ? max_p - uint32_t(position) - 1u : 0u;
        const bool             past  = left > 0u && spec_ != nullptr && spec_->past_limit();
        const uint64_t         room  = past ? ahead : std::min<uint64_t>(left > 0u ? left - 1u : 0u, ahead);
        return uint32_t(std::min<uint64_t>(room, active_[sid].guard.room()));
    }

    uint32_t mtp_prefill_gate() const noexcept { return draft_prefill_gate_; }

    // Each decode slot's lane (lanes_): batches all speculative drafts into ONE DraftSource::draft_batch call.
    // Skips drafting on heavy prefill steps (>= the draft prefill gate's tokens) so decode slots piggyback
    // without adding MtpDraft/MtpCommit overhead or splitting a 2048-row prefill chunk into two launches.
    bool decode_rows(const sched::StepPlan& plan, std::vector<BatchRow>& rows, std::string& err) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_) return target_rows(plan, rows);  // route_sidecar took the whole blocks; the rest: target only
#endif
        lanes_.clear();
        const uint32_t active  = uint32_t(plan.decodes.size());
        const uint32_t pf_gate = mtp_prefill_gate();
        const bool     skip_mtp_for_prefill = (pf_gate > 0u && plan.scheduled_prefill_tokens >= pf_gate);
        std::vector<uint32_t> depths(active, 0u);
        std::vector<uint32_t> max_caps(active, 0u);
        std::vector<uint32_t> draft_caps(active, 0u);
        uint32_t              target_bucket = 0u;
        const bool            drafter_plan  = spec_ != nullptr && active > 0u && drafter_depths(plan, depths);
        if (drafter_plan) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
            if (spec_->linear_b8()) {
                // Reuse the existing eligibility, thermal, anchor and scheduled-row checks.
                const bool closed = sidecar_route::step_closed({!plan.prefills.empty(), false,
                                                                given_ != nullptr});
                for (size_t i = 0; i < depths.size(); ++i) {
                    const auto& d = plan.decodes[i];
                    if (closed || depths[i] != 8u || stepper_.max_verify_depth() < 8u) {
                        depths[i] = 0u;
                        continue;
                    }
                    const auto writer = sidecar_writer(d, depths[i]);
                    if (writer.depth != 8u || !sidecar_route::takes(writer)) depths[i] = 0u;
                }
            } else
#endif

            if (sched_.config().thermal_guard.enabled) {
                for (uint32_t& d : depths) d = sched_.guard_spec_depth(d).depth;
            }
            draft_caps = depths;
        }
        if (!drafter_plan && spec_ != nullptr && !skip_mtp_for_prefill && active > 0u) {
            std::vector<uint64_t> chat_ids(active, 0u);
            std::vector<uint32_t> slot_ids(active, 0u);
            std::vector<uint32_t> rooms(active, 0u);
            std::vector<double>   priors(active, 0.5);
            const uint32_t        max_ver = stepper_.max_verify_depth();
            const uint32_t        blk     = spec_->block_size();
            for (size_t i = 0u; i < active; ++i) {
                const sched::ScheduledDecode& d  = plan.decodes[i];
                const ActiveReq&              ar = active_[d.slot_id];
                chat_ids[i]                      = ar.req.id;
                slot_ids[i]                      = d.slot_id;
                rooms[i]                         = draft_room(d.slot_id, d.position);
                depths[i]                        = spec_->depth(active, rooms[i], ar.req.sampling);
                max_caps[i]                      = (depths[i] > 0u) ? std::min({blk, max_ver, rooms[i]}) : 0u;
                priors[i]                        = spec_->slot_conf_prior(chat_ids[i], slot_ids[i]);
            }
            if (spec_->goodput_enabled()) {
                depths = spec_->plan_depths(chat_ids, slot_ids, depths);
            } else if (active > 1u && active <= sched::kFillMaxWriters && plan.prefills.empty()) {
                // Fill already-paid decode bucket slack (e.g. B=9..11 in b=48, B=13..15 in b=64,
                // B=17..23 in b=96) up to block_size=5 without crossing into a larger bucket.
                uint32_t used_rows = active;
                for (const uint32_t k : depths) used_rows += k;
                const uint32_t tb = plan.fill_to > 0u ? plan.fill_to : spec_->decode_bucket_for(used_rows);
                target_bucket     = tb;
                if (tb > used_rows && tb <= sched::kFillMaxRows) {
                    std::vector<double> accepts(active, 0.5);
                    for (size_t i = 0u; i < active; ++i) {
                        accepts[i] = spec_->slot_accept_rate(chat_ids[i], slot_ids[i]);
                    }
                    while (used_rows < tb) {
                        const size_t pick = banz::spec::likeliest_lane(depths, accepts, max_caps);
                        if (pick >= active) break;
                        ++depths[pick];
                        ++used_rows;
                    }
                }
            }
            if (sched_.config().thermal_guard.enabled) {
                for (uint32_t& d : depths) d = sched_.guard_spec_depth(d).depth;
            }
            cap_to_plan(plan, depths, max_caps);
            if (plan.prefills.empty() && active > 1u) {
                if (target_bucket == 0u) {
                    uint32_t used_rows = active;
                    for (const uint32_t k : depths) used_rows += k;
                    target_bucket = spec_->decode_bucket_for(used_rows);
                }
                // Cap per-slot MtpDraft rows to actual verify-bucket headroom (e.g. B=24 -> <=72 rows instead of 120;
                // B=16 in b=64 -> <=48 instead of 80), shifting budget to high-confidence slots when CONF_GATE=1.
                draft_caps = drafts::plan_bucket_capped_draft_depths(depths, max_caps, priors, target_bucket,
                                                                  spec_->conf_gate_enabled());
            } else {
                draft_caps = depths;
            }
        }
        std::vector<size_t>   draft_indices;
        std::vector<DraftReq> draft_reqs;
        lanes_.reserve(active);
        draft_indices.reserve(active);
        draft_reqs.reserve(active);
        for (size_t i = 0u; i < active; ++i) {
            const sched::ScheduledDecode& d     = plan.decodes[i];
            const ActiveReq&              ar    = active_[d.slot_id];
            const uint32_t                depth = depths[i];
            SpecLane                      lane{};
            lane.slot      = d.slot_id;
            lane.position  = d.position;
            lane.anchor    = ar.pending_token;
            lane.first_row = rows.size();
            lane.chat_id   = ar.req.id;
            const bool   is_greedy = !host_draw(ar);
            const bool   full_row  = full_row_draw(ar);  // drawn from the row
            const size_t li        = lanes_.size();
            lanes_.push_back(std::move(lane));
            if (depth == 0u) {
                lanes_[li].first_row = rows.size();
                rows.push_back(
                    BatchRow{d.slot_id, d.position, ar.pending_token, full_row, is_greedy, !is_greedy && !full_row});
            } else {
                uint32_t suffix_cap = depth;
                bool     allow_tree = false;
                uint32_t tree_cap   = 0u;
                if (active == 1u && plan.prefills.empty()) {
                    const uint32_t room_i = draft_room(d.slot_id, d.position);
                    // Stay inside the already-paid decode bucket (e.g. b=6 -> <=5 drafts) so a suffix hit
                    // never triggers a b=6 -> b=8 bucket latency jump on B=1.
                    const uint32_t paid_bkt = spec_->decode_bucket_for(1u + depth);
                    const uint32_t bkt_cap  = paid_bkt > 1u ? (paid_bkt - 1u) : depth;
                    const uint32_t sroom =
                        std::min({SpecDecoder::kSuffixMaxDraft, bkt_cap, stepper_.max_verify_depth(), room_i});
                    if (sroom > suffix_cap) suffix_cap = sroom;
                    const uint32_t cfg_tree_d =
                        spec_->config().tree_max_rows > 1u ? (spec_->config().tree_max_rows - 1u) : 0u;
                    if (spec_->tree_enabled() && cfg_tree_d >= 2u && stepper_.max_verify_depth() >= 2u &&
                        room_i >= 2u) {
                        allow_tree = true;
                        tree_cap   = std::min<uint32_t>({cfg_tree_d, drafts::kMaxTreeDrafts, stepper_.max_verify_depth()});
                    }
                }
                const uint32_t plan_cap = d.rows > 0u ? d.rows - 1u : UINT32_MAX;
                suffix_cap              = std::min(suffix_cap, plan_cap);
                tree_cap                = std::min(tree_cap, plan_cap);
                allow_tree              = allow_tree && tree_cap >= 2u;
                draft_indices.push_back(li);
                DraftReq dr{};
                dr.slot            = d.slot_id;
                dr.p               = d.position;
                dr.anchor          = ar.pending_token;
                dr.depth           = depth;
                dr.shape           = to_sample_shape(ar.req.sampling);
                dr.key             = make_draw_key(ar.req.id, ar.req.sampling);
                dr.base_pos        = ar.stats.output_tokens;
                dr.chat_id         = ar.req.id;
                dr.suffix_depth    = suffix_cap;
                dr.allow_tree      = allow_tree && !full_row && !ar.format;  // a drawn chat verifies a chain
                dr.max_tree_drafts = tree_cap;
                dr.max_depth       = max_caps[i];
                dr.draft_cap       = draft_caps[i] > 0u ? draft_caps[i] : depth;
                draft_reqs.push_back(dr);
            }
        }
        if (!draft_reqs.empty() &&
            !spec_->propose_batch(lanes_, draft_indices, draft_reqs, rows, err, target_bucket)) {
            return false;
        }
        drawn_rows(draft_indices, rows);
        return true;
    }

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    // The writers route_sidecar left, each its anchor's row alone (decode_rows at depth 0): no propose, no settle.
    bool target_rows(const sched::StepPlan& plan, std::vector<BatchRow>& rows) {
        lanes_.clear();
        lanes_.reserve(plan.decodes.size());
        for (const sched::ScheduledDecode& d : plan.decodes) {
            const ActiveReq& ar = active_[d.slot_id];
            SpecLane         lane{};
            lane.slot      = d.slot_id;
            lane.position  = d.position;
            lane.anchor    = ar.pending_token;
            lane.first_row = rows.size();
            lane.chat_id   = ar.req.id;
            lanes_.push_back(std::move(lane));
            const bool is_greedy = !host_draw(ar);
            const bool full_row  = full_row_draw(ar);
            rows.push_back(BatchRow{d.slot_id, d.position, ar.pending_token, full_row, is_greedy, !is_greedy && !full_row});
        }
        return true;
    }

    // Before the split proposal loop: the writers whose whole greedy block of 8 the sidecar takes (sidecar_pick) verify
    // through SpecDecoder::verify_sidecar_batch, sidecar_chats_ chats a call, each kept row committed as a joined
    // cycle's is; they leave `plan`, and its other writers decode on the target alone (target_rows). Published rows
    // never reach step_batch, settle, rollback, a tree or the suffix index. A verify that fails publishes nothing: its
    // writers and the later groups' stay in `plan` for the target and the sidecar stops for the run (stop_sidecar).
    // False: the loop failed while committing.
    bool route_sidecar(sched::StepPlan& plan) {
        if (sidecar_down_ || !sidecar_pick(plan)) return true;
        size_t done = 0u;
        while (done < sidecar_take_.size()) {
            const size_t n       = std::min<size_t>(sidecar_chats_, sidecar_take_.size() - done);
            bool         loop_ok = true;
            std::string  why;
            if (!sidecar_group(plan, std::span<const size_t>(sidecar_take_).subspan(done, n), loop_ok, why)) {
                if (!loop_ok) return false;
                stop_sidecar(why);
                break;
            }
            done += n;
        }
        drop_taken(plan, done);
        return true;
    }

    // A failed verify (nothing published): one line, and every later step decodes all writers on the target.
    void stop_sidecar(const std::string& why) {
        sidecar_down_ = true;
        std::fprintf(stderr, "[DSPINE2] sidecar off for the rest of this run, every writer on the target: %s\n",
                     why.c_str());
    }

    // sidecar_take_: the places in plan.decodes of the writers that take a block (sidecar_route::takes); false when
    // none does. The drafter's own plan (the runner's gate) is asked once, as decode_rows asks it; else the loop's rule.
    bool sidecar_pick(const sched::StepPlan& plan) {
        sidecar_take_.clear();
        const uint32_t active = uint32_t(plan.decodes.size());
        if (active == 0u) return false;
        sidecar_depths_.assign(active, 0u);
        const bool planned = drafter_depths(plan, sidecar_depths_);  // the gate counts its target only writers here
        if (sidecar_route::step_closed({!plan.prefills.empty(), rw_ != nullptr, given_ != nullptr})) return false;
        for (size_t i = 0u; i < active; ++i) {
            const sched::ScheduledDecode& d     = plan.decodes[i];
            const uint32_t                depth = planned ? sidecar_depths_[i]
                                                          : spec_->depth(active, draft_room(d.slot_id, d.position),
                                                                         active_[d.slot_id].req.sampling);
            if (sidecar_route::takes(sidecar_writer(d, depth))) sidecar_take_.push_back(i);
        }
        return !sidecar_take_.empty();
    }

    // Writer `d` as sidecar_route::takes reads it, its depth cut by the thermal guard and the plan's rows.
    sidecar_route::Writer sidecar_writer(const sched::ScheduledDecode& d, uint32_t depth) {
        const ActiveReq& ar = active_[d.slot_id];
        if (sched_.config().thermal_guard.enabled) depth = sched_.guard_spec_depth(depth).depth;
        if (d.rows > 0u) depth = std::min(depth, d.rows - 1u);
        const int32_t         anchor = ar.pending_token;
        sidecar_route::Writer w{};
        w.depth       = depth;
        w.card_greedy = !host_draw(ar);
        w.format      = ar.format.has_value();
        w.masked      = ar.masked || ar.req.vocab_bitmask.present;
        w.penalties   = ar.req.sampling.has_penalties();
        w.temperature = ar.req.sampling.temperature;
        w.anchor      = anchor;
        w.anchor_ok   = anchor >= 0 && size_t(anchor) < vocab_ && !facts_.is_end(anchor);
        return w;
    }

    // One verify_sidecar_batch call over the writers `take` names, every result checked, then each lane's kept rows
    // committed (commit_kept): the kept drafts, then the correction or bonus. Fresh lanes every call (no field of an
    // earlier step's lane survives); the call gets copies of the fed tails, so each chat's own tail advances once, in
    // commit_kept. False with `loop_ok`: the verify or its results failed (`err`; nothing committed); false without it:
    // the loop failed while committing.
    bool sidecar_group(const sched::StepPlan& plan, std::span<const size_t> take, bool& loop_ok, std::string& err) {
        sidecar_lanes_.clear();  // value-initialized below: SpecLane need not be copyable
        sidecar_lanes_.resize(take.size());
        sidecar_tails_.resize(take.size());
        for (size_t k = 0u; k < take.size(); ++k) {
            const sched::ScheduledDecode& d    = plan.decodes[take[k]];
            const ActiveReq&              ar   = active_[d.slot_id];
            SpecLane&                     lane = sidecar_lanes_[k];
            lane.slot                          = d.slot_id;
            lane.position                      = d.position;
            lane.anchor                        = ar.pending_token;
            lane.chat_id                       = ar.req.id;
            sidecar_tails_[k]                  = ar.tail;
        }
        if (!spec_->verify_sidecar_batch(sidecar_lanes_, sidecar_tails_, sidecar_results_, err)) return false;
        if (!sidecar_results_ok(err)) return (loop_ok = false, fail_all(err));
        for (size_t k = 0u; k < take.size(); ++k) {
            SpecLane&   lane = sidecar_lanes_[k];
            const auto& o    = sidecar_results_[k].outcome;
            sidecar_route::picks(std::span<const int32_t>(o.emitted.data(), o.emitted_count), lane.accepted,
                                 sidecar_picks_);
            if (!commit_kept(lane, {}, sidecar_picks_, {}, true, false)) return (loop_ok = false, false);
        }
        return true;
    }

    // Every lane's result as commit_kept reads it: one result a lane, at most a block kept, a draft for each kept row
    // and an emitted token for each kept row and the correction or bonus. False with `err` naming the chat.
    bool sidecar_results_ok(std::string& err) const {
        if (sidecar_results_.size() != sidecar_lanes_.size()) {
            err = "verify_sidecar_batch gave " + std::to_string(sidecar_results_.size()) + " results for " +
                  std::to_string(sidecar_lanes_.size()) + " chats";
            return false;
        }
        for (size_t k = 0u; k < sidecar_lanes_.size(); ++k) {
            const SpecLane& lane = sidecar_lanes_[k];
            const auto&     o    = sidecar_results_[k].outcome;
            const size_t    kept = size_t(lane.accepted);
            if (kept <= sidecar_route::kBlock && lane.drafts.size() >= kept && size_t(o.emitted_count) > kept &&
                size_t(o.emitted_count) <= o.emitted.size()) {
                continue;
            }
            err = "chat " + std::to_string(lane.chat_id) + ": accepted " + std::to_string(kept) + " of " +
                  std::to_string(lane.drafts.size()) + " drafts with " + std::to_string(o.emitted_count) +
                  " emitted tokens";
            return false;
        }
        return true;
    }

    // The first `taken` writers route_sidecar verified leave the step's plan (sidecar_take_ is ascending).
    void drop_taken(sched::StepPlan& plan, size_t taken) const {
        size_t next = 0u, kept = 0u;
        for (size_t i = 0u; i < plan.decodes.size(); ++i) {
            if (next < taken && sidecar_take_[next] == i) {
                ++next;
                continue;
            }
            plan.decodes[kept++] = plan.decodes[i];
        }
        plan.decodes.erase(plan.decodes.begin() + std::ptrdiff_t(kept), plan.decodes.end());
    }
#endif

    // A chat drawn from full rows verifies its drafts from them, every row drawn as a row of its own.
    void drawn_rows(const std::vector<size_t>& draft_indices, std::vector<BatchRow>& rows) const {
        for (const size_t li : draft_indices) {
            const SpecLane& lane = lanes_[li];
            if (!full_row_draw(active_[lane.slot])) continue;
            const size_t end = std::min(rows.size(), lane.first_row + lane.drafts.size() + 1u);
            for (size_t r = lane.first_row; r < end; ++r) {
                rows[r].want_logits = true;
                rows[r].want_greedy = false;
                rows[r].want_topk   = false;
            }
        }
    }

    // The drafter's own depths for this step's writers (DraftSource::plan_depths), each cut to its room; false: the
    // drafter leaves the plan to the loop. A plan of another length drafts nothing this step.
    bool drafter_depths(const sched::StepPlan& plan, std::vector<uint32_t>& depths) {
        DepthAsk ask;
        ask.mixed = !plan.prefills.empty();
        ask.prompt_rows = plan.scheduled_prefill_tokens, ask.prompt_pieces = static_cast<uint32_t>(plan.prefills.size());
        for (const sched::ScheduledDecode& d : plan.decodes) {
            const ActiveReq& ar = active_[d.slot_id];
            ask.slots.push_back(d.slot_id);
            ask.chats.push_back(ar.req.id);
            ask.positions.push_back(d.position);
            ask.rooms.push_back(draft_room(d.slot_id, d.position));
            ask.greedy.push_back(host_draw(ar) ? 0u : 1u);
            ask.masked.push_back(ar.req.vocab_bitmask.present || held(ar) ? 1u : 0u);
        }
        std::vector<uint32_t> want;
        if (!spec_->drafter_plans(ask, want)) return false;
        if (want.size() != depths.size()) {
            std::fprintf(stderr, "[SPEC] drafter planned %zu depths for %zu writers: no drafts this step\n", want.size(),
                         depths.size());
            return true;
        }
        for (size_t i = 0u; i < depths.size(); ++i) depths[i] = std::min(want[i], ask.rooms[i]);
        return true;
    }

    // A plan that names a writer's rows (ScheduledDecode::rows, BANZ_CORE_SCHED=on) bounds its drafts to them.
    static void cap_to_plan(const sched::StepPlan& plan, std::vector<uint32_t>& depths, std::vector<uint32_t>& caps) {
        for (size_t i = 0u; i < depths.size() && i < plan.decodes.size(); ++i) {
            const uint32_t rows = plan.decodes[i].rows;
            if (rows == 0u) continue;
            depths[i] = std::min(depths[i], rows - 1u);
            caps[i]   = std::min(caps[i], rows - 1u);
        }
    }

    bool build_rows(const sched::StepPlan& plan, std::vector<BatchRow>& rows, std::vector<size_t>& pf_logit_idx,
                    std::string& err) {
        rows.reserve(plan.decodes.size() + plan.scheduled_prefill_tokens);
        if (!decode_rows(plan, rows, err)) return false;
        pf_logit_idx.assign(plan.prefills.size(), size_t(-1));
        for (size_t i = 0u; i < plan.prefills.size(); ++i) {
            const sched::ScheduledPrefill& pf = plan.prefills[i];
            const ActiveReq&               ar = active_[pf.slot_id];
            const bool need_full_if_want      = ::banz::core::prompt_end_wants_logits(
                host_draw(ar), prefix_reuse_on() || radix_checkpoints_);
            const uint64_t prompt_len         = static_cast<uint64_t>(ar.req.prompt_ids.size());
            constexpr uint64_t kMtpTapKeep    = static_cast<uint64_t>(drafts::kDraftTapRows);
            for (uint32_t k = 0u; k < pf.chunk_len; ++k) {
                const uint32_t off         = pf.start_offset + k;
                const bool     want        = pf.is_final_chunk && (k + 1u == pf.chunk_len);
                const bool     need_full   = want && need_full_if_want;
                const bool     need_greedy = want && !need_full;
                const bool     need_tap    = (spec_ != nullptr) && (uint64_t(off) + kMtpTapKeep >= prompt_len);
                if (want) pf_logit_idx[i] = rows.size();
                BatchRow pr{pf.slot_id, int32_t(off), ar.req.prompt_ids[off], need_full, need_greedy, false, need_tap};
                pr.embed      = ar.vision.find(off);
                pr.ladder_end  = ladder_end_of(pf.slot_id);
                pr.ladder_from = ladder_from_of(pf.slot_id);
                rows.push_back(pr);
            }
        }
        return true;
    }

    bool dispatch_batch(const sched::StepPlan& plan,
                        const std::vector<BatchRow>& rows,
                        std::vector<std::vector<float>>& logits,
                        std::vector<int32_t>& greedy_tokens,
                        std::vector<TopkRow>& topk_rows,
                        std::string& err) {
        size_t n_dec = 0u;  // the decode rows: every lane's anchor and drafts
        for (const SpecLane& l : lanes_) n_dec += 1u + l.drafts.size();
        const size_t   n_pf       = rows.size() - n_dec;
        const uint32_t eff_bucket = (n_pf == 0u && spec_ != nullptr && n_dec > plan.padded_decode_bucket)
                                        ? spec_->decode_bucket_for(static_cast<uint32_t>(n_dec))
                                        : plan.padded_decode_bucket;
        if (prefill_batch_size_ == 0u || n_pf <= size_t(prefill_batch_size_)) {
            return stepper_.step_batch_reduced(rows, eff_bucket, plan.zos.zero_overhead_sync,
                                               logits, greedy_tokens, topk_rows, err);
        }
        logits.assign(rows.size(), {});
        greedy_tokens.assign(rows.size(), -1);
        topk_rows.assign(rows.size(), TopkRow{});
        size_t pos = 0u;
        while (pos < rows.size()) {
            const size_t take = (pos == 0u) ? (n_dec + size_t(prefill_batch_size_)) : size_t(prefill_batch_size_);
            const size_t end  = std::min(rows.size(), pos + take);
            std::vector<BatchRow> chunk(rows.begin() + std::ptrdiff_t(pos), rows.begin() + std::ptrdiff_t(end));
            std::vector<std::vector<float>> chunk_logits;
            std::vector<int32_t>            chunk_greedy;
            std::vector<TopkRow>            chunk_topk;
            const uint32_t bucket = pos == 0u ? plan.padded_decode_bucket : 0u;
            const bool     zos    = pos == 0u && plan.zos.zero_overhead_sync;
            if (!stepper_.step_batch_reduced(chunk, bucket, zos, chunk_logits, chunk_greedy, chunk_topk, err)) {
                return false;
            }
            if (chunk_logits.size() != chunk.size() || chunk_greedy.size() != chunk.size() ||
                chunk_topk.size() != chunk.size()) {
                return (err = "step_batch_reduced returned mismatched output count", false);
            }
            for (size_t i = 0u; i < chunk.size(); ++i) {
                logits[pos + i]        = std::move(chunk_logits[i]);
                greedy_tokens[pos + i] = chunk_greedy[i];
                topk_rows[pos + i]     = chunk_topk[i];
            }
            pos = end;
        }
        return true;
    }

    const GivenTexts::Text* given_text(const ActiveReq& ar) const {
        return given_ != nullptr ? given_->find(ar.req.prompt_ids.size(), ar.req.max_tokens) : nullptr;
    }

    // The writers' greedy picks of this step become the words of their given texts, before the drafts are checked.
    void lay_given_texts(const std::vector<BatchRow>& rows, std::vector<int32_t>& picks) const {
        for (const SpecLane& lane : lanes_) {
            const ActiveReq&        ar   = active_[lane.slot];
            const GivenTexts::Text* text = given_text(ar);
            const size_t            n    = lane.drafts.size() + 1u;
            if (text == nullptr || lane.first_row + n > picks.size() || !rows[lane.first_row].want_greedy) continue;
            lay_over(*text, ar.stats.output_tokens, std::span<int32_t>(picks.data() + lane.first_row, n));
        }
    }

    bool apply_decode_outputs(const std::vector<BatchRow>& rows,
                              const std::vector<std::vector<float>>& logits,
                              const std::vector<int32_t>& greedy_tokens,
                              const std::vector<TopkRow>& topk_rows) {
        std::vector<std::pair<const SpecLane*, const FedTail*>> to_settle;
        to_settle.reserve(lanes_.size());
        for (SpecLane& lane : lanes_) {
            if (!apply_lane(lane, rows, logits, greedy_tokens, topk_rows, to_settle)) return false;
        }
        if (!to_settle.empty() && spec_ != nullptr) {
            std::string err;
            if (!spec_->settle_batch(to_settle, err)) return fail_all(err);
        }
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (spec_ && spec_->linear_b8()) {
            std::string err;
            for (const auto& lane : lanes_) {
                if (!live(lane.slot, lane.chat_id)) continue;
                if (!spec_->publish_linear(lane.slot, lane.chat_id, lane.position, slot_tokens_[lane.slot], err))
                    return fail_all(err);
            }
        }
#endif
        return true;
    }

    // True while slot `sid` still serves request `id` (handle_sampled frees it on stop, length or cancel).
    bool live(uint32_t sid, uint64_t id) const {
        return sched_.slot(sid).state != sched::SlotState::kFree && active_[sid].req.id == id;
    }

    // Hook 3: a decode step wrote the anchor and every draft row from lane.position on (a tree: one row a node, so
    // 1 + drafts rows as for a chain); the rows past the kept ones stay in the window rings.
    void kv_note_verify(const SpecLane& lane) {
        if (kv_events_ == nullptr) return;
        const uint32_t sid     = lane.slot;
        const uint32_t fed_end = static_cast<uint32_t>(lane.position) + 1u + static_cast<uint32_t>(lane.drafts.size());
        kv_events_->fed(KvRowEvent::kVerify, sid, slot_device_len_[sid], fed_end, kv_view(sid));
    }

    // One decode slot's rows: the anchor's pick alone, or a verify's kept drafts and the target's next pick, each a
    // committed position; surviving speculative lanes are queued in `to_settle` for one batched settle_batch call.
    bool apply_lane(SpecLane& lane, const std::vector<BatchRow>& rows,
                    const std::vector<std::vector<float>>& logits,
                    const std::vector<int32_t>& greedy_tokens,
                    const std::vector<TopkRow>& topk_rows,
                    std::vector<std::pair<const SpecLane*, const FedTail*>>& to_settle) {
        const uint32_t sid = lane.slot;
        const uint64_t id  = active_[sid].req.id;
        std::string    err;
        const bool use_greedy = lane.first_row < rows.size() && rows[lane.first_row].want_greedy;
        const bool use_topk   = lane.first_row < rows.size() && rows[lane.first_row].want_topk;
        const bool drawn = !use_greedy && !use_topk && full_row_draw(active_[sid]);
        if (lane.drafts.empty() && drawn) {
            if (const auto k = card_pick(rows, lane.first_row)) lane.sampled_picks = {*k};
        } else if (drawn) {
            accept_drawn(lane, rows, logits);
        } else if (!lane.drafts.empty()) {
            const bool ok = use_greedy
                                ? spec_->accept_greedy(lane, greedy_tokens, err)
                                : (use_topk
                                       ? spec_->accept_sampled_topk(lane, topk_rows, active_[sid].req.sampling,
                                                                    make_draw_key(id, active_[sid].req.sampling),
                                                                    active_[sid].stats.output_tokens, err)
                                       : spec_->accept_sampled(lane, logits, active_[sid].req.sampling,
                                                               make_draw_key(id, active_[sid].req.sampling),
                                                               active_[sid].stats.output_tokens, err));
            if (!ok) return lane.non_finite ? fail_chat(sid, err) : fail_all(err);
        }
        if (active_[sid].format && active_[sid].thinking) {
            lane.accepted = guided_draw::keep_while_thinking(facts_, lane.drafts, lane.accepted);
        }
        if (!commit_kept(lane, logits, greedy_tokens, topk_rows, use_greedy, use_topk)) return false;
        if (!lane.drafts.empty() && live(sid, id)) to_settle.push_back({&lane, &active_[sid].tail});
        return true;
    }

    // The lane's kept rows (its anchor and accepted drafts), each a committed position, and each row's pick to the
    // chat, which may end on the way (an end token, its budget, a cancel).
    bool commit_kept(SpecLane& lane, const std::vector<std::vector<float>>& logits,
                     const std::vector<int32_t>& greedy_tokens, const std::vector<TopkRow>& topk_rows, bool use_greedy,
                     bool use_topk) {
        const uint32_t sid = lane.slot;
        const uint64_t id  = active_[sid].req.id;
        note_drafts(active_[sid], lane);
        for (uint32_t i = 0; i <= lane.accepted; ++i) {
            const bool     is_tree = lane.tree.branched();
            const uint32_t row_off = (is_tree && i < lane.win_nodes.size()) ? lane.win_nodes[i] : i;
            const int32_t  tok     = (i == 0u)
                                         ? lane.anchor
                                         : (is_tree ? lane.accepted_tokens[i - 1u] : lane.drafts[i - 1u]);
            sched_.commit_decode(sid);
            if (hooks_ != nullptr) hooks_->on_decode(sid);
            slot_tokens_[sid].push_back(tok);
            slot_device_len_[sid] = static_cast<uint32_t>(slot_tokens_[sid].size());
            kv_note_verify(lane);
            if (spec_ != nullptr) active_[sid].tail.push(tok);
            active_[sid].guard.follows(lane.accepted - i);
            bool ok = false;
            if (use_greedy) {
                ok = handle_sampled_greedy(sid, greedy_tokens[lane.first_row + row_off]);
            } else if (!lane.sampled_picks.empty()) {
                ok = handle_sampled_pick(sid, lane.sampled_picks[i]);
            } else if (use_topk) {
                ok = handle_sampled_topk(sid, topk_rows[lane.first_row + row_off]);
            } else {
                ok = handle_sampled(sid, logits[lane.first_row + row_off],
                                    stepper_.logit_scale(lane.first_row + row_off));
            }
            if (!ok) return false;
            if (!live(sid, id)) return true;
        }
        return true;
    }

    // Steps the loop runs after the card call(s), the same for every step kind.
    bool end_tick(const sched::StepPlan& plan) {
        if (stops_ != nullptr && !stops_after_step(plan)) return false;
        if (rw_ != nullptr) rw_->after(plan);
        for (uint32_t sid = 0u; host_ != nullptr && sid < sched_.max_slots(); ++sid) {
            if (sched_.slot(sid).state != sched::SlotState::kFree) save_chat(sid, false);
        }
        emit_queued_heartbeats(false);
        ++steps_;
        return true;
    }

    // The lone writer's joined cycle (BatchStepper::joined_cycle) in place of the step's draft, verify and settle:
    // one chat writes, no prompt piece rides, it takes the card's greedy token and its drafter planned a block for it.
    // `ran` false: the step takes the two call form (no cycle asked, or the card declined). False: the loop failed.
    bool joined_step(const sched::StepPlan& plan, bool& ran) {
        ran = false;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_ || (spec_ && spec_->linear_b8())) return true;  // no built-in joined cycle
#endif
        if (spec_ == nullptr || given_ != nullptr || !stepper_.offers_joined() || plan.decodes.size() != 1u || !plan.prefills.empty()) {
            return true;
        }
        const sched::ScheduledDecode& d  = plan.decodes[0];
        const ActiveReq&              ar = active_[d.slot_id];
        std::vector<uint32_t>         depth(1u, 0u);
        const bool                    draws = facts_.draws_on_host(ar.req);
        if (ar.format || ar.masked || (draws && !facts_.draw) || !drafter_depths(plan, depth) || depth[0] == 0u) return true;
        const sched::SlotInfo&         s    = sched_.slot(d.slot_id);
        const uint32_t                 left = s.max_tokens > s.output_tokens ? s.max_tokens - s.output_tokens : 0u;
        ::banz::core::serve::JoinedAsk ask{d.slot_id, uint32_t(d.position), ar.pending_token, depth[0] + 1u, left};
        if (draws) {
            ask.req  = &ar.req;
            ask.step = ar.stats.output_tokens;
            ask.held = slot_tokens_[d.slot_id];
        }
        ::banz::core::serve::JoinedOut out;
        std::string                    err;
        const auto                     t0 = Clock::now();
        if (!stepper_.joined_cycle(ask, out, err)) {
            if (!stepper_.last_step_refused()) return fail_all(err);
            return fail_step({BatchRow{d.slot_id, d.position, ar.pending_token}}, err);
        }
        if (out.declined) return true;
        spec_->observe_step_time(1u, static_cast<uint32_t>(out.drafts.size()), elapsed_ms(t0, Clock::now()));
        ran = true;
        SpecLane lane{};
        lane.slot     = d.slot_id;
        lane.position = d.position;
        lane.anchor   = ar.pending_token;
        lane.chat_id  = ar.req.id;
        lane.drafts   = std::move(out.drafts);
        lane.accepted = out.accepted;
        spec_->note_joined(lane);
        if (draws) {
            for (const ::banz::core::serve::Drawn& k : out.picks) lane.sampled_picks.push_back(as_pick(k));
            return commit_kept(lane, {}, {}, {}, false, false);
        }
        std::vector<int32_t> picks(lane.drafts.begin(), lane.drafts.begin() + std::ptrdiff_t(lane.accepted));
        picks.push_back(out.next);
        return commit_kept(lane, {}, picks, {}, true, false);
    }

    bool apply_prefill_outputs(const sched::StepPlan& plan,
                               const std::vector<BatchRow>& rows,
                               const std::vector<std::vector<float>>& logits,
                               const std::vector<int32_t>& greedy_tokens,
                               const std::vector<size_t>& pf_logit_idx) {
        for (size_t i = 0u; i < plan.prefills.size(); ++i) {
            const sched::ScheduledPrefill& pf = plan.prefills[i];
            sched_.commit_prefill(pf.slot_id, pf.chunk_len);
            if (hooks_ != nullptr) hooks_->on_piece(pf.slot_id, pf.chunk_len);
            ActiveReq&   ar   = active_[pf.slot_id];
            const size_t done = size_t(pf.start_offset + pf.chunk_len);
            if (slot_tokens_[pf.slot_id].size() == pf.start_offset) {
                const auto& ids_src = ar.match_ids.empty() ? ar.req.prompt_ids : ar.match_ids;
                slot_tokens_[pf.slot_id].insert(
                    slot_tokens_[pf.slot_id].end(),
                    ids_src.begin() + std::ptrdiff_t(pf.start_offset),
                    ids_src.begin() + std::ptrdiff_t(done));
            }
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
            if (spec_ && spec_->linear_b8() && pf.chunk_len && pf.is_final_chunk) {
                std::string err;
                if (slot_tokens_[pf.slot_id].size() != done) return fail_all("linear prefill history mismatch");
                if (!spec_->publish_linear(pf.slot_id, ar.req.id, 0u, slot_tokens_[pf.slot_id], err))
                    return fail_all(err);
            }
#endif
            slot_device_len_[pf.slot_id] = static_cast<uint32_t>(done);
            if (kv_events_ != nullptr) {
                const auto end = static_cast<uint32_t>(done);
                kv_events_->fed(KvRowEvent::kPrefill, pf.slot_id, end, end, kv_view(pf.slot_id));
            }
            if (spec_ != nullptr && pf.chunk_len > 0u) {
                spec_->observe_chat(ar.req.id,
                                    std::span<const int32_t>(ar.req.prompt_ids.data() + pf.start_offset, pf.chunk_len));
            }
            if (store_ != nullptr && !pf.is_final_chunk) save_at_marks(pf.slot_id, static_cast<uint32_t>(done));
            if (ar.v2_frame) {
                wire_.put(io::format_progress_v2_jsonl(ar.req.id, done, false));
            } else {
                wire_.put(io::format_progress_jsonl(ar.req.id, done));
            }
            if (pf.is_final_chunk) {
                ar.prefill_end  = Clock::now();
                ar.prefill_done = true;
                slot_cached_prompt_len_[pf.slot_id] = static_cast<uint32_t>(ar.req.prompt_ids.size());
                const size_t ridx = pf_logit_idx[i];
                const uint64_t id = ar.req.id;
                if (spec_ != nullptr) ar.tail.reset(ar.req.prompt_ids);
                ar.prompt_save = store_ != nullptr;
                if (ridx < rows.size() && rows[ridx].want_greedy) {
                    slot_prompt_end_logits_[pf.slot_id].clear();
                    if (!handle_sampled_greedy(pf.slot_id, greedy_tokens[ridx])) return false;
                } else if (const auto k = card_pick(rows, ridx)) {
                    slot_prompt_end_logits_[pf.slot_id].clear();
                    if (!handle_sampled_pick(pf.slot_id, *k)) return false;
                } else {
                    ::banz::core::log_last_row(ar.req.id, ar.req.prompt_ids.size(), logits[ridx]);
                    slot_prompt_end_logits_[pf.slot_id] = logits[ridx];
                    if (!handle_sampled(pf.slot_id, logits[ridx])) return false;
                }
                if (store_ != nullptr && live(pf.slot_id, id)) save_prompt(pf.slot_id);
            }
        }
        return true;
    }

    // The token the chat sends for its pick: a chat with a format never ends inside its thinking (it closes it), the think
    // guard is told of the token as it will be sent and may write the close in its place, and the format moves on with
    // what is sent. A given text is sent as it stands.
    void settle_pick(ActiveReq& ar, Pick& k, bool given) const {
        if (ar.format) k.token = guided_draw::close_not_end(facts_, ar.thinking, k.token);
        if (!given && ar.guard.on()) {
            const int32_t tok = ar.guard.pick(k.token, facts_.is_end(k.token), ar.req.id);
            if (tok != k.token) k = Pick{tok, 1.0, 0.0};
        }
        if (ar.format && !ar.thinking) (void)guide_->keep(*ar.format, k.token);
    }

    bool handle_pick(uint32_t sid, Pick k) {
        ActiveReq&    ar  = active_[sid];
        const int32_t pos = sched_.slot(sid).last_pos;
        if (k.token < 0) return fail_chat(sid, "non-finite logits at position " + std::to_string(pos));
        const GivenTexts::Text* text = given_text(ar);  // the prompt's end may be drawn from the whole row
        if (text != nullptr) lay_over(*text, ar.stats.output_tokens, std::span<int32_t>(&k.token, 1u));
        settle_pick(ar, k, text != nullptr);
        const bool end = facts_.is_end(k.token);
        if (spec_ != nullptr && !end) spec_->observe_token(ar.req.id, k.token);
        record_token_timing(ar.stats, ar.start);
        const bool was = facts_.step_thinking(k.token, ar.thinking);
        const sched::FinishKind fk = sched_.record_token(sid, end);
        if (hooks_ != nullptr) hooks_->on_token(sid, end, fk);
        if (fk == sched::FinishKind::kStop || fk == sched::FinishKind::kLength) {
            if (text != nullptr) {
                say_given_end(ar.req.prompt_ids.size(), ar.req.max_tokens, ar.stats.output_tokens, ar.verifies, ar.kept_rows);
            }
            save_slot_checkpoint_on_done(sid, ar);
            if (store_ != nullptr) save_prompt(sid);
            const char* why = fk == sched::FinishKind::kStop ? "stop" : "length";
            if (facts_.token_frame_before_done) {
                wire_.put(io::format_token_jsonl(ar.req.id, k.token, "", was, k.prob, k.logprob, false, ar.v2_frame));
                wire_.put(io::format_terminal_jsonl(ar.req.id, std::nullopt, ar.thinking, why, ar.stats, "",
                                                    ar.v2_frame));
            } else if (fk == sched::FinishKind::kStop) {
                wire_.put(io::format_terminal_jsonl(ar.req.id, std::nullopt, was, why, ar.stats, "", ar.v2_frame));
            } else {
                wire_.put(io::format_terminal_jsonl(ar.req.id, k.token, was, why, ar.stats, "", ar.v2_frame));
            }
            release_slot(sid, true);
            return true;
        }
        wire_.put_token(io::format_token_jsonl(ar.req.id, k.token, "", was, k.prob, k.logprob, false, ar.v2_frame));
        ar.pending_token = k.token;
        return true;
    }

    bool handle_sampled_greedy(uint32_t sid, int32_t tok) {
        ActiveReq& ar = active_[sid];
        if (inbox_.cancelled(ar.req.id)) {
            emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
            inbox_.clear_cancel(ar.req.id);
            drop_cancelled(sid);
            release_slot(sid, false);
            return true;
        }
        return handle_pick(sid, tok < 0 ? Pick{} : Pick{tok, 1.0, 0.0});
    }

    bool handle_sampled_pick(uint32_t sid, const Pick& k) {
        ActiveReq& ar = active_[sid];
        if (inbox_.cancelled(ar.req.id)) {
            emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
            inbox_.clear_cancel(ar.req.id);
            drop_cancelled(sid);
            release_slot(sid, false);
            return true;
        }
        return handle_pick(sid, k);
    }

    // `scale`: the row's logit scale as the stepper handed it (a prompt end row: 1).
    bool handle_sampled(uint32_t sid, const std::vector<float>& logits, float scale = 1.0f) {
        ActiveReq& ar = active_[sid];
        if (inbox_.cancelled(ar.req.id)) {
            emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
            inbox_.clear_cancel(ar.req.id);
            drop_cancelled(sid);
            release_slot(sid, false);
            return true;
        }
        if (held(ar)) return handle_pick(sid, held_draw(ar, *ar.format, logits, slot_tokens_[sid], 0u, scale));
        if (facts_.draw) return handle_pick(sid, model_draw(sid, logits, scale));
        return handle_pick(sid, own_draw(ar, logits, ar.stats.output_tokens, scale));
    }

    // The loop's draw for a chat without a format: over the tokens its request's mask lets through, if it has one.
    static Pick own_draw(const ActiveReq& ar, const std::vector<float>& row, uint64_t step, float scale) {
        if (!ar.masked) return loop_draw(ar.req, row, step, scale);
        const std::vector<float> left = guided_draw::masked_row(ar.req.vocab_bitmask, row);
        if (ar.req.sampling.temperature > 1e-6f) return loop_draw(ar.req, left, step, scale);
        const int32_t tok = guided_draw::best_of(left);
        return tok < 0 ? Pick{} : Pick{tok, 1.0, 0.0};
    }

    // The loop's own draw of step `step` from one row.
    static Pick loop_draw(const io::StdioGenerateReq& req, const std::vector<float>& row, uint64_t step, float scale) {
        if (scale == 1.0f) return sample(row, req.sampling, step);
        std::vector<float> scaled(row);
        for (float& v : scaled) v *= scale;
        return sample(scaled, req.sampling, step);
    }

    // The draw `ahead` tokens after the chat's last one, from one row, held to the answer format at `format`; `tokens`
    // the tokens the chat holds there.
    Pick held_draw(ActiveReq& ar, const ::banz::core::guided::ChatFormat& format, const std::vector<float>& row,
                   std::span<const int32_t> tokens, uint32_t ahead, float scale) {
        if (row.size() != guide_->vocab()) return Pick{};
        const uint64_t step      = ar.stats.output_tokens + ahead;
        const bool     penalties = facts_.draw && ar.req.sampling.has_penalties();
        if (!(ar.req.sampling.temperature > 1e-6f) && !penalties) {
            const int32_t tok = guided_draw::greedy_token(*guide_, format, row);
            return tok < 0 ? Pick{} : Pick{tok, 1.0, 0.0};
        }
        if (!facts_.draw) return loop_draw(ar.req, guided_draw::held_row(*guide_, format, row), step, scale);
        ar.req.vocab_bitmask = guided_draw::as_request_mask(*guide_, format);
        const ::banz::core::serve::Drawn d = facts_.draw(ar.req, row, tokens, step, scale);
        return d.token < 0 ? Pick{} : Pick{d.token, d.prob, d.logprob};
    }

    static Pick as_pick(const ::banz::core::serve::Drawn& d) {
        return d.token < 0 ? Pick{} : Pick{d.token, d.prob, d.logprob};
    }
    // The card's own draw of step row `row` (RowAsk::drawn); none: the loop draws from its logits.
    static std::optional<Pick> card_pick(const std::vector<BatchRow>& rows, size_t row) {
        if (row >= rows.size() || rows[row].ask == nullptr || !rows[row].ask->drawn) return std::nullopt;
        return as_pick(*rows[row].ask->drawn);
    }
    // Every row a chat's own settings draw goes to the card with what the draw needs (RowAsk). A chat with an answer
    // format draws on the loop: its mask moves with every token.
    void ask_rows(std::vector<BatchRow>& rows, const std::vector<size_t>& prompt_ends) {
        asks_.clear();
        if (!facts_.draw) return;
        const auto ask = [this, &rows](size_t row, uint64_t ahead) {
            const ActiveReq& ar = active_[rows[row].slot_id];
            if (!rows[row].want_logits || ar.format || !facts_.draws_on_host(ar.req)) return;
            asks_.push_back({&ar.req, ar.stats.output_tokens + ahead, std::nullopt});
            rows[row].ask = &asks_.back();
        };
        for (const SpecLane& l : lanes_) {
            for (size_t i = 0u; i <= l.drafts.size(); ++i) ask(l.first_row + i, i);
        }
        for (const size_t row : prompt_ends) {
            if (row < rows.size()) ask(row, 0u);
        }
    }

    // A verify of a chat the model draws, as the model's own sampled verify: row i is drawn with the chat's tokens,
    // its anchor and the drafts kept before row i (the penalties), step = tokens sent + i, and the row's scale.
    void accept_drawn(SpecLane& lane, const std::vector<BatchRow>& rows, const std::vector<std::vector<float>>& logits) {
        ActiveReq&           ar     = active_[lane.slot];
        auto                 format = held(ar) ? ar.format : std::nullopt;  // moves over the kept drafts, a copy
        std::vector<int32_t> tokens = slot_tokens_[lane.slot];
        tokens.push_back(lane.anchor);
        const auto draw_row = [&](uint32_t i) -> Pick {
            if (i > 0u) tokens.push_back(lane.drafts[i - 1u]);
            const size_t row = lane.first_row + i;
            if (row >= logits.size()) return Pick{};
            if (const auto k = card_pick(rows, row)) return *k;
            if (format) {
                if (i > 0u) (void)guide_->keep(*format, lane.drafts[i - 1u]);
                return held_draw(ar, *format, logits[row], tokens, i, stepper_.logit_scale(row));
            }
            if (ar.masked) return own_draw(ar, logits[row], ar.stats.output_tokens + i, stepper_.logit_scale(row));
            const ::banz::core::serve::Drawn d =
                facts_.draw(ar.req, logits[row], tokens, ar.stats.output_tokens + i, stepper_.logit_scale(row));
            return d.token < 0 ? Pick{} : Pick{d.token, d.prob, d.logprob};
        };
        spec_->accept_drawn(lane, draw_row, [this](int32_t tok) { return facts_.is_end(tok); });
    }

    // The model's draw (ModelFacts::draw) of the chat on seat `sid` from one row: its step is the tokens it sent.
    Pick model_draw(uint32_t sid, const std::vector<float>& logits, float scale) const {
        const ActiveReq&                 ar = active_[sid];
        const ::banz::core::serve::Drawn d =
            facts_.draw(ar.req, logits, slot_tokens_[sid], ar.stats.output_tokens, scale);
        return d.token < 0 ? Pick{} : Pick{d.token, d.prob, d.logprob};
    }

    bool handle_sampled_topk(uint32_t sid, const TopkRow& tr) {
        ActiveReq& ar = active_[sid];
        if (inbox_.cancelled(ar.req.id)) {
            emit_cancel(ar.req.id, ar.v2_frame, ar.thinking, ar.stats);
            inbox_.clear_cancel(ar.req.id);
            drop_cancelled(sid);
            release_slot(sid, false);
            return true;
        }
        const Pick k = sample_from_topk(tr, ar.req.sampling, ar.stats.output_tokens);
        return handle_pick(sid, k);
    }

    void release_slot(uint32_t sid, bool count_done) {
        if (spec_ != nullptr && active_[sid].req.id != 0u) spec_->forget_chat(active_[sid].req.id);
        if (count_done && on_timing_) {
            const ActiveReq& ar  = active_[sid];
            const auto       now = Clock::now();
            const double     pms = ar.prefill_done ? elapsed_ms(ar.start, ar.prefill_end) : elapsed_ms(ar.start, now);
            const double     dms = ar.prefill_done ? elapsed_ms(ar.prefill_end, now) : 0.0;
            on_timing_(RequestTiming{ar.req.id, pms, dms, ar.stats.step_ms});
        }
        active_[sid] = ActiveReq{};
        release_in_sched(sid);
        trim_kv(sid);
        if (count_done) {
            ++completed_;
            if (on_complete_) on_complete_();
        }
    }

    void emit_queued_heartbeats(bool force) {
        bool has_waiting_prefill = false;
        if (pending_.empty() && restoring_.empty()) {
            for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
                const sched::SlotInfo& sl = sched_.slot(sid);
                if (sl.state == sched::SlotState::kPrefill && !sl.cancelled && active_[sid].v2_frame) {
                    has_waiting_prefill = true;
                    break;
                }
            }
            if (!has_waiting_prefill) return;
        }
        const auto now = Clock::now();
        const auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_hb_).count();
        if (!force && ms < static_cast<int64_t>(hb_interval_ms_)) return;
        last_hb_ = now;
        for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
            const sched::SlotInfo& sl = sched_.slot(sid);
            if (sl.state != sched::SlotState::kPrefill || sl.cancelled || !active_[sid].v2_frame) continue;
            bool ran_this_tick = false;
            for (const sched::ScheduledPrefill& pf : last_plan_.prefills) {
                if (pf.slot_id == sid) { ran_this_tick = true; break; }
            }
            if (!ran_this_tick) {
                wire_.put(io::format_progress_v2_jsonl(active_[sid].req.id, sl.prefilled, true));
            }
        }
        for (const PendingReq& pr : pending_) {
            if (pr.req.is_v2_enqueue) wire_.put(io::format_progress_v2_jsonl(pr.req.id, 0u, true));
        }
        for (const Restoring& at : restoring_) {
            const io::StdioGenerateReq& req = at.pending.req;
            if (req.is_v2_enqueue && !at.cancelled) wire_.put(io::format_progress_v2_jsonl(req.id, 0u, true));
        }
    }

    // Slot `sid` ends on a failed step: its prefix checkpoint is dropped (noted in `evicted_ids`), its state cleared,
    // and its chat, if any, gets the error frame `msg`.
    void fail_slot(uint32_t sid, const std::string& msg, std::vector<uint64_t>& evicted_ids) {
        if (radix_checkpoints_ && slot_ck_[sid].checkpoint_id != 0ULL) {
            evicted_ids.push_back(slot_ck_[sid].checkpoint_id);
            evicted_ck_tombstones_.insert(slot_ck_[sid].checkpoint_id);
        }
        clear_slot_prefix_state(sid);
        if (sched_.slot(sid).state == sched::SlotState::kFree) return;
        wire_.put(io::format_error_jsonl(active_[sid].req.id, msg, active_[sid].v2_frame));
        release_slot(sid, false);
    }

    void announce_evicted(const std::vector<uint64_t>& evicted_ids) {
        if (evicted_ids.empty()) return;
        const std::string frame = io::format_checkpoint_evicted_jsonl(evicted_ids, "error");
        if (!frame.empty()) wire_.put(frame);
    }

    // A step some rank refused twice (banz/core/step_rerun.hpp): the crew is healthy, so only the chats with a row in
    // that step end; chats waiting in the queue or restoring stay, and the loop goes on.
    bool fail_step(const std::vector<BatchRow>& rows, const std::string& err) {
        const std::string     msg = "the 1214 runner's step was refused twice: " + err;
        std::vector<uint64_t> evicted_ids;
        std::vector<bool>     in_step(sched_.max_slots(), false);
        for (const BatchRow& r : rows) {
            if (r.slot_id < in_step.size()) in_step[r.slot_id] = true;
        }
        for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) {
            if (in_step[sid]) fail_slot(sid, msg, evicted_ids);
        }
        announce_evicted(evicted_ids);
        return true;
    }

    // The step rerun counts that moved since the last step, as one step_rerun frame (the server adds them up for
    // /health).
    void emit_step_reruns() {
        const banz::core::rerun::Counts now = stepper_.step_rerun_counts();
        if (now.reruns == reruns_seen_.reruns && now.refused_twice == reruns_seen_.refused_twice) return;
        wire_.put("{\"event\":\"step_rerun\",\"reruns\":" + std::to_string(now.reruns - reruns_seen_.reruns) +
                  ",\"refused_twice\":" + std::to_string(now.refused_twice - reruns_seen_.refused_twice) + "}");
        reruns_seen_ = now;
    }

    // A row of slot `sid`'s chat had no finite value (its draw or its verify): only that chat ends, with an error frame
    // that says so; the card is healthy, so every other chat and the loop go on. A failed card is fail_all's.
    bool fail_chat(uint32_t sid, const std::string& err) {
        std::vector<uint64_t> evicted_ids;
        fail_slot(sid, err + ": this chat ends, the others go on", evicted_ids);
        announce_evicted(evicted_ids);
        return true;
    }

    bool fail_all(const std::string& err) {
        const std::string msg = "the 1214 runner's step failed: " + err;
        std::vector<uint64_t> evicted_ids;
        for (uint32_t sid = 0u; sid < sched_.max_slots(); ++sid) fail_slot(sid, msg, evicted_ids);
        announce_evicted(evicted_ids);
        while (!pending_.empty()) {
            wire_.put(io::format_error_jsonl(pending_.front().req.id, msg, pending_.front().req.is_v2_enqueue));
            (void)leave_queue(0u);
        }
        for (const Restoring& at : restoring_) {
            const io::StdioGenerateReq& req = at.pending.req;
            if (!at.cancelled) wire_.put(io::format_error_jsonl(req.id, msg, req.is_v2_enqueue));
        }
        restoring_.clear();
        return false;
    }

    BatchStepper&                     stepper_;
    Wire&                             wire_;
    Inbox&                            inbox_;
    size_t                            vocab_;
    sched::BatchScheduler             sched_;
    std::vector<ActiveReq>            active_;
    std::vector<std::vector<int32_t>> slot_tokens_;
    std::vector<bool>                 slot_needs_resume_;
    std::vector<uint32_t>             slot_cut_floor_;  // the fewest tokens the slot's window rings can go on from
    std::vector<int32_t>              slot_ladder_end_;  // BANZ_PROMPT_LADDER: the slot's prompt ladder end (note_ladder)
    std::vector<int32_t>              slot_ladder_from_;  // BANZ_CORE_LADDER_LAYERS: its start before alignment (0: off)
    std::vector<uint32_t>             slot_turn_keep_;  // value 3: its last message's kept start (0: none)
    uint32_t                          ladder_layers_ = ladder_layers_from_env();  // BANZ_CORE_LADDER_LAYERS value
    bool                              short_first_   = short_first::on_of(std::getenv("BANZ_CORE_SHORT_FIRST"));
    bool                              seats_by_read_ = seat_order::on_of(std::getenv("BANZ_CORE_SEATS_BY_READ"));
    bool                              seat_order_said_ = false;
    std::vector<bool>                 slot_resume_clear_mtp_;
    std::vector<uint32_t>             slot_cached_prompt_len_;
    std::vector<std::vector<float>>   slot_prompt_end_logits_;
    std::vector<uint32_t>             slot_device_len_;
    std::vector<SlotCheckpoint>       slot_ck_;
    std::vector<uint64_t>             slot_idle_seq_;  // when each slot last went idle (trim_kv), older first out
    uint64_t                          idle_seq_              = 0ULL;
    KvHostStore*                      host_                  = stepper_.kv_host();  // nullptr: no host RAM tier
    ::banz::core::serve::PrefixStoreOps* store_              = stepper_.prefix_store();  // nullptr: no model store
    ::banz::core::steer::Chats*          steer_              = stepper_.steering();      // nullptr: steering is off
    std::vector<bool>                 slot_restoring_        = std::vector<bool>(sched_.max_slots(), false);
    std::vector<Restoring>            restoring_;
    bool                              radix_checkpoints_     = false;
    uint32_t                          min_checkpoint_tokens_ = 2u;
    uint64_t                          next_checkpoint_id_    = 1ULL;
    uint64_t                          ck_lru_seq_            = 0ULL;
    io::BoundedCancelSet              evicted_ck_tombstones_{8192u};
    uint64_t                          prefix_reuse_hits_   = 0u;
    uint64_t                          prefix_reuse_tokens_ = 0u;
    std::deque<PendingReq>            pending_;
    sched::StepPlan                  last_plan_{};
    Clock::time_point                last_hb_{};
    uint32_t                         hb_interval_ms_     = 2000u;
    uint32_t                         prefill_batch_size_ = 0u;
    uint32_t                         max_batch_rows_     = 0u;
    ShortTailBatchConfig             short_tail_cfg_     = ShortTailBatchConfig::from_env();
    uint64_t                         short_tail_coalesced_steps_ = 0u;
    uint64_t                         short_tail_coalesced_slots_ = 0u;
    uint64_t                         steps_          = 0u;
    banz::core::rerun::Counts        reruns_seen_{};  // the step rerun counts the last step_rerun frame covered
    uint64_t                         completed_      = 0u;
    std::function<void()>                         on_complete_;
    ::banz::core::serve::ModelFacts facts_{};
    std::shared_ptr<::banz::core::guided::Guide> guide_;  // BANZ_CORE_GUIDED
    std::shared_ptr<const GivenTexts>            given_;  // BANZ_CORE_GIVEN_TEXT
    think_guard::Rule think_rule_{};  // of the start (think_guard.hpp); all 0: off
    float                           final_softcap_ = 0.0f;  // set_final_softcap
    float                           logit_multiplier_ = 1.0f;  // set_final_softcap
    std::function<void(const RequestTiming&)>     on_timing_;
    SpecDecoder*                                  spec_ = nullptr;
    KvRowEvents*                                  kv_events_ = nullptr;
    SchedHooks*                                   hooks_ = nullptr;  // BANZ_CORE_SCHED; nullptr = off
    rw_hook::Hook*                                rw_    = nullptr;  // BANZ_CORE_RW_ORDER; nullptr = off
    bool                                          write_owed_ = false;  // a mixed step split: writers write next
    bool                                          prefix_reuse_       = false;
    bool                                          keep_ended_  = false;
    uint32_t                                      draft_prefill_gate_ = 0u;
    prefix_stops::Stops*                          stops_ = nullptr;  // the prefix stops; nullptr = off
    ::banz::core::serve::PictureTower*    vision_ = nullptr;
    SeatFn                                        seat_hook_;  // set_seat_hook; empty: off, no call runs
    std::deque<::banz::core::serve::RowAsk> asks_;  // the step's drawn rows (ask_rows); its rows point into it
    std::vector<SpecLane>                         lanes_;  // this step's decode slots (decode_rows)
    std::vector<BatchRow>                         next_pf_hint_rows_;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    bool                               sidecar_       = false;  // set_speculation: the drafter is the block draft sidecar
    bool                               sidecar_down_  = false;  // a verify failed: every writer on the target (stop_sidecar)
    uint32_t                           sidecar_chats_ = sidecar_route::kChats;  // chats of one verify call
    std::vector<uint32_t>              sidecar_depths_;   // the drafter's plan for the step's writers (sidecar_pick)
    std::vector<size_t>                sidecar_take_;     // the writers that take a block, ascending in plan.decodes
    std::vector<SpecLane>              sidecar_lanes_;    // one verify call's lanes, fresh every call
    std::vector<FedTail>               sidecar_tails_;    // copies of their fed tails for that call
    std::vector<drafts::spine::Result> sidecar_results_;  // that call's results
    std::vector<int32_t>               sidecar_picks_;    // one lane's row picks (sidecar_route::picks)
#endif
};

}  // namespace banz::core::serve
