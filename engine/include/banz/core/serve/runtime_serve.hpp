// SPDX-License-Identifier: Apache-2.0
// What a runner's serve start needs around the batch loop (batch_loop.hpp), any model: the position ceiling of a sequence,
// the reasons that keep the prefix stops off, the ready frame, switches read by name, and the one chat loop of protocol
// v1. Card free. The model gives its name, its token ids and the names of its switches. Header only, no switch.
#pragma once

#include "banz/core/drafts/draft_policy.hpp"
#include "banz/core/prefix_stops.hpp"
#include "banz/core/prompt_last_probe.hpp"
#include "banz/core/sched_mode.hpp"
#include "banz/core/serve/batch_loop.hpp"
#include "banz/core/serve/batch_sched.hpp"
#include "banz/core/serve/spec_decoder.hpp"
#include "banz/core/serve/row_stepper.hpp"
#include "banz/core/serve/stops.hpp"
#include "banz/core/stdio/frames.hpp"
#include "banz/core/stdio/request_line.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/core/tight_step_buckets.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::serve {

inline constexpr uint32_t kDefaultAutoIndexedPositions = 4096u;

// The position ceiling of a sequence from kv_tokens, the key index and an optional override. Without the index it stays
// within the lists' top-k bound; with it (or with its kernels there) it lifts to kv_tokens (or to override_max_positions).
inline constexpr uint32_t resolve_max_positions(uint32_t kv_tokens, bool indexer_active,
                                                uint32_t override_max_positions = 0u) noexcept {
    if (!indexer_active) {
        if (kv_tokens == 0u) return sched::kBaseMaxPositions;
        return kv_tokens < sched::kBaseMaxPositions ? kv_tokens : sched::kBaseMaxPositions;
    }
    if (kv_tokens == 0u) return override_max_positions > 0u ? override_max_positions : kDefaultAutoIndexedPositions;
    const uint32_t cap = override_max_positions > 0u ? override_max_positions : kv_tokens;
    return kv_tokens < cap ? kv_tokens : cap;
}

namespace prefix_stops {

// The settings of a runner that keep the stops off.
struct Gates {
    bool shared_pages = false;  // every chat's rows lie in shared pages (and the host tier, which needs them)
    bool fp4_pages    = false;  // the pages hold 4 bit rows
    bool batch_step   = true;   // the loop talks to the crew itself
};

// What a runner says of them: why shared pages keep the stops off, and the names of its two switches.
struct GateNames {
    const char* dense_only;
    const char* batch_switch;
    const char* piece_switch;
};

// Empty when the stops can run under `s` and `g`; else the one reason they stay off.
inline std::string loop_refusal(const Setup& s, const Gates& g, const GateNames& n) {
    if (const std::string why = distance_refusal(s.piece, s.ratios); !why.empty()) return why;
    if (g.shared_pages || g.fp4_pages) return n.dense_only;
    if (!g.batch_step) return std::string("the stops need ") + n.batch_switch + "=1 (the serial adapter has no stop order)";
    if (const std::string why = ring_refusal(s); !why.empty()) return why;
    if (s.line_piece == 0u) return std::string("a prefill piece of 0 rows; set ") + n.piece_switch;
    return {};
}

}  // namespace prefix_stops

// A runner's ready line: the protocol v1 frame when `max_slots == 1 && !proto_v2`, else protocol v2 with its places, its
// caps and the queue room beside them.
inline std::string format_loop_ready(const char* model, uint32_t tp, uint32_t max_slots, bool proto_v2,
                                     bool prefix_checkpoints, uint32_t queue_room) {
    const uint32_t slots = sched::clamp_slots(max_slots);
    const bool     v2    = proto_v2 || slots > 1u;
    const std::string room =
        v2 ? ::banz::core::stops::queue_room_field(std::min(queue_room, ::banz::core::stops::queue_room(slots))) : "";
    return io::format_loop_ready_jsonl(model, tp, slots, v2, v2 && slots > 1u && prefix_checkpoints, room);
}

// A model's names of the draft switches the core accept reads when a SpecDecoder starts (SpecSwitches).
struct DraftSwitchNames {
    const char *suffix, *suffix_per_chat, *penalty_drafts, *max_slots, *suffix_min_drafts, *suffix_min_expected, *goodput,
        *decode_buckets, *suffix_max_match, *suffix_min_match;
};

inline SpecSwitches read_spec_switches(const DraftSwitchNames& n) {
    using S        = SpecSwitches;
    const auto get = [](const char* name) { return std::getenv(name); };
    S          sw;
    sw.suffix                 = S::parse_flag(get(n.suffix), true);
    sw.suffix_per_chat        = S::parse_flag(get(n.suffix_per_chat), false);
    sw.penalty_drafts         = S::parse_flag(get(n.penalty_drafts), false);
    sw.max_slots              = S::parse_count(get(n.max_slots));
    sw.suffix_min_drafts      = S::parse_min_drafts(get(n.suffix_min_drafts));
    sw.suffix_min_expected    = S::parse_min_expected(get(n.suffix_min_expected));
    sw.goodput                = S::parse_flag(get(n.goodput), false);
    sw.decode_buckets         = S::parse_buckets(get(n.decode_buckets));
    if (tight::on()) sw.decode_buckets = tight::ladder(sw.decode_buckets);  // drafts fill up to the size the step runs at
    sw.suffix_cfg             = S::parse_suffix_cfg(get(n.suffix_max_match), get(n.suffix_min_match));
    sw.suffix_cfg.child_index = banz::spec::suffix_child_index_from_env();  // BANZ_CORE_SUFFIX_INDEX
    sw.suffix_behind          = banz::spec::suffix_behind_from_env();       // BANZ_CORE_SUFFIX_BEHIND
    return sw;
}

// The token ids the one chat loop reads.
struct OneChatTokens {
    int32_t end         = -1;  // end of sentence
    int32_t think_open  = -1;
    int32_t think_close = -1;
};

// The one chat loop (protocol v1): one request to its terminal frame. serve() returns false only when the stepper failed.
class OneChatLoop {
public:
    // `who`: the runner's name in the frame of a failed step.
    OneChatLoop(Stepper& stepper, Wire& wire, const Inbox& inbox, size_t vocab, uint32_t max_positions, OneChatTokens tokens,
                const char* who)
        : stepper_(stepper), wire_(wire), inbox_(inbox), vocab_(vocab), max_positions_(max_positions), tokens_(tokens), who_(who) {}

    bool                 has_timing() const noexcept { return has_timing_; }
    const RequestTiming& last_timing() const noexcept { return last_timing_; }
    // the draft verify for greedy requests (nullptr: off, the decode exactly as before).
    void                 set_speculation(SpecDecoder* spec) noexcept { spec_ = spec; }

    bool serve(const io::StdioGenerateReq& req) {
        has_timing_           = false;
        last_timing_          = RequestTiming{};
        prefill_done_         = false;
        const std::string why = refusal(req, max_positions_, vocab_);
        if (!why.empty()) {
            wire_.put(io::format_error_jsonl(req.id, why));
            return true;
        }
        start_                = Clock::now();
        stats_                = io::StdioStats{};
        stats_.prompt_tokens  = req.prompt_ids.size();
        stats_.free_hbm_bytes = stepper_.free_hbm_bytes();
        stats_.free_hbm_gib   = double(stats_.free_hbm_bytes) / double(1ull << 30);
        if (auto* steer = stepper_.steering(); steer != nullptr) steer->set(0u, req.steer_enabled);
        std::vector<float> logits;
        std::string        err;
        const Outcome      o = prefill(req, logits, err);
        if (o == Outcome::Failed) return fail(req, err);
        if (o == Outcome::Cancelled) return finish(req, std::nullopt, false, "cancelled");
        prefill_end_  = Clock::now();
        prefill_done_ = true;
        ::banz::core::log_last_row(req.id, req.prompt_ids.size(), logits);
        return decode(req, logits);
    }

private:
    enum class Outcome : uint8_t { Done, Cancelled, Failed };

    Outcome prefill(const io::StdioGenerateReq& req, std::vector<float>& logits, std::string& err) {
        if (!stepper_.reset(err)) return Outcome::Failed;
        const size_t n = req.prompt_ids.size();
        for (size_t i = 0; i < n; ++i) {
            if (inbox_.cancelled(req.id)) return Outcome::Cancelled;
            if (!stepper_.step(int32_t(i), req.prompt_ids[i], i + 1 == n, logits, err)) return Outcome::Failed;
            wire_.put(io::format_progress_jsonl(req.id, i + 1));
        }
        return Outcome::Done;
    }

    enum class Next : uint8_t { Go, Done, Failed };

    static Next ended(bool ok) noexcept { return ok ? Next::Done : Next::Failed; }

    // Sampled token `k` of the row at position `p`: the request ended (stop, length, cancelled, a non-finite row) or
    // the token's frame sent.
    Next emit(const io::StdioGenerateReq& req, const Pick& k, int32_t p, bool& thinking) {
        if (k.token < 0) return ended(fail(req, "non-finite logits at position " + std::to_string(p)));
        if (spec_ != nullptr && spec_->on() && k.token != tokens_.end) spec_->observe_token(req.id, k.token);
        record_token_timing(stats_, start_);
        const bool was = thinking;
        thinking       = k.token == tokens_.think_open || (thinking && k.token != tokens_.think_close);
        if (k.token == tokens_.end) return ended(finish(req, std::nullopt, was, "stop"));
        if (stats_.output_tokens >= req.max_tokens || uint32_t(p) + 1u >= max_positions_) {
            return ended(finish(req, k.token, was, "length"));
        }
        if (inbox_.cancelled(req.id)) return ended(finish(req, std::nullopt, was, "cancelled"));
        wire_.put(io::format_token_jsonl(req.id, k.token, "", was, k.prob, k.logprob, false));
        return Next::Go;
    }

    bool decode(const io::StdioGenerateReq& req, std::vector<float>& logits) {
        if (spec_ != nullptr && spec_->on()) return decode_spec(req, logits);
        bool    thinking = req.prompt_ids.back() == tokens_.think_open;
        int32_t p        = int32_t(req.prompt_ids.size()) - 1;
        for (;;) {
            const Pick k = sample(logits, req.sampling, stats_.output_tokens);
            const Next n = emit(req, k, p, thinking);
            if (n != Next::Go) return n == Next::Done;
            std::string err;
            if (!stepper_.step(++p, k.token, true, logits, err)) return fail(req, err);
        }
    }

    // Greedy decode with the draft verify: each pick of `picks` came from the row at `row` + i; the last one is the
    // anchor fed next, at `row` + picks.
    bool decode_spec(const io::StdioGenerateReq& req, std::vector<float>& logits) {
        bool              thinking = req.prompt_ids.back() == tokens_.think_open;
        int32_t           row      = int32_t(req.prompt_ids.size()) - 1;
        FedTail           tail;
        std::vector<Pick> picks{sample(logits, req.sampling, stats_.output_tokens)};
        tail.reset(req.prompt_ids);
        spec_->observe_chat(req.id, req.prompt_ids);
        struct ChatGuard {
            SpecDecoder* s;
            uint64_t     id;
            ~ChatGuard() {
                if (s != nullptr) s->forget_chat(id);
            }
        } chat_guard{spec_, req.id};
        for (;;) {
            for (size_t i = 0; i < picks.size(); ++i) {
                const Next n = emit(req, picks[i], row + int32_t(i), thinking);
                if (n != Next::Go) return n == Next::Done;
            }
            row += int32_t(picks.size());
            std::string err;
            if (!advance(req, row, tail, logits, picks, err)) return fail(req, err);
        }
    }

    // The anchor (picks.back()) fed at `q`, with drafts when there is room: `picks` gets the target's picks of every
    // kept row.
    bool advance(const io::StdioGenerateReq& req, int32_t q, FedTail& tail, std::vector<float>& logits,
                 std::vector<Pick>& picks, std::string& err) {
        const int32_t anchor = picks.back().token;
        uint32_t      depth  = spec_->depth(1u, draft_room(req, q), req.sampling);
        if (depth > 0u && spec_->goodput_enabled()) {
            depth = spec_->plan_depths({req.id}, {0u}, {depth})[0];
        }
        picks.clear();
        const auto step_t0 = Clock::now();
        if (depth == 0u) {
            if (!stepper_.step(q, anchor, true, logits, err)) return false;
            spec_->observe_step_time(1u, 0u, elapsed_ms(step_t0, Clock::now()));
            tail.push(anchor);
            picks.push_back(sample(logits, req.sampling, stats_.output_tokens));
            return true;
        }
        SpecLane lane{};
        lane.slot     = 0u;
        lane.position = q;
        lane.anchor   = anchor;
        lane.chat_id  = req.id;
        std::vector<std::vector<float>> rows;
        if (req.sampling.temperature > 1e-6f) {
            const banz::spec::DrawKey key = make_draw_key(req.id, req.sampling);
            if (!spec_->verify_sampled(lane, depth, req.sampling, key, stats_.output_tokens, tail, rows, err)) {
                return false;
            }
            spec_->observe_step_time(1u, static_cast<uint32_t>(lane.drafts.size()), elapsed_ms(step_t0, Clock::now()));
            if (lane.drafts.empty()) {
                picks.push_back(sample(rows[0], req.sampling, stats_.output_tokens));
            } else {
                picks = std::move(lane.sampled_picks);
            }
            return true;
        }
        if (!spec_->verify(lane, depth, tail, rows, err)) return false;
        spec_->observe_step_time(1u, static_cast<uint32_t>(lane.drafts.size()), elapsed_ms(step_t0, Clock::now()));
        for (uint32_t i = 0; i <= lane.accepted; ++i) {
            const uint32_t row_off = (lane.tree.branched() && i < lane.win_nodes.size()) ? lane.win_nodes[i] : i;
            picks.push_back(sample(rows[row_off], req.sampling, stats_.output_tokens + i));
        }
        return true;
    }

    // Drafts that fit after an anchor fed at `q`: every draft row below max_positions, and the verify's tokens (its
    // kept drafts and the target's next pick) within max_tokens.
    uint32_t draft_room(const io::StdioGenerateReq& req, int32_t q) const {
        const uint64_t left  = req.max_tokens > stats_.output_tokens ? req.max_tokens - stats_.output_tokens : 0u;
        const uint64_t ahead = max_positions_ > uint32_t(q) + 1u ? max_positions_ - uint32_t(q) - 1u : 0u;
        return uint32_t(std::min<uint64_t>(left > 0u ? left - 1u : 0u, ahead));  // ahead < max_positions_
    }

    bool finish(const io::StdioGenerateReq& req, std::optional<int32_t> tok, bool thinking, const std::string& why) {
        const auto   now = Clock::now();
        const double pms = prefill_done_ ? elapsed_ms(start_, prefill_end_) : elapsed_ms(start_, now);
        const double dms = prefill_done_ ? elapsed_ms(prefill_end_, now) : 0.0;
        last_timing_     = RequestTiming{req.id, pms, dms, stats_.step_ms};
        has_timing_      = true;
        wire_.put(io::format_terminal_jsonl(req.id, tok, thinking, why, stats_));
        return true;
    }

    bool fail(const io::StdioGenerateReq& req, const std::string& err) {
        wire_.put(io::format_error_jsonl(req.id, std::string("the ") + who_ + "'s step failed: " + err));
        return false;
    }

    Stepper&          stepper_;
    Wire&             wire_;
    const Inbox&      inbox_;
    size_t            vocab_;
    uint32_t          max_positions_;
    OneChatTokens     tokens_;
    const char*       who_;
    Clock::time_point start_{};
    Clock::time_point prefill_end_{};
    bool              prefill_done_ = false;
    bool              has_timing_   = false;
    RequestTiming     last_timing_{};
    io::StdioStats    stats_{};
    SpecDecoder*      spec_ = nullptr;
};

}  // namespace banz::core::serve
