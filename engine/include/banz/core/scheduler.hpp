// Core step scheduler: which chats enter a step, how their rows are laid out, which row bucket the step uses.
// Pure host logic, no device, no model knowledge: every difference between models and card layouts is data in
// SchedConfig (the full speed chat count the spec gives for the card layout, piece policy, draft row policy, the
// bucket list from the shape planner).
// A serve loop calls it only under BANZ_CORE_SCHED=shadow or on (mode_from_env); off by default.
#pragma once

#include "banz/core/sched_pages.hpp"

#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <string>
#include <vector>

namespace banz::core::sched {

// Chats above the full speed count: kShare admits them while slots and pages last and rotates the writers of a step
// (the longest waiting first); kWait queues them in arrival order until a chat leaves. Both finish every chat.
enum class OverMode : uint8_t { kShare = 0u, kWait = 1u };

struct ChatTargets {
    uint32_t target_max = 0u;  // full speed chats of the layout, from the spec; 0 = no limit beyond the slots
    OverMode over       = OverMode::kShare;
};

// Prompt pieces. Without writers a step reads up to solo_budget tokens; beside writers the slice is
// concurrent_budget, raised to low_writer_slice up to low_writer_max writers, at least min_piece, and at most
// solo_budget when cap_by_solo.
struct PiecePolicy {
    uint32_t solo_budget         = 2048u;
    uint32_t concurrent_budget   = 512u;
    uint32_t low_writer_max      = 0u;
    uint32_t low_writer_slice    = 0u;
    uint32_t min_piece           = 0u;
    uint32_t max_slot_piece      = 0u;     // most tokens of one chat a step; 0 = no cap
    bool     cap_by_solo         = false;
    // Shortest first and the age limit below are the coordinator's decision for the core default; they apply only
    // where the core scheduler is on (BANZ_CORE_SCHED); a loop's own scheduler keeps its own order.
    bool     shortest_first      = true;   // least left first, one after the other; false = round robin
    bool     solo_in_one_launch  = true;   // a step without writers also stays inside max_launch_rows
    uint32_t prompt_floor_rows   = 0u;     // rows kept for a waiting prompt when writers fill a launch; 0 = none
    uint32_t max_piece_wait      = 0u;     // a prompt that waited this many steps reads first; 0 = never
    double   age_limit_ms        = 5000.0; // shortest first: a prompt seated longer than this without its first
                                           // token reads first every second step; 0 = off; needs set_now_ms;
                                           // 5 s from the replay sweep of the first token wait
    uint32_t max_readers         = 0u;     // most chats reading in one step; 0 = no cap
    bool     whole_group         = false;  // chats whose whole prompts left fit the budget read together in one step
                                           // when two or more do (the first in order must fit, a later one that
                                           // does not is passed over; a chat with a piece hint or a stop ahead
                                           // reads alone); else max_readers applies
};

// Draft rows per chat (anchor row included). The caller switches drafts per chat (set_draft_rows); the policy caps
// the width by how many chats write in the step, and every chat by row_room (reply, positions, pages). 0 in a cap
// means no cap.
struct DraftRowPolicy {
    uint32_t rows_solo            = 0u;  // most rows of a lone drafting chat
    uint32_t rows_batched         = 0u;  // most rows a chat when several chats draft
    uint32_t batched_max          = 0u;  // most writers of a step that may draft; above it nobody drafts
    uint32_t long_from_tokens     = 0u;  // a chat whose next position is at or past this is long; 0 = none
    uint32_t batched_long_max     = 0u;  // most chats drafting together when one of them is long
    bool     drafts_beside_pieces = true;
};

// Bucket fill: a step that reads nothing with 2 to max_writers writers fills the row bucket it pays for anyway (the
// smallest of `buckets` at or above the writers' rows, at most max_rows); each drafting writer may then take up to
// lane_rows rows within its room, and the plan's fill_to names the bucket. Empty buckets: no fill. Any model whose
// writers draft can use it.
struct FillPolicy {
    std::vector<uint32_t> buckets;
    uint32_t              lane_rows   = 0u;
    uint32_t              max_writers = 0u;
    uint32_t              max_rows    = 0u;
};

// A measured step: `rows` padded rows take `ms` (the shape planner's step cost points of the layout).
struct StepCost {
    uint32_t rows = 0u;
    double   ms   = 0.0;
};

// Reader share by time beside writers, in place of the token budgets of PiecePolicy: the piece fills the largest
// bucket whose step stays within writer_step_ms (bucket list and step costs decide), never below reader_floor_rows;
// readers alone keep the full piece (solo_budget). full_piece_every n >= 2: every n-th step beside writers reads a
// full piece, the others the timed piece (or the floor), and a prompt of at most one piece goes at once. Both 0: off.
struct TimeShare {
    double                writer_step_ms    = 0.0;
    uint32_t              reader_floor_rows = 0u;
    uint32_t              full_piece_every  = 0u;  // a serve setting of each model; 0 = a piece every step
    std::vector<StepCost> costs;  // ascending rows; linear between points, clamped past the ends
};

struct SchedConfig {
    ChatTargets           chats{};
    PiecePolicy           pieces{};
    DraftRowPolicy        drafts{};
    FillPolicy            fill{};
    uint32_t              max_slots           = 8u;
    uint32_t              max_positions       = 4096u;
    uint32_t              max_launch_rows     = 0u;   // 0 = no cap; caps writers too only with a full speed count
    uint32_t              page_tokens         = 0u;   // pages reserved at admission: prompt, reply and verify room
    uint32_t              pages_total         = 0u;   // 0 = slots only
    uint32_t              verify_room         = 0u;
    std::vector<uint32_t> buckets;                    // ascending row buckets from the shape planner; empty = fallback
    std::vector<uint32_t> chat_buckets;               // ascending chat count buckets for the drain tail pair
    uint32_t              zero_sync_max_chats = 0u;   // write only steps of 1..n chats skip the host sync; 0 = off
    TimeShare             time_share{};               // reader share by step time beside writers; off by default
    bool                  split_steps         = false;  // pieces and writers never share a step (an engine that
                                                        // launches them apart, pieces first): a step reads when a
                                                        // prompt waits and the last step wrote or nobody writes;
                                                        // else the writers write
};

enum class AdmitStatus : uint8_t {
    kOk = 0u, kQueued = 1u, kDuplicateId = 2u, kInvalidPrompt = 3u, kPromptTooLong = 4u, kInvalidMaxTokens = 5u,
    kNeverFits = 6u,  // prompt, reply and verify room need more pages than the whole pool: it could never finish
};
enum class FinishKind : uint8_t { kNone = 0u, kStop = 1u, kLength = 2u };
enum class SlotState : uint8_t { kFree = 0u, kPrompt = 1u, kWrite = 2u };

struct Request {
    uint64_t id            = 0u;
    uint32_t prompt_len    = 0u;
    uint32_t max_tokens    = 0u;
    uint32_t piece_hint    = 0u;   // most tokens of this chat's piece; 0 = none
    int32_t  slot_affinity = -1;
    uint32_t resume_pos    = 0u;   // prompt tokens already on the card
    uint32_t draft_rows    = 0u;   // rows a write step asks for (anchor included); 0 or 1 = no drafts
    uint32_t piece_stop    = 0u;   // a piece ends here once (a prefix checkpoint the caller saves); 0 = none
};

struct AdmitResult {
    AdmitStatus status = AdmitStatus::kInvalidPrompt;
    uint32_t    slot   = 0u;  // valid for kOk
};

struct Admitted     { uint64_t req_id; uint32_t slot; };
struct Ended        { uint32_t slot; uint64_t req_id; FinishKind kind; };  // reported every plan until release
struct PlannedRow   { uint32_t slot; uint64_t req_id; int32_t position; uint32_t rows; };
struct PlannedPiece {
    uint32_t slot;
    uint64_t req_id;
    uint32_t start;
    uint32_t len;
    bool     final;
    bool     needs_reset;
    bool     at_stop;  // the piece ended at the chat's piece_stop
};

struct StepPlan {
    std::vector<Admitted>     admitted;        // queued requests that got a slot in this call
    std::vector<PlannedRow>   decodes;         // in slot order
    std::vector<PlannedPiece> pieces;
    std::vector<Ended>        ended;           // chats at stop or length not yet released, in slot order
    uint32_t writing_chats    = 0u;            // chats able to write (cancelled and ended ones excluded)
    uint32_t reading_chats    = 0u;            // chats with prompt left
    uint32_t ending_chats     = 0u;            // ended, waiting for release
    uint32_t shared_out       = 0u;            // writers left out of this step by sharing
    uint32_t decode_rows      = 0u;
    uint32_t fill_to          = 0u;            // the row bucket the writers fill (FillPolicy); 0 = no fill
    uint32_t piece_budget     = 0u;
    uint32_t piece_tokens     = 0u;
    uint32_t rows             = 0u;
    uint32_t bucket           = 0u;
    uint32_t padded_rows      = 0u;
    uint32_t chat_bucket      = 0u;
    uint32_t next_lower_chat_bucket = 0u;
    bool     zero_sync        = false;
    bool     fallback         = false;         // fallback bucket table or rows past the largest bucket

    bool empty() const noexcept { return decodes.empty() && pieces.empty(); }
};

struct ChatInfo {
    SlotState state           = SlotState::kFree;
    uint64_t  req_id          = 0u;
    uint32_t  prompt_len      = 0u;
    uint32_t  prefilled       = 0u;
    uint32_t  output_tokens   = 0u;
    uint32_t  max_tokens      = 0u;
    uint32_t  piece_hint      = 0u;
    uint32_t  draft_rows      = 0u;
    uint32_t  piece_stop      = 0u;
    uint32_t  pages           = 0u;
    int32_t   last_pos        = -1;
    uint64_t  last_write_step = 0u;
    uint64_t  last_piece_step = 0u;
    double    seated_ms       = 0.0;  // the caller's clock when the chat got its slot
    bool      needs_reset     = true;
    bool      cancelled       = false;
    bool      eos_pending     = false;
    uint32_t  planned_rows    = 0u;  // rows of the last plan
    uint32_t  committed_rows  = 0u;  // tokens committed against them
};

struct SchedStats {
    uint64_t steps          = 0u;
    uint64_t fallback_count = 0u;
    uint64_t shared_steps   = 0u;
    uint64_t queued_total   = 0u;
};

// Who decides a serve loop's steps (BANZ_CORE_SCHED): kOff = the loop's own scheduler alone, as before the core
// existed; kShadow = the loop's own scheduler decides and the core plans beside it, every difference logged;
// kOn = the core decides.
enum class Mode : uint8_t { kOff = 0u, kShadow = 1u, kOn = 2u };

// BANZ_CORE_SCHED unset, "", "0" or "off" = kOff; "shadow" = kShadow; "1" or "on" = kOn. Any other value returns
// false and names the choices in `err`: a start with a misspelt switch stops instead of running without it.
// Inline, so a runner built outside this tree reads it without linking banz_core_sched.
inline bool mode_from_env(Mode& mode, std::string& err) {
    mode                = Mode::kOff;
    const char*       v = std::getenv("BANZ_CORE_SCHED");
    const std::string s = v == nullptr ? std::string{} : std::string(v);
    if (s.empty() || s == "0" || s == "off") return true;
    if (s == "shadow") return (mode = Mode::kShadow, true);
    if (s == "1" || s == "on") return (mode = Mode::kOn, true);
    err = "BANZ_CORE_SCHED=" + s + ": use off, shadow or on";
    return false;
}

// Why `cfg` cannot run, empty when it can. The Scheduler constructor throws std::invalid_argument with this text.
std::string config_error(const SchedConfig& cfg);

class Scheduler {
public:
    explicit Scheduler(SchedConfig cfg);

    AdmitResult admit(const Request& req);
    StepPlan    plan_step();
    void        commit_piece(uint32_t slot, uint32_t done) noexcept;
    // One kept token; call record_token after each, as serve does. The order is plan, commit, plan: every commit
    // belongs to the latest plan. False, with `err` naming the chat, the planned and the committed count (or that
    // the latest plan has no row for it), when that plan left the chat no row for it; nothing moves then.
    bool        commit_decode(uint32_t slot, std::string& err);
    FinishKind  record_token(uint32_t slot, bool is_eos) noexcept;
    void        set_draft_rows(uint32_t slot, uint32_t rows) noexcept;
    // The caller's clock in ms (a serve loop's own, a replay's modelled one); read by age_limit_ms only.
    void        set_now_ms(double now_ms) noexcept { now_ms_ = now_ms; }
    bool        cancel(uint64_t req_id, uint32_t* out_slot = nullptr) noexcept;
    bool        release(uint32_t slot) noexcept;
    // The page room asked beside the scheduler's own page count (banz/core/sched_pages.hpp); nullptr: off.
    void        set_page_room(PageRoom* room) noexcept { room_ = room; }
    // Asks of the page room that threw; the first one switched the room off (it never reaches a step).
    uint64_t    room_faults() const noexcept { return room_faults_; }

    const ChatInfo&    chat(uint32_t slot) const noexcept { return chats_[slot]; }
    const SchedConfig& config() const noexcept { return cfg_; }
    const SchedStats&  stats() const noexcept { return stats_; }
    uint32_t           active_count() const noexcept { return active_; }
    size_t             queued_count() const noexcept { return queue_.size(); }
    bool               idle() const noexcept { return active_ == 0u && queue_.empty(); }

private:
    AdmitStatus validate(const Request& req) const noexcept;
    bool        has_room_for(const Request& req) const noexcept;
    int32_t     free_slot(int32_t affinity) const noexcept;
    uint32_t    pages_for(const Request& req) const noexcept;
    uint32_t    tokens_for(const Request& req) const noexcept;
    PageAsk     page_ask(uint32_t slot, uint64_t req) const noexcept { return {stats_.steps, req, slot}; }
    int64_t     sched_free() const noexcept;
    void        ask_covers(const StepPlan& plan) const noexcept;
    // One ask of the page room: an ask that throws switches the room off (counted, one log line, told once);
    // the scheduler's own decisions never see it.
    template <class Ask>
    void ask_room(Ask&& ask) const noexcept {
        if (room_ == nullptr) return;
        try {
            ask(*room_);
        } catch (const std::exception& e) {
            room_off(e.what());
        } catch (...) {
            room_off("an unknown error");
        }
    }
    void        room_off(const char* why) const noexcept;
    void        seat(uint32_t slot, const Request& req);
    void        drain_queue(StepPlan& plan);
    void        collect_writers(StepPlan& plan, std::vector<uint32_t>& writers) const;
    uint32_t    writer_rows(const StepPlan& plan) const noexcept;
    uint32_t    writer_limit(const StepPlan& plan) const noexcept;
    uint32_t    row_room(const ChatInfo& c) const noexcept;
    void        share_writers(StepPlan& plan, std::vector<uint32_t>& writers);
    void        lay_out_rows(StepPlan& plan, const std::vector<uint32_t>& writers) const;
    void        fill_bucket(StepPlan& plan) const;
    uint32_t    draft_width(const std::vector<uint32_t>& writers, bool readers) const noexcept;
    uint32_t    launch_room(const StepPlan& plan) const noexcept;
    void        trim_rows(StepPlan& plan) const;
    uint32_t    piece_budget(const StepPlan& plan) const noexcept;
    uint32_t    time_budget(const StepPlan& plan) const noexcept;
    uint32_t    piece_in_time(uint32_t writer_rows) const noexcept;
    bool        reads_alone(const StepPlan& plan) const noexcept;
    bool        beside_writers(const StepPlan& plan) const noexcept;
    void        schedule_pieces(StepPlan& plan);
    std::vector<uint32_t> round_order() const;
    bool        read_group(StepPlan& plan, const std::vector<uint32_t>& order, uint32_t& remaining);
    std::vector<uint32_t> reader_order(bool aged_first) const;
    bool        aged(const ChatInfo& c) const noexcept;
    bool        add_piece(StepPlan& plan, uint32_t slot, uint32_t& remaining);
    void        finish_plan(StepPlan& plan);
    void        pick_bucket(StepPlan& plan);
    void        pick_chat_buckets(StepPlan& plan) const noexcept;

    SchedConfig          cfg_;
    std::vector<ChatInfo> chats_;
    std::deque<Request>  queue_;
    SchedStats           stats_{};
    uint32_t             active_      = 0u;
    uint32_t             pages_used_  = 0u;
    uint32_t             piece_cursor_ = 0u;
    uint64_t             mixed_steps_  = 0u;  // steps with writers and readers, for full_piece_every
    double               now_ms_       = 0.0;
    bool                 aged_turn_    = false;  // the next step with an aged prompt reads it first
    bool                 last_read_    = false;  // split_steps: the latest step read
    mutable PageRoom*    room_         = nullptr;  // asked beside the page count; nullptr = off
    mutable uint64_t     room_faults_  = 0u;       // asks that threw
};

}  // namespace banz::core::sched
