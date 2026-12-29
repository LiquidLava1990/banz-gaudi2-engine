// Core step scheduler (see banz/core/scheduler.hpp). Every running chat writes each step unless sharing rotates it
// out; prompt pieces fill the room the writers leave; the bucket is the smallest planner bucket holding the rows.
#include "banz/core/scheduler.hpp"

#include "banz/step_executor.hpp"  // kPaddedRowBuckets, the fallback when no planner bucket list is given

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace banz::core::sched {

namespace {

constexpr uint32_t kNoCap = std::numeric_limits<uint32_t>::max();

bool is_live(const ChatInfo& c) noexcept { return c.state != SlotState::kFree; }
bool reads(const ChatInfo& c) noexcept {
    return c.state == SlotState::kPrompt && !c.cancelled && c.prefilled < c.prompt_len;
}

// The smallest member of ascending `list` holding `n`; 0 when none does.
uint32_t smallest_at_least(const std::vector<uint32_t>& list, uint32_t n) noexcept {
    const auto it = std::lower_bound(list.begin(), list.end(), n);
    return it == list.end() ? 0u : *it;
}

const std::vector<uint32_t>& fallback_buckets() {
    static const std::vector<uint32_t> kList(banz::kPaddedRowBuckets.begin(), banz::kPaddedRowBuckets.end());
    return kList;
}

// Step ms at `rows` from ascending measured points: linear between them, the end values past the ends.
double step_cost(const std::vector<StepCost>& costs, uint32_t rows) noexcept {
    if (costs.empty()) return 0.0;
    if (rows <= costs.front().rows) return costs.front().ms;
    for (size_t i = 1u; i < costs.size(); ++i) {
        const StepCost& b = costs[i];
        if (rows > b.rows) continue;
        const StepCost& a = costs[i - 1u];
        return a.ms + (b.ms - a.ms) * double(rows - a.rows) / double(std::max(b.rows - a.rows, 1u));
    }
    return costs.back().ms;
}

SchedConfig normalize(SchedConfig cfg) {
    cfg.max_slots     = std::max(cfg.max_slots, 1u);
    cfg.max_positions = std::max(cfg.max_positions, 2u);
    if (cfg.pieces.solo_budget == 0u) cfg.pieces.solo_budget = 1u;
    if (cfg.pieces.concurrent_budget == 0u) cfg.pieces.concurrent_budget = cfg.pieces.solo_budget;
    std::sort(cfg.buckets.begin(), cfg.buckets.end());
    cfg.buckets.erase(std::unique(cfg.buckets.begin(), cfg.buckets.end()), cfg.buckets.end());
    std::sort(cfg.chat_buckets.begin(), cfg.chat_buckets.end());
    std::sort(cfg.time_share.costs.begin(), cfg.time_share.costs.end(),
              [](const StepCost& a, const StepCost& b) { return a.rows < b.rows; });
    return cfg;
}

}  // namespace

std::string config_error(const SchedConfig& cfg) {
    const TimeShare& t = cfg.time_share;
    if (t.writer_step_ms <= 0.0) return {};
    if (t.costs.empty()) return "time_share.writer_step_ms needs time_share.costs (the planner's step costs)";
    if (t.reader_floor_rows == 0u && t.full_piece_every < 2u) {
        return "time_share.writer_step_ms needs time_share.reader_floor_rows > 0 or full_piece_every >= 2: when no "
               "bucket fits the writers' time a reader would get nothing";
    }
    return {};
}

Scheduler::Scheduler(SchedConfig cfg) : cfg_(normalize(std::move(cfg))), chats_(cfg_.max_slots) {
    const std::string why = config_error(cfg_);
    if (!why.empty()) throw std::invalid_argument("core scheduler config: " + why);
}

AdmitStatus Scheduler::validate(const Request& req) const noexcept {
    if (req.prompt_len == 0u) return AdmitStatus::kInvalidPrompt;
    if (req.max_tokens == 0u) return AdmitStatus::kInvalidMaxTokens;
    if (req.prompt_len >= cfg_.max_positions) return AdmitStatus::kPromptTooLong;
    if (cfg_.pages_total > 0u && pages_for(req) > cfg_.pages_total) return AdmitStatus::kNeverFits;
    const bool seated = std::any_of(chats_.begin(), chats_.end(),
                                    [&](const ChatInfo& c) { return is_live(c) && c.req_id == req.id; });
    const bool queued = std::any_of(queue_.begin(), queue_.end(), [&](const Request& q) { return q.id == req.id; });
    return (seated || queued) ? AdmitStatus::kDuplicateId : AdmitStatus::kOk;
}

// Whole pages for the prompt, the reply and the verify room inside the positions, uncapped: a chat needing more
// than the pool is refused at admission (kNeverFits), never seated on fewer pages than it writes.
uint32_t Scheduler::pages_for(const Request& req) const noexcept {
    if (cfg_.page_tokens == 0u || cfg_.pages_total == 0u) return 0u;
    return uint32_t((uint64_t(tokens_for(req)) + cfg_.page_tokens - 1u) / cfg_.page_tokens);
}

// The tokens a chat may reach: its prompt, its reply and the verify room, inside the positions.
uint32_t Scheduler::tokens_for(const Request& req) const noexcept {
    const uint64_t want = uint64_t(req.prompt_len) + req.max_tokens + cfg_.verify_room;
    return uint32_t(std::min<uint64_t>(want, cfg_.max_positions));
}

// The scheduler's own free pages for the page room's compare; -1 when it keeps no page count.
int64_t Scheduler::sched_free() const noexcept {
    return cfg_.pages_total > 0u ? int64_t(cfg_.pages_total) - int64_t(pages_used_) : -1;
}

// Every span of `plan` asked of the page room before the step runs.
void Scheduler::ask_covers(const StepPlan& plan) const noexcept {
    ask_room([&](PageRoom& r) {
        for (const PlannedRow& d : plan.decodes) r.covers(page_ask(d.slot, d.req_id), uint32_t(d.position), d.rows);
        for (const PlannedPiece& p : plan.pieces) r.covers(page_ask(p.slot, p.req_id), p.start, p.len);
    });
}

// An ask of the page room threw: the room is off from here on, counted, named in one line and told once.
void Scheduler::room_off(const char* why) const noexcept {
    PageRoom* room = room_;
    room_          = nullptr;
    ++room_faults_;
    std::fprintf(stderr, "[CORE_SCHED] pool copy off: an ask threw (%s); the scheduler goes on without it\n", why);
    room->switched_off(why);
}

int32_t Scheduler::free_slot(int32_t affinity) const noexcept {
    if (affinity >= 0 && uint32_t(affinity) < cfg_.max_slots && !is_live(chats_[uint32_t(affinity)])) return affinity;
    for (uint32_t i = 0u; i < cfg_.max_slots; ++i) {
        if (!is_live(chats_[i])) return int32_t(i);
    }
    return -1;
}

bool Scheduler::has_room_for(const Request& req) const noexcept {
    const int32_t slot = free_slot(req.slot_affinity);
    if (slot < 0) return false;
    const bool fits = cfg_.pages_total == 0u || pages_used_ + pages_for(req) <= cfg_.pages_total;
    ask_room([&](PageRoom& r) { r.weigh(page_ask(uint32_t(slot), req.id), tokens_for(req), fits); });
    if (!fits) return false;
    const ChatTargets& t = cfg_.chats;
    return !(t.over == OverMode::kWait && t.target_max > 0u && active_ >= t.target_max);
}

void Scheduler::seat(uint32_t slot, const Request& req) {
    const uint32_t resume = req.resume_pos > req.prompt_len ? 0u : req.resume_pos;
    ChatInfo c{};
    c.state           = resume >= req.prompt_len ? SlotState::kWrite : SlotState::kPrompt;
    c.req_id          = req.id;
    c.prompt_len      = req.prompt_len;
    c.prefilled       = resume;
    c.max_tokens      = req.max_tokens;
    c.piece_hint      = req.piece_hint;
    c.draft_rows      = req.draft_rows;
    c.piece_stop      = req.piece_stop > resume && req.piece_stop < req.prompt_len ? req.piece_stop : 0u;
    c.pages           = pages_for(req);
    c.last_pos        = resume > 0u ? int32_t(resume - 1u) : -1;
    c.needs_reset     = resume == 0u;
    c.last_write_step = stats_.steps;
    c.last_piece_step = stats_.steps;
    c.seated_ms       = now_ms_;
    chats_[slot]      = c;
    ++active_;
    pages_used_ += c.pages;
    ask_room([&](PageRoom& r) { r.admit(page_ask(slot, req.id), tokens_for(req), resume, sched_free()); });
}

AdmitResult Scheduler::admit(const Request& req) {
    const AdmitStatus v = validate(req);
    if (v != AdmitStatus::kOk) return AdmitResult{v, 0u};
    if (!queue_.empty() || !has_room_for(req)) {
        queue_.push_back(req);
        ++stats_.queued_total;
        return AdmitResult{AdmitStatus::kQueued, 0u};
    }
    const auto slot = uint32_t(free_slot(req.slot_affinity));
    seat(slot, req);
    return AdmitResult{AdmitStatus::kOk, slot};
}

void Scheduler::commit_piece(uint32_t slot, uint32_t done) noexcept {
    if (slot >= cfg_.max_slots || chats_[slot].state != SlotState::kPrompt) return;
    ChatInfo&      c   = chats_[slot];
    const uint32_t adv = std::min(c.prompt_len - c.prefilled, done);
    c.prefilled += adv;
    c.needs_reset = false;
    if (c.prefilled > 0u) c.last_pos = int32_t(c.prefilled - 1u);
    if (c.prefilled >= c.prompt_len) c.state = SlotState::kWrite;
    if (adv > 0u) ask_room([&](PageRoom& r) { r.keep(page_ask(slot, c.req_id), c.prefilled, c.prefilled); });
}

bool Scheduler::commit_decode(uint32_t slot, std::string& err) {
    if (slot >= cfg_.max_slots || chats_[slot].state != SlotState::kWrite) {
        err = "commit_decode: slot " + std::to_string(slot) + " holds no writing chat";
        return false;
    }
    ChatInfo& c = chats_[slot];
    if (c.planned_rows == 0u) {
        err = "commit_decode: chat " + std::to_string(c.req_id) + " in slot " + std::to_string(slot) +
              " has no row in the latest plan; the order is plan, commit, plan (commit a plan before the next)";
        return false;
    }
    if (c.committed_rows >= c.planned_rows) {
        err = "commit_decode: chat " + std::to_string(c.req_id) + " in slot " + std::to_string(slot) + " planned " +
              std::to_string(c.planned_rows) + " rows, committed " + std::to_string(c.committed_rows + 1u);
        return false;
    }
    ++c.committed_rows;
    ++c.last_pos;
    ask_room([&](PageRoom& r) {  // the step wrote its planned rows from (kept - committed); the rest were drafts
        const auto kept = uint32_t(c.last_pos + 1);
        r.keep(page_ask(slot, c.req_id), kept, kept - c.committed_rows + c.planned_rows);
    });
    return true;
}

FinishKind Scheduler::record_token(uint32_t slot, bool is_eos) noexcept {
    if (slot >= cfg_.max_slots || !is_live(chats_[slot])) return FinishKind::kNone;
    ChatInfo& c = chats_[slot];
    ++c.output_tokens;
    if (is_eos) {
        c.eos_pending = true;
        return FinishKind::kStop;
    }
    const uint32_t next_pos = c.last_pos >= 0 ? uint32_t(c.last_pos) + 1u : 0u;
    const bool     full     = c.output_tokens >= c.max_tokens || next_pos >= cfg_.max_positions;
    return full ? FinishKind::kLength : FinishKind::kNone;
}

void Scheduler::set_draft_rows(uint32_t slot, uint32_t rows) noexcept {
    if (slot < cfg_.max_slots && is_live(chats_[slot])) chats_[slot].draft_rows = rows;
}

bool Scheduler::cancel(uint64_t req_id, uint32_t* out_slot) noexcept {
    for (uint32_t i = 0u; i < cfg_.max_slots; ++i) {
        if (!is_live(chats_[i]) || chats_[i].req_id != req_id) continue;
        chats_[i].cancelled = true;
        if (out_slot != nullptr) *out_slot = i;
        return true;
    }
    const auto it = std::find_if(queue_.begin(), queue_.end(), [&](const Request& q) { return q.id == req_id; });
    if (it == queue_.end()) return false;
    queue_.erase(it);
    return true;
}

bool Scheduler::release(uint32_t slot) noexcept {
    if (slot >= cfg_.max_slots || !is_live(chats_[slot])) return false;
    pages_used_ -= chats_[slot].pages;
    const uint64_t req = chats_[slot].req_id;
    chats_[slot]       = ChatInfo{};
    --active_;
    ask_room([&](PageRoom& r) { r.give_back(page_ask(slot, req), sched_free()); });
    return true;
}

StepPlan Scheduler::plan_step() {
    StepPlan plan{};
    drain_queue(plan);
    std::vector<uint32_t> writers;
    collect_writers(plan, writers);
    const bool read_step = reads_alone(plan);
    if (!read_step) {
        share_writers(plan, writers);
        lay_out_rows(plan, writers);
        trim_rows(plan);
    }
    plan.piece_budget = piece_budget(plan);
    if (read_step || !cfg_.split_steps) schedule_pieces(plan);
    last_read_ = read_step;
    ask_covers(plan);
    finish_plan(plan);
    return plan;
}

// split_steps: this step reads alone when a prompt waits and the latest step wrote or nobody writes.
bool Scheduler::reads_alone(const StepPlan& plan) const noexcept {
    if (!cfg_.split_steps || plan.reading_chats == 0u) return false;
    return !last_read_ || plan.writing_chats == 0u;
}

// Pieces go beside writers: writers planned in this step, or under split_steps writers between the reads.
bool Scheduler::beside_writers(const StepPlan& plan) const noexcept {
    return cfg_.split_steps ? plan.writing_chats > 0u : !plan.decodes.empty();
}

void Scheduler::drain_queue(StepPlan& plan) {
    while (!queue_.empty() && has_room_for(queue_.front())) {
        const auto slot = uint32_t(free_slot(queue_.front().slot_affinity));
        seat(slot, queue_.front());
        plan.admitted.push_back(Admitted{queue_.front().id, slot});
        queue_.pop_front();
    }
}

void Scheduler::collect_writers(StepPlan& plan, std::vector<uint32_t>& writers) const {
    for (uint32_t i = 0u; i < cfg_.max_slots; ++i) {
        const ChatInfo& c = chats_[i];
        if (!is_live(c) || c.cancelled) continue;
        if (c.state == SlotState::kPrompt) {
            ++plan.reading_chats;
        } else if (c.eos_pending || row_room(c) == 0u) {
            ++plan.ending_chats;
            plan.ended.push_back(Ended{i, c.req_id, c.eos_pending ? FinishKind::kStop : FinishKind::kLength});
        } else {
            writers.push_back(i);
        }
    }
    plan.writing_chats = uint32_t(writers.size());
}

// Rows the writers may take: the launch less the prompt floor while a prompt waits. Only with a full speed count;
// without one every writer keeps all its rows and the launch caps the pieces alone, as the present batch scheduler
// does.
uint32_t Scheduler::writer_rows(const StepPlan& plan) const noexcept {
    if (cfg_.max_launch_rows == 0u || cfg_.chats.target_max == 0u) return kNoCap;
    const uint32_t floor = plan.reading_chats > 0u ? cfg_.pieces.prompt_floor_rows : 0u;
    return cfg_.max_launch_rows > floor ? cfg_.max_launch_rows - floor : 1u;
}

// Most writers one step holds once a full speed count is set: that count when sharing, and the writer rows.
uint32_t Scheduler::writer_limit(const StepPlan& plan) const noexcept {
    if (cfg_.chats.target_max == 0u) return kNoCap;
    const uint32_t limit = cfg_.chats.over == OverMode::kShare ? cfg_.chats.target_max : kNoCap;
    return std::max(std::min(limit, writer_rows(plan)), 1u);
}

// Over the limit the writers that waited longest go first; the rest wait one step.
void Scheduler::share_writers(StepPlan& plan, std::vector<uint32_t>& writers) {
    const uint32_t limit = writer_limit(plan);
    if (writers.size() <= limit) return;
    std::stable_sort(writers.begin(), writers.end(), [this](uint32_t a, uint32_t b) {
        return chats_[a].last_write_step < chats_[b].last_write_step;
    });
    plan.shared_out = uint32_t(writers.size()) - limit;
    writers.resize(limit);
    std::sort(writers.begin(), writers.end());
    ++stats_.shared_steps;
}

// The widest a drafting chat may be this step (1 = nobody drafts). Both present loops count every writer of the
// step: a draft slot cap over all writers and a batched draft of all B writers.
uint32_t Scheduler::draft_width(const std::vector<uint32_t>& writers, bool readers) const noexcept {
    const DraftRowPolicy& d = cfg_.drafts;
    if (readers && !d.drafts_beside_pieces) return 1u;
    const auto n = uint32_t(writers.size());
    if (n >= 2u && d.batched_max > 0u && n > d.batched_max) return 1u;
    const auto is_long  = [&](uint32_t s) { return uint32_t(chats_[s].last_pos + 1) >= d.long_from_tokens; };
    const bool any_long = d.long_from_tokens > 0u && std::any_of(writers.begin(), writers.end(), is_long);
    if (n >= 2u && any_long && d.batched_long_max > 0u && n > d.batched_long_max) return 1u;
    const uint32_t cap = n == 1u ? d.rows_solo : d.rows_batched;
    return cap == 0u ? kNoCap : cap;
}

// Most rows chat `c` may write now: one plus the drafts that stay inside its reply, the positions and its reserved
// pages (serve.hpp:3058-3064 draft_room, plus the pages). 0: no row fits, the chat ends and gets none.
uint32_t Scheduler::row_room(const ChatInfo& c) const noexcept {
    const uint64_t pos   = uint64_t(c.last_pos + 1);
    const uint64_t left  = c.max_tokens > c.output_tokens ? c.max_tokens - c.output_tokens : 0u;
    uint64_t       limit = cfg_.max_positions;
    if (c.pages > 0u) limit = std::min<uint64_t>(limit, uint64_t(c.pages) * cfg_.page_tokens);
    const uint64_t ahead = limit > pos ? limit - pos : 0u;
    return uint32_t(std::min(left, ahead));
}

void Scheduler::lay_out_rows(StepPlan& plan, const std::vector<uint32_t>& writers) const {
    const uint32_t width = draft_width(writers, plan.reading_chats > 0u);
    for (const uint32_t s : writers) {
        const ChatInfo& c    = chats_[s];
        const uint32_t  rows = std::min({std::max(c.draft_rows, 1u), width, row_room(c)});
        plan.decodes.push_back(PlannedRow{s, c.req_id, c.last_pos + 1, rows});
        plan.decode_rows += rows;
    }
}

// Drafts give way first: the widest chat loses a row until the writers fit the launch (less the prompt floor).
void Scheduler::trim_rows(StepPlan& plan) const {
    const uint32_t cap   = writer_rows(plan);
    const auto     wider = [](const PlannedRow& a, const PlannedRow& b) { return a.rows < b.rows; };
    while (plan.decode_rows > cap) {
        const auto it = std::max_element(plan.decodes.begin(), plan.decodes.end(), wider);
        if (it == plan.decodes.end() || it->rows <= 1u) return;
        --it->rows;
        --plan.decode_rows;
    }
}

uint32_t Scheduler::launch_room(const StepPlan& plan) const noexcept {
    if (cfg_.max_launch_rows == 0u) return kNoCap;
    return cfg_.max_launch_rows > plan.decode_rows ? cfg_.max_launch_rows - plan.decode_rows : 0u;
}

// The piece beside writers that keeps the step inside the writers' time: the largest bucket above their rows whose
// measured step fits; 0 when none does.
uint32_t Scheduler::piece_in_time(uint32_t writer_rows) const noexcept {
    const TimeShare& t = cfg_.time_share;
    if (t.writer_step_ms <= 0.0) return 0u;
    const std::vector<uint32_t>& list  = cfg_.buckets.empty() ? fallback_buckets() : cfg_.buckets;
    uint32_t                     piece = 0u;
    for (const uint32_t b : list) {
        if (b > writer_rows && step_cost(t.costs, b) <= t.writer_step_ms) piece = b - writer_rows;
    }
    return piece;
}

// Share by time beside writers: a full piece every n-th such step or when a prompt has at most one piece left, else
// the timed piece, never below the floor.
uint32_t Scheduler::time_budget(const StepPlan& plan) const noexcept {
    const TimeShare& t     = cfg_.time_share;
    const uint32_t   full  = cfg_.pieces.solo_budget;
    const uint32_t   cap   = cfg_.pieces.max_slot_piece;
    const uint32_t   piece = cap > 0u ? std::min(full, cap) : full;
    const auto       short_left = [&](const ChatInfo& c) { return reads(c) && c.prompt_len - c.prefilled <= piece; };
    if (std::any_of(chats_.begin(), chats_.end(), short_left)) return full;
    if (t.full_piece_every >= 2u && mixed_steps_ % t.full_piece_every == t.full_piece_every - 1u) return full;
    return std::min(std::max(piece_in_time(plan.decode_rows), t.reader_floor_rows), full);
}

uint32_t Scheduler::piece_budget(const StepPlan& plan) const noexcept {
    const PiecePolicy& p      = cfg_.pieces;
    const TimeShare&   t      = cfg_.time_share;
    uint32_t           budget = p.solo_budget;
    const bool         beside = beside_writers(plan);
    if (beside && (t.writer_step_ms > 0.0 || t.full_piece_every >= 2u)) {
        budget = time_budget(plan);
    } else if (beside) {
        uint32_t slice = p.concurrent_budget;
        if (plan.writing_chats <= p.low_writer_max) slice = std::max(slice, p.low_writer_slice);
        slice  = std::max(slice, p.min_piece);
        budget = p.cap_by_solo ? std::min(slice, p.solo_budget) : slice;
    }
    if (beside || p.solo_in_one_launch) budget = std::min(budget, launch_room(plan));
    return budget;
}

// A reading chat seated more than age_limit_ms ago by the caller's clock.
bool Scheduler::aged(const ChatInfo& c) const noexcept {
    return cfg_.pieces.age_limit_ms > 0.0 && now_ms_ - c.seated_ms > cfg_.pieces.age_limit_ms;
}

// Reading chats in shortest remaining order. Chats that waited max_piece_wait steps go first, the longest waiting
// of them first, so a long prompt cannot hold the budget while other aged prompts wait. With `aged_first` the
// chat seated longest among those past age_limit_ms goes before all.
std::vector<uint32_t> Scheduler::reader_order(bool aged_first) const {
    std::vector<uint32_t> order;
    for (uint32_t i = 0u; i < cfg_.max_slots; ++i) {
        if (reads(chats_[i])) order.push_back(i);
    }
    const uint32_t wait = cfg_.pieces.max_piece_wait;
    const auto     waited = [&](uint32_t s) { return wait > 0u && stats_.steps - chats_[s].last_piece_step >= wait; };
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const ChatInfo& ca = chats_[a];
        const ChatInfo& cb = chats_[b];
        if (waited(a) != waited(b)) return waited(a);
        if (waited(a) && ca.last_piece_step != cb.last_piece_step) return ca.last_piece_step < cb.last_piece_step;
        const uint32_t ra = ca.prompt_len - ca.prefilled;
        const uint32_t rb = cb.prompt_len - cb.prefilled;
        return ra != rb ? ra < rb : a < b;
    });
    if (!aged_first) return order;
    auto oldest = order.end();
    for (auto it = order.begin(); it != order.end(); ++it) {
        const bool older = oldest == order.end() || chats_[*it].seated_ms < chats_[*oldest].seated_ms;
        if (aged(chats_[*it]) && older) oldest = it;
    }
    if (oldest != order.end()) std::rotate(order.begin(), oldest, oldest + 1);
    return order;
}

bool Scheduler::add_piece(StepPlan& plan, uint32_t slot, uint32_t& remaining) {
    ChatInfo& c   = chats_[slot];
    uint32_t  cap = remaining;
    if (cfg_.pieces.max_slot_piece > 0u) cap = std::min(cap, cfg_.pieces.max_slot_piece);
    if (c.piece_hint > 0u) cap = std::min(cap, c.piece_hint);
    if (c.piece_stop > c.prefilled) cap = std::min(cap, c.piece_stop - c.prefilled);
    const uint32_t len = std::min(c.prompt_len - c.prefilled, cap);
    if (len == 0u) return false;
    plan.pieces.push_back(PlannedPiece{slot, c.req_id, c.prefilled, len, c.prefilled + len == c.prompt_len,
                                       c.needs_reset, c.prefilled + len == c.piece_stop});
    remaining -= len;
    plan.piece_tokens += len;
    c.last_piece_step = stats_.steps;
    return true;
}

// Shortest first takes the reader order (aged prompts first every second step); round robin goes on from the slot
// after the latest one read. Pieces fill the budget in that order, up to max_readers chats, unless whole prompts
// read together (whole_group).
void Scheduler::schedule_pieces(StepPlan& plan) {
    if (plan.reading_chats == 0u || plan.piece_budget == 0u) return;
    const bool shortest = cfg_.pieces.shortest_first && plan.reading_chats > 1u;
    if (shortest) {
        const bool any_aged = std::any_of(chats_.begin(), chats_.end(),
                                          [this](const ChatInfo& c) { return reads(c) && aged(c); });
        aged_turn_ = any_aged && !aged_turn_;  // every second step with an aged prompt reads it first
    }
    const std::vector<uint32_t> order     = shortest ? reader_order(aged_turn_) : round_order();
    const uint32_t              most      = cfg_.pieces.max_readers == 0u ? kNoCap : cfg_.pieces.max_readers;
    uint32_t                    remaining = plan.piece_budget;
    if (!read_group(plan, order, remaining)) {
        for (const uint32_t s : order) {
            if (remaining == 0u || plan.pieces.size() >= most) break;
            add_piece(plan, s, remaining);
        }
    }
    if (!shortest && !plan.pieces.empty()) piece_cursor_ = (plan.pieces.back().slot + 1u) % cfg_.max_slots;
}

std::vector<uint32_t> Scheduler::round_order() const {
    std::vector<uint32_t> order;
    for (uint32_t step = 0u; step < cfg_.max_slots; ++step) {
        const uint32_t s = (piece_cursor_ + step) % cfg_.max_slots;
        if (reads(chats_[s])) order.push_back(s);
    }
    return order;
}

// whole_group: the whole prompts left that fit the budget together, in `order` (the first must fit; a later one that
// does not is passed over; a chat with a piece hint or a stop ahead reads alone). False, nothing planned, under two.
bool Scheduler::read_group(StepPlan& plan, const std::vector<uint32_t>& order, uint32_t& remaining) {
    if (!cfg_.pieces.whole_group || order.size() < 2u) return false;
    const auto alone = [this](uint32_t s) {
        return chats_[s].piece_hint > 0u || chats_[s].piece_stop > chats_[s].prefilled;
    };
    const auto left  = [this](uint32_t s) { return chats_[s].prompt_len - chats_[s].prefilled; };
    if (alone(order.front()) || left(order.front()) > remaining) return false;
    std::vector<uint32_t> group{order.front()};
    uint32_t              sum = left(order.front());
    for (size_t i = 1u; i < order.size(); ++i) {
        const uint32_t s = order[i];
        if (alone(s) || sum + left(s) > remaining) continue;
        sum += left(s);
        group.push_back(s);
    }
    if (group.size() < 2u) return false;
    for (const uint32_t s : group) add_piece(plan, s, remaining);
    return true;
}

void Scheduler::pick_bucket(StepPlan& plan) {
    if (plan.rows == 0u) return;
    const std::vector<uint32_t>& list = cfg_.buckets.empty() ? fallback_buckets() : cfg_.buckets;
    plan.fallback                     = cfg_.buckets.empty();
    uint32_t bucket                   = smallest_at_least(list, plan.rows);
    if (bucket == 0u) {
        bucket        = plan.rows;
        plan.fallback = true;
    }
    plan.bucket      = bucket;
    plan.padded_rows = bucket - plan.rows;
    if (plan.fallback) ++stats_.fallback_count;
}

// The drain tail pair: the chat bucket of the writers, clamped to the largest, and the next lower one.
void Scheduler::pick_chat_buckets(StepPlan& plan) const noexcept {
    const std::vector<uint32_t>& list = cfg_.chat_buckets;
    if (list.empty() || plan.writing_chats == 0u) return;
    uint32_t active = smallest_at_least(list, plan.writing_chats);
    if (active == 0u) active = list.back();
    plan.chat_bucket = active;
    for (const uint32_t b : list) {
        if (b < active) plan.next_lower_chat_bucket = b;
    }
}

// FillPolicy: the drafting writers of a step without pieces grow into the paid row bucket.
void Scheduler::fill_bucket(StepPlan& plan) const {
    const FillPolicy& f = cfg_.fill;
    const auto        n = uint32_t(plan.decodes.size());
    if (f.buckets.empty() || !plan.pieces.empty() || n < 2u || n > f.max_writers) return;
    const uint32_t to       = smallest_at_least(f.buckets, plan.decode_rows);
    const auto     drafting = [](const PlannedRow& d) { return d.rows > 1u; };
    if (to <= plan.decode_rows || to > f.max_rows || std::none_of(plan.decodes.begin(), plan.decodes.end(), drafting)) {
        return;
    }
    for (PlannedRow& d : plan.decodes) {
        if (drafting(d)) d.rows = std::max(d.rows, std::min(f.lane_rows, row_room(chats_[d.slot])));
    }
    plan.fill_to     = to;
    plan.decode_rows = to;
}

void Scheduler::finish_plan(StepPlan& plan) {
    fill_bucket(plan);
    plan.rows = plan.decode_rows + plan.piece_tokens;
    pick_bucket(plan);
    pick_chat_buckets(plan);
    const uint32_t zs = cfg_.zero_sync_max_chats;
    plan.zero_sync    = zs > 0u && plan.pieces.empty() && !plan.decodes.empty() && plan.decodes.size() <= zs;
    for (ChatInfo& c : chats_) c.planned_rows = c.committed_rows = 0u;
    for (const PlannedRow& d : plan.decodes) {
        chats_[d.slot].last_write_step = stats_.steps + 1u;
        chats_[d.slot].planned_rows    = d.rows;
    }
    if (plan.reading_chats == 0u) mixed_steps_ = 0u;  // the spacing count starts again after a step without a reader
    if (!plan.decodes.empty() && plan.reading_chats > 0u) ++mixed_steps_;
    ++stats_.steps;
}

}  // namespace banz::core::sched
