// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_SCHED for the serve loop: the core scheduler (banz/core/scheduler.hpp) beside the loop's own
// BatchScheduler through the loop's hook points (sched_hooks.hpp).
//   shadow  the loop's scheduler decides; the core follows every call and plans every step beside it, and each
//           difference (a plan, an admission, a finish, a refused commit) is logged with its event number.
//   on      the core decides: its plan runs while its slot table equals the loop's (the writers, the pieces and
//           each writer's rows, which the loop drafts within); else that step runs the loop's own plan and the fall
//           back is logged and counted.
// Every call goes through the same trace lines as the schedule recordings (sched_events.hpp), so a live
// shadow can be written to a file and replayed by test_core_scheduler_replay. Settings under which a reader could
// starve (config_error) refuse to create a switch, and the start stops. attach_pool adds the core KV pool copy
// (banz/core/sched_pool_copy.hpp): the core scheduler asks it for admit, keep and give back beside its own count and
// its differences are counted, never acted on; the counts go into report().
#pragma once

#include "banz/core/sched_pool_copy.hpp"
#include "banz/core/sched_trace.hpp"
#include "banz/core/sched_wait.hpp"
#include "banz/core/scheduler.hpp"
#include "banz/core/serve/sched_events.hpp"
#include "banz/core/serve/sched_hooks.hpp"
#include "banz/core/serve/spec_decoder.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::serve::core_switch {

namespace cs = banz::core::sched;
namespace ev = banz::core::serve::core_events;

class CoreSwitch final : public SchedHooks {
public:
    using Sink = std::function<void(const std::string&)>;

    // nullptr for kOff. nullptr with `err` set when the core cannot run these settings: the caller stops the start.
    static std::unique_ptr<CoreSwitch> create(cs::Mode mode, const sched::SchedConfig& loop_cfg,
                                              const ev::LoopSettings& loop, std::string& err) {
        return create(mode, ev::core_config(loop_cfg, loop), ev::config_line(loop_cfg, loop), err);
    }

    static std::unique_ptr<CoreSwitch> create(cs::Mode mode, cs::SchedConfig core_cfg, std::string config_line,
                                              std::string& err) {
        err.clear();
        if (mode == cs::Mode::kOff) return nullptr;
        err = cs::config_error(core_cfg);
        if (!err.empty()) {
            err = "BANZ_CORE_SCHED refused: " + err;
            return nullptr;
        }
        return std::unique_ptr<CoreSwitch>(new CoreSwitch(mode, std::move(core_cfg), std::move(config_line)));
    }

    // Where differences go; stderr by default.
    void set_log(Sink log) { log_ = std::move(log); }
    // Every trace line from here on, starting with the config line (a recording of this run); none by default.
    // The loop's clock in ms, read once a step; the steady clock by default.
    void set_clock(std::function<double()> clock) { clock_ = std::move(clock); }
    void set_trace(Sink trace) {
        trace_ = std::move(trace);
        if (trace_) trace_(config_line_);
    }

    uint64_t differences() const noexcept { return differences_; }
    uint64_t plans() const noexcept { return plans_; }
    uint64_t core_plans_run() const noexcept { return core_runs_; }
    uint64_t fall_backs() const noexcept { return fall_backs_; }
    // First token waits and the writers' speed while prompts read, on the loop's clock.
    const cs::WaitMeter& waits() const noexcept { return waits_; }
    std::string          report() const { return "[CORE_SCHED] " + waits_.summary() + pool_.report_tail(); }

    // The core KV pool copy asked beside the core scheduler (banz/core/sched_pool_copy.hpp). False with `err` when
    // the pool refuses `spec`: the switch runs on without it.
    bool attach_pool(const cs::PoolRoomSpec& spec, std::string& err) { return pool_.attach(replay_, spec, err); }
    const cs::RoomStats* pool_stats() const noexcept { return pool_.stats(); }

    void on_admit(const AdmitCall& c) override {
        feed(ev::arrive_line(ev::Arrival{c.req, c.prompt, c.max, c.hint, c.aff, c.resume, int(c.status)}));
        if (c.status != sched::AdmitStatus::kOk || c.slot >= drafts_.size()) return;
        feed(ev::admitted_line(c.req, c.slot));
        drafts_[c.slot]   = 1u;
        slot_req_[c.slot] = c.req;
        waits_.arrive(c.req, now_);
    }
    void on_cancel(uint64_t req, bool ok) override { feed(ev::cancel_line(req, ok)); }
    void on_release(uint32_t slot) override { feed(ev::slot_line("release", slot)); }
    void on_decode(uint32_t slot) override { feed(ev::slot_line("decode", slot)); }
    void on_piece(uint32_t slot, uint32_t tokens) override { feed(ev::piece_line(slot, tokens)); }
    void on_token(uint32_t slot, bool eos, sched::FinishKind finish) override {
        feed(ev::token_line(slot, eos, finish));
        if (slot < slot_req_.size() && !waits_.first_token(slot_req_[slot], now_)) waits_.writer_token();
    }

    sched::StepPlan on_plan(sched::StepPlan plan, const std::vector<WriterRows>& writers,
                            const sched::BatchScheduler& table) override {
        now_ = clock_ ? clock_() : steady_ms();  // one clock read a step
        replay_.set_now_ms(now_);
        waits_.step(now_, plan.active_decode_count, plan.active_prefill_count);
        note_drafts(writers);
        feed(ev::plan_line(plan, rows_of(plan, writers)));
        if (++plans_ % kReportEvery == 0u) log_(report());
        if (mode_ != cs::Mode::kOn) return plan;
        const std::string why = table_difference(table);
        if (!why.empty()) {
            ++fall_backs_;
            log_("[CORE_SCHED] on: step " + std::to_string(plans_) + " runs the loop's plan, " + why);
            return plan;
        }
        ++core_runs_;
        return loop_plan(replay_.last_plan(), plan);
    }

private:
    static constexpr uint64_t kReportEvery = 1000u;  // steps between two wait reports in the log

    double steady_ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
    }

    CoreSwitch(cs::Mode mode, cs::SchedConfig cfg, std::string config_line)
        : mode_(mode),
          drafts_(cfg.max_slots, 1u),
          slot_req_(cfg.max_slots, 0u),
          replay_(std::move(cfg)),
          config_line_(std::move(config_line)),
          log_([](const std::string& l) { std::fprintf(stderr, "%s\n", l.c_str()); }) {}

    void feed(const std::string& line) {
        ++events_;
        if (trace_) trace_(line);
        cs::trace::Record r;
        const std::string why = cs::trace::parse_line(line, r) ? replay_.feed(r) : "unparsable line " + line;
        if (why.empty()) return;
        ++differences_;
        log_(std::string("[CORE_SCHED] ") + (mode_ == cs::Mode::kOn ? "on" : "shadow") + " event " +
             std::to_string(events_) + ": " + why);
    }

    // A drafts line for every writer whose rows changed since the core last heard.
    void note_drafts(const std::vector<WriterRows>& writers) {
        for (const WriterRows& w : writers) {
            if (w.slot >= drafts_.size() || drafts_[w.slot] == w.rows) continue;
            drafts_[w.slot] = w.rows;
            feed(ev::drafts_line(w.slot, w.rows));
        }
    }

    static std::vector<int64_t> rows_of(const sched::StepPlan& plan, const std::vector<WriterRows>& writers) {
        std::vector<int64_t> rows;
        for (const sched::ScheduledDecode& d : plan.decodes) {
            int64_t r = 1;
            for (const WriterRows& w : writers) r = w.slot == d.slot_id ? int64_t(w.rows) : r;
            rows.push_back(r);
        }
        return rows;
    }

    // "" when every slot of the core holds the chat, state and counts the loop's table holds.
    std::string table_difference(const sched::BatchScheduler& table) const {
        static constexpr cs::SlotState kState[] = {cs::SlotState::kFree, cs::SlotState::kPrompt,
                                                   cs::SlotState::kWrite};
        for (uint32_t s = 0u; s < table.max_slots() && s < drafts_.size(); ++s) {
            const sched::SlotInfo& l = table.slot(s);
            const cs::ChatInfo&    c = replay_.scheduler().chat(s);
            const bool same = kState[size_t(l.state) % 3u] == c.state && l.req_id == c.req_id &&
                              l.prefilled == c.prefilled && l.output_tokens == c.output_tokens &&
                              l.last_pos == c.last_pos;
            if (!same) return "slot " + std::to_string(s) + " differs from the core's";
        }
        return {};
    }

    // The core's plan in the loop's shape. The zero sync reason is not read by the loop; it keeps the loop's.
    static sched::StepPlan loop_plan(const cs::StepPlan& p, const sched::StepPlan& own) {
        sched::StepPlan out;
        for (const cs::PlannedRow& d : p.decodes) out.decodes.push_back({d.slot, d.req_id, d.position, d.rows});
        for (const cs::PlannedPiece& f : p.pieces) {
            out.prefills.push_back({f.slot, f.req_id, f.start, f.len, f.final, f.needs_reset});
        }
        out.active_decode_count      = p.writing_chats;
        out.active_prefill_count     = p.reading_chats;
        out.padded_decode_bucket     = p.chat_bucket;
        out.next_lower_bucket        = p.next_lower_chat_bucket;
        out.effective_prefill_budget = p.piece_budget;
        out.scheduled_prefill_tokens = p.piece_tokens;
        out.fill_to                  = p.fill_to;
        out.zos                      = own.zos;
        out.zos.zero_overhead_sync   = p.zero_sync;
        return out;
    }

    cs::Mode              mode_;
    std::vector<uint32_t> drafts_;    // rows each slot last asked the core for
    std::vector<uint64_t> slot_req_;  // the chat each slot holds
    cs::PoolCopy          pool_;  // declared before replay_, which asks it, so it outlives the asks
    cs::trace::Replayer   replay_;
    std::string           config_line_;
    Sink                  log_;
    Sink                  trace_;
    uint64_t              events_      = 0u;
    uint64_t              differences_ = 0u;
    uint64_t              plans_       = 0u;
    uint64_t              core_runs_   = 0u;
    uint64_t              fall_backs_  = 0u;
    cs::WaitMeter         waits_;
    std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    std::function<double()>               clock_;
    double                                now_ = 0.0;  // the clock at the latest step; seats and tokens use it
};

// The loop's bucket fill in `l`: `spec`'s decode buckets and the most rows a writer drafts, unless the goodput
// controller picks the depths instead (nullptr: no drafts, no fill).
inline void add_fill(ev::LoopSettings& l, const SpecDecoder* spec) {
    if (spec == nullptr || !spec->on() || spec->goodput_enabled()) return;
    l.fill_buckets   = spec->decode_buckets();
    l.fill_lane_rows = 1u + spec->lane_max_drafts();
}

// Every trace line of the switch: counts the plan lines (one each step the switch was asked about) and, when
// BANZ_CORE_SCHED_TRACE names a file, writes the lines there (a recording test_core_scheduler_replay can replay).
class TraceCount {
public:
    TraceCount() {
        const char* path = std::getenv("BANZ_CORE_SCHED_TRACE");
        if (path != nullptr && path[0] != '\0') file_ = std::fopen(path, "w");
        if (path != nullptr && path[0] != '\0' && file_ == nullptr) {
            std::fprintf(stderr, "[WARN] BANZ_CORE_SCHED_TRACE=%s cannot be written; only counting\n", path);
        }
    }
    ~TraceCount() {
        if (file_ != nullptr) std::fclose(file_);
    }
    TraceCount(const TraceCount&)            = delete;
    TraceCount& operator=(const TraceCount&) = delete;

    void line(const std::string& l) {
        if (l.rfind("{\"ev\":\"plan\"", 0) == 0) ++plans_;
        if (file_ == nullptr) return;
        std::fputs(l.c_str(), file_);
        std::fputc('\n', file_);
        std::fflush(file_);
    }
    uint64_t plans() const noexcept { return plans_; }

private:
    std::FILE* file_  = nullptr;
    uint64_t   plans_ = 0u;
};

// The switch for `mode` with the loop's settings, its trace going to `trace`. nullptr for off; nullptr with `err`
// set when the core refuses these settings (the start stops).
inline std::unique_ptr<CoreSwitch> make_switch(cs::Mode mode, const sched::SchedConfig& cfg, const ev::LoopSettings& loop,
                                               TraceCount& trace, std::string& err) {
    auto k = CoreSwitch::create(mode, cfg, loop, err);
    if (k != nullptr) k->set_trace([&trace](const std::string& l) { trace.line(l); });
    return k;
}

// The line after each request: the loop's steps and the plan lines the switch was asked, then its report (first
// token waits and the pool copy's counts), so a run shorter than the switch's report interval still shows them.
inline std::string request_line(uint64_t steps, uint64_t plans, const CoreSwitch& k) {
    return "[CORE-SCHED] steps=" + std::to_string(steps) + " asked=" + std::to_string(plans) + " " + k.report();
}

}  // namespace banz::core::serve::core_switch
