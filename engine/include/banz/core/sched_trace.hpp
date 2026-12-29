// Recorded schedules for the core scheduler: a JSONL trace (one flat object a line: integers, integer arrays and
// strings) of a config line, the events a serve loop fed its scheduler, and the step plans that scheduler returned.
// replay() feeds the same events to banz::core::sched::Scheduler and names the first plan that differs.
// Model free: which loop recorded a trace is only in its file name.
#pragma once

#include "banz/core/scheduler.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace banz::core::sched::trace {

struct Record {
    std::map<std::string, std::vector<int64_t>> ints;
    std::map<std::string, std::string>          strs;

    int64_t num(const std::string& key, int64_t dflt = 0) const {
        const auto it = ints.find(key);
        return (it == ints.end() || it->second.empty()) ? dflt : it->second.front();
    }
    const std::vector<int64_t>& arr(const std::string& key) const {
        static const std::vector<int64_t> kNone;
        const auto it = ints.find(key);
        return it == ints.end() ? kNone : it->second;
    }
    std::string str(const std::string& key) const {
        const auto it = strs.find(key);
        return it == strs.end() ? std::string{} : it->second;
    }
};

namespace detail {

inline void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == ',' || s[i] == ':')) ++i;
}

inline std::string read_string(const std::string& s, size_t& i) {
    std::string out;
    for (++i; i < s.size() && s[i] != '"'; ++i) out.push_back(s[i]);
    ++i;
    return out;
}

inline int64_t read_int(const std::string& s, size_t& i) {
    size_t used = 0u;
    const int64_t v = std::stoll(s.substr(i), &used);
    i += used;
    return v;
}

inline std::vector<int64_t> read_array(const std::string& s, size_t& i) {
    std::vector<int64_t> out;
    for (++i, skip_ws(s, i); i < s.size() && s[i] != ']'; skip_ws(s, i)) out.push_back(read_int(s, i));
    ++i;
    return out;
}

}  // namespace detail

// Parses one flat JSON object; false on any other shape.
inline bool parse_line(const std::string& line, Record& rec) {
    size_t i = line.find('{');
    if (i == std::string::npos) return false;
    for (++i, detail::skip_ws(line, i); i < line.size() && line[i] != '}'; detail::skip_ws(line, i)) {
        if (line[i] != '"') return false;
        const std::string key = detail::read_string(line, i);
        detail::skip_ws(line, i);
        if (i >= line.size()) return false;
        if (line[i] == '"') {
            rec.strs[key] = detail::read_string(line, i);
        } else if (line[i] == '[') {
            rec.ints[key] = detail::read_array(line, i);
        } else {
            rec.ints[key] = {detail::read_int(line, i)};
        }
    }
    return i < line.size();
}

inline bool load(const std::string& path, std::vector<Record>& out, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    for (size_t n = 1u; std::getline(in, line); ++n) {
        if (line.empty()) continue;
        Record rec;
        if (!parse_line(line, rec)) {
            err = path + ":" + std::to_string(n) + ": not a flat JSON object";
            return false;
        }
        out.push_back(std::move(rec));
    }
    return true;
}

inline std::vector<uint32_t> to_u32(const std::vector<int64_t>& v) {
    return std::vector<uint32_t>(v.begin(), v.end());
}

// The config line of a trace as a SchedConfig.
inline SchedConfig config_from(const Record& r) {
    SchedConfig c{};
    c.max_slots = uint32_t(r.num("max_slots", 8));
    c.max_positions = uint32_t(r.num("max_positions", 4096));
    c.max_launch_rows = uint32_t(r.num("max_launch_rows"));
    c.chats = ChatTargets{uint32_t(r.num("target")), r.num("over") != 0 ? OverMode::kWait : OverMode::kShare};
    PiecePolicy& p = c.pieces;
    p.solo_budget = uint32_t(r.num("solo", 2048));
    p.concurrent_budget = uint32_t(r.num("conc", 512));
    p.low_writer_max = uint32_t(r.num("low_writer_max"));
    p.low_writer_slice = uint32_t(r.num("low_writer_slice"));
    p.min_piece = uint32_t(r.num("min_piece"));
    p.max_slot_piece = uint32_t(r.num("max_slot_piece"));
    p.cap_by_solo = r.num("cap_by_solo") != 0;
    p.shortest_first = r.num("shortest_first") != 0;
    p.solo_in_one_launch = r.num("solo_in_one_launch", 1) != 0;
    p.prompt_floor_rows = uint32_t(r.num("prompt_floor"));
    p.max_piece_wait = uint32_t(r.num("max_piece_wait"));
    p.max_readers = uint32_t(r.num("max_readers"));
    p.whole_group = r.num("whole_group") != 0;
    if (r.ints.count("age_ms") != 0u) p.age_limit_ms = double(r.num("age_ms"));
    c.split_steps = r.num("split") != 0;
    DraftRowPolicy& d = c.drafts;
    d.rows_solo = uint32_t(r.num("rows_solo"));
    d.rows_batched = uint32_t(r.num("rows_batched"));
    d.batched_max = uint32_t(r.num("batched_max"));
    d.long_from_tokens = uint32_t(r.num("long_from"));
    d.batched_long_max = uint32_t(r.num("long_max"));
    d.drafts_beside_pieces = r.num("beside", 1) != 0;
    c.fill.buckets = to_u32(r.arr("fill_buckets"));
    c.fill.lane_rows = uint32_t(r.num("fill_lane_rows"));
    c.fill.max_writers = uint32_t(r.num("fill_max_writers"));
    c.fill.max_rows = uint32_t(r.num("fill_max_rows"));
    c.buckets = to_u32(r.arr("buckets"));
    c.chat_buckets = to_u32(r.arr("chat_buckets"));
    c.zero_sync_max_chats = uint32_t(r.num("zero_sync_max"));
    c.time_share.full_piece_every = uint32_t(r.num("full_piece_every"));
    return c;
}

// Replays the events of a recorded serve loop, or follows a running one event by event (a shadow).
class Replayer {
public:
    explicit Replayer(const Record& config) : sched_(config_from(config)) {}
    explicit Replayer(SchedConfig cfg) : sched_(std::move(cfg)) {}

    // "" while every plan equals its recording, else what differs.
    std::string feed(const Record& r);
    // A follower that must act on the core's plan before the loop's plan is known: plan_next() plans the step,
    // check_plan() later compares it with the loop's plan line (feeding a plan line does both at once).
    const StepPlan& plan_next();
    std::string     check_plan(const Record& r);

    const StepPlan&  last_plan() const noexcept { return last_; }  // the core's plan of the latest plan event
    const Scheduler& scheduler() const noexcept { return sched_; }
    void             set_now_ms(double now_ms) noexcept { sched_.set_now_ms(now_ms); }  // a follower's clock
    void             set_page_room(PageRoom* room) noexcept { sched_.set_page_room(room); }  // asked beside the count

private:
    std::string on_arrive(const Record& r);
    std::string on_plan(const Record& r);
    std::string on_token(const Record& r);
    std::string compare_rows(const Record& r, const StepPlan& p) const;
    std::string compare_counts(const Record& r, const StepPlan& p) const;

    Scheduler                                  sched_;
    StepPlan                                   last_;
    std::vector<std::pair<uint64_t, uint32_t>> got_admitted_;
    std::vector<std::pair<uint64_t, uint32_t>> want_admitted_;
};

inline std::string mismatch(const char* what, int64_t want, int64_t got) {
    std::ostringstream os;
    os << what << " want " << want << " got " << got;
    return os.str();
}

inline std::string Replayer::feed(const Record& r) {
    const std::string ev = r.str("ev");
    const auto slot = uint32_t(r.num("slot"));
    if (ev == "arrive") return on_arrive(r);
    if (ev == "plan") return on_plan(r);
    if (ev == "token") return on_token(r);
    if (ev == "admitted") want_admitted_.emplace_back(uint64_t(r.num("req")), slot);
    if (ev == "release") sched_.release(slot);
    if (ev == "drafts") sched_.set_draft_rows(slot, uint32_t(r.num("rows")));
    if (ev == "piece") sched_.commit_piece(slot, uint32_t(r.num("n")));
    std::string err;
    if (ev == "decode" && !sched_.commit_decode(slot, err)) return err;
    if (ev == "cancel" && sched_.cancel(uint64_t(r.num("req"))) != (r.num("ok") != 0)) return "cancel result";
    return {};
}

inline std::string Replayer::on_arrive(const Record& r) {
    Request q{};
    q.id = uint64_t(r.num("req"));
    q.prompt_len = uint32_t(r.num("prompt"));
    q.max_tokens = uint32_t(r.num("max"));
    q.piece_hint = uint32_t(r.num("hint"));
    q.slot_affinity = int32_t(r.num("aff", -1));
    q.resume_pos = uint32_t(r.num("resume"));
    q.draft_rows = uint32_t(r.num("drafts"));
    const AdmitResult a = sched_.admit(q);
    const int64_t want = r.num("status");
    const bool fine = a.status == AdmitStatus::kOk || a.status == AdmitStatus::kQueued;
    if (want != 0 && int64_t(a.status) != want) return mismatch("admit status", want, int64_t(a.status));
    if (want == 0 && !fine) return mismatch("admit status", 0, int64_t(a.status));
    if (a.status == AdmitStatus::kOk) got_admitted_.emplace_back(q.id, a.slot);
    return {};
}

inline std::string Replayer::on_token(const Record& r) {
    const FinishKind f = sched_.record_token(uint32_t(r.num("slot")), r.num("eos") != 0);
    return int64_t(f) == r.num("finish") ? std::string{} : mismatch("finish", r.num("finish"), int64_t(f));
}

inline std::string Replayer::on_plan(const Record& r) {
    plan_next();
    return check_plan(r);
}

inline const StepPlan& Replayer::plan_next() {
    last_ = sched_.plan_step();
    for (const Admitted& a : last_.admitted) got_admitted_.emplace_back(a.req_id, a.slot);
    return last_;
}

inline std::string Replayer::check_plan(const Record& r) {
    const bool same_seats = got_admitted_ == want_admitted_;
    got_admitted_.clear();
    want_admitted_.clear();
    if (!same_seats) return "admitted chats or slots differ";
    std::string why = compare_rows(r, last_);
    return why.empty() ? compare_counts(r, last_) : why;
}

// The loop's rows a chat against the core's plan: equal, or on a filled step each writer's most, the loop sharing
// the bucket out inside them (at least one row a chat, at most the bucket in all).
inline bool rows_agree(const std::vector<int64_t>& loop, const StepPlan& p) {
    if (loop.size() != p.decodes.size()) return false;
    int64_t total = 0;
    for (size_t i = 0u; i < loop.size(); ++i) {
        const auto most = int64_t(p.decodes[i].rows);
        if (p.fill_to == 0u ? loop[i] != most : (loop[i] < 1 || loop[i] > most)) return false;
        total += loop[i];
    }
    return p.fill_to == 0u || total <= int64_t(p.fill_to);
}

inline std::string Replayer::compare_rows(const Record& r, const StepPlan& p) const {
    std::vector<int64_t> dec, pf;
    for (const PlannedRow& d : p.decodes) dec.insert(dec.end(), {d.slot, int64_t(d.req_id), d.position});
    for (const PlannedPiece& f : p.pieces) {
        pf.insert(pf.end(), {f.slot, int64_t(f.req_id), f.start, f.len, f.final ? 1 : 0, f.needs_reset ? 1 : 0});
    }
    if (dec != r.arr("dec")) return "decode rows differ";
    if (r.ints.count("rows") != 0u && !rows_agree(r.arr("rows"), p)) return "rows a chat differ";
    if (pf != r.arr("pf")) return "prompt pieces differ";
    return {};
}

inline std::string Replayer::compare_counts(const Record& r, const StepPlan& p) const {
    const std::pair<const char*, int64_t> got[] = {
        {"ndec", p.writing_chats}, {"npf", p.reading_chats}, {"cb", p.chat_bucket},
        {"lower", p.next_lower_chat_bucket}, {"budget", p.piece_budget}, {"tokens", p.piece_tokens},
        {"zs", p.zero_sync ? 1 : 0},
    };
    for (const auto& [key, value] : got) {
        if (r.ints.count(key) != 0u && r.num(key) != value) return mismatch(key, r.num(key), value);
    }
    return {};
}

// Steps `s` with every writer keeping one token a step; returns the plan. Used by the log rule checks below.
inline StepPlan step_once(Scheduler& s) {
    StepPlan p = s.plan_step();
    std::string err;
    for (const PlannedRow& d : p.decodes) {
        if (s.commit_decode(d.slot, err)) s.record_token(d.slot, false);
    }
    for (const PlannedPiece& f : p.pieces) {
        s.commit_piece(f.slot, f.len);
        if (f.final) s.record_token(f.slot, false);
    }
    return p;
}

// Seats `chats` chats of `prompt` tokens asking `draft_rows` rows each and steps until none reads.
inline void seat_writers(Scheduler& s, uint32_t chats, uint32_t prompt, uint32_t draft_rows) {
    for (uint32_t i = 0u; i < chats; ++i) {
        s.admit(Request{1000u + i, prompt, 1u << 20, 0u, -1, 0u, draft_rows});
    }
    for (uint32_t guard = 0u; guard < 100000u && step_once(s).reading_chats > 0u; ++guard) {}
}

// A rule check runs its own scheduler from empty slots; the page room (nullptr: none) starts again with it.
inline void attach(Scheduler& s, PageRoom* room) {
    if (room == nullptr) return;
    room->restart();
    s.set_page_room(room);
}

// How many pieces a prompt of `prompt` tokens takes beside `writers` writing chats, `resume` tokens already on the
// card (a prefix reuse) and a piece ending at `stop` (a prefix checkpoint).
inline uint32_t pieces_for_prompt(const SchedConfig& cfg, uint32_t prompt, uint32_t writers, uint32_t resume,
                                  uint32_t stop, PageRoom* room = nullptr) {
    Scheduler s(cfg);
    attach(s, room);
    seat_writers(s, writers, 1u, 1u);
    s.admit(Request{1u, prompt, 1u << 20, 0u, -1, resume, 1u, stop});
    uint32_t pieces = 0u;
    for (uint32_t guard = 0u; guard < 100000u; ++guard) {
        const StepPlan p = step_once(s);
        bool done = false;
        for (const PlannedPiece& f : p.pieces) {
            if (f.req_id != 1u) continue;
            ++pieces;
            done = f.final;
        }
        if (done) break;
    }
    return pieces;
}

// Rows of each chat in the first write step of `chats` chats that all ask for drafts; long ones sit past
// long_from_tokens.
inline std::vector<uint32_t> draft_rows_for(const SchedConfig& cfg, uint32_t chats, bool long_chats,
                                            PageRoom* room = nullptr) {
    Scheduler s(cfg);
    attach(s, room);
    const uint32_t prompt = long_chats ? cfg.drafts.long_from_tokens + 1u : 16u;
    seat_writers(s, chats, prompt, 64u);
    std::vector<uint32_t> rows;
    for (const PlannedRow& d : s.plan_step().decodes) rows.push_back(d.rows);
    return rows;
}

// A rule line read from a card log or a source rule: "read" (prompt, pieces, writers) or "draft" (chats, long,
// rows_per_chat, 0 for a step nobody drafts in).
inline std::string check_rule(const SchedConfig& cfg, const Record& r, PageRoom* room = nullptr) {
    if (r.str("ev") == "read") {
        const uint32_t got = pieces_for_prompt(cfg, uint32_t(r.num("prompt")), uint32_t(r.num("writers")),
                                               uint32_t(r.num("resume")), uint32_t(r.num("stop")), room);
        return int64_t(got) == r.num("pieces") ? std::string{} : mismatch("pieces", r.num("pieces"), got);
    }
    const auto chats = uint32_t(r.num("chats"));
    const std::vector<uint32_t> rows = draft_rows_for(cfg, chats, r.num("long") != 0, room);
    if (rows.size() != chats) return mismatch("writing chats", chats, int64_t(rows.size()));
    const int64_t want = r.num("rows_per_chat") == 0 ? 1 : r.num("rows_per_chat");
    for (const uint32_t got : rows) {
        if (got != want) return mismatch("rows per chat", want, got);
    }
    return {};
}

// Replays a whole schedule trace; "" when every plan matches, else "event <n>: <what>". `room` and `rule_room`
// (nullptr: none) are asked beside the scheduler's own page count: the first by the recorded events, the second by
// each rule check's own scheduler.
inline std::string replay(const std::vector<Record>& recs, PageRoom* room = nullptr, PageRoom* rule_room = nullptr) {
    if (recs.empty() || recs.front().str("ev") != "config") return "event 0: no config line";
    if (recs.front().ints.count("full_piece_every") == 0u) return "event 0: config line without full_piece_every";
    Replayer          rp(recs.front());
    rp.set_page_room(room);
    const SchedConfig cfg = config_from(recs.front());
    for (size_t i = 1u; i < recs.size(); ++i) {
        const std::string ev  = recs[i].str("ev");
        const bool        rule = ev == "read" || ev == "draft";
        const std::string why  = rule ? check_rule(cfg, recs[i], rule_room) : rp.feed(recs[i]);
        if (!why.empty()) return "event " + std::to_string(i) + ": " + why;
    }
    return {};
}

}  // namespace banz::core::sched::trace
